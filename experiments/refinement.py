"""Fixed-horizon tests of local preservation, contextual residuals and a PCA head."""

import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.refinement import PCAFeaturePredictor, ResidualPredictor
from .features import FeatureSlides
from .mechanism import ROOT, SPLITS, SEEDS, EPOCHS, QUERIES, OBSERVATION_SEED, evaluate, prepare
from .mechanism import OUTPUT as PREVIOUS
from .mechanism_data import select, make_prediction_batch
from .refinement_models import ARMS, PCA, build_model, prepare_pca
from .train import atomic_json


OUTPUT = ROOT / "runs/experiments/refinement_v1"
SOURCE_FILES = ("pmf/refinement.py", "pmf/prediction.py", "pmf/model.py",
                "experiments/refinement.py", "experiments/refinement_models.py",
                "experiments/mechanism_data.py", "experiments/mechanism.py", "experiments/features.py")


def tensor_hash(module):
    result = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def statistics():
    with np.load(SPLITS / "feature_statistics.npz") as f:
        return {name: torch.from_numpy(f[name].copy()) for name in f.files}


def train_job(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(.15, device)
    protocol = prepare()
    stats_cpu = statistics()
    stats = {name: value.to(device) for name, value in stats_cpu.items()}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "experiment.json").exists():
        raise ValueError("Existing refinement run; inspect before retrying")
    model, inherited = build_model(args.arm, args.protocol, args.seed, stats_cpu)
    model = model.to(device)
    epochs = 0 if args.arm == "frozen_base" else args.epochs
    trainable = [p for p in model.parameters() if p.requires_grad]
    before_model = tensor_hash(model)
    frozen_before = tensor_hash(model.base) if isinstance(model, ResidualPredictor) else None
    pca_before = (model.mean_head.basis.detach().clone(), model.mean_head.center.detach().clone()) if isinstance(model, PCAFeaturePredictor) else None
    spec = {**vars(args), "epochs": epochs, "fit_slides": 172, "holdout_slides": 44,
            "manifest_sha256": protocol["manifest_sha256"],
            "statistics_sha256": sha256_file(SPLITS / "feature_statistics.npz"),
            "pca_sha256": sha256_file(PCA) if args.arm == "pca_head" else None,
            "source_sha256": {name: sha256_file(ROOT / name) for name in SOURCE_FILES},
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in trainable),
            "inherited": inherited,
            "inherited_training_seconds": sum(row["source_training_seconds"] for row in inherited),
            "inherited_optimizer_steps": sum(row["source_optimizer_steps"] for row in inherited),
            "optimizer": "new AdamW state for this phase, lr3e-4, wd1e-4, accumulation4, clipping1",
            "mixed_precision": "BF16 internal forward; FP32 residual addition, PCA reconstruction and MSE",
            "checkpoint_rule": "fixed final epoch; no holdout selection or early stopping",
            "budget": .2, "observation_seed": OBSERVATION_SEED, "target_queries": QUERIES,
            "local_base_initial_sha256": frozen_before,
            "fit_only_statistics": True, "official_test_used": False, "pixel_masks_used": False,
            "holdout_note": "Same44 development slides already informed design; not independent confirmation.",
            "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(output / "experiment.json", spec)
    start, steps = time.perf_counter(), 0
    initialization = {"residual_initial_matches_base": None, "initial_max_abs_correction": None}
    last_loss = None
    try:
        if epochs:
            fit = FeatureSlides(SPLITS / "fit.csv")
            optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
            if isinstance(model, ResidualPredictor):
                first = fit.slides[0]
                selection = select(first, args.protocol, OBSERVATION_SEED, 0, "mechanism_fit")
                batch, _, _, _ = make_prediction_batch(first, selection, stats, device)
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    base, delta = model.components(batch)
                assert torch.equal(base + delta, base)
                initialization = {"residual_initial_matches_base": True,
                                  "initial_max_abs_correction": float(delta.abs().max())}
            atomic_json(output / "initialization.json", initialization)
            for epoch in range(epochs):
                warmup = min(5, max(1, epochs // 5))
                progress = max(0., (epoch - warmup) / max(1, epochs - warmup))
                lr = 3e-4 * min(1., (epoch + 1) / warmup) * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
                for group in optimizer.param_groups:
                    group["lr"] = lr
                order = np.random.default_rng(args.seed + epoch).permutation(len(fit))
                model.train()
                optimizer.zero_grad(set_to_none=True)
                losses, bases, deltas = [], [], []
                for step, index in enumerate(order):
                    slide = fit.slides[int(index)]
                    selection = select(slide, args.protocol, OBSERVATION_SEED, epoch, "mechanism_fit")
                    batch, target, _, _ = make_prediction_batch(slide, selection, stats, device)
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                        if isinstance(model, ResidualPredictor):
                            base, delta = model.components(batch)
                            prediction = base + delta
                            bases.append(float((base-target).square().mean()))
                            deltas.append(float(delta.detach().square().mean()))
                        else:
                            prediction = model(batch)
                        loss = (prediction.float() - target).square().mean()
                    if not torch.isfinite(loss):
                        raise ValueError("Nonfinite refinement loss")
                    group_size = min(4, len(fit) - (step // 4) * 4)
                    (loss / group_size).backward()
                    if (step + 1) % 4 == 0 or step + 1 == len(fit):
                        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.)
                        if not torch.isfinite(norm):
                            raise ValueError("Nonfinite refinement gradient")
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        steps += 1
                    losses.append(loss.item())
                last_loss = float(np.mean(losses))
                record = {"status": "running", "epoch": epoch + 1, "fit_mse": last_loss,
                          "fit_base_mse": float(np.mean(bases)) if bases else None,
                          "correction_mean_square": float(np.mean(deltas)) if deltas else None,
                          "learning_rate": lr, "optimizer_steps": steps, "holdout_evaluated": False,
                          "seconds": time.perf_counter() - start}
                with (output / "metrics.jsonl").open("a") as log:
                    log.write(json.dumps(record) + "\n")
                atomic_json(output / "state.json", record)
                print(json.dumps(record), flush=True)
        else:
            atomic_json(output / "initialization.json", initialization)
        training_seconds = time.perf_counter() - start
        frozen_after = tensor_hash(model.base) if isinstance(model, ResidualPredictor) else None
        if frozen_before is not None and frozen_before != frozen_after:
            raise ValueError("Frozen local base changed")
        if pca_before is not None:
            if not torch.equal(model.mean_head.basis, pca_before[0]) or not torch.equal(model.mean_head.center, pca_before[1]):
                raise ValueError("Fixed PCA buffers changed")
        model_changed = tensor_hash(model) != before_model
        if epochs and not model_changed:
            raise ValueError("Trainable model did not update")
        torch.save({"model": model.state_dict(), "statistics": stats_cpu, "specification": spec}, output / "final.pt")
        holdout = FeatureSlides(SPLITS / "holdout.csv")
        values = evaluate(model, holdout, stats, device, args.protocol, output)
        result = {"status": "complete", "arm": args.arm, "protocol": args.protocol, "seed": args.seed,
                  "epochs": epochs, "optimizer_steps": steps, "training_seconds": training_seconds,
                  "fit_final_mse": last_loss, "holdout": values, "initialization": initialization,
                  "frozen_base_sha256_after": frozen_after, "frozen_base_unchanged": frozen_before == frozen_after if frozen_before else None,
                  "model_changed": model_changed, "pca_buffers_unchanged": True if pca_before else None,
                  "inherited_training_seconds": spec["inherited_training_seconds"],
                  "inherited_optimizer_steps": spec["inherited_optimizer_steps"],
                  "official_test_used": False, "pixel_masks_used": False,
                  "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        atomic_json(output / "results.json", result)
        atomic_json(output / "state.json", result)
        print(json.dumps(result), flush=True)
    except Exception as exc:
        atomic_json(output / "state.json", {"status": "failed", "error": repr(exc)})
        raise


def summarize():
    frames, rows, audits = {}, [], {}
    for protocol in ("scattered", "parent_blocked"):
        for arm in ARMS + ("old_pmf",):
            for seed in SEEDS:
                directory = (PREVIOUS / f"{protocol}_pmf_s{seed}" if arm == "old_pmf"
                             else OUTPUT / f"{protocol}_{arm}_s{seed}")
                result = json.loads((directory / "results.json").read_text())
                spec = json.loads((directory / "experiment.json").read_text())
                assert result["status"] == "complete" and spec["official_test_used"] is False
                assert spec["manifest_sha256"] == prepare()["manifest_sha256"]
                audit = json.loads((directory / "holdout_observation_audit.json").read_text())
                if protocol not in audits:
                    audits[protocol] = audit
                assert audit == audits[protocol], "Unpaired refinement evaluation"
                frame = pd.read_csv(directory / "holdout_per_slide.csv").set_index("slide_id").sort_index()
                assert abs(frame.mse.mean() - result["holdout"]["mse"]) < 1e-9
                frames[(protocol, arm, seed)] = frame
                rows.append({"protocol": protocol, "arm": arm, "seed": seed,
                             "mse": result["holdout"]["mse"],
                             "zero_sibling_mse": float(frame.zero_sibling_mse.mean()),
                             "one_plus_sibling_mse": float(frame.one_plus_sibling_mse.mean()) if frame.one_plus_sibling_count.sum() else None,
                             "standardized_cosine": result["holdout"]["standardized_cosine"],
                             "parameters": spec["parameters"],
                             "trainable_parameters": spec.get("trainable_parameters", spec["parameters"]),
                             "new_training_seconds": 0. if arm == "old_pmf" else result["training_seconds"],
                             "inherited_training_seconds": result["training_seconds"] if arm == "old_pmf" else result["inherited_training_seconds"],
                             "new_optimizer_steps": 0 if arm == "old_pmf" else result["optimizer_steps"],
                             "inherited_optimizer_steps": result["optimizer_steps"] if arm == "old_pmf" else result["inherited_optimizer_steps"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    aggregates = []
    for (protocol, arm), group in frame.groupby(["protocol", "arm"], sort=False):
        row = {"protocol": protocol, "arm": arm, "seeds": len(group), "parameters": int(group.parameters.iloc[0]),
               "trainable_parameters": int(group.trainable_parameters.iloc[0])}
        for name in ("mse", "zero_sibling_mse", "one_plus_sibling_mse", "standardized_cosine", "new_training_seconds", "inherited_training_seconds"):
            row[name + "_mean"] = float(group[name].mean()) if group[name].notna().any() else None
            row[name + "_sd"] = float(group[name].std(ddof=1)) if group[name].notna().any() else None
        aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(OUTPUT / "summary.csv", index=False)
    pairs = [(arm, "frozen_base") for arm in ARMS if arm != "frozen_base"]
    pairs += [("global_residual", "local_continue"), ("global_residual", "local_residual"),
              ("global_residual", "global_residual_no_coords"), ("pca_head", "old_pmf")]
    effects = []
    rng = np.random.default_rng(20261116)
    for protocol in ("scattered", "parent_blocked"):
        for candidate, control in pairs:
            for metric in ("mse", "zero_sibling_mse"):
                deltas = []
                for seed in SEEDS:
                    c, r = frames[(protocol, candidate, seed)], frames[(protocol, control, seed)]
                    assert c.index.equals(r.index)
                    deltas.append((r[metric] - c[metric]).to_numpy())
                deltas = np.stack(deltas)
                paired = deltas.mean(0)
                assert np.isfinite(paired).all()
                boot = paired[rng.integers(0, len(paired), size=(10000, len(paired)))].mean(1)
                effects.append({"protocol": protocol, "candidate": candidate, "control": control, "metric": metric,
                                "estimand": "control minus candidate error; positive favors candidate",
                                "mean_difference": float(paired.mean()),
                                "slide_bootstrap_95_interval": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                                "positive_seeds": int((deltas.mean(1) > 0).sum()),
                                "per_seed_mean_difference": {str(seed): float(deltas[i].mean()) for i, seed in enumerate(SEEDS)}})
    summary = {"status": "complete", "trained_runs": 30, "frozen_reference_runs": 6, "reused_pmf_controls": 6,
               "fit_slides": 172, "development_holdout_slides": 44, "new_epochs_per_trained_run": EPOCHS,
               "official_test_used": False, "pixel_masks_used": False, "paired_audits_verified": True,
               "aggregates": aggregates, "paired_effects": effects,
               "limitations": ["The same44 development slides informed this design; this is not independent confirmation.",
                               "Slide-bootstrap intervals condition on this split and three seeds; patient independence is unknown and multiplicity is not adjusted.",
                               "Inherited base-model training cost and steps must be included; continuation restarts the AdamW state.",
                               "Local and global corrections differ in parameter count and FLOPs despite matched extra optimization steps and targets.",
                               "No-coordinate ablation disables the entire coordinate encoder, including fixed scale/FOV fields; not pure xy attribution.",
                               "Feature MSE does not establish tumor preservation, segmentation, acquisition utility, or deployment latency."],
               "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(OUTPUT / "summary.json", summary)
    return summary


def controller(args):
    protocol = prepare()
    pca = prepare_pca()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUTPUT / "plan.json").exists():
        raise ValueError("Existing refinement plan; inspect before restarting")
    jobs = [{"name": f"{protocol}_{arm}_s{seed}", "protocol": protocol, "arm": arm, "seed": seed,
             "status": "queued", "output": str(OUTPUT / f"{protocol}_{arm}_s{seed}")}
            for arm_group in (("frozen_base",), tuple(arm for arm in ARMS if arm != "frozen_base"))
            for protocol in ("scattered", "parent_blocked") for seed in SEEDS for arm in arm_group]
    atomic_json(OUTPUT / "plan.json", {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "split": protocol, "pca": pca, "trained_runs": 30, "reference_runs": 6, "extra_epochs": EPOCHS,
        "source_sha256": {name: sha256_file(ROOT / name) for name in SOURCE_FILES},
        "cpu_workers": args.cpu_workers, "threads": args.threads,
        "budget": .2, "observation_seed": OBSERVATION_SEED, "queries": QUERIES,
        "official_test_used": False, "pixel_masks_used": False,
        "development_only": True, "selection": "fixed final epoch only", "jobs": jobs})
    active = {}
    while True:
        for name, process in list(active.items()):
            code = process.poll()
            if code is not None:
                job = next(j for j in jobs if j["name"] == name)
                job.update(status="complete" if code == 0 and (Path(job["output"]) / "results.json").exists() else "failed", returncode=code)
                del active[name]
        used = {j["slot"] for j in jobs if j["status"] == "running"}
        for index in range(args.cpu_workers):
            slot = f"cpu{index}"
            if slot in used:
                continue
            job = next((j for j in jobs if j["status"] == "queued"), None)
            if job is None:
                break
            output = Path(job["output"])
            output.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-m", "experiments.refinement", "--arm", job["arm"],
                       "--protocol", job["protocol"], "--seed", str(job["seed"]), "--device", "cpu",
                       "--threads", str(args.threads), "--output", str(output)]
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                       OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore::FutureWarning")
            with (output / "console.log").open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", slot=slot, device="cpu", gpu="CPU", pid=process.pid, command=command)
            active[job["name"]] = process
        done = all(j["status"] in ("complete", "failed") for j in jobs)
        state = {"phase": "training" if not done else "complete_with_failures" if any(j["status"] == "failed" for j in jobs) else "aggregating",
                 "controller_pid": os.getpid(), "complete_runs": sum(j["status"] == "complete" for j in jobs),
                 "complete_trained_runs": sum(j["status"] == "complete" and j["arm"] != "frozen_base" for j in jobs),
                 "complete_reference_runs": sum(j["status"] == "complete" and j["arm"] == "frozen_base" for j in jobs),
                 "failed_runs": sum(j["status"] == "failed" for j in jobs), "total_runs": 36,
                 "total_trained_runs": 30, "official_test_used": False, "pixel_masks_used": False,
                 "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "jobs": jobs}
        atomic_json(OUTPUT / "status.json", state)
        print(json.dumps({k: v for k, v in state.items() if k != "jobs"}), flush=True)
        if done:
            if state["failed_runs"]:
                raise SystemExit("Refinement runs failed; inspect individual logs")
            summarize()
            state["phase"] = "complete"
            atomic_json(OUTPUT / "status.json", state)
            return
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--protocol", choices=("scattered", "parent_blocked"), default="scattered")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cpu-workers", type=int, default=6)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare_pca(), indent=2))
    elif args.summarize_only:
        print(json.dumps(summarize(), indent=2))
    elif args.arm:
        if not args.output or args.epochs < 1:
            raise ValueError("Specify a new output and positive epoch count")
        train_job(args)
    else:
        if args.cpu_workers < 1 or args.threads < 1:
            raise ValueError("Invalid CPU worker/thread configuration")
        controller(args)


if __name__ == "__main__":
    main()
