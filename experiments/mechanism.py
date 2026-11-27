"""Fixed-horizon, prediction-only mechanism experiments on a fresh inner split."""

import argparse
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn.functional as F

from pmf.encoder import sha256_file
from pmf.prediction import build_predictor
from .features import FeatureSlides, fit_statistics
from .mechanism_data import make_prediction_batch, select
from .train import atomic_json


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/splits/camelyon16_mechanism_v1"
OUTPUT = ROOT / "runs/experiments/mechanism_v1"
SEEDS = (42, 123, 2026)
ARMS = {"scattered": ("parent", "sibling", "parent_sibling", "context_no_xy", "pmf"),
        "parent_blocked": ("parent", "context_no_xy", "pmf")}
OBSERVATION_SEED = 20261116
EPOCHS = 50
QUERIES = 512


def prepare():
    source = ROOT / "data/splits/camelyon16_v1/train.csv"
    if (SPLITS / "protocol.json").exists():
        protocol = json.loads((SPLITS / "protocol.json").read_text())
        if protocol["source_manifest_sha256"] != sha256_file(source):
            raise ValueError("Original development-training manifest changed")
        for name, expected in protocol["manifest_sha256"].items():
            if sha256_file(SPLITS / name) != expected:
                raise ValueError(f"Mechanism split changed: {name}")
        return protocol
    if SPLITS.exists():
        raise ValueError("Partial split directory exists; inspect before retrying")
    frame = pd.read_csv(source)
    assert len(frame) == 216 and (frame.official_split == "development").all()
    assert frame.slide_id.is_unique and frame.md5.is_unique
    strata = frame.center.astype(str) + ":" + frame.lesion_class
    fit, holdout = next(StratifiedShuffleSplit(n_splits=1, test_size=44, random_state=20261116).split(frame, strata))
    SPLITS.mkdir(parents=True)
    manifests = {}
    counts = {}
    for name, index in (("fit", fit), ("holdout", holdout)):
        subset = frame.iloc[index].sort_values("slide_id").reset_index(drop=True)
        path = SPLITS / (name + ".csv")
        subset.to_csv(path, index=False)
        manifests[path.name] = sha256_file(path)
        counts[name] = {"slides": len(subset), "positive": int(subset.binary_label.sum()),
                        "strata": subset.groupby(["center", "lesion_class"]).size().to_dict()}
        counts[name]["strata"] = {f"{c}:{s}": int(n) for (c, s), n in counts[name]["strata"].items()}
    assert not set(frame.iloc[fit].slide_id) & set(frame.iloc[holdout].slide_id)
    protocol = {"source_manifest_sha256": sha256_file(source), "manifest_sha256": manifests,
                "split_seed": 20261116, "counts": counts,
                "split_unit": "slide; patient independence not established",
                "prior_54_validation_slides_used": False, "official_test_used": False,
                "pixel_masks_used": False, "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(SPLITS / "protocol.json", protocol)
    return protocol


@torch.no_grad()
def evaluate(model, slides, stats, device, protocol, output):
    model.eval()
    rows, audits = [], []
    query_folder = output / "query_errors"
    query_folder.mkdir(exist_ok=True)
    for slide in slides.slides:
        selection = select(slide, protocol, OBSERVATION_SEED, 0, "mechanism_holdout", target_count=QUERIES)
        batch, target, siblings, audit = make_prediction_batch(slide, selection, stats, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            predicted = model(batch)
        predicted = predicted.float()
        error = (predicted - target).square().mean(-1)[0].cpu().numpy()
        cosine = F.cosine_similarity(predicted, target, dim=-1)[0].cpu().numpy()
        raw_prediction = predicted * stats["high_std"] + stats["high_mean"]
        raw_target = target * stats["high_std"] + stats["high_mean"]
        raw_cosine = F.cosine_similarity(raw_prediction, raw_target, dim=-1)[0].cpu().numpy()
        assert np.isfinite(error).all() and np.isfinite(cosine).all()
        siblings = siblings.numpy()
        record = {"slide_id": slide["slide_id"], "queries": len(error), "mse": float(error.mean()),
                  "standardized_cosine": float(cosine.mean()), "raw_cosine": float(raw_cosine.mean()),
                  "constant_zero_mse": float(target.square().mean()),
                  "raw_sibling_mean_mse": float((batch["sibling_mean"] - target).square().mean())}
        for name, selected in (("zero_sibling", siblings == 0), ("one_plus_sibling", siblings > 0)):
            record[name + "_count"] = int(selected.sum())
            record[name + "_mse"] = float(error[selected].mean()) if selected.any() else None
        rows.append(record)
        audits.append({"slide_id": slide["slide_id"], **audit})
        np.savez_compressed(query_folder / (slide["slide_id"] + ".npz"),
                            query_indices=selection[1], observed_siblings=siblings,
                            mse=error, standardized_cosine=cosine, raw_cosine=raw_cosine)
    pd.DataFrame(rows).to_csv(output / "holdout_per_slide.csv", index=False)
    atomic_json(output / "holdout_observation_audit.json", audits)
    return {"slides": len(rows), "mse": float(np.mean([r["mse"] for r in rows])),
            "standardized_cosine": float(np.mean([r["standardized_cosine"] for r in rows])),
            "raw_cosine": float(np.mean([r["raw_cosine"] for r in rows])),
            "observed_high_tiles": sum(a["observed_count"] for a in audits),
            "candidate_high_tiles": sum(a["total_candidates"] for a in audits),
            "unused_budget": sum(a["unused_budget"] for a in audits),
            "zero_sibling_queries": sum(a["zero_sibling_queries"] for a in audits)}


def train_job(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        # Bound this experiment's allocator while other work may share the server.
        torch.cuda.set_per_process_memory_fraction(.15, device)
    protocol = prepare()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "experiment.json").exists():
        raise ValueError("Existing mechanism run; choose a new output")
    fit = FeatureSlides(SPLITS / "fit.csv")
    stats_cpu = fit_statistics(fit, SPLITS / "feature_statistics")
    stats = {k: v.to(device) for k, v in stats_cpu.items()}
    model = build_predictor(args.arm).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    spec = {**vars(args), "fit_slides": len(fit), "holdout_slides": protocol["counts"]["holdout"]["slides"],
            "manifest_sha256": protocol["manifest_sha256"], "statistics_sha256": sha256_file(SPLITS / "feature_statistics.npz"),
            "parameters": sum(p.numel() for p in model.parameters()), "epochs": args.epochs,
            "lr": 3e-4, "weight_decay": 1e-4, "accumulate": 4, "budget": .2,
            "mixed_precision": "BF16 forward; FP32 feature loss",
            "target_queries": QUERIES, "observation_seed": OBSERVATION_SEED,
            "checkpoint_rule": "final fixed epoch; no holdout-based selection or early stopping",
            "supervision": "fit-partition frozen embeddings only; no slide loss or masks",
            "source_sha256": {name: sha256_file(ROOT / name) for name in (
                "pmf/prediction.py", "experiments/mechanism.py", "experiments/mechanism_data.py")},
            "reused_pmf_checkpoint": False, "prior_54_validation_slides_used": False,
            "official_test_used": False, "pixel_masks_used": False,
            "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(output / "experiment.json", spec)
    start = time.perf_counter()
    steps = 0
    try:
        for epoch in range(args.epochs):
            warmup = min(5, max(1, args.epochs // 5))
            progress = max(0., (epoch - warmup) / max(1, args.epochs - warmup))
            lr = 3e-4 * min(1., (epoch + 1) / warmup) * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            order = np.random.default_rng(args.seed + epoch).permutation(len(fit))
            losses = []
            optimizer.zero_grad(set_to_none=True)
            for step, index in enumerate(order):
                slide = fit.slides[int(index)]
                selection = select(slide, args.protocol, OBSERVATION_SEED, epoch, "mechanism_fit", target_count=QUERIES)
                batch, target, _, _ = make_prediction_batch(slide, selection, stats, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    prediction = model(batch)
                    loss = (prediction.float() - target).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite mechanism loss")
                group_size = min(4, len(fit) - (step // 4) * 4)
                (loss / group_size).backward()
                if (step + 1) % 4 == 0 or step + 1 == len(fit):
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    if not torch.isfinite(norm):
                        raise ValueError("Nonfinite mechanism gradient")
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
                losses.append(loss.item())
            record = {"status": "running", "epoch": epoch + 1, "fit_mse": float(np.mean(losses)),
                      "learning_rate": lr, "optimizer_steps": steps, "holdout_evaluated": False,
                      "seconds": time.perf_counter() - start}
            with (output / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
            atomic_json(output / "state.json", record)
            print(json.dumps(record), flush=True)
        training_seconds = time.perf_counter() - start
        torch.save({"model": model.state_dict(), "statistics": stats_cpu, "specification": spec}, output / "final.pt")
        # The holdout is loaded/evaluated only after the fixed-horizon model is saved.
        holdout = FeatureSlides(SPLITS / "holdout.csv")
        values = evaluate(model, holdout, stats, device, args.protocol, output)
        result = {"status": "complete", "protocol": args.protocol, "arm": args.arm, "seed": args.seed,
                  "fit_final_mse": record["fit_mse"], "holdout": values, "epochs": args.epochs,
                  "optimizer_steps": steps, "training_seconds": training_seconds,
                  "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                  "official_test_used": False, "pixel_masks_used": False,
                  "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        atomic_json(output / "results.json", result)
        atomic_json(output / "state.json", result)
        print(json.dumps(result), flush=True)
    except Exception as exc:
        atomic_json(output / "state.json", {"status": "failed", "error": repr(exc)})
        raise


def summarize():
    rows, frames, reference_audits = [], {}, {}
    split = prepare()
    for protocol, arms in ARMS.items():
        for arm in arms:
            for seed in SEEDS:
                directory = OUTPUT / f"{protocol}_{arm}_s{seed}"
                result = json.loads((directory / "results.json").read_text())
                spec = json.loads((directory / "experiment.json").read_text())
                assert result["status"] == "complete" and result["epochs"] == EPOCHS
                assert spec["manifest_sha256"] == split["manifest_sha256"]
                assert spec["reused_pmf_checkpoint"] is False and spec["official_test_used"] is False
                audit = json.loads((directory / "holdout_observation_audit.json").read_text())
                if protocol not in reference_audits:
                    reference_audits[protocol] = audit
                assert audit == reference_audits[protocol], "Unpaired observations/queries"
                assert all(a["observed_count"] <= a["budget_limit"] for a in audit)
                if protocol == "parent_blocked":
                    assert all(a["zero_sibling_queries"] == a["query_count"] for a in audit)
                frame = pd.read_csv(directory / "holdout_per_slide.csv").set_index("slide_id").sort_index()
                assert abs(frame.mse.mean() - result["holdout"]["mse"]) < 1e-9
                frames[(protocol, arm, seed)] = frame
                rows.append({"protocol": protocol, "arm": arm, "seed": seed,
                             "mse": result["holdout"]["mse"],
                             "zero_sibling_mse": float(frame.zero_sibling_mse.mean()),
                             "one_plus_sibling_mse": float(frame.one_plus_sibling_mse.mean()) if frame.one_plus_sibling_count.sum() else None,
                             "standardized_cosine": result["holdout"]["standardized_cosine"],
                             "raw_cosine": result["holdout"]["raw_cosine"],
                             "parameters": spec["parameters"], "training_seconds": result["training_seconds"],
                             "peak_vram_bytes": result["peak_allocated_vram_bytes"]})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    aggregates = []
    for (protocol, arm), group in frame.groupby(["protocol", "arm"], sort=False):
        row = {"protocol": protocol, "arm": arm, "seeds": len(group), "parameters": int(group.parameters.iloc[0])}
        for metric in ("mse", "zero_sibling_mse", "one_plus_sibling_mse", "standardized_cosine", "raw_cosine", "training_seconds"):
            row[metric + "_mean"] = float(group[metric].mean()) if group[metric].notna().any() else None
            row[metric + "_sd"] = float(group[metric].std(ddof=1)) if group[metric].notna().any() else None
        aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(OUTPUT / "summary.csv", index=False)
    effects = []
    rng = np.random.default_rng(20261116)
    for protocol, arms in ARMS.items():
        for control in (arm for arm in arms if arm != "pmf"):
            for metric in ("mse", "zero_sibling_mse"):
                per_seed = []
                for seed in SEEDS:
                    a, b = frames[(protocol, control, seed)], frames[(protocol, "pmf", seed)]
                    assert a.index.equals(b.index)
                    per_seed.append((a[metric] - b[metric]).to_numpy())
                differences = np.stack(per_seed)
                paired = differences.mean(0)
                assert np.isfinite(paired).all()
                indices = rng.integers(0, len(paired), size=(10000, len(paired)))
                boot = paired[indices].mean(1)
                effects.append({"protocol": protocol, "control": control, "metric": metric,
                                "estimand": "control minus PMF slide-balanced error; positive favors PMF",
                                "mean_difference": float(paired.mean()),
                                "slide_bootstrap_95_interval": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                                "per_seed_mean_difference": {str(seed): float(differences[i].mean()) for i, seed in enumerate(SEEDS)},
                                "positive_seeds": int((differences.mean(1) > 0).sum()), "slides": len(paired)})
    summary = {"status": "complete", "trained_runs": len(rows), "fit_slides": split["counts"]["fit"]["slides"],
               "holdout_slides": split["counts"]["holdout"]["slides"], "epochs_per_run": EPOCHS,
               "official_test_used": False, "pixel_masks_used": False,
               "holdout_used_for_checkpoint_selection": False, "paired_audits_verified": True,
               "aggregates": aggregates, "paired_effects": effects,
               "limitations": ["Slide-bootstrap intervals are conditional on this split and the three seeds; patient independence is unknown.",
                               "Mechanism holdout comes from the original development-training split; no external validation.",
                               "Feature-error improvement does not establish tumor information preservation or clinical benefit.",
                               "Parent blocking removes same-parent interpolation, not all adjacent-parent information.",
                               "Same optimization steps and target access; parameter counts/FLOPs differ across local and contextual controls.",
                               "Bootstrap intervals are descriptive and are not adjusted for multiple comparisons.",
                               "Other GPU jobs may share the server; training time is not deployment latency."],
               "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(OUTPUT / "summary.json", summary)
    return summary


def controller(args):
    protocol = prepare()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUTPUT / "plan.json").exists():
        raise ValueError("Mechanism plan exists; inspect status before relaunching")
    jobs = [{"name": f"{protocol}_{arm}_s{seed}", "protocol": protocol, "arm": arm, "seed": seed,
             "status": "queued", "output": str(OUTPUT / f"{protocol}_{arm}_s{seed}")}
            for protocol, arms in ARMS.items() for seed in SEEDS for arm in arms]
    atomic_json(OUTPUT / "plan.json", {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "split": protocol, "epochs": EPOCHS, "queries": QUERIES, "budget": .2, "seeds": SEEDS,
        "gpus": args.gpus, "cpu_workers": args.cpu_workers, "threads_per_worker": args.threads,
        "official_test_used": False, "pixel_masks_used": False,
        "primary_estimand": "Slide-balanced paired feature MSE difference against PMF; zero-sibling and all-query strata",
        "selection": "Fixed final epoch; holdout evaluated only after model is saved",
        "source_sha256": {name: sha256_file(ROOT / name) for name in (
            "experiments/mechanism.py", "experiments/mechanism_data.py", "pmf/prediction.py", "pmf/model.py")},
        "jobs": jobs})
    slots = [{"slot": f"gpu{gpu}", "device": f"cuda:{gpu}", "gpu": gpu} for gpu in args.gpus]
    slots += [{"slot": f"cpu{index}", "device": "cpu", "gpu": "CPU"} for index in range(args.cpu_workers)]
    active = {}
    while True:
        for name, process in list(active.items()):
            code = process.poll()
            if code is not None:
                job = next(j for j in jobs if j["name"] == name)
                job.update(status="complete" if code == 0 and (Path(job["output"]) / "results.json").exists() else "failed", returncode=code)
                del active[name]
        used = {j["slot"] for j in jobs if j["status"] == "running"}
        for slot in slots:
            if slot["slot"] in used:
                continue
            job = next((j for j in jobs if j["status"] == "queued"), None)
            if job is None:
                break
            output = Path(job["output"])
            output.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-m", "experiments.mechanism", "--arm", job["arm"],
                       "--protocol", job["protocol"], "--seed", str(job["seed"]), "--device", slot["device"],
                       "--threads", str(args.threads),
                       "--output", str(output)]
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS="1",
                       PYTHONWARNINGS="ignore::FutureWarning", PYTHONUNBUFFERED="1")
            with (output / "console.log").open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", **slot, pid=process.pid, command=command)
            active[job["name"]] = process
        done = all(j["status"] in ("complete", "failed") for j in jobs)
        state = {"phase": "training" if not done else "complete_with_failures" if any(j["status"] == "failed" for j in jobs) else "aggregating",
                 "controller_pid": os.getpid(), "complete_runs": sum(j["status"] == "complete" for j in jobs),
                 "failed_runs": sum(j["status"] == "failed" for j in jobs), "total_new_runs": len(jobs),
                 "official_test_used": False, "pixel_masks_used": False,
                 "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "jobs": jobs}
        atomic_json(OUTPUT / "status.json", state)
        print(json.dumps({k: v for k, v in state.items() if k != "jobs"}), flush=True)
        if done:
            if state["failed_runs"]:
                raise SystemExit("Mechanism runs failed; inspect individual logs")
            summarize()
            state["phase"] = "complete"
            atomic_json(OUTPUT / "status.json", state)
            return
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--arm", choices=sorted(set(sum((list(a) for a in ARMS.values()), []))))
    parser.add_argument("--protocol", choices=list(ARMS), default="scattered")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output")
    parser.add_argument("--gpus", nargs="*", type=int, default=[])
    parser.add_argument("--cpu-workers", type=int, default=4)
    args = parser.parse_args()
    if args.prepare_only:
        print(json.dumps(prepare(), indent=2))
    elif args.summarize_only:
        print(json.dumps(summarize(), indent=2))
    elif args.arm:
        if not args.output or args.epochs < 1:
            raise ValueError("Specify a new output and positive epoch count")
        train_job(args)
    else:
        if (len(set(args.gpus)) != len(args.gpus) or any(g < 0 for g in args.gpus)
                or args.cpu_workers < 0 or not (args.gpus or args.cpu_workers) or args.threads < 1):
            raise ValueError("GPU indices must be distinct and nonnegative")
        controller(args)


if __name__ == "__main__":
    main()
