"""Controlled source-separated residual readout experiments on cached PMF features."""

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

from pmf.anchored_readout import AnchoredReadout
from pmf.encoder import sha256_file
from .anchored_data import (ARMS, HEAD_SEEDS, OUTPUT, PREDICTOR_SEED, REFERENCE_SEED,
                            load_rows, moments, prepare_references, reference_predictions)
from .mechanism import ROOT, prepare
from .refinement import tensor_hash
from .train import atomic_json
from .utility import SOURCES as LEGACY_SOURCES
from .utility_data import OUTPUT as SOURCE, PROTOCOLS, shared_index
from .utility_metrics import bootstrap_seedmean_auc, classification_metrics


EPOCHS = 30
CONFIG = {"feature_dim": 768, "context_dim": 128, "hidden_dim": 128,
          "attention_dim": 64, "dropout": .25, "correction_limit": 3.}
NEW_SOURCES = ("pmf/anchored_readout.py", "experiments/anchored_data.py", "experiments/anchored_readout.py")
PAIRS = (("global_residual", "observed_adapter"), ("global_residual", "mean_query"),
         ("global_residual", "local_residual"), ("global_residual", "global_raw"),
         ("local_residual", "observed_adapter"), ("observed_adapter", "reference"),
         ("mean_query", "reference"), ("global_residual", "reference"))


def folder(protocol, arm, seed):
    return OUTPUT / f"{protocol}_{arm}_h{seed}"


def setup(seed, device):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device(device)


def materialize(rows, device):
    for row in rows:
        row["inputs"] = tuple(value.to(device) for value in row["inputs"])
    return rows


def score_frame(frame):
    result = classification_metrics(frame)
    # Logits retain ranking when the sigmoid saturates in finite precision.
    result["auroc"] = float(roc_auc_score(frame.label, frame.logit))
    result["auprc"] = float(average_precision_score(frame.label, frame.logit))
    for kind in ("micro", "macro"):
        subset = frame[(frame.label == 0) | (frame.lesion_class == kind)]
        result[kind + "_slide_auroc"] = float(roc_auc_score(subset.label, subset.logit))
    return result


@torch.no_grad()
def evaluate(model, rows, device):
    model.eval()
    values = []
    for row in rows:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logit, correction = model.components(*row["inputs"])
        logit, correction = logit.item(), correction.item()
        values.append({"slide_id": row["slide_id"], "label": row["label"], "lesion_class": row["lesion_class"],
                       "logit": logit, "probability": float(1 / (1 + np.exp(-logit))), "correction": correction,
                       "reference_logit": row["inputs"][-1].item(), "readout_tokens": row["inputs"][0].shape[1],
                       "actual_high_tiles": row["audit"]["observed_count"],
                       "observed_indices_sha256": row["audit"]["observed_indices_sha256"],
                       "query_indices_sha256": row["audit"]["query_indices_sha256"]})
    frame = pd.DataFrame(values)
    return score_frame(frame), frame


def worker(args):
    device = setup(args.seed, args.device)
    output = folder(args.protocol, args.arm, args.seed)
    assert not (output / "experiment.json").exists(), "Do not overwrite an existing trial"
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == expected for p, expected in plan["source_sha256"].items())
    fit, predictor_metadata = load_rows(args.protocol, args.arm, "fit")
    mean, scale = moments(fit)
    if args.arm in ("mean_query", "global_raw"):
        mean, scale = torch.zeros_like(mean), torch.ones_like(scale)
    model = AnchoredReadout(mean, scale, **CONFIG).to(device)
    before = tensor_hash(model)
    specification = {"arm": args.arm, "protocol": args.protocol, "head_seed": args.seed,
        "predictor_seed_fixed": PREDICTOR_SEED, "reference_seed_fixed": REFERENCE_SEED,
        "epochs": EPOCHS, "model_config": CONFIG, "plan_sha256": sha256_file(OUTPUT / "plan.json"),
        "source_sha256": plan["source_sha256"], "initial_model_sha256": before,
        "trainable_parameters": sum(p.numel() for p in model.parameters()), "normalization":
        "identity" if args.arm in ("mean_query", "global_raw") else "fit-only equal-slide mean/std, scale floor0.05",
        "predictor_source": predictor_metadata, "official_test_used": False, "pixel_masks_used": False,
        "feature_encoder_updated": False, "predictor_updated": False, "reference_updated": False,
        "actual_high_budget": .2, "device": str(device), "development_only": True,
        "checkpoint_rule": "fixed epoch30; saved before any new-model holdout evaluation"}
    atomic_json(output / "experiment.json", specification)
    fit = materialize(fit, device)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        for row in fit:
            torch.testing.assert_close(model(*row["inputs"]), row["inputs"][-1], atol=0, rtol=0)
    pos = sum(r["label"] for r in fit)
    pos_weight = torch.tensor((len(fit) - pos) / pos, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=.01)
    started, steps = time.perf_counter(), 0
    for epoch in range(EPOCHS):
        lr = 3e-4 * min(1., (epoch + 1) / 3) * (.1 + .45 * (1 + math.cos(math.pi * max(0, epoch - 3) / (EPOCHS - 3))))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses, main_losses, auxiliary_losses, corrections = [], [], [], []
        for position, index in enumerate(np.random.default_rng(args.seed + epoch).permutation(len(fit))):
            row = fit[int(index)]
            target = torch.tensor([float(row["label"])], device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logit, delta = model.components(*row["inputs"])
                main = F.binary_cross_entropy_with_logits(logit, target, pos_weight=pos_weight)
                auxiliary = F.binary_cross_entropy_with_logits(delta, target, pos_weight=pos_weight)
                loss = main + .5 * auxiliary + .01 * delta.square().mean()
            assert torch.isfinite(loss), "Nonfinite objective"
            (loss / min(4, len(fit) - (position // 4) * 4)).backward()
            if (position + 1) % 4 == 0 or position + 1 == len(fit):
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            losses.append(loss.item())
            main_losses.append(main.item())
            auxiliary_losses.append(auxiliary.item())
            corrections.append(delta.square().mean().item())
        record = {"status": "training", "epoch": epoch + 1, "steps": steps, "learning_rate": lr,
                  "loss": float(np.mean(losses)), "reference_plus_delta_bce": float(np.mean(main_losses)),
                  "auxiliary_delta_bce": float(np.mean(auxiliary_losses)), "mean_delta_squared": float(np.mean(corrections)),
                  "seconds": time.perf_counter() - started, "holdout_evaluated": False}
        with (output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        atomic_json(output / "state.json", record)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    assert tensor_hash(model) != before
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "specification": specification}, output / "final.pt")
    fit_metrics, fit_frame = evaluate(model, fit, device)
    fit_frame.to_csv(output / "fit_predictions.csv", index=False)
    del fit
    holdout, _ = load_rows(args.protocol, args.arm, "holdout")
    holdout = materialize(holdout, device)
    metrics, frame = evaluate(model, holdout, device)
    frame.to_csv(output / "holdout_predictions.csv", index=False)
    result = {"status": "complete", "protocol": args.protocol, "arm": args.arm, "head_seed": args.seed,
              "epochs": EPOCHS, "optimizer_steps": steps, "training_seconds": seconds,
              "fit": fit_metrics, "holdout": metrics, "official_test_used": False, "pixel_masks_used": False,
              "initial_reference_replays": len(fit_frame), "checkpoint_sha256": sha256_file(output / "final.pt")}
    atomic_json(output / "results.json", result)
    atomic_json(output / "state.json", result)


def summarize():
    frames, records = {}, []
    for protocol in PROTOCOLS:
        reference = pd.DataFrame(reference_predictions(protocol, "holdout")).set_index("slide_id").sort_index()
        for seed in HEAD_SEEDS:
            frames[protocol, "reference", seed] = reference
            records.append({"protocol": protocol, "arm": "reference", "head_seed": seed,
                            **score_frame(reference.reset_index()), "training_seconds": 0.})
        for arm in ARMS:
            for seed in HEAD_SEEDS:
                result = json.loads((folder(protocol, arm, seed) / "results.json").read_text())
                assert result["status"] == "complete"
                frame = pd.read_csv(folder(protocol, arm, seed) / "holdout_predictions.csv").set_index("slide_id").sort_index()
                assert frame.index.equals(reference.index) and np.array_equal(frame.label, reference.label)
                frames[protocol, arm, seed] = frame
                records.append({"protocol": protocol, "arm": arm, "head_seed": seed, **result["holdout"],
                                "fit_auroc": result["fit"]["auroc"], "training_seconds": result["training_seconds"]})
    records = pd.DataFrame(records)
    records.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    aggregated = []
    for (protocol, arm), group in records.groupby(["protocol", "arm"], sort=False):
        aggregated.append({"protocol": protocol, "arm": arm,
            **{metric + suffix: float(getattr(group[metric], op)()) for metric in
               ("auroc", "auprc", "micro_slide_auroc", "macro_slide_auroc", "bce", "training_seconds")
               for suffix, op in (("_mean", "mean"), ("_sd", "std"))}})
    pd.DataFrame(aggregated).to_csv(OUTPUT / "summary.csv", index=False)
    rng, effects = np.random.default_rng(20261117), []
    for protocol in PROTOCOLS:
        ref = frames[protocol, "reference", HEAD_SEEDS[0]]
        pos, neg = np.flatnonzero(ref.label == 1), np.flatnonzero(ref.label == 0)
        pi, ni = rng.integers(0, len(pos), (10000, len(pos))), rng.integers(0, len(neg), (10000, len(neg)))
        boot = {arm: bootstrap_seedmean_auc(np.stack([frames[protocol, arm, s].logit.to_numpy() for s in HEAD_SEEDS]),
                    pos, neg, pi, ni) for arm in ("reference",) + ARMS}
        for candidate, control in PAIRS:
            difference = boot[candidate] - boot[control]
            point = records[(records.protocol == protocol) & (records.arm == candidate)].auroc.mean() - records[
                (records.protocol == protocol) & (records.arm == control)].auroc.mean()
            low, high = np.quantile(difference, [.025, .975])
            effects.append({"protocol": protocol, "candidate": candidate, "control": control,
                            "mean_auc_difference": float(point), "ci95": [float(low), float(high)]})
    atomic_json(OUTPUT / "paired_effects.json", {"effects": effects, "resamples": 10000,
        "unit": "paired development WSI, fixed five head seeds averaged; predictor/reference seed42",
        "patient_independence_known": False, "multiplicity_adjusted": False, "independent_confirmation": False})


def controller(args):
    assert not OUTPUT.exists(), "Experiment exists; inspect its immutable plan before resuming"
    OUTPUT.mkdir(parents=True)
    previous = json.loads((SOURCE / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == h for p, h in previous["source_sha256"].items())
    assert torch.cuda.is_available() and len(args.devices) > 0
    sources = {p: sha256_file(ROOT / p) for p in LEGACY_SOURCES + NEW_SOURCES}
    atomic_json(OUTPUT / "plan.json", {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "question": "Does source-specific normalization/projection and anchored diagnosis help beyond capacity-matched controls?",
        "development_only": True, "same_44_reused_for_prior_diagnosis": True,
        "manifest_sha256": prepare()["manifest_sha256"], "source_sha256": sources, "arms": ARMS,
        "protocols": PROTOCOLS, "head_seeds": HEAD_SEEDS, "predictor_seed_fixed": PREDICTOR_SEED,
        "reference_seed_fixed": REFERENCE_SEED, "epochs": EPOCHS, "config": CONFIG,
        "loss": "BCE(reference+delta) +0.5 BCE(delta) +0.01 mean(delta^2); pos_weight101/71",
        "optimizer": "AdamW3e-4 wd0.01, accumulation4, clip1, warmup3 cosine floor0.1",
        "parameter_selection": "fixed in advance after earlier diagnoses; no new holdout tuning or epoch selection",
        "primary_pairs": PAIRS, "classification_mask_budget": 0., "official_test_used": False,
        "normalization_fit_only": True, "reference_frozen": True, "predictors_frozen": True,
        "auxiliary_loss_reason": "Frozen reference memorized fit labels; direct delta diagnosis supplies nonvanishing training signal.",
        "zero_initialization": "last correction linear only; reference equality at initialization, no trained performance guarantee",
        "controls": "Same registered/trainable parameters; mean has no new image information, effective capacity can differ.",
        "cost_accounting": "New30epochs1290steps per head plus inherited reference50epochs2150steps and predictor training; no end-to-end speed claim",
        "devices": args.devices, "workers": args.workers})
    torch.set_num_threads(8)
    prepare_references(PROTOCOLS)
    jobs = [{"protocol": p, "arm": a, "seed": s, "status": "queued", "output": str(folder(p, a, s))}
            for p in PROTOCOLS for s in HEAD_SEEDS for a in ARMS]
    active, completed_start = {}, time.perf_counter()
    while True:
        for i, process in list(active.items()):
            code = process.poll()
            if code is not None:
                success = code == 0 and (Path(jobs[i]["output"]) / "results.json").exists()
                jobs[i].update(status="complete" if success else "failed", returncode=code)
                del active[i]
        for i, job in enumerate(jobs):
            if len(active) >= args.workers:
                break
            if job["status"] != "queued":
                continue
            output = Path(job["output"])
            output.mkdir()
            device = args.devices[i % len(args.devices)]
            command = [sys.executable, "-m", "experiments.anchored_readout", "--worker", "--protocol", job["protocol"],
                       "--arm", job["arm"], "--seed", str(job["seed"]), "--device", device]
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore::FutureWarning")
            with (output / "console.log").open("w") as log:
                active[i] = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", pid=active[i].pid, device=device)
        done = all(j["status"] in ("complete", "failed") for j in jobs)
        failed = sum(j["status"] == "failed" for j in jobs)
        atomic_json(OUTPUT / "status.json", {"phase": "complete_with_failures" if done and failed else "complete" if done else "training",
            "complete_runs": sum(j["status"] == "complete" for j in jobs), "failed_runs": failed,
            "elapsed_seconds": time.perf_counter() - completed_start, "jobs": jobs})
        if done:
            assert not failed, "A readout trial failed; do not summarize partial results"
            summarize()
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="scattered")
    parser.add_argument("--arm", choices=ARMS, default="global_residual")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    worker(args) if args.worker else controller(args)


if __name__ == "__main__":
    main()
