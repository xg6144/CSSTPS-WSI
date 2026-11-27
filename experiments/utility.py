"""Fixed-horizon slide-classification tests of frozen feature completion."""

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
import torch
import torch.nn.functional as F

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .mechanism import ROOT, SEEDS, SPLITS, prepare
from .refinement import tensor_hash
from .train import atomic_json
from .utility_data import (ARMS, OUTPUT, PREDICTORS, PROTOCOLS, cache_directory, cache_predictor,
                           load_classifier_rows, prepare_shared, shared_index, source_metadata)
from .utility_metrics import bootstrap_seedmean_auc, classification_metrics


EPOCHS = 50
HEAD = {"feature_dim": 768, "hidden_dim": 128, "attention_dim": 64}
SOURCES = ("pmf/utility.py", "pmf/prediction.py", "pmf/refinement.py", "pmf/model.py",
           "experiments/utility.py", "experiments/utility_data.py", "experiments/utility_metrics.py",
           "experiments/refinement.py", "experiments/refinement_models.py", "experiments/mechanism_data.py",
           "experiments/features.py", "experiments/mechanism.py")
PAIRS = tuple((arm, "observed_only") for arm in ARMS if arm != "observed_only") + (
    ("global_residual", "local_continue"), ("global_residual", "local_residual"),
    ("global_residual", "old_pmf"), ("global_residual", "global_residual_no_coords"),
    ("global_residual_no_coords", "local_continue"), ("global_residual_no_coords", "local_residual"),
    ("global_residual_no_coords", "old_pmf"), ("pca_head", "old_pmf"))


@torch.no_grad()
def evaluate_head(model, rows, arm):
    model.eval()
    predictions = []
    for row in rows:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logit = model(*row["inputs"]).float()
        audit = row["audit"]
        extra = audit["query_count"] if arm == "oracle_query" else 0
        predictions.append({"slide_id": row["slide_id"], "label": row["label"],
                            "lesion_class": row["lesion_class"], "probability": float(logit.sigmoid().item()),
                            "observed_count": audit["observed_count"],
                            "query_tokens_used": 0 if arm == "observed_only" else audit["query_count"],
                            "actual_high_tiles": audit["observed_count"] + extra,
                            "budget_limit": audit["budget_limit"], "total_candidates": audit["total_candidates"],
                            "observed_indices_sha256": audit["observed_indices_sha256"],
                            "query_indices_sha256": audit["query_indices_sha256"]})
    frame = pd.DataFrame(predictions)
    return classification_metrics(frame), frame


def train_head(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "experiment.json").exists():
        raise ValueError("Existing utility head; inspect before retrying")
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / path) == expected for path, expected in plan["source_sha256"].items())
    fit, cache_meta = load_classifier_rows(args.protocol, args.arm, args.seed, "fit")
    model = UtilityAttentionClassifier(**HEAD)
    before = tensor_hash(model)
    positives = sum(row["label"] for row in fit)
    weight = torch.tensor((len(fit) - positives) / positives)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    spec = {"arm": args.arm, "protocol": args.protocol, "seed": args.seed, "epochs": EPOCHS,
            "head_config": HEAD, "head_initial_sha256": before,
            "head_parameters": sum(p.numel() for p in model.parameters()),
            "manifest_sha256": prepare()["manifest_sha256"],
            "shared_index_sha256": sha256_file(OUTPUT / "shared/index.json"),
            "source_sha256": plan["source_sha256"], "predictor_cache": cache_meta,
            "budget": .2, "query_count": 512, "queries_per_slide_are_fixed_subset": True,
            "query_source": "none" if args.arm == "observed_only" else "actual held-out high features, higher acquisition budget" if args.arm == "oracle_query" else "frozen predicted high features",
            "optimizer": "AdamW3e-4 wd1e-4 accumulation4 clipping1 warmup5 cosine; weighted BCE",
            "positive_weight_fit_only": float(weight), "mixed_precision": "CPU BF16 forward, FP32 pooling/BCE",
            "threads": args.threads, "fit_slides": len(fit), "fit_positive": positives,
            "checkpoint_rule": "fixed final50; no holdout evaluation until saved checkpoint",
            "predictor_updated": False, "feature_encoder_updated": False,
            "development_only": True, "official_test_used": False, "pixel_masks_used": False}
    atomic_json(output / "experiment.json", spec)
    started, steps = time.perf_counter(), 0
    try:
        for epoch in range(EPOCHS):
            progress = max(0., (epoch - 5) / (EPOCHS - 5))
            lr = 3e-4 * min(1., (epoch + 1) / 5) * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for position, index in enumerate(np.random.default_rng(args.seed + epoch).permutation(len(fit))):
                row = fit[int(index)]
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    logit = model(*row["inputs"]).float()
                    label = torch.tensor([float(row["label"])])
                    loss = F.binary_cross_entropy_with_logits(logit, label, pos_weight=weight)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite classification loss")
                size = min(4, len(fit) - (position // 4) * 4)
                (loss / size).backward()
                if (position + 1) % 4 == 0 or position + 1 == len(fit):
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    if not torch.isfinite(norm):
                        raise ValueError("Nonfinite classification gradient")
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
                losses.append(loss.item())
            record = {"status": "running", "phase": "classification", "epoch": epoch + 1,
                      "fit_weighted_bce": float(np.mean(losses)), "optimizer_steps": steps,
                      "learning_rate": lr, "seconds": time.perf_counter() - started,
                      "holdout_evaluated": False}
            with (output / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
            atomic_json(output / "state.json", record)
            print(json.dumps(record), flush=True)
        training_seconds = time.perf_counter() - started
        assert tensor_hash(model) != before
        torch.save({"model": model.state_dict(), "specification": spec}, output / "final.pt")
        fit_result, fit_frame = evaluate_head(model, fit, args.arm)
        fit_frame.to_csv(output / "fit_predictions.csv", index=False)
        del fit
        holdout, _ = load_classifier_rows(args.protocol, args.arm, args.seed, "holdout")
        metrics, frame = evaluate_head(model, holdout, args.arm)
        frame.to_csv(output / "holdout_predictions.csv", index=False)
        result = {"status": "complete", "arm": args.arm, "protocol": args.protocol, "seed": args.seed,
                  "epochs": EPOCHS, "optimizer_steps": steps, "training_seconds": training_seconds,
                  "fit_final_weighted_bce": record["fit_weighted_bce"], "fit": fit_result, "holdout": metrics,
                  "model_changed": True, "predictor_updated": False,
                  "actual_high_tiles_holdout": int(frame.actual_high_tiles.sum()),
                  "query_tokens_used_holdout": int(frame.query_tokens_used.sum()),
                  "official_test_used": False, "pixel_masks_used": False,
                  "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        atomic_json(output / "results.json", result)
        atomic_json(output / "state.json", result)
        print(json.dumps(result), flush=True)
    except Exception as exc:
        atomic_json(output / "state.json", {"status": "failed", "error": repr(exc)})
        raise


def summarize():
    records, frames = [], {}
    for protocol in PROTOCOLS:
        for arm in ARMS:
            for seed in SEEDS:
                folder = OUTPUT / f"{protocol}_{arm}_s{seed}"
                result = json.loads((folder / "results.json").read_text())
                assert result["status"] == "complete"
                frame = pd.read_csv(folder / "holdout_predictions.csv").set_index("slide_id").sort_index()
                frames[(protocol, arm, seed)] = frame
                records.append({"protocol": protocol, "arm": arm, "seed": seed,
                                **result["holdout"], "fit_auroc": result["fit"]["auroc"],
                                "head_training_seconds": result["training_seconds"],
                                "actual_high_tiles_holdout": result["actual_high_tiles_holdout"]})
    pd.DataFrame(records).to_csv(OUTPUT / "per_seed_results.csv", index=False)
    aggregates = []
    for (protocol, arm), group in pd.DataFrame(records).groupby(["protocol", "arm"], sort=False):
        row = {"protocol": protocol, "arm": arm, "seeds": len(group)}
        for name in ("auroc", "auprc", "micro_slide_auroc", "macro_slide_auroc", "macro_f1_at_0p5", "bce", "fit_auroc", "head_training_seconds"):
            row[name + "_mean"] = float(group[name].mean())
            row[name + "_sd"] = float(group[name].std(ddof=1))
        aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(OUTPUT / "summary.csv", index=False)
    effects, rng = [], np.random.default_rng(20261117)
    for protocol in PROTOCOLS:
        reference = frames[(protocol, "observed_only", SEEDS[0])]
        y = reference.label.to_numpy()
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        pos_samples = rng.integers(0, len(positive), size=(10000, len(positive)))
        neg_samples = rng.integers(0, len(negative), size=(10000, len(negative)))
        estimates, bootstraps = {}, {}
        for arm in ARMS:
            probability = []
            for seed in SEEDS:
                f = frames[(protocol, arm, seed)]
                assert f.index.equals(reference.index) and np.array_equal(f.label, y)
                assert np.array_equal(f.observed_indices_sha256, reference.observed_indices_sha256)
                assert np.array_equal(f.query_indices_sha256, reference.query_indices_sha256)
                probability.append(f.probability.to_numpy())
            probability = np.stack(probability)
            estimates[arm] = np.asarray([classification_metrics(frames[(protocol, arm, seed)].reset_index())["auroc"] for seed in SEEDS])
            bootstraps[arm] = bootstrap_seedmean_auc(probability, positive, negative, pos_samples, neg_samples)
        for candidate, control in PAIRS:
            difference = estimates[candidate] - estimates[control]
            boot = bootstraps[candidate] - bootstraps[control]
            effects.append({"protocol": protocol, "candidate": candidate, "control": control,
                            "metric": "slide_auroc", "mean_difference": float(difference.mean()),
                            "stratified_slide_bootstrap_95_interval": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                            "positive_seeds": int((difference > 0).sum()),
                            "per_seed_mean_difference": {str(seed): float(difference[i]) for i, seed in enumerate(SEEDS)}})
    result = {"status": "complete", "trained_heads": 54, "frozen_predictor_caches": 42,
              "fit_slides": 172, "development_holdout_slides": 44, "aggregates": aggregates,
              "estimand": "candidate minus control AUROC, averaged over paired seeds; positive favors candidate",
              "paired_effects": effects, "official_test_used": False, "pixel_masks_used": False,
              "limitations": ["Same44 development slides already informed architecture and analysis; not independent confirmation.",
                              "This fixed-view probe adds only512 hidden query tokens, not complete whole-slide high-resolution imputation.",
                              "Oracle-query control acquires512 additional real high-resolution tiles and exceeds the20percent budget.",
                              "Frozen completion adds representations, not new observed image information; every arm uses a separately trained common head.",
                              "Slide bootstrap conditions on three coupled predictor/head seeds; patient independence unknown and multiplicity unadjusted.",
                              "Micro subgroup AUROC is a slide-classification metric, not lesion-level FROC or segmentation.",
                              "No full-scan100percent reference or raw WSI end-to-end latency in this probe."],
              "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(OUTPUT / "summary.json", result)
    return result


def run_stage(jobs, stage, args, cache_jobs, head_jobs):
    active = {}
    while True:
        for name, process in list(active.items()):
            code = process.poll()
            if code is not None:
                job = next(j for j in jobs if j["name"] == name)
                ok = code == 0 and (Path(job["output"]) / "results.json").exists()
                job.update(status="complete" if ok else "failed", returncode=code)
                del active[name]
        used = {job["slot"] for job in jobs if job["status"] == "running"}
        for index in range(args.cpu_workers):
            slot = f"cpu{index}"
            if slot in used:
                continue
            job = next((j for j in jobs if j["status"] == "queued"), None)
            if job is None:
                break
            folder = Path(job["output"])
            folder.mkdir(parents=True, exist_ok=True)
            command = [sys.executable, "-m", "experiments.utility", "--mode", stage,
                       "--protocol", job["protocol"], "--arm", job["arm"], "--seed", str(job["seed"]),
                       "--threads", str(args.threads), "--output", str(folder)]
            env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                       OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore::FutureWarning")
            with (folder / "console.log").open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", slot=slot, device="cpu", gpu="CPU", pid=process.pid)
            active[job["name"]] = process
        state = {"phase": stage, "controller_pid": os.getpid(),
                 "complete_runs": sum(j["status"] == "complete" for j in head_jobs), "total_runs": 54,
                 "complete_cache_runs": sum(j["status"] == "complete" for j in cache_jobs), "total_cache_runs": 42,
                 "failed_runs": sum(j["status"] == "failed" for j in cache_jobs + head_jobs),
                 "jobs": head_jobs, "cache_jobs": cache_jobs, "official_test_used": False, "pixel_masks_used": False,
                 "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        atomic_json(OUTPUT / "status.json", state)
        print(json.dumps({k: v for k, v in state.items() if k not in ("jobs", "cache_jobs")}), flush=True)
        if all(job["status"] in ("complete", "failed") for job in jobs):
            if state["failed_runs"]:
                state["phase"] = "complete_with_failures"
                atomic_json(OUTPUT / "status.json", state)
                raise SystemExit("Utility jobs failed; inspect logs")
            return state
        time.sleep(10)


def controller(args):
    torch.set_num_threads(args.threads)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUTPUT / "plan.json").exists():
        raise ValueError("Utility plan already exists; inspect before restarting")
    for name in ("mechanism_v1", "refinement_v1"):
        previous = ROOT / "runs/experiments" / name
        assert json.loads((previous / "verification.json").read_text())["status"] == "passed"
        for path, expected in json.loads((previous / "plan.json").read_text())["source_sha256"].items():
            assert sha256_file(ROOT / path) == expected
    cache_jobs = [{"name": f"{p}_{a}_s{s}", "protocol": p, "arm": a, "seed": s,
                   "output": str(cache_directory(p, a, s)), "status": "queued"}
                  for p in PROTOCOLS for s in SEEDS for a in PREDICTORS]
    head_jobs = [{"name": f"{p}_{a}_s{s}", "protocol": p, "arm": a, "seed": s,
                  "output": str(OUTPUT / f"{p}_{a}_s{s}"), "status": "queued"}
                 for p in PROTOCOLS for s in SEEDS for a in ARMS]
    plan = {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_sha256": {name: sha256_file(ROOT / name) for name in SOURCES},
            "split": prepare(), "head_config": HEAD, "epochs": EPOCHS, "new_optimizer_steps_per_head": 2150,
            "cpu_workers": args.cpu_workers, "threads": args.threads, "budget": .2, "queries": 512,
            "arms": ARMS, "seeds": SEEDS, "protocols": PROTOCOLS, "head_jobs": head_jobs, "cache_jobs": cache_jobs,
            "predictor_sources": {j["name"]: source_metadata(j["protocol"], j["arm"], j["seed"]) for j in cache_jobs},
            "planned_auroc_pairs": PAIRS, "primary_metric": "slide AUROC",
            "secondary_metrics": ["AUPRC", "micro/macro slide AUROC", "macro F1/sensitivity/specificity at fixed0.5"],
            "checkpoint_rule": "final50, no holdout selection", "fixed_view": True,
            "oracle_note": "512 additional real high tiles; higher acquisition budget, reference only",
            "development_only": True, "official_test_used": False, "pixel_masks_used": False}
    atomic_json(OUTPUT / "plan.json", plan)
    atomic_json(OUTPUT / "status.json", {"phase": "preparing_shared", "complete_runs": 0, "total_runs": 54,
                                        "complete_cache_runs": 0, "total_cache_runs": 42, "failed_runs": 0,
                                        "jobs": head_jobs, "cache_jobs": cache_jobs})
    prepare_shared()
    run_stage(cache_jobs, "cache", args, cache_jobs, head_jobs)
    state = run_stage(head_jobs, "classify", args, cache_jobs, head_jobs)
    state["phase"] = "aggregating"
    atomic_json(OUTPUT / "status.json", state)
    summarize()
    state["phase"] = "complete"
    atomic_json(OUTPUT / "status.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controller", "cache", "classify", "summarize"), default="controller")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="scattered")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--cpu-workers", type=int, default=6)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.mode == "cache":
        if args.arm not in PREDICTORS:
            raise ValueError("Caching requires a trained feature predictor")
        cache_predictor(args)
    elif args.mode == "classify":
        if args.arm is None or args.output is None:
            raise ValueError("Specify classifier arm and output")
        train_head(args)
    elif args.mode == "summarize":
        summarize()
    else:
        if args.threads < 1 or args.cpu_workers < 1:
            raise ValueError("Invalid CPU configuration")
        controller(args)


if __name__ == "__main__":
    main()
