"""Separate pretraining and auxiliary-loss effects with six additional runs."""

import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from pmf.encoder import sha256_file
from .train import atomic_json


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ROOT / "runs" / "experiments"
OUTPUT = PRIMARY / "factorial_b020"
SPLITS = ROOT / "data" / "splits" / "camelyon16_v1"
SEEDS = (42, 123, 2026)
ARMS = {
    "A_baseline": {"pretrained": False, "auxiliary_weight": 0., "new": False},
    "B_pretrain_only": {"pretrained": True, "auxiliary_weight": 0., "new": True},
    "C_joint_only": {"pretrained": False, "auxiliary_weight": .1, "new": True},
    "D_pretrain_joint": {"pretrained": True, "auxiliary_weight": .1, "new": False},
}


def run_path(arm, seed):
    if arm == "A_baseline":
        return PRIMARY / f"full_none_b020_s{seed}"
    if arm == "D_pretrain_joint":
        return PRIMARY / f"full_mse_b020_s{seed}"
    return OUTPUT / f"{arm}_s{seed}"


def summarize():
    """Recompute saved predictions, compare paired seeds, and audit controls."""
    validation = pd.read_csv(SPLITS / "validation.csv").set_index("slide_id")
    reference_audit = json.loads((run_path("A_baseline", 42) / "validation_observation_audit.json").read_text())
    rows = []
    for arm, setting in ARMS.items():
        for seed in SEEDS:
            directory = run_path(arm, seed)
            result = json.loads((directory / "results.json").read_text())
            spec = json.loads((directory / "experiment.json").read_text())
            if (result["status"] != "complete" or result["official_test_used"] is not False
                    or result["mask_supervision_fraction"] != 0. or spec["official_test_used"] is not False
                    or spec["supervision"] != "slide labels only; no masks"):
                raise ValueError(f"Invalid completion/data provenance: {directory}")
            expected = {"scope": "full", "budget": .2, "seed": seed, "observation_seed": 20261116,
                        "finetune_epochs": 50, "patience": 10, "target_queries": 512,
                        "accumulate": 4, "lr": 3e-4,
                        "train_manifest_sha256": sha256_file(SPLITS / "train.csv"),
                        "validation_manifest_sha256": sha256_file(SPLITS / "validation.csv")}
            for key, value in expected.items():
                if spec[key] != value:
                    raise ValueError(f"Comparison protocol mismatch: {directory}, {key}")
            actual_weight = spec.get("finetune_prediction_weight", 0. if spec["variant"] == "none" else .1)
            inherited = spec.get("initialization")
            pretrained = inherited is not None or "pretrain" in result["phases"]
            if actual_weight != setting["auxiliary_weight"] or pretrained != setting["pretrained"]:
                raise ValueError(f"Factorial arm mismatch: {directory}")
            audit = json.loads((directory / "validation_observation_audit.json").read_text())
            if audit != reference_audit:
                raise ValueError(f"Observation locations/budgets differ: {directory}")
            predictions = pd.DataFrame(json.loads((directory / "validation_predictions.json").read_text())).set_index("slide_id")
            if set(predictions.index) != set(validation.index) or not predictions.index.is_unique:
                raise ValueError(f"Validation slide IDs differ: {directory}")
            predictions = predictions.loc[validation.index]
            if not np.array_equal(predictions.label, validation.binary_label):
                raise ValueError(f"Validation labels differ: {directory}")
            auc = float(roc_auc_score(predictions.label, predictions.probability))
            ap = float(average_precision_score(predictions.label, predictions.probability))
            if abs(auc - result["validation"]["auroc"]) > 1e-12 or abs(ap - result["validation"]["auprc"]) > 1e-12:
                raise ValueError(f"Saved metrics differ from predictions: {directory}")
            row = {"arm": arm, "seed": seed, "pretrained": pretrained,
                   "auxiliary_weight": actual_weight, "new_run": setting["new"],
                   "auroc": auc, "auprc": ap, "macro_f1_at_0p5": result["validation"]["macro_f1_at_0p5"],
                   "bce": result["validation"]["bce"],
                   "best_epoch": result["phases"]["finetune"]["best_epoch"],
                   "executed_epochs": result["phases"]["finetune"]["executed_epochs"],
                   "finetune_seconds": result["phases"]["finetune"]["seconds"],
                   "pretrain_seconds_including_inherited": (inherited["source_pretrain"]["seconds"] if inherited else
                                                              result["phases"].get("pretrain", {}).get("seconds", 0.))}
            for subtype in ("micro", "macro"):
                selected = (validation.lesion_class == subtype) | (validation.binary_label == 0)
                row[subtype + "_slide_auroc"] = float(roc_auc_score(predictions.loc[selected, "label"],
                                                                 predictions.loc[selected, "probability"]))
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    metrics = ["auroc", "auprc", "macro_f1_at_0p5", "bce", "micro_slide_auroc", "macro_slide_auroc",
               "finetune_seconds", "pretrain_seconds_including_inherited"]
    aggregates = []
    for arm, group in frame.groupby("arm", sort=False):
        row = {"arm": arm, "seeds": len(group), **ARMS[arm]}
        for name in metrics:
            row[name + "_mean"] = float(group[name].mean())
            row[name + "_sd"] = float(group[name].std(ddof=1))
        aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(OUTPUT / "summary.csv", index=False)
    effects = []
    for metric in ("auroc", "auprc", "micro_slide_auroc"):
        values = frame.pivot(index="seed", columns="arm", values=metric).loc[list(SEEDS)]
        comparisons = {
            "pretrain_without_aux_B_minus_A": values.B_pretrain_only - values.A_baseline,
            "aux_without_pretrain_C_minus_A": values.C_joint_only - values.A_baseline,
            "aux_after_pretrain_D_minus_B": values.D_pretrain_joint - values.B_pretrain_only,
            "pretrain_with_aux_D_minus_C": values.D_pretrain_joint - values.C_joint_only,
            "interaction_D_minus_B_minus_C_plus_A": (values.D_pretrain_joint - values.B_pretrain_only
                                                       - values.C_joint_only + values.A_baseline),
        }
        for name, deltas in comparisons.items():
            effects.append({"metric": metric, "comparison": name, "mean_delta": float(deltas.mean()),
                            "sd_delta": float(deltas.std(ddof=1)), "positive_seeds": int((deltas > 0).sum()),
                            "per_seed_delta": {str(seed): float(deltas.loc[seed]) for seed in SEEDS}})
    summary = {"status": "complete", "new_runs": 6, "reused_control_runs": 6,
               "budget": .2, "train_slides": 216, "validation_slides": 54,
               "validation_positive_slides": 22, "validation_micro_slides": 11, "validation_macro_slides": 11,
               "official_test_used": False, "pixel_masks_used": False,
               "validation_observations_identical": True, "saved_metrics_recomputed": True,
               "aggregates": aggregates, "paired_effects": effects,
               "limitations": ["Internal validation was used for checkpoint selection and exploratory follow-up design.",
                               "Three seeds share the same split; seed SD is not a population confidence interval.",
                               "Patient independence is not established; this is a slide-level split.",
                               "Micro/Macro metrics classify slides; they are not lesion-level FROC.",
                               "Pretrained arms inherit additional self-supervised compute.",
                               "Training uses cached features; timings do not measure raw-WSI end-to-end inference."],
               "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(OUTPUT / "summary.json", summary)
    return summary


def start_job(job, gpu):
    directory = Path(job["output"])
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "experiments.train", "--scope", "full", "--variant", "mse",
               "--budget", "0.2", "--seed", str(job["seed"]), "--pretrain-epochs", "0",
               "--finetune-epochs", "50", "--finetune-prediction-weight", str(job["auxiliary_weight"]),
               "--device", f"cuda:{gpu}", "--output", str(directory)]
    if job["pretrained"]:
        command += ["--init-pretrain-checkpoint", str(run_path("D_pretrain_joint", job["seed"]) / "pretrain_best.pt")]
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                       PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore::FutureWarning")
    with (directory / "console.log").open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    job.update(status="running", gpu=gpu, pid=process.pid, command=command,
               started_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    return process


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if args.summarize_only:
        print(json.dumps(summarize()), flush=True)
        return
    if len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        raise ValueError("Specify distinct nonnegative GPU indices")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = (OUTPUT / "controller.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (OUTPUT / "plan.json").exists():
        raise SystemExit("Factorial plan already exists; inspect its status rather than launching duplicate jobs")
    controls = []
    for seed in SEEDS:
        for arm in ("A_baseline", "D_pretrain_joint"):
            path = run_path(arm, seed) / "results.json"
            result = json.loads(path.read_text())
            if result["status"] != "complete":
                raise ValueError(f"Incomplete original control: {path}")
            controls.append({"arm": arm, "seed": seed, "results": str(path), "sha256": sha256_file(path)})
    jobs = [{"name": f"{arm}_s{seed}", "arm": arm, "seed": seed, **ARMS[arm],
             "status": "queued", "output": str(run_path(arm, seed))}
            for seed in SEEDS for arm in ("B_pretrain_only", "C_joint_only")]
    atomic_json(OUTPUT / "plan.json", {
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "new_runs": 6,
        "hypothesis": "Separate MSE pretraining and auxiliary prediction during classification at 20% observation.",
        "gpus": args.gpus, "seeds": SEEDS, "budget": .2, "observation_seed": 20261116,
        "max_finetune_epochs": 50, "patience": 10, "target_queries": 512, "auxiliary_weight": .1,
        "train_manifest_sha256": sha256_file(SPLITS / "train.csv"),
        "validation_manifest_sha256": sha256_file(SPLITS / "validation.csv"),
        "source_sha256": {str(p): sha256_file(ROOT / p) for p in [
            "experiments/train.py", "experiments/features.py", "experiments/factorial.py",
            "pmf/model.py", "pmf/losses.py", "configs/pmf_v0.yaml"]},
        "official_test_used": False, "pixel_masks_used": False, "controls": controls, "jobs": jobs})
    active = {}
    while True:
        for name, process in list(active.items()):
            code = process.poll()
            if code is not None:
                job = next(j for j in jobs if j["name"] == name)
                job.update(status="complete" if code == 0 and (Path(job["output"]) / "results.json").exists() else "failed",
                           returncode=code, finished_at_utc=dt.datetime.now(dt.timezone.utc).isoformat())
                del active[name]
        used = {j["gpu"] for j in jobs if j["status"] == "running"}
        for gpu in args.gpus:
            if gpu not in used:
                job = next((j for j in jobs if j["status"] == "queued"), None)
                if job is not None:
                    active[job["name"]] = start_job(job, gpu)
        done = all(j["status"] in ("complete", "failed") for j in jobs)
        state = {"phase": "training" if not done else "complete_with_failures" if any(j["status"] == "failed" for j in jobs) else "aggregating",
                 "controller_pid": os.getpid(), "complete_runs": sum(j["status"] == "complete" for j in jobs),
                 "failed_runs": sum(j["status"] == "failed" for j in jobs), "total_new_runs": 6,
                 "official_test_used": False, "pixel_masks_used": False,
                 "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "jobs": jobs}
        atomic_json(OUTPUT / "status.json", state)
        print(json.dumps({k: v for k, v in state.items() if k != "jobs"}), flush=True)
        if done:
            if state["failed_runs"]:
                raise SystemExit("Some factorial runs failed; inspect per-run console logs")
            summarize()
            state["phase"] = "complete"
            atomic_json(OUTPUT / "status.json", state)
            break
        time.sleep(10)


if __name__ == "__main__":
    main()
