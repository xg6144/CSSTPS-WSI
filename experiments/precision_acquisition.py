"""Three acquisition policies x two readouts x three fixed training seeds."""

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
import torch
import torch.nn.functional as F

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .acquisition import SOURCES as PRIOR_SOURCES
from .acquisition_data import EXTRA_TILES, POLICY_SEED
from .anchored_readout import score_frame, setup
from .evidence_data import PROTOCOL, SEEDS
from .mechanism import ROOT, prepare
from .precision_acquisition_data import OUTPUT, POLICIES, READOUTS, load_rows, prepare_cache
from .refinement import tensor_hash
from .train import atomic_json
from .utility import HEAD


EPOCHS = 50
SOURCES = tuple(dict.fromkeys(PRIOR_SOURCES + ("pmf/precision_acquisition.py",
    "experiments/precision_acquisition_data.py", "experiments/precision_acquisition.py")))


def folder(policy, readout, seed):
    return OUTPUT / f"{policy}_{readout}_h{seed}"


def materialize(rows, device):
    for row in rows:
        row["inputs"] = tuple(None if value is None else value.to(device) for value in row["inputs"])
    return rows


@torch.no_grad()
def evaluate(model, rows, device):
    model.eval()
    records = []
    for row in rows:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logit = model(*row["inputs"]).float().item()
        records.append({"slide_id": row["slide_id"], "label": row["label"], "lesion_class": row["lesion_class"],
            "logit": logit, "probability": float(1 / (1 + np.exp(-logit))),
            "initial_observed_tiles": row["initial_observed_count"],
            "additional_actual_tiles": row["additional_actual_tiles"],
            "actual_high_tiles": row["audit"]["observed_count"],
            "actual_high_fraction": row["audit"]["observed_count"] / row["audit"]["total_candidates"],
            "remaining_predicted_tokens": row["remaining_predicted_tokens"],
            "acquired_indices_sha256": row["acquired_indices_sha256"],
            "observed_indices_sha256": row["audit"]["observed_indices_sha256"],
            "query_indices_sha256": row["audit"]["query_indices_sha256"]})
    frame = pd.DataFrame(records)
    return score_frame(frame), frame


def worker(args):
    device = setup(args.seed, args.device)
    output = folder(args.policy, args.readout, args.seed)
    assert not (output / "experiment.json").exists(), "Never overwrite a trial"
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == expected for p, expected in plan["source_sha256"].items())
    torch.manual_seed(args.seed)
    model = UtilityAttentionClassifier(**HEAD).to(device)
    initial = tensor_hash(model)
    fit = materialize(load_rows(args.policy, args.readout, "fit"), device)
    assert len(fit) == 172 and sum(row["label"] for row in fit) == 71
    assert all(row["additional_actual_tiles"] == EXTRA_TILES for row in fit)
    specification = {"policy": args.policy, "readout": args.readout, "seed": args.seed,
        "protocol": PROTOCOL, "device": str(device), "head_config": HEAD, "epochs": EPOCHS,
        "head_parameters": sum(p.numel() for p in model.parameters()), "head_initial_sha256": initial,
        "extra_actual_tiles": EXTRA_TILES, "policy_seed_fixed": POLICY_SEED,
        "plan_sha256": sha256_file(OUTPUT / "plan.json"), "source_sha256": plan["source_sha256"],
        "pixel_masks_used_in_training": False, "official_test_used": False,
        "feature_acquisition_simulated_from_cache": True, "actual_high_selection_uses_hidden_truth": False,
        "checkpoint_rule": "fixed50epochs saved before new-model holdout evaluation",
        "classifier_compute_precision": "bf16 autocast for every condition",
        "acquisition_precision_is_separate_from_classifier_precision": True}
    atomic_json(output / "experiment.json", specification)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    pos_weight = torch.tensor(101 / 71, device=device)
    started, steps = time.perf_counter(), 0
    for epoch in range(EPOCHS):
        lr = 3e-4 * min(1., (epoch + 1) / 5) * (.1 + .45 * (1 + math.cos(math.pi * max(0, epoch - 5) / (EPOCHS - 5))))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for position, i in enumerate(np.random.default_rng(args.seed + epoch).permutation(len(fit))):
            row = fit[int(i)]
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(model(*row["inputs"]).float(),
                    torch.tensor([float(row["label"])], device=device), pos_weight=pos_weight)
            assert torch.isfinite(loss)
            (loss / 4).backward()
            if (position + 1) % 4 == 0:
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            losses.append(loss.item())
        record = {"status": "training", "epoch": epoch + 1, "steps": steps,
            "learning_rate": lr, "loss": float(np.mean(losses)),
            "seconds": time.perf_counter() - started, "holdout_evaluated": False}
        with (output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        atomic_json(output / "state.json", record)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    assert steps == EPOCHS * 43 and tensor_hash(model) != initial
    torch.save({"model": {key: value.cpu() for key, value in model.state_dict().items()},
        "specification": specification}, output / "final.pt")
    fit_metrics, fit_frame = evaluate(model, fit, device)
    fit_frame.to_csv(output / "fit_predictions.csv", index=False)
    del fit
    holdout = materialize(load_rows(args.policy, args.readout, "holdout"), device)
    metrics, frame = evaluate(model, holdout, device)
    frame.to_csv(output / "holdout_predictions.csv", index=False)
    result = {"status": "complete", "policy": args.policy, "readout": args.readout, "seed": args.seed,
        "epochs": EPOCHS, "optimizer_steps": steps, "training_seconds": seconds,
        "fit": fit_metrics, "holdout": metrics,
        "actual_high_fraction_mean": float(frame.actual_high_fraction.mean()),
        "actual_high_fraction_min": float(frame.actual_high_fraction.min()),
        "actual_high_fraction_max": float(frame.actual_high_fraction.max()),
        "checkpoint_sha256": sha256_file(output / "final.pt"),
        "pixel_masks_used_in_training": False, "official_test_used": False,
        "cache_simulation_not_end_to_end_wsi_timing": True}
    atomic_json(output / "results.json", result)
    atomic_json(output / "state.json", result)


def controller(args):
    assert not OUTPUT.exists(), "Use a new version instead of overwriting an experiment"
    OUTPUT.mkdir(parents=True)
    atomic_json(OUTPUT / "plan.json", {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "question": "Does FP32 acquisition scoring improve classification, and do predicted tokens add diagnostic value?",
        "source_sha256": {path: sha256_file(ROOT / path) for path in SOURCES},
        "manifest_sha256": prepare()["manifest_sha256"], "protocol": PROTOCOL,
        "policies": POLICIES, "readouts": READOUTS, "head_seeds": SEEDS, "trial_count": 18,
        "head_config": HEAD, "head_epochs": EPOCHS, "optimizer_steps_per_head": 43 * EPOCHS,
        "optimizer": "AdamW lr3e-4 weight_decay1e-4, warmup5 cosine, accumulation4 clip1",
        "checkpoint_rule": "fixed50epochs, checkpoint saved before holdout evaluation; no holdout tuning",
        "teacher_scoring_device": "cpu for both bf16 and fp32; changes only teacher linear-layer execution precision",
        "classifier_precision": "bf16 autocast for all18 trials; acquisition FP32 does not change training precision",
        "initial_budget": .2, "additional_actual_tiles": EXTRA_TILES, "policy_seed_fixed": POLICY_SEED,
        "actual_total_budget": "initial realized floor/group-limited20percent plus128 tiles; NOT nominal20percent total",
        "query_candidates": "same fixed up to512 unobserved positions; candidate support unchanged",
        "prediction_source": "same frozen3 evidence_rank decoders; same float16 source features and arithmetic mean",
        "readout_actual_only": "actual low-resolution and initially/acquired actual high-resolution features; predicted features used only for policy",
        "readout_actual_plus_predicted": "same actual observations plus predictions at remaining unacquired query positions",
        "parameter_control": "same213954-parameter classifier, same initialization per head seed, same optimizer schedule",
        "primary_pairs": [
            ["fp32_disagreement", "actual_only", "bf16_disagreement", "actual_only"],
            ["fp32_disagreement", "actual_plus_predicted", "bf16_disagreement", "actual_plus_predicted"],
            ["fp32_disagreement", "actual_only", "coverage", "actual_only"],
            ["fp32_disagreement", "actual_plus_predicted", "coverage", "actual_plus_predicted"],
            ["bf16_disagreement", "actual_plus_predicted", "bf16_disagreement", "actual_only"],
            ["fp32_disagreement", "actual_plus_predicted", "fp32_disagreement", "actual_only"],
            ["coverage", "actual_plus_predicted", "coverage", "actual_only"]],
        "paired_bootstrap": "10000 stratified paired WSI resamples, mean over3 fixed head seeds; exploratory, no multiplicity adjustment",
        "initial_observations_fixed": True, "same_actual_budget_across_all18": True,
        "same44_reused_development": True, "prior_precision_audit_outcomes_known": True,
        "independent_confirmation": False, "patient_independence_confirmed": False,
        "method_training_masks_used": False, "policy_selection_masks_used": False,
        "masks_posthoc_diagnostics_only": True, "official_test_used": False,
        "context_refreshed": False, "closed_loop": False, "online_wsi_reading_or_encoding": False,
        "end_to_end_speed_claim": False, "certified_risk_bound": False,
        "devices": args.devices, "workers": args.workers})
    prepare_cache()
    jobs = [{"policy": policy, "readout": readout, "seed": seed, "status": "queued",
             "output": str(folder(policy, readout, seed))}
            for seed in SEEDS for readout in READOUTS for policy in POLICIES]
    active, started = {}, time.perf_counter()
    while True:
        for index, process in list(active.items()):
            code = process.poll()
            if code is not None:
                good = code == 0 and (Path(jobs[index]["output"]) / "results.json").exists()
                jobs[index].update(status="complete" if good else "failed", returncode=code)
                del active[index]
        for index, job in enumerate(jobs):
            if len(active) >= args.workers:
                break
            if job["status"] != "queued":
                continue
            path = Path(job["output"])
            path.mkdir()
            device = args.devices[index % len(args.devices)]
            command = [sys.executable, "-m", "experiments.precision_acquisition", "--worker",
                "--policy", job["policy"], "--readout", job["readout"], "--seed", str(job["seed"]), "--device", device]
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONWARNINGS="ignore::FutureWarning")
            with (path / "console.log").open("w") as log:
                active[index] = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", pid=active[index].pid, device=device)
        done = all(job["status"] in ("complete", "failed") for job in jobs)
        failed = sum(job["status"] == "failed" for job in jobs)
        atomic_json(OUTPUT / "status.json", {"phase": "complete_with_failures" if done and failed else "complete" if done else "training",
            "complete_runs": sum(job["status"] == "complete" for job in jobs), "failed_runs": failed,
            "seconds": time.perf_counter() - started, "jobs": jobs})
        if done:
            assert not failed, "Preserve failed runs and inspect logs before changing anything"
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--policy", choices=POLICIES, default=POLICIES[0])
    parser.add_argument("--readout", choices=READOUTS, default=READOUTS[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    worker(args) if args.worker else controller(args)


if __name__ == "__main__":
    main()
