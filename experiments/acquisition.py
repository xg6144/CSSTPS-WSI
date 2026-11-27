"""Equal-cost one-step acquisition pilot; cached features, no WSI runtime claims."""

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
from .acquisition_data import EXTRA_TILES, OUTPUT, POLICIES, POLICY_SEED, load_rows, prepare_cache
from .anchored_readout import materialize, score_frame, setup
from .evidence_data import OUTPUT as EVIDENCE, PROTOCOL, SEEDS
from .evidence_decoder import SOURCES as EVIDENCE_SOURCES
from .mechanism import ROOT, prepare
from .refinement import tensor_hash
from .train import atomic_json
from .utility import HEAD


EPOCHS = 50
SOURCES = EVIDENCE_SOURCES + ("pmf/query_acquisition.py", "experiments/acquisition_data.py", "experiments/acquisition.py")


def folder(policy, seed):
    return OUTPUT / f"{policy}_h{seed}"


@torch.no_grad()
def evaluate(model, rows, device):
    model.eval()
    records = []
    for row in rows:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logit = model(*row["inputs"]).float().item()
        records.append({"slide_id": row["slide_id"], "label": row["label"], "lesion_class": row["lesion_class"],
                        "logit": logit, "probability": float(1 / (1 + np.exp(-logit))),
                        "initial_observed_tiles": row["initial_observed_count"], "additional_actual_tiles": row["additional_actual_tiles"],
                        "actual_high_tiles": row["audit"]["observed_count"],
                        "actual_high_fraction": row["audit"]["observed_count"] / row["audit"]["total_candidates"],
                        "remaining_predicted_tokens": row["inputs"][-1].shape[1],
                        "acquired_indices_sha256": row["acquired_indices_sha256"],
                        "observed_indices_sha256": row["audit"]["observed_indices_sha256"],
                        "query_indices_sha256": row["audit"]["query_indices_sha256"]})
    frame = pd.DataFrame(records)
    return score_frame(frame), frame


def worker(args):
    device = setup(args.seed, args.device)
    path = folder(args.policy, args.seed)
    assert not (path / "experiment.json").exists()
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == h for p, h in plan["source_sha256"].items())
    torch.manual_seed(args.seed)
    model = UtilityAttentionClassifier(**HEAD).to(device)
    before = tensor_hash(model)
    fit = materialize(load_rows(args.policy, "fit"), device)
    specification = {"policy": args.policy, "seed": args.seed, "protocol": PROTOCOL,
        "head_config": HEAD, "epochs": EPOCHS, "head_initial_sha256": before,
        "head_parameters": sum(p.numel() for p in model.parameters()),
        "extra_actual_tiles": 0 if args.policy == "none" else EXTRA_TILES,
        "policy_seed_fixed": POLICY_SEED, "plan_sha256": sha256_file(OUTPUT / "plan.json"),
        "source_sha256": plan["source_sha256"], "pixel_masks_used_in_training": False,
        "official_test_used": False, "feature_acquisition_simulated_from_cache": True,
        "actual_high_selection_uses_hidden_truth": False, "checkpoint_rule": "fixed50epochs, saved before holdout evaluation"}
    atomic_json(path / "experiment.json", specification)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    weight = torch.tensor(101 / 71, device=device)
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
                    torch.tensor([float(row["label"])], device=device), pos_weight=weight)
            assert torch.isfinite(loss)
            (loss / 4).backward()
            if (position + 1) % 4 == 0:
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            losses.append(loss.item())
        record = {"status": "training", "epoch": epoch + 1, "steps": steps, "loss": float(np.mean(losses)),
                  "seconds": time.perf_counter() - started, "holdout_evaluated": False}
        with (path / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        atomic_json(path / "state.json", record)
    seconds = time.perf_counter() - started
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "specification": specification}, path / "final.pt")
    fit_metrics, fit_frame = evaluate(model, fit, device)
    fit_frame.to_csv(path / "fit_predictions.csv", index=False)
    del fit
    holdout = materialize(load_rows(args.policy, "holdout"), device)
    metrics, frame = evaluate(model, holdout, device)
    frame.to_csv(path / "holdout_predictions.csv", index=False)
    result = {"status": "complete", "policy": args.policy, "seed": args.seed, "epochs": EPOCHS,
              "optimizer_steps": steps, "training_seconds": seconds, "fit": fit_metrics, "holdout": metrics,
              "actual_high_fraction_mean": float(frame.actual_high_fraction.mean()),
              "actual_high_fraction_min": float(frame.actual_high_fraction.min()),
              "actual_high_fraction_max": float(frame.actual_high_fraction.max()),
              "checkpoint_sha256": sha256_file(path / "final.pt"), "pixel_masks_used_in_training": False,
              "official_test_used": False, "cached_acquisition_not_end_to_end_timing": True}
    atomic_json(path / "results.json", result)
    atomic_json(path / "state.json", result)


def controller(args):
    assert not OUTPUT.exists()
    assert json.loads((EVIDENCE / "status.json").read_text())["phase"] == "complete"
    OUTPUT.mkdir(parents=True)
    atomic_json(OUTPUT / "plan.json", {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "question": "Do predicted evidence and exploration select more useful actual features at equal additional patch cost?",
        "source_sha256": {p: sha256_file(ROOT / p) for p in SOURCES},
        "manifest_sha256": prepare()["manifest_sha256"], "policies": POLICIES, "head_seeds": SEEDS,
        "policy_seed_fixed": POLICY_SEED, "initial_budget": .2, "extra_actual_tiles_per_slide": EXTRA_TILES,
        "eligible_query_candidates": "same fixed up to512 unobserved locations; NOT full unobserved WSI",
        "prediction_source": "equal mean of evidence_rank decoders seed42/123/2026 fixed by research design",
        "risk_score": "mean sigmoid of frozen zero-mask weak MIL teacher at predicted features; uncalibrated",
        "uncertainty_score": "variance of weak-teacher probabilities across3 decoder optimization seeds; not calibrated uncertainty",
        "uniform": "farthest-point spatial coverage with fixed per-slide seed",
        "mixture": "3risk,1uncertainty,1coverage round-robin without duplicate acquisitions",
        "none_control": "initial20% actual features plus predicted query mean, same head optimizer; lower actual budget",
        "classifier_inputs": "actual selected query features move to observed source; remaining positions retain prediction; no duplicate tokens",
        "context_recomputed_after_acquisition": False, "closed_loop_policy": False,
        "head_epochs": EPOCHS, "head_optimizer": "same50epoch UtilityAttentionClassifier AdamW3e-4 wd1e-4 accumulation4",
        "method_training_masks_used": False, "masks_posthoc_evaluation_only": True, "official_test_used": False,
        "wsis_read_or_encoded_online": False, "end_to_end_speed_claim": False,
        "risk_guarantee": False, "same44_reused_development": True,
        "dose_curve_patch_budgets": [16, 64, 128, 256, 512],
        "dose_curve_policy_seeds": [20261117, 42, 123, 2026, 314],
        "repeat_after_module_name_repair": str(OUTPUT.with_name("acquisition_v1_name_conflict_superseded")),
        "repair_scope": "New selector moved from existing budget module to query_acquisition.py; original budget API restored. Repeat identical fixed design; prior outcomes are known and this is not independent confirmation.",
        "workers": args.workers, "devices": args.devices})
    prepare_cache()
    jobs = [{"policy": p, "seed": s, "status": "queued", "output": str(folder(p, s))} for s in SEEDS for p in POLICIES]
    active, started = {}, time.perf_counter()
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
            path = Path(job["output"])
            path.mkdir()
            device = args.devices[i % len(args.devices)]
            command = [sys.executable, "-m", "experiments.acquisition", "--worker", "--policy", job["policy"],
                       "--seed", str(job["seed"]), "--device", device]
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONWARNINGS="ignore::FutureWarning")
            with (path / "console.log").open("w") as log:
                active[i] = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", pid=active[i].pid, device=device)
        finished = all(j["status"] in ("complete", "failed") for j in jobs)
        failed = sum(j["status"] == "failed" for j in jobs)
        atomic_json(OUTPUT / "status.json", {"phase": "complete_with_failures" if finished and failed else "complete" if finished else "training",
                    "complete_runs": sum(j["status"] == "complete" for j in jobs), "failed_runs": failed,
                    "seconds": time.perf_counter() - started, "jobs": jobs})
        if finished:
            assert not failed
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--policy", choices=POLICIES, default="mixture")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    worker(args) if args.worker else controller(args)


if __name__ == "__main__":
    main()
