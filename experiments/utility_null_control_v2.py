"""Corrected post-hoc control matching each slide's available query count."""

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
import torch
import torch.nn.functional as F

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .mechanism import ROOT, SEEDS
from .refinement import tensor_hash
from .train import atomic_json
from .utility import EPOCHS, HEAD, evaluate_head
from .utility_data import OUTPUT, PROTOCOLS, load_classifier_rows


DIRECTORY = OUTPUT / "auxiliary_null_v2"


def null_rows(protocol, seed, role):
    rows, _ = load_classifier_rows(protocol, "observed_only", seed, role)
    for row in rows:
        low, observed, _ = row["inputs"]
        row["inputs"] = (low, observed, torch.zeros(1, row["audit"]["query_count"], 768, dtype=torch.float16))
    return rows


def folder(protocol, seed):
    return DIRECTORY / f"{protocol}_s{seed}"


def worker(args):
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    output = folder(args.protocol, args.seed)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "experiment.json").exists():
        raise ValueError("Existing mean-query control")
    plan = json.loads((DIRECTORY / "plan.json").read_text())
    assert sha256_file(__file__) == plan["source_sha256"]
    fit = null_rows(args.protocol, args.seed, "fit")
    model = UtilityAttentionClassifier(**HEAD)
    initial = tensor_hash(model)
    weight = torch.tensor((len(fit) - sum(r["label"] for r in fit)) / sum(r["label"] for r in fit))
    spec = {"analysis": "post_hoc_auxiliary", "arm": "mean_query", "protocol": args.protocol, "seed": args.seed,
            "head_config": HEAD, "head_initial_sha256": initial, "epochs": EPOCHS,
            "head_parameters": sum(p.numel() for p in model.parameters()), "source_sha256": plan["source_sha256"],
            "main_plan_sha256": plan["main_plan_sha256"], "query_source": "up to512 zeros matching each slide's actual query count in fit-standardized high-feature space",
            "extra_query_image_information": False, "official_test_used": False, "pixel_masks_used": False,
            "optimizer": "same as primary50epoch classification head; AdamW3e-4 wd1e-4 accumulation4 clipping1 warmup5 cosine",
            "checkpoint_rule": "fixed final50 before holdout evaluation", "threads": 8}
    atomic_json(output / "experiment.json", spec)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    started, steps = time.perf_counter(), 0
    for epoch in range(EPOCHS):
        progress = max(0., (epoch - 5) / (EPOCHS - 5))
        lr = 3e-4 * min(1., (epoch + 1) / 5) * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        model.train()
        losses = []
        for position, index in enumerate(np.random.default_rng(args.seed + epoch).permutation(len(fit))):
            row = fit[int(index)]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logit = model(*row["inputs"]).float()
                loss = F.binary_cross_entropy_with_logits(logit, torch.tensor([float(row["label"])]), pos_weight=weight)
            assert torch.isfinite(loss)
            (loss / min(4, len(fit) - (position // 4) * 4)).backward()
            if (position + 1) % 4 == 0 or position + 1 == len(fit):
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            losses.append(loss.item())
        record = {"status": "running", "epoch": epoch + 1, "fit_weighted_bce": float(np.mean(losses)),
                  "optimizer_steps": steps, "holdout_evaluated": False, "seconds": time.perf_counter() - started}
        with (output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        atomic_json(output / "state.json", record)
    duration = time.perf_counter() - started
    assert tensor_hash(model) != initial
    torch.save({"model": model.state_dict(), "specification": spec}, output / "final.pt")
    fit_metrics, fit_predictions = evaluate_head(model, fit, "mean_query")
    fit_predictions.to_csv(output / "fit_predictions.csv", index=False)
    del fit
    holdout = null_rows(args.protocol, args.seed, "holdout")
    metrics, prediction = evaluate_head(model, holdout, "mean_query")
    prediction.to_csv(output / "holdout_predictions.csv", index=False)
    result = {"status": "complete", "arm": "mean_query", "protocol": args.protocol, "seed": args.seed,
              "epochs": EPOCHS, "optimizer_steps": steps, "training_seconds": duration,
              "fit": fit_metrics, "holdout": metrics, "actual_high_tiles_holdout": int(prediction.actual_high_tiles.sum()),
              "post_hoc": True, "official_test_used": False, "pixel_masks_used": False}
    atomic_json(output / "results.json", result)
    atomic_json(output / "state.json", result)


def controller():
    if DIRECTORY.exists():
        raise ValueError("Auxiliary null experiment already exists")
    DIRECTORY.mkdir()
    main_state = json.loads((OUTPUT / "status.json").read_text())
    atomic_json(DIRECTORY / "plan.json", {"analysis": "post_hoc_auxiliary", "prespecified_in_main_plan": False,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "primary_completed_runs_at_addition": main_state["complete_runs"],
        "supersedes": str(OUTPUT / "auxiliary_null"),
        "correction": "Two fit slides have fewer than512 available hidden targets; constant queries must match their actual query counts.",
        "reason": "Adding512 query tokens changes source-count ratios; distinguish this from informative completion features.",
        "main_plan_sha256": sha256_file(OUTPUT / "plan.json"), "source_sha256": sha256_file(__file__),
        "arms": ["mean_query"], "seeds": SEEDS, "protocols": PROTOCOLS,
        "epochs": EPOCHS, "workers": 6, "threads": 8, "new_high_images": 0,
        "official_test_used": False, "pixel_masks_used": False})
    jobs = [{"protocol": p, "seed": s, "status": "queued", "output": str(folder(p, s))} for p in PROTOCOLS for s in SEEDS]
    active = {}
    while True:
        for name, process in list(active.items()):
            code = process.poll()
            if code is not None:
                job = jobs[name]
                job.update(status="complete" if code == 0 and (Path(job["output"]) / "results.json").exists() else "failed", returncode=code)
                del active[name]
        for i, job in enumerate(jobs):
            if len(active) >= 6:
                break
            if job["status"] != "queued":
                continue
            output = Path(job["output"])
            output.mkdir(parents=True)
            command = [sys.executable, "-m", "experiments.utility_null_control_v2", "--worker", "--protocol", job["protocol"], "--seed", str(job["seed"])]
            env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore::FutureWarning")
            with (output / "console.log").open("a") as log:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", pid=process.pid)
            active[i] = process
        finished = all(j["status"] in ("complete", "failed") for j in jobs)
        failed = sum(j["status"] == "failed" for j in jobs)
        atomic_json(DIRECTORY / "status.json", {"phase": "complete_with_failures" if finished and failed else "complete" if finished else "training",
                    "complete_runs": sum(j["status"] == "complete" for j in jobs), "failed_runs": failed, "jobs": jobs})
        if finished:
            if failed:
                raise SystemExit("Auxiliary mean-query control failed")
            return
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="scattered")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    worker(args) if args.worker else controller()


if __name__ == "__main__":
    main()
