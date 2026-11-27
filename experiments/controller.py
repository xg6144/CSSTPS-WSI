"""Run a real-data pilot, then a frozen primary matrix when all caches are ready."""

import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pandas as pd

from .train import atomic_json


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "experiments"
SPLITS = ROOT / "data" / "splits" / "camelyon16_v1"


def ready(scope):
    prefix = "pilot_" if scope == "pilot" else ""
    rows = pd.concat([pd.read_csv(SPLITS / (prefix + "train.csv")), pd.read_csv(SPLITS / (prefix + "validation.csv"))])
    count = sum((ROOT / p).exists() for p in rows.feature_path)
    return count == len(rows), count, len(rows)


def job(scope, variant, budget, seed):
    name = f"{scope}_{variant}_b{int(round(budget * 100)):03d}_s{seed}"
    return {"name": name, "scope": scope, "variant": variant, "budget": budget, "seed": seed,
            "status": "queued", "output": str(RUNS / name)}


def start_job(spec, gpu):
    output = Path(spec["output"])
    output.mkdir(parents=True, exist_ok=True)
    pilot = spec["scope"] == "pilot"
    command = [sys.executable, "-m", "experiments.train", "--scope", spec["scope"],
               "--variant", spec["variant"], "--budget", str(spec["budget"]),
               "--seed", str(spec["seed"]), "--device", f"cuda:{gpu}",
               "--pretrain-epochs", "10" if pilot else "50", "--finetune-epochs", "20" if pilot else "50",
               "--output", str(output)]
    environment = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                       PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore::FutureWarning")
    with (output / "console.log").open("a") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    spec.update({"status": "running", "gpu": gpu, "pid": process.pid, "command": command,
                 "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
    return process


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    lock = (RUNS / "controller.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("An experiment controller is already running")
    pilot_jobs = [job("pilot", variant, .10, 42) for variant in ["none", "mse", "nll"]]
    full_jobs = [job("full", variant, budget, seed) for seed in [42, 123, 2026]
                 for budget in [.10, .20] for variant in ["none", "mse", "nll"]]
    full_jobs += [job("full", "none", budget, seed) for seed in [42, 123, 2026] for budget in [0., 1.]]
    specs = pilot_jobs + full_jobs
    for spec in specs:
        if (Path(spec["output"]) / "results.json").exists():
            spec["status"] = "complete"
    atomic_json(RUNS / "matrix_plan.json", {
        "primary_runs": len(full_jobs), "pilot_runs": len(pilot_jobs),
        "official_test_used": False, "mask_supervision_fraction": 0.,
        "split_unit": "slide; patient grouping unavailable", "jobs": specs,
    })
    processes = {}
    while True:
        for name, process in list(processes.items()):
            code = process.poll()
            if code is not None:
                spec = next(s for s in specs if s["name"] == name)
                spec["returncode"] = code
                spec["status"] = "complete" if code == 0 else "failed"
                spec["finished_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
                del processes[name]
        pilot_ready, pilot_count, pilot_total = ready("pilot")
        full_ready, full_count, full_total = ready("full")
        pilot_finished = all(s["status"] == "complete" for s in pilot_jobs)
        if any(s["status"] == "failed" for s in pilot_jobs):
            phase = "pilot_failed"
        elif not pilot_finished:
            phase = "pilot_training" if pilot_ready else "pilot_pending_features"
            if pilot_ready and not processes:
                spec = next(s for s in pilot_jobs if s["status"] == "queued")
                processes[spec["name"]] = start_job(spec, 3)
        elif not full_ready:
            phase = "primary_pending_features"
        else:
            phase = "primary_training"
            used = {s["gpu"] for s in full_jobs if s["status"] == "running"}
            for gpu in range(4):
                if gpu in used:
                    continue
                queued = next((s for s in full_jobs if s["status"] == "queued"), None)
                if queued is not None:
                    processes[queued["name"]] = start_job(queued, gpu)
            if all(s["status"] in ["complete", "failed"] for s in full_jobs):
                phase = "complete" if all(s["status"] == "complete" for s in full_jobs) else "complete_with_failures"
        results = []
        for spec in specs:
            path = Path(spec["output"]) / "results.json"
            if path.exists():
                values = json.loads(path.read_text())
                results.append({"name": spec["name"], "scope": spec["scope"], "variant": spec["variant"],
                                "budget": spec["budget"], "seed": spec["seed"], **values["validation"]})
        if results:
            pd.DataFrame(results).to_csv(RUNS / "validation_results.csv", index=False)
        state = {"phase": phase, "controller_pid": os.getpid(),
                 "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                 "pilot_feature_slides": pilot_count, "pilot_required_slides": pilot_total,
                 "primary_feature_slides": full_count, "primary_required_slides": full_total,
                 "complete_runs": sum(s["status"] == "complete" for s in specs),
                 "failed_runs": sum(s["status"] == "failed" for s in specs),
                 "official_test_used": False, "jobs": specs}
        atomic_json(RUNS / "status.json", state)
        print(json.dumps({k: v for k, v in state.items() if k != "jobs"}), flush=True)
        if phase in ["complete", "complete_with_failures", "pilot_failed"]:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
