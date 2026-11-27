"""Print the current real-data experiment state and completed validation runs."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", default="runs/experiments")
    args = parser.parse_args()
    root = Path(args.directory)
    path = root / "status.json"
    if not path.exists():
        raise SystemExit("Experiment controller status has not been created")
    state = json.loads(path.read_text())
    print(json.dumps({k: v for k, v in state.items() if k != "jobs"}, indent=2))
    for job in state["jobs"]:
        if job["status"] == "running":
            print("RUNNING", job["name"], "DEVICE", job.get("device", f"cuda:{job['gpu']}"), "PID", job["pid"])
            progress = Path(job["output"]) / "state.json"
            if progress.exists():
                print(progress.read_text())
    results = root / "validation_results.csv"
    if not results.exists():
        results = root / "summary.csv"
    if results.exists():
        print(results.read_text())


if __name__ == "__main__":
    main()
