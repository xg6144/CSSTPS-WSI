"""Lock CAMELYON16 weights, then emit blind predictions for the prespecified CAMELYON17 cohort."""

import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import peak_indices
from pmf.whole_grid_field import observe
from .anchored_readout import setup
from .cam17_cohort import EXTERNAL
from .evidence_data import OUTPUT as EVIDENCE
from .train import atomic_json
from .whole_grid_data import (ENCODER, OUTPUT, REGIMES, ROOT, SEEDS, STATS, check_h5, local_teacher,
                              normalize, selected_features, statistics)
from .whole_grid_field import load_field
from .whole_grid_heads import forward, model_for


def head_sources():
    sources = {}
    for seed in SEEDS:
        for arch in ("clam", "abmil"):
            for policy in ("coverage", "refreshed", "full"):
                sources["weak", policy, arch, seed] = OUTPUT / f"{arch}_{policy}_s{seed}"
        for policy in ("static", "refreshed"):
            sources["mask7", policy, "clam", seed] = EXTERNAL / f"mask7_clam_{policy}_s{seed}"
    return sources


def freeze():
    files = [EXTERNAL / "protocol.json", EXTERNAL / "cohort.csv", OUTPUT / "protocol.json", OUTPUT / "design.json",
             OUTPUT / "mask7_teacher.pt", EVIDENCE / "cache/initial.pt", STATS, ROOT / "weights/ctranspath/ctranspath.pth",
             ROOT / "vendor/clam_sb/model_clam.py", ROOT / "pmf/encoder.py", ROOT / "pmf/wsi.py",
             ROOT / "pmf/lesion_evaluation.py", ROOT / "pmf/whole_grid_field.py", ROOT / "pmf/utility.py",
             ROOT / "experiments/cam17_field_benchmark.py", ROOT / "experiments/cam17_masked_heads.py",
             ROOT / "experiments/whole_grid_heads.py", ROOT / "experiments/whole_grid_data.py",
             ROOT / "experiments/whole_grid_field.py", ROOT / "experiments/cam17_extract.py",
             ROOT / "experiments/whole_grid_timing.py", ROOT / "experiments/cam17_score.py"]
    for regime in REGIMES:
        files.append(OUTPUT / (regime + "_field.pt"))
    for (regime, _, _, _), folder in head_sources().items():
        done = json.loads((folder / "complete.json").read_text())
        if sha256_file(folder / "final.pt") != done["sha256" if regime == "mask7" else "checkpoint_sha256"]:
            raise ValueError("Head provenance mismatch")
        files.append(folder / "final.pt")
    content = {str(path.relative_to(ROOT)): sha256_file(path) for path in files}
    if content["weights/ctranspath/ctranspath.pth"] != ENCODER:
        raise ValueError("External encoder changed")
    path = EXTERNAL / "model_lock.json"
    if path.exists() and json.loads(path.read_text()) != content:
        raise ValueError("External locked model or protocol changed")
    if not path.exists():
        atomic_json(path, content)
    return sha256_file(path)


@torch.inference_mode()
def predict(h, field, teachers, heads, stats, device):
    low = normalize(h["low_features"][:], "low", stats)
    grid = h["high_grid_rc"][:]
    parents = torch.as_tensor(h["parent_indices"][:], device=device)
    n = len(grid)
    readouts, points = [], {}
    for regime, policies in (("weak", ("coverage", "refreshed")), ("mask7", ("coverage", "static", "refreshed", "full"))):
        for policy in policies:
            tiles, logits, read = [], [], []

            def reveal(indices):
                high = normalize(selected_features(h, indices), "high", stats)
                observation = teachers[regime](high)
                tiles.append(high)
                logits.append(observation)
                read.append(indices.copy())
                return observation.clamp(-18, 18)

            if policy == "full":
                indices = np.arange(n)
                reveal(indices)
            else:
                indices, _, _ = observe(field[regime], low, parents, grid, reveal, 10, policy)
            np.testing.assert_array_equal(np.concatenate(read), indices)
            if len(indices) != len(np.unique(indices)) or len(indices) != (n if policy == "full" else n // 10):
                raise ValueError("External tile budget mismatch")
            high = torch.cat(tiles)
            actual = torch.cat(logits)
            if not torch.isfinite(actual).all():
                raise ValueError("Detector produced non-finite evidence")
            if regime == "mask7":
                selected = peak_indices(grid, indices, actual.cpu().numpy())
                points[policy] = {"ids": indices[selected].tolist(), "scores": actual[selected].cpu().tolist(),
                                  "acquired": indices.tolist()}
                readouts.append({"regime": regime, "policy": policy, "head": "top3", "seed": 0,
                                 "logit": float(actual.clamp(-18, 18).topk(3).values.mean()), "actual": len(indices)})
            archs = ("abmil", "clam") if regime == "weak" or policy == "full" else ("clam",)
            for arch in archs:
                for seed in SEEDS:
                    family = "weak" if policy in ("full", "coverage") else regime
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        value = forward(heads[family, policy, arch, seed], arch, low, high)[0]
                    readouts.append({"regime": regime, "policy": policy, "head": arch, "seed": seed,
                                     "logit": float(value), "actual": len(indices)})
    return {"readouts": readouts, "points": points, "n": n, "low_tiles": len(low)}


def run(device):
    lock = freeze()
    device = setup(42, device)
    field = {r: load_field(r, device) for r in REGIMES}
    teachers = {r: local_teacher(r, device) for r in REGIMES}
    stats = statistics(device)
    heads = {}
    for key, folder in head_sources().items():
        model = model_for(key[2]).to(device).eval()
        model.load_state_dict(torch.load(folder / "final.pt", weights_only=True, map_location=device)["model"])
        heads[key] = model
    # The predictor receives identity and input paths only.
    rows = pd.read_csv(EXTERNAL / "cohort.csv", usecols=["slide_id", "feature_path"])
    pending = list(rows.itertuples(index=False))
    folder = EXTERNAL / "blind_predictions"
    folder.mkdir(exist_ok=True)
    while pending:
        ready = [r for r in pending if Path(r.feature_path).exists()]
        for row in ready:
            destination = folder / (row.slide_id + ".json")
            if destination.exists():
                if json.loads(destination.read_text())["lock"] != lock:
                    raise ValueError("Incompatible previous external prediction")
            else:
                with h5py.File(row.feature_path) as h:
                    check_h5(h, row.slide_id)
                    result = predict(h, field, teachers, heads, stats, device)
                atomic_json(destination, {"slide_id": row.slide_id, "lock": lock, **result})
            pending.remove(row)
            print(f"Frozen external prediction {len(rows) - len(pending)}/{len(rows)}", flush=True)
        if pending and not ready:
            time.sleep(5)
    atomic_json(EXTERNAL / "predictions_lock.json", {p.stem: sha256_file(p) for p in sorted(folder.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:2")
    run(parser.parse_args().device)
