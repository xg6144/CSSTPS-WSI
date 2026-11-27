"""Run both frozen acquisition policies directly on the new raw test images."""

import argparse
import hashlib
import json
import time

import numpy as np
import torch

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import peak_indices
from .cam17plus_cohort import EXTERNAL, POLICIES, RAW, ROOT, STUDY, freeze_json, load_cohort
from .whole_grid_data import OUTPUT, STATS
from .whole_slide_inference import JointInference


def model_lock():
    load_cohort()
    original = json.loads((EXTERNAL / "model_lock.json").read_text())
    weights = [ROOT / "weights/ctranspath/ctranspath.pth", STATS, OUTPUT / "mask7_teacher.pt",
               OUTPUT / "mask7_field.pt", OUTPUT / "clam_coverage_s42/final.pt", OUTPUT / "clam_full_s42/final.pt",
               EXTERNAL / "mask7_clam_refreshed_s42/final.pt"]
    expected = {p: original[str(p.relative_to(ROOT))] for p in weights}
    control = EXTERNAL / "controls/coarse.pt"
    expected[control] = json.loads((EXTERNAL / "controls/lock.json").read_text())[str(control)]
    dense = EXTERNAL / "segmentation/model.pt"
    expected[dense] = json.loads((dense.parent / "lock.json").read_text())["model_sha256"]
    for path, digest in expected.items():
        if sha256_file(path) != digest:
            raise ValueError(f"Frozen model mismatch: {path.name}")
    for path in (STUDY / "design_lock.json", ROOT / "experiments/cam17plus_predict.py",
                 ROOT / "experiments/first_lesion.py", ROOT / "experiments/whole_slide_inference.py",
                 ROOT / "experiments/whole_grid_timing.py", ROOT / "pmf/whole_grid_field.py",
                 ROOT / "pmf/wsi.py", ROOT / "pmf/encoder.py", ROOT / "pmf/lesion_evaluation.py"):
        expected[path] = sha256_file(path)
    return {str(p.relative_to(ROOT)): d for p, d in expected.items()}


def destination(slide, policy):
    return STUDY / "predictions" / policy / (slide + ".npz")


def predict(shard, shards, device):
    if not 0 <= shard < shards or model_lock() != json.loads((STUDY / "inference_lock.json").read_text()):
        raise ValueError("Invalid worker or mismatched frozen inference system")
    cohort = load_cohort().sort_values("image_bytes")
    jobs = cohort[["slide_id", "image_key"]].iloc[shard::shards].itertuples(index=False)
    system = JointInference(device, detector="original", decoder="original")
    for slide, key in jobs:
        image = RAW / key
        while not image.exists():  # The acquisition code publishes the raw image only after MD5 verification.
            time.sleep(3)
        flip = hashlib.sha256(("pmf-arm-order:" + slide).encode()).digest()[0] % 2
        for policy in POLICIES[::(-1 if flip else 1)]:
            path = destination(slide, policy)
            if not path.exists():
                system.run(image, path, policy, budget_percent=10)
        print(f"Both raw-image policies completed for {slide}", flush=True)


def seal():
    cohort = load_cohort()
    if (model_lock() != json.loads((STUDY / "inference_lock.json").read_text()) or
            not json.loads((STUDY / "download.json").read_text())["all_distributor_md5_verified"]):
        raise ValueError("Incomplete model or raw-data verification")
    hashes, high, low, candidates = {}, 0, 0, 0
    for slide in cohort.slide_id:
        grids, low_counts = [], []
        for policy in POLICIES:
            path = destination(slide, policy)
            with np.load(path, allow_pickle=False) as d:
                grid, ids = d["high_grid_rc"], d["acquired"]
                meta = json.loads(d["metadata"].item())
                if (meta["policy"] != policy or meta["slide"] != slide + ".tif" or
                        meta["budget_percent"] != 10 or meta["detector"] != "original" or
                        meta["decoder"] != "original" or meta["mask_threshold"] != .5 or
                        len(ids) != len(grid) // 10 or len(np.unique(ids)) != len(ids) or
                        len(np.unique(grid, axis=0)) != len(grid) or not ((ids >= 0) & (ids < len(grid))).all() or
                        d["tumor_8um_packed"].shape != (len(ids), 32)):
                    raise ValueError(f"Observation protocol failed for {slide}/{policy}")
                scores = d["acquired_detector_scores"]
                peaks = peak_indices(grid, ids, scores)
                if (not np.array_equal(ids[peaks], d["detection_indices"]) or
                        not np.array_equal(scores[peaks], d["detection_scores"]) or
                        not np.isclose(np.sort(scores.clip(-18, 18))[-3:].mean(), d["detector_top3_logit"])):
                    raise ValueError("Detection does not match acquired evidence")
                grids.append(grid)
                low_counts.append(meta["low_tiles"])
            hashes[str(path.relative_to(STUDY))] = sha256_file(path)
        if not np.array_equal(*grids) or low_counts[0] != low_counts[1]:
            raise ValueError("Different tissue grids between the two arms")
        candidates += len(grids[0])
        high += len(grids[0]) // 10
        low += low_counts[0]
    freeze_json(STUDY / "prediction_lock.json", {"files": hashes, "design_sha256": sha256_file(STUDY / "design_lock.json"),
                "inference_sha256": sha256_file(STUDY / "inference_lock.json"), "slides": len(cohort),
                "candidate_tiles": candidates, "observed_20x_tiles_per_arm": high, "overview_5x_tiles_per_arm": low})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "predict", "seal"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze_json(STUDY / "inference_lock.json", model_lock())
    elif args.action == "predict":
        predict(args.shard, args.shards, args.device)
    else:
        seal()
