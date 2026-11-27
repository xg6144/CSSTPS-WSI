"""Freeze a slide-stratified development split; keep the official test sealed."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

from pmf.encoder import sha256_file


def stratified_subset(frame, count, seed):
    if count >= len(frame):
        return frame.copy()
    strata = frame["center"].astype(str) + ":" + frame["lesion_class"]
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=count, random_state=seed)
    indices, _ = next(splitter.split(frame, strata))
    return frame.iloc[indices].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/splits/camelyon16_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol.json").exists():
        raise SystemExit("Existing frozen split found; do not overwrite it")
    frame = pd.read_csv("data/manifests/camelyon16_development.csv")
    locked = pd.read_csv("data/manifests/camelyon16_test.csv")
    assert len(frame) == 270 and len(locked) == 129
    assert not set(frame.slide_id) & set(locked.slide_id)
    assert frame.md5.is_unique
    assert not set(frame.md5) & set(locked.md5)
    frame["binary_label"] = (frame.label == "tumor").astype(int)
    frame["feature_path"] = "data/features/camelyon16/" + frame.slide_id + ".h5"
    strata = frame.center.astype(str) + ":" + frame.lesion_class
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=54, random_state=args.seed)
    train_idx, val_idx = next(splitter.split(frame, strata))
    train, validation = frame.iloc[train_idx].copy(), frame.iloc[val_idx].copy()
    pilot_train = stratified_subset(train, 40, args.seed + 1)
    pilot_validation = stratified_subset(validation, 12, args.seed + 2)
    assert not set(train.slide_id) & set(validation.slide_id)
    subsets = {"train": train, "validation": validation,
               "pilot_train": pilot_train, "pilot_validation": pilot_validation}
    for name, subset in subsets.items():
        subset.sort_values("slide_id").to_csv(output / (name + ".csv"), index=False)
    pilot_ids = set(pilot_train.slide_id) | set(pilot_validation.slide_id)
    pilot = frame[frame.slide_id.isin(pilot_ids)].sort_values("bytes")
    remaining = frame[~frame.slide_id.isin(pilot_ids)].sort_values("bytes")
    pd.concat([pilot, remaining]).to_csv(output / "extraction_order.csv", index=False)
    locked.to_csv(output / "locked_official_test.csv", index=False)
    protocol = {
        "seed": args.seed, "source": "original official CAMELYON16 S3 release",
        "split_unit": "slide", "patient_grouping_available": False,
        "limitation": "No patient identifier is present in the public manifest; patient independence is NOT established.",
        "stratification": ["center", "lesion_class"], "official_test_used": False,
        "mask_supervision_fraction": 0., "mask_based_model_selection": False,
        "split_sha256": {name: sha256_file(output / (name + ".csv")) for name in subsets},
        "counts": {name: {"slides": len(subset), "positive": int(subset.binary_label.sum()),
                           "negative": int((subset.binary_label == 0).sum())} for name, subset in subsets.items()},
        "encoder_weight_sha256": sha256_file("weights/ctranspath/ctranspath.pth"),
        "encoder_source_commit": json.loads(Path("vendor/ctranspath/source_commit.json").read_text())["sha"],
        "modified_timm_sha256": sha256_file("vendor/ctranspath/timm-0.5.4.tar"),
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps(protocol, indent=2))


if __name__ == "__main__":
    main()
