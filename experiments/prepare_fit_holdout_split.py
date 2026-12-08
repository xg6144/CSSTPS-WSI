"""Freeze the 172/44 fit/holdout split of the development-training slides and the fit-only feature statistics."""

import argparse
import datetime as dt
import fcntl
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
import torch

from pmf.encoder import sha256_file
from .common import atomic_json, ROOT, SPLITS


def prepare():
    source = ROOT / "data/splits/camelyon16_v1/train.csv"
    if (SPLITS / "protocol.json").exists():
        protocol = json.loads((SPLITS / "protocol.json").read_text())
        if protocol["source_manifest_sha256"] != sha256_file(source):
            raise ValueError("Original development-training manifest changed")
        for name, expected in protocol["manifest_sha256"].items():
            if sha256_file(SPLITS / name) != expected:
                raise ValueError(f"Mechanism split changed: {name}")
        return protocol
    if SPLITS.exists():
        raise ValueError("Partial split directory exists; inspect before retrying")
    frame = pd.read_csv(source)
    assert len(frame) == 216 and (frame.official_split == "development").all()
    assert frame.slide_id.is_unique and frame.md5.is_unique
    strata = frame.center.astype(str) + ":" + frame.lesion_class
    fit, holdout = next(StratifiedShuffleSplit(n_splits=1, test_size=44, random_state=20261116).split(frame, strata))
    SPLITS.mkdir(parents=True)
    manifests = {}
    counts = {}
    for name, index in (("fit", fit), ("holdout", holdout)):
        subset = frame.iloc[index].sort_values("slide_id").reset_index(drop=True)
        path = SPLITS / (name + ".csv")
        subset.to_csv(path, index=False)
        manifests[path.name] = sha256_file(path)
        counts[name] = {"slides": len(subset), "positive": int(subset.binary_label.sum()),
                        "strata": subset.groupby(["center", "lesion_class"]).size().to_dict()}
        counts[name]["strata"] = {f"{c}:{s}": int(n) for (c, s), n in counts[name]["strata"].items()}
    assert not set(frame.iloc[fit].slide_id) & set(frame.iloc[holdout].slide_id)
    protocol = {"source_manifest_sha256": sha256_file(source), "manifest_sha256": manifests,
                "split_seed": 20261116, "counts": counts,
                "split_unit": "slide; patient independence not established",
                "prior_54_validation_slides_used": False, "official_test_used": False,
                "pixel_masks_used": False, "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    atomic_json(SPLITS / "protocol.json", protocol)
    return protocol


class FeatureSlides:
    def __init__(self, manifest: str | Path):
        self.manifest = Path(manifest)
        self.frame = pd.read_csv(manifest)
        if (self.frame.official_split != "development").any():
            raise ValueError("Official test data are prohibited in this experiment")
        self.slides = []
        for row in self.frame.itertuples(index=False):
            with h5py.File(row.feature_path, "r") as f:
                if not f.attrs.get("complete", False):
                    raise ValueError(f"Incomplete feature cache: {row.feature_path}")
                slide = {name: torch.from_numpy(f[name][:]) for name in [
                    "low_features", "high_features", "low_coordinates", "high_coordinates", "parent_indices"]}
                slide.update({"slide_id": row.slide_id, "label": int(row.binary_label),
                              "encoder_sha256": f.attrs["encoder_sha256"]})
            self.slides.append(slide)

    def __len__(self):
        return len(self.slides)


def fit_statistics(slides: FeatureSlides, output: Path) -> dict[str, torch.Tensor]:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _fit_statistics(slides, output)


def _fit_statistics(slides: FeatureSlides, output: Path) -> dict[str, torch.Tensor]:
    manifest_hash = sha256_file(slides.manifest)
    encoder_hashes = sorted({s["encoder_sha256"] for s in slides.slides})
    if len(encoder_hashes) != 1:
        raise ValueError("Mixed encoder checkpoints in training features")
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_path = output.with_suffix(".npz")
    metadata_path = output.with_suffix(".json")
    if cache_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["training_manifest_sha256"] != manifest_hash or metadata["encoder_sha256"] != encoder_hashes[0]:
            raise ValueError("Feature statistics belong to a different training split/encoder")
        with np.load(cache_path) as stored:
            return {name: torch.from_numpy(stored[name].copy()) for name in stored.files}
    arrays, counts = {}, {}
    for scale in ("low", "high"):
        total = np.zeros(768, dtype=np.float64)
        squares = np.zeros(768, dtype=np.float64)
        count = 0
        for slide in slides.slides:
            values = slide[scale + "_features"].numpy()
            for start in range(0, len(values), 4096):
                block = values[start:start + 4096].astype(np.float64)
                total += block.sum(0)
                squares += np.square(block).sum(0)
                count += len(block)
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean * mean, 1e-8))
        arrays[scale + "_mean"] = mean.astype(np.float32)
        arrays[scale + "_std"] = std.astype(np.float32)
        counts[scale] = count
    np.savez(cache_path, **arrays)
    metadata_path.write_text(json.dumps({"training_manifest_sha256": manifest_hash,
                                        "encoder_sha256": encoder_hashes[0], "counts": counts,
                                        "included_slides": [s["slide_id"] for s in slides.slides],
                                        "validation_included": False}, indent=2) + "\n")
    return {name: torch.from_numpy(values) for name, values in arrays.items()}


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(prepare(), indent=2))
    fit_statistics(FeatureSlides(SPLITS / "fit.csv"), SPLITS / "feature_statistics")


if __name__ == "__main__":
    main()
