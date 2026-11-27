"""Feature loading, training-only statistics, and budget-audited observations."""

import hashlib
import fcntl
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from pmf import PMFBatch
from pmf.encoder import sha256_file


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


def observation_indices(slide, budget: float, observation_seed: int, epoch: int,
                        target_count: int = 512, phase: str = "train"):
    key = f"{slide['slide_id']}:{observation_seed}:{epoch}:{phase}".encode()
    seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
    generator = np.random.default_rng(seed)
    count = len(slide["high_features"])
    limit = math.floor(budget * count)
    permutation = generator.permutation(count)
    observed = permutation[:limit]
    targets = permutation[limit:limit + target_count]
    assert len(set(observed.tolist()) & set(targets.tolist())) == 0
    return observed, targets


def make_batch(slide, budget: float, observation_seed: int, epoch: int,
               device: torch.device, target_count: int = 512, phase: str = "train"):
    observed, query = observation_indices(slide, budget, observation_seed, epoch, target_count, phase)
    oi, qi = torch.from_numpy(observed), torch.from_numpy(query)
    low = slide["low_features"].float().to(device).unsqueeze(0)
    high = slide["high_features"][oi].float().to(device).unsqueeze(0)
    target = slide["high_features"][qi].float().to(device).unsqueeze(0)
    batch = PMFBatch(
        low_features=low, low_coordinates=slide["low_coordinates"].to(device).unsqueeze(0),
        observed_features=high, observed_coordinates=slide["high_coordinates"][oi].to(device).unsqueeze(0),
        observed_parent_indices=slide["parent_indices"][oi].to(device).unsqueeze(0),
        query_coordinates=slide["high_coordinates"][qi].to(device).unsqueeze(0),
        query_parent_indices=slide["parent_indices"][qi].to(device).unsqueeze(0),
        low_valid=torch.ones(low.shape[:2], dtype=torch.bool, device=device),
        observed_valid=torch.ones(high.shape[:2], dtype=torch.bool, device=device),
        query_valid=torch.ones(target.shape[:2], dtype=torch.bool, device=device),
    )
    audit = {"total_candidates": len(slide["high_features"]), "observed_count": len(observed),
             "budget_fraction": budget, "budget_limit": math.floor(budget * len(slide["high_features"])),
             "observed_indices_sha256": hashlib.sha256(observed.tobytes()).hexdigest()}
    return batch, target, audit
