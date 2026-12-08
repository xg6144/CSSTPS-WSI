"""Shared paths, development manifests, feature statistics and small file helpers."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data/splits/camelyon16_mechanism_v1"
STATS = SPLITS / "feature_statistics.npz"
MANIFESTS = {"fit": SPLITS / "fit.csv", "dev44": SPLITS / "holdout.csv",
             "dev54": ROOT / "data/splits/camelyon16_v1/validation.csv"}
ENCODER = "7c998680060c8743551a412583fac689db43cec07053b72dfec6dcd810113539"
LABELS = ROOT / "runs/experiments/utility_diagnostics_v1/mask_labels"
STUDY = ROOT / "runs/experiments/pmf_focus_rank_v1"


def manifest(role):
    frame = pd.read_csv(MANIFESTS[role])
    if not frame.slide_id.is_unique or not frame.official_split.eq("development").all():
        raise ValueError("Expected unique development slides")
    return frame


def statistics(device):
    with np.load(STATS) as values:
        return {k: torch.as_tensor(values[k], device=device) for k in values.files}


def normalize(features, scale, stats):
    tensor = torch.as_tensor(features, device=stats[scale + "_mean"].device)
    return ((tensor.float() - stats[scale + "_mean"]) / stats[scale + "_std"]).half()


def selected_features(h5, indices):
    """Read only the requested original rows, preserving reveal order."""
    dataset = h5["high_features"]
    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or len(indices) != len(np.unique(indices)):
        raise ValueError("Expected a unique 1-D tile selection")
    if np.any(indices < 0) or np.any(indices >= len(dataset)):
        raise IndexError("Selected tile outside the tissue grid")
    offset = dataset.id.get_offset()
    if offset is not None and dataset.chunks is None and dataset.compression is None:
        values = np.memmap(h5.filename, mode="r", dtype=dataset.dtype, offset=offset, shape=dataset.shape)
        return values[indices]
    order = np.argsort(indices)
    return dataset[indices[order]][np.argsort(order)]


def check_h5(h5, sid):
    if h5.attrs["slide_id"] != sid or h5.attrs["encoder_sha256"] != ENCODER or not h5.attrs["complete"]:
        raise ValueError(f"Incompatible feature cache for {sid}")


def development():
    parts = []
    fitted = set(manifest("fit").slide_id)
    for role, expected in (("dev54", (11, 32)), ("dev44", (9, 26))):
        df = manifest(role)
        df = df[df.lesion_class.isin(("micro", "negative"))].copy()
        counts = tuple(int(df.lesion_class.eq(k).sum()) for k in ("micro", "negative"))
        if counts != expected or not df.exhaustive_annotation.all() or fitted.intersection(df.slide_id):
            raise ValueError("Incorrect development population")
        parts.append(df.assign(role=role, stage=df.lesion_class))
    result = pd.concat(parts, ignore_index=True).sort_values("slide_id")
    if not result.slide_id.is_unique:
        raise ValueError("Overlapping development slides")
    return result


def setup(seed, device):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device(device)


def ordered(ids, prefix):
    return sorted(ids, key=lambda sid: hashlib.sha256((prefix + sid).encode()).digest())


def atomic_json(path, values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2) + "\n")
    os.replace(temporary, path)


def freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing frozen file differs: {path.name}")
        return
    with path.open("xb") as output:
        output.write(content)


def freeze_json(path, value):
    freeze(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())
