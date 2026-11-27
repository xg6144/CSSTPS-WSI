"""CAMELYON16 manifests, selective HDF5 access and the frozen local evidence teacher."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit

from pmf.encoder import sha256_file
from .evidence_data import OUTPUT as EVIDENCE
from .mechanism import ROOT, SPLITS
from .precision_acquisition_data import load_teacher
from .train import atomic_json


OUTPUT = ROOT / "runs/experiments/whole_grid_field_v1"
STATS = SPLITS / "feature_statistics.npz"
MANIFESTS = {"fit": SPLITS / "fit.csv", "dev44": SPLITS / "holdout.csv",
             "dev54": ROOT / "data/splits/camelyon16_v1/validation.csv"}
SEEDS = (42, 123, 2026)
REGIMES = ("weak", "mask7")
ENCODER = "7c998680060c8743551a412583fac689db43cec07053b72dfec6dcd810113539"
LABELS = ROOT / "runs/experiments/utility_diagnostics_v1/mask_labels"
CLAM_SOURCE = ROOT / "vendor/clam_sb/model_clam.py"
PLAN = OUTPUT / "protocol.json"


def manifest(role):
    frame = pd.read_csv(MANIFESTS[role])
    if not frame.slide_id.is_unique or not frame.official_split.eq("development").all():
        raise ValueError("Expected unique development slides")
    return frame


def prepare():
    frames = [manifest(role) for role in MANIFESTS]
    all_rows = pd.concat(frames)
    if [len(frame) for frame in frames] != [172, 44, 54] or not all_rows.md5.is_unique:
        raise ValueError("Development split identity or size mismatch")
    positive = frames[0][frames[0].binary_label.eq(1)]
    strata = positive.center.astype(str) + "_" + positive.lesion_class
    draw = StratifiedShuffleSplit(n_splits=1, test_size=7, random_state=20261119)
    _, chosen = next(draw.split(positive, strata))
    timing = sorted(frames[2].slide_id, key=lambda sid: hashlib.sha256(("timing:" + sid).encode()).digest())[:4]
    info = {"protocol_sha256": sha256_file(PLAN), "manifests": {k: sha256_file(v) for k,v in MANIFESTS.items()},
            "statistics_sha256": sha256_file(STATS), "encoder_sha256": ENCODER,
            "mask7": sorted(positive.iloc[chosen].slide_id), "timing": timing,
            "teacher_sha256": sha256_file(EVIDENCE / "cache/initial.pt"), "clam_sha256": sha256_file(CLAM_SOURCE)}
    if info["clam_sha256"] != json.loads(PLAN.read_text())["clam_source_sha256"]:
        raise ValueError("Upstream CLAM source changed")
    path = OUTPUT / "design.json"
    if path.exists():
        if json.loads(path.read_text()) != info:
            raise ValueError("Experiment inputs changed")
    else:
        atomic_json(path, info)
    return info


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


def fit_mask_teacher():
    design = json.loads((OUTPUT / "design.json").read_text())
    stats = statistics("cpu")
    rng = np.random.default_rng(20261119)
    features, labels, counts = [], [], {}
    for row in manifest("fit").itertuples(index=False):
        if row.binary_label and row.slide_id not in design["mask7"]:
            continue
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            if row.binary_label:
                with np.load(LABELS / (row.slide_id + ".npz")) as data:
                    local = data["diagnostic_label"]
            else:
                local = np.zeros(len(h["high_features"]), dtype=np.int8)
            counts[row.slide_id] = {}
            for label, limit in ((0, 96), (1, 1024)):
                eligible = np.flatnonzero(local == label)
                selected = rng.choice(eligible, size=min(limit, len(eligible)), replace=False)
                counts[row.slide_id][str(label)] = len(selected)
                if len(selected):
                    features.append(normalize(selected_features(h, selected), "high", stats).float().numpy())
                    labels.append(np.full(len(selected), label))
    probe = LogisticRegression(C=.01, class_weight="balanced", max_iter=500, random_state=42)
    probe.fit(np.concatenate(features), np.concatenate(labels))
    if np.max(probe.n_iter_) >= 500:
        raise RuntimeError("Masked teacher did not converge")
    state = {"weight": torch.from_numpy(probe.coef_.astype(np.float32)),
             "bias": torch.from_numpy(probe.intercept_.astype(np.float32))}
    torch.save(state, OUTPUT / "mask7_teacher.pt")
    atomic_json(OUTPUT / "mask7_teacher.json", {"counts": counts, "slides_with_masks": design["mask7"],
                "positive_tiles": int(np.concatenate(labels).sum()), "examples": sum(map(len, labels)),
                "iterations": int(probe.n_iter_[0]), "checkpoint_sha256": sha256_file(OUTPUT / "mask7_teacher.pt")})


def local_teacher(regime, device):
    if regime == "weak":
        teacher = load_teacher().to(device).eval()
        return lambda features: teacher(features.float()).reshape(-1)
    if regime != "mask7":
        raise ValueError("Unknown supervision regime")
    state = torch.load(OUTPUT / "mask7_teacher.pt", map_location=device, weights_only=True)
    return lambda features: torch.nn.functional.linear(features.float(), state["weight"], state["bias"]).reshape(-1)
