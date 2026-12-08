"""Normalization statistics and per-slide tensors of the 4x4 CTransPath spatial tokens."""

from __future__ import annotations

import os

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.selection import child_slots
from .common import normalize, ROOT
from .extract_ctranspath_spatial_tokens import OUT as SPATIAL_DIR
from .probes import linear


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


OUT = ROOT / "runs/experiments/spatial_pmf_v1"


def compute_spatial_stats(fit_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute per-channel mean/std of 5x spatial tokens strictly on the 172 fit slides."""
    stats_path = OUT / "spatial_stats.npz"
    if stats_path.exists():
        with np.load(stats_path) as z:
            return {k: z[k] for k in z.files}
    s2_sum = np.zeros(384, dtype=np.float64)
    s2_sq = np.zeros(384, dtype=np.float64)
    s3_sum = np.zeros(768, dtype=np.float64)
    s3_sq = np.zeros(768, dtype=np.float64)
    count = 0
    for row in fit_df.itertuples(index=False):
        with h5py.File(SPATIAL_DIR / f"{row.slide_id}.h5", "r") as h:
            s2 = h["low_spatial_s2"][:].reshape(-1, 384).astype(np.float64)
            s3 = h["low_spatial_s3"][:].reshape(-1, 768).astype(np.float64)
        s2_sum += s2.sum(0)
        s2_sq += (s2 * s2).sum(0)
        s3_sum += s3.sum(0)
        s3_sq += (s3 * s3).sum(0)
        count += len(s2)
    s2_mean = (s2_sum / count).astype(np.float32)
    s2_std = np.sqrt(np.maximum(s2_sq / count - s2_mean**2, 1e-6)).astype(np.float32)
    s3_mean = (s3_sum / count).astype(np.float32)
    s3_std = np.sqrt(np.maximum(s3_sq / count - s3_mean**2, 1e-6)).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(stats_path, s2_mean=s2_mean, s2_std=s2_std, s3_mean=s3_mean, s3_std=s3_std)
    return dict(s2_mean=s2_mean, s2_std=s2_std, s3_mean=s3_mean, s3_std=s3_std)


def load_slide_tensors(row, stats, sp_stats, verifier_state, device):
    with h5py.File(row.feature_path, "r") as h:
        low_raw = h["low_features"][:]
        high_raw = h["high_features"][:]
        low_rc = h["low_grid_rc"][:]
        high_rc = h["high_grid_rc"][:]
        parents = h["parent_indices"][:]
    with h5py.File(SPATIAL_DIR / f"{row.slide_id}.h5", "r") as sh:
        s2_raw = sh["low_spatial_s2"][:]
        s3_raw = sh["low_spatial_s3"][:]

    low = normalize(low_raw, "low", stats)
    high = normalize(high_raw, "high", stats)
    s2 = ((torch.as_tensor(s2_raw, device=device).float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).half()
    s3 = ((torch.as_tensor(s3_raw, device=device).float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).half()
    slots = torch.as_tensor(child_slots(high_rc), device=device, dtype=torch.long)
    parents_t = torch.as_tensor(parents, device=device, dtype=torch.long)
    low_rc_t = torch.as_tensor(low_rc, device=device, dtype=torch.long)
    teacher_logits = linear(high, verifier_state).detach()
    return dict(
        low=low, high=high, s2=s2, s3=s3,
        low_rc=low_rc_t, parents=parents_t, slots=slots,
        teacher=teacher_logits,
        grid_np=high_rc, low_rc_np=low_rc, parents_np=parents,
    )
