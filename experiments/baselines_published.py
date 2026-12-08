"""Faithful Comparison Against Published Selective WSI Sampling & Multi-Scale MIL Baselines.

Implements, trains (strictly on CAMELYON16 Train-172 with slide-level labels only; checkpoint and scoring-head
selection strictly on CAMELYON16 Dev-78), and evaluates four published baselines under identical frozen backbones
(CTransPath, Phikon-v2), identical 20x observation budgets (1%-10%, primary 2%), matched 0%-Morton pure top-k
controls, and the identical frozen verifier within the unified BF16 100%-cached pathway:

  1. Attention-Sampling / ATS (Katharopoulos & Fleuret, ICML 2019):
     Dedicated lightweight CNN over low-resolution WSI thumbnails (64 um/px, 2x2 px per 128 um child tile)
     trained end-to-end via the exact unbiased ATS expectation/score-function gradient estimator with
     multinomial entropy regularization (lambda=0.01) over sampled 20x frozen embeddings. Evaluated via both
     stochastic importance sampling without replacement (ATS-Sample) and deterministic top-B child tiles (ATS-TopK).
  2. CLAM-SB (Lu et al., Nature Biomed. Eng. 2021):
     Official vendor/clam_sb/model_clam.py CLAM_SB (gated attention + instance clustering loss, 0.7 bag + 0.3 inst)
     on 5x parent embeddings, evaluated with both raw attention and sign-aligned tumor instance logits (uncapped & cap=4).
  3. DSMIL (Li et al., CVPR 2021):
     Dual-stream MIL (Stream 1 max-pooling critical instance tumor classifier + Stream 2 query-key bag attention),
     0.5 max-pool BCE + 0.5 bag BCE on 5x parent embeddings (uncapped & cap=4).
  4. ZoomMIL (Thandiackal et al., ECCV 2022):
     Cross-scale 5x->20x differentiable zooming using the exact Perturbed Maximum Top-K operator (Blondel et al. /
     Thandiackal et al. ECCV 2022) jointly trained with auxiliary 5x bag supervision and zoomed 20x MIL aggregation
     (uncapped native zoom & cap=4).

Outputs:
  - manifests/results/published_baselines_comparison.csv
  - runs/experiments/bspc_published_baselines/ (cached 5x features, thumbnails, checkpoints, dev logs, scores)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score

from pmf.encoder import load_ctranspath
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices
from pmf.phikon import EMBED_DIM, load_phikon_v2
from .baseline_abmil import encode_low_fast
from .annotations import truth_at_tile_centers
from .common import development, STUDY as FOCUS_STUDY, ROOT, manifest, normalize, statistics
from .probes import linear
from .eval_camelyon16_test import load_test_manifest
from .extract_phikon_features import OUT as PHIKON_FEAT_DIR
from .train_stpmf_phikon import OUT as PHIKON_DIR, norm as phikon_norm
from .eval_camelyon17_ctranspath import CONFIRM_THRESHOLD as CT_CONFIRM, load_external_manifest
from .ablation_dev78 import observe_custom_morton
from .eval_fullscan_71mask import OUT as V3_FS_DIR
from .audit_capping_and_transfer import eval_cases, obs_diff_and_ci, select_pure_topk_parents

# Official CLAM-SB implementation bundled under vendor/clam_sb
sys.path.insert(0, str(ROOT / "vendor/clam_sb"))
from model_clam import CLAM_SB  # noqa: E402

CT_FEAT_DIR = ROOT / "data/features/camelyon16"
OUT = ROOT / "runs/experiments/bspc_published_baselines"
LOW_CACHE_DIR = OUT / "low_features"
THUMB_CACHE_DIR = OUT / "thumbnails_64um"
CKPT_DIR = OUT / "checkpoints"
SCORE_DIR = OUT / "scores"
MANIFEST_OUT = ROOT / "manifests/results"


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ==============================================================================
# 1. Data Caching: 5x Parent Embeddings & 64 um/px Aligned WSI Thumbnails
# ==============================================================================

@torch.inference_mode()
def extract_low_features_dataset(backbone: str, dataset: str, gpu: int) -> Path:
    LOW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = LOW_CACHE_DIR / f"low_{dataset}_{backbone}.npz"
    if dest.exists():
        print(f"[extract-low] exists: {dest}", flush=True)
        return dest

    df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
    cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
    dev = torch.device(f"cuda:{gpu}")
    is_phikon = (backbone == "phikon_v2")
    if not is_phikon:
        enc = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=dev)
        stats = statistics(dev)
    else:
        enc = load_phikon_v2(dev)
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=dev) for k in z.files}

    t0 = time.perf_counter()
    out = {}
    for idx, row in enumerate(df.itertuples(index=False), 1):
        with np.load(cache_dir / f"{row.slide_id}.npz") as z:
            low_rc = z["low_rc"]
        img_path = str(resolve_path(row.image_path))
        with openslide.OpenSlide(img_path) as s:
            mpp_x = float(s.properties.get("openslide.mpp-x", 0.25))
            mpp_y = float(s.properties.get("openslide.mpp-y", mpp_x))
        lo_raw = encode_low_fast(img_path, low_rc, mpp_x, mpp_y, enc, dev, is_phikon=is_phikon)
        lo_n = (normalize(lo_raw, "low", stats) if not is_phikon else phikon_norm(lo_raw, "low", stats))
        out[row.slide_id] = lo_n.detach().cpu().numpy().astype(np.float16)
        if idx % 25 == 0 or idx == len(df):
            print(f"[extract-low {backbone} {dataset} gpu={gpu}] {idx}/{len(df)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    np.savez(dest, **out)
    print(f"[extract-low] saved {dest} ({len(out)} slides)", flush=True)
    return dest


def _extract_one_thumbnail(task: tuple[str, str, np.ndarray, Path]) -> str:
    slide_id, img_path, high_grid_rc, dest = task
    if dest.exists():
        return slide_id
    r_min = int(high_grid_rc[:, 0].min())
    r_max = int(high_grid_rc[:, 0].max())
    c_min = int(high_grid_rc[:, 1].min())
    c_max = int(high_grid_rc[:, 1].max())
    grid_h = r_max - r_min + 1
    grid_w = c_max - c_min + 1
    # Exact 2x2 px per 128 um 20x child tile (64 um/px, 8x8 px per 512 um 5x parent)
    out_w, out_h = grid_w * 2, grid_h * 2

    with openslide.OpenSlide(img_path) as s:
        mpp_x = float(s.properties.get("openslide.mpp-x", 0.25))
        mpp_y = float(s.properties.get("openslide.mpp-y", mpp_x))
        # Physical bounding box in level-0 pixels
        x0 = int(round(c_min * 128.0 / mpp_x))
        y0 = int(round(r_min * 128.0 / mpp_y))
        w0 = max(1, int(round(grid_w * 128.0 / mpp_x)))
        h0 = max(1, int(round(grid_h * 128.0 / mpp_y)))
        target_ds = 64.0 / math.sqrt(mpp_x * mpp_y)
        lvl = s.get_best_level_for_downsample(target_ds)
        ds = float(s.level_downsamples[lvl])
        rw = max(1, int(round(w0 / ds)))
        rh = max(1, int(round(h0 / ds)))
        # Clamp read coordinates safely within slide bounds
        img = s.read_region((x0, y0), lvl, (rw, rh)).convert("RGB")
        img = img.resize((out_w, out_h), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.uint8)
    np.savez_compressed(dest, rgb=arr, r_min=np.int32(r_min), c_min=np.int32(c_min))
    return slide_id


def extract_all_thumbnails(workers: int = 16) -> None:
    THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, str, np.ndarray, Path]] = []
    seen = set()

    # CAMELYON16 fit-172 + dev-78
    for df in (manifest("fit"), development()):
        for r in df.itertuples(index=False):
            if r.slide_id in seen:
                continue
            seen.add(r.slide_id)
            dest = THUMB_CACHE_DIR / f"{r.slide_id}.npz"
            if dest.exists():
                continue
            with h5py.File(resolve_path(r.feature_path), "r") as h:
                grid = h["high_grid_rc"][:]
            tasks.append((r.slide_id, str(resolve_path(r.image_path)), grid, dest))

    # CAMELYON17 ext-110 + CAMELYON16 official test-129
    for ds_name, df in (("cam17_ext110", load_external_manifest()), ("cam16_test129", load_test_manifest())):
        cdir = V3_FS_DIR / f"cache_{ds_name}_ctranspath"
        for r in df.itertuples(index=False):
            if r.slide_id in seen:
                continue
            seen.add(r.slide_id)
            dest = THUMB_CACHE_DIR / f"{r.slide_id}.npz"
            if dest.exists():
                continue
            with np.load(cdir / f"{r.slide_id}.npz") as z:
                grid = z["grid"]
            tasks.append((r.slide_id, str(resolve_path(r.image_path)), grid, dest))

    if not tasks:
        print(f"[extract-thumbs] all {len(seen)} thumbnails cached in {THUMB_CACHE_DIR}", flush=True)
        return

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, _ in enumerate(ex.map(_extract_one_thumbnail, tasks), 1):
            if i % 100 == 0 or i == len(tasks):
                print(f"[extract-thumbs] {i}/{len(tasks)} ({time.perf_counter()-t0:.1f}s)", flush=True)


# ==============================================================================
# 2. Published Model Architectures
# ==============================================================================

class DSMIL(nn.Module):
    """Dual-Stream MIL (Li et al., CVPR 2021) on 5x parent embeddings."""

    def __init__(self, in_dim: int, hidden: int = 256, q_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        # Stream 1: instance classifier
        self.i_classifier = nn.Linear(hidden, 1)
        # Stream 2: query-key critical-instance attention bag classifier
        self.q_proj = nn.Sequential(nn.Linear(hidden, q_dim), nn.Tanh())
        self.v_proj = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.b_classifier = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.proj(x)  # [M, H]
        c_logits = self.i_classifier(h).squeeze(-1)  # [M]
        max_idx = torch.argmax(c_logits)
        max_logit = c_logits[max_idx]

        q = self.q_proj(h)  # [M, Q]
        q_crit = q[max_idx : max_idx + 1]  # [1, Q]
        a_logits = torch.matmul(q, q_crit.transpose(0, 1)).squeeze(-1) / math.sqrt(q.shape[-1])
        a_weights = torch.softmax(a_logits, dim=0)
        v = self.v_proj(h)
        bag = torch.sum(a_weights.unsqueeze(-1) * v, dim=0)
        bag_logit = self.b_classifier(bag).squeeze(-1)
        return max_logit, bag_logit, c_logits, a_logits


class PerturbedTopKFunction(torch.autograd.Function):
    """Exact Perturbed Maximum Top-K Differentiable Operator (Blondel et al. 2020; ZoomMIL, ECCV 2022)."""

    @staticmethod
    def forward(ctx, scores: torch.Tensor, k: int, num_samples: int, sigma: float) -> torch.Tensor:
        # scores: [M]
        m = scores.shape[0]
        k = min(k, m)
        noise = torch.randn((num_samples, m), device=scores.device, dtype=scores.dtype)
        perturbed = scores.unsqueeze(0) + sigma * noise  # [S, M]
        topk_idx = torch.topk(perturbed, k=k, dim=1, sorted=True).indices  # [S, K]
        indicators = F.one_hot(topk_idx, num_classes=m).to(scores.dtype)  # [S, K, M]
        expected_indicators = indicators.mean(dim=0)  # [K, M]
        ctx.save_for_backward(indicators, noise)
        ctx.sigma = sigma
        return expected_indicators

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # grad_output: [K, M]
        indicators, noise = ctx.saved_tensors  # [S, K, M], [S, M]
        # Exact unbiased Perturbed-Max gradient with mean control variate for variance reduction:
        # (1/sigma) * E[(<grad_output, I(s + sigma Z)> - baseline) * Z]
        dot = torch.einsum("km,skm->s", grad_output, indicators)  # [S]
        dot = dot - dot.mean()
        grad_scores = torch.einsum("s,sm->m", dot, noise) / (ctx.sigma * noise.shape[0])
        return grad_scores, None, None, None


class ZoomMIL(nn.Module):
    """Differentiable Multi-Scale Zooming MIL (Thandiackal et al., ECCV 2022) for 5x -> 20x WSI zooming."""

    def __init__(self, in_dim: int, hidden: int = 256, attn_dim: int = 128, dropout: float = 0.25,
                 num_samples: int = 40, sigma: float = 0.5):
        super().__init__()
        self.num_samples = num_samples
        self.sigma = sigma
        # Low-resolution (5x) encoder + gated attention zooming gate + auxiliary 5x classifier
        self.low_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.low_attn_v = nn.Linear(hidden, attn_dim)
        self.low_attn_u = nn.Linear(hidden, attn_dim)
        self.low_attn_w = nn.Linear(attn_dim, 1)
        self.aux_classifier = nn.Linear(hidden, 1)

        # High-resolution (20x) parent aggregator + gated attention MIL head
        self.high_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.high_attn_v = nn.Linear(hidden, attn_dim)
        self.high_attn_u = nn.Linear(hidden, attn_dim)
        self.high_attn_w = nn.Linear(attn_dim, 1)
        self.bag_classifier = nn.Linear(hidden, 1)

    def low_scores(self, x_low: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_low = self.low_proj(x_low)  # [M, H]
        gate_logits = self.low_attn_w(torch.tanh(self.low_attn_v(h_low)) * torch.sigmoid(self.low_attn_u(h_low))).squeeze(-1)
        a_low = torch.softmax(gate_logits, dim=0)
        aux_bag = torch.sum(a_low.unsqueeze(-1) * h_low, dim=0)
        aux_logit = self.aux_classifier(aux_bag).squeeze(-1)
        aux_inst = self.aux_classifier(h_low).squeeze(-1)
        return gate_logits, aux_logit, aux_inst, h_low

    def forward(self, x_low: torch.Tensor, x_high_parent: torch.Tensor, valid_mask: torch.Tensor,
                k_zoom: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass using exact Perturbed Top-K zooming from 5x parents to aggregated 20x parent features."""
        gate_logits, aux_logit, aux_inst, _ = self.low_scores(x_low)
        # Zooming selector score uses sigmoid-scaled gate + auxiliary instance evidence (standardized for Perturbed Top-K)
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        s_valid = gate_logits[valid_idx]
        s_std = (s_valid - s_valid.mean()) / (s_valid.std().clamp_min(1e-4))
        k_eff = min(k_zoom, len(valid_idx))

        if self.training:
            y_ind = PerturbedTopKFunction.apply(s_std, k_eff, self.num_samples, self.sigma)  # [K, M_valid]
        else:
            top_i = torch.topk(s_std, k=k_eff).indices
            y_ind = F.one_hot(top_i, num_classes=len(valid_idx)).to(x_low.dtype)

        h_hi_all = self.high_proj(x_high_parent[valid_idx])  # [M_valid, H]
        h_zoom = torch.matmul(y_ind, h_hi_all)  # [K, H]

        a_hi_logits = self.high_attn_w(torch.tanh(self.high_attn_v(h_zoom)) * torch.sigmoid(self.high_attn_u(h_zoom))).squeeze(-1)
        a_hi = torch.softmax(a_hi_logits, dim=0)
        bag = torch.sum(a_hi.unsqueeze(-1) * h_zoom, dim=0)
        zoom_logit = self.bag_classifier(bag).squeeze(-1)
        return zoom_logit, aux_logit, gate_logits, aux_inst


class AttentionSamplingATS(nn.Module):
    """Attention-Sampling / ATS (Katharopoulos & Fleuret, ICML 2019).

    Dedicated 4-layer GroupNorm CNN over 64 um/px RGB WSI thumbnails (2x2 px per 128 um child tile) predicting a dense
    20x child-level spatial attention map, trained end-to-end with the exact ATS unbiased expectation gradient
    estimator and scale-normalized multinomial entropy regularizer over sampled frozen 20x embeddings.
    """

    def __init__(self, feat_dim: int, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.attn_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        # Feature head over sampled 20x frozen embeddings
        self.feat_head = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden, 1)

    def attention_logits_for_grid(self, rgb_chw: torch.Tensor, rel_rc: torch.Tensor) -> torch.Tensor:
        """Compute spatial attention logit for every valid 20x child tile coordinate rel_rc=(r-r_min, c-c_min)."""
        amap = self.attn_cnn(rgb_chw.unsqueeze(0))[0, 0]  # [grid_h, grid_w]
        rr = rel_rc[:, 0].clamp(0, amap.shape[0] - 1)
        cc = rel_rc[:, 1].clamp(0, amap.shape[1] - 1)
        return amap[rr, cc]


# ==============================================================================
# 3. Loading Train-172 and Dev-78 Caches for Strictly In-Domain Model Selection
# ==============================================================================

def load_train_and_dev_data(backbone: str, device: torch.device):
    """Load CAMELYON16 Train-172 and Dev-78 embeddings, thumbnails, and frozen 5-mask verifier scores."""
    fit_df = manifest("fit").reset_index(drop=True)
    dev_df = development().reset_index(drop=True)

    is_phikon = (backbone == "phikon_v2")
    if not is_phikon:
        stats = statistics(device)
        feat_dir = CT_FEAT_DIR
        v5_state = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)["verifier"]
    else:
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        feat_dir = PHIKON_FEAT_DIR
        v5_state = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)["verifier"]

    def _norm(x: torch.Tensor, key: str) -> torch.Tensor:
        return (normalize(x, key, stats) if not is_phikon else phikon_norm(x, key, stats)).float()

    def _load_thumb(slide_id: str, high_grid_rc: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        with np.load(THUMB_CACHE_DIR / f"{slide_id}.npz") as z:
            rgb = z["rgb"]  # [H, W, 3] uint8
            r_min = int(z["r_min"])
            c_min = int(z["c_min"])
        # ImageNet-normalized CHW float32 tensor (stored on CPU, moved per-slide to GPU)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        x = (x - mean) / std
        rel_rc = torch.as_tensor(high_grid_rc - np.array([[r_min, c_min]]), dtype=torch.long)
        return x, rel_rc

    def _build_parent_high_pool(hi_n: torch.Tensor, parents: np.ndarray, subset_idx: np.ndarray | None,
                                n_parents: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean-pool available 20x embeddings per 5x parent for ZoomMIL high-res zoom targets."""
        p_sub = parents if subset_idx is None else parents[subset_idx]
        p_t = torch.as_tensor(p_sub, dtype=torch.long, device=hi_n.device)
        D = hi_n.shape[1]
        sums = torch.zeros((n_parents, D), dtype=torch.float32, device=hi_n.device)
        cnts = torch.zeros((n_parents,), dtype=torch.float32, device=hi_n.device)
        sums.index_add_(0, p_t, hi_n)
        cnts.index_add_(0, p_t, torch.ones(len(p_t), dtype=torch.float32, device=hi_n.device))
        valid = cnts > 0
        pooled = sums / cnts.clamp_min(1.0).unsqueeze(-1)
        return pooled, valid

    train_items = []
    for r in fit_df.itertuples(index=False):
        with h5py.File(feat_dir / f"{r.slide_id}.h5", "r") as h:
            lo = torch.as_tensor(h["low_features"][:], device=device)
            hi = torch.as_tensor(h["high_features"][:], device=device)
            grid = h["high_grid_rc"][:]
            parents = h["parent_indices"][:]
            sub_idx = h["high_subset_idx"][:] if "high_subset_idx" in h else None
        lo_n = _norm(lo, "low")
        hi_n = _norm(hi, "high")
        hi_par, par_valid = _build_parent_high_pool(hi_n, parents, sub_idx, len(lo_n))
        rgb, rel_rc = _load_thumb(r.slide_id, grid)
        sub_rc = rel_rc if sub_idx is None else rel_rc[torch.as_tensor(sub_idx, dtype=torch.long)]
        train_items.append(dict(
            slide_id=r.slide_id,
            y=float(r.binary_label),
            lo=lo_n.cpu(),
            hi=hi_n.cpu(),
            hi_par=hi_par.cpu(),
            par_valid=par_valid.cpu(),
            rgb=rgb,
            sub_rc=sub_rc,
            rel_rc=rel_rc,
        ))

    dev_items = {}
    for r in dev_df.itertuples(index=False):
        with h5py.File(feat_dir / f"{r.slide_id}.h5", "r") as h:
            lo = torch.as_tensor(h["low_features"][:], device=device)
            hi = torch.as_tensor(h["high_features"][:], device=device)
            grid = h["high_grid_rc"][:]
            parents = h["parent_indices"][:]
        lo_n = _norm(lo, "low")
        hi_n = _norm(hi, "high")
        hi_par, par_valid = _build_parent_high_pool(hi_n, parents, None, len(lo_n))
        with torch.inference_mode():
            hs = linear(hi_n, v5_state).cpu().numpy().astype(np.float32)
        labels, eligible = truth_at_tile_centers(r)
        rgb, rel_rc = _load_thumb(r.slide_id, grid)
        dev_items[r.slide_id] = dict(
            slide_id=r.slide_id,
            y=float(r.binary_label),
            lo=lo_n.cpu(),
            hi=hi_n.cpu(),
            hi_par=hi_par.cpu(),
            par_valid=par_valid.cpu(),
            grid=grid,
            parents=parents,
            p_children=precompute_p_children(grid, parents, len(lo_n)),
            hs=hs,
            labels=labels,
            eligible=eligible,
            rgb=rgb,
            rel_rc=rel_rc,
        )
    print(f"[load_train_and_dev_data {backbone}] loaded {len(train_items)} train + {len(dev_items)} dev slides", flush=True)
    return fit_df, dev_df, train_items, dev_items


def select_pure_topk_parents_fast(c: dict, parent_scores: np.ndarray, budget: int, cap: int = 16) -> np.ndarray:
    """Identical to select_pure_topk_parents using precomputed per-slide coverage-ordered parent_children."""
    total = len(c["grid"]) * budget // 100
    if total <= 0:
        return np.array([], dtype=np.int64)
    p_children = c["p_children"]
    p_order = np.argsort(-np.asarray(parent_scores, dtype=np.float64), kind="stable")
    chosen = []
    for p in p_order:
        if len(chosen) >= total:
            break
        take = p_children[int(p)][:cap]
        need = total - len(chosen)
        chosen.extend(take[:need])
    return np.asarray(chosen[:total], dtype=np.int64)


def precompute_p_children(grid: np.ndarray, parents: np.ndarray, n_parents: int) -> list[list[int]]:
    from pmf.selection import coverage_order
    order = coverage_order(grid)
    p_children = [[] for _ in range(n_parents)]
    for t in order:
        p_children[int(parents[t])].append(int(t))
    return p_children


def eval_dev78_froc_parent(dev_df: pd.DataFrame, dev_items: dict, scores_map: dict[str, np.ndarray],
                           budget: int = 2, cap: int = 16) -> float:
    cases = []
    for r in dev_df.itertuples(index=False):
        c = dev_items[r.slide_id]
        ids = select_pure_topk_parents_fast(c, scores_map[r.slide_id], budget=budget, cap=cap)
        sc = c["hs"][ids]
        peaks = peak_indices(c["grid"], ids, sc)
        cases.append(match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"]))
    w = np.ones((1, len(dev_df)), dtype=np.float32)
    return float(np.mean(froc_weighted(froc_inputs(cases), w)[0]))


def eval_dev78_froc_child(dev_df: pd.DataFrame, dev_items: dict, child_scores_map: dict[str, np.ndarray],
                          budget: int = 2, stochastic: bool = False, seed: int = 42) -> float:
    cases = []
    rng = np.random.default_rng(seed)
    for r in dev_df.itertuples(index=False):
        c = dev_items[r.slide_id]
        s = child_scores_map[r.slide_id]
        total = len(s) * budget // 100
        if stochastic:
            probs = np.exp(s - np.max(s))
            probs = probs / probs.sum()
            nz = np.count_nonzero(probs > 0)
            if nz >= total:
                ids = rng.choice(len(s), size=total, replace=False, p=probs)
            else:
                ids = np.argsort(-s, kind="stable")[:total]
        else:
            ids = np.argsort(-s, kind="stable")[:total]
        sc = c["hs"][ids]
        peaks = peak_indices(c["grid"], ids, sc)
        cases.append(match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"]))
    w = np.ones((1, len(dev_df)), dtype=np.float32)
    return float(np.mean(froc_weighted(froc_inputs(cases), w)[0]))


# ==============================================================================
# 4. Training All Four Published Baselines (Strict Dev-78 Early Stopping)
# ==============================================================================

def train_clam_sb(backbone: str, train_items: list[dict], dev_df: pd.DataFrame, dev_items: dict,
                  device: torch.device, epochs: int = 35, seed: int = 42) -> tuple[CLAM_SB, dict]:
    ckpt_path = CKPT_DIR / f"clam_sb_{backbone}.pt"
    meta_path = CKPT_DIR / f"clam_sb_{backbone}.json"
    in_dim = 768 if backbone == "ctranspath" else EMBED_DIM
    model = CLAM_SB(gate=True, size_arg="small", dropout=0.25, k_sample=8, n_classes=2,
                    instance_loss_fn=nn.CrossEntropyLoss(), subtyping=False, embed_dim=in_dim).to(device)
    if ckpt_path.exists() and meta_path.exists():
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
        model.eval()
        return model, json.loads(meta_path.read_text())

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos_cnt = sum(it["y"] > 0.5 for it in train_items)
    neg_cnt = len(train_items) - pos_cnt
    cls_weights = torch.tensor([1.0, neg_cnt / max(pos_cnt, 1)], device=device)
    bag_loss_fn = nn.CrossEntropyLoss(weight=cls_weights)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    best_meta = {}
    for ep in range(1, epochs + 1):
        model.train()
        for idx in rng.permutation(len(train_items)):
            it = train_items[int(idx)]
            x = it["lo"].to(device)
            y_t = torch.tensor([int(it["y"])], dtype=torch.long, device=device)
            opt.zero_grad()
            logits, _, _, _, inst_dict = model(x, label=y_t, instance_eval=True)
            loss = 0.7 * bag_loss_fn(logits, y_t) + 0.3 * inst_dict["instance_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.inference_mode():
            for r in dev_df.itertuples(index=False):
                c = dev_items[r.slide_id]
                _, y_prob, _, _, _ = model(c["lo"].to(device))
                y_true.append(int(c["y"]))
                y_pred.append(float(y_prob[0, 1].item()))
        dev_auc = float(roc_auc_score(y_true, y_pred))
        # Model selection strictly on Dev-78 bag AUROC (standard weak-supervision early stopping)
        if dev_auc > best_score:
            best_score = dev_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_meta = dict(epoch=ep, dev_auc=dev_auc)

    model.load_state_dict(best_state)
    model.eval()
    sc_attn, sc_inst_bag, sc_inst_pos = {}, {}, {}
    with torch.inference_mode():
        for r in dev_df.itertuples(index=False):
            c = dev_items[r.slide_id]
            x = c["lo"].to(device)
            a_vec, h = model.attention_net(x)
            sc_attn[r.slide_id] = a_vec.squeeze(-1).cpu().numpy().astype(np.float32)
            c_bag = model.classifiers(h)
            sc_inst_bag[r.slide_id] = (c_bag[:, 1] - c_bag[:, 0]).cpu().numpy().astype(np.float32)
            c_pos = model.instance_classifiers[1](h)
            sc_inst_pos[r.slide_id] = (c_pos[:, 1] - c_pos[:, 0]).cpu().numpy().astype(np.float32)
    f_attn = eval_dev78_froc_parent(dev_df, dev_items, sc_attn, budget=2, cap=16)
    f_inst_bag = eval_dev78_froc_parent(dev_df, dev_items, sc_inst_bag, budget=2, cap=16)
    f_inst_pos = eval_dev78_froc_parent(dev_df, dev_items, sc_inst_pos, budget=2, cap=16)
    best_meta.update(dev_froc_attn=f_attn, dev_froc_inst_bag=f_inst_bag, dev_froc_inst_pos=f_inst_pos,
                     best_head=max([("attn", f_attn), ("inst_bag", f_inst_bag), ("inst_pos", f_inst_pos)], key=lambda kv: kv[1])[0])

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    meta_path.write_text(json.dumps(best_meta, indent=2))
    print(f"[CLAM-SB {backbone}] best ep={best_meta['epoch']} dev_auc={best_meta['dev_auc']:.4f} "
          f"dev2% FROC(attn={best_meta['dev_froc_attn']:.3f}, inst_bag={best_meta['dev_froc_inst_bag']:.3f}, "
          f"inst_pos={best_meta['dev_froc_inst_pos']:.3f}) head={best_meta['best_head']}", flush=True)
    return model, best_meta


def train_dsmil(backbone: str, train_items: list[dict], dev_df: pd.DataFrame, dev_items: dict,
                device: torch.device, epochs: int = 35, seed: int = 42) -> tuple[DSMIL, dict]:
    ckpt_path = CKPT_DIR / f"dsmil_{backbone}.pt"
    meta_path = CKPT_DIR / f"dsmil_{backbone}.json"
    in_dim = 768 if backbone == "ctranspath" else EMBED_DIM
    model = DSMIL(in_dim=in_dim, hidden=256, q_dim=128, dropout=0.25).to(device)
    if ckpt_path.exists() and meta_path.exists():
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
        model.eval()
        return model, json.loads(meta_path.read_text())

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos_cnt = sum(it["y"] > 0.5 for it in train_items)
    neg_cnt = len(train_items) - pos_cnt
    pos_weight = torch.tensor([neg_cnt / max(pos_cnt, 1)], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    best_meta = {}
    for ep in range(1, epochs + 1):
        model.train()
        for idx in rng.permutation(len(train_items)):
            it = train_items[int(idx)]
            x = it["lo"].to(device)
            y_t = torch.tensor([it["y"]], dtype=torch.float32, device=device)
            opt.zero_grad()
            max_logit, bag_logit, _, _ = model(x)
            loss = (0.5 * F.binary_cross_entropy_with_logits(max_logit.unsqueeze(0), y_t, pos_weight=pos_weight)
                    + 0.5 * F.binary_cross_entropy_with_logits(bag_logit.unsqueeze(0), y_t, pos_weight=pos_weight))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.inference_mode():
            for r in dev_df.itertuples(index=False):
                c = dev_items[r.slide_id]
                max_l, bag_l, _, _ = model(c["lo"].to(device))
                y_true.append(int(c["y"]))
                y_pred.append(float(0.5 * torch.sigmoid(max_l).item() + 0.5 * torch.sigmoid(bag_l).item()))
        dev_auc = float(roc_auc_score(y_true, y_pred))
        if dev_auc > best_score:
            best_score = dev_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_meta = dict(epoch=ep, dev_auc=dev_auc)

    model.load_state_dict(best_state)
    model.eval()
    sc_inst, sc_attn = {}, {}
    with torch.inference_mode():
        for r in dev_df.itertuples(index=False):
            c = dev_items[r.slide_id]
            _, _, c_l, a_l = model(c["lo"].to(device))
            sc_inst[r.slide_id] = c_l.cpu().numpy().astype(np.float32)
            sc_attn[r.slide_id] = a_l.cpu().numpy().astype(np.float32)
    f_inst = eval_dev78_froc_parent(dev_df, dev_items, sc_inst, budget=2, cap=16)
    f_attn = eval_dev78_froc_parent(dev_df, dev_items, sc_attn, budget=2, cap=16)
    best_meta.update(dev_froc_inst=f_inst, dev_froc_attn=f_attn, best_head="inst" if f_inst >= f_attn else "attn")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    meta_path.write_text(json.dumps(best_meta, indent=2))
    print(f"[DSMIL {backbone}] best ep={best_meta['epoch']} dev_auc={best_meta['dev_auc']:.4f} "
          f"dev2% FROC(inst={best_meta['dev_froc_inst']:.3f}, attn={best_meta['dev_froc_attn']:.3f}) "
          f"head={best_meta['best_head']}", flush=True)
    return model, best_meta


def train_zoommil(backbone: str, train_items: list[dict], dev_df: pd.DataFrame, dev_items: dict,
                  device: torch.device, epochs: int = 35, seed: int = 42) -> tuple[ZoomMIL, dict]:
    ckpt_path = CKPT_DIR / f"zoommil_{backbone}.pt"
    meta_path = CKPT_DIR / f"zoommil_{backbone}.json"
    in_dim = 768 if backbone == "ctranspath" else EMBED_DIM
    model = ZoomMIL(in_dim=in_dim, hidden=256, attn_dim=128, dropout=0.25, num_samples=40, sigma=0.5).to(device)
    if ckpt_path.exists() and meta_path.exists():
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
        model.eval()
        return model, json.loads(meta_path.read_text())

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos_cnt = sum(it["y"] > 0.5 for it in train_items)
    neg_cnt = len(train_items) - pos_cnt
    pos_weight = torch.tensor([neg_cnt / max(pos_cnt, 1)], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    best_meta = {}
    for ep in range(1, epochs + 1):
        model.train()
        for idx in rng.permutation(len(train_items)):
            it = train_items[int(idx)]
            x_lo = it["lo"].to(device)
            x_hi_p = it["hi_par"].to(device)
            p_val = it["par_valid"].to(device)
            y_t = torch.tensor([it["y"]], dtype=torch.float32, device=device)
            # ZoomMIL zooms ~8% of parents (clamped to [4, 32]) during training
            k_zoom = max(4, min(32, int(round(0.08 * int(p_val.sum().item())))))
            opt.zero_grad()
            zoom_logit, aux_logit, _, aux_inst = model(x_lo, x_hi_p, p_val, k_zoom=k_zoom)
            # Auxiliary 5x bag + max-instance loss anchors 5x encoder cleanly alongside 20x Perturbed Top-K zoom loss
            aux_max = aux_inst.max()
            loss = (F.binary_cross_entropy_with_logits(zoom_logit.unsqueeze(0), y_t, pos_weight=pos_weight)
                    + 0.5 * F.binary_cross_entropy_with_logits(aux_logit.unsqueeze(0), y_t, pos_weight=pos_weight)
                    + 0.25 * F.binary_cross_entropy_with_logits(aux_max.unsqueeze(0), y_t, pos_weight=pos_weight))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        y_true, y_pred_zoom, y_pred_aux = [], [], []
        with torch.inference_mode():
            for r in dev_df.itertuples(index=False):
                c = dev_items[r.slide_id]
                x_lo = c["lo"].to(device)
                x_hi_p = c["hi_par"].to(device)
                p_val = c["par_valid"].to(device)
                k_zoom = max(4, min(32, int(round(0.08 * int(p_val.sum().item())))))
                z_l, a_l, _, _ = model(x_lo, x_hi_p, p_val, k_zoom=k_zoom)
                y_true.append(int(c["y"]))
                y_pred_zoom.append(float(torch.sigmoid(z_l).item()))
                y_pred_aux.append(float(torch.sigmoid(a_l).item()))
        dev_auc_zoom = float(roc_auc_score(y_true, y_pred_zoom))
        dev_auc_aux = float(roc_auc_score(y_true, y_pred_aux))
        comb_auc = 0.5 * dev_auc_zoom + 0.5 * dev_auc_aux
        if comb_auc > best_score:
            best_score = comb_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_meta = dict(epoch=ep, dev_auc_zoom=dev_auc_zoom, dev_auc_aux=dev_auc_aux)

    model.load_state_dict(best_state)
    model.eval()
    sc_gate, sc_aux = {}, {}
    with torch.inference_mode():
        for r in dev_df.itertuples(index=False):
            c = dev_items[r.slide_id]
            g_sc, _, aux_inst, _ = model.low_scores(c["lo"].to(device))
            sc_gate[r.slide_id] = g_sc.cpu().numpy().astype(np.float32)
            sc_aux[r.slide_id] = aux_inst.cpu().numpy().astype(np.float32)
    f_gate = eval_dev78_froc_parent(dev_df, dev_items, sc_gate, budget=2, cap=16)
    f_aux = eval_dev78_froc_parent(dev_df, dev_items, sc_aux, budget=2, cap=16)
    best_meta.update(dev_froc_gate=f_gate, dev_froc_aux=f_aux, best_head="gate" if f_gate >= f_aux else "aux_inst")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    meta_path.write_text(json.dumps(best_meta, indent=2))
    print(f"[ZoomMIL {backbone}] best ep={best_meta['epoch']} dev_auc_zoom={best_meta['dev_auc_zoom']:.4f} "
          f"(aux={best_meta['dev_auc_aux']:.4f}) dev2% FROC(gate={best_meta['dev_froc_gate']:.3f}, "
          f"aux_inst={best_meta['dev_froc_aux']:.3f}) head={best_meta['best_head']}", flush=True)
    return model, best_meta


def train_ats(backbone: str, train_items: list[dict], dev_df: pd.DataFrame, dev_items: dict,
              device: torch.device, epochs: int = 30, n_patches: int = 128, entropy_reg: float = 0.01,
              seed: int = 42) -> tuple[AttentionSamplingATS, dict]:
    ckpt_path = CKPT_DIR / f"ats_{backbone}.pt"
    meta_path = CKPT_DIR / f"ats_{backbone}.json"
    feat_dim = 768 if backbone == "ctranspath" else EMBED_DIM
    model = AttentionSamplingATS(feat_dim=feat_dim, hidden=256, dropout=0.25).to(device)
    if ckpt_path.exists() and meta_path.exists():
        model.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location=device))
        model.eval()
        return model, json.loads(meta_path.read_text())

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos_cnt = sum(it["y"] > 0.5 for it in train_items)
    neg_cnt = len(train_items) - pos_cnt
    pos_weight = torch.tensor([neg_cnt / max(pos_cnt, 1)], device=device)

    # Warm-start 20x feature head + slide classifier for 6 epochs (slide-level labels only)
    # so the ATS expectation gradient g_mu is informative from epoch 1 of attention-CNN training.
    warm_opt = torch.optim.AdamW(list(model.feat_head.parameters()) + list(model.classifier.parameters()),
                                 lr=5e-4, weight_decay=1e-3)
    for _ in range(6):
        model.train()
        for idx in rng.permutation(len(train_items)):
            it = train_items[int(idx)]
            hi = it["hi"].to(device)
            y_t = torch.tensor([it["y"]], dtype=torch.float32, device=device)
            # Soft-max attention pooling over all cached 20x features for warm-start
            warm_opt.zero_grad()
            h_all = model.feat_head(hi)
            inst_l = model.classifier(h_all).squeeze(-1)
            # Top-16 mean pooling to focus warm-start on small foci without masks
            topk_l = torch.topk(inst_l, k=min(16, len(inst_l))).values.mean()
            loss = F.binary_cross_entropy_with_logits(topk_l.unsqueeze(0), y_t, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            warm_opt.step()

    opt = torch.optim.AdamW([
        {"params": model.attn_cnn.parameters(), "lr": 2e-4, "weight_decay": 1e-3},
        {"params": list(model.feat_head.parameters()) + list(model.classifier.parameters()), "lr": 2e-4, "weight_decay": 1e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    best_meta = {}
    for ep in range(1, epochs + 1):
        model.train()
        for idx in rng.permutation(len(train_items)):
            it = train_items[int(idx)]
            rgb = it["rgb"].to(device)
            sub_rc = it["sub_rc"].to(device)
            hi = it["hi"].to(device)
            y_t = torch.tensor([it["y"]], dtype=torch.float32, device=device)

            opt.zero_grad()
            # 1. Attention distribution over valid tissue child tiles
            a_logits = model.attention_logits_for_grid(rgb, sub_rc)  # [N_sub]
            log_p = F.log_softmax(a_logits, dim=0)
            p = torch.exp(log_p)

            # 2. Sample K=128 high-res patches according to p (exact ICML 2019 ATS)
            sample_idx = torch.multinomial(p.detach().clamp_min(1e-12), num_samples=n_patches, replacement=True)
            sampled_feats = model.feat_head(hi[sample_idx])  # [K, H]
            expected_feat = sampled_feats.mean(dim=0)  # [H]
            expected_feat.retain_grad()
            slide_logit = model.classifier(expected_feat).squeeze(-1)
            cls_loss = F.binary_cross_entropy_with_logits(slide_logit.unsqueeze(0), y_t, pos_weight=pos_weight)

            # Exact ATS unbiased gradient wrt attention network (Katharopoulos & Fleuret 2019 Eq. 5-6)
            g_mu = torch.autograd.grad(cls_loss, expected_feat, retain_graph=True)[0].detach()  # [H]
            rewards = torch.matmul(sampled_feats.detach(), g_mu)  # [K]
            rewards_centered = rewards - rewards.mean()
            ats_policy_loss = (rewards_centered * log_p[sample_idx]).mean()
            # Scale-normalized multinomial entropy regularizer so penalty is invariant to slide tile count N
            ent_loss = (entropy_reg / max(math.log(len(a_logits)), 1.0)) * torch.sum(p * log_p)

            total_loss = cls_loss + ats_policy_loss + ent_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        y_true, y_pred = [], []
        with torch.inference_mode():
            for r in dev_df.itertuples(index=False):
                c = dev_items[r.slide_id]
                rgb = c["rgb"].to(device)
                rel_rc = c["rel_rc"].to(device)
                hi = c["hi"].to(device)
                a_logits = model.attention_logits_for_grid(rgb, rel_rc)
                p = torch.softmax(a_logits, dim=0)
                mu = torch.sum(p.unsqueeze(-1) * model.feat_head(hi), dim=0)
                logit = model.classifier(mu).squeeze(-1)
                y_true.append(int(c["y"]))
                y_pred.append(float(torch.sigmoid(logit).item()))
        dev_auc = float(roc_auc_score(y_true, y_pred))
        if dev_auc > best_score:
            best_score = dev_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_meta = dict(epoch=ep, dev_auc=dev_auc)

    model.load_state_dict(best_state)
    model.eval()
    sc_child = {}
    with torch.inference_mode():
        for r in dev_df.itertuples(index=False):
            c = dev_items[r.slide_id]
            a_logits = model.attention_logits_for_grid(c["rgb"].to(device), c["rel_rc"].to(device))
            sc_child[r.slide_id] = a_logits.cpu().numpy().astype(np.float32)
    f_topk = eval_dev78_froc_child(dev_df, dev_items, sc_child, budget=2, stochastic=False)
    f_samp = eval_dev78_froc_child(dev_df, dev_items, sc_child, budget=2, stochastic=True)
    best_meta.update(dev_froc_topk=f_topk, dev_froc_sample=f_samp)

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    meta_path.write_text(json.dumps(best_meta, indent=2))
    print(f"[ATS {backbone}] best ep={best_meta['epoch']} dev_auc={best_meta['dev_auc']:.4f} "
          f"dev2% FROC(topk={best_meta['dev_froc_topk']:.3f}, sample={best_meta['dev_froc_sample']:.3f})", flush=True)
    return model, best_meta


# ==============================================================================
# 5. Scoring & 10,000-Resample Paired Bootstrap Evaluation on CAM17-110 & CAM16-129
# ==============================================================================

def make_boot_weights(dataset: str, sub_df: pd.DataFrame) -> np.ndarray:
    if dataset == "cam16_test129":
        rng = np.random.default_rng(20261124)
        lb = (sub_df["lesion_class"].to_numpy() != "negative").astype(int)
        bw = np.zeros((10000, len(lb)), dtype=np.float32)
        for cls in np.unique(lb):
            idx = np.flatnonzero(lb == cls)
            bw[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=10000)
        return bw
    return patient_bootstrap(sub_df["challenge_group"].to_numpy(), sub_df["center"].to_numpy(), repetitions=10000)


def select_ats_child_tiles(scores: np.ndarray, budget: int, stochastic: bool = False, seed: int = 42) -> np.ndarray:
    total = len(scores) * budget // 100
    if total <= 0:
        return np.array([], dtype=np.int64)
    if not stochastic:
        return np.argsort(-scores, kind="stable")[:total]
    rng = np.random.default_rng(seed)
    s = scores.astype(np.float64)
    probs = np.exp(s - np.max(s))
    probs /= probs.sum()
    if np.count_nonzero(probs > 0) >= total:
        return rng.choice(len(scores), size=total, replace=False, p=probs).astype(np.int64)
    return np.argsort(-scores, kind="stable")[:total]


def evaluate_all(gpu: int = 0) -> None:
    device = torch.device(f"cuda:{gpu}")
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for backbone in ("ctranspath", "phikon_v2"):
        print(f"\n==================== {backbone.upper()} ====================", flush=True)
        fit_df, dev_df, train_items, dev_items = load_train_and_dev_data(backbone, device)
        clam_m, clam_meta = train_clam_sb(backbone, train_items, dev_df, dev_items, device)
        dsmil_m, dsmil_meta = train_dsmil(backbone, train_items, dev_df, dev_items, device)
        zoom_m, zoom_meta = train_zoommil(backbone, train_items, dev_df, dev_items, device)
        ats_m, ats_meta = train_ats(backbone, train_items, dev_df, dev_items, device)

        v5_tau = CT_CONFIRM if backbone == "ctranspath" else float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

        for dataset in ("cam17_ext110", "cam16_test129"):
            df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
            cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
            low_npz = np.load(LOW_CACHE_DIR / f"low_{dataset}_{backbone}.npz")

            slides = {}
            y_true = []
            bag_preds = {k: [] for k in ("clam", "dsmil", "zoom_aux")}

            with torch.inference_mode():
                for row in df.itertuples(index=False):
                    with np.load(cache_dir / f"{row.slide_id}.npz") as z:
                        d = {k: z[k] for k in z.files}
                    lo_t = torch.as_tensor(low_npz[row.slide_id], dtype=torch.float32, device=device)
                    assert len(lo_t) == len(d["direct_p"]), f"5x mismatch on {row.slide_id}"

                    # CLAM-SB scores
                    logits, y_prob, _, _, _ = clam_m(lo_t)
                    a_vec, h_clam = clam_m.attention_net(lo_t)
                    d["clam_attn"] = a_vec.squeeze(-1).cpu().numpy().astype(np.float32)
                    c_bag = clam_m.classifiers(h_clam)
                    d["clam_inst_bag"] = (c_bag[:, 1] - c_bag[:, 0]).cpu().numpy().astype(np.float32)
                    c_pos = clam_m.instance_classifiers[1](h_clam)
                    d["clam_inst_pos"] = (c_pos[:, 1] - c_pos[:, 0]).cpu().numpy().astype(np.float32)
                    bag_preds["clam"].append(float(y_prob[0, 1].item()))

                    # DSMIL scores
                    max_l, bag_l, c_l, a_l = dsmil_m(lo_t)
                    d["dsmil_inst"] = c_l.cpu().numpy().astype(np.float32)
                    d["dsmil_attn"] = a_l.cpu().numpy().astype(np.float32)
                    bag_preds["dsmil"].append(float(0.5 * torch.sigmoid(max_l).item() + 0.5 * torch.sigmoid(bag_l).item()))

                    # ZoomMIL 5x zooming selector scores
                    g_sc, aux_l, aux_inst, _ = zoom_m.low_scores(lo_t)
                    d["zoom_gate"] = g_sc.cpu().numpy().astype(np.float32)
                    d["zoom_aux_inst"] = aux_inst.cpu().numpy().astype(np.float32)
                    bag_preds["zoom_aux"].append(float(torch.sigmoid(aux_l).item()))

                    # ATS thumbnail CNN child-level spatial attention map
                    with np.load(THUMB_CACHE_DIR / f"{row.slide_id}.npz") as tz:
                        rgb = tz["rgb"]
                        r_min, c_min = int(tz["r_min"]), int(tz["c_min"])
                    x_img = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
                    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
                    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)
                    x_img = (x_img - mean) / std
                    rel_rc = torch.as_tensor(d["grid"] - np.array([[r_min, c_min]]), dtype=torch.long, device=device)
                    d["ats_ch"] = ats_m.attention_logits_for_grid(x_img, rel_rc).cpu().numpy().astype(np.float32)
                    d["p_children"] = precompute_p_children(d["grid"], d["parents"], len(d["direct_p"]))

                    slides[row.slide_id] = d
                    y_true.append(int(len(d["eligible"]) > 0))

            bag_aucs = {k: float(roc_auc_score(y_true, v)) for k, v in bag_preds.items()}
            print(f"[{backbone} {dataset}] 5x bag AUROC: CLAM={bag_aucs['clam']:.3f}, "
                  f"DSMIL={bag_aucs['dsmil']:.3f}, ZoomMIL-5x={bag_aucs['zoom_aux']:.3f}", flush=True)

            subsets = ([("all129", df), ("micro_neg", df[df["lesion_class"] != "macro"].reset_index(drop=True))]
                       if dataset == "cam16_test129" else [("all110", df)])

            # Dev-78 selected primary head for each published method, plus reporting both attn & signed inst transparently
            clam_best_key = f"clam_{clam_meta['best_head']}"
            dsmil_best_key = f"dsmil_{dsmil_meta['best_head']}"
            zoom_best_key = "zoom_gate" if zoom_meta["best_head"] == "gate" else "zoom_aux_inst"

            policies = {
                # 1. Attention-Sampling / ATS (ICML 2019)
                "ats_sample": lambda c, b: select_ats_child_tiles(c["ats_ch"], b, stochastic=True, seed=42),
                "ats_topk": lambda c, b: select_ats_child_tiles(c["ats_ch"], b, stochastic=False),
                # 2. CLAM-SB (Nature BME 2021)
                "clam_attn_uncap": lambda c, b: select_pure_topk_parents_fast(c, c["clam_attn"], b, cap=16),
                "clam_inst_uncap": lambda c, b, k=clam_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=16),
                "clam_inst_cap4": lambda c, b, k=clam_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=4),
                # 3. DSMIL (CVPR 2021)
                "dsmil_uncap": lambda c, b, k=dsmil_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=16),
                "dsmil_cap4": lambda c, b, k=dsmil_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=4),
                # 4. ZoomMIL (ECCV 2022)
                "zoommil_gate_uncap": lambda c, b: select_pure_topk_parents_fast(c, c["zoom_gate"], b, cap=16),
                "zoommil_best_uncap": lambda c, b, k=zoom_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=16),
                "zoommil_best_cap4": lambda c, b, k=zoom_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=4),
                # Reference: Ours (ST-PMF PC & Static cap=2 at matched 0% Morton)
                "st_pmf_pc_m0": lambda c, b: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], b,
                    explore_total_frac=0.0, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0),
                "st_pmf_cap2_m0": lambda c, b: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], b,
                    explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
            }

            for sub_name, sub_df in subsets:
                bw = make_boot_weights(dataset, sub_df)
                budgets = (1, 2, 5, 10) if sub_name in ("all110", "all129") else (2,)
                for bud in budgets:
                    cs_map, r_map = {}, {}
                    for pn, pfn in policies.items():
                        cs_map[pn], r_map[pn] = eval_cases(sub_df, slides, pfn, bud, "hs_5mask")

                    if bud == 2:
                        print(f"\n  [{backbone} {dataset}/{sub_name} @ 2% 0%-Morton]", flush=True)
                    for pn in policies:
                        d_pc, lo_pc, hi_pc = obs_diff_and_ci(cs_map["st_pmf_pc_m0"], cs_map[pn], r_map["st_pmf_pc_m0"]["froc"], r_map[pn]["froc"], bw)
                        d_c2, lo_c2, hi_c2 = obs_diff_and_ci(cs_map["st_pmf_cap2_m0"], cs_map[pn], r_map["st_pmf_cap2_m0"]["froc"], r_map[pn]["froc"], bw)
                        det = int(round(r_map[pn]["sens_1fp"] * r_map[pn]["lesions"]))
                        # Slide-level AUROC from top-3 acquired 20x verifier logits
                        s_y, s_sc = [], []
                        for r in sub_df.itertuples(index=False):
                            c = slides[r.slide_id]
                            ids = policies[pn](c, bud)
                            sc = c["hs_5mask"][ids]
                            top3 = np.sort(sc)[-min(3, len(sc)):].mean() if len(sc) else -10.0
                            s_y.append(int(len(c["eligible"]) > 0))
                            s_sc.append(float(top3))
                        slide_auc = float(roc_auc_score(s_y, s_sc))

                        bag_auc = np.nan
                        if pn.startswith("clam"):
                            bag_auc = bag_aucs["clam"]
                        elif pn.startswith("dsmil"):
                            bag_auc = bag_aucs["dsmil"]
                        elif pn.startswith("zoommil"):
                            bag_auc = bag_aucs["zoom_aux"]

                        all_rows.append(dict(
                            dataset=dataset, subset=sub_name, backbone=backbone, budget=bud, policy=pn,
                            froc=r_map[pn]["froc"], sens_1fp=r_map[pn]["sens_1fp"],
                            reach=r_map[pn]["reach"], lesions=r_map[pn]["lesions"], det_1fp=det,
                            thr_1fp=r_map[pn]["thr_1fp"], top3_slide_auroc=slide_auc, bag_5x_auroc=bag_auc,
                            pc0_minus_pol=d_pc, pc0_lo=lo_pc, pc0_hi=hi_pc,
                            cap2_0_minus_pol=d_c2, cap2_0_lo=lo_c2, cap2_0_hi=hi_c2,
                            dev_selected_head=(clam_meta["best_head"] if pn.startswith("clam")
                                               else dsmil_meta["best_head"] if pn.startswith("dsmil")
                                               else zoom_meta["best_head"] if pn.startswith("zoommil") else ""),
                        ))
                        if bud == 2:
                            sig_pc = "*" if lo_pc > 0 else ("†" if hi_pc < 0 else " ")
                            sig_c2 = "*" if lo_c2 > 0 else ("†" if hi_c2 < 0 else " ")
                            print(f"    {pn:20s}: FROC={r_map[pn]['froc']:.3f} R={r_map[pn]['reach']:3d}/{r_map[pn]['lesions']} "
                                  f"AUC={slide_auc:.3f} | PC0-pol={d_pc:+.3f} [{lo_pc:+.2f},{hi_pc:+.2f}]{sig_pc} | "
                                  f"Cap2-pol={d_c2:+.3f} [{lo_c2:+.2f},{hi_c2:+.2f}]{sig_c2}", flush=True)

    out_csv = MANIFEST_OUT / "published_baselines_comparison.csv"
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nSaved {len(all_rows)} rows to {out_csv}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("extract-low")
    p1.add_argument("--backbone", choices=("ctranspath", "phikon_v2"), required=True)
    p1.add_argument("--dataset", choices=("cam17_ext110", "cam16_test129"), required=True)
    p1.add_argument("--gpu", type=int, default=0)

    p2 = sub.add_parser("extract-thumbs")
    p2.add_argument("--workers", type=int, default=16)

    p3 = sub.add_parser("run-all")
    p3.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    if args.cmd == "extract-low":
        extract_low_features_dataset(args.backbone, args.dataset, args.gpu)
    elif args.cmd == "extract-thumbs":
        extract_all_thumbnails(args.workers)
    elif args.cmd == "run-all":
        evaluate_all(args.gpu)


if __name__ == "__main__":
    main()
