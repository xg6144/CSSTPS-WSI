"""End-to-End Fine-Tuned High-FROC 20x Verifiers & NMS Max-Peaks Audit.

Trains end-to-end fine-tuned 20x pathology verifiers strictly on CAMELYON16 Train-172 (all 71 positive masks +
101 negative slides, zero Dev/Test leakage) using per-lesion stratified positive sampling, pre-mined hard negatives
from all ~1.6M negative training tiles, strong H&E stain/color + dihedral (D4) augmentations, and unweighted BCE:
  1. FT-CTransPath (all 27.5M Swin-Tiny parameters unfrozen + LN/Dropout/Linear head)
  2. FT-Phikon-v2  (DINOv2 ViT-Large/16 top 6 transformer blocks [18..23] + final LN + head unfrozen)

Then runs 100% full-scan 20x inference across all 239 evaluation WSIs (CAMELYON17 All-110 & Official CAMELYON16
Test-129) in parallel across 4 H100 GPUs, calibrates q99.99 confirmation thresholds strictly on the 101 negative
CAMELYON16 training slides, and evaluates ALL selectors (ZERO retraining of ST-PMF or any baseline!) under the
high-FROC fine-tuned verifiers with uncapped NMS (maximum=2048) AND backward-compatible maximum=128:
  - 100% Full Scan (Fine-Tuned Verifier)
  - Attention-Sampling / ATS (ICML 2019)
  - CLAM-SB (Nature Biomed. Eng. 2021)
  - DSMIL (CVPR 2021)
  - ZoomMIL (ECCV 2022)
  - 71-Mask Direct 5x
  - ST-PMF Probe-Confirm (5m -> FT, zero retraining)
  - ST-PMF Static cap=2  (5m -> FT, zero retraining)

Outputs:
  - manifests/results/ft_verifier_benchmark.csv
  - manifests/results/nms_maxpeaks_audit.csv
"""

from __future__ import annotations

import argparse
import io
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
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from pmf.encoder import load_ctranspath
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices
from pmf.phikon import EMBED_DIM, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.selection import select_parents
from .baselines_published import (
    CKPT_DIR as PUB_CKPT_DIR, LOW_CACHE_DIR as PUB_LOW_DIR, THUMB_CACHE_DIR as PUB_THUMB_DIR,
    AttentionSamplingATS, CLAM_SB, DSMIL, ZoomMIL, precompute_p_children, select_ats_child_tiles,
    select_pure_topk_parents_fast
)
from .annotations import cam16_truth_at_tile_centers
from .froc import one_fp_threshold
from .common import development, ROOT, manifest, normalize, statistics
from .probes import linear
from .eval_camelyon16_test import load_test_manifest
from .extract_phikon_features import OUT as PHIKON_FEAT_DIR
from .train_stpmf_phikon import OUT as PHIKON_DIR, norm as phikon_norm
from .eval_camelyon17_ctranspath import load_external_manifest
from .ablation_dev78 import OUT as V3_DEV_DIR, observe_custom_morton
from .eval_fullscan_71mask import OUT as V3_FS_DIR, FastTileLoader
from .audit_capping_and_transfer import obs_diff_and_ci

CT_FEAT_DIR = ROOT / "data/features/camelyon16"
OUT = ROOT / "runs/experiments/bspc_ft_verifier"
PATCH_H5 = OUT / "train_dev_patches_jpeg95.h5"
CKPT_DIR = OUT / "checkpoints"
SCORE_DIR = OUT / "scores"
MANIFEST_OUT = ROOT / "manifests/results"


def resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ==============================================================================
# 1. Curated Patch Extraction (Train-172 + Dev-78 val, JPEG-95 ~2.5 GB)
# ==============================================================================

def _extract_slide_jpegs(task: tuple[str, np.ndarray, np.ndarray, float, float]) -> tuple[list[bytes], np.ndarray]:
    img_path, rc_arr, y_arr, mpp_x, mpp_y = task
    jpegs = []
    with openslide.OpenSlide(img_path) as slide:
        ds_target = 0.5 / math.sqrt(mpp_x * mpp_y)
        lvl = slide.get_best_level_for_downsample(ds_target)
        ds = float(slide.level_downsamples[lvl])
        rw = max(1, int(round(128.0 / (mpp_x * ds))))
        rh = max(1, int(round(128.0 / (mpp_y * ds))))
        for r, c in rc_arr:
            x = int(math.floor(float(c) * 128.0 / mpp_x))
            y = int(math.floor(float(r) * 128.0 / mpp_y))
            img = slide.read_region((x, y), lvl, (rw, rh)).convert("RGB")
            if img.size != (224, 224):
                img = img.resize((224, 224), Image.BICUBIC)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=95)
            jpegs.append(buf.getvalue())
    return jpegs, y_arr


@torch.inference_mode()
def prepare_patches(gpu: int = 0, workers: int = 16) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if PATCH_H5.exists():
        print(f"[prepare-patches] already exists: {PATCH_H5}", flush=True)
        return

    device = torch.device(f"cuda:{gpu}")
    rng = np.random.default_rng(42)

    # Load frozen 71-mask linear verifiers for both backbones to pre-mine hard negatives strictly on Train-172
    ct_stats = statistics(device)
    ct_v = torch.load(V3_DEV_DIR / "ctranspath_fullmask_rankers.pt", weights_only=True, map_location=device)["verifier"]
    with np.load(PHIKON_DIR / "stats.npz") as z:
        ph_stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
    ph_v = torch.load(V3_DEV_DIR / "phikon_v2_fullmask_rankers.pt", weights_only=True, map_location=device)["verifier"]

    def _hard_neg_indices(slide_id: str, neg_mask: np.ndarray, k_each: int) -> np.ndarray:
        """Return union of top-k_each hardest negative tile indices across CTransPath & Phikon-v2."""
        picks = []
        # CTransPath covers 100% of tiles
        with h5py.File(CT_FEAT_DIR / f"{slide_id}.h5", "r") as h:
            hi_ct = normalize(torch.as_tensor(h["high_features"][:], device=device), "high", ct_stats).float()
        sc_ct = linear(hi_ct, ct_v).cpu().numpy()
        neg_idx = np.flatnonzero(neg_mask)
        if len(neg_idx) > 0:
            order = neg_idx[np.argsort(-sc_ct[neg_idx])[: min(k_each, len(neg_idx))]]
            picks.append(order)
        # Phikon-v2
        ph_h5 = PHIKON_FEAT_DIR / f"{slide_id}.h5"
        if ph_h5.exists():
            with h5py.File(ph_h5, "r") as h:
                hi_ph = phikon_norm(torch.as_tensor(h["high_features"][:], device=device), "high", ph_stats).float()
                sub = h["high_subset_idx"][:] if "high_subset_idx" in h else np.arange(len(hi_ph))
            sc_ph = linear(hi_ph, ph_v).cpu().numpy()
            keep_sub = np.flatnonzero(neg_mask[sub])
            if len(keep_sub) > 0:
                order_p = sub[keep_sub[np.argsort(-sc_ph[keep_sub])[: min(k_each, len(keep_sub))]]]
                picks.append(order_p)
        return np.unique(np.concatenate(picks)) if picks else np.array([], dtype=np.int64)

    def _build_split_tasks(df: pd.DataFrame, is_train: bool) -> list[tuple[str, np.ndarray, np.ndarray, float, float]]:
        tasks = []
        t0 = time.perf_counter()
        for i, r in enumerate(df.itertuples(index=False), 1):
            with h5py.File(resolve_path(r.feature_path), "r") as h:
                meta = json.loads(h.attrs["metadata_json"])
                grid = h["high_grid_rc"][:]
            labels, elig = cam16_truth_at_tile_centers(r)
            n = len(grid)
            pos_sel, neg_sel = [], []

            if int(r.binary_label) == 0:
                neg_mask = np.ones(n, dtype=bool)
                k_hard = 150 if is_train else 60
                k_rand = 300 if is_train else 150
                hn = _hard_neg_indices(r.slide_id, neg_mask, k_each=k_hard)
                rem = np.setdiff1d(np.arange(n), hn)
                rn = rng.choice(rem, size=min(k_rand, len(rem)), replace=False) if len(rem) else np.array([], dtype=np.int64)
                neg_sel = np.concatenate([hn, rn])
            else:
                # Per-lesion stratified positive sampling so tiny satellite foci & micro lesions are never drowned out
                for f in elig:
                    f_idx = np.flatnonzero(labels == f)
                    if len(f_idx) == 0:
                        continue
                    if is_train:
                        if len(f_idx) <= 250:
                            pos_sel.append(f_idx)
                        else:
                            pos_sel.append(rng.choice(f_idx, size=min(700, len(f_idx)), replace=False))
                    else:
                        pos_sel.append(f_idx if len(f_idx) <= 300 else rng.choice(f_idx, size=300, replace=False))
                # Also include any positive tiles inside non-eligible tiny tumor spots (<275 um) on train? Keep strictly labels > 0
                if pos_sel:
                    pos_idx = np.unique(np.concatenate(pos_sel))
                    if is_train and len(pos_idx) > 1400:
                        pos_idx = rng.choice(pos_idx, size=1400, replace=False)
                else:
                    pos_idx = np.flatnonzero(labels > 0)
                    if is_train and len(pos_idx) > 1400:
                        pos_idx = rng.choice(pos_idx, size=1400, replace=False)
                pos_sel = pos_idx

                neg_mask = (labels == 0)
                k_hard = 100 if is_train else 60
                k_rand = 200 if is_train else 150
                hn = _hard_neg_indices(r.slide_id, neg_mask, k_each=k_hard)
                neg_all = np.flatnonzero(neg_mask)
                rem = np.setdiff1d(neg_all, hn)
                rn = rng.choice(rem, size=min(k_rand, len(rem)), replace=False) if len(rem) else np.array([], dtype=np.int64)
                neg_sel = np.concatenate([hn, rn])

            pos_arr = np.asarray(pos_sel, dtype=np.int64)
            neg_arr = np.asarray(neg_sel, dtype=np.int64)
            sel = np.concatenate([pos_arr, neg_arr])
            y_arr = np.concatenate([np.ones(len(pos_arr), dtype=np.uint8), np.zeros(len(neg_arr), dtype=np.uint8)])
            tasks.append((str(resolve_path(r.image_path)), grid[sel], y_arr, float(meta["mpp_x"]), float(meta["mpp_y"])))
            if i % 40 == 0 or i == len(df):
                print(f"[prepare-patches {'train' if is_train else 'dev'} plan] {i}/{len(df)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        return tasks

    fit_df = manifest("fit").reset_index(drop=True)
    dev_df = development().reset_index(drop=True)
    train_tasks = _build_split_tasks(fit_df, is_train=True)
    dev_tasks = _build_split_tasks(dev_df, is_train=False)

    tmp_h5 = PATCH_H5.with_suffix(".tmp.h5")
    vlen_u8 = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(tmp_h5, "w") as out_f:
        for split_name, tasks in (("train", train_tasks), ("dev", dev_tasks)):
            t1 = time.perf_counter()
            all_jpegs = []
            all_y = []
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for idx, (jps, ys) in enumerate(ex.map(_extract_slide_jpegs, tasks), 1):
                    all_jpegs.extend(jps)
                    all_y.append(ys)
                    if idx % 30 == 0 or idx == len(tasks):
                        print(f"[prepare-patches {split_name} read] {idx}/{len(tasks)} slides, {len(all_jpegs)} patches ({time.perf_counter()-t1:.1f}s)", flush=True)
            y_cat = np.concatenate(all_y, axis=0)
            grp = out_f.create_group(split_name)
            ds_jpg = grp.create_dataset("jpeg", shape=(len(all_jpegs),), dtype=vlen_u8)
            for k, jb in enumerate(all_jpegs):
                ds_jpg[k] = np.frombuffer(jb, dtype=np.uint8)
            grp.create_dataset("label", data=y_cat)
            print(f"[prepare-patches {split_name}] saved {len(y_cat)} patches (pos={int(y_cat.sum())}, neg={int((y_cat==0).sum())})", flush=True)
    tmp_h5.rename(PATCH_H5)
    print(f"[prepare-patches] DONE: {PATCH_H5} ({PATCH_H5.stat().st_size / 1e9:.2f} GB)", flush=True)


# ==============================================================================
# 2. Fine-Tuned Verifier Models & Training Loop
# ==============================================================================

class JpegH5Dataset(Dataset):
    def __init__(self, h5_path: Path, split: str, transform):
        self.h5_path = str(h5_path)
        self.split = split
        self.transform = transform
        self._file = None
        with h5py.File(self.h5_path, "r") as f:
            self.labels = f[split]["label"][:]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if self._file is None:
            self._file = h5py.File(self.h5_path, "r")
        raw = self._file[self.split]["jpeg"][idx].tobytes()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        x = self.transform(img)
        return x, float(self.labels[idx])


class RandomRotate90:
    def __call__(self, img: Image.Image) -> Image.Image:
        k = int(torch.randint(0, 4, (1,)).item())
        if k == 1:
            return img.transpose(Image.ROTATE_90)
        if k == 2:
            return img.transpose(Image.ROTATE_180)
        if k == 3:
            return img.transpose(Image.ROTATE_270)
        return img


class FineTunedVerifier(nn.Module):
    """End-to-end fine-tuned 20x verifier wrapping CTransPath (all 27.5M) or Phikon-v2 (top 6 ViT blocks)."""

    def __init__(self, backbone: str, unfreeze_phikon_blocks: int = 6):
        super().__init__()
        self.backbone_name = backbone
        if backbone == "ctranspath":
            self.encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device="cpu")
            self.encoder.requires_grad_(True)
            dim = 768
        else:
            self.encoder = load_phikon_v2("cpu")
            self.encoder.requires_grad_(False)
            n_layers = len(self.encoder.encoder.layer)
            for blk in self.encoder.encoder.layer[n_layers - unfreeze_phikon_blocks :]:
                blk.requires_grad_(True)
            self.encoder.layernorm.requires_grad_(True)
            dim = EMBED_DIM
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.20), nn.Linear(dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_name == "ctranspath":
            feat = self.encoder(x)
        else:
            feat = self.encoder(pixel_values=x).last_hidden_state[:, 0, :]
        return self.head(feat).squeeze(-1)


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.001) -> float:
    neg = y_score[y_true == 0]
    pos = y_score[y_true == 1]
    thr = np.quantile(neg, 1.0 - target_fpr)
    return float(np.mean(pos >= thr))


def train_verifier(backbone: str, gpu: int, epochs: int = 8, seed: int = 42) -> Path:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"ft_verifier_{backbone}.pt"
    meta_path = CKPT_DIR / f"ft_verifier_{backbone}.json"
    if ckpt_path.exists() and meta_path.exists():
        print(f"[train {backbone}] already exists: {ckpt_path}", flush=True)
        return ckpt_path

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(f"cuda:{gpu}")
    is_phikon = (backbone == "phikon_v2")
    interp = transforms.InterpolationMode.BICUBIC if is_phikon else transforms.InterpolationMode.BILINEAR

    tf_train = transforms.Compose([
        RandomRotate90(),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.9, 1.1), interpolation=interp),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    tf_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    ds_tr = JpegH5Dataset(PATCH_H5, "train", tf_train)
    ds_va = JpegH5Dataset(PATCH_H5, "dev", tf_val)
    bs = 128 if is_phikon else 256
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=8, pin_memory=True, drop_last=True, persistent_workers=True)
    dl_va = DataLoader(ds_va, batch_size=256, shuffle=False, num_workers=6, pin_memory=True, persistent_workers=True)

    model = FineTunedVerifier(backbone=backbone, unfreeze_phikon_blocks=6).to(device)
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = list(model.head.parameters())
    n_train = sum(p.numel() for p in enc_params + head_params) / 1e6
    print(f"[train {backbone} gpu={gpu}] trainable={n_train:.2f}M, train_patches={len(ds_tr)}, dev_patches={len(ds_va)}, bs={bs}", flush=True)

    opt = torch.optim.AdamW([
        {"params": enc_params, "lr": 3e-5 if is_phikon else 5e-5, "weight_decay": 1e-2},
        {"params": head_params, "lr": 3e-4 if is_phikon else 5e-4, "weight_decay": 1e-2},
    ])
    total_steps = epochs * len(dl_tr)
    warmup_steps = len(dl_tr)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_metric = -1.0
    best_state = None
    best_meta = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        # Keep frozen Phikon-v2 blocks in eval mode cleanly
        tr_loss = 0.0
        n_batches = 0
        for xb, yb in dl_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device=device, dtype=torch.float32, non_blocking=True)
            # Mild label smoothing (0.01) for well-calibrated extreme FP tail
            yb_smooth = yb * 0.99 + 0.005
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb_smooth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(enc_params + head_params, 2.0)
            opt.step()
            sched.step()
            tr_loss += float(loss.item())
            n_batches += 1

        model.eval()
        va_scores, va_labels = [], []
        with torch.inference_mode():
            for xb, yb in dl_va:
                xb = xb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(xb).float()
                va_scores.append(lg.cpu().numpy())
                va_labels.append(yb.numpy())
        va_sc = np.concatenate(va_scores)
        va_y = np.concatenate(va_labels)
        ap = float(average_precision_score(va_y, va_sc))
        auc = float(roc_auc_score(va_y, va_sc))
        r_01 = recall_at_fpr(va_y, va_sc, 0.001)
        r_05 = recall_at_fpr(va_y, va_sc, 0.005)
        score = 0.5 * r_01 + 0.5 * ap
        print(f"[train {backbone} ep {ep}/{epochs}] loss={tr_loss/n_batches:.4f} | dev AP={ap:.4f} AUC={auc:.4f} "
              f"Rec@0.1%FPR={r_01:.4f} Rec@0.5%FPR={r_05:.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        if score > best_metric:
            best_metric = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_meta = dict(epoch=ep, dev_ap=ap, dev_auc=auc, dev_rec_01fpr=r_01, dev_rec_05fpr=r_05,
                             trainable_params_m=round(n_train, 2))

    torch.save(best_state, ckpt_path)
    meta_path.write_text(json.dumps(best_meta, indent=2))
    print(f"[train {backbone}] saved best ep={best_meta['epoch']} to {ckpt_path}", flush=True)
    return ckpt_path


# ==============================================================================
# 3. 100% Full-Scan 20x Scoring (Parallel Across 4 H100 GPUs) + Neg-Fit Tau Calibration
# ==============================================================================

@torch.inference_mode()
def score_slide_ft(img_path: str, grid_rc: np.ndarray, mpp_x: float, mpp_y: float,
                   model: FineTunedVerifier, device: torch.device, is_phikon: bool,
                   workers: int = 8, batch_size: int = 256) -> np.ndarray:
    loader = FastTileLoader(img_path, mpp_x, mpp_y, is_phikon=is_phikon)
    chunks = [grid_rc[i : i + batch_size] for i in range(0, len(grid_rc), batch_size)]
    outs = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for xb in ex.map(loader._read_chunk, chunks):
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = model(xb).float()
            outs.append(lg.cpu().numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


@torch.inference_mode()
def score_dataset(backbone: str, dataset: str, gpu: int) -> None:
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    dest = SCORE_DIR / f"ft_scores_{dataset}_{backbone}.npz"
    if dest.exists():
        print(f"[score {backbone} {dataset}] already exists: {dest}", flush=True)
        return

    device = torch.device(f"cuda:{gpu}")
    is_phikon = (backbone == "phikon_v2")
    model = FineTunedVerifier(backbone=backbone, unfreeze_phikon_blocks=6).to(device)
    model.load_state_dict(torch.load(CKPT_DIR / f"ft_verifier_{backbone}.pt", weights_only=True, map_location=device))
    model.eval()

    t0 = time.perf_counter()
    scores_all = {}

    if dataset == "cam16_negfit101":
        # Exact q99.99 threshold calibration strictly on 101 negative CAMELYON16 training slides
        df = manifest("fit")
        df = df[df["binary_label"] == 0].reset_index(drop=True)
        rng = np.random.default_rng(42)
        neg_pool = []
        for idx, r in enumerate(df.itertuples(index=False), 1):
            with h5py.File(resolve_path(r.feature_path), "r") as h:
                meta = json.loads(h.attrs["metadata_json"])
                grid = h["high_grid_rc"][:]
            # Full scan on negative fit slides (fast on H100: ~1.5s/slide for 101 slides -> ~2.5 min)
            sc = score_slide_ft(str(resolve_path(r.image_path)), grid, meta["mpp_x"], meta["mpp_y"],
                                model, device, is_phikon=is_phikon, workers=8, batch_size=256)
            neg_pool.append(sc)
            if idx % 25 == 0 or idx == len(df):
                print(f"[calibrate-tau {backbone} gpu={gpu}] {idx}/{len(df)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        all_neg = np.concatenate(neg_pool)
        tau = float(max(0.0, np.quantile(all_neg, 0.9999)))
        tau_path = CKPT_DIR / f"ft_tau_{backbone}.json"
        tau_path.write_text(json.dumps(dict(tau_q9999=tau, n_neg_tiles=int(len(all_neg)),
                                            q999=float(np.quantile(all_neg, 0.999)),
                                            q9999=float(np.quantile(all_neg, 0.9999))), indent=2))
        print(f"[calibrate-tau {backbone}] tau_q9999={tau:.4f} over {len(all_neg)} negative tiles -> {tau_path}", flush=True)
        return

    df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
    cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
    for idx, r in enumerate(df.itertuples(index=False), 1):
        with np.load(cache_dir / f"{r.slide_id}.npz") as z:
            grid = z["grid"]
        img_path = str(resolve_path(r.image_path))
        with openslide.OpenSlide(img_path) as s:
            mpp_x = float(s.properties.get("openslide.mpp-x", 0.25))
            mpp_y = float(s.properties.get("openslide.mpp-y", mpp_x))
        sc = score_slide_ft(img_path, grid, mpp_x, mpp_y, model, device, is_phikon=is_phikon, workers=8, batch_size=256)
        scores_all[r.slide_id] = sc
        if idx % 20 == 0 or idx == len(df):
            print(f"[score {backbone} {dataset} gpu={gpu}] {idx}/{len(df)} ({time.perf_counter()-t0:.1f}s)", flush=True)

    np.savez(dest, **scores_all)
    print(f"[score {backbone} {dataset}] saved {dest} ({len(scores_all)} slides, {time.perf_counter()-t0:.1f}s)", flush=True)


# ==============================================================================
# 4. Complete Unified Evaluation (FT Verifier + Published Baselines + NMS Audit)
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


def eval_cases_maxp(sub_df: pd.DataFrame, slides: dict, policy_fn, budget: int, hs_key: str, max_peaks: int = 2048):
    cases, reaches = [], []
    for row in sub_df.itertuples(index=False):
        c = slides[row.slide_id]
        ids = policy_fn(c, budget)
        sc = c[hs_key][ids]
        peaks = peak_indices(c["grid"], ids, sc, radius=2, maximum=max_peaks)
        cases.append(match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"]))
        reaches.append(sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]))
    w = np.ones((1, len(sub_df)), dtype=np.float32)
    curve = froc_weighted(froc_inputs(cases), w)[0]
    return cases, dict(
        froc=float(np.mean(curve)),
        sens_025=float(curve[0]),
        sens_05=float(curve[1]),
        sens_1fp=float(curve[2]),
        reach=int(sum(reaches)),
        lesions=int(sum(len(slides[r.slide_id]["eligible"]) for r in sub_df.itertuples(index=False))),
        thr_1fp=float(one_fp_threshold(cases)),
    )


@torch.inference_mode()
def evaluate_all(gpu: int = 0) -> None:
    device = torch.device(f"cuda:{gpu}")
    MANIFEST_OUT.mkdir(parents=True, exist_ok=True)
    ft_rows = []
    nms_rows = []

    for backbone in ("ctranspath", "phikon_v2"):
        in_dim = 768 if backbone == "ctranspath" else EMBED_DIM
        ft_tau = float(json.loads((CKPT_DIR / f"ft_tau_{backbone}.json").read_text())["tau_q9999"])
        fm_tau = 1.780 if backbone == "ctranspath" else 2.083

        # Load frozen published baseline models (trained earlier strictly on Train-172 / Dev-78)
        clam_meta = json.loads((PUB_CKPT_DIR / f"clam_sb_{backbone}.json").read_text())
        dsmil_meta = json.loads((PUB_CKPT_DIR / f"dsmil_{backbone}.json").read_text())
        zoom_meta = json.loads((PUB_CKPT_DIR / f"zoommil_{backbone}.json").read_text())

        clam_m = CLAM_SB(gate=True, size_arg="small", dropout=0.25, k_sample=8, n_classes=2,
                         instance_loss_fn=nn.CrossEntropyLoss(), subtyping=False, embed_dim=in_dim).to(device)
        clam_m.load_state_dict(torch.load(PUB_CKPT_DIR / f"clam_sb_{backbone}.pt", weights_only=True, map_location=device))
        clam_m.eval()

        dsmil_m = DSMIL(in_dim=in_dim, hidden=256, q_dim=128, dropout=0.25).to(device)
        dsmil_m.load_state_dict(torch.load(PUB_CKPT_DIR / f"dsmil_{backbone}.pt", weights_only=True, map_location=device))
        dsmil_m.eval()

        zoom_m = ZoomMIL(in_dim=in_dim, hidden=256, attn_dim=128, dropout=0.25, num_samples=40, sigma=0.5).to(device)
        zoom_m.load_state_dict(torch.load(PUB_CKPT_DIR / f"zoommil_{backbone}.pt", weights_only=True, map_location=device))
        zoom_m.eval()

        ats_m = AttentionSamplingATS(feat_dim=in_dim, hidden=256, dropout=0.25).to(device)
        ats_m.load_state_dict(torch.load(PUB_CKPT_DIR / f"ats_{backbone}.pt", weights_only=True, map_location=device))
        ats_m.eval()

        clam_best_key = f"clam_{clam_meta['best_head']}"
        dsmil_best_key = f"dsmil_{dsmil_meta['best_head']}"
        zoom_best_key = "zoom_gate" if zoom_meta["best_head"] == "gate" else "zoom_aux_inst"

        for dataset in ("cam17_ext110", "cam16_test129"):
            df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
            cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
            ft_npz = np.load(SCORE_DIR / f"ft_scores_{dataset}_{backbone}.npz")
            low_npz = np.load(PUB_LOW_DIR / f"low_{dataset}_{backbone}.npz")

            slides = {}
            for row in df.itertuples(index=False):
                with np.load(cache_dir / f"{row.slide_id}.npz") as z:
                    d = {k: z[k] for k in z.files}
                d["hs_ft"] = ft_npz[row.slide_id]
                assert len(d["hs_ft"]) == len(d["grid"]), f"FT score length mismatch on {row.slide_id}"

                lo_t = torch.as_tensor(low_npz[row.slide_id], dtype=torch.float32, device=device)
                a_vec, h_clam = clam_m.attention_net(lo_t)
                d["clam_attn"] = a_vec.squeeze(-1).cpu().numpy().astype(np.float32)
                c_bag = clam_m.classifiers(h_clam)
                d["clam_inst_bag"] = (c_bag[:, 1] - c_bag[:, 0]).cpu().numpy().astype(np.float32)
                c_pos = clam_m.instance_classifiers[1](h_clam)
                d["clam_inst_pos"] = (c_pos[:, 1] - c_pos[:, 0]).cpu().numpy().astype(np.float32)

                _, _, c_l, a_l = dsmil_m(lo_t)
                d["dsmil_inst"] = c_l.cpu().numpy().astype(np.float32)
                d["dsmil_attn"] = a_l.cpu().numpy().astype(np.float32)

                g_sc, _, aux_inst, _ = zoom_m.low_scores(lo_t)
                d["zoom_gate"] = g_sc.cpu().numpy().astype(np.float32)
                d["zoom_aux_inst"] = aux_inst.cpu().numpy().astype(np.float32)

                with np.load(PUB_THUMB_DIR / f"{row.slide_id}.npz") as tz:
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

            subsets = ([("all129", df), ("micro_neg", df[df["lesion_class"] != "macro"].reset_index(drop=True))]
                       if dataset == "cam16_test129" else [("all110", df)])

            # Part A: NMS max_peaks=128 vs 2048 audit across 5-mask, 71-mask linear, and FT verifiers (Full Scan & 2% Cap2)
            for sub_name, sub_df in subsets:
                if sub_name == "micro_neg":
                    continue
                for v_name, hs_k in (("5mask_linear", "hs_5mask"), ("71mask_linear", "hs_fullmask"), ("ft_verifier", "hs_ft")):
                    for mp in (128, 2048):
                        _, r_fs = eval_cases_maxp(sub_df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, hs_k, max_peaks=mp)
                        _, r_c2 = eval_cases_maxp(sub_df, slides, lambda c, b: observe_custom_morton(
                            c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c[hs_k], 2,
                            explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
                            2, hs_k, max_peaks=mp)
                        nms_rows.append(dict(dataset=dataset, subset=sub_name, backbone=backbone, verifier=v_name,
                                             max_peaks=mp, fullscan_froc=r_fs["froc"], cap2_2pct_froc=r_c2["froc"],
                                             retain_pct=100.0 * r_c2["froc"] / max(r_fs["froc"], 1e-9)))

            # Part B: Full Benchmark under High-FROC Fine-Tuned Verifier (uncapped NMS max_peaks=2048)
            policies_ft = {
                "ats_sample": lambda c, b: select_ats_child_tiles(c["ats_ch"], b, stochastic=True, seed=42),
                "clam_inst_uncap": lambda c, b, k=clam_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=16),
                "clam_inst_cap4": lambda c, b, k=clam_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=4),
                "dsmil_uncap": lambda c, b, k=dsmil_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=16),
                "dsmil_cap4": lambda c, b, k=dsmil_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=4),
                "zoommil_gate_uncap": lambda c, b: select_pure_topk_parents_fast(c, c["zoom_gate"], b, cap=16),
                "zoommil_best_cap4": lambda c, b, k=zoom_best_key: select_pure_topk_parents_fast(c, c[k], b, cap=4),
                "direct_71m_m0": lambda c, b: select_pure_topk_parents_fast(c, c["fm_direct_p"], b, cap=16),
                "direct_71m_m40": lambda c, b: np.concatenate(select_parents(c["grid"], c["parents"], c["fm_direct_p"], budget=b)),
                "st_pmf_pc_m40": lambda c, b: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_ft"]: hs[ix], budget_percent=b, probe_cap=2,
                    confirm_threshold=ft_tau, deepen_fraction=0.4, neighbor_bonus=4.0)[0],
                "st_pmf_pc_m0": lambda c, b: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_ft"], b,
                    explore_total_frac=0.0, probe_cap=2, confirm_threshold=ft_tau, deepen_fraction=0.4, neighbor_bonus=4.0),
                "st_pmf_cap2_m40": lambda c, b: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_ft"]: hs[ix], budget_percent=b, probe_cap=2,
                    confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0)[0],
                "st_pmf_cap2_m0": lambda c, b: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_ft"], b,
                    explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
            }

            for sub_name, sub_df in subsets:
                bw = make_boot_weights(dataset, sub_df)
                cs_fs, r_fs = eval_cases_maxp(sub_df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_ft", max_peaks=2048)
                print(f"\n=== FT VERIFIER [{backbone} {dataset}/{sub_name}] (max_peaks=2048) Full Scan FROC={r_fs['froc']:.4f} "
                      f"(0.25/0.5/1FP={r_fs['sens_025']:.3f}/{r_fs['sens_05']:.3f}/{r_fs['sens_1fp']:.3f}) ===", flush=True)

                budgets = (1, 2, 5, 10) if sub_name in ("all110", "all129") else (2,)
                for bud in budgets:
                    cs_map, r_map = {}, {}
                    for pn, pfn in policies_ft.items():
                        cs_map[pn], r_map[pn] = eval_cases_maxp(sub_df, slides, pfn, bud, "hs_ft", max_peaks=2048)

                    for pn in policies_ft:
                        d_c2, lo_c2, hi_c2 = obs_diff_and_ci(cs_map["st_pmf_cap2_m0"], cs_map[pn], r_map["st_pmf_cap2_m0"]["froc"], r_map[pn]["froc"], bw)
                        d_pc, lo_pc, hi_pc = obs_diff_and_ci(cs_map["st_pmf_pc_m0"], cs_map[pn], r_map["st_pmf_pc_m0"]["froc"], r_map[pn]["froc"], bw)
                        d_fs, lo_fs, hi_fs = obs_diff_and_ci(cs_map[pn], cs_fs, r_map[pn]["froc"], r_fs["froc"], bw)
                        ft_rows.append(dict(
                            dataset=dataset, subset=sub_name, backbone=backbone, budget=bud, max_peaks=2048,
                            policy=pn, froc=r_map[pn]["froc"], sens_1fp=r_map[pn]["sens_1fp"],
                            reach=r_map[pn]["reach"], lesions=r_map[pn]["lesions"], thr_1fp=r_map[pn]["thr_1fp"],
                            fullscan_froc=r_fs["froc"], retain_pct=100.0 * r_map[pn]["froc"] / max(r_fs["froc"], 1e-9),
                            cap2_0_minus_pol=d_c2, cap2_0_lo=lo_c2, cap2_0_hi=hi_c2,
                            pc0_minus_pol=d_pc, pc0_lo=lo_pc, pc0_hi=hi_pc,
                            pol_minus_fs=d_fs, fs_lo=lo_fs, fs_hi=hi_fs,
                        ))
                        if bud == 2:
                            sig = "*" if lo_c2 > 0 else ("†" if hi_c2 < 0 else " ")
                            print(f"  2% {pn:18s}: FROC={r_map[pn]['froc']:.4f} ({100*r_map[pn]['froc']/r_fs['froc']:5.1f}% FS) "
                                  f"R={r_map[pn]['reach']:3d}/{r_map[pn]['lesions']} | Cap2-pol={d_c2:+.4f} [{lo_c2:+.3f},{hi_c2:+.3f}]{sig} | "
                                  f"pol-FS={d_fs:+.4f} [{lo_fs:+.3f},{hi_fs:+.3f}]", flush=True)

    pd.DataFrame(ft_rows).to_csv(MANIFEST_OUT / "ft_verifier_benchmark.csv", index=False)
    pd.DataFrame(nms_rows).to_csv(MANIFEST_OUT / "nms_maxpeaks_audit.csv", index=False)
    print(f"\nSaved {len(ft_rows)} rows -> {MANIFEST_OUT / 'ft_verifier_benchmark.csv'}", flush=True)
    print(f"Saved {len(nms_rows)} rows -> {MANIFEST_OUT / 'nms_maxpeaks_audit.csv'}", flush=True)


def audit_max2048() -> None:
    """Compute exact uncapped-NMS (max_peaks=2048) 5-mask & 71-mask linear rows of the three-verifier progression."""
    rows = []
    for backbone in ("ctranspath", "phikon_v2"):
        tau5 = 0.812 if backbone == "ctranspath" else 0.0
        tau71 = 1.780 if backbone == "ctranspath" else 2.083
        for dataset, sub_name in (("cam17_ext110", "all110"), ("cam16_test129", "all129")):
            df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
            bw = make_boot_weights(dataset, df)
            cdir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
            slides = {}
            for row in df.itertuples(index=False):
                with np.load(cdir / f"{row.slide_id}.npz") as z:
                    slides[row.slide_id] = {k: z[k] for k in z.files}

            # 5-Mask Linear (max_peaks=2048)
            cs_fs5, r_fs5 = eval_cases_maxp(df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_5mask", max_peaks=2048)
            pols5 = {
                "st_pmf_pc_m40": lambda c, b, t=tau5: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=b, probe_cap=2,
                    confirm_threshold=t, deepen_fraction=0.4, neighbor_bonus=4.0)[0],
                "st_pmf_cap2_m0": lambda c, b: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], b,
                    explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
                "full_scan_100": lambda c, b: np.arange(len(c["grid"]), dtype=np.int64),
            }
            for pn, pfn in pols5.items():
                bud = 100 if pn == "full_scan_100" else 2
                cs, r = (cs_fs5, r_fs5) if pn == "full_scan_100" else eval_cases_maxp(df, slides, pfn, bud, "hs_5mask", max_peaks=2048)
                d_fs, lo_fs, hi_fs = obs_diff_and_ci(cs, cs_fs5, r["froc"], r_fs5["froc"], bw)
                rows.append(dict(
                    dataset=dataset, subset=sub_name, backbone=backbone, verifier="5mask_linear",
                    budget=bud, max_peaks=2048, policy=pn, froc=r["froc"], reach=r["reach"], lesions=r["lesions"],
                    fullscan_froc=r_fs5["froc"], retain_pct=100.0 * r["froc"] / max(r_fs5["froc"], 1e-9),
                    diff_vs_dir=float("nan"), ci_dir_lo=float("nan"), ci_dir_hi=float("nan"),
                    diff_vs_fs=d_fs, ci_fs_lo=lo_fs, ci_fs_hi=hi_fs,
                ))

            # 71-Mask Linear (max_peaks=2048)
            cs_fs71, r_fs71 = eval_cases_maxp(df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_fullmask", max_peaks=2048)
            cs_d71, r_d71 = eval_cases_maxp(df, slides, lambda c, b: np.concatenate(select_parents(c["grid"], c["parents"], c["fm_direct_p"], budget=b)), 2, "hs_fullmask", max_peaks=2048)
            pols71 = {
                "direct_71m_m40": None,
                "st_joint_pc_m40": lambda c, b, t=tau71: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=b, probe_cap=2,
                    confirm_threshold=t, deepen_fraction=0.4, neighbor_bonus=4.0)[0],
                "st_joint_cap2_m0": lambda c, b: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_fullmask"], b,
                    explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
                "morph_only_pc_m40": lambda c, b, t=tau71: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["mo_fm_par"], c["mo_fm_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=b, probe_cap=2,
                    confirm_threshold=t, deepen_fraction=0.4, neighbor_bonus=4.0)[0],
                "full_scan_100": None,
            }
            for pn, pfn in pols71.items():
                bud = 100 if pn == "full_scan_100" else 2
                if pn == "direct_71m_m40":
                    cs, r = cs_d71, r_d71
                elif pn == "full_scan_100":
                    cs, r = cs_fs71, r_fs71
                else:
                    cs, r = eval_cases_maxp(df, slides, pfn, bud, "hs_fullmask", max_peaks=2048)
                d_dir, lo_dir, hi_dir = obs_diff_and_ci(cs, cs_d71, r["froc"], r_d71["froc"], bw)
                d_fs, lo_fs, hi_fs = obs_diff_and_ci(cs, cs_fs71, r["froc"], r_fs71["froc"], bw)
                rows.append(dict(
                    dataset=dataset, subset=sub_name, backbone=backbone, verifier="71mask_linear",
                    budget=bud, max_peaks=2048, policy=pn, froc=r["froc"], reach=r["reach"], lesions=r["lesions"],
                    fullscan_froc=r_fs71["froc"], retain_pct=100.0 * r["froc"] / max(r_fs71["froc"], 1e-9),
                    diff_vs_dir=d_dir, ci_dir_lo=lo_dir, ci_dir_hi=hi_dir,
                    diff_vs_fs=d_fs, ci_fs_lo=lo_fs, ci_fs_hi=hi_fs,
                ))
            print(f"[audit-max2048] Done {backbone} {sub_name}", flush=True)

    out_df = pd.DataFrame(rows)
    out_path = MANIFEST_OUT / "verifier_progression_max2048_audit.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved {len(out_df)} rows -> {out_path}", flush=True)
    print(out_df[["subset", "backbone", "verifier", "policy", "froc", "reach", "retain_pct", "diff_vs_dir", "ci_dir_lo", "ci_dir_hi", "diff_vs_fs", "ci_fs_lo", "ci_fs_hi"]].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare-patches")
    p1.add_argument("--gpu", type=int, default=0)
    p1.add_argument("--workers", type=int, default=16)

    p2 = sub.add_parser("train")
    p2.add_argument("--backbone", choices=("ctranspath", "phikon_v2"), required=True)
    p2.add_argument("--gpu", type=int, default=0)
    p2.add_argument("--epochs", type=int, default=8)

    p3 = sub.add_parser("score")
    p3.add_argument("--backbone", choices=("ctranspath", "phikon_v2"), required=True)
    p3.add_argument("--dataset", choices=("cam17_ext110", "cam16_test129", "cam16_negfit101"), required=True)
    p3.add_argument("--gpu", type=int, default=0)

    p4 = sub.add_parser("eval-all")
    p4.add_argument("--gpu", type=int, default=0)

    sub.add_parser("audit-max2048")

    args = ap.parse_args()
    if args.cmd == "prepare-patches":
        prepare_patches(args.gpu, args.workers)
    elif args.cmd == "train":
        train_verifier(args.backbone, args.gpu, args.epochs)
    elif args.cmd == "score":
        score_dataset(args.backbone, args.dataset, args.gpu)
    elif args.cmd == "eval-all":
        evaluate_all(args.gpu)
    elif args.cmd == "audit-max2048":
        audit_max2048()


if __name__ == "__main__":
    main()
