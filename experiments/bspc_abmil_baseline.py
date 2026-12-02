"""BSPC Revision Experiment 1:
1. Learned 5x Gated ABMIL Attention Selector Baseline (Ilse et al., 2018) trained on the exact same
   172 CAMELYON16 training slides (slide-level labels only, zero pixel masks) for BOTH CTransPath and Phikon-v2.
2. Evaluates ABMIL 5x Attn (uncapped & cap=4, both 40%-Morton and 0%-Morton) on:
   - External CAMELYON17 All-110 (131 lesions)
   - Official CAMELYON16 Test-129 (226 lesions) & Micro+Neg (69 lesions)
   within the unified BF16 100%-cached pathway with observed Delta + 10,000-resample paired 95% CIs.
3. Also computes decomposed Reach Rate (R/L), Conditional Detection given Reach (Det_1FP / R),
   and 1-FP/WSI threshold (thr_1FP) across budgets (1%, 2%, 5%, 10%, 100% Full Scan) to cleanly
   separate lesion discovery from verifier false-positive threshold inflation.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pmf.encoder import load_ctranspath
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices
from pmf.phikon import EMBED_DIM, encode_phikon_with_spatial, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.wsi import build_tissue_grid
from .field_failure_attribution import one_fp_threshold
from .phase4_cam16_test import load_test_manifest
from .phikon_extract import OUT as PHIKON_FEAT_DIR, PhikonSlideReader
from .phikon_train_eval import OUT as PHIKON_DIR, norm as phikon_norm
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, encode_low_with_spatial, load_external_manifest
from .tmi_v3_dev_ablations import observe_custom_morton
from .tmi_v3_fullscan_ext_test import OUT as V3_FS_DIR
from .tmi_v4_master_audit import eval_cases, obs_diff_and_ci, select_pure_topk_parents
from .whole_grid_data import ROOT, manifest, normalize, statistics
from .whole_grid_timing import SlideReader


CT_FEAT_DIR = ROOT / "data/features/camelyon16"
OUT = ROOT / "runs/experiments/bspc_rev1"


class GatedABMIL(nn.Module):
    """Standard Gated Attention-Based MIL (Ilse et al., ICML 2018) on 5x parent embeddings."""

    def __init__(self, in_dim: int, hidden: int = 256, attn_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attn_v = nn.Linear(hidden, attn_dim)
        self.attn_u = nn.Linear(hidden, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.proj(x)
        a_logits = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1)
        a_weights = torch.softmax(a_logits, dim=0)
        bag = torch.sum(a_weights.unsqueeze(-1) * h, dim=0)
        logit = self.classifier(bag).squeeze(-1)
        return logit, a_logits


def train_abmil_5x(backbone: str, device: torch.device, seed: int = 42, epochs: int = 30) -> GatedABMIL:
    ckpt = OUT / f"abmil_5x_{backbone}.pt"
    in_dim = 768 if backbone == "ctranspath" else EMBED_DIM
    model = GatedABMIL(in_dim=in_dim).to(device)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
        model.eval()
        return model

    fit_df = manifest("fit")
    if backbone == "ctranspath":
        stats = statistics(device)
        feat_dir = CT_FEAT_DIR
    else:
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        feat_dir = PHIKON_FEAT_DIR

    bags = []
    for row in fit_df.itertuples(index=False):
        with h5py.File(feat_dir / f"{row.slide_id}.h5", "r") as h:
            lo = h["low_features"][:]
        lo_t = torch.as_tensor(lo, device=device)
        lo_n = (normalize(lo_t, "low", stats) if backbone == "ctranspath" else phikon_norm(lo_t, "low", stats)).float()
        bags.append((lo_n, float(row.binary_label)))

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pos_cnt = sum(y > 0.5 for _, y in bags)
    neg_cnt = len(bags) - pos_cnt
    pos_weight = torch.tensor([neg_cnt / max(pos_cnt, 1)], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(bags))
        losses = []
        for idx in order:
            x, y = bags[int(idx)]
            opt.zero_grad()
            logit, _ = model(x)
            loss = F.binary_cross_entropy_with_logits(logit.unsqueeze(0), torch.tensor([y], device=device), pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
    model.eval()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    print(f"[ABMIL {backbone}] trained {epochs} epochs, final train loss={np.mean(losses):.4f}", flush=True)
    return model


@torch.inference_mode()
def encode_low_fast(image_path: str, low_rc: np.ndarray, mpp_x: float, mpp_y: float,
                    encoder, device: torch.device, is_phikon: bool, workers: int = 8, batch_size: int = 64) -> torch.Tensor:
    from torchvision import transforms
    import openslide
    with openslide.OpenSlide(image_path) as s:
        ds_t = 2.0 / np.sqrt(mpp_x * mpp_y)
        lvl = s.get_best_level_for_downsample(ds_t)
        ds = float(s.level_downsamples[lvl])
    rw = max(1, int(round(512.0 / (mpp_x * ds))))
    rh = max(1, int(round(512.0 / (mpp_y * ds))))
    interp = transforms.InterpolationMode.BICUBIC if is_phikon else transforms.InterpolationMode.BILINEAR
    tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=interp),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

    def _chunk(rc_ch: np.ndarray) -> torch.Tensor:
        out = torch.empty((len(rc_ch), 3, 224, 224), dtype=torch.float32)
        with openslide.OpenSlide(image_path) as slide:
            for i, (r, c) in enumerate(rc_ch):
                x = int(np.floor(float(c) * 512.0 / mpp_x))
                y = int(np.floor(float(r) * 512.0 / mpp_y))
                img = slide.read_region((x, y), lvl, (rw, rh)).convert("RGB")
                out[i] = tf(img)
        return out

    chunks = [low_rc[i : i + batch_size] for i in range(0, len(low_rc), batch_size)]
    feats = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for xb in ex.map(_chunk, chunks):
            xb = xb.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                if is_phikon:
                    fb = encoder(pixel_values=xb).last_hidden_state[:, 0, :].float()
                else:
                    fb = encoder(xb).float()
            feats.append(fb)
    return torch.cat(feats, dim=0)


@torch.inference_mode()
def score_abmil_on_dataset(backbone: str, dataset: str, model: GatedABMIL, gpu_ids: list[int]) -> dict[str, np.ndarray]:
    cache_path = OUT / f"abmil_scores_{dataset}_{backbone}.npz"
    if cache_path.exists():
        with np.load(cache_path) as z:
            return {k: z[k] for k in z.files}

    df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
    cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
    dev = torch.device(f"cuda:{gpu_ids[0]}")
    m_local = model.to(dev).eval()
    is_phikon = (backbone == "phikon_v2")
    if not is_phikon:
        enc = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=dev)
        stats = statistics(dev)
    else:
        enc = load_phikon_v2(dev)
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=dev) for k in z.files}

    t0 = time.perf_counter()
    scores_all = {}
    for idx, row in enumerate(df.itertuples(index=False)):
        with np.load(cache_dir / f"{row.slide_id}.npz") as z:
            low_rc = z["low_rc"]
        import openslide
        with openslide.OpenSlide(row.image_path) as s:
            mpp_x = float(s.properties.get("openslide.mpp-x", 0.25))
            mpp_y = float(s.properties.get("openslide.mpp-y", mpp_x))
        lo_raw = encode_low_fast(row.image_path, low_rc, mpp_x, mpp_y, enc, dev, is_phikon=is_phikon)
        lo_n = (normalize(lo_raw, "low", stats) if not is_phikon else phikon_norm(lo_raw, "low", stats)).float()
        _, a_logits = m_local(lo_n)
        scores_all[row.slide_id] = a_logits.detach().cpu().numpy().astype(np.float32)
        if (idx + 1) % 30 == 0 or (idx + 1) == len(df):
            print(f"[ABMIL {backbone} {dataset}] {idx+1}/{len(df)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    np.savez(cache_path, **scores_all)
    return scores_all


def select_capped_40morton(grid, parents, parent_scores, budget, cap=4):
    """40%-Morton + capped top-k parent selection (same schedule as Diverse 5x cap=4)."""
    from pmf.focus_selection import select_diverse_parents
    return np.concatenate(select_diverse_parents(grid, parents, parent_scores, budget=budget, max_children=cap))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--backbone", choices=("ctranspath", "phikon_v2"), default=None)
    ap.add_argument("--dataset", choices=("cam17_ext110", "cam16_test129"), default=None)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    dev0 = torch.device(f"cuda:{args.gpu}")

    if args.score_only:
        model = train_abmil_5x(args.backbone, dev0)
        score_abmil_on_dataset(args.backbone, args.dataset, model, [args.gpu])
        return

    abmil_rows = []
    decomp_rows = []

    for backbone in ("ctranspath", "phikon_v2"):
        model = train_abmil_5x(backbone, dev0)
        v5_tau = CT_CONFIRM if backbone == "ctranspath" else float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

        for dataset in ("cam17_ext110", "cam16_test129"):
            abmil_scores = score_abmil_on_dataset(backbone, dataset, model, [args.gpu])
            df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
            cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
            slides = {}
            for row in df.itertuples(index=False):
                with np.load(cache_dir / f"{row.slide_id}.npz") as z:
                    d = {k: z[k] for k in z.files}
                d["abmil_p"] = abmil_scores[row.slide_id]
                assert len(d["abmil_p"]) == len(d["direct_p"]), f"Mismatch on {row.slide_id}"
                slides[row.slide_id] = d

            def _bw(sub_df):
                if dataset == "cam16_test129":
                    rng = np.random.default_rng(20261124)
                    lb = (sub_df["lesion_class"].to_numpy() != "negative").astype(int)
                    w = np.zeros((10000, len(lb)), dtype=np.float32)
                    for cls in np.unique(lb):
                        idx = np.flatnonzero(lb == cls)
                        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=10000)
                    return w
                return patient_bootstrap(sub_df["challenge_group"].to_numpy(), sub_df["center"].to_numpy(), repetitions=10000)

            subsets = [("all129", df), ("micro_neg", df[df["lesion_class"] != "macro"].reset_index(drop=True))] if dataset == "cam16_test129" else [("all110", df)]

            for sub_name, sub_df in subsets:
                bw = _bw(sub_df)
                # Full scan decomposition
                cs_fs, r_fs = eval_cases(sub_df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_5mask")
                det_fs = int(round(r_fs["sens_1fp"] * r_fs["lesions"]))
                decomp_rows.append(dict(
                    dataset=dataset, subset=sub_name, backbone=backbone, budget=100, policy="full_scan_100",
                    froc=r_fs["froc"], sens_1fp=r_fs["sens_1fp"], reach=r_fs["reach"], lesions=r_fs["lesions"],
                    reach_rate=r_fs["reach"] / r_fs["lesions"],
                    det_1fp=det_fs, cond_det_given_reach=det_fs / max(r_fs["reach"], 1),
                    thr_1fp=r_fs["thr_1fp"],
                ))

                for b in (1, 2, 5, 10):
                    pols = {
                        "direct_m40": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["direct_p"], budget=bud)),
                        "direct_m0": lambda c, bud: select_pure_topk_parents(c["grid"], c["parents"], c["direct_p"], budget=bud, cap=16),
                        "abmil_m40": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["abmil_p"], budget=bud)),
                        "abmil_m0": lambda c, bud: select_pure_topk_parents(c["grid"], c["parents"], c["abmil_p"], budget=bud, cap=16),
                        "abmil_cap4_m0": lambda c, bud: select_pure_topk_parents(c["grid"], c["parents"], c["abmil_p"], budget=bud, cap=4),
                        "st_static_cap2_m40": lambda c, bud: observe_probe_confirm(
                            c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                            lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0,
                        )[0],
                        "st_static_cap2_m0": lambda c, bud: observe_custom_morton(
                            c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], bud,
                            explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0,
                        ),
                        "st_pc2_m40": lambda c, bud: observe_probe_confirm(
                            c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                            lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                        )[0],
                        "st_pc2_m0": lambda c, bud: observe_custom_morton(
                            c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], bud,
                            explore_total_frac=0.0, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                        ),
                    }
                    cs_map, r_map = {}, {}
                    for pn, pfn in pols.items():
                        cs_map[pn], r_map[pn] = eval_cases(sub_df, slides, pfn, b, "hs_5mask")

                    for pn in pols:
                        d_pc40, lo_pc40, hi_pc40 = obs_diff_and_ci(cs_map["st_pc2_m40"], cs_map[pn], r_map["st_pc2_m40"]["froc"], r_map[pn]["froc"], bw)
                        d_cap2, lo_cap2, hi_cap2 = obs_diff_and_ci(cs_map["st_static_cap2_m40"], cs_map[pn], r_map["st_static_cap2_m40"]["froc"], r_map[pn]["froc"], bw)
                        d_m0, lo_m0, hi_m0 = obs_diff_and_ci(cs_map["st_pc2_m0"], cs_map[pn], r_map["st_pc2_m0"]["froc"], r_map[pn]["froc"], bw)
                        d_c2m0, lo_c2m0, hi_c2m0 = obs_diff_and_ci(cs_map["st_static_cap2_m0"], cs_map[pn], r_map["st_static_cap2_m0"]["froc"], r_map[pn]["froc"], bw)
                        abmil_rows.append(dict(
                            r_map[pn], dataset=dataset, subset=sub_name, backbone=backbone, budget=b, policy=pn,
                            pc40_minus_pol=d_pc40, pc40_lo=lo_pc40, pc40_hi=hi_pc40,
                            cap2_40_minus_pol=d_cap2, cap2_40_lo=lo_cap2, cap2_40_hi=hi_cap2,
                            pc0_minus_pol=d_m0, pc0_lo=lo_m0, pc0_hi=hi_m0,
                            cap2_0_minus_pol=d_c2m0, cap2_0_lo=lo_c2m0, cap2_0_hi=hi_c2m0,
                        ))
                        if pn in ("direct_m40", "abmil_m40", "st_static_cap2_m40", "st_pc2_m40"):
                            det = int(round(r_map[pn]["sens_1fp"] * r_map[pn]["lesions"]))
                            decomp_rows.append(dict(
                                dataset=dataset, subset=sub_name, backbone=backbone, budget=b, policy=pn,
                                froc=r_map[pn]["froc"], sens_1fp=r_map[pn]["sens_1fp"], reach=r_map[pn]["reach"], lesions=r_map[pn]["lesions"],
                                reach_rate=r_map[pn]["reach"] / r_map[pn]["lesions"],
                                det_1fp=det, cond_det_given_reach=det / max(r_map[pn]["reach"], 1),
                                thr_1fp=r_map[pn]["thr_1fp"],
                            ))

    pd.DataFrame(abmil_rows).to_csv(OUT / "abmil_and_static_cap2_comparison.csv", index=False)
    pd.DataFrame(decomp_rows).to_csv(OUT / "reach_vs_fp_decomposition.csv", index=False)
    print("\n=== KEY 2% RESULTS (ABMIL 5x vs ST-PMF Static cap=2 & Probe-Confirm) ===")
    df_res = pd.DataFrame(abmil_rows)
    sub2 = df_res[(df_res.budget == 2) & (df_res.subset.isin(["all110", "all129"])) & (df_res.policy.isin(["direct_m0", "abmil_m0", "abmil_cap4_m0", "st_static_cap2_m0", "st_pc2_m0", "abmil_m40", "st_static_cap2_m40", "st_pc2_m40"]))]
    print(sub2[["dataset", "backbone", "policy", "froc", "reach", "pc0_minus_pol", "pc0_lo", "pc0_hi", "cap2_0_minus_pol", "cap2_0_lo", "cap2_0_hi"]].to_string(index=False))


if __name__ == "__main__":
    main()
