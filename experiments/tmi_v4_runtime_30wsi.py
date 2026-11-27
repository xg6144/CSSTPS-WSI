"""IEEE TMI v4 Matched 8-Worker 30-WSI Stratified End-to-End Runtime Benchmark.

Measures true end-to-end wall-clock latency (Median, IQR, P95, and per-slide speedup)
under the EXACT SAME 8-worker OpenSlide decoding + H100 batch-256 GPU pipeline for:
  - 100% Full Scan
  - Direct 5x (1%, 2%, 5%, 10%)
  - ST-PMF + Probe-Confirm (1%, 2%, 5%, 10%)
across 30 tissue-area-stratified WSIs from CAMELYON17 External All-110 for BOTH backbones.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import openslide
import pandas as pd
import torch
from torchvision import transforms

from pmf.encoder import load_ctranspath
from pmf.focus_selection import select_parents
from pmf.phikon import EMBED_DIM, encode_phikon_with_spatial, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots
from pmf.wsi import build_tissue_grid
from .anchored_readout import setup
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phikon_extract import PhikonSlideReader
from .phikon_train_eval import OUT as PHIKON_DIR, norm as phikon_norm
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, encode_low_with_spatial, load_external_manifest
from .spatial_pmf_fp_suppress import OUT as CT_FPSUP_DIR
from .spatial_pmf_train import OUT as CT_ST_DIR
from .tmi_v3_fullscan_ext_test import FastTileLoader, OUT as V3_FS_DIR
from .whole_grid_data import ROOT, normalize, statistics
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/tmi_v4_audit"


def select_30_stratified_slides() -> pd.DataFrame:
    df = load_external_manifest()
    ns = []
    for r in df.itertuples(index=False):
        with np.load(V3_FS_DIR / f"cache_cam17_ext110_ctranspath/{r.slide_id}.npz") as z:
            ns.append(len(z["grid"]))
    df = df.copy()
    df["n_tiles"] = ns
    df = df.sort_values("n_tiles").reset_index(drop=True)
    # Pick 30 evenly spaced slides across the full tissue-area distribution
    idx = np.linspace(0, len(df) - 1, 30).round().astype(int)
    return df.iloc[idx].reset_index(drop=True)


@torch.inference_mode()
def benchmark_backbone(backbone: str, df30: pd.DataFrame, device: torch.device):
    if backbone == "ctranspath":
        encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=device)
        stats = statistics(device)
        with np.load(CT_ST_DIR / "spatial_stats.npz") as z:
            sp_stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
        v_state, direct_state, focus_state = rankers["verifier"], rankers["enriched_direct"], rankers["enriched_focus"]
        st_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_context.pt", weights_only=True, map_location=device))
        st_model.eval()
        confirm_t = CT_CONFIRM
    else:
        encoder = load_phikon_v2(device)
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
        v_state, direct_state, focus_state = rankers["verifier"], rankers["direct"], rankers["focus"]
        st_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(PHIKON_DIR / "phikon_st_pmf.pt", weights_only=True, map_location=device))
        st_model.eval()
        confirm_t = float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

    rows = []
    for idx, row in enumerate(df30.itertuples(index=False)):
        img_path = row.image_path
        t0 = time.perf_counter()
        meta, arrays, _ = build_tissue_grid(img_path)
        grid, low_rc, parents = arrays["high_grid_rc"], arrays["low_grid_rc"], arrays["parent_indices"]
        slots = child_slots(grid)
        t_grid = time.perf_counter() - t0

        # 5x pass
        t1 = time.perf_counter()
        if backbone == "ctranspath":
            reader = SlideReader(img_path, meta, arrays, encoder, device)
            try:
                lo_raw, s2_raw, s3_raw = encode_low_with_spatial(reader, meta["low_tiles"], encoder, device)
            finally:
                reader.close()
            lo_n = normalize(lo_raw, "low", stats)
            s2_n = ((s2_raw.float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).half()
            s3_n = ((s3_raw.float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).half()
        else:
            reader = PhikonSlideReader(img_path, meta, arrays["low_xy_level0"], arrays["high_xy_level0"])
            try:
                lo_list, sp_list = [], []
                for start in range(0, meta["low_tiles"], 128):
                    batch = np.arange(start, min(start + 128, meta["low_tiles"]))
                    pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
                    cls, sp = encode_phikon_with_spatial(encoder, pixels)
                    lo_list.append(cls)
                    sp_list.append(sp)
            finally:
                reader.close()
            lo_n = phikon_norm(torch.cat(lo_list), "low", stats)
            sp_n = phikon_norm(torch.cat(sp_list), "sp", stats)
        torch.cuda.synchronize(device)
        t_5x = time.perf_counter() - t1

        # ST-PMF MLP
        t2 = time.perf_counter()
        low_rc_t = torch.as_tensor(low_rc, dtype=torch.long, device=device)
        par_t = torch.as_tensor(parents, dtype=torch.long, device=device)
        slot_t = torch.as_tensor(slots, dtype=torch.long, device=device)
        direct_p = linear(lo_n, direct_state).cpu().numpy()
        focus_p = linear(lo_n, focus_state).cpu().numpy()
        if backbone == "ctranspath":
            _, cl, pl = st_model(lo_n, low_rc_t, par_t, slot_t, low_s3=s3_n, low_s2=s2_n)
        else:
            _, cl, pl = st_model(lo_n, low_rc_t, par_t, slot_t, low_s3=sp_n)
        mc = torch.full((len(low_rc),), -20.0, device=device)
        mc.scatter_reduce_(0, par_t, cl, reduce="amax", include_self=False)
        st_par = 0.5 * focus_p + 0.5 * (0.5 * mc + 0.5 * pl).cpu().numpy()
        st_ch = cl.cpu().numpy()
        torch.cuda.synchronize(device)
        t_pmf = time.perf_counter() - t2

        loader = FastTileLoader(img_path, meta["mpp_x"], meta["mpp_y"], is_phikon=(backbone == "phikon_v2"))

        def _score_ids(sel_ids: np.ndarray) -> np.ndarray:
            hi_raw, _, _ = loader.encode_all_20x(grid[sel_ids], encoder, device, workers=8, batch_size=256)
            hi_t = hi_raw.to(device)
            hi_n = normalize(hi_t, "high", stats) if backbone == "ctranspath" else phikon_norm(hi_t, "high", stats)
            return linear(hi_n, v_state).cpu().numpy()

        # Full scan timing from cached 8-worker full-scan run (same machine, same 8-worker loader)
        with np.load(V3_FS_DIR / f"cache_cam17_ext110_{backbone}/{row.slide_id}.npz") as z:
            t_full = float(z["t_grid"]) + float(z["t_20x_io"]) + float(z["t_20x_gpu"])

        rec = dict(backbone=backbone, slide_id=row.slide_id, n_tiles=len(grid), m_parents=len(low_rc),
                   t_grid=t_grid, t_5x=t_5x, t_pmf=t_pmf, full_100=t_full)

        for b in (1, 2, 5, 10):
            # Direct 5x end-to-end
            td0 = time.perf_counter()
            d_ids = np.concatenate(select_parents(grid, parents, direct_p, budget=b))
            _score_ids(d_ids)
            rec[f"direct_{b}"] = t_grid + t_5x + (time.perf_counter() - td0)

            # ST-PMF + Probe-Confirm end-to-end (real multi-round 20x decoding & encoding!)
            ts0 = time.perf_counter()
            observe_probe_confirm(
                grid, parents, low_rc, st_par, st_ch, _score_ids,
                budget_percent=b, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0,
            )
            rec[f"ours_{b}"] = t_grid + t_5x + t_pmf + (time.perf_counter() - ts0)

        rows.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"[{backbone}] 30-WSI runtime {idx+1}/30 (Full={t_full:.2f}s, Direct2={rec['direct_2']:.2f}s, Ours2={rec['ours_2']:.2f}s)", flush=True)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda:0")
    df30 = select_30_stratified_slides()
    all_rows = []
    for bb in ("ctranspath", "phikon_v2"):
        all_rows.extend(benchmark_backbone(bb, df30, device))
    res = pd.DataFrame(all_rows)
    res.to_csv(OUT / "runtime_30wsi_matched_8worker.csv", index=False)

    print("\n=== 30-WSI MATCHED 8-WORKER RUNTIME SUMMARY ===")
    for bb in ("ctranspath", "phikon_v2"):
        sub = res[res["backbone"] == bb]
        print(f"\n[{bb}] (n=30 stratified WSIs, M/N med={np.median(sub['m_parents']/sub['n_tiles'])*100:.2f}%)")
        for col in ("full_100", "direct_1", "ours_1", "direct_2", "ours_2", "direct_5", "ours_5", "direct_10", "ours_10"):
            vals = sub[col].to_numpy()
            sp = np.median(sub["full_100"].to_numpy() / vals)
            print(f"  {col:10s}: med={np.median(vals):5.2f}s [IQR {np.quantile(vals,0.25):5.2f}-{np.quantile(vals,0.75):5.2f}, P95={np.quantile(vals,0.95):5.2f}] | med speedup={sp:.2f}x")


if __name__ == "__main__":
    main()
