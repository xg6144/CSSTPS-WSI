"""BSPC Revision Experiment 2:
1. Actual measured end-to-end 8-worker H100 runtime for single-pass ST-PMF + Static cap=2
   at 1%, 2%, 5%, 10% budgets across the EXACT same 30 tissue-stratified CAMELYON17 WSIs
   used in Table 7 (eliminating the previous estimate from Direct 5x).
2. Actual measured end-to-end CPU workstation runtime (no GPU, 16-thread CPU + 8-worker OpenSlide)
   across 10 tissue-stratified WSIs for CTransPath (Full Scan 100% vs. Static cap=2 1%/2% vs.
   Probe-Confirm 1%/2%), directly validating wall-clock speedups on non-GPU hardware.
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

from pmf.encoder import load_ctranspath
from pmf.phikon import EMBED_DIM, encode_phikon_with_spatial, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots
from pmf.wsi import build_tissue_grid
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phikon_extract import PhikonSlideReader
from .phikon_train_eval import OUT as PHIKON_DIR, norm as phikon_norm
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, encode_low_with_spatial
from .spatial_pmf_fp_suppress import OUT as CT_FPSUP_DIR
from .spatial_pmf_train import OUT as CT_ST_DIR
from .tmi_v3_fullscan_ext_test import FastTileLoader, OUT as V3_FS_DIR
from .tmi_v4_master_audit import OUT as V4_OUT
from .tmi_v4_runtime_30wsi import select_30_stratified_slides
from .whole_grid_data import ROOT, normalize, statistics
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/bspc_rev1"


def select_static_cap2_ids(grid: np.ndarray, parents: np.ndarray, low_rc: np.ndarray,
                           st_par: np.ndarray, st_ch: np.ndarray, budget: int) -> np.ndarray:
    """Compute exact single-pass Static cap=2 tile indices in memory (zero 20x verifier calls needed)."""
    dummy_scorer = lambda ix: np.full(len(ix), -1e9, dtype=np.float32)
    return observe_probe_confirm(
        grid, parents, low_rc, st_par, st_ch, dummy_scorer,
        budget_percent=budget, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0,
    )[0]


@torch.inference_mode()
def benchmark_static_cap2_h100(backbone: str, df30: pd.DataFrame, device: torch.device) -> pd.DataFrame:
    prev = pd.read_csv(V4_OUT / "runtime_30wsi_matched_8worker.csv")
    prev = prev[prev.backbone == backbone].set_index("slide_id")

    if backbone == "ctranspath":
        encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=device)
        stats = statistics(device)
        with np.load(CT_ST_DIR / "spatial_stats.npz") as z:
            sp_stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
        v_state, focus_state = rankers["verifier"], rankers["enriched_focus"]
        st_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_context.pt", weights_only=True, map_location=device))
        st_model.eval()
    else:
        encoder = load_phikon_v2(device)
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
        v_state, focus_state = rankers["verifier"], rankers["focus"]
        st_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(PHIKON_DIR / "phikon_st_pmf.pt", weights_only=True, map_location=device))
        st_model.eval()

    rows = []
    for idx, row in enumerate(df30.itertuples(index=False)):
        img_path = row.image_path
        t0 = time.perf_counter()
        meta, arrays, _ = build_tissue_grid(img_path)
        grid, low_rc, parents = arrays["high_grid_rc"], arrays["low_grid_rc"], arrays["parent_indices"]
        slots = child_slots(grid)
        t_grid = time.perf_counter() - t0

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

        t2 = time.perf_counter()
        low_rc_t = torch.as_tensor(low_rc, dtype=torch.long, device=device)
        par_t = torch.as_tensor(parents, dtype=torch.long, device=device)
        slot_t = torch.as_tensor(slots, dtype=torch.long, device=device)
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

        p_row = prev.loc[row.slide_id]
        rec = dict(
            backbone=backbone, slide_id=row.slide_id, n_tiles=len(grid), m_parents=len(low_rc),
            full_100=float(p_row["full_100"]),
            direct_1=float(p_row["direct_1"]), direct_2=float(p_row["direct_2"]),
            direct_5=float(p_row["direct_5"]), direct_10=float(p_row["direct_10"]),
            pc_1=float(p_row["ours_1"]), pc_2=float(p_row["ours_2"]),
            pc_5=float(p_row["ours_5"]), pc_10=float(p_row["ours_10"]),
        )
        for b in (1, 2, 5, 10):
            ts0 = time.perf_counter()
            cap2_ids = select_static_cap2_ids(grid, parents, low_rc, st_par, st_ch, b)
            _score_ids(cap2_ids)
            rec[f"cap2_{b}"] = t_grid + t_5x + t_pmf + (time.perf_counter() - ts0)
        rows.append(rec)
        if (idx + 1) % 10 == 0:
            print(f"[H100 Static cap=2 {backbone}] {idx+1}/30 (Full={rec['full_100']:.2f}s, Cap2_2%={rec['cap2_2']:.2f}s, Cap2_10%={rec['cap2_10']:.2f}s)", flush=True)
    return pd.DataFrame(rows)


def encode_cpu_20x(loader: FastTileLoader, grid_rc: np.ndarray, encoder, batch_size: int = 64, workers: int = 8) -> torch.Tensor:
    chunks = [grid_rc[i : i + batch_size] for i in range(0, len(grid_rc), batch_size)]
    feats = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(loader._read_chunk, ch) for ch in chunks]
        for fut in futs:
            xb = fut.result()
            with torch.inference_mode():
                fb = encoder(xb).float()
            feats.append(fb)
    return torch.cat(feats, dim=0)


@torch.inference_mode()
def benchmark_cpu_workstation(df30: pd.DataFrame, n_slides: int = 10, cpu_threads: int = 16) -> pd.DataFrame:
    """Measure true end-to-end CPU workstation runtime (no GPU) on 10 tissue-stratified WSIs for CTransPath."""
    torch.set_num_threads(cpu_threads)
    dev = torch.device("cpu")
    encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=dev)
    stats = statistics(dev)
    with np.load(CT_ST_DIR / "spatial_stats.npz") as z:
        sp_stats = {k: torch.as_tensor(z[k], device=dev) for k in z.files}
    rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=dev)
    v_state, focus_state = rankers["verifier"], rankers["enriched_focus"]
    st_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(dev)
    st_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_context.pt", weights_only=True, map_location=dev))
    st_model.eval()

    # Pick 10 evenly spaced slides across the 30-slide tissue-area distribution
    idx10 = np.linspace(0, len(df30) - 1, n_slides).round().astype(int)
    df10 = df30.iloc[idx10].reset_index(drop=True)

    rows = []
    for i, row in enumerate(df10.itertuples(index=False)):
        img_path = row.image_path
        t0 = time.perf_counter()
        meta, arrays, _ = build_tissue_grid(img_path)
        grid, low_rc, parents = arrays["high_grid_rc"], arrays["low_grid_rc"], arrays["parent_indices"]
        slots = child_slots(grid)
        t_grid = time.perf_counter() - t0

        # 5x pass on CPU
        t1 = time.perf_counter()
        reader = SlideReader(img_path, meta, arrays, encoder, dev)
        try:
            lo_raw, s2_raw, s3_raw = encode_low_with_spatial(reader, meta["low_tiles"], encoder, dev)
        finally:
            reader.close()
        lo_n = normalize(lo_raw, "low", stats)
        s2_n = ((s2_raw.float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).float()
        s3_n = ((s3_raw.float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).float()
        t_5x = time.perf_counter() - t1

        # ST-PMF MLP on CPU
        t2 = time.perf_counter()
        low_rc_t = torch.as_tensor(low_rc, dtype=torch.long)
        par_t = torch.as_tensor(parents, dtype=torch.long)
        slot_t = torch.as_tensor(slots, dtype=torch.long)
        focus_p = linear(lo_n.float(), focus_state).numpy()
        _, cl, pl = st_model(lo_n.float(), low_rc_t, par_t, slot_t, low_s3=s3_n, low_s2=s2_n)
        mc = torch.full((len(low_rc),), -20.0)
        mc.scatter_reduce_(0, par_t, cl, reduce="amax", include_self=False)
        st_par = 0.5 * focus_p + 0.5 * (0.5 * mc + 0.5 * pl).numpy()
        st_ch = cl.numpy()
        t_pmf = time.perf_counter() - t2

        loader = FastTileLoader(img_path, meta["mpp_x"], meta["mpp_y"], is_phikon=False)

        def _score_cpu(sel_ids: np.ndarray) -> np.ndarray:
            hi_raw = encode_cpu_20x(loader, grid[sel_ids], encoder, batch_size=64, workers=8)
            hi_n = normalize(hi_raw, "high", stats).float()
            return linear(hi_n, v_state).numpy()

        # 1. Full 100% 20x scan on CPU (actual full-slide measurement!)
        tf0 = time.perf_counter()
        _score_cpu(np.arange(len(grid), dtype=np.int64))
        t_full = t_grid + (time.perf_counter() - tf0)

        # 2. Static cap=2 at 1% and 2% on CPU
        rec = dict(backbone="ctranspath", slide_id=row.slide_id, n_tiles=len(grid), m_parents=len(low_rc),
                   cpu_threads=cpu_threads, t_grid=t_grid, t_5x=t_5x, t_pmf=t_pmf, full_100=t_full)
        for b in (1, 2):
            tc0 = time.perf_counter()
            cap2_ids = select_static_cap2_ids(grid, parents, low_rc, st_par, st_ch, b)
            _score_cpu(cap2_ids)
            rec[f"cap2_{b}"] = t_grid + t_5x + t_pmf + (time.perf_counter() - tc0)

            tp0 = time.perf_counter()
            observe_probe_confirm(
                grid, parents, low_rc, st_par, st_ch, _score_cpu,
                budget_percent=b, probe_cap=2, confirm_threshold=CT_CONFIRM, deepen_fraction=0.4, neighbor_bonus=4.0,
            )
            rec[f"pc_{b}"] = t_grid + t_5x + t_pmf + (time.perf_counter() - tp0)

        rows.append(rec)
        print(f"[CPU-16t CTransPath] {i+1}/{n_slides} {row.slide_id} (N={len(grid)}): Full={t_full:.1f}s | Cap2 1%={rec['cap2_1']:.1f}s ({t_full/rec['cap2_1']:.2f}x) | Cap2 2%={rec['cap2_2']:.1f}s ({t_full/rec['cap2_2']:.2f}x) | PC 2%={rec['pc_2']:.1f}s ({t_full/rec['pc_2']:.2f}x)", flush=True)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df30 = select_30_stratified_slides()

    # Part A: H100 Static cap=2 measured on 30 WSIs (both backbones)
    h100_dfs = []
    for bb in ("ctranspath", "phikon_v2"):
        h100_dfs.append(benchmark_static_cap2_h100(bb, df30, torch.device("cuda:0")))
    h100_df = pd.concat(h100_dfs, ignore_index=True)
    h100_df.to_csv(OUT / "runtime_30wsi_h100_with_cap2.csv", index=False)

    print("\n=== H100 30-WSI MEASURED SUMMARY (Median s [IQR], Median per-slide speedup) ===")
    for bb, g in h100_df.groupby("backbone"):
        print(f"\nBackbone: {bb} (Full median={g.full_100.median():.2f}s [{g.full_100.quantile(0.25):.2f}-{g.full_100.quantile(0.75):.2f}])")
        for col in ("direct_1", "cap2_1", "pc_1", "direct_2", "cap2_2", "pc_2", "direct_5", "cap2_5", "pc_5", "direct_10", "cap2_10", "pc_10"):
            med = g[col].median()
            sp_med = (g["full_100"] / g[col]).median()
            sp_ratio = g["full_100"].median() / med
            print(f"  {col:10s}: {med:6.2f}s | med_speedup={sp_med:.2f}x | ratio_of_meds={sp_ratio:.2f}x")

    # Part B: 16-thread CPU workstation benchmark on 10 stratified WSIs (CTransPath)
    cpu_df = benchmark_cpu_workstation(df30, n_slides=10, cpu_threads=16)
    cpu_df.to_csv(OUT / "runtime_10wsi_cpu16_ctranspath.csv", index=False)
    print("\n=== CPU-16t 10-WSI MEASURED SUMMARY (CTransPath) ===")
    print(f"Full 100%: median={cpu_df.full_100.median():.1f}s [{cpu_df.full_100.quantile(0.25):.1f}-{cpu_df.full_100.quantile(0.75):.1f}]")
    for col in ("cap2_1", "pc_1", "cap2_2", "pc_2"):
        med = cpu_df[col].median()
        sp_med = (cpu_df["full_100"] / cpu_df[col]).median()
        print(f"  {col:8s}: {med:6.1f}s | med_speedup={sp_med:.2f}x | ratio_of_meds={cpu_df.full_100.median()/med:.2f}x")


if __name__ == "__main__":
    main()
