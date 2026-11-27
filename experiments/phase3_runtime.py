"""Phase 3B: End-to-end raw-WSI wall-clock runtime benchmark on H100 PCIe for CTransPath and Phikon-v2.

Uses the exact 4 hash-selected CAMELYON16 timing slides from whole_grid_field_v1/design.json,
measuring full slide-open -> tissue-grid -> 5x encode -> policy -> 20x encode -> verifier -> peak NMS -> persist.
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from pmf.encoder import load_ctranspath, sha256_file
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import peak_indices
from pmf.phikon import EMBED_DIM, encode_phikon_cls, encode_phikon_with_spatial, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots
from pmf.wsi import build_tissue_grid
from .anchored_readout import setup
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phikon_external import LazyPhikonVerifier
from .phikon_extract import PhikonSlideReader
from .phikon_train_eval import OUT as PHIKON_DIR, norm as phikon_norm
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, LazyTileVerifier, encode_low_with_spatial
from .spatial_pmf_fp_suppress import OUT as CT_FPSUP_DIR
from .spatial_pmf_train import OUT as CT_ST_DIR
from .whole_grid_data import ENCODER, OUTPUT as WG_OUT, ROOT, manifest, normalize, statistics
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/phase3_runtime_v1"
MODES = ("st_pmf_1pct", "st_pmf_2pct", "st_pmf_5pct", "st_pmf_10pct", "direct_10pct", "full_100pct")


@torch.inference_mode()
def benchmark_backbone(backbone: str, device: torch.device, timing_slides: list[tuple[str, str]]) -> list[dict]:
    if backbone == "ctranspath":
        weights = ROOT / "weights/ctranspath/ctranspath.pth"
        if sha256_file(weights) != ENCODER:
            raise ValueError("Unexpected CTransPath weights")
        encoder = load_ctranspath(weights, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            encoder(torch.zeros(8, 3, 224, 224, device=device))
        stats = statistics(device)
        with np.load(CT_ST_DIR / "spatial_stats.npz") as z:
            sp_stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
        verifier_state = rankers["verifier"]
        direct_state = rankers["enriched_direct"]
        focus_state = rankers["enriched_focus"]
        st_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_context.pt", weights_only=True, map_location=device))
        st_model.eval()
        confirm_t = CT_CONFIRM
    else:
        encoder = load_phikon_v2(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            encoder(pixel_values=torch.zeros(8, 3, 224, 224, device=device))
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
        verifier_state = rankers["verifier"]
        direct_state = rankers["direct"]
        focus_state = rankers["focus"]
        st_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(PHIKON_DIR / "phikon_st_pmf.pt", weights_only=True, map_location=device))
        st_model.eval()
        confirm_t = float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

    rng = np.random.default_rng(20261124)
    records = []
    for sid, path in timing_slides:
        for order_idx, mode in enumerate(rng.permutation(MODES), 1):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            meta, arrays, _ = build_tissue_grid(path)
            grid, parents, low_rc = arrays["high_grid_rc"], arrays["parent_indices"], arrays["low_grid_rc"]

            if backbone == "ctranspath":
                reader = SlideReader(path, meta, arrays, encoder, device)
                try:
                    if mode == "full_100pct":
                        ids = np.arange(len(grid), dtype=np.int64)
                        feats = normalize(reader.encode("high", ids), "high", stats)
                        sc = linear(feats, verifier_state).cpu().numpy()
                    elif mode == "direct_10pct":
                        low = normalize(reader.encode("low", np.arange(meta["low_tiles"])), "low", stats)
                        direct_p = linear(low, direct_state).cpu().numpy()
                        ids = np.concatenate(select_parents(grid, parents, direct_p, budget=10))
                        feats = normalize(reader.encode("high", ids), "high", stats)
                        sc = linear(feats, verifier_state).cpu().numpy()
                    else:
                        b = int(mode.split("_")[2].replace("pct", ""))
                        low_raw, s2_raw, s3_raw = encode_low_with_spatial(reader, meta["low_tiles"], encoder, device)
                        low = normalize(low_raw, "low", stats)
                        s2 = ((s2_raw.float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).half()
                        s3 = ((s3_raw.float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).half()
                        focus_p = linear(low, focus_state).cpu().numpy()
                        slots_t = torch.as_tensor(child_slots(grid), device=device, dtype=torch.long)
                        parents_t = torch.as_tensor(parents, device=device, dtype=torch.long)
                        low_rc_t = torch.as_tensor(low_rc, device=device, dtype=torch.long)
                        _, child_l, parent_l = st_model(low, low_rc_t, parents_t, slots_t, low_s3=s3, low_s2=s2)
                        max_c = torch.full((len(low),), -20.0, device=device)
                        max_c.scatter_reduce_(0, parents_t, child_l, reduce="amax", include_self=False)
                        p_score = 0.5 * focus_p + 0.5 * (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
                        lazy = LazyTileVerifier(reader, stats, verifier_state, device, len(grid))
                        ids, sc, _ = observe_probe_confirm(
                            grid, parents, low_rc, p_score, child_l.cpu().numpy(), lazy.reveal,
                            budget_percent=b, probe_cap=2, confirm_threshold=confirm_t,
                            deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                finally:
                    reader.close()
            else:
                reader = PhikonSlideReader(path, meta, arrays["low_xy_level0"], arrays["high_xy_level0"])
                try:
                    if mode == "full_100pct":
                        ids = np.arange(len(grid), dtype=np.int64)
                        outs = []
                        for start in range(0, len(ids), 128):
                            batch = ids[start:start + 128]
                            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), batch))).to(device)
                            feats = phikon_norm(encode_phikon_cls(encoder, pixels), "high", stats)
                            outs.append(linear(feats, verifier_state).cpu().numpy())
                        sc = np.concatenate(outs)
                    elif mode == "direct_10pct":
                        lo_list = []
                        for start in range(0, meta["low_tiles"], 128):
                            batch = np.arange(start, min(start + 128, meta["low_tiles"]))
                            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
                            lo_list.append(encode_phikon_cls(encoder, pixels))
                        low = phikon_norm(torch.cat(lo_list), "low", stats)
                        direct_p = linear(low, direct_state).cpu().numpy()
                        ids = np.concatenate(select_parents(grid, parents, direct_p, budget=10))
                        outs = []
                        for start in range(0, len(ids), 128):
                            batch = ids[start:start + 128]
                            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), batch))).to(device)
                            feats = phikon_norm(encode_phikon_cls(encoder, pixels), "high", stats)
                            outs.append(linear(feats, verifier_state).cpu().numpy())
                        sc = np.concatenate(outs)
                    else:
                        b = int(mode.split("_")[2].replace("pct", ""))
                        lo_list, sp_list = [], []
                        for start in range(0, meta["low_tiles"], 128):
                            batch = np.arange(start, min(start + 128, meta["low_tiles"]))
                            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
                            cls, sp = encode_phikon_with_spatial(encoder, pixels)
                            lo_list.append(cls)
                            sp_list.append(sp)
                        low = phikon_norm(torch.cat(lo_list), "low", stats)
                        sp = phikon_norm(torch.cat(sp_list), "sp", stats)
                        focus_p = linear(low, focus_state).cpu().numpy()
                        slots_t = torch.as_tensor(child_slots(grid), device=device, dtype=torch.long)
                        parents_t = torch.as_tensor(parents, device=device, dtype=torch.long)
                        low_rc_t = torch.as_tensor(low_rc, device=device, dtype=torch.long)
                        _, child_l, parent_l = st_model(low, low_rc_t, parents_t, slots_t, low_s3=sp)
                        max_c = torch.full((len(low),), -20.0, device=device)
                        max_c.scatter_reduce_(0, parents_t, child_l, reduce="amax", include_self=False)
                        p_score = 0.5 * focus_p + 0.5 * (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
                        lazy = LazyPhikonVerifier(reader, encoder, stats, verifier_state, device, len(grid))
                        ids, sc, _ = observe_probe_confirm(
                            grid, parents, low_rc, p_score, child_l.cpu().numpy(), lazy.reveal,
                            budget_percent=b, probe_cap=2, confirm_threshold=confirm_t,
                            deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                finally:
                    reader.close()

            peaks = peak_indices(grid, ids, sc)
            (OUT / f"tmp_{backbone}_{sid}_{mode}.json").write_text(json.dumps({
                "slide_id": sid, "mode": mode, "n_high_reads": int(len(ids)),
                "n_peaks": int(len(peaks)), "top_score": float(sc[peaks[0]]) if len(peaks) else None,
            }))
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - t0
            records.append(dict(
                backbone=backbone, slide_id=sid, mode=mode, order=order_idx,
                candidates=int(len(grid)), low_tiles=int(meta["low_tiles"]),
                high_reads=int(len(ids)), seconds=elapsed,
            ))
            print(f"  [{backbone}] {sid} {mode:14s}: {elapsed:6.2f}s (low={meta['low_tiles']}, high={len(ids)})", flush=True)
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda:0")
    chosen = json.loads((WG_OUT / "design.json").read_text())["timing"]
    paths = manifest("dev54").set_index("slide_id").image_path.to_dict()
    timing_slides = [(sid, paths[sid]) for sid in chosen]

    all_recs = []
    for bb in ("ctranspath", "phikon_v2"):
        print(f"\n=== Benchmarking {bb} on {len(timing_slides)} raw WSIs (H100 PCIe) ===", flush=True)
        all_recs.extend(benchmark_backbone(bb, device, timing_slides))

    df = pd.DataFrame(all_recs)
    df.to_csv(OUT / "runtime_per_slide.csv", index=False)

    summary = []
    for bb, g in df.groupby("backbone"):
        full_times = g[g["mode"] == "full_100pct"].set_index("slide_id")["seconds"]
        print(f"\n=== Summary ({bb}) ===")
        for mode in MODES:
            sub = g[g["mode"] == mode].set_index("slide_id")
            med_s = float(sub["seconds"].median())
            mean_s = float(sub["seconds"].mean())
            med_speedup = float((full_times / sub["seconds"]).median())
            print(f"  {mode:14s}: median={med_s:6.2f}s  mean={mean_s:6.2f}s  median_speedup={med_speedup:5.2f}x")
            summary.append(dict(backbone=bb, mode=mode, median_sec=med_s, mean_sec=mean_s, median_speedup=med_speedup))
    pd.DataFrame(summary).to_csv(OUT / "runtime_summary.csv", index=False)


if __name__ == "__main__":
    main()
