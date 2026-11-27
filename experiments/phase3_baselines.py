"""Phase 3A: Representative budgeted WSI selection baselines vs ST-PMF + Probe-then-Confirm.

Compares under identical 1%, 2%, 5%, 10% budgets and identical frozen 20x verifier:
  1. spatial_coverage  : Uniform Morton space-filling traversal
  2. direct_5x         : Coarse-to-fine 5x supervised screening
  3. focus_5x          : Lesion-level bag-ranking 5x screening
  4. entropy_5x        : Active-learning uncertainty (binary entropy of 5x probability)
  5. risk_entropy_5x   : 50/50 hybrid of 5x risk + 5x uncertainty
  6. diverse_5x        : EAGLE-style diverse coarse-to-fine (5x top-k with cap=4 spread, no ST-PMF)
  7. st_pmf_pc2 (Ours) : 4x4 Spatial-Token PMF + FP-Suppression + Probe-then-Confirm
"""

from __future__ import annotations

import argparse
import json
import os
import time
from io import BytesIO
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import openslide
import pandas as pd
import torch

from pmf.encoder import load_ctranspath, sha256_file
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import match_lesions, patient_bootstrap, peak_indices
from pmf.lesion_search import round_sizes
from pmf.phikon import EMBED_DIM, encode_phikon_with_spatial, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots, coverage_order
from pmf.wsi import build_tissue_grid
from .anchored_readout import setup
from .cam17_score import evaluation_components, truth_at_tile_centers
from .cam17plus_cohort import XMLS, freeze, xml_polygons
from .cam17plus_score import center_labels, rasterize
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phikon_external import LazyPhikonVerifier
from .phikon_extract import PhikonSlideReader
from .phikon_train_eval import OUT as PHIKON_DIR, load_slide as load_phikon_slide, norm as phikon_norm
from .replay_cam17plus_froc import weighted_sensitivity
from .spatial_pmf_external import (
    CONFIRM_THRESHOLD as CT_CONFIRM,
    LazyTileVerifier,
    encode_low_with_spatial,
    load_external_manifest,
)
from .spatial_pmf_fp_suppress import OUT as CT_FPSUP_DIR
from .spatial_pmf_train import OUT as CT_ST_DIR, compute_spatial_stats, load_slide_tensors
from .whole_grid_data import ENCODER, ROOT, manifest, normalize, statistics
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/phase3_baselines_v1"
BUDGETS = (1, 2, 5, 10)
NEW_BASELINES = ("spatial_coverage", "entropy_5x", "risk_entropy_5x", "diverse_5x")


def binary_entropy_from_logits(logits: np.ndarray) -> np.ndarray:
    p = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -30.0, 30.0)))
    p = np.clip(p, 1e-7, 1.0 - 1e-7)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def select_diverse_coarse(grid: np.ndarray, parents: np.ndarray, parent_scores: np.ndarray, budget: int, cap: int = 4) -> np.ndarray:
    """EAGLE-style diverse coarse-to-fine: spreads budget across top 5x parents (up to `cap` tiles/parent)."""
    order = coverage_order(grid)
    parents = np.asarray(parents, dtype=np.int64)
    n_tiles = len(grid)
    n_parents = len(parent_scores)
    total = n_tiles * budget // 100
    taken = np.zeros(n_tiles, dtype=bool)
    p_reads = np.zeros(n_parents, dtype=np.int32)

    parent_children: list[list[int]] = [[] for _ in range(n_parents)]
    for t in order:
        parent_children[int(parents[t])].append(int(t))
    p_order = np.argsort(-np.asarray(parent_scores, dtype=np.float64), kind="stable")

    chosen: list[int] = []
    for stage, size in enumerate(round_sizes(n_tiles, budget)):
        if size == 0:
            continue
        remaining = order[~taken[order]]
        explore = size if stage == 0 else size // 5
        exp_ids = remaining[:explore]
        taken[exp_ids] = True
        for t in exp_ids:
            p_reads[parents[t]] += 1
        chosen.extend(exp_ids.tolist())

        target_len = len(chosen) + (size - explore)
        while len(chosen) < target_len:
            added = False
            for p in p_order:
                if len(chosen) >= target_len:
                    break
                p_i = int(p)
                if p_reads[p_i] >= cap:
                    continue
                for t in parent_children[p_i]:
                    if not taken[t]:
                        taken[t] = True
                        p_reads[p_i] += 1
                        chosen.append(t)
                        added = True
                        break
            if not added:
                break
        if len(chosen) < target_len:
            for p in p_order:
                if len(chosen) >= target_len:
                    break
                for t in parent_children[int(p)]:
                    if len(chosen) >= target_len:
                        break
                    if not taken[t]:
                        taken[t] = True
                        p_reads[int(p)] += 1
                        chosen.append(t)
    ids = np.asarray(chosen, dtype=np.int64)
    if len(ids) != total or len(np.unique(ids)) != total:
        raise RuntimeError(f"Diverse coarse budget mismatch: {len(ids)} vs {total}")
    return ids


def select_baseline(pol: str, grid: np.ndarray, parents: np.ndarray, direct_p: np.ndarray, budget: int) -> np.ndarray:
    total = len(grid) * budget // 100
    if pol == "spatial_coverage":
        return coverage_order(grid)[:total].copy()
    if pol == "entropy_5x":
        ent = binary_entropy_from_logits(direct_p)
        return np.concatenate(select_parents(grid, parents, ent, budget=budget))
    if pol == "risk_entropy_5x":
        ent = binary_entropy_from_logits(direct_p)
        z_risk = (direct_p - direct_p.mean()) / (direct_p.std() + 1e-6)
        z_ent = (ent - ent.mean()) / (ent.std() + 1e-6)
        return np.concatenate(select_parents(grid, parents, 0.5 * z_risk + 0.5 * z_ent, budget=budget))
    if pol == "diverse_5x":
        return select_diverse_coarse(grid, parents, direct_p, budget=budget, cap=4)
    raise ValueError(f"Unknown baseline: {pol}")


@torch.inference_mode()
def run_dev():
    """Fast evaluation of all 7 policies on CAMELYON16 Dev 78 slides for both CTransPath & Phikon-v2."""
    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda:0")
    dev_df = development().reset_index(drop=True)
    fit_df = manifest("fit")
    all_rows = []

    for backbone in ("ctranspath", "phikon_v2"):
        if backbone == "ctranspath":
            stats = statistics(device)
            sp_stats = {k: torch.as_tensor(v, device=device) for k, v in compute_spatial_stats(fit_df).items()}
            rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
            verifier_state = rankers["verifier"]
            st_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
            st_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_context.pt", weights_only=True, map_location=device))
            st_model.eval()
            confirm_t = CT_CONFIRM
        else:
            with np.load(PHIKON_DIR / "stats.npz") as z:
                stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
            rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
            verifier_state = rankers["verifier"]
            st_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                       use_spatial_tokens=True, use_slide_context=False).to(device)
            st_model.load_state_dict(torch.load(PHIKON_DIR / "phikon_st_pmf.pt", weights_only=True, map_location=device))
            st_model.eval()
            confirm_t = float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

        cache = {}
        for row in dev_df.itertuples(index=False):
            if backbone == "ctranspath":
                d = load_slide_tensors(row, stats, sp_stats, verifier_state, device)
                direct_p = linear(d["low"], rankers["enriched_direct"]).cpu().numpy()
                focus_p = linear(d["low"], rankers["enriched_focus"]).cpu().numpy()
                _, child_l, parent_l = st_model(d["low"], d["low_rc"], d["parents"], d["slots"], low_s3=d["s3"], low_s2=d["s2"])
            else:
                d = load_phikon_slide(row, stats, verifier_state, device)
                direct_p = linear(d["low"], rankers["direct"]).cpu().numpy()
                focus_p = linear(d["low"], rankers["focus"]).cpu().numpy()
                _, child_l, parent_l = st_model(d["low"], d["low_rc"], d["parents"], d["slots"], low_s3=d["sp"])
            max_c = torch.full((len(d["low"]),), -20.0, device=device)
            max_c.scatter_reduce_(0, d["parents"], child_l, reduce="amax", include_self=False)
            st_par = 0.5 * focus_p + 0.5 * (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
            if row.stage == "negative":
                labels, eligible = np.zeros(len(d["grid_np"]), dtype=int), np.array([], dtype=int)
            else:
                labels, eligible = truth_at_tile_centers(row)
            cache[row.slide_id] = dict(
                grid=d["grid_np"], low_rc=d["low_rc_np"], parents=d["parents_np"],
                hs=d["teacher"].cpu().numpy(), direct_p=direct_p, focus_p=focus_p,
                st_par=st_par, st_child=child_l.cpu().numpy(), labels=labels, eligible=eligible,
            )

        policies = ("spatial_coverage", "entropy_5x", "risk_entropy_5x", "diverse_5x", "direct", "focus", "st_pmf_pc2")
        w = bootstrap_weights(dev_df)
        print(f"\n==================== DEV 78 BASELINES ({backbone.upper()}) ====================")
        for budget in BUDGETS:
            cases, reaches = {}, {}
            for row in dev_df.itertuples(index=False):
                c = cache[row.slide_id]
                grid, parents, low_rc, hs = c["grid"], c["parents"], c["low_rc"], c["hs"]
                for pol in policies:
                    if pol in NEW_BASELINES:
                        ids = select_baseline(pol, grid, parents, c["direct_p"], budget)
                        sc = hs[ids]
                    elif pol == "direct":
                        ids = np.concatenate(select_parents(grid, parents, c["direct_p"], budget=budget))
                        sc = hs[ids]
                    elif pol == "focus":
                        ids = np.concatenate(select_parents(grid, parents, c["focus_p"], budget=budget))
                        sc = hs[ids]
                    else:
                        ids, sc, _ = observe_probe_confirm(
                            grid, parents, low_rc, c["st_par"], c["st_child"],
                            lambda idx, s=hs: s[idx], budget_percent=budget,
                            probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                    peaks = peak_indices(grid, ids, sc)
                    cases[row.slide_id, pol] = match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"])
                    reaches[row.slide_id, pol] = (sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]), len(c["eligible"]))

            ours_recs = [cases[sid, "st_pmf_pc2"] for sid in dev_df.slide_id]
            ours_froc = weighted_sensitivity(ours_recs, w).mean(axis=1)
            print(f"  [Budget {budget:2d}%]")
            for pol in policies:
                recs = [cases[sid, pol] for sid in dev_df.slide_id]
                curve = weighted_sensitivity(recs, w)
                f = curve.mean(axis=1)
                diff = ours_froc - f
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                r = sum(reaches[sid, pol][0] for sid in dev_df.slide_id)
                sig = " **OURS>BASE SIG**" if (pol != "st_pmf_pc2" and lo > 0) else ""
                print(f"    {pol:18s}: FROC={f[0]:.4f} (1FP={curve[0,2]:.3f}) reach={r:2d}/30  ours-pol={diff[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}")
                all_rows.append(dict(backbone=backbone, split="dev78", budget=budget, policy=pol, froc=f[0], sens_1fp=curve[0,2], reach=r, lesions=30, ours_minus_pol=diff[0], lo95=lo, hi95=hi))

    pd.DataFrame(all_rows).to_csv(OUT / "dev78_baselines.csv", index=False)
    print(f"Saved {OUT / 'dev78_baselines.csv'}")


@torch.inference_mode()
def run_external_predict(backbone: str, device_str: str, shard: int, shards: int):
    """Run the 4 new baselines on 110 external CAMELYON17 raw WSIs (reusing Phikon-v2 or CTransPath)."""
    device = setup(42, device_str)
    pred_dir = OUT / f"ext_preds_{backbone}"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if backbone == "ctranspath":
        weights = ROOT / "weights/ctranspath/ctranspath.pth"
        if sha256_file(weights) != ENCODER:
            raise ValueError("Unexpected CTransPath weights")
        encoder = load_ctranspath(weights, device=device)
        stats = statistics(device)
        rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
        verifier_state = rankers["verifier"]
        direct_state = rankers["enriched_direct"]
    else:
        encoder = load_phikon_v2(device)
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
        verifier_state = rankers["verifier"]
        direct_state = rankers["direct"]

    df = load_external_manifest().sort_values("slide_id").reset_index(drop=True)
    subset = df.iloc[shard::shards]
    t0 = time.perf_counter()

    for idx_i, row in enumerate(subset.itertuples(index=False), 1):
        dest = pred_dir / f"{row.slide_id}.npz"
        if dest.exists():
            continue
        meta, arrays, _ = build_tissue_grid(row.image_path)
        grid, parents = arrays["high_grid_rc"], arrays["parent_indices"]

        if backbone == "ctranspath":
            reader = SlideReader(row.image_path, meta, arrays, encoder, device)
            lazy = LazyTileVerifier(reader, stats, verifier_state, device, len(grid))
            try:
                low_raw = reader.encode("low", np.arange(meta["low_tiles"]))
                low = normalize(low_raw, "low", stats)
                direct_p = linear(low, direct_state).cpu().numpy()
                out_arrays = dict(slide_id=row.slide_id, cohort=row.cohort, grid=grid, metadata=json.dumps(meta))
                for b in BUDGETS:
                    for pol in NEW_BASELINES:
                        ids = select_baseline(pol, grid, parents, direct_p, b)
                        lazy.reveal(ids)
                        out_arrays[f"b{b}_{pol}"] = ids.astype(np.int32)
            finally:
                reader.close()
        else:
            reader = PhikonSlideReader(row.image_path, meta, arrays["low_xy_level0"], arrays["high_xy_level0"])
            lazy = LazyPhikonVerifier(reader, encoder, stats, verifier_state, device, len(grid))
            try:
                lo_list = []
                for start in range(0, meta["low_tiles"], 128):
                    batch = np.arange(start, min(start + 128, meta["low_tiles"]))
                    pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
                    cls, _ = encode_phikon_with_spatial(encoder, pixels)
                    lo_list.append(cls)
                low = phikon_norm(torch.cat(lo_list), "low", stats)
                direct_p = linear(low, direct_state).cpu().numpy()
                out_arrays = dict(slide_id=row.slide_id, cohort=row.cohort, grid=grid, metadata=json.dumps(meta))
                for b in BUDGETS:
                    for pol in NEW_BASELINES:
                        ids = select_baseline(pol, grid, parents, direct_p, b)
                        lazy.reveal(ids)
                        out_arrays[f"b{b}_{pol}"] = ids.astype(np.int32)
            finally:
                reader.close()

        union = np.flatnonzero(lazy.seen).astype(np.int32)
        out_arrays["union"] = union
        out_arrays["scores"] = lazy.scores[union]
        buf = BytesIO()
        np.savez_compressed(buf, **out_arrays)
        freeze(dest, buf.getvalue())
        if idx_i % 5 == 0 or idx_i == len(subset):
            print(f"[{backbone} ext shard {shard}] {idx_i}/{len(subset)} ({row.slide_id}, {time.perf_counter()-t0:.1f}s)", flush=True)


def run_external_score(backbone: str):
    """Combine the 4 new baselines with existing external predictions (direct, focus, ST-PMF) on CAMELYON17 110 slides."""
    df = load_external_manifest().reset_index(drop=True)
    new_dir = OUT / f"ext_preds_{backbone}"
    prev_dir = ROOT / ("runs/experiments/spatial_pmf_external_v1/predictions" if backbone == "ctranspath" else "runs/experiments/phikon_external_v1/predictions")
    ours_key = "fpsup_no_context_pc2" if backbone == "ctranspath" else "phikon_st_pmf_pc2"
    all_pols = ("spatial_coverage", "entropy_5x", "risk_entropy_5x", "diverse_5x", "direct", "focus", ours_key)

    cases, reaches = {}, {}
    with ZipFile(XMLS) as xmls:
        for row in df.itertuples(index=False):
            with np.load(new_dir / f"{row.slide_id}.npz", allow_pickle=False) as zn, \
                 np.load(prev_dir / f"{row.slide_id}.npz", allow_pickle=False) as zp:
                grid = zp["grid"]
                meta = json.loads(zp["metadata"].item())
                mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
                dims = (meta["width"], meta["height"])
                xy = np.floor(grid[:, ::-1].astype(np.float64) * 128.0 / mpp) + 64.0 / mpp
                if row.stage == "negative":
                    labels, eligible = np.zeros(len(grid), dtype=np.int32), np.array([], dtype=np.int32)
                elif row.xml_member:
                    truth = rasterize(xml_polygons(xmls.read(row.xml_member)), dims, mpp)
                    components, eligible = evaluation_components(truth, 8.0, 8.0)
                    labels = center_labels(components, xy, mpp)
                else:
                    with openslide.OpenSlide(row.mask_path) as mask_s:
                        level = mask_s.get_best_level_for_downsample(8.0 / np.sqrt(mpp.prod()))
                        ds = mask_s.level_downsamples[level]
                        size = tuple(np.ceil(np.array(dims) / ds).astype(int))
                        native = np.asarray(mask_s.read_region((0, 0), level, size))[:, :, 0] == 2
                    components, eligible = evaluation_components(native, *(mpp[::-1] * ds))
                    x_idx = np.floor(xy[:, 0] / ds).astype(np.int64)
                    y_idx = np.floor(xy[:, 1] / ds).astype(np.int64)
                    labels = np.zeros(len(grid), dtype=np.int32)
                    valid = (x_idx >= 0) & (y_idx >= 0) & (x_idx < components.shape[1]) & (y_idx < components.shape[0])
                    labels[valid] = components[y_idx[valid], x_idx[valid]]

                for b in BUDGETS:
                    for pol in all_pols:
                        z = zn if pol in NEW_BASELINES else zp
                        ids = z[f"b{b}_{pol}"]
                        pos = np.searchsorted(z["union"], ids)
                        np.testing.assert_array_equal(z["union"][pos], ids)
                        sc = z["scores"][pos]
                        peaks = peak_indices(grid, ids, sc)
                        cases[row.slide_id, b, pol] = match_lesions(sc[peaks], labels[ids[peaks]], eligible)
                        reaches[row.slide_id, b, pol] = (sum(int(np.any(labels[ids] == f)) for f in eligible), len(eligible))

    rows = []
    draws = patient_bootstrap(df.challenge_group.to_numpy(), np.zeros(len(df), dtype=int), repetitions=10000, seed=20261124)
    w = np.vstack([np.ones(len(df), dtype=np.float32), draws])
    print(f"\n==================== CAMELYON17 ALL-110 SOTA BASELINES ({backbone.upper()}) ====================")
    for b in BUDGETS:
        ours_recs = [cases[sid, b, ours_key] for sid in df.slide_id]
        ours_froc = weighted_sensitivity(ours_recs, w).mean(axis=1)
        print(f"  [Budget {b:2d}%]")
        for pol in all_pols:
            recs = [cases[sid, b, pol] for sid in df.slide_id]
            curve = weighted_sensitivity(recs, w)
            f = curve.mean(axis=1)
            diff = ours_froc - f
            lo, hi = np.quantile(diff[1:], [0.025, 0.975])
            r = sum(reaches[sid, b, pol][0] for sid in df.slide_id)
            sig = " **OURS>BASE SIG**" if (pol != ours_key and lo > 0) else ""
            disp = "st_pmf_pc2 (Ours)" if pol == ours_key else pol
            print(f"    {disp:18s}: FROC={f[0]:.4f} (1FP={curve[0,2]:.3f}) reach={r:3d}/131  ours-pol={diff[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}")
            rows.append(dict(backbone=backbone, cohort="cam17_all110", budget=b, policy=disp, froc=f[0], sens_1fp=curve[0,2], reach=r, lesions=131, ours_minus_pol=diff[0], lo95=lo, hi95=hi))

    out_csv = OUT / f"ext110_baselines_{backbone}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dev")
    ep = sub.add_parser("ext-predict")
    ep.add_argument("--backbone", choices=("ctranspath", "phikon_v2"), required=True)
    ep.add_argument("--device", default="cuda:0")
    ep.add_argument("--shard", type=int, default=0)
    ep.add_argument("--shards", type=int, default=4)
    es = sub.add_parser("ext-score")
    es.add_argument("--backbone", choices=("ctranspath", "phikon_v2"), required=True)
    args = parser.parse_args()
    if args.cmd == "dev":
        run_dev()
    elif args.cmd == "ext-predict":
        run_external_predict(args.backbone, args.device, args.shard, args.shards)
    else:
        run_external_score(args.backbone)


if __name__ == "__main__":
    main()
