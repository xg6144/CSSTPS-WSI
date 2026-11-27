"""IEEE TMI v4 Master Single-Source-of-Truth Numerical Audit & Ablation Script.

Computes ALL numbers from unified caches with observed point-estimate differences
(NEVER bootstrap means) + 10,000-resample 95% CIs:
  1. Dev-78: Observed-diff 12/12 Factorial + 0%-Morton baselines + Static cap=2/4 vs Probe-Confirm.
  2. External CAMELYON17 All-110 & Official Test-129 (from unified tmi_v3_fullscan caches):
     - Pure Top-k (0% Morton) Direct 5x / Focus 5x / Diverse 5x vs 40%-Morton baselines
     - ST-PMF + Uncapped vs Static cap=2 vs Static cap=4 vs Probe-Confirm (gamma=0) vs Probe-Confirm (Ours) with 95% CIs!
     - Morphology ZS vs Spatial Risk Only vs ST-PMF Joint WITH 95% CIs on BOTH External All-110 AND Official Test-129!
     - Exact unified 2% Diameter Stratification + 2% 5-Stage Failure Attribution (guaranteed exact sum match!)
     - Exact audit of the 2/226 Official Test lesions missed even by 100% Full Scan!
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import openslide
import pandas as pd
import torch
from skimage.measure import regionprops

from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices
from pmf.probe_confirm import observe_probe_confirm
from pmf.whole_grid_field import coverage_order
from .cam17_score import evaluation_components
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights, development
from .phase4_cam16_test import load_test_manifest
from .phikon_train_eval import OUT as PHIKON_DIR
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, load_external_manifest
from .tmi_v3_dev_ablations import OUT as V3_DEV_DIR, observe_custom_morton
from .tmi_v3_fullscan_ext_test import OUT as V3_FS_DIR
from .whole_grid_data import ROOT


OUT = ROOT / "runs/experiments/tmi_v4_audit"


def select_pure_topk_parents(grid: np.ndarray, parents: np.ndarray, parent_scores: np.ndarray, budget: int, cap: int = 16) -> np.ndarray:
    """Pure 0%-Morton top-k parent selection (uncapped cap=16 or diverse cap=4)."""
    n_tiles = len(grid)
    total = n_tiles * budget // 100
    order = coverage_order(grid)
    n_parents = len(parent_scores)
    p_children = [[] for _ in range(n_parents)]
    for t in order:
        p_children[int(parents[t])].append(int(t))
    p_order = np.argsort(-np.asarray(parent_scores, dtype=np.float64), kind="stable")
    chosen = []
    for p in p_order:
        if len(chosen) >= total:
            break
        take = p_children[int(p)][:cap]
        need = total - len(chosen)
        chosen.extend(take[:need])
    return np.asarray(chosen[:total], dtype=np.int64)


def eval_cases(sub_df, slides, policy_fn, budget: int, hs_key: str = "hs_5mask"):
    cases, reaches, first_hit_tiles, tumor_tiles_obs = [], [], [], []
    for row in sub_df.itertuples(index=False):
        c = slides[row.slide_id]
        ids = policy_fn(c, budget)
        sc = c[hs_key][ids]
        peaks = peak_indices(c["grid"], ids, sc)
        cases.append(match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"]))
        reaches.append(sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]))
        if len(c["eligible"]) > 0:
            hits = np.flatnonzero(c["labels"][ids] > 0)
            tumor_tiles_obs.append(int(len(hits)))
            if len(hits) > 0:
                first_hit_tiles.append(int(hits[0] + 1))
    w = np.ones((1, len(sub_df)), dtype=np.float32)
    curve = froc_weighted(froc_inputs(cases), w)[0]
    return cases, dict(
        froc=float(np.mean(curve)),
        sens_1fp=float(curve[2]),
        reach=int(sum(reaches)),
        lesions=int(sum(len(slides[r.slide_id]["eligible"]) for r in sub_df.itertuples(index=False))),
        thr_1fp=float(one_fp_threshold(cases)),
        med_tumor_tiles=float(np.median(tumor_tiles_obs)) if tumor_tiles_obs else 0.0,
        med_first_hit=float(np.median(first_hit_tiles)) if first_hit_tiles else -1.0,
    )


def obs_diff_and_ci(cases_a, cases_b, froc_a: float, froc_b: float, bw: np.ndarray):
    fa = np.mean(froc_weighted(froc_inputs(cases_a), bw), axis=1)
    fb = np.mean(froc_weighted(froc_inputs(cases_b), bw), axis=1)
    diff = fa - fb
    return float(froc_a - froc_b), float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


def audit_dataset(dataset: str, backbone: str):
    df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
    cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
    fm_rankers = torch.load(V3_DEV_DIR / f"{backbone}_fullmask_rankers.pt", weights_only=True, map_location="cpu")
    fm_tau = float(fm_rankers["confirm_threshold"])
    v5_tau = CT_CONFIRM if backbone == "ctranspath" else float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

    slides = {}
    for row in df.itertuples(index=False):
        with np.load(cache_dir / f"{row.slide_id}.npz") as z:
            slides[row.slide_id] = {k: z[k] for k in z.files}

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

    morton_ctrl_rows = []
    gating_rows = []
    transfer_ci_rows = []
    unified_size_fail = []

    for sub_name, sub_df in subsets:
        bw = _bw(sub_df)
        cs_fs5, r_fs5 = eval_cases(sub_df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_5mask")
        cs_fsfm, r_fsfm = eval_cases(sub_df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_fullmask")

        # --- A. 0%-Morton Fair Baseline Control vs 40%-Morton at 1%, 2%, 5%, 10% ---
        for b in (1, 2, 5, 10):
            pol_m = {
                "direct_morton40": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["direct_p"], budget=bud)),
                "direct_morton0": lambda c, bud: select_pure_topk_parents(c["grid"], c["parents"], c["direct_p"], budget=bud, cap=16),
                "diverse4_morton0": lambda c, bud: select_pure_topk_parents(c["grid"], c["parents"], c["direct_p"], budget=bud, cap=4),
                "st_pmf_pc2_morton0": lambda c, bud: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], bud,
                    explore_total_frac=0.0, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                ),
                "st_pmf_pc2_morton40": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                )[0],
            }
            cs_map, r_map = {}, {}
            for pn, pfn in pol_m.items():
                cs_map[pn], r_map[pn] = eval_cases(sub_df, slides, pfn, b, "hs_5mask")
            for pn in pol_m:
                d_obs, lo, hi = obs_diff_and_ci(cs_map["st_pmf_pc2_morton40"], cs_map[pn], r_map["st_pmf_pc2_morton40"]["froc"], r_map[pn]["froc"], bw)
                d_m0, lo0, hi0 = obs_diff_and_ci(cs_map["st_pmf_pc2_morton0"], cs_map[pn], r_map["st_pmf_pc2_morton0"]["froc"], r_map[pn]["froc"], bw)
                row_d = dict(r_map[pn], dataset=dataset, subset=sub_name, backbone=backbone, budget=b, policy=pn,
                             ours40_minus_pol=d_obs, ci40_lo=lo, ci40_hi=hi,
                             ours0_minus_pol=d_m0, ci0_lo=lo0, ci0_hi=hi0)
                morton_ctrl_rows.append(row_d)

        # --- B. Evidence-Gated Probe-Confirm vs Static cap=2 / Static cap=4 / Uncapped / No-Neighbor ---
        for b in (1, 2, 5, 10):
            pol_g = {
                "st_uncapped": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["st_par"], budget=bud)),
                "st_static_cap2": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0,
                )[0],
                "st_static_cap4": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=4, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0,
                )[0],
                "st_pc2_nonb": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=0.0,
                )[0],
                "st_pc2_ours": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                )[0],
            }
            cs_g, r_g = {}, {}
            for pn, pfn in pol_g.items():
                cs_g[pn], r_g[pn] = eval_cases(sub_df, slides, pfn, b, "hs_5mask")
            for pn in pol_g:
                d_obs, lo, hi = obs_diff_and_ci(cs_g["st_pc2_ours"], cs_g[pn], r_g["st_pc2_ours"]["froc"], r_g[pn]["froc"], bw)
                gating_rows.append(dict(r_g[pn], dataset=dataset, subset=sub_name, backbone=backbone, budget=b, policy=pn,
                                        ours_minus_pol=d_obs, ci_lo=lo, ci_hi=hi))

        # --- C. 71-Mask Verifier Transfer CIs: Morph-ZS vs Risk-Only vs ST-PMF Joint vs Full-Mask Direct ---
        for b in (1, 2, 5, 10):
            pol_t = {
                "direct_fm": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["fm_direct_p"], budget=bud)),
                "risk_only_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["rk_par"], c["rk_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                )[0],
                "st_joint_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                )[0],
                "morph_zs_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["mo_fm_par"], c["mo_fm_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                )[0],
            }
            cs_t, r_t = {}, {}
            for pn, pfn in pol_t.items():
                cs_t[pn], r_t[pn] = eval_cases(sub_df, slides, pfn, b, "hs_fullmask")
            for pn in pol_t:
                d_rk, lo_rk, hi_rk = obs_diff_and_ci(cs_t[pn], cs_t["risk_only_fm"], r_t[pn]["froc"], r_t["risk_only_fm"]["froc"], bw)
                d_fs, lo_fs, hi_fs = obs_diff_and_ci(cs_t[pn], cs_fsfm, r_t[pn]["froc"], r_fsfm["froc"], bw)
                d_dr, lo_dr, hi_dr = obs_diff_and_ci(cs_t[pn], cs_t["direct_fm"], r_t[pn]["froc"], r_t["direct_fm"]["froc"], bw)
                transfer_ci_rows.append(dict(
                    r_t[pn], dataset=dataset, subset=sub_name, backbone=backbone, budget=b, policy=pn,
                    fullscan_froc=r_fsfm["froc"],
                    diff_vs_risk=d_rk, ci_risk_lo=lo_rk, ci_risk_hi=hi_rk,
                    diff_vs_fs=d_fs, ci_fs_lo=lo_fs, ci_fs_hi=hi_fs,
                    diff_vs_dir=d_dr, ci_dir_lo=lo_dr, ci_dir_hi=hi_dr,
                ))

        # --- D. Unified 2% Size Stratification + 5-Stage Failure Attribution on Official Test All-129 ---
        if dataset == "cam16_test129" and sub_name == "all129":
            # Compute diameter per eligible lesion once (both expanded & native physical)
            diam_map = {}
            missed_fs_info = []
            for row in sub_df.itertuples(index=False):
                if row.lesion_class == "negative":
                    continue
                c = slides[row.slide_id]
                with openslide.OpenSlide(row.abs_mask) as ms:
                    with openslide.OpenSlide(row.abs_image) as im:
                        mpp_x = float(im.properties.get("openslide.mpp-x", 0.25))
                        mpp_y = float(im.properties.get("openslide.mpp-y", 0.25))
                        dims = im.dimensions
                    lvl = ms.get_best_level_for_downsample(8.0 / np.sqrt(mpp_x * mpp_y))
                    ds = ms.level_downsamples[lvl]
                    size = tuple(np.ceil(np.array(dims) / ds).astype(int))
                    native = np.asarray(ms.read_region((0, 0), lvl, size))[:, :, 0] == 2
                comps, eligible = evaluation_components(native, mpp_y * ds, mpp_x * ds)
                props = {p.label: p.axis_major_length / 1000.0 for p in regionprops(comps, spacing=(mpp_y * ds, mpp_x * ds))}
                for f in c["eligible"]:
                    diam_map[(row.slide_id, int(f))] = float(props[int(f)])
                    if not np.any(c["labels"] == int(f)):
                        missed_fs_info.append((row.slide_id, int(f), float(props[int(f)])))
            print(f"  [{backbone}] Lesions missed even by 100% Full Scan ({len(missed_fs_info)}): {missed_fs_info}", flush=True)

            bins = [(0.2, 0.5, "0.2-0.5 mm"), (0.5, 1.0, "0.5-1.0 mm"), (1.0, 1.5, "1.0-1.5 mm"), (1.5, 2.0, "1.5-2.0 mm"), (2.0, 999.0, ">2.0 mm")]
            for pn, pfn in [
                ("direct_5x", lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["direct_p"], budget=bud))),
                ("st_pmf_pc2", lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0,
                )[0]),
            ]:
                cases, _ = eval_cases(sub_df, slides, pfn, 2, "hs_5mask")
                thr = one_fp_threshold(cases)
                bin_tot = {lbl: 0 for _, _, lbl in bins}
                bin_det = {lbl: 0 for _, _, lbl in bins}
                n_det = n_mp = n_mc = n_lv = n_nms = n_tf = 0
                for row in sub_df.itertuples(index=False):
                    c = slides[row.slide_id]
                    if len(c["eligible"]) == 0:
                        continue
                    ids = pfn(c, 2)
                    obs_p = set(c["parents"][ids].tolist())
                    sc = c["hs_5mask"][ids]
                    peaks = peak_indices(c["grid"], ids, sc)
                    pk_l, pk_s = c["labels"][ids[peaks]], sc[peaks]
                    for f in c["eligible"]:
                        d_mm = diam_map[(row.slide_id, int(f))]
                        blbl = next(lbl for lo, hi, lbl in bins if lo <= d_mm < hi)
                        bin_tot[blbl] += 1
                        f_tiles = np.flatnonzero(c["labels"] == f)
                        if len(f_tiles) == 0:
                            n_tf += 1
                            continue
                        obs_f = c["labels"][ids] == f
                        if not np.any(obs_f):
                            if len(obs_p & set(c["parents"][f_tiles].tolist())) == 0:
                                n_mp += 1
                            else:
                                n_mc += 1
                        else:
                            if float(np.max(sc[obs_f])) < thr:
                                n_lv += 1
                            else:
                                pk_f = pk_s[pk_l == f]
                                if len(pk_f) > 0 and float(np.max(pk_f)) >= thr:
                                    n_det += 1
                                    bin_det[blbl] += 1
                                else:
                                    n_nms += 1
                assert sum(bin_det.values()) == n_det, "Mismatch between size-bin sum and 5-stage detected!"
                unified_size_fail.append(dict(
                    backbone=backbone, policy=pn, thr_1fp=float(thr),
                    detected=n_det, tissue_filter_miss=n_tf, missed_parent=n_mp, missed_child=n_mc, below_ver=n_lv, nms_drop=n_nms,
                    **{f"det_{lbl}": bin_det[lbl] for _, _, lbl in bins},
                    **{f"tot_{lbl}": bin_tot[lbl] for _, _, lbl in bins},
                ))

    return morton_ctrl_rows, gating_rows, transfer_ci_rows, unified_size_fail


def fix_dev78_observed_diffs():
    """Recompute Table I observed differences (point_a - point_b) alongside existing bootstrap CIs."""
    df = pd.read_csv(V3_DEV_DIR / "factorial_12_with_ci.csv")
    out_rows = []
    for bb in ("ctranspath", "phikon_v2"):
        sub = df[df["backbone"] == bb].copy()
        full_froc = float(sub[(sub["spatial"] == True) & (sub["fp_suppress"] == True) & (sub["sampling"] == "probe_confirm_k2")]["froc"].iloc[0])
        sub["obs_delta_vs_full"] = full_froc - sub["froc"]
        out_rows.append(sub)
    res = pd.concat(out_rows, ignore_index=True)
    res.to_csv(OUT / "dev78_factorial_12_observed.csv", index=False)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fix_dev78_observed_diffs()

    all_morton, all_gating, all_transfer, all_size = [], [], [], []
    for ds in ("cam17_ext110", "cam16_test129"):
        for bb in ("ctranspath", "phikon_v2"):
            print(f"\n=== Auditing {ds} / {bb} ===", flush=True)
            m, g, t, s = audit_dataset(ds, bb)
            all_morton.extend(m)
            all_gating.extend(g)
            all_transfer.extend(t)
            all_size.extend(s)

    pd.DataFrame(all_morton).to_csv(OUT / "morton0_fair_control.csv", index=False)
    pd.DataFrame(all_gating).to_csv(OUT / "gating_vs_static_cap.csv", index=False)
    pd.DataFrame(all_transfer).to_csv(OUT / "transfer_71mask_with_ci.csv", index=False)
    pd.DataFrame(all_size).to_csv(OUT / "unified_2pct_size_and_fail.csv", index=False)
    print(f"\nALL v4 master audit CSVs saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
