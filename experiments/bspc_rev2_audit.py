"""Reproducible audit script for BSPC Revision 2 additions:
1. Signed 5x Gated ABMIL instance logits (classifier(h)) vs. unsigned attention (a_logits)
   plus 5x bag-level slide AUROC across CAMELYON17 All-110 and Official CAMELYON16 Test-129.
2. Single-pass ST-PMF Static cap=2 (40%-Morton and 0%-Morton) under the upgraded 71-Mask Verifier
   (zero retraining transfer) with 10,000-resample paired 95% bootstrap CIs.
3. Paired 10,000-resample challenge-group cluster bootstrap 95% CIs for ST-PMF Probe-Confirm
   vs. supervision-matched No-Spatial distillation on CAMELYON17 (FP32 locked pathway).

Outputs audited CSVs to manifests/results/:
  - manifests/results/abmil_signed_inst_audit.csv
  - manifests/results/static_cap2_71mask_audit.csv
  - manifests/results/cam17_nospatial_parity_ci.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import openslide
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.bspc_abmil_baseline import OUT as BSPC_OUT
from experiments.cam17_score import evaluation_components
from experiments.cam17plus_cohort import XMLS, xml_polygons
from experiments.cam17plus_score import center_labels, rasterize
from experiments.phase4_cam16_test import load_test_manifest
from experiments.phikon_train_eval import OUT as PHIKON_DIR
from experiments.replay_cam17plus_froc import weighted_sensitivity
from experiments.spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, load_external_manifest
from experiments.tmi_v3_dev_ablations import observe_custom_morton
from experiments.tmi_v3_fullscan_ext_test import OUT as V3_FS_DIR
from experiments.tmi_v4_master_audit import eval_cases, obs_diff_and_ci, select_pure_topk_parents
from experiments.whole_grid_data import ROOT
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import match_lesions, patient_bootstrap, peak_indices
from pmf.probe_confirm import observe_probe_confirm

MANIFEST_OUT = ROOT / "manifests/results"


def make_boot_weights(dataset: str, df: pd.DataFrame) -> np.ndarray:
    if dataset == "cam16_test129":
        rng = np.random.default_rng(20261124)
        lb = (df["lesion_class"].to_numpy() != "negative").astype(int)
        bw = np.zeros((10000, len(lb)), dtype=np.float32)
        for cls in np.unique(lb):
            idx = np.flatnonzero(lb == cls)
            bw[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=10000)
        return bw
    return patient_bootstrap(df["challenge_group"].to_numpy(), df["center"].to_numpy(), repetitions=10000)


def audit_cam17_nospatial_parity_fp32() -> list[dict]:
    """Paired 10,000-resample challenge-group cluster bootstrap for ST-PMF PC vs. No-Spatial (FP32)."""
    df = load_external_manifest().reset_index(drop=True)
    budgets = (1, 2, 5, 10)
    configs = [
        ("ctranspath", ROOT / "runs/experiments/spatial_pmf_external_v1/predictions", "fpsup_no_context_pc2", "fpsup_no_spatial_pc2"),
        ("phikon_v2", ROOT / "runs/experiments/phikon_external_v1/predictions", "phikon_st_pmf_pc2", "phikon_no_spatial_pc2"),
    ]
    rows: list[dict] = []
    for bb, pred_dir, pol_ours, pol_ns in configs:
        cases, reaches = {}, {}
        with ZipFile(XMLS) as xmls:
            for row in df.itertuples(index=False):
                with np.load(pred_dir / f"{row.slide_id}.npz", allow_pickle=False) as z:
                    grid, union, scores = z["grid"], z["union"], z["scores"]
                    meta = json.loads(z["metadata"].item())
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
                    for b in budgets:
                        for pol in (pol_ours, pol_ns):
                            ids = z[f"b{b}_{pol}"]
                            pos = np.searchsorted(union, ids)
                            sc = scores[pos]
                            peaks = peak_indices(grid, ids, sc)
                            cases[row.slide_id, b, pol] = match_lesions(sc[peaks], labels[ids[peaks]], eligible)
                            reaches[row.slide_id, b, pol] = (sum(int(np.any(labels[ids] == f)) for f in eligible), len(eligible))
        cohort_groups = [
            ("cam17_test54", df[df.cohort == "cam17_test54"]),
            ("cam17_cohort34", df[df.cohort == "cam17_cohort34"]),
            ("cam17_cohort22", df[df.cohort == "cam17_cohort22"]),
            ("cam17_all110", df),
        ]
        for b in budgets:
            for cname, group in cohort_groups:
                group = group.reset_index(drop=True)
                centers = group.center.to_numpy() if cname in ("cam17_cohort34", "cam17_cohort22") else np.zeros(len(group), dtype=int)
                draws = patient_bootstrap(group.challenge_group.to_numpy(), centers, repetitions=10000, seed=20261124)
                w = np.vstack([np.ones(len(group), dtype=np.float32), draws])
                ours_f = weighted_sensitivity([cases[sid, b, pol_ours] for sid in group.slide_id], w).mean(axis=1)
                ns_f = weighted_sensitivity([cases[sid, b, pol_ns] for sid in group.slide_id], w).mean(axis=1)
                diff = ours_f - ns_f
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                rows.append(dict(
                    backbone=bb, budget=b, cohort=cname,
                    ours_froc=float(ours_f[0]), nospatial_froc=float(ns_f[0]),
                    delta=float(diff[0]), lo95=float(lo), hi95=float(hi),
                    ours_reach=sum(reaches[sid, b, pol_ours][0] for sid in group.slide_id),
                    nospatial_reach=sum(reaches[sid, b, pol_ns][0] for sid in group.slide_id),
                    lesions=sum(reaches[sid, b, pol_ours][1] for sid in group.slide_id),
                ))
    return rows


def main() -> None:
    abmil_rows = []
    cap2_71m_rows = []

    for backbone in ("ctranspath", "phikon_v2"):
        v5_tau = CT_CONFIRM if backbone == "ctranspath" else float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])
        fm_tau = 1.780 if backbone == "ctranspath" else 2.083

        for dataset in ("cam17_ext110", "cam16_test129"):
            df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
            sub_name = "all129" if dataset == "cam16_test129" else "all110"
            cache_dir = V3_FS_DIR / f"cache_{dataset}_{backbone}"
            ab_z = np.load(BSPC_OUT / f"abmil_inst_scores_{dataset}_{backbone}.npz")

            slides = {}
            y_true, y_bag = [], []
            for row in df.itertuples(index=False):
                with np.load(cache_dir / f"{row.slide_id}.npz") as z:
                    d = {k: z[k] for k in z.files}
                d["ab_attn"] = ab_z[f"{row.slide_id}__attn"]
                d["ab_inst"] = ab_z[f"{row.slide_id}__inst"]
                d["ab_contrib"] = ab_z[f"{row.slide_id}__contrib"]
                slides[row.slide_id] = d
                y_true.append(int(len(d["eligible"]) > 0))
                y_bag.append(float(ab_z[f"{row.slide_id}__bag"][0]))
            bag_auc = float(roc_auc_score(y_true, y_bag))
            bw = make_boot_weights(dataset, df)

            # Part 1: Signed ABMIL instance logits vs. unsigned attention at 2% budget
            pols_ab = {
                "ab_attn_m0": lambda c, b: select_pure_topk_parents(c["grid"], c["parents"], c["ab_attn"], budget=b, cap=16),
                "ab_inst_m0": lambda c, b: select_pure_topk_parents(c["grid"], c["parents"], c["ab_inst"], budget=b, cap=16),
                "ab_inst_cap4_m0": lambda c, b: select_pure_topk_parents(c["grid"], c["parents"], c["ab_inst"], budget=b, cap=4),
                "ab_contrib_m0": lambda c, b: select_pure_topk_parents(c["grid"], c["parents"], c["ab_contrib"], budget=b, cap=16),
                "ab_inst_m40": lambda c, b: np.concatenate(select_parents(c["grid"], c["parents"], c["ab_inst"], budget=b)),
                "st_pc_m0": lambda c, b: observe_custom_morton(c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], b, explore_total_frac=0.0, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0),
                "st_cap2_m0": lambda c, b: observe_custom_morton(c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_5mask"], b, explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
            }
            cs_ab, r_ab = {}, {}
            for pn, pfn in pols_ab.items():
                cs_ab[pn], r_ab[pn] = eval_cases(df, slides, pfn, 2, "hs_5mask")
            for pn in pols_ab:
                d_pc, lo_pc, hi_pc = obs_diff_and_ci(cs_ab["st_pc_m0"], cs_ab[pn], r_ab["st_pc_m0"]["froc"], r_ab[pn]["froc"], bw)
                d_c2, lo_c2, hi_c2 = obs_diff_and_ci(cs_ab["st_cap2_m0"], cs_ab[pn], r_ab["st_cap2_m0"]["froc"], r_ab[pn]["froc"], bw)
                det = int(round(r_ab[pn]["sens_1fp"] * r_ab[pn]["lesions"]))
                abmil_rows.append(dict(
                    dataset=dataset, subset=sub_name, backbone=backbone, budget=2, policy=pn,
                    abmil_bag_auroc=bag_auc, froc=r_ab[pn]["froc"], sens_1fp=r_ab[pn]["sens_1fp"],
                    reach=r_ab[pn]["reach"], lesions=r_ab[pn]["lesions"], det_1fp=det,
                    cond_det_given_reach=det / max(r_ab[pn]["reach"], 1), thr_1fp=r_ab[pn]["thr_1fp"],
                    pc0_minus_pol=d_pc, pc0_lo=lo_pc, pc0_hi=hi_pc,
                    cap2_0_minus_pol=d_c2, cap2_0_lo=lo_c2, cap2_0_hi=hi_c2,
                ))

            # Part 2: Static cap=2 under upgraded 71-Mask Verifier at 2% budget
            cs_fs, r_fs = eval_cases(df, slides, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_fullmask")
            pols_71 = {
                "direct_fm": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["fm_direct_p"], budget=bud)),
                "st_joint_pc": lambda c, bud: observe_probe_confirm(c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0)[0],
                "st_joint_cap2_m40": lambda c, bud: observe_probe_confirm(c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0)[0],
                "st_joint_cap2_m0": lambda c, bud: observe_custom_morton(c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"], c["hs_fullmask"], bud, explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
                "morph_cap2_m0": lambda c, bud: observe_custom_morton(c["grid"], c["parents"], c["low_rc"], c["mo_fm_par"], c["mo_fm_ch"], c["hs_fullmask"], bud, explore_total_frac=0.0, probe_cap=2, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0),
            }
            cs_71, r_71 = {}, {}
            for pn, pfn in pols_71.items():
                cs_71[pn], r_71[pn] = eval_cases(df, slides, pfn, 2, "hs_fullmask")
            for pn in pols_71:
                d_dir, lo_dir, hi_dir = obs_diff_and_ci(cs_71[pn], cs_71["direct_fm"], r_71[pn]["froc"], r_71["direct_fm"]["froc"], bw)
                d_fs, lo_fs, hi_fs = obs_diff_and_ci(cs_71[pn], cs_fs, r_71[pn]["froc"], r_fs["froc"], bw)
                d_pc, lo_pc, hi_pc = obs_diff_and_ci(cs_71[pn], cs_71["st_joint_pc"], r_71[pn]["froc"], r_71["st_joint_pc"]["froc"], bw)
                cap2_71m_rows.append(dict(
                    dataset=dataset, subset=sub_name, backbone=backbone, budget=2, policy=pn,
                    froc=r_71[pn]["froc"], reach=r_71[pn]["reach"], lesions=r_71[pn]["lesions"],
                    fullscan_froc=r_fs["froc"], retain_pct=100.0 * r_71[pn]["froc"] / r_fs["froc"],
                    diff_vs_dir=d_dir, ci_dir_lo=lo_dir, ci_dir_hi=hi_dir,
                    diff_vs_fs=d_fs, ci_fs_lo=lo_fs, ci_fs_hi=hi_fs,
                    diff_vs_pc=d_pc, ci_pc_lo=lo_pc, ci_pc_hi=hi_pc,
                ))

    MANIFEST_OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(abmil_rows).to_csv(MANIFEST_OUT / "abmil_signed_inst_audit.csv", index=False)
    pd.DataFrame(cap2_71m_rows).to_csv(MANIFEST_OUT / "static_cap2_71mask_audit.csv", index=False)
    nospatial_rows = audit_cam17_nospatial_parity_fp32()
    pd.DataFrame(nospatial_rows).to_csv(MANIFEST_OUT / "cam17_nospatial_parity_ci.csv", index=False)
    print(f"Saved {len(abmil_rows)} ABMIL rows, {len(cap2_71m_rows)} 71-mask Cap2 rows, and {len(nospatial_rows)} No-Spatial parity CI rows to {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
