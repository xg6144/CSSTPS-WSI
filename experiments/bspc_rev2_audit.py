"""Reproducible audit script for BSPC Revision 2 additions:
1. Signed 5x Gated ABMIL instance logits (classifier(h)) vs. unsigned attention (a_logits)
   plus 5x bag-level slide AUROC across CAMELYON17 All-110 and Official CAMELYON16 Test-129.
2. Single-pass ST-PMF Static cap=2 (40%-Morton and 0%-Morton) under the upgraded 71-Mask Verifier
   (zero retraining transfer) with 10,000-resample paired 95% bootstrap CIs.

Outputs audited CSVs to manifests/results/:
  - manifests/results/abmil_signed_inst_audit.csv
  - manifests/results/static_cap2_71mask_audit.csv
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.bspc_abmil_baseline import OUT as BSPC_OUT
from experiments.phase4_cam16_test import load_test_manifest
from experiments.phikon_train_eval import OUT as PHIKON_DIR
from experiments.spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, load_external_manifest
from experiments.tmi_v3_dev_ablations import observe_custom_morton
from experiments.tmi_v3_fullscan_ext_test import OUT as V3_FS_DIR
from experiments.tmi_v4_master_audit import eval_cases, obs_diff_and_ci, select_pure_topk_parents
from experiments.whole_grid_data import ROOT
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import patient_bootstrap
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
    print(f"Saved {len(abmil_rows)} ABMIL rows and {len(cap2_71m_rows)} 71-mask Cap2 rows to {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
