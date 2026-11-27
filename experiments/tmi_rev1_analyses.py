"""P0-3 Analyses for IEEE TMI v2:
  1. Lesion Diameter Stratified Analysis (0.2-0.5, 0.5-1.0, 1.0-1.5, 1.5-2.0, >2.0 mm) on Official CAMELYON16 Test 129.
  2. Failure Attribution (Missed Reach vs Reached-but-Below-1FP-Threshold) on Official CAMELYON16 Test 129.
  3. Per-Center External FROC Breakdown (Centers 0-4) on CAMELYON17 Cohort-34 + Cohort-22 (56 slides, 81 lesions).
"""

from __future__ import annotations

import json
import os
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import openslide
import pandas as pd
from skimage.measure import regionprops

from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from .cam17_score import evaluation_components
from .cam17plus_cohort import XMLS, xml_polygons
from .cam17plus_score import center_labels, rasterize
from .field_failure_attribution import one_fp_threshold
from .phase4_cam16_test import OUT as P4_OUT, load_test_manifest
from .spatial_pmf_external import load_external_manifest
from .whole_grid_data import ROOT


OUT = ROOT / "runs/experiments/tmi_rev1_ablations"


def analyze_cam16_test129_size_and_failure():
    df = load_test_manifest()
    # Compute exact major-axis diameter (mm) for all 226 eligible lesions in CAMELYON16 Official Test 129
    lesion_meta = {}  # (slide_id, comp) -> diameter_mm
    gt_cache = {}
    for row in df.itertuples(index=False):
        with np.load(P4_OUT / f"preds_ctranspath/{row.slide_id}.npz", allow_pickle=False) as z:
            grid = z["grid"]
            meta = json.loads(z["metadata"].item())
        mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
        dims = (meta["width"], meta["height"])
        xy = np.floor(grid[:, ::-1].astype(np.float64) * 128.0 / mpp) + 64.0 / mpp
        if row.label == "normal":
            labels, eligible = np.zeros(len(grid), dtype=np.int32), np.array([], dtype=np.int32)
        else:
            with openslide.OpenSlide(row.abs_mask) as ms:
                lvl = ms.get_best_level_for_downsample(8.0 / np.sqrt(mpp.prod()))
                ds = ms.level_downsamples[lvl]
                size = tuple(np.ceil(np.array(dims) / ds).astype(int))
                native = np.asarray(ms.read_region((0, 0), lvl, size))[:, :, 0] == 2
            comps, eligible = evaluation_components(native, *(mpp[::-1] * ds))
            px_um = float(np.sqrt(mpp.prod()) * ds)
            for prop in regionprops(comps):
                if prop.label in eligible:
                    lesion_meta[(row.slide_id, int(prop.label))] = float(prop.major_axis_length * px_um / 1000.0)
            xi = np.floor(xy[:, 0] / ds).astype(np.int64)
            yi = np.floor(xy[:, 1] / ds).astype(np.int64)
            labels = np.zeros(len(grid), dtype=np.int32)
            valid = (xi >= 0) & (yi >= 0) & (xi < comps.shape[1]) & (yi < comps.shape[0])
            labels[valid] = comps[yi[valid], xi[valid]]
        gt_cache[row.slide_id] = (labels, eligible)

    bins = [(0.2, 0.5, "0.2-0.5 mm"), (0.5, 1.0, "0.5-1.0 mm"), (1.0, 1.5, "1.0-1.5 mm"),
            (1.5, 2.0, "1.5-2.0 mm"), (2.0, 1e9, ">2.0 mm")]

    size_rows, fail_rows = [], []
    for backbone in ("ctranspath", "phikon_v2"):
        pdir = P4_OUT / f"preds_{backbone}"
        for b in (2, 10):
            # First get global 1FP threshold per policy
            pol_cases = {p: [] for p in ("direct", "st_pmf_pc2")}
            pol_detail = {p: [] for p in ("direct", "st_pmf_pc2")}
            for row in df.itertuples(index=False):
                labels, eligible = gt_cache[row.slide_id]
                with np.load(pdir / f"{row.slide_id}.npz", allow_pickle=False) as z:
                    grid, union, scores = z["grid"], z["union"], z["scores"]
                    for pol in ("direct", "st_pmf_pc2"):
                        ids = z[f"b{b}_{pol}"]
                        pos = np.searchsorted(union, ids)
                        sc = scores[pos]
                        peaks = peak_indices(grid, ids, sc)
                        case = match_lesions(sc[peaks], labels[ids[peaks]], eligible)
                        pol_cases[pol].append(case)
                        for comp, hit in zip(eligible, case["tp"]):
                            reached = bool(np.any(labels[ids] == comp))
                            diam = lesion_meta[(row.slide_id, int(comp))]
                            pol_detail[pol].append(dict(slide_id=row.slide_id, comp=int(comp), diam=diam, reached=reached, hit=hit))

            thr = {p: one_fp_threshold(pol_cases[p]) for p in ("direct", "st_pmf_pc2")}
            # Failure attribution
            for pol in ("direct", "st_pmf_pc2"):
                det = pd.DataFrame(pol_detail[pol])
                n_tot = len(det)
                n_det = int((det["hit"].notna() & (det["hit"] >= thr[pol])).sum())
                n_unreached = int((~det["reached"]).sum())
                n_reached_missed = n_tot - n_det - n_unreached
                fail_rows.append(dict(
                    backbone=backbone, budget=b, policy=pol, lesions=n_tot,
                    detected_1fp=n_det, missed_reach=n_unreached, reached_but_below_thr=n_reached_missed,
                ))

            # Size stratified sensitivity @ 1 FP/WSI and reach
            det_d = pd.DataFrame(pol_detail["direct"])
            det_o = pd.DataFrame(pol_detail["st_pmf_pc2"])
            for lo, hi, blabel in bins:
                md = det_d[(det_d.diam >= lo) & (det_d.diam < hi)]
                mo = det_o[(det_o.diam >= lo) & (det_o.diam < hi)]
                n_b = len(md)
                if n_b == 0:
                    continue
                sd = float((md["hit"].notna() & (md["hit"] >= thr["direct"])).mean())
                so = float((mo["hit"].notna() & (mo["hit"] >= thr["st_pmf_pc2"])).mean())
                rd = float(md["reached"].mean())
                ro = float(mo["reached"].mean())
                size_rows.append(dict(
                    backbone=backbone, budget=b, diameter_bin=blabel, n_lesions=n_b,
                    direct_1fp_sens=round(sd, 4), ours_1fp_sens=round(so, 4), delta_sens=round(so - sd, 4),
                    direct_reach=round(rd, 4), ours_reach=round(ro, 4),
                ))

    sdf = pd.DataFrame(size_rows)
    fdf = pd.DataFrame(fail_rows)
    sdf.to_csv(OUT / "cam16_test129_size_stratified.csv", index=False)
    fdf.to_csv(OUT / "cam16_test129_failure_attribution.csv", index=False)
    print("\n=== CAMELYON16 Official Test 129: Size-Stratified 1FP Sensitivity @ 2% Budget ===")
    print(sdf[sdf.budget == 2].to_string(index=False))
    print("\n=== CAMELYON16 Official Test 129: Failure Attribution ===")
    print(fdf.to_string(index=False))


def analyze_cam17_per_center():
    """Per-center external FROC breakdown on CAMELYON17 Cohort-34 + Cohort-22 (Centers 0-4, 56 slides, 81 lesions)."""
    ext_df = load_external_manifest()
    sub = ext_df[ext_df.cohort.isin(["cam17_cohort34", "cam17_cohort22"])].reset_index(drop=True)
    rows = []
    with ZipFile(XMLS) as xmls:
        gt = {}
        for row in sub.itertuples(index=False):
            with np.load(ROOT / f"runs/experiments/phikon_external_v1/predictions/{row.slide_id}.npz", allow_pickle=False) as z:
                grid, meta = z["grid"], json.loads(z["metadata"].item())
            mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
            dims = (meta["width"], meta["height"])
            xy = np.floor(grid[:, ::-1].astype(np.float64) * 128.0 / mpp) + 64.0 / mpp
            if row.stage == "negative":
                labels, eligible = np.zeros(len(grid), dtype=np.int32), np.array([], dtype=np.int32)
            elif row.xml_member:
                truth = rasterize(xml_polygons(xmls.read(row.xml_member)), dims, mpp)
                comps, eligible = evaluation_components(truth, 8.0, 8.0)
                labels = center_labels(comps, xy, mpp)
            else:
                with openslide.OpenSlide(row.mask_path) as ms:
                    lvl = ms.get_best_level_for_downsample(8.0 / np.sqrt(mpp.prod()))
                    ds = ms.level_downsamples[lvl]
                    size = tuple(np.ceil(np.array(dims) / ds).astype(int))
                    native = np.asarray(ms.read_region((0, 0), lvl, size))[:, :, 0] == 2
                comps, eligible = evaluation_components(native, *(mpp[::-1] * ds))
                xi = np.floor(xy[:, 0] / ds).astype(np.int64)
                yi = np.floor(xy[:, 1] / ds).astype(np.int64)
                labels = np.zeros(len(grid), dtype=np.int32)
                valid = (xi >= 0) & (yi >= 0) & (xi < comps.shape[1]) & (yi < comps.shape[0])
                labels[valid] = comps[yi[valid], xi[valid]]
            gt[row.slide_id] = (labels, eligible)

        for backbone, pdir, okey in [
            ("ctranspath", ROOT / "runs/experiments/spatial_pmf_external_v1/predictions", "fpsup_no_context_pc2"),
            ("phikon_v2", ROOT / "runs/experiments/phikon_external_v1/predictions", "phikon_st_pmf_pc2"),
        ]:
            for center, grp in sub.groupby("center"):
                for b in (1, 2):
                    c_dir, c_our = [], []
                    r_dir, r_our, tot_l = 0, 0, 0
                    for row in grp.itertuples(index=False):
                        labels, eligible = gt[row.slide_id]
                        tot_l += len(eligible)
                        with np.load(pdir / f"{row.slide_id}.npz", allow_pickle=False) as z:
                            grid, union, scores = z["grid"], z["union"], z["scores"]
                            for pol, clist in (("direct", c_dir), (okey, c_our)):
                                ids = z[f"b{b}_{pol}"]
                                pos = np.searchsorted(union, ids)
                                sc = scores[pos]
                                peaks = peak_indices(grid, ids, sc)
                                clist.append(match_lesions(sc[peaks], labels[ids[peaks]], eligible))
                                if pol == "direct":
                                    r_dir += sum(int(np.any(labels[ids] == f)) for f in eligible)
                                else:
                                    r_our += sum(int(np.any(labels[ids] == f)) for f in eligible)
                    w = np.ones((1, len(grp)), dtype=np.float32)
                    fd = float(np.mean(froc_weighted(froc_inputs(c_dir), w)[0]))
                    fo = float(np.mean(froc_weighted(froc_inputs(c_our), w)[0]))
                    rows.append(dict(
                        backbone=backbone, center=int(center), slides=len(grp), lesions=tot_l,
                        budget=b, direct_froc=round(fd, 4), ours_froc=round(fo, 4),
                        delta=round(fo - fd, 4), direct_reach=r_dir, ours_reach=r_our,
                    ))
    cdf = pd.DataFrame(rows)
    cdf.to_csv(OUT / "cam17_per_center_froc.csv", index=False)
    print("\n=== CAMELYON17 Per-Center FROC (Centers 0-4, Cohort-34 + Cohort-22) @ 2% Budget ===")
    print(cdf[cdf.budget == 2].to_string(index=False))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    analyze_cam16_test129_size_and_failure()
    analyze_cam17_per_center()


if __name__ == "__main__":
    main()
