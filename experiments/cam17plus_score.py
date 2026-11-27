"""Score sealed raw-image predictions against the CAMELYON+ expert polygons."""

import argparse
import json
import math
from zipfile import ZipFile

import numpy as np
import openslide
import pandas as pd
from skimage.draw import polygon as draw_polygon
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import RATES, froc_inputs, froc_weighted, match_lesions, patient_bootstrap
from .cam17_score import cluster_auc, evaluation_components
from .cam17plus_cohort import POLICIES, RAW, ROOT, STUDY, XMLS, freeze, freeze_json, load_cohort, xml_polygons
from .cam17plus_predict import destination
from .field_segmentation_score import tile_counts
from .report_field_error_audit import direct_froc


def scoring_source():
    sources = ("experiments/cam17plus_score.py", "experiments/cam17_score.py",
               "experiments/report_field_error_audit.py", "experiments/field_segmentation_score.py",
               "pmf/lesion_evaluation.py")
    return {rel: sha256_file(ROOT / rel) for rel in sources}


def rasterize(polygons, dims, mpp):
    width, height = np.asarray(dims) * mpp
    mask = np.zeros((math.ceil(height / 8.), math.ceil(width / 8.)), dtype=bool)
    for xy in polygons:
        if not ((xy >= 0).all() and (xy < np.asarray(dims)).all()):
            raise ValueError("Annotation crosses the source image bounds")
        # Sample the polygon interior at physical pixel centers (8*i + 4 microns).
        x, y = (xy * mpp / 8. - .5).T
        rr, cc = draw_polygon(y, x, shape=mask.shape)
        mask[rr, cc] = True
    if not mask.any():
        raise ValueError("Positive slide has no foreground on the evaluation grid")
    return mask


def center_labels(components, xy, mpp):
    ids = np.zeros(len(xy), dtype=np.int32)
    if components is not None:
        x, y = np.floor(xy * mpp / 8.).astype(np.int64).T
        valid = (x >= 0) & (y >= 0) & (x < components.shape[1]) & (y < components.shape[0])
        ids[valid] = components[y[valid], x[valid]]
    return ids


def score_cases(cohort, locked):
    matches = {p: [] for p in POLICIES}
    records = []
    with ZipFile(XMLS) as xmls:
        for row in cohort.itertuples(index=False):
            for policy in POLICIES:
                path = destination(row.slide_id, policy)
                if sha256_file(path) != locked["files"][str(path.relative_to(STUDY))]:
                    raise ValueError("Sealed slide prediction changed")
            with openslide.OpenSlide(str(RAW / row.image_key)) as wsi:
                dims = wsi.dimensions
                mpp = np.array([float(wsi.properties[k]) for k in
                               (openslide.PROPERTY_NAME_MPP_X, openslide.PROPERTY_NAME_MPP_Y)])
            width, height = dims * mpp
            truth, components, eligible, total = None, None, [], 0
            if row.stage == "micro":
                truth = rasterize(xml_polygons(xmls.read(row.xml_member)), dims, mpp)
                components, eligible = evaluation_components(truth, 8., 8.)
                total = int(truth.sum())
            elif row.stage != "negative" or row.xml_member:
                raise ValueError("Unverified reference class")
            for policy in POLICIES:
                with np.load(destination(row.slide_id, policy), allow_pickle=False) as d:
                    meta = json.loads(d["metadata"].item())
                    if not np.allclose([width, height], [meta["width_um"], meta["height_um"]]):
                        raise ValueError("Inference and reference WSI dimensions differ")
                    observed = d["acquired"]
                    grid = d["high_grid_rc"]
                    xy = np.floor(grid[:, ::-1].astype(np.float64) * 128. / mpp) + 64. / mpp
                    peaks = d["detection_indices"]
                    if not np.allclose(d["detection_xy_level0"], xy[peaks], rtol=0, atol=1.e-6):
                        raise ValueError("Points are not the source-image tile centers")
                    labels = center_labels(components, xy, mpp)
                    case = match_lesions(d["detection_scores"], labels[peaks], eligible)
                    matches[policy].append(case)
                    pred, seen, overlap = (int(a.sum()) for a in tile_counts(
                        d["tumor_8um_packed"], grid[observed], truth, (height, width)))
                    if not 0 <= overlap <= min(pred, seen) or seen > total:
                        raise ValueError("Impossible whole-slide / observed area")
                    records.append(dict(slide_id=row.slide_id, challenge_group=row.challenge_group, stage=row.stage,
                                        policy=policy, candidates=len(grid), actual=len(observed), low=meta["low_tiles"],
                                        eligible=len(eligible), reached=len(set(labels[observed]) & set(eligible)),
                                        with_peak=sum(v is not None for v in case["tp"]), peaks=len(peaks),
                                        gt_pixels=total, seen_gt_pixels=seen, predicted_pixels=pred, tp_pixels=overlap,
                                        dice=2 * overlap / (pred + total) if total else np.nan,
                                        fp_mm2=(pred - overlap) * 64e-6, top3=float(d["detector_top3_logit"])))
    return pd.DataFrame(records), matches


def summarize(cohort, cases, matches):
    y = cohort.stage.eq("micro").to_numpy()
    group_weights = patient_bootstrap(cohort.challenge_group, np.zeros(len(cohort), dtype=int), seed=20261120)
    weights = np.vstack([np.ones((1, len(cohort)), dtype=np.float32), group_weights])
    metrics, points, rates = {}, [], []
    for policy in POLICIES:
        data = cases[cases.policy.eq(policy)].set_index("slide_id").loc[cohort.slide_id]
        curves = froc_weighted(froc_inputs(matches[policy]), weights)
        direct = [(np.array([float(v) if v is not None else -np.inf for v in r["tp"]]),
                   np.array(r["fp"])) for r in matches[policy]]
        np.testing.assert_allclose(curves[0], direct_froc(direct), atol=1e-7)
        scores = data.top3.to_numpy()
        auc = cluster_auc(scores[None, :], y, weights)
        np.testing.assert_allclose(auc[0], roc_auc_score(y, scores))
        with np.errstate(divide="ignore", invalid="ignore"):
            metrics[policy] = {
                "lesion_froc": curves.mean(1),
                "sensitivity_1fp": curves[:, list(RATES).index(1.)],
                "whole_slide_dice": (weights[:, y] @ data.dice.to_numpy()[y]) / weights[:, y].sum(1),
                "negative_fp_mm2": (weights[:, ~y] @ data.fp_mm2.to_numpy()[~y]) / weights[:, ~y].sum(1),
                "detector_slide_auroc": auc,
                "lesion_reach": (weights @ data.reached.to_numpy()) / (weights @ data.eligible.to_numpy())}
        for metric, v in metrics[policy].items():
            lo, hi = np.nanquantile(v[1:], [.025, .975])
            points.append(dict(policy=policy, metric=metric, value=float(v[0]), lower95=lo, upper95=hi))
        for rate, value in zip(RATES, curves[0]):
            rates.append(dict(policy=policy, fp_per_slide=float(rate), sensitivity=float(value)))
    effects = []
    for metric in metrics["refreshed"]:
        v = metrics["refreshed"][metric] - metrics["coarse"][metric]
        lo, hi = np.nanquantile(v[1:], [.025, .975])
        effects.append(dict(metric=metric, first="refreshed", second="coarse", delta=float(v[0]),
                            lower95=lo, upper95=hi, valid_replicates=np.isfinite(v[1:]).sum()))
    return pd.DataFrame(points), pd.DataFrame(effects), pd.DataFrame(rates)


def score():
    cohort = load_cohort()
    locked = json.loads((STUDY / "prediction_lock.json").read_text())
    expected = {str(destination(s, p).relative_to(STUDY)) for s in cohort.slide_id for p in POLICIES}
    if (set(locked["files"]) != expected or locked["slides"] != len(cohort) or
            locked["design_sha256"] != sha256_file(STUDY / "design_lock.json") or
            locked["inference_sha256"] != sha256_file(STUDY / "inference_lock.json") or
            scoring_source() != json.loads((STUDY / "scoring_source.json").read_text())):
        raise ValueError("Incomplete or changed analysis lock")
    cases, matches = score_cases(cohort, locked)
    summary, paired, curves = summarize(cohort, cases, matches)
    for name, frame in (("per_slide", cases), ("summary", summary), ("paired", paired), ("froc_curves", curves)):
        freeze(STUDY / (name + ".csv"), frame.to_csv(index=False).encode())
    freeze_json(STUDY / "matches.json", matches)
    primary = paired.set_index("metric").loc["lesion_froc"]
    freeze_json(STUDY / "verification.json", {
        "slides": len(cohort), "challenge_groups": int(cohort.challenge_group.nunique()),
        "eligible_lesions": int(cases[cases.policy.eq("refreshed")].eligible.sum()),
        "primary_superiority_lower95_above_zero": bool(primary.lower95 > 0),
        "all_predictions_locked_before_scoring": True, "both_froc_curves_independently_reproduced": True,
        "both_auroc_values_independently_reproduced": True,
        "same_real_20x_tiles_count_per_slide_and_arm": True, "prediction_lock_sha256": sha256_file(STUDY / "prediction_lock.json"),
        "source_imaging_cohort": "CAMELYON17 official test images, reannotated by CAMELYON+",
        "true_patient_id_linkage_available": False, "cam16_official_test_used": False})
    print(summary.pivot(index="metric", columns="policy", values="value").to_string())
    print(paired[["metric", "delta", "lower95", "upper95"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "score"))
    args = parser.parse_args()
    if args.action == "freeze":
        freeze_json(STUDY / "scoring_source.json", scoring_source())
    else:
        with threadpool_limits(limits=2):
            score()
