"""Trace differences between the two frozen CAMELYON17 policies to individual foci and tiles."""

import json
from zipfile import ZipFile

import numpy as np
import openslide
import pandas as pd
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions
from pmf.lesion_search import round_sizes
from .cam17_score import evaluation_components
from .cam17plus_cohort import POLICIES, RAW, ROOT, STUDY, XMLS, freeze, freeze_json, load_cohort, xml_polygons
from .cam17plus_predict import destination
from .cam17plus_score import center_labels, rasterize
from .field_failure_attribution import one_fp_threshold
from .field_segmentation_score import tile_counts


OUT = ROOT / "runs/experiments/pmf_failure_20261124"


def per_focus_coverage(reference, components, observed_grid, packed_masks):
    """Count true, seen and correctly segmented expert pixels per connected evaluation component."""
    n = int(components.max()) + 1
    reference_counts = np.bincount(components[reference], minlength=n)
    tile_side = 16
    offsets = np.arange(tile_side)
    y = observed_grid[:, 0, None, None].astype(np.int64) * tile_side + offsets[None, :, None]
    x = observed_grid[:, 1, None, None].astype(np.int64) * tile_side + offsets[None, None, :]
    height, width = reference.shape
    valid = (y < height) & (x < width)
    y = np.minimum(y, height - 1)
    x = np.minimum(x, width - 1)
    local_components = components[y, x]
    tumor = valid & reference[y, x]
    predicted = np.unpackbits(packed_masks, axis=1).reshape(-1, tile_side, tile_side).astype(bool)
    observed_counts = np.bincount(local_components[tumor], minlength=n)
    detected_counts = np.bincount(local_components[tumor & predicted], minlength=n)
    return reference_counts, observed_counts, detected_counts


def size_summary(covered, lesions):
    joined = covered.merge(lesions, on=["slide_id", "component", "policy"], validate="one_to_one")
    cases = joined.pivot(index=["slide_id", "component"], columns="policy", values="reference_pixels")
    np.testing.assert_array_equal(cases.refreshed, cases.coarse)
    median = cases.coarse.median()
    joined["size_group"] = np.where(joined.reference_pixels <= median, "lower_half", "upper_half")
    rows = []
    for (arm, group), sample in joined.groupby(["policy", "size_group"]):
        rows.append(dict(policy=arm, size_group=group, median_area_mm2=median*64e-6,
            lesions=len(sample), reached=int(sample.reached.sum()), detected_1fp=int(sample.detected_1fp.sum()),
            touching_expert_pixels=int(sample.observed_reference_pixels.gt(0).sum()),
            reference_pixels=int(sample.reference_pixels.sum()), observed_reference_pixels=int(sample.observed_reference_pixels.sum()),
            observed_fraction=sample.observed_reference_pixels.sum()/sample.reference_pixels.sum()))
    return pd.DataFrame(rows)


def crossed_froc(records, groups):
    summary, samples = [], {}
    weights = np.vstack([np.ones(len(groups)), *(groups != g for g in np.unique(groups))])
    for hits in POLICIES:
        for false in POLICIES:
            cases = [dict(tp=h["tp"], lesions=h["lesions"], fp=f["fp"]) for h, f in zip(records[hits], records[false])]
            curves = froc_weighted(froc_inputs(cases), weights)
            samples[hits, false] = curves.mean(1)
            summary.append(dict(lesion_scores=hits, false_peak_scores=false, froc=curves[0].mean(),
                                sensitivity_1fp=curves[0, 2]))
    p, c = POLICIES
    pp, pc, cp, cc = (samples[key] for key in ((p, p), (p, c), (c, p), (c, c)))
    contributions = {"lesion_score_contribution": float(((pp - cp + pc - cc) / 2)[0]),
                     "false_peak_contribution": float(((pp - pc + cp - cc) / 2)[0])}
    np.testing.assert_allclose(sum(contributions.values()), (pp - cc)[0], atol=1e-7)
    jack = pd.DataFrame({"excluded_challenge_group": np.unique(groups), "pmf_minus_direct_froc": (pp-cc)[1:]})
    return pd.DataFrame(summary), contributions, jack


def analyze():
    cohort = load_cohort()
    lock = json.loads((STUDY / "prediction_lock.json").read_text())
    verified = json.loads((STUDY / "verification.json").read_text())
    if verified["prediction_lock_sha256"] != sha256_file(STUDY / "prediction_lock.json"):
        raise ValueError("Archived predictions no longer match the evaluation")
    published = pd.read_csv(STUDY / "per_slide.csv").set_index(["slide_id", "policy"])
    matches = json.loads((STUDY / "matches.json").read_text())
    thresholds = {arm: float(one_fp_threshold(matches[arm])) for arm in POLICIES}
    lesions, samples, negatives, covered = [], [], [], []
    with ZipFile(XMLS) as xmls:
        for ix, row in enumerate(cohort.itertuples(index=False)):
            with openslide.OpenSlide(str(RAW / row.image_key)) as slide:
                dims = slide.dimensions
                mpp = np.array([float(slide.properties[k]) for k in
                                (openslide.PROPERTY_NAME_MPP_X, openslide.PROPERTY_NAME_MPP_Y)])
            components, eligible = None, []
            if row.stage == "micro":
                truth = rasterize(xml_polygons(xmls.read(row.xml_member)), dims, mpp)
                components, eligible = evaluation_components(truth, 8., 8.)
            base, taken, foreground, logits = None, {}, {}, {}
            for arm in POLICIES:
                path = destination(row.slide_id, arm)
                if sha256_file(path) != lock["files"][str(path.relative_to(STUDY))]:
                    raise ValueError("Sealed NPZ changed")
                with np.load(path, allow_pickle=False) as d:
                    grid, ids, scores = d["high_grid_rc"], d["acquired"], d["acquired_detector_scores"]
                    if base is None:
                        base = grid
                        centers = np.floor(grid[:, ::-1].astype(float)*128/mpp) + 64/mpp
                        labels = center_labels(components, centers, mpp)
                        _, parent = np.unique(grid // 4, axis=0, return_inverse=True)
                        ends = np.cumsum(round_sizes(len(grid), 10))
                    else:
                        np.testing.assert_array_equal(base, grid)
                    taken[arm], logits[arm] = ids, scores
                    peaks = d["detection_indices"]
                    case = match_lesions(d["detection_scores"], labels[peaks], eligible)
                    if case != matches[arm][ix]:
                        raise ValueError("Lesion matching does not reproduce the locked analysis")
                    if row.stage == "negative":
                        width, height = dims * mpp
                        foreground[arm] = tile_counts(d["tumor_8um_packed"], grid[ids], None, (height, width))[0]
                        np.testing.assert_allclose(foreground[arm].sum()*64e-6, published.loc[(row.slide_id, arm)].fp_mm2)
                    ref = published.loc[(row.slide_id, arm)]
                    if eligible:
                        reference, seen, correct = per_focus_coverage(truth, components, grid[ids], d["tumor_8um_packed"])
                        np.testing.assert_array_equal([reference.sum(), seen.sum(), correct.sum()],
                                                      [ref.gt_pixels, ref.seen_gt_pixels, ref.tp_pixels])
                        for target in eligible:
                            covered.append(dict(slide_id=row.slide_id, component=target, policy=arm,
                                reference_pixels=reference[target], observed_reference_pixels=seen[target],
                                segmented_reference_pixels=correct[target]))
                    observed_labels = labels[ids]
                    if (len(ids) != int(ref.actual) or len(ids) != ends[-1] or
                            len(set(observed_labels) & set(eligible)) != int(ref.reached)):
                        raise ValueError("Archived observation counts disagree")
                    for component, peak in zip(eligible, case["tp"]):
                        available = np.flatnonzero(labels == component)
                        hits = np.flatnonzero(observed_labels == component)
                        best = float(scores[hits].max()) if len(hits) else np.nan
                        detected = peak is not None and peak >= thresholds[arm]
                        lesions.append(dict(slide_id=row.slide_id, challenge_group=row.challenge_group,
                            component=component, policy=arm, candidate_centers=len(available),
                            parent_entered=bool(np.intersect1d(parent[available], parent[ids]).size),
                            hits=len(hits), first_round=int(np.searchsorted(ends, hits[0], side="right")+1) if len(hits) else 0,
                            best_acquired_score=best, peak_score=peak, detected_1fp=detected,
                            best_acquired_above_1fp=bool(best >= thresholds[arm])))
            p, c = POLICIES
            np.testing.assert_array_equal(taken[p][:ends[0]], taken[c][:ends[0]])
            shared, ip, ic = np.intersect1d(taken[p], taken[c], return_indices=True)
            samples.append(dict(slide_id=row.slide_id, stage=row.stage, budget=len(taken[p]), common=len(shared),
                first_round=ends[0], max_shared_logit_difference=float(np.abs(logits[p][ip]-logits[c][ic]).max())))
            if row.stage == "negative":
                for arm, inner in ((p, ip), (c, ic)):
                    shared_pixels = int(foreground[arm][inner].sum())
                    negatives.append(dict(slide_id=row.slide_id, challenge_group=row.challenge_group, policy=arm,
                        shared_tiles=len(inner), exclusive_tiles=len(taken[arm])-len(inner), shared_fp_pixels=shared_pixels,
                        exclusive_fp_pixels=int(foreground[arm].sum())-shared_pixels))
    lesions = pd.DataFrame(lesions)
    for name, vec in (("reached", lesions.hits > 0), ("peak", lesions.peak_score.notna())):
        lesions[name] = vec
    stages = []
    for arm, g in lesions.groupby("policy"):
        flags = {"no_candidate_center": g.candidate_centers.eq(0),
                 "no_acquired_center": g.candidate_centers.gt(0) & ~g.reached,
                 "reached_without_peak": g.reached & ~g.peak,
                 "peak_below_1fp": g.peak & ~g.detected_1fp, "detected_1fp": g.detected_1fp}
        if not np.all(sum(v.astype(int) for v in flags.values()) == 1):
            raise ValueError("Non-exclusive failure attribution")
        stages.append({"policy": arm, "eligible": len(g), **{k: int(v.sum()) for k,v in flags.items()},
            "reached": int(g.reached.sum()), "retained_peak": int(g.peak.sum()), "pooled_1fp_cutoff": thresholds[arm],
            "unreached_same_parent_visited": int((g.parent_entered & ~g.reached).sum()),
            "reached_without_peak_above_cutoff_before_nms": int((g.reached & ~g.peak & g.best_acquired_above_1fp).sum())})
    pairs = []
    for metric in ("parent_entered", "reached", "peak", "detected_1fp"):
        wide = lesions.pivot(index=["slide_id","component"], columns="policy", values=metric)
        a, b = wide.refreshed, wide.coarse
        pairs.append(dict(stage=metric, both=int((a & b).sum()), pmf_only=int((a & ~b).sum()),
                          direct_only=int((~a & b).sum()), neither=int((~a & ~b).sum())))
    curves, attributable, jack = crossed_froc(matches, cohort.challenge_group.to_numpy())
    covered = pd.DataFrame(covered)
    audit = pd.DataFrame(stages).set_index("policy")
    expected = pd.read_csv(STUDY/"froc_curves.csv").query("fp_per_slide == 1").set_index("policy").sensitivity
    np.testing.assert_allclose(audit.detected_1fp / audit.eligible, expected.loc[audit.index], atol=1e-7)
    for name, frame in (("test_lesion_trace", lesions), ("test_funnel", audit.reset_index()), ("test_lesion_pairs", pd.DataFrame(pairs)),
                        ("test_overlap", pd.DataFrame(samples)), ("test_normal_footprint", pd.DataFrame(negatives)),
                        ("test_crossed_scores", curves), ("test_leave_group_out", jack),
                        ("test_focus_pixel_coverage", covered), ("test_focus_size", size_summary(covered, lesions))):
        freeze(OUT/(name+".csv"), frame.to_csv(index=False).encode())
    freeze_json(OUT/"test_audit.json", {"input_prediction_lock": verified["prediction_lock_sha256"],
                "slides": len(cohort), "paired_lesions": len(lesions)//2, **attributable})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        analyze()
