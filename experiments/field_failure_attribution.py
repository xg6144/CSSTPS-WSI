"""Dissect the locked external results by lesion, observation, score, and segmentation error."""

import json

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions
from pmf.whole_grid_field import child_slots
from .cam17_cohort import EXTERNAL
from .cam17_score import truth_at_tile_centers
from .field_verifier_pilot import OUT
from .whole_grid_data import OUTPUT, normalize, statistics
from .whole_grid_field import load_field


def one_fp_threshold(records):
    """Last attainable empirical operating point at <=1 FP/WSI; ties enter together."""
    fp = np.sort(np.asarray([x for r in records for x in r["fp"]], dtype=float))
    tp = [x for r in records for x in r["tp"] if x is not None]
    thresholds = np.r_[np.inf, np.unique(np.r_[fp, tp])[::-1]]
    idx = np.flatnonzero(len(fp) - np.searchsorted(fp, thresholds) <= len(records))[-1]
    return thresholds[idx]


def cases_and_references(case, known):
    data = {}
    for key, relative in (("original", "blind_predictions"), ("control", "controls/blind")):
        path = EXTERNAL / relative / (case.slide_id + ".json")
        if sha256_file(path) != known[key][case.slide_id]:
            raise ValueError("Changed external prediction")
        data.update(json.loads(path.read_text())["points" if key == "original" else "predictions"])
    return data


@torch.inference_mode()
def collect(frame):
    main = json.loads((EXTERNAL / "predictions_lock.json").read_text())
    other = json.loads((EXTERNAL / "controls/blind_hashes.json").read_text())
    if set(main) != set(frame.slide_id) or set(other) != set(main):
        raise ValueError("Incorrect external cohort")
    field, stats = load_field("mask7", "cpu"), statistics("cpu")
    lesions, overlap, matches = [], [], {}
    for row in frame.itertuples(index=False):
        labels, eligible = truth_at_tile_centers(row)
        policies = cases_and_references(row, {"original": main, "control": other})
        with h5py.File(row.feature_path) as h:
            grid = h["high_grid_rc"][:]
            parents = h["parent_indices"][:]
            low = normalize(h["low_features"][:], "low", stats)
        parent = torch.as_tensor(parents)
        child, tail, _ = field(low, parent, torch.as_tensor(child_slots(grid)).long())
        priority = (.5 * child + .5 * tail[parent]).numpy()
        ordered = np.sort(priority)
        ref = np.asarray(policies["refreshed"]["acquired"])
        for policy, data in policies.items():
            actual = np.asarray(data["acquired"], dtype=int)
            match = match_lesions(data["scores"], labels[data["ids"]], eligible)
            matches.setdefault(policy, []).append(match)
            common = len(np.intersect1d(ref, actual))
            overlap.append({"slide_id": row.slide_id, "center": row.center, "policy": policy,
                            "reads": len(actual), "shared_with_pmf": common,
                            "share_of_pmf_budget": common / len(ref),
                            "jaccard": common / (len(actual) + len(ref) - common)})
            if not eligible:
                continue
            tree = cKDTree(grid[actual])
            for component, score in zip(eligible, match["tp"]):
                available = np.flatnonzero(labels == component)
                hits = np.flatnonzero(labels[actual] == component)
                nearest = float(tree.query(grid[available], k=1)[0].min()) if len(available) else np.nan
                best = (1 + len(ordered) - np.searchsorted(ordered, priority[available].max(), side="right")
                        if len(available) else np.nan)
                lesions.append({"slide_id": row.slide_id, "patient": row.subject, "center": row.center,
                                "component": component, "policy": policy, "grid_centers": len(available),
                                "observed_centers": len(hits), "pmf_prior_best_top_pct": 100 * best / len(grid),
                                "nearest_observed_center_um": 128. * nearest,
                                "observed_a_parent": bool(np.intersect1d(parents[available], parents[actual]).size),
                                "first_hit_read": int(hits[0]) + 1 if len(hits) else None, "peak_score": score})
    return pd.DataFrame(lesions), pd.DataFrame(overlap), matches


def detection_results(frame, lesions, matches):
    base = pd.read_csv(EXTERNAL / "froc.csv").set_index("policy")
    ctrl = pd.read_csv(EXTERNAL / "controls/paired.csv").query("measure == 'froc'").set_index("control")
    steps, false, influence = [], [], []
    jackknife = {}
    for policy, records in matches.items():
        threshold = one_fp_threshold(records)
        sel = lesions.policy == policy
        lesions.loc[sel, "detected_at_one_fp"] = (lesions.loc[sel, "peak_score"] >= threshold)
        data = lesions[sel]
        hit = data.observed_centers > 0
        peak = data.peak_score.notna()
        detected = data.peak_score >= threshold
        if (peak & ~hit).any():
            raise ValueError("Predicted a peak outside the observed footprint")
        inputs = froc_inputs(records)
        curve = froc_weighted(inputs, np.ones((1, len(frame))))[0]
        if not np.isclose(curve[2], detected.mean()):
            raise ValueError("One-FP threshold disagrees with original scorer")
        expected = base.loc[policy, "froc"] if policy in base.index else ctrl.loc[policy, "comparator"]
        if not np.isclose(curve.mean(), expected):
            raise ValueError("Frozen policy FROC not reproduced")
        steps.append({"policy": policy, "eligible": len(data), "reached": int(hit.sum()), "any_peak": int(peak.sum()),
                      "detected_at_one_fp": int(detected.sum()), "unreached": int((~hit).sum()),
                      "reached_no_peak": int((hit & ~peak).sum()), "peak_below_threshold": int((peak & ~detected).sum()),
                      "descriptive_threshold": threshold, "froc": float(expected)})
        for row, record in zip(frame.itertuples(index=False), records):
            false.append({"slide_id": row.slide_id, "patient": row.subject, "center": row.center, "stage": row.stage,
                          "policy": policy, "fp_at_pooled_one_fp": int((np.asarray(record["fp"]) >= threshold).sum())})
        people = sorted(frame.subject.unique())
        weights = np.array([frame.subject.ne(subject) for subject in people], dtype=np.float32)
        jackknife[policy] = froc_weighted(inputs, weights).mean(1)
    for k, v in jackknife.items():
        for patient, delta, score in zip(people, jackknife["refreshed"] - v, v):
            influence.append({"patient_excluded": patient, "comparator": k,
                              "comparator_froc": score, "pmf_minus_comparator": delta})
    ordered = ["policy", "eligible", "reached", "any_peak", "detected_at_one_fp", "unreached",
               "reached_no_peak", "peak_below_threshold", "descriptive_threshold", "froc"]
    pd.DataFrame(steps)[ordered].to_csv(OUT / "external_detection_stages.csv", index=False)
    pd.DataFrame(false).to_csv(OUT / "external_false_peaks.csv", index=False)
    pd.DataFrame(influence).to_csv(OUT / "external_leave_one_patient_out.csv", index=False)
    lesions.to_csv(OUT / "external_lesion_audit.csv", index=False)


def segmentation_errors():
    raw = pd.read_csv(EXTERNAL / "segmentation/per_slide.csv")
    rows = raw[raw.stage == "micro"].copy()
    rows["unobserved_fn"] = rows.total_gt - rows.observed_gt
    rows["observed_fn"] = rows.observed_gt - rows.tp
    rows["fp_pixels"] = rows.foreground - rows.tp
    rows["precision"] = rows.tp / rows.foreground.replace(0, np.nan)
    rows["perfect_observed_dice_ceiling"] = 2 * rows.observed_gt / (rows.total_gt + rows.observed_gt)
    rows["remove_fp_only_oracle_dice"] = 2 * rows.tp / (rows.tp + rows.total_gt)
    if (rows[["unobserved_fn", "observed_fn", "fp_pixels"]] < 0).any().any():
        raise ValueError("Inconsistent foreground counts")
    np.testing.assert_allclose(2 * rows.tp / (rows.foreground + rows.total_gt), rows.whole_dice)
    rows.to_csv(OUT / "external_segmentation_errors.csv", index=False)
    site = raw.groupby(["policy", "center", "stage"]).agg(slides=("slide_id", "size"),
        mean_fp_mm2=("fp_square_mm", "mean"), whole_dice=("whole_dice", "mean"),
        tumor_fraction_observed=("tumor_fraction_observed", "mean"))
    site.to_csv(OUT / "external_segmentation_centers.csv")


def weak_classification():
    scores = pd.read_csv(OUTPUT / "development_predictions.csv")
    scores = scores.query("architecture == 'clam' and trained == view and view in ['refreshed','coverage']")
    reach = pd.read_csv(OUTPUT / "tile_reach.csv").query("regime == 'weak' and budget == 10")
    rows = []
    for (role, policy), group in scores.groupby(["role", "view"]):
        for stage in ("micro", "macro"):
            examples = group[group.lesion_class.isin(("negative", stage))]
            auc = [roc_auc_score(v.binary_label, v.logit) for _, v in examples.groupby("seed")]
            tile = reach[(reach.policy == policy) & (reach.role == role) & (reach.lesion_class == stage)]
            rows.append({"role": role, "policy": policy, "positive_stage": stage, "seed_mean_auroc": np.mean(auc),
                         "seeds": len(auc), "positive_slides": len(tile), "positive_slides_reached": tile.hit.sum(),
                         "tumor_tiles_ge_ten_pct": tile.found_tiles.sum()})
    pd.DataFrame(rows).to_csv(OUT / "zero_mask_classification.csv", index=False)


def main():
    torch.set_num_threads(2)
    frame = pd.read_csv(EXTERNAL / "cohort.csv").sort_values("slide_id").reset_index(drop=True)
    lesions, overlap, matches = collect(frame)
    detection_results(frame, lesions, matches)
    overlap.to_csv(OUT / "external_overlap.csv", index=False)
    segmentation_errors()
    weak_classification()


if __name__ == "__main__":
    main()
