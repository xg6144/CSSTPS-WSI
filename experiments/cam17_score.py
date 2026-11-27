"""Score the locked external predictions, matching detections to eligible individual lesions."""

import json
import math

import h5py
import numpy as np
import openslide
import pandas as pd
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score
from skimage.measure import label, regionprops
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import RATES, froc_inputs, froc_weighted, match_lesions, patient_bootstrap
from .cam17_cohort import EXTERNAL
from .train import atomic_json


def evaluation_components(tumor, dy, dx):
    if not np.any(tumor):
        return np.zeros(tumor.shape, np.int32), []
    expanded = ndimage.distance_transform_edt(~tumor, sampling=(dy, dx)) < 37.5
    components = label(ndimage.binary_fill_holes(expanded), connectivity=2)
    eligible = [r.label for r in regionprops(components, spacing=(dy, dx)) if r.axis_major_length >= 275.]
    return components, eligible


def truth_at_tile_centers(row):
    with h5py.File(row.feature_path) as h:
        meta = json.loads(h.attrs["metadata_json"])
        xy = h["high_xy_level0"][:]
    if row.stage == "negative":
        return np.zeros(len(xy), dtype=int), []
    if row.stage != "micro":
        raise ValueError("Unexpected external class")
    with openslide.OpenSlide(row.mask_path) as mask:
        if mask.dimensions[0] < meta["width"] or mask.dimensions[1] < meta["height"]:
            raise ValueError("Mask does not cover the image")
        level = mask.get_best_level_for_downsample(8. / math.sqrt(meta["mpp_x"] * meta["mpp_y"]))
        ds = mask.level_downsamples[level]
        size = (math.ceil(meta["width"] / ds), math.ceil(meta["height"] / ds))
        values = np.asarray(mask.read_region((0, 0), level, size))[:, :, 0]
    if not np.isin(np.unique(values), [0, 1, 2]).all():
        raise ValueError("Unknown external mask ontology")
    components, eligible = evaluation_components(values == 2, meta["mpp_y"] * ds, meta["mpp_x"] * ds)
    centers = np.floor((xy + 64. / np.array([meta["mpp_x"], meta["mpp_y"]])) / ds).astype(int)
    x, y = centers.T
    valid = (x >= 0) & (x < components.shape[1]) & (y >= 0) & (y < components.shape[0])
    labels = np.zeros(len(xy), dtype=int)
    labels[valid] = components[y[valid], x[valid]]
    return labels, eligible


def cluster_auc(scores, y, weights):
    positive, negative = np.flatnonzero(y), np.flatnonzero(~y)
    delta = scores[:, positive, None] - scores[:, None, negative]
    rank = ((delta > 0) + .5 * (delta == 0)).mean(axis=0)
    wpos, wneg = weights[:, positive], weights[:, negative]
    numerator = ((wpos @ rank) * wneg).sum(1)
    denominator = wpos.sum(1) * wneg.sum(1)
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)


def summarize_slides(readouts, cohort, weights):
    y = cohort.stage.eq("micro").to_numpy()
    result, samples, central = [], {}, {}
    for key, group in readouts.groupby(["regime", "policy", "head"]):
        scores = group.pivot(index="seed", columns="slide_id", values="logit").loc[:, cohort.slide_id].to_numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Missing external classifier prediction")
        data = cluster_auc(scores, y, weights)
        central[key] = np.mean([roc_auc_score(y, z) for z in scores])
        samples[key] = data
        result.append({"regime": key[0], "policy": key[1], "head": key[2], "seeds": len(scores),
                       "auroc": central[key], "lower95": np.nanquantile(data, .025),
                       "upper95": np.nanquantile(data, .975),
                       "auprc": np.mean([average_precision_score(y, z) for z in scores])})
    effects = []
    for regime, head in (("weak", "abmil"), ("weak", "clam"), ("mask7", "clam"), ("mask7", "top3")):
        first, second = (regime, "refreshed", head), (regime, "coverage", head)
        diff = samples[first] - samples[second]
        effects.append({"regime": regime, "head": head, "first": "refreshed", "second": "coverage",
                        "delta": central[first] - central[second], "lower95": np.nanquantile(diff, .025),
                        "upper95": np.nanquantile(diff, .975)})
    return pd.DataFrame(result), pd.DataFrame(effects)


def main():
    cohort = pd.read_csv(EXTERNAL / "cohort.csv").sort_values("slide_id").reset_index(drop=True)
    frozen = json.loads((EXTERNAL / "predictions_lock.json").read_text())
    if set(frozen) != set(cohort.slide_id):
        raise ValueError("External outcomes must be scored after the full cohort is locked")
    lock = sha256_file(EXTERNAL / "model_lock.json")
    policy_names = ("coverage", "static", "refreshed", "full")
    slide_matches = {policy: [] for policy in policy_names}
    readouts, counts = [], []
    for row in cohort.itertuples(index=False):
        file = EXTERNAL / "blind_predictions" / (row.slide_id + ".json")
        if sha256_file(file) != frozen[row.slide_id]:
            raise ValueError("External prediction changed")
        saved = json.loads(file.read_text())
        if saved["lock"] != lock:
            raise ValueError("External model lock changed")
        for record in saved["readouts"]:
            readouts.append({"slide_id": row.slide_id, **record})
        labels, eligible = truth_at_tile_centers(row)
        for policy in policy_names:
            pts = saved["points"][policy]
            eligible_tiles = labels[pts["acquired"]]
            matched = match_lesions(pts["scores"], labels[pts["ids"]], eligible)
            slide_matches[policy].append(matched)
            counts.append({"slide_id": row.slide_id, "patient": row.subject, "center": row.center,
                           "stage": row.stage, "policy": policy, "actual": len(pts["acquired"]),
                           "n": saved["n"], "low": saved["low_tiles"], "eligible_lesions": len(eligible),
                           "lesions_with_observed_center": len(set(eligible_tiles) & set(eligible)),
                           "lesions_with_peak": sum(v is not None for v in matched["tp"]), "peaks": len(pts["ids"])})
    observations = pd.DataFrame(counts)
    observations.to_csv(EXTERNAL / "per_slide_lesions.csv", index=False)
    atomic_json(EXTERNAL / "lesion_matches.json", slide_matches)
    readouts = pd.DataFrame(readouts)
    readouts.to_csv(EXTERNAL / "slide_predictions.csv", index=False)
    weights = patient_bootstrap(cohort.subject, cohort.center)
    uniform = np.ones((1, len(cohort)), dtype=np.float32)
    results, paired, samples, central = [], [], {}, {}
    for policy, observations in slide_matches.items():
        inputs = froc_inputs(observations)
        curve = froc_weighted(inputs, uniform)[0]
        resampled = froc_weighted(inputs, weights)
        samples[policy] = resampled.mean(1)
        central[policy] = float(curve.mean())
        results.append({"policy": policy, "froc": curve.mean(),
                        "lower95": np.nanquantile(samples[policy], .025), "upper95": np.nanquantile(samples[policy], .975),
                        **{f"sensitivity_at_{float(r):g}": float(v) for r, v in zip(RATES, curve)}})
    for baseline in ("coverage", "static", "full"):
        diff = samples["refreshed"] - samples[baseline]
        paired.append({"first": "refreshed", "second": baseline, "delta": central["refreshed"] - central[baseline],
                       "lower95": np.nanquantile(diff, .025), "upper95": np.nanquantile(diff, .975),
                       "valid_replicates": int(np.isfinite(diff).sum())})
    pd.DataFrame(results).to_csv(EXTERNAL / "froc.csv", index=False)
    pd.DataFrame(paired).to_csv(EXTERNAL / "froc_paired.csv", index=False)
    auc, effects = summarize_slides(readouts, cohort, weights)
    auc.to_csv(EXTERNAL / "classification.csv", index=False)
    effects.to_csv(EXTERNAL / "classification_paired.csv", index=False)
    center_rows = []
    for center, group in cohort.groupby("center"):
        for policy, records in slide_matches.items():
            selected = [records[i] for i in group.index]
            value = froc_weighted(froc_inputs(selected), np.ones((1, len(group))))[0].mean()
            center_rows.append({"center": int(center), "slides": len(group), "subjects": group.subject.nunique(),
                                "eligible_lesions": sum(r["lesions"] for r in selected), "policy": policy, "froc": value})
    pd.DataFrame(center_rows).to_csv(EXTERNAL / "froc_centers.csv", index=False)
    atomic_json(EXTERNAL / "result.json", {"model_lock_sha256": lock, "slides": len(cohort),
                "patients": int(cohort.subject.nunique()), "micro": int((cohort.stage == "micro").sum()),
                "eligible_lesions": sum(r["lesions"] for r in slide_matches["refreshed"]), "primary": paired[0],
                "primary_lower_ci_above_zero": bool(paired[0]["lower95"] > 0), "cam16_official_test_used": False})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
