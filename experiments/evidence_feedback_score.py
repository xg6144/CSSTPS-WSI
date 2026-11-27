"""Score sealed CAMELYON16 observations, separating detection from acquisition effects."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import RATES, froc_inputs, froc_weighted, match_lesions, peak_indices
from .cam17plus_cohort import freeze, freeze_json
from .evidence_feedback import OUT, PREDICTIONS, ROUTES
from .field_failure_attribution import one_fp_threshold
from .field_segmentation_score import tile_counts
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import STUDY
from .focus_rank_predict import verify_lock
from .focus_rank_score import SMALL_MM2, ratio, reference
from .replay_cam17plus_froc import weighted_sensitivity


READOUTS = ("verifier", "fused")
CONTRASTS = [
    ("static_fused", "static_verifier"), ("adaptive_verifier", "static_verifier"),
    ("adaptive_fused", "static_fused"), ("adaptive_fused", "static_verifier"),
    ("adaptive_fused", "adaptive_verifier"), ("adaptive_fused", "shuffled_fused"),
    ("adaptive_fused", "regional_feedback_fused"), ("adaptive_fused", "direct_fused"),
    ("adaptive_fused", "direct_verifier"), ("direct_fused", "direct_verifier"),
    ("shuffled_fused", "static_fused"),
]


def score_slides(frame, prediction_lock):
    slides, lesions, cases = [], [], {}
    for row in frame.itertuples(index=False):
        path = PREDICTIONS/(row.slide_id+".npz")
        if sha256_file(path) != prediction_lock["files"][row.slide_id]:
            raise ValueError("Changed development prediction")
        with np.load(path) as z:
            grid, union, meta = z["grid"], z["union"], json.loads(z["metadata"].item())
            truth, labels, eligible, areas = reference(row, grid, meta, None)
            pred, seen, tp = tile_counts(z["bits"], grid[union], truth, (meta["height_um"], meta["width_um"]))
            signals, fused = z["signals"][:, 0], z["fused"]
            total = int(truth.sum()) if truth is not None else 0
            small = np.asarray([areas[f] <= SMALL_MM2 for f in eligible], bool)
            static = z["static"]
            static_regions = {tuple(rc) for rc in grid[static]//4}
            for route in ROUTES:
                ids, source = z[route], z[route+"_source"]
                ix = np.searchsorted(union, ids)
                np.testing.assert_array_equal(union[ix], ids)
                nearby = source >= 0
                crossed = (grid[ids[nearby]]//4 != grid[source[nearby]]//4).any(axis=1)
                observed = np.array([np.count_nonzero(labels[ids] == f) for f in eligible], int)
                foreground, intersection = int(pred[ix].sum()), int(tp[ix].sum())
                slides.append(dict(role=row.role, slide_id=row.slide_id, center=row.center, stage=row.stage,
                    route=route, candidates=len(grid), reads=len(ids), local_reads=int(nearby.sum()),
                    across_regions=int(crossed.sum()), swapped=len(np.setdiff1d(ids, static)),
                    new_regions=len({tuple(rc) for rc in grid[ids]//4} - static_regions),
                    lesions=len(eligible), reached=int((observed > 0).sum()), small=int(small.sum()),
                    small_reached=int((observed[small] > 0).sum()), total_tumor=total, seen=int(seen[ix].sum()),
                    dice=2*intersection/(total+foreground) if total else np.nan,
                    fp_mm2=(foreground-intersection)*64e-6))
                for head, raw in zip(READOUTS, (signals, fused)):
                    scores = raw[ix]
                    peaks = peak_indices(grid, ids, scores)
                    case = match_lesions(scores[peaks], labels[ids[peaks]], eligible)
                    arm = route+"_"+head
                    cases[row.slide_id, arm] = case
                    for focus, hit, count, is_small in zip(eligible, case["tp"], observed, small):
                        lesions.append(dict(role=row.role, slide_id=row.slide_id, center=row.center,
                            component=focus, area_mm2=areas[focus], small=bool(is_small), arm=arm,
                            observed_centers=count, reached=bool(count), peak=hit))
    return pd.DataFrame(slides), pd.DataFrame(lesions), cases


def paired_counts(role, lesions, a, b):
    result = []
    for subgroup, subset in (("all", lesions), ("small", lesions[lesions.small])):
        for event in ("reached", "detected_1fp", "detected_fixed"):
            per_focus = subset.pivot(index=["slide_id", "component"], columns="arm", values=event)
            left, right = per_focus[a].astype(bool), per_focus[b].astype(bool)
            result.append(dict(role=role, first=a, second=b, subgroup=subgroup, event=event,
                both=int((left & right).sum()), gained=int((left & ~right).sum()),
                lost=int((~left & right).sum()), neither=int((~left & ~right).sum())))
    return result


def summarize(frame, slides, lesions, cases):
    fixed = {}
    summaries, differences, counts, curves = [], [], [], []
    for role in ("dev44", "dev54"):
        group = frame[frame.role.eq(role)].reset_index(drop=True)
        w = bootstrap_weights(group)
        positive = group.stage.eq("micro").to_numpy()
        estimates = {}
        for route in ROUTES:
            rows = slides[slides.route.eq(route)].set_index("slide_id").loc[group.slide_id]
            for head in READOUTS:
                arm = route+"_"+head
                records = [cases[sid,arm] for sid in group.slide_id]
                sel = lesions.role.eq(role) & lesions.arm.eq(arm)
                operating = one_fp_threshold(records)
                if role == "dev44":
                    fixed[arm] = operating
                lesions.loc[sel,"detected_1fp"] = lesions.loc[sel, "peak"].ge(operating)
                lesions.loc[sel,"detected_fixed"] = lesions.loc[sel, "peak"].ge(fixed[arm])
                focus = lesions[sel]
                small = focus[focus.small]
                small_scores = small.groupby("slide_id").peak.agg(list).to_dict()
                subrecords = [dict(tp=small_scores.get(sid, []), fp=r["fp"], lesions=len(small_scores.get(sid, [])))
                              for sid,r in zip(group.slide_id,records)]
                curve = weighted_sensitivity(records, w)
                small_curve = weighted_sensitivity(subrecords, w)
                np.testing.assert_allclose(curve[0], froc_weighted(froc_inputs(records),w[:1])[0], atol=1e-7)
                np.testing.assert_allclose(curve[0,2], focus.detected_1fp.astype(bool).mean(), atol=1e-7)
                np.testing.assert_allclose(small_curve[0,2], small.detected_1fp.astype(bool).mean(), atol=1e-7)
                fp_fixed = sum(int((np.asarray(r["fp"]) >= fixed[arm]).sum()) for r in records)
                metrics = dict(froc=curve.mean(1), sensitivity_1fp=curve[:,2], small_sensitivity_1fp=small_curve[:,2],
                    reach=ratio(w@rows.reached.to_numpy(), w@rows.lesions.to_numpy()),
                    small_reach=ratio(w@rows.small_reached.to_numpy(), w@rows.small.to_numpy()),
                    dice=ratio(w[:,positive]@rows.dice.to_numpy()[positive], w[:,positive].sum(1)),
                    observed_tumor_fraction=ratio(w@rows.seen.to_numpy(), w@rows.total_tumor.to_numpy()),
                    negative_fp_mm2=ratio(w[:,~positive]@rows.fp_mm2.to_numpy()[~positive], w[:,~positive].sum(1)))
                estimates[arm] = metrics
                summaries.append(dict(role=role, arm=arm, slides=len(group), lesions=len(focus), small=len(small),
                    reached=rows.reached.sum(), small_reached=rows.small_reached.sum(), reads=rows.reads.sum(),
                    detected_1fp=int(focus.detected_1fp.sum()), small_detected_1fp=int(small.detected_1fp.sum()),
                    empirical_threshold=operating, dev35_threshold=fixed[arm], detected_fixed=int(focus.detected_fixed.sum()),
                    fixed_false_positives=fp_fixed, fixed_fp_per_slide=fp_fixed/len(group),
                    **{k:v[0] for k,v in metrics.items()}))
                curves.extend(dict(role=role,arm=arm,fp_per_slide=rate,sensitivity=value)
                              for rate,value in zip(RATES,curve[0]))
        for first,second in CONTRASTS:
            for metric, samples in estimates[first].items():
                delta = samples-estimates[second][metric]
                lo,hi = np.nanquantile(delta[1:], [.025,.975])
                differences.append(dict(role=role, first=first, second=second, metric=metric, delta=delta[0],
                    lower95=lo, upper95=hi, finite_draws=int(np.isfinite(delta[1:]).sum())))
            counts.extend(paired_counts(role, lesions[lesions.role.eq(role)], first, second))
    return pd.DataFrame(summaries), pd.DataFrame(differences), pd.DataFrame(counts), pd.DataFrame(curves)


def main():
    sealed = json.loads((OUT/"prediction_lock.json").read_text())
    frame = development().sort_values("slide_id")
    if sealed["model"] != verify_lock(OUT/"design.json") or set(sealed["files"]) != set(frame.slide_id):
        raise ValueError("Model or evaluation population mismatch")
    slides, lesions, matches = score_slides(frame, sealed)
    summary, effects, counts, curves = summarize(frame, slides, lesions, matches)
    original = pd.read_csv(STUDY/"summary.csv").set_index(["role","arm"])
    for route, baseline in (("static", "enriched_focus_pmf"), ("direct", "enriched_direct")):
        for row in summary[summary.arm.eq(route+"_verifier")].itertuples(index=False):
            old = original.loc[(row.role,baseline)]
            np.testing.assert_allclose([row.froc,row.dice,row.negative_fp_mm2,row.reached,row.detected_1fp],
                old[["froc","dice","negative_fp_mm2","reached","detected_1fp"]].to_numpy(float), atol=1e-6)
    assets = dict(summary=summary, paired=effects, paired_foci=counts, per_slide=slides,
                  per_lesion=lesions, froc_curves=curves)
    for name, table in assets.items():
        freeze(OUT/(name+".csv"), table.to_csv(index=False).encode())
    freeze_json(OUT/"evaluation.json", dict(input_sha=sha256_file(OUT/"prediction_lock.json"),
        evaluator_sha=sha256_file(Path(__file__)), slides=len(frame), routes=len(ROUTES), readouts=len(READOUTS),
        tables={name:sha256_file(OUT/(name+".csv")) for name in assets}))
    print(summary[["role","arm","reads","reached","detected_1fp","froc","detected_fixed","fixed_fp_per_slide"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
