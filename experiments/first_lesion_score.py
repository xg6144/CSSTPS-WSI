"""Score independently budgeted policies and recall-constrained dense adaptation."""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import RATES, froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.lesion_search import round_sizes
from .cam17_score import cluster_auc, truth_at_tile_centers
from .field_segmentation_score import tile_counts, whole_truth
from .field_verifier_pilot import OUT as PILOT, bootstrap_weights, development
from .first_lesion import BUDGETS, POLICIES, STUDY
from .first_lesion_dense import DENSE
from .report_field_error_audit import direct_froc
from .train import atomic_json


def prediction_lock(frame):
    files = [STUDY / "protocol.json", STUDY / "fit_lock.json", DENSE / "lock.json"]
    source = Path(__file__).parent
    files += [source / n for n in ("first_lesion.py", "first_lesion_dense.py", "first_lesion_score.py")]
    files += [source.parent / "pmf/lesion_search.py"]
    for folder in (STUDY / "traces", DENSE / "predictions"):
        paths = sorted(folder.glob("*.npz"))
        if {p.stem for p in paths} != set(frame.slide_id):
            raise ValueError(f"Incomplete prediction set in {folder}")
        files += paths
    hashes = {str(p.relative_to(source.parent)): sha256_file(p) for p in files}
    path = STUDY / "prediction_lock.json"
    if path.exists() and json.loads(path.read_text()) != hashes:
        raise ValueError("Predictions or scoring inputs changed")
    if not path.exists():
        atomic_json(path, hashes)
    return sha256_file(path)


def first_hits(observed_labels, eligible, sizes):
    """Return one-based first read and the cumulative reads at its batch completion."""
    ids = np.asarray(observed_labels)
    ends = np.cumsum(sizes)
    if len(ids) != ends[-1]:
        raise ValueError("Trajectory and round lengths disagree")
    first = np.full(len(eligible), -1, dtype=int)
    completion = np.full_like(first, -1)
    for i, lesion in enumerate(eligible):
        positions = np.flatnonzero(ids == lesion)
        if positions.size:
            first[i] = positions[0] + 1
            completion[i] = ends[np.searchsorted(ends, first[i])]
    return first, completion


def score_cases(frame):
    matches, counts, lesions, dense_rows = {}, [], [], []
    pixel_replays = 0
    for row in frame.itertuples(index=False):
        labels, eligible = truth_at_tile_centers(row)
        with h5py.File(row.feature_path) as h:
            grid = h["high_grid_rc"][:]
            meta = json.loads(h.attrs["metadata_json"])
        truth, _ = whole_truth(row, meta)
        total = int(truth.sum()) if truth is not None else 0
        common = {"role": row.role, "slide_id": row.slide_id, "center": row.center, "stage": row.stage}
        with np.load(STUDY / "traces" / (row.slide_id + ".npz")) as tr:
            for budget in BUDGETS:
                sizes = round_sizes(len(grid), budget)
                for policy in POLICIES:
                    k = f"{policy}_{budget}"
                    ids, scores = tr[k+"_ids"], tr[k+"_scores"]
                    if len(ids) != len(np.unique(ids)) or len(ids) != sum(sizes) or not np.isfinite(scores).all():
                        raise ValueError("Invalid selected tile scores")
                    first, done = first_hits(labels[ids], eligible, sizes)
                    reached = first > 0
                    peaks = peak_indices(grid, ids, scores)
                    m = match_lesions(scores[peaks], labels[ids[peaks]], eligible)
                    if sum(v is not None for v in m["tp"]) > reached.sum():
                        raise ValueError("Detection outside the acquired footprint")
                    matches[row.slide_id, budget, policy] = m
                    prefix = dict(**common, policy=policy, budget=budget)
                    counts.append(dict(**prefix, reads=len(ids), candidates=len(grid), lesions=len(eligible),
                        reached=int(reached.sum()), discovered_area=float((1 - done[reached] / len(ids)).sum()),
                        top3=float(np.sort(scores.clip(-18, 18))[-3:].mean())))
                    lesions.extend(dict(**prefix, component=comp, first_read=int(f), round_end=int(c),
                                       read_fraction=f/len(ids) if f > 0 else np.nan)
                                   for comp, f, c in zip(eligible, first, done))
            with np.load(DENSE / "predictions" / (row.slide_id + ".npz")) as new, np.load(
                    PILOT / "development_predictions" / (row.slide_id + ".npz")) as previous:
                ids = new["ids"]
                previous_ids = previous["ids"]
                same, a, b = np.intersect1d(ids, previous_ids, return_indices=True)
                np.testing.assert_array_equal(new["original"][a], previous["bits"][b])
                pixel_replays += len(same)
                for decoder in ("original", "hard_cal", "random_cal", "hard_half", "random_half"):
                    pred, seen, overlap = tile_counts(new[decoder], grid[ids], truth, (meta["height_um"], meta["width_um"]))
                    for policy in ("refreshed", "first_lesion"):
                        pick = tr[policy + "_10_ids"]
                        pos = np.searchsorted(ids, pick)
                        np.testing.assert_array_equal(ids[pos], pick)
                        tp, fp = int(overlap[pos].sum()), int((pred[pos] - overlap[pos]).sum())
                        dense_rows.append(dict(**common, policy=policy, decoder=decoder, reads=len(pick), tp=tp, fp=fp,
                            observed_gt=int(seen[pos].sum()), total_gt=total, fp_mm2=fp*64e-6,
                            dice=2*tp/(total+tp+fp) if total else np.nan))
    return matches, pd.DataFrame(counts), pd.DataFrame(lesions), pd.DataFrame(dense_rows), pixel_replays


def contrast_records(role, left, right, first, second, **info):
    rows = []
    for metric, values in first.items():
        change = values - second[metric]
        low, high = np.nanquantile(change[1:], [.025, .975])
        rows.append(dict(role=role, first=left, second=right, metric=metric,
                         delta=change[0], lower95=low, upper95=high, **info))
    return rows


def detection_tables(frame, counts, case_matches):
    rows, deltas, errors = [], [], []
    for role, sub in frame.groupby("role"):
        w = bootstrap_weights(sub.reset_index(drop=True))
        positive = sub.stage.eq("micro").to_numpy()
        for budget in BUDGETS:
            samples = {}
            for policy in POLICIES:
                obs = counts[(counts.budget == budget) & (counts.policy == policy)].set_index("slide_id").loc[sub.slide_id]
                records = [case_matches[sid, budget, policy] for sid in sub.slide_id]
                curve = froc_weighted(froc_inputs(records), w)
                separate = direct_froc([(np.asarray([float("-inf") if t is None else t for t in r["tp"]]),
                                        np.asarray(r["fp"])) for r in records])
                errors.append(float(np.max(np.abs(curve[0] - separate))))
                denom = w @ obs.lesions.to_numpy()
                stats = {"first_hit": (w @ obs.reached.to_numpy()) / denom,
                    "discovery_area": (w @ obs.discovered_area.to_numpy()) / denom,
                    "positive_slide_reach": (w @ (obs.reached.to_numpy() > 0)) / w[:, positive].sum(1),
                    "sensitivity_at_1fp": curve[:, list(RATES).index(1.)], "froc": curve.mean(1),
                    "detector_auroc": cluster_auc(obs.top3.to_numpy()[None], positive, w)}
                samples[policy] = stats
                rows.append(dict(role=role, budget=budget, policy=policy, slides=len(obs),
                            positives=int(positive.sum()), lesions=int(obs.lesions.sum()), reached=int(obs.reached.sum()),
                            total_reads=int(obs.reads.sum()), **{k:v[0] for k,v in stats.items()}))
            for comp in ("refreshed", "coarse", "any_lesion", "diverse", "coverage"):
                deltas.extend(contrast_records(role, "first_lesion", comp, samples["first_lesion"], samples[comp],
                                              budget=budget))
    if max(errors) > 1e-6:
        raise ValueError("Brute-force FROC and original evaluator differ")
    return pd.DataFrame(rows), pd.DataFrame(deltas), max(errors)


def dense_tables(frame, dense):
    rows, effects = [], []
    for role, sub in frame.groupby("role"):
        w = bootstrap_weights(sub.reset_index(drop=True))
        pos = sub.stage.eq("micro").to_numpy()
        for policy in ("refreshed", "first_lesion"):
            sampled = {}
            for decoder,g in dense[dense.policy == policy].groupby("decoder"):
                obs = g.set_index("slide_id").loc[sub.slide_id]
                stats = {"pixel_recall": (w @ obs.tp.to_numpy()) / (w @ obs.total_gt.to_numpy()),
                         "whole_dice": (w[:, pos] @ obs.dice.to_numpy()[pos]) / w[:, pos].sum(1),
                         "normal_fp_mm2": (w[:, ~pos] @ obs.fp_mm2.to_numpy()[~pos]) / w[:, ~pos].sum(1)}
                sampled[decoder] = stats
                rows.append(dict(role=role, budget=10, policy=policy, decoder=decoder,
                                 **{k:v[0] for k,v in stats.items()}))
            for left, right in (("hard_cal", "original"), ("random_cal", "original"), ("hard_cal", "random_cal"),
                                ("hard_half", "original"), ("hard_cal", "hard_half")):
                effects.extend(contrast_records(role, left, right, sampled[left], sampled[right], policy=policy))
    return pd.DataFrame(rows), pd.DataFrame(effects)


def main():
    frame = development()
    lock = prediction_lock(frame)
    m, c, lesions, dense, replay = score_cases(frame)
    det, delta, error = detection_tables(frame, c, m)
    seg, seg_delta = dense_tables(frame, dense)
    for name, df in (("acquisitions_per_slide", c), ("first_hits_per_lesion", lesions), ("dense_per_slide", dense),
                     ("detection_summary", det), ("detection_paired", delta),
                     ("dense_summary", seg), ("dense_paired", seg_delta)):
        df.to_csv(STUDY / (name + ".csv"), index=False)
    original = pd.read_csv(PILOT / "pilot_summary.csv").query("arm == 'hard_tile'")
    for row in original.itertuples(index=False):
        v = det.query("role == @row.role and policy == @row.policy and budget == 10").iloc[0]
        np.testing.assert_allclose([v.froc, v.sensitivity_at_1fp, v.detector_auroc],
                                   [row.froc, row.sensitivity_one_fp, row.top3_auroc], atol=1e-6)
    comparison = seg_delta.query("policy == 'refreshed' and first == 'hard_cal' and second == 'original'")
    accept = (comparison.query("metric == 'normal_fp_mm2'").delta.lt(0).all() and
              comparison.query("metric == 'pixel_recall'").delta.ge(0).all())
    atomic_json(STUDY / "evaluation.json", {"prediction_lock": lock, "development_slides":len(frame),
                "distinct_trajectories": len(c), "dense_case_arms":len(dense), "replayed_original_dense_tiles":replay,
                "brute_force_froc_max_error":error, "dense_development_criterion_met":bool(accept),
                "official_test_or_external_cohort_used":False})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
