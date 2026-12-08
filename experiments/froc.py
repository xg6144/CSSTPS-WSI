"""Bootstrap weights and FROC operating points shared by the evaluation scripts."""

import numpy as np


def bootstrap_weights(frame, repeats=5000):
    rng = np.random.default_rng(20261119)
    w = np.zeros((repeats + 1, len(frame)), dtype=np.float32)
    w[0] = 1.
    for ids in frame.groupby(["center", "stage"]).indices.values():
        w[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1. / len(ids)), size=repeats)
    return w


def one_fp_threshold(records):
    """Last attainable empirical operating point at <=1 FP/WSI; ties enter together."""
    fp = np.sort(np.asarray([x for r in records for x in r["fp"]], dtype=float))
    tp = [x for r in records for x in r["tp"] if x is not None]
    thresholds = np.r_[np.inf, np.unique(np.r_[fp, tp])[::-1]]
    idx = np.flatnonzero(len(fp) - np.searchsorted(fp, thresholds) <= len(records))[-1]
    return thresholds[idx]


def weighted_sensitivity(cases, weights):
    # Accepting a lesion's best observed score also accepts every tied false peak.
    owners = np.repeat(np.arange(len(cases)), [len(r["tp"]) for r in cases])
    scores = np.array([np.nan if s is None else s for r in cases for s in r["tp"]])
    false_above = []
    for case in cases:
        fp = np.sort(case["fp"])
        false_above.append(len(fp) - np.searchsorted(fp, scores, side="left"))
    rates = np.array([.25, .5, 1., 2., 4., 8.])
    curves = []
    for start in range(0, len(weights), 256):
        w = weights[start:start + 256]
        counts = w @ np.asarray(false_above)
        lesion_weights = w[:, owners]
        denominator = lesion_weights.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            curves.append(np.column_stack([
                (lesion_weights * np.isfinite(scores) *
                 (counts <= rate * w.sum(1)[:, None])).sum(1) / denominator for rate in rates]))
    return np.vstack(curves)
