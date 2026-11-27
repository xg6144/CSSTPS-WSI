"""Point detections and patient-clustered, stepwise lesion FROC."""

import numpy as np


RATES = np.array([.25, .5, 1., 2., 4., 8.])


def peak_indices(grid, actual_indices, logits, radius=2, maximum=128):
    """Greedy Euclidean NMS in units of 128-micron tiles, only at observed positions."""
    grid, ids, logits = np.asarray(grid), np.asarray(actual_indices), np.asarray(logits)
    if len(ids) != len(logits) or len(np.unique(ids)) != len(ids) or not np.isfinite(logits).all():
        raise ValueError("Peak extraction requires unique observations and finite observed scores")
    order = np.lexsort((ids, -logits))
    blocked = set()
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)
               if dy * dy + dx * dx <= radius * radius]
    selected = []
    for pos in order:
        y, x = map(int, grid[ids[pos]])
        if (y, x) in blocked:
            continue
        selected.append(pos)
        blocked.update((y + dy, x + dx) for dy, dx in offsets)
        if len(selected) == maximum:
            break
    return np.asarray(selected, dtype=np.int64)


def match_lesions(confidence, labels, eligible):
    """One score per eligible lesion. A coordinate on an excluded component is ignored."""
    confidence = np.asarray(confidence, dtype=float)
    labels = np.asarray(labels)
    eligible = np.asarray(eligible)
    if labels.shape != confidence.shape or not np.isfinite(confidence).all():
        raise ValueError("Invalid detection observations")
    hit = [float(np.max(confidence[labels == lesion])) if np.any(labels == lesion) else None for lesion in eligible]
    return {"tp": hit, "fp": confidence[labels == 0].tolist(), "lesions": len(eligible)}


def froc_inputs(rows):
    """Cumulative TP/FP counts per slide, including an always-empty first threshold."""
    detected = [np.asarray([v for v in row["tp"] if v is not None], dtype=float) for row in rows]
    false = [np.asarray(row["fp"], dtype=float) for row in rows]
    values = np.unique(np.concatenate(detected + false))
    thresholds = np.r_[np.inf, values[::-1]]

    def cumulative(values_by_slide):
        return np.array([len(v) - np.searchsorted(np.sort(v), thresholds, side="left")
                         for v in values_by_slide], dtype=np.float32)

    return cumulative(detected), cumulative(false), np.array([row["lesions"] for row in rows], dtype=np.float32)


def froc_weighted(inputs, weights):
    tp, fp, lesions = inputs
    weights = np.asarray(weights, dtype=np.float32)
    curves = []
    for start in range(0, len(weights), 128):
        w = weights[start:start + 128]
        total_fp = w @ fp
        total_tp = w @ tp
        number_slides = w.sum(1)
        number_lesions = w @ lesions
        values = []
        for rate in RATES:
            last_valid = (total_fp <= rate * number_slides[:, None]).sum(1) - 1
            hits = total_tp[np.arange(len(w)), last_valid]
            values.append(np.divide(hits, number_lesions, out=np.full(len(w), np.nan), where=number_lesions > 0))
        curves.append(np.stack(values, axis=1))
    return np.concatenate(curves)


def patient_bootstrap(subjects, centers, repetitions=10000, seed=20261119):
    subjects, centers = np.asarray(subjects), np.asarray(centers)
    rng = np.random.default_rng(seed)
    weights = np.zeros((repetitions, len(subjects)), dtype=np.float32)
    if any(len(np.unique(centers[subjects == s])) != 1 for s in np.unique(subjects)):
        raise ValueError("Same patient is listed under multiple centers")
    for center in np.unique(centers):
        indices = np.flatnonzero(centers == center)
        people, inverse = np.unique(subjects[indices], return_inverse=True)
        counts = rng.multinomial(len(people), np.full(len(people), 1 / len(people)), size=repetitions)
        weights[:, indices] = counts[:, inverse]
    return weights
