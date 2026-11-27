"""One-step acquisition orders from predicted evidence and spatial coverage."""

import numpy as np


METHODS = ("random", "uniform", "risk", "uncertainty", "mixture")


def coverage_order(coordinates, seed):
    xy = np.asarray(coordinates, dtype=float)[:, :2]
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Finite two-dimensional positions required")
    if not len(xy):
        return np.zeros(0, dtype=np.int64)
    selected = np.zeros(len(xy), dtype=bool)
    distance = np.full(len(xy), np.inf)
    current = int(np.random.default_rng(seed).integers(len(xy)))
    result = []
    for _ in range(len(xy)):
        result.append(current)
        selected[current] = True
        distance = np.minimum(distance, ((xy - xy[current]) ** 2).sum(1))
        distance[selected] = -np.inf
        current = int(np.argmax(distance))
    return np.asarray(result, dtype=np.int64)


def acquisition_order(risk, uncertainty, coordinates, method, seed):
    """Return a unique, nested order. No actual query feature/label is accepted.

    Risk is an uncalibrated weak-teacher score; uncertainty is ensemble disagreement.
    Neither quantity is a certified lesion-miss probability.
    """
    if method not in METHODS:
        raise ValueError("Unknown acquisition method")
    risk, uncertainty = np.asarray(risk), np.asarray(uncertainty)
    if risk.ndim != 1 or uncertainty.shape != risk.shape or len(coordinates) != len(risk):
        raise ValueError("Scores and positions must describe the same candidate set")
    if not np.isfinite(risk).all() or not np.isfinite(uncertainty).all():
        raise ValueError("Scores must be finite")
    n = len(risk)
    if method == "random":
        return np.random.default_rng(seed).permutation(n)
    if method == "uniform":
        return coverage_order(coordinates, seed)
    score = risk if method == "risk" else uncertainty
    if method != "mixture":
        return np.argsort(-score, kind="stable")
    queues = [np.argsort(-risk, kind="stable"), np.argsort(-uncertainty, kind="stable"), coverage_order(coordinates, seed)]
    cursor, seen, result = [0, 0, 0], np.zeros(n, dtype=bool), []
    cycle = (0, 0, 0, 1, 2)
    while len(result) < n:
        for source in cycle:
            while cursor[source] < n and seen[queues[source][cursor[source]]]:
                cursor[source] += 1
            if cursor[source] == n:
                continue
            item = int(queues[source][cursor[source]])
            result.append(item)
            seen[item] = True
            cursor[source] += 1
            if len(result) == n:
                break
    return np.asarray(result, dtype=np.int64)
