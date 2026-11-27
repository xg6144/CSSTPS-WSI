"""Combine acquired tile and pixel evidence, and use it to choose subsequent neighborhoods."""

import numpy as np
import torch
from scipy.spatial import cKDTree


def local_tumor_logit(probabilities):
    """Use the most suspicious 16 eight-micron pixels in each acquired 128-micron tile."""
    if probabilities.ndim != 3 or probabilities.shape[1:] != (16, 16):
        raise ValueError("Expected 16 by 16 tumor probabilities for each acquired tile")
    local = probabilities.flatten(1).topk(16, dim=1).values.mean(dim=1)
    return torch.logit(local.clamp(1e-5, 1. - 1e-5))


def fuse_evidence(signals, calibration):
    values = np.asarray(signals, dtype=np.float64)
    median = np.asarray(calibration["median"])
    scale = np.asarray(calibration["q99"]) - median
    if values.ndim != 2 or values.shape[1] != 2 or np.any(scale <= 0):
        raise ValueError("Expected two signals and two positive calibration scales")
    return ((values - median) / scale).mean(axis=1)


def _nearby(tree, grid, observed, scores, threshold, available, priority_rank, quota):
    triggered = np.flatnonzero(scores > threshold)
    if not quota or not len(triggered):
        return np.empty(0, int), np.empty(0, int)
    neighborhoods = tree.query_ball_point(grid[observed[triggered]], r=3.)
    source_positions = np.repeat(triggered, [len(a) for a in neighborhoods])
    targets = np.concatenate(neighborhoods).astype(int, copy=False)
    keep = available[targets]
    targets, source_positions = targets[keep], source_positions[keep]
    anchors = observed[source_positions]
    distance2 = np.square(grid[targets] - grid[anchors]).sum(axis=1)
    utility = (1. + scores[source_positions] - threshold) * np.exp(-distance2 / (2 * 1.5**2))
    # A candidate supported by multiple actual reads receives its best supporting score.
    order = np.lexsort((anchors, -utility, targets))
    _, first = np.unique(targets[order], return_index=True)
    best = order[first]
    chosen = best[np.lexsort((priority_rank[targets[best]], -utility[best]))[:quota]]
    return targets[chosen], anchors[chosen]


def observe_neighbors(grid, reference, priority_rank, reveal, threshold, shuffle=False):
    """Select an entire round before passing its IDs to reveal. Sources refer to earlier rounds."""
    grid = np.asarray(grid, dtype=np.int64)
    schedule = np.concatenate(reference)
    if len(np.unique(schedule)) != len(schedule) or len(priority_rank) != len(grid):
        raise ValueError("Invalid reference allocation")
    tree = cKDTree(grid)
    n_explore = [len(b) if i == 0 else len(b)//5 for i, b in enumerate(reference)]
    coverage = [b[:n] for b, n in zip(reference, n_explore)]
    fallback = np.concatenate([b[n:] for b, n in zip(reference, n_explore)])
    available = np.ones(len(grid), dtype=bool)
    available[np.concatenate(coverage)] = False
    history, outcomes, sources = [], [], []
    for stage, batch in enumerate(reference):
        if not len(batch):
            continue
        forced = coverage[stage]
        risk_slots = len(batch) - len(forced)
        local, anchors = np.empty(0, int), np.empty(0, int)
        if risk_slots >= 4:
            evidence = np.concatenate(outcomes)
            if shuffle:
                evidence = np.random.default_rng(20261124 + stage).permutation(evidence)
            local, anchors = _nearby(tree, grid, np.concatenate(history), evidence, threshold,
                                     available, priority_rank, risk_slots//4)
        available[local] = False
        remaining = fallback[available[fallback]][:risk_slots-len(local)]
        available[remaining] = False
        chosen = np.concatenate([forced, local, remaining])
        if len(chosen) != len(batch):
            raise ValueError("Neighborhood policy failed to fill the round")
        values = np.asarray(reveal(chosen))
        if values.shape != (len(chosen),) or not np.isfinite(values).all():
            raise ValueError("Expected a finite score for each acquired tile")
        history.append(chosen)
        outcomes.append(values)
        sources.append(np.r_[np.full(len(forced), -1, int), anchors, np.full(len(remaining), -1, int)])
    acquired = np.concatenate(history)
    if len(acquired) != len(schedule) or len(np.unique(acquired)) != len(acquired):
        raise ValueError("Incorrect unique read budget")
    return acquired, np.concatenate(sources)
