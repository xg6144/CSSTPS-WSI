"""Allocate high-resolution reads by region, then compare child positions at fixed regional quotas."""

import numpy as np

from .lesion_search import round_sizes
from .whole_grid_field import coverage_order


def select_parents(grid, parents, scores, budget=10):
    """The established static 5x route, computed entirely before any 20x read."""
    order = coverage_order(grid)
    parents = np.asarray(parents)
    if len(parents) != len(order) or not np.isfinite(scores).all():
        raise ValueError("Invalid 5x priorities")
    priorities = np.asarray(scores)[parents]
    taken = np.zeros(len(order), bool)
    batches = []
    for stage, size in enumerate(round_sizes(len(order), budget)):
        remaining = order[~taken[order]]
        explore = size if stage == 0 else size // 5
        pool = remaining[explore:]
        ranked = np.argsort(-priorities[pool], kind="stable")[:size-explore]
        chosen = np.r_[remaining[:explore], pool[ranked]]
        batches.append(chosen)
        taken[chosen] = True
    return batches


def select_within_parents(grid, parents, reference, child_scores):
    """Preserve all exploratory coordinates and every round's sequence of risk-selected parents."""
    order = coverage_order(grid)
    parents = np.asarray(parents)
    scores = np.asarray(child_scores)
    if scores.shape != (len(grid),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite predicted child score per tile")
    exploratory = [len(batch) if i == 0 else len(batch)//5 for i, batch in enumerate(reference)]
    reserved = np.zeros(len(grid), bool)
    for batch, keep in zip(reference, exploratory):
        reserved[batch[:keep]] = True
    pool = order[~reserved[order]]
    ranked = pool[np.argsort(-scores[pool], kind="stable")]
    options = {}
    for tile in ranked:
        options.setdefault(parents[tile], []).append(tile)
    cursors = np.zeros(int(parents.max())+1, dtype=int)
    batches = []
    for batch, keep in zip(reference, exploratory):
        chosen = batch.copy()
        for i in range(keep, len(batch)):
            parent = parents[batch[i]]
            chosen[i] = options[parent][cursors[parent]]
            cursors[parent] += 1
        np.testing.assert_array_equal(parents[chosen], parents[batch])
        batches.append(chosen)
    ids = np.concatenate(batches)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicated child read")
    return batches
