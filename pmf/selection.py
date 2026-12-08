"""Tile selection utilities: coverage order, round sizes and capped parent selection."""

import numpy as np


def round_sizes(n, percent):
    total = n * percent // 100
    if not 0 < percent <= 100 or total < 1:
        raise ValueError("No eligible tile under the requested observation budget")
    first = max(1, total // 4)
    return [first, *[len(a) for a in np.array_split(np.arange(total - first), 3)]]


def coverage_order(grid):
    """Spatially stratified, nested prefixes from a Morton curve and bit reversal."""
    grid = np.asarray(grid)
    if grid.ndim != 2 or grid.shape[1] != 2 or len(grid) == 0 or np.any(grid < 0):
        raise ValueError("Expected nonempty nonnegative grid row/column coordinates")
    y, x = grid.T.astype(np.int64)
    morton = np.zeros(len(grid), dtype=np.int64)
    for bit in range(int(grid.max()).bit_length()):
        morton |= ((x >> bit) & 1) << (2 * bit)
        morton |= ((y >> bit) & 1) << (2 * bit + 1)
    if len(np.unique(morton)) != len(grid):
        raise ValueError("Tile coordinates must be unique")
    spatial = np.argsort(morton, kind="stable")
    bits = (len(grid) - 1).bit_length()
    ranks = np.arange(1 << bits, dtype=np.int64)
    reverse = np.zeros_like(ranks)
    for bit in range(bits):
        reverse |= ((ranks >> bit) & 1) << (bits - bit - 1)
    return spatial[reverse[reverse < len(grid)]]


def child_slots(grid):
    return (grid[:, 0] % 4) * 4 + grid[:, 1] % 4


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
