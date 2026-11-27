"""Budgeted acquisition for discovering distinct lesions from partial observations."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .whole_grid_field import child_slots, coverage_order


def round_sizes(n, percent):
    total = n * percent // 100
    if not 0 < percent <= 100 or total < 1:
        raise ValueError("No eligible tile under the requested observation budget")
    first = max(1, total // 4)
    return [first, *[len(a) for a in np.array_split(np.arange(total - first), 3)]]


def spaced_choices(grid, pool, priorities, count, anchors=()):
    """Prefer distinct neighborhoods in a simultaneous batch, filling the exact quota."""
    if not 0 <= count <= len(pool):
        raise ValueError("Invalid batch quota")
    ranked = pool[np.argsort(-priorities[pool], kind="stable")]
    occupied = set()
    offsets = [(r, c) for r in range(-2, 3) for c in range(-2, 3) if r*r + c*c <= 4]
    def mark(tile):
        r, c = grid[tile]
        occupied.update((int(r) + y, int(c) + x) for y, x in offsets)
    for index in anchors:
        mark(index)
    chosen, skipped = [], []
    for index in ranked if count else ():
        if tuple(grid[index]) in occupied:
            skipped.append(index)
            continue
        chosen.append(index)
        mark(index)
        if len(chosen) == count:
            break
    return np.asarray(chosen + skipped[:count-len(chosen)], dtype=np.int64)


def normalized_rank(values):
    return rankdata(values, method="average").astype(np.float32) / len(values)


class SearchContext:
    def __init__(self, field, coarse, low, parents, grid):
        self.field, self.grid, self.parents = field, np.asarray(grid), parents
        self.parent_ids = parents.cpu().numpy()
        self.n_parents = len(low)
        self.slots = torch.as_tensor(child_slots(self.grid), device=low.device, dtype=torch.long)
        self.prior, self.tail, _ = field(low, parents, self.slots)
        self.coarse = coarse(low, parents, self.slots)[0].cpu().numpy()
        self.initial = (.5 * self.prior + .5 * self.tail[parents]).cpu().numpy()
        self.prior_rank = normalized_rank(self.initial)
        self.coarse_rank = normalized_rank(self.coarse)
        self.order = coverage_order(self.grid)

    def priority(self, ids, evidence):
        observed = torch.as_tensor(ids, device=self.prior.device)
        corrected = self.field.updated_scores(self.prior, self.parents, self.slots, observed,
                                              evidence, self.n_parents)
        return (.5 * corrected + .5 * self.tail[self.parents]).cpu().numpy()

    def features(self, ids, evidence, priority):
        grid = self.grid
        values = evidence.float().cpu().numpy()
        if not len(ids) or len(values) != len(ids):
            raise ValueError("Context requires aligned, already observed evidence")
        distances, nearest = cKDTree(grid[ids]).query(grid)
        def closeness(indices, radius):
            if not len(indices):
                return np.zeros(len(grid), np.float32)
            d = cKDTree(grid[indices]).query(grid)[0]
            return np.exp(-.5 * (d / radius) ** 2)
        positive = ids[values >= 0.]
        near_positive = closeness(positive, 3.)
        counts = np.bincount(self.parent_ids[ids], minlength=self.n_parents)[self.parent_ids] / 16.
        return np.column_stack((np.clip(priority, -18, 18) / 6., normalized_rank(priority),
            np.clip(self.coarse, -18, 18) / 6., self.coarse_rank, self.prior_rank,
            np.clip(priority - self.initial, -12, 12) / 4., counts,
            np.exp(-.5 * (distances / 2.)**2), near_positive, closeness(positive, 8.),
            closeness(ids[values < 0.], 2.), np.clip(values[nearest], -12, 12) / 4.,
            near_positive * self.prior_rank)).astype(np.float32)

    def observe(self, budget, policy, reveal, head=None):
        if policy not in ("diverse", "any_lesion", "first_lesion"):
            raise ValueError("Invalid discovery policy")
        if policy != "diverse" and head is None:
            raise ValueError("Missing fitted discovery head")
        taken = np.zeros(len(self.grid), bool)
        batches, observations = [], []
        sizes = round_sizes(len(self.grid), budget)
        for stage, size in enumerate(sizes):
            if not size:
                continue
            remaining = self.order[~taken[self.order]]
            if stage == 0:
                chosen = remaining[:size]
            else:
                previous, evidence = np.concatenate(batches), torch.cat(observations)
                priority = self.priority(previous, evidence)
                if head is not None:
                    features = self.features(previous, evidence, priority)
                    priority = features @ head["weight"] + head["bias"]
                if not np.isfinite(priority).all():
                    raise ValueError("Nonfinite acquisition utility")
                explore = size // 5
                chosen = np.r_[remaining[:explore], spaced_choices(self.grid, remaining[explore:], priority,
                                size - explore, remaining[:explore])]
            if len(chosen) != size or taken[chosen].any() or len(np.unique(chosen)) != size:
                raise ValueError("Duplicated or incomplete acquisition")
            taken[chosen] = True
            outcomes = reveal(chosen)
            if outcomes.shape != (size,) or not torch.isfinite(outcomes).all():
                raise ValueError("Invalid observation")
            batches.append(chosen)
            observations.append(outcomes)
        return np.concatenate(batches), torch.cat(observations), sizes


def discovery_targets(components, eligible, observed):
    """Columns are any eligible lesion and a still-undiscovered eligible lesion."""
    any_lesion = np.isin(components, eligible)
    seen = np.intersect1d(components[observed], eligible)
    return any_lesion, any_lesion & ~np.isin(components, seen)
