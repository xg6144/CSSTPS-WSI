"""Adaptive Probe-then-Confirm acquisition policy for budgeted WSI lesion detection."""

from __future__ import annotations

import numpy as np

from .lesion_search import round_sizes
from .whole_grid_field import coverage_order


def _parent_neighbors(low_grid_rc: np.ndarray) -> list[list[int]]:
    """Return 8-connected neighbor parent indices for each 5x parent tile."""
    rc = np.asarray(low_grid_rc, dtype=np.int64)
    lookup = {(int(r), int(c)): i for i, (r, c) in enumerate(rc)}
    neighbors: list[list[int]] = []
    for r, c in rc:
        r_i, c_i = int(r), int(c)
        nbrs = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                idx = lookup.get((r_i + dr, c_i + dc))
                if idx is not None:
                    nbrs.append(idx)
        neighbors.append(nbrs)
    return neighbors


def observe_probe_confirm(
    grid: np.ndarray,
    parents: np.ndarray,
    low_grid_rc: np.ndarray,
    parent_scores: np.ndarray,
    child_scores: np.ndarray | None,
    reveal_evidence,
    budget_percent: int = 10,
    probe_cap: int = 2,
    confirm_threshold: float = 2.0,
    deepen_fraction: float = 0.5,
    neighbor_bonus: float = 10.0,
    use_morton_fallback: bool = True,
):
    """Run multi-round Probe-then-Confirm acquisition at an exact tile budget.

    - Unconfirmed 5x parents are capped at ``probe_cap`` risk reads so the policy
      screens far more 5x regions than uncapped top-k selection.
    - Once any observed 20x tile in a parent scores >= ``confirm_threshold``,
      that parent is promoted to *confirmed* (cap lifted to 16) and its 8-connected
      5x neighbors receive ``neighbor_bonus`` on their parent priority.
    - Within every parent, candidate 20x children are ordered by ``child_scores``
      (e.g., Spatial-Token PMF predictions), or by Morton order when ``child_scores``
      is None.
    """
    grid = np.asarray(grid)
    parents = np.asarray(parents, dtype=np.int64)
    parent_scores = np.asarray(parent_scores, dtype=np.float64)
    n_tiles = len(grid)
    n_parents = len(parent_scores)
    if len(parents) != n_tiles or not np.isfinite(parent_scores).all():
        raise ValueError("Invalid grid or parent_scores")

    order = coverage_order(grid)
    morton_rank = np.empty(n_tiles, dtype=np.int64)
    morton_rank[order] = np.arange(n_tiles)

    if child_scores is None:
        child_priority = -morton_rank.astype(np.float64)
    else:
        child_priority = np.asarray(child_scores, dtype=np.float64)
        if child_priority.shape != (n_tiles,) or not np.isfinite(child_priority).all():
            raise ValueError("Invalid child_scores")

    # Pre-group child indices per parent sorted by descending child_priority (Morton tie-break).
    sort_order = np.lexsort((morton_rank, -child_priority))
    parent_children: list[list[int]] = [[] for _ in range(n_parents)]
    for tile_idx in sort_order:
        parent_children[int(parents[tile_idx])].append(int(tile_idx))

    neighbors = _parent_neighbors(low_grid_rc)
    sizes = round_sizes(n_tiles, budget_percent)

    taken = np.zeros(n_tiles, dtype=bool)
    parent_reads = np.zeros(n_parents, dtype=np.int32)
    confirmed = np.zeros(n_parents, dtype=bool)
    parent_max_ev = np.full(n_parents, -np.inf, dtype=np.float64)
    neighbor_boosted = np.zeros(n_parents, dtype=bool)

    all_ids: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []

    for stage, size in enumerate(sizes):
        if size == 0:
            continue
        remaining = order[~taken[order]]
        if stage == 0:
            # Keep round 0 identical to the established spatial-coverage exploration.
            chosen = remaining[:size]
        else:
            explore = size // 5
            explore_ids = remaining[:explore]
            chosen_list: list[int] = explore_ids.tolist()
            # Temporarily mark exploratory picks as taken for risk allocation.
            taken[explore_ids] = True
            for t in explore_ids:
                parent_reads[parents[t]] += 1

            risk_budget = size - explore
            deepen_quota = int(round(risk_budget * deepen_fraction))

            # Tier 1: Deepen confirmed parents (sorted by highest observed evidence, then parent_score).
            if deepen_quota > 0 and np.any(confirmed):
                conf_parents = np.flatnonzero(confirmed)
                conf_order = conf_parents[np.lexsort((-parent_scores[conf_parents], -parent_max_ev[conf_parents]))]
                deepened = 0
                # Round-robin across confirmed parents so one macro/large focus doesn't starve another.
                progressed = True
                while deepened < deepen_quota and progressed:
                    progressed = False
                    for p in conf_order:
                        if deepened >= deepen_quota:
                            break
                        for t in parent_children[int(p)]:
                            if not taken[t]:
                                taken[t] = True
                                parent_reads[p] += 1
                                chosen_list.append(t)
                                deepened += 1
                                progressed = True
                                break

            # Tier 2: Probe unconfirmed parents (with neighbor bonus) up to probe_cap.
            eff_scores = parent_scores + np.where(neighbor_boosted & (~confirmed), neighbor_bonus, 0.0)
            p_order = np.argsort(-eff_scores, kind="stable")

            while len(chosen_list) < size:
                added_any = False
                for p in p_order:
                    if len(chosen_list) >= size:
                        break
                    p_i = int(p)
                    if not confirmed[p_i] and parent_reads[p_i] >= probe_cap:
                        continue
                    for t in parent_children[p_i]:
                        if not taken[t]:
                            taken[t] = True
                            parent_reads[p_i] += 1
                            chosen_list.append(t)
                            added_any = True
                            break
                if not added_any:
                    break

            # Fallback: if all parents hit probe_cap and budget still remains, relax cap in parent priority order.
            if len(chosen_list) < size:
                for p in p_order:
                    if len(chosen_list) >= size:
                        break
                    for t in parent_children[int(p)]:
                        if len(chosen_list) >= size:
                            break
                        if not taken[t]:
                            taken[t] = True
                            parent_reads[int(p)] += 1
                            chosen_list.append(t)

            # Undo temporary taken flags on explore_ids? No, we already committed all chosen_list!
            chosen = np.asarray(chosen_list, dtype=np.int64)

        if stage == 0:
            taken[chosen] = True
            for t in chosen:
                parent_reads[parents[t]] += 1

        ev = np.asarray(reveal_evidence(chosen), dtype=np.float64)
        all_ids.append(chosen)
        all_scores.append(ev)

        # Update confirmation state from real observed 20x evidence.
        for t, s in zip(chosen, ev):
            p_i = int(parents[t])
            if s > parent_max_ev[p_i]:
                parent_max_ev[p_i] = s
            if s >= confirm_threshold:
                confirmed[p_i] = True
                for nb in neighbors[p_i]:
                    neighbor_boosted[nb] = True

    acquired = np.concatenate(all_ids)
    scores = np.concatenate(all_scores)
    expected = n_tiles * budget_percent // 100
    if len(acquired) != expected or len(np.unique(acquired)) != expected:
        raise RuntimeError(f"Budget mismatch: got {len(acquired)} unique vs expected {expected}")
    return acquired, scores, sizes
