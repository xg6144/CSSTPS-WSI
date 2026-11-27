import numpy as np
import pytest
import torch

from pmf.focus_selection import select_parents, select_within_parents
from pmf.whole_grid_field import observe
from experiments.focus_rank_breadth import capped, exchangeable


def fixture():
    grid = np.indices((28, 33)).reshape(2, -1).T
    grid = grid[(3*grid[:, 0] + grid[:, 1]) % 7 != 0]
    parents = np.unique(grid//4, axis=0, return_inverse=True)[1]
    scores = np.round(np.random.default_rng(12).normal(size=parents.max()+1), 1).astype(np.float32)
    return grid, parents, scores


def test_parent_allocation_exactly_replays_established_static_selector_including_ties():
    grid, parents, scores = fixture()
    tensor = torch.from_numpy(scores)
    batches = select_parents(grid, parents, scores)
    def field(low, part, slots):
        return tensor[part], tensor, None
    reference, _, sizes = observe(field, tensor[:,None], torch.from_numpy(parents), grid,
                                  lambda ids: torch.zeros(len(ids)), 10, "static")
    assert sizes == [len(b) for b in batches]
    np.testing.assert_array_equal(reference, np.concatenate(batches))


def test_child_selection_preserves_every_parent_quota_and_future_exploration():
    grid, parents, scores = fixture()
    baseline = select_parents(grid, parents, scores)
    tied = select_within_parents(grid, parents, baseline, np.zeros(len(grid)))
    np.testing.assert_array_equal(np.concatenate(baseline), np.concatenate(tied))
    ranked = select_within_parents(grid, parents, baseline, np.random.default_rng(41).random(len(grid)))
    ids = np.concatenate(ranked)
    assert len(np.unique(ids)) == len(grid)//10
    assert not np.array_equal(ids,np.concatenate(baseline))
    for i,(a,b) in enumerate(zip(baseline,ranked)):
        n = len(a) if not i else len(a)//5
        np.testing.assert_array_equal(a[:n], b[:n])
        np.testing.assert_array_equal(parents[a],parents[b])
    with pytest.raises(ValueError):
        select_within_parents(grid, parents, baseline, np.full(len(grid), np.nan))


def test_capped_risk_reads_honor_exploration_and_preserve_capacity_per_region():
    grid, parents, scores = fixture()
    base = capped(grid,parents,scores)
    counts = np.zeros(len(scores),dtype=int)
    for i,batch in enumerate(base):
        n = len(batch) if not i else len(batch)//5
        np.add.at(counts,parents[batch[:n]],1)
        for idx in batch[n:]:
            assert counts[parents[idx]] < 4
            counts[parents[idx]] += 1
    local = select_within_parents(grid,parents,base,np.random.default_rng(42).normal(size=len(grid)))
    start, end = np.concatenate(base), np.concatenate(local)
    assert len(np.unique(end)) == len(grid)//10
    assert 0 < len(np.setdiff1d(end,start)) <= exchangeable(grid,start)
