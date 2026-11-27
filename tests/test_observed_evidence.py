import numpy as np
import torch

from pmf.focus_selection import select_parents
from pmf.observed_evidence import fuse_evidence, local_tumor_logit, observe_neighbors
from pmf.whole_grid_field import coverage_order


def test_local_signal_measures_the_sixteen_strongest_pixels_and_is_finite():
    tiles = torch.zeros(3, 16, 16)
    tiles[0, 2, :] = .8
    tiles[0, :2, :] = .1
    tiles[2] = 1.
    scores = local_tumor_logit(tiles)
    assert torch.isfinite(scores).all()
    torch.testing.assert_close(scores.sigmoid(), torch.tensor([.8, 1e-5, 1.-1e-5]))
    np.testing.assert_allclose(fuse_evidence([[2., 6.], [4., 2.]], {"median":[2., 2.], "q99":[4., 6.]}),
                               [.5, .5])


def reference():
    grid = np.indices((36, 36)).reshape(2, -1).T
    parents = np.unique(grid//4, axis=0, return_inverse=True)[1]
    scores = -np.arange(parents.max()+1, dtype=float)
    return grid, select_parents(grid, parents, scores), np.argsort(coverage_order(grid))


def test_without_a_trigger_preserves_every_static_read_in_order():
    grid, batches, rank = reference()
    ids, sources = observe_neighbors(grid, batches, rank, lambda batch: np.zeros(len(batch)), 0.)
    np.testing.assert_array_equal(ids, np.concatenate(batches))
    assert (sources == -1).all()
    # Some supported budgets have fewer than four nonempty stages.
    grid = grid[:10]
    batches = select_parents(grid, np.zeros(10, int), np.zeros(1))
    ids, _ = observe_neighbors(grid, batches, np.arange(10), lambda batch: np.ones(len(batch)), 0.)
    np.testing.assert_array_equal(ids, np.concatenate(batches))


def test_feedback_changes_regions_using_only_preceding_observations():
    grid, batches, rank = reference()
    last_anchor = batches[0][-1]
    revealed = []
    def reveal(batch):
        assert not set(batch).intersection(revealed)
        revealed.extend(batch)
        return (batch == last_anchor).astype(float)
    ids, sources = observe_neighbors(grid, batches, rank, reveal, .5)
    np.testing.assert_array_equal(ids, revealed)
    assert len(np.unique(ids)) == len(grid)//10
    assert len(np.setdiff1d(ids, np.concatenate(batches))) > 0
    local = sources >= 0
    assert (sources[local] == last_anchor).all()
    assert ((grid[ids[local]]//4 != grid[last_anchor]//4).any(axis=1)).any()
    assert (np.square(grid[ids[local]] - grid[last_anchor]).sum(axis=1) <= 9).all()
    start = 0
    for stage, batch in enumerate(batches):
        coverage = len(batch) if stage == 0 else len(batch)//5
        np.testing.assert_array_equal(ids[start:start+coverage],batch[:coverage])
        assert local[start:start+len(batch)].sum() <= (len(batch)-coverage)//4
        assert not local[start:start+coverage].any()
        start += len(batch)
    sham, _ = observe_neighbors(grid, batches, rank, lambda b: (b == last_anchor).astype(float), .5, shuffle=True)
    assert len(np.setdiff1d(sham, ids)) > 0
