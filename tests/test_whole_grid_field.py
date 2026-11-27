import h5py
import numpy as np
import pytest
import torch

from experiments.whole_grid_data import selected_features
from experiments.whole_grid_legacy import farthest_prefix
from pmf.query_acquisition import coverage_order as old_coverage
from pmf.whole_grid_field import WholeGridField, child_slots, coverage_order, observe


def grid_data():
    torch.manual_seed(11)
    grid = np.indices((19, 31)).reshape(2, -1).T
    parent = torch.tensor((grid[:, 0] // 4) * 8 + grid[:, 1] // 4)
    low = torch.randn(int(parent.max()) + 1, 8)
    return WholeGridField(feature_dim=8, hidden=12).eval(), grid, parent, low


@pytest.mark.parametrize("policy", ["coverage", "static", "refreshed"])
def test_only_selected_tiles_are_revealed_and_budget_is_exact(policy):
    field, grid, parents, low = grid_data()
    values = torch.randn(len(grid))
    reads = []

    def reveal(chosen):
        reads.extend(chosen)
        return values[chosen]

    ids, outcomes, rounds = observe(field, low, parents, grid, reveal, 10, policy)
    n = len(grid) // 10
    np.testing.assert_array_equal(reads, ids)
    assert len(np.unique(ids)) == len(ids) == sum(rounds) == n
    torch.testing.assert_close(outcomes, values[ids])
    # Corrupt every unrealized tile. The entire trajectory, including later decisions, must be identical.
    hidden = np.setdiff1d(np.arange(len(grid)), ids)
    values[hidden] = float("nan")
    again, new_values, _ = observe(field, low, parents, grid, lambda q: values[q], 10, policy)
    np.testing.assert_array_equal(again, ids)
    torch.testing.assert_close(new_values, outcomes)
    if policy != "coverage":
        np.testing.assert_array_equal(ids[:rounds[0]], coverage_order(grid)[:n // 4])


def test_observation_influences_only_its_own_parent():
    field, grid, parents, low = grid_data()
    slot = torch.as_tensor(child_slots(grid))
    before, _, morphology = field(low, parents, slot, morphology=True)
    assert morphology.shape == (len(grid), 8)
    idx = torch.tensor([0])
    after = field.updated_scores(before, parents, slot, idx, before[idx] + 4., len(low))
    assert torch.all(after[parents == parents[0]] > before[parents == parents[0]])
    assert torch.equal(after[parents != parents[0]], before[parents != parents[0]])
    loss = after[1]
    loss.backward()
    assert field.update_logit.grad.abs() > 0 and field.parent_encoder[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("chunked", [False, True])
def test_selective_hdf5_preserves_read_order_and_rejects_duplicate_rows(tmp_path, chunked):
    values = np.arange(80, dtype=np.float16).reshape(20, 4)
    with h5py.File(tmp_path / "features.h5", "w") as h:
        h.create_dataset("high_features", data=values, chunks=(5, 4) if chunked else None)
    with h5py.File(tmp_path / "features.h5") as h:
        np.testing.assert_array_equal(selected_features(h, [17, 1, 4]), values[[17, 1, 4]])
        with pytest.raises(ValueError):
            selected_features(h, [3, 3])
        with pytest.raises(IndexError):
            selected_features(h, [-1])


def test_nested_coverage_is_complete_and_old_prefix_is_preserved():
    _, grid, _, _ = grid_data()
    shuffled = np.random.default_rng(1).permutation(len(grid))
    np.testing.assert_array_equal(np.sort(coverage_order(grid)), np.arange(len(grid)))
    np.testing.assert_array_equal(grid[coverage_order(grid)], grid[shuffled][coverage_order(grid[shuffled])])
    np.testing.assert_array_equal(farthest_prefix(grid, 23, 16), old_coverage(grid, 23)[:16])
