import numpy as np
import torch

from experiments.field_failure_attribution import one_fp_threshold
from experiments.field_spatial_probe import SpatialPrior, layout_scores, mixed_parent_concordance
from experiments.field_verifier_pilot import positive_weights
from experiments.cam17plus_paired_errors import per_focus_coverage
from experiments.pmf_prior_feedback_pilot import DirectWithFieldUpdate
from pmf.whole_grid_field import WholeGridField


def test_empirical_operating_point_does_not_split_tied_false_peaks():
    cases = [{"tp": [4., 2., None], "fp": [5., 3., 3.], "lesions": 3},
             {"tp": [], "fp": [], "lesions": 0}]
    assert one_fp_threshold(cases) == 4.
    assert np.isinf(one_fp_threshold([{"tp": [], "fp": [], "lesions": 1}]))


def test_positive_weighting_preserves_total_class_mass_and_downweights_dense_cases():
    y = np.array([0, 0, 1, 1, 1, 1, 1])
    w = positive_weights(y, np.array(["a", "a", "b", "b", "b", "b", "c"]))
    np.testing.assert_array_equal(w[:2], [1., 1.])
    assert np.isclose(w[2:].sum(), 5.) and np.isclose(w[-1], 2 * w[-2])


def test_spatial_residual_is_zero_mean_even_for_partial_parents_and_shift_preserves_slots():
    class Base(torch.nn.Module):
        def forward(self, low, parents, slots):
            return torch.zeros_like(parents).float(), low.flatten(), None

    low = torch.tensor([[4.], [8.]])
    parents = torch.tensor([0, 0, 0, 1, 1])
    slots = torch.tensor([0, 1, 15, 3, 9])
    spots = torch.arange(32.).reshape(2, 16)
    for layout in ("spatial", "shifted"):
        values = layout_scores(spots, layout)
        torch.testing.assert_close(values.sort().values, spots)
        prior, tail, _ = SpatialPrior(Base(), values)(low, parents, slots)
        torch.testing.assert_close(tail, low.flatten())
        for i in range(2):
            assert prior[parents == i].abs().sum() > 0 and prior[parents == i].sum().abs() < 1e-5
    assert not (layout_scores(spots, "shifted") == spots).any()


def test_parent_concordance_excludes_unscored_components_and_handles_ties():
    labels = np.array([2, 0, 7, 0, 3, 0, 6])
    parents = np.array([0, 0, 0, 0, 1, 1, 2])
    scores = np.array([3., 3., 4., 1., 1., 2., 6.])
    value, count = mixed_parent_concordance(labels, [2, 3], parents, scores)
    assert count == 2 and value == .375
    empty, count = mixed_parent_concordance(labels, [6], parents, scores)
    assert count == 0 and np.isnan(empty)


def test_clipped_edge_tiles_count_expert_pixels_once_per_focus():
    reference = np.zeros((18, 19), dtype=bool)
    components = np.zeros_like(reference, dtype=int)
    for position, component in (((0, 0), 1), ((16, 16), 2), ((17, 18), 2), ((5, 16), 3)):
        reference[position] = True
        components[position] = component
    masks = np.ones((2, 16, 16), dtype=bool)
    masks[1, 0, 0] = False
    packed = np.packbits(masks.reshape(2, -1), axis=1)
    annotated, observed, correct = per_focus_coverage(reference, components, np.array([[0, 0], [1, 1]]), packed)
    np.testing.assert_array_equal(annotated, [0, 1, 2, 1])
    np.testing.assert_array_equal(observed, [0, 1, 2, 0])
    np.testing.assert_array_equal(correct, [0, 1, 1, 0])


def test_direct_prior_receives_only_field_correction_from_visited_parent():
    field = WholeGridField(feature_dim=4, hidden=8)
    original = torch.tensor([2., 5., 3., -1.])
    direct = torch.tensor([11., 11., 13., 13.])
    parent = torch.tensor([0, 0, 1, 1])
    slot = torch.tensor([4, 5, 6, 7])
    adapter = DirectWithFieldUpdate(None, field, original)
    index = torch.tensor([0])
    unchanged = adapter.updated_scores(direct, parent, slot, index, original[index], 2)
    torch.testing.assert_close(unchanged, direct)
    updated = adapter.updated_scores(direct, parent, slot, index, original[index] + 3, 2)
    assert updated[1] > direct[1]
    torch.testing.assert_close(updated[2:], direct[2:])
