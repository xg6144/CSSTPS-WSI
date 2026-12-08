"""Lesion-level FROC, peak extraction and operating points."""

import numpy as np

from experiments.froc import one_fp_threshold
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices


def test_froc_counts_one_true_score_per_lesion_and_excludes_itc():
    first = match_lesions([4., 3., 2., 1.], [1, 1, 3, 0], [1, 2])
    assert first == {"tp": [4., None], "fp": [1.], "lesions": 2}
    control = match_lesions([5., 0.], [0, 0], [])
    curve = froc_weighted(froc_inputs([first, control]), [[1, 1]])[0]
    np.testing.assert_array_equal(curve, [0., .5, .5, .5, .5, .5])


def test_tied_false_positive_and_lesion_enter_curve_together():
    rows = [{"tp": [-3.], "fp": [-3.], "lesions": 1}, {"tp": [], "fp": [], "lesions": 0}]
    curve = froc_weighted(froc_inputs(rows), [[1, 1]])[0]
    np.testing.assert_array_equal(curve, [0., 1., 1., 1., 1., 1.])


def test_peaks_are_observed_and_deterministic_for_score_ties():
    grid = np.array([[0, 0], [0, 2], [0, 4], [0, 8], [1, 1]])
    ids = np.array([2, 1, 4, 0])
    peaks = peak_indices(grid, ids, np.ones(4))
    assert ids[peaks].tolist() == [0, 2]


def test_empirical_operating_point_does_not_split_tied_false_peaks():
    cases = [{"tp": [4., 2., None], "fp": [5., 3., 3.], "lesions": 3},
             {"tp": [], "fp": [], "lesions": 0}]
    assert one_fp_threshold(cases) == 4.
    assert np.isinf(one_fp_threshold([{"tp": [], "fp": [], "lesions": 1}]))
