import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from experiments.cam17_score import cluster_auc, evaluation_components
from experiments.cam17plus_cohort import xml_polygons
from experiments.cam17plus_score import center_labels, rasterize
from experiments.field_segmentation import dense_loss
from experiments.field_segmentation_score import tile_counts
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices


def test_camelyonplus_polygons_use_physical_pixel_centers_and_both_native_spacings():
    polygon = np.array([[8, 4], [24, 4], [24, 12], [8, 12]], dtype=float)
    mpp = np.array([2., 4.])
    mask = rasterize([polygon, polygon], (32, 20), mpp)
    expected = np.zeros((10, 8), dtype=bool)
    expected[2:6, 2:6] = True
    np.testing.assert_array_equal(mask, expected)
    xy = np.array([[8., 4.], [24., 12.], [-2., -1.], [41., 6.]])
    np.testing.assert_array_equal(center_labels(mask.astype(int), xy, mpp), [1, 0, 0, 0])


def test_camelyonplus_mixed_measurements_are_excluded_at_slide_level():
    polygon = ('<Annotation Type="Polygon" PartOfGroup="None"><Coordinates>'
               '<Coordinate Order="2" X="1" Y="9"/><Coordinate Order="0" X="1" Y="1"/>'
               '<Coordinate Order="1" X="9" Y="1"/></Coordinates></Annotation>')
    template = "<ASAP_Annotations><Annotations>{}</Annotations></ASAP_Annotations>"
    np.testing.assert_array_equal(xml_polygons(template.format(polygon))[0], [[1, 1], [9, 1], [1, 9]])
    assert xml_polygons(template.format(polygon + '<Annotation Type="Measurement"/>')) == []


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


def test_patient_bootstrap_keeps_siblings_together_and_auc_matches_weighted_reference():
    weights = patient_bootstrap(["a", "a", "b", "c"], [0, 0, 0, 1], repetitions=20)
    np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
    np.testing.assert_array_equal(weights[:, 3], np.ones(20))
    scores = np.array([[2., 3., 2., 0.], [1., .5, 1.5, 2.]])
    y = np.array([True, False, False, True])
    valid = (weights[:, y].sum(1) > 0) & (weights[:, ~y].sum(1) > 0)
    computed = cluster_auc(scores, y, weights[valid])
    expected = [np.mean([roc_auc_score(y, z, sample_weight=w) for z in scores]) for w in weights[valid]]
    np.testing.assert_allclose(computed, expected)


def test_component_dilation_and_itc_cutoff_in_physical_units():
    truth = np.zeros((120, 120), dtype=bool)
    truth[20:22, 20:22] = True
    truth[70:74, 50:95] = True
    components, eligible = evaluation_components(truth, 8., 8.)
    assert components[20, 20] > 0 and components[20, 20] not in eligible
    assert components[69, 50] in eligible
    assert len(eligible) == 1


def test_dense_dice_preserves_unobserved_truth_and_counts_edge_pixels_once():
    truth = np.zeros((16, 20), dtype=bool)
    truth[2:4, 3:6] = True
    truth[4:6, 17:19] = True
    pred = np.ones((2, 16, 16), dtype=bool)
    bits = np.packbits(pred.reshape(2, -1), axis=1)
    foreground, gt, overlap = tile_counts(bits, np.array([[0, 0], [0, 1]]), truth, (128., 160.))
    np.testing.assert_array_equal(foreground, [256, 64])
    np.testing.assert_array_equal(gt, [6, 4])
    np.testing.assert_array_equal(overlap, gt)
    assert 2 * overlap[0] / (foreground[0] + truth.sum()) < 2 * overlap[0] / (foreground[0] + gt[0])


def test_unknown_pixels_have_no_dense_gradient():
    logits = torch.zeros(1, 2, 2, requires_grad=True)
    truth = torch.tensor([[[1, -1], [0, -1]]])
    dense_loss(logits, truth).backward()
    assert torch.all(logits.grad[truth == -1] == 0)
    assert torch.all(logits.grad[truth >= 0].abs() > 0)
