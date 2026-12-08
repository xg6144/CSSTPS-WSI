"""Reference-lesion construction from masks and polygons."""

import numpy as np

from experiments.annotations import center_labels, evaluation_components, rasterize, xml_polygons
from experiments.prepare_mask_labels import rectangle_fractions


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


def test_component_dilation_and_itc_cutoff_in_physical_units():
    truth = np.zeros((120, 120), dtype=bool)
    truth[20:22, 20:22] = True
    truth[70:74, 50:95] = True
    components, eligible = evaluation_components(truth, 8., 8.)
    assert components[20, 20] > 0 and components[20, 20] not in eligible
    assert components[69, 50] in eligible
    assert len(eligible) == 1


def test_mask_fractions_keep_outside_slide_padding_in_denominator():
    mask = np.ones((8, 8), dtype=np.uint8)
    xy = np.array([[0, 0], [6, 6], [9, 9]])
    fractions = rectangle_fractions(mask, xy, (4, 4), 1.)
    np.testing.assert_allclose(fractions, [1., .25, 0.], rtol=0, atol=0)
