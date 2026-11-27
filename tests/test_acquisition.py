import numpy as np
import pytest

from pmf.query_acquisition import METHODS, acquisition_order


@pytest.mark.parametrize("method", METHODS)
def test_acquisition_is_complete_unique_reproducible_and_budget_nested(method):
    rng = np.random.default_rng(13)
    risk, uncertainty, xy = rng.random(33), rng.random(33), rng.random((33, 2))
    a = acquisition_order(risk, uncertainty, xy, method, 42)
    b = acquisition_order(risk, uncertainty, xy, method, 42)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(np.sort(a), np.arange(33))
    assert set(a[:5]).issubset(set(a[:17]))
    if method == "risk":
        assert np.all(np.diff(risk[a]) <= 0)
    if method == "uncertainty":
        assert np.all(np.diff(uncertainty[a]) <= 0)
