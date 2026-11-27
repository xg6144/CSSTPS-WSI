import numpy as np
import pytest
import torch

from experiments.diagnostic_masks import rectangle_fractions
from experiments.diagnose_utility import encode_observations, inspect_head
from pmf.utility import UtilityAttentionClassifier


@pytest.mark.parametrize("include_query", [False, True])
def test_attention_diagnostic_replays_original_forward(include_query):
    torch.set_num_threads(2)
    torch.manual_seed(31)
    model = UtilityAttentionClassifier(12, 16, 7).eval()
    low, observed = torch.randn(1, 4, 12), torch.randn(1, 8, 12)
    query = torch.randn(1, 5, 12) if include_query else None
    with torch.no_grad():
        original = model(low, observed, query).item()
        measured = inspect_head(model, encode_observations(model, low, observed), query)
    assert abs(original - measured["logit"]) < 1e-7
    assert abs(sum(measured[k] for k in ("low_attention", "observed_attention", "query_attention")) - 1) < 1e-6
    assert 0 <= measured["attention_entropy"] <= 1 + 1e-6


def test_mask_fractions_keep_outside_slide_padding_in_denominator():
    mask = np.ones((8, 8), dtype=np.uint8)
    xy = np.array([[0, 0], [6, 6], [9, 9]])
    fractions = rectangle_fractions(mask, xy, (4, 4), 1.)
    np.testing.assert_allclose(fractions, [1., .25, 0.], rtol=0, atol=0)
