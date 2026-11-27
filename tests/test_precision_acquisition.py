import pytest
import torch
from torch import nn

from pmf.precision_acquisition import assemble_readout, ensemble_scores


class SensitiveTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.fill_(1.)

    def forward(self, value):
        return self.linear(value.float()).float().squeeze(-1)


def test_fp32_scoring_preserves_small_differences_even_under_outer_autocast():
    teacher = SensitiveTeacher().eval()
    features = torch.tensor([[[1.]], [[1.001]], [[1.002]]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        low = ensemble_scores(teacher, features, "bf16")
        high = ensemble_scores(teacher, features, "fp32")
    assert low["variance"].item() == 0.
    assert high["variance"].item() > 0.
    assert high["variance"].dtype == torch.float32
    assert not high["variance"].requires_grad


@pytest.mark.parametrize("readout", ["actual_only", "actual_plus_predicted"])
def test_only_selected_actual_queries_can_change_classifier_inputs(readout):
    low, observed = torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
    actual, predicted = torch.arange(18.).reshape(1, 6, 3), torch.full((1, 6, 3), -3.)
    acquired = torch.tensor([4, 1])
    first = assemble_readout(low, observed, actual, predicted, acquired, readout)
    changed = actual.clone()
    changed[:, [0, 2, 3, 5]] = 9999.
    second = assemble_readout(low, observed, changed, predicted, acquired, readout)
    torch.testing.assert_close(first[1], second[1], atol=0, rtol=0)
    torch.testing.assert_close(first[1][:, 2:], actual[:, acquired], atol=0, rtol=0)
    if readout == "actual_only":
        assert first[2] is second[2] is None
    else:
        torch.testing.assert_close(first[2], predicted[:, [0, 2, 3, 5]], atol=0, rtol=0)
        assert first[1].shape[1] + first[2].shape[1] == observed.shape[1] + actual.shape[1]


def test_duplicate_actual_acquisitions_are_rejected():
    values = torch.ones(1, 3, 2)
    with pytest.raises(ValueError, match="unique"):
        assemble_readout(values, values, values, values, torch.tensor([1, 1]), "actual_only")


@pytest.mark.parametrize("count", [490, 512])
def test_scoring_reproduces_original_per_model_probability_vectors(count):
    teacher = SensitiveTeacher().eval()
    generator = torch.Generator().manual_seed(731)
    features = torch.randn(3, count, 1, generator=generator)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        original = torch.stack([teacher(value[None])[0].sigmoid() for value in features])
    replay = ensemble_scores(teacher, features, "bf16")
    torch.testing.assert_close(replay["mean"], original.mean(0), atol=0, rtol=0)
    torch.testing.assert_close(replay["variance"], original.var(0, unbiased=False), atol=0, rtol=0)
