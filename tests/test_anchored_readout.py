import pytest
import torch
import torch.nn.functional as F

from experiments.anchored_data import moments
from pmf.anchored_readout import AnchoredReadout


def example():
    torch.manual_seed(27)
    model = AnchoredReadout(torch.zeros(12), torch.ones(12), feature_dim=12,
                            context_dim=8, hidden_dim=16, attention_dim=5, dropout=0.)
    return model, (torch.randn(1, 7, 12), torch.randn(1, 8, requires_grad=True),
                   torch.tensor([8.], requires_grad=True))


def test_zero_head_preserves_reference_and_auxiliary_loss_opens_gradients():
    model, inputs = example()
    reference = inputs[-1]
    torch.testing.assert_close(model(*inputs), reference, rtol=0, atol=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
    _, delta = model.components(*inputs)
    F.binary_cross_entropy_with_logits(delta, torch.zeros(1)).backward()
    assert model.correction[-1].weight.grad.abs().sum() > 0
    assert model.projection[0].weight.grad.abs().sum() == 0  # expected only on first step
    assert inputs[1].grad is None and reference.grad is None
    optimizer.step()
    optimizer.zero_grad()
    _, delta = model.components(*inputs)
    F.binary_cross_entropy_with_logits(delta, torch.zeros(1)).backward()
    assert model.projection[0].weight.grad.abs().sum() > 0
    assert model.attention_score.weight.grad.abs().sum() > 0
    assert abs(delta.item()) <= model.correction_limit


def test_query_order_is_invariant_and_invalid_moments_are_rejected():
    model, inputs = example()
    torch.nn.init.normal_(model.correction[-1].weight)
    a = model(*inputs)
    b = model(inputs[0][:, torch.randperm(7)], *inputs[1:])
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
    with pytest.raises(ValueError):
        AnchoredReadout(torch.zeros(12), torch.zeros(12), feature_dim=12)


def test_fit_moments_balance_slides_instead_of_token_counts():
    rows = [{"inputs": (torch.tensor([[[1., 3.]]]),)},
            {"inputs": (torch.tensor([[[5., 7.], [5., 7.], [5., 7.]]]),)}]
    mean, scale = moments(rows)
    torch.testing.assert_close(mean, torch.tensor([3., 5.]))
    torch.testing.assert_close(scale, torch.tensor([2., 2.]))
