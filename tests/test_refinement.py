import copy

import pytest
import torch
from torch import nn

from pmf import PMFConfig
from pmf.prediction import ConditionalFeaturePredictor, LocalFeaturePredictor
from pmf.refinement import AvailabilityPredictor, FixedPCAHead, PCAFeaturePredictor, ResidualPredictor


def batch():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    low = torch.randn(1, 3, 12)
    parent = torch.tensor([[0, 0, 1, 2]])
    return {"low": low, "observed": torch.randn(1, 5, 12),
            "low_coordinates": torch.randn(1, 3, 5), "observed_coordinates": torch.randn(1, 5, 5),
            "query_coordinates": torch.randn(1, 4, 5), "query_parents": parent,
            "parent_low": low[:, parent[0]], "sibling_mean": torch.randn(1, 4, 12),
            "sibling_count": torch.tensor([[0, 2, 0, 1]])}


def config():
    return PMFConfig(low_dim=12, high_dim=12, hidden_dim=16, num_heads=4,
                     num_latents=4, context_layers=1, query_layers=1, fourier_bands=2)


def base():
    return AvailabilityPredictor(LocalFeaturePredictor("parent", 12, 24),
                                 LocalFeaturePredictor("parent_sibling", 12, 24))


def test_gate_uses_observed_availability_only():
    inputs = batch()
    model = base()
    prediction = model(inputs)
    parent, sibling = model.parent(inputs), model.sibling(inputs)
    torch.testing.assert_close(prediction[:, [0, 2]], parent[:, [0, 2]])
    torch.testing.assert_close(prediction[:, [1, 3]], sibling[:, [1, 3]])


def test_parent_only_base_rejects_unsupported_observed_sibling_case():
    model = AvailabilityPredictor(LocalFeaturePredictor("parent", 12, 24))
    inputs = batch()
    with pytest.raises(ValueError, match="observed-sibling"):
        model(inputs)
    inputs["sibling_count"].zero_()
    torch.testing.assert_close(model(inputs), model.parent(inputs))


@pytest.mark.parametrize("kind", ["local", "global", "global_no_coords"])
def test_residual_starts_at_baseline_and_frozen_base_cannot_drift(kind):
    inputs = batch()
    original = base()
    if kind == "local":
        correction = LocalFeaturePredictor("parent_sibling", 12, 24)
    else:
        correction = ConditionalFeaturePredictor(kind == "global", config())
    model = ResidualPredictor(original, correction).train()
    before = copy.deepcopy(model.base.state_dict())
    target = torch.randn_like(model(inputs))
    torch.testing.assert_close(model(inputs), model.base(inputs), rtol=0, atol=0)
    assert model.base.training is False
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.01)
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        (model(inputs)-target).square().mean().backward()
        assert all(p.grad is None for p in model.base.parameters())
        optimizer.step()
    for name, value in before.items():
        torch.testing.assert_close(model.base.state_dict()[name], value, rtol=0, atol=0)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for name, p in model.correction.named_parameters()
               if "mean_head" not in name and "network.5" not in name)


def test_fixed_pca_head_matches_projection_and_basis_stays_fixed():
    torch.manual_seed(42)
    basis = torch.linalg.qr(torch.randn(30, 9)).Q
    center = torch.randn(30)
    original = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 30))
    head = FixedPCAHead(copy.deepcopy(original), basis, center)
    hidden = torch.randn(7, 16)
    projected = center + (original(hidden)-center) @ basis @ basis.T
    torch.testing.assert_close(head(hidden), projected, atol=2e-6, rtol=2e-5)
    before = head.basis.clone()
    head(hidden).square().mean().backward()
    assert head.basis.requires_grad is False and head.center.requires_grad is False
    assert head.coefficients.weight.grad.abs().sum() > 0
    torch.testing.assert_close(before, head.basis, rtol=0, atol=0)


def test_pca_control_preserves_seed_matched_context_initialization():
    torch.manual_seed(42)
    basis = torch.linalg.qr(torch.randn(12, 7)).Q
    torch.manual_seed(123)
    original = ConditionalFeaturePredictor(True, config())
    torch.manual_seed(123)
    pca = PCAFeaturePredictor(basis, torch.zeros(12), config())
    for name, value in original.state_dict().items():
        if not name.startswith("mean_head."):
            torch.testing.assert_close(value, pca.state_dict()[name], rtol=0, atol=0)


def test_nonorthonormal_pca_basis_is_rejected():
    with pytest.raises(ValueError, match="orthonormal"):
        FixedPCAHead(nn.Sequential(nn.LayerNorm(4), nn.Linear(4, 10)), torch.ones(10, 3), torch.zeros(10))
