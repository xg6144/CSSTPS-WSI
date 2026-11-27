"""Availability-aware local baselines and independently trainable corrections."""

import torch
from torch import nn

from .prediction import ConditionalFeaturePredictor, LocalFeaturePredictor


class AvailabilityPredictor(nn.Module):
    def __init__(self, parent, sibling=None):
        super().__init__()
        self.parent = parent
        self.sibling = sibling

    def forward(self, batch):
        parent = self.parent(batch)
        if self.sibling is None:
            if bool((batch["sibling_count"] > 0).any()):
                raise ValueError("Parent-only base cannot serve observed-sibling queries")
            return parent.float()
        sibling = self.sibling(batch)
        return torch.where((batch["sibling_count"] == 0)[..., None], parent.float(), sibling.float())


class ResidualPredictor(nn.Module):
    def __init__(self, base, correction):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        self.correction = correction
        if isinstance(correction, ConditionalFeaturePredictor):
            last = correction.mean_head[-1]
        elif isinstance(correction, LocalFeaturePredictor):
            last = correction.network[-1]
        else:
            raise ValueError("Unsupported correction architecture")
        # A nonzero hidden representation with zero output weights gives output-head
        # gradients on step one; do not also zero a multiplicative learned gate.
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()
        return self

    def components(self, batch):
        with torch.no_grad():
            base = self.base(batch).float()
        correction = self.correction(batch).float()
        return base, correction

    def forward(self, batch):
        base, correction = self.components(batch)
        return base + correction


class FixedPCAHead(nn.Module):
    def __init__(self, original_head, basis, center):
        super().__init__()
        norm, linear = original_head
        if basis.ndim != 2 or center.shape != (basis.shape[0],):
            raise ValueError("Invalid PCA basis or center")
        if basis.shape[0] != linear.out_features:
            raise ValueError("PCA basis does not match teacher feature dimensions")
        rank = basis.shape[1]
        if not torch.allclose(basis.T @ basis, torch.eye(rank, dtype=basis.dtype, device=basis.device), atol=2e-5, rtol=2e-5):
            raise ValueError("PCA basis must be orthonormal")
        self.norm = norm
        self.coefficients = nn.Linear(linear.in_features, rank)
        self.register_buffer("basis", basis.detach().clone())
        self.register_buffer("center", center.detach().clone())
        # Project the original random readout into the fixed basis. Other PMF
        # initialization stays seed-matched to the original architecture.
        with torch.no_grad():
            self.coefficients.weight.copy_(basis.T @ linear.weight)
            self.coefficients.bias.copy_(basis.T @ (linear.bias - center))

    def forward(self, hidden):
        coefficients = self.coefficients(self.norm(hidden))
        with torch.autocast(device_type=coefficients.device.type, enabled=False):
            return coefficients.float() @ self.basis.float().T + self.center.float()


class PCAFeaturePredictor(ConditionalFeaturePredictor):
    def __init__(self, basis, center, config=None):
        super().__init__(coordinates=True, config=config)
        self.mean_head = FixedPCAHead(self.mean_head, basis, center)
