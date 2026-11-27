"""Losses with explicit supervision masks; absent labels never become negatives."""

import torch
from torch import Tensor
import torch.nn.functional as F


def _slide_balanced_mean(values: Tensor, valid: Tensor) -> Tensor:
    values = torch.where(valid, values, 0)
    count = valid.flatten(1).sum(-1)
    per_slide = values.flatten(1).sum(-1) / count.clamp_min(1)
    present = count > 0
    return torch.where(present, per_slide, 0).sum() / present.sum().clamp_min(1)


def gaussian_feature_nll(mean: Tensor, log_variance: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    """Targets are standardized frozen-teacher features, unobserved queries only."""
    if mean.shape != targets.shape or log_variance.shape != mean.shape or valid.shape != mean.shape[:-1]:
        raise ValueError("Incompatible feature prediction loss shapes")
    if valid.dtype != torch.bool:
        raise ValueError("Feature supervision mask must be boolean")
    mean, log_variance = mean.float(), log_variance.float()
    target = torch.where(valid[..., None], targets.detach().float(), mean.detach())
    per_query = 0.5 * (log_variance + (mean - target).square() * (-log_variance).exp()).mean(-1)
    return _slide_balanced_mean(per_query, valid)


def masked_feature_mse(mean: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    """Deterministic prediction control for the same architecture and observations."""
    if mean.shape != targets.shape or valid.shape != mean.shape[:-1]:
        raise ValueError("Incompatible feature MSE shapes")
    mean = mean.float()
    target = torch.where(valid[..., None], targets.detach().float(), mean.detach())
    return _slide_balanced_mean((mean - target).square().mean(-1), valid)


def masked_patch_bce(logits: Tensor, targets: Tensor, valid: Tensor) -> Tensor:
    """targets: 0/1 tile presence, -1 unknown. Pixel occupancy is a different target."""
    if logits.shape != targets.shape or valid.shape != logits.shape:
        raise ValueError("Incompatible patch supervision shapes")
    known = valid & (targets >= 0)
    if ((targets[known] != 0) & (targets[known] != 1)).any():
        raise ValueError("Patch-presence targets must be 0, 1, or -1 for unknown")
    safe_targets = torch.where(known, targets, 0).to(logits.dtype)
    return _slide_balanced_mean(F.binary_cross_entropy_with_logits(logits, safe_targets, reduction="none"), known)


def masked_pixel_loss(logits: Tensor, targets: Tensor) -> dict[str, Tensor]:
    """Observed ROI masks [N,1,H,W]: 0 normal, 1 tumor, -1 unknown.

    Dataset labels 1/2 must be explicitly converted by the data pipeline. Dice
    uses positive ROIs; negative-only ROIs are supervised by BCE.
    """
    if logits.shape != targets.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Expected matching [N,1,H,W] ROI logits and masks")
    logits = logits.float()
    known = targets >= 0
    if ((targets[known] != 0) & (targets[known] != 1)).any():
        raise ValueError("Pixel targets must be converted to 0/1/-1")
    safe_targets = torch.where(known, targets, 0).to(logits.dtype)
    bce_values = F.binary_cross_entropy_with_logits(logits, safe_targets, reduction="none")
    bce = _slide_balanced_mean(bce_values, known)
    probability = logits.sigmoid() * known
    dims = (1, 2, 3)
    intersection = (probability * safe_targets).sum(dims)
    denominator = probability.sum(dims) + safe_targets.sum(dims)
    positive = safe_targets.sum(dims) > 0
    dice_values = 1 - (2 * intersection + 1e-6) / (denominator + 1e-6)
    dice = torch.where(positive, dice_values, 0).sum() / positive.sum().clamp_min(1)
    return {"total": bce + dice, "bce": bce, "dice": dice}

