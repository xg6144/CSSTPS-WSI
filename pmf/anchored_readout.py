"""Source-specific prediction readout with an unchanged observation reference."""

import torch
from torch import nn


class AnchoredReadout(nn.Module):
    """Read a new token source without sharing its projection with observed tokens.

    The reference logit/context are computed by a frozen observation-only model.
    A zero final layer preserves that logit at initialization. Auxiliary diagnosis
    of the correction supplies gradients even when the reference memorizes fit data.
    """

    def __init__(self, mean, scale, feature_dim=768, context_dim=128,
                 hidden_dim=128, attention_dim=64, dropout=.25, correction_limit=3.):
        super().__init__()
        if mean.shape != (feature_dim,) or scale.shape != (feature_dim,):
            raise ValueError("One fit-only moment per feature is required")
        if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Normalization moments must be finite with positive scales")
        if correction_limit <= 0:
            raise ValueError("The correction limit must be positive")
        self.register_buffer("mean", mean.float().clone())
        self.register_buffer("scale", scale.float().clone())
        self.projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.GELU())
        self.attention_tanh = nn.Linear(hidden_dim, attention_dim)
        self.attention_sigmoid = nn.Linear(hidden_dim, attention_dim)
        self.attention_score = nn.Linear(attention_dim, 1)
        self.correction = nn.Sequential(nn.Linear(context_dim + hidden_dim, 64), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(64, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.correction_limit = correction_limit

    def components(self, tokens, context, reference_logit):
        if tokens.ndim != 3 or not tokens.shape[1]:
            raise ValueError("A nonempty token sequence is required")
        hidden = self.projection((tokens.float() - self.mean) / self.scale)
        score = self.attention_score(self.attention_tanh(hidden).tanh()
                                     * self.attention_sigmoid(hidden).sigmoid()).float()
        # FP64 normalization/summation also avoids long-sequence CPU FP32 sum drift.
        weight = score.double().softmax(1)
        pooled = (weight * hidden.double()).sum(1).float()
        raw = self.correction(torch.cat((context.detach().float(), pooled), dim=-1)).float().squeeze(-1)
        delta = self.correction_limit * torch.tanh(raw / self.correction_limit)
        return reference_logit.detach().float() + delta, delta

    def forward(self, tokens, context, reference_logit):
        return self.components(tokens, context, reference_logit)[0]
