"""Spatial-Token Predictive Morphology Field (ST-PMF) with slide-level 5x context and 4x4 aligned tokens."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class MaskedConvBlock(nn.Module):
    """Lightweight masked 2D depthwise-separable residual block on the 5x slide grid."""

    def __init__(self, channels: int):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False)
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # Normalize depthwise sum by local tissue support so background zeros do not bias tissue edges.
        denom = F.avg_pool2d(mask, kernel_size=3, stride=1, padding=1).clamp_min(1.0 / 9.0)
        h = self.dw(x * mask) / denom
        h = self.pw(h)
        h = F.gelu(self.norm(h))
        return (x + h) * mask


class SpatialTokenPMF(nn.Module):
    """Predicts unobserved 20x morphology features and diagnostic risk from aligned 5x spatial tokens."""

    def __init__(
        self,
        s3_dim: int = 768,
        s2_dim: int = 384,
        out_dim: int = 768,
        hidden: int = 256,
        use_spatial_tokens: bool = True,
        use_slide_context: bool = True,
    ):
        super().__init__()
        self.use_spatial_tokens = use_spatial_tokens
        self.use_slide_context = use_slide_context

        self.parent_proj = nn.Sequential(
            nn.Linear(s3_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.ctx1 = MaskedConvBlock(hidden)
        self.ctx2 = MaskedConvBlock(hidden)

        self.s3_proj = nn.Sequential(nn.Linear(s3_dim, 192), nn.LayerNorm(192), nn.GELU())
        self.s2_proj = nn.Sequential(nn.Linear(s2_dim, 128), nn.LayerNorm(128), nn.GELU()) if s2_dim > 0 else None
        self.slot_embed = nn.Embedding(16, 32)

        sp_extra = (192 + (128 if s2_dim > 0 else 0)) if use_spatial_tokens else 0
        child_in = hidden + 32 + sp_extra
        self.child_mlp = nn.Sequential(
            nn.Linear(child_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.morph_head = nn.Linear(hidden, out_dim)
        self.child_risk_head = nn.Linear(hidden, 1)
        self.parent_risk_head = nn.Linear(hidden, 1)

    def encode_parents(self, low_pooled: torch.Tensor, low_grid_rc: torch.Tensor) -> torch.Tensor:
        h = self.parent_proj(low_pooled.float())
        if not self.use_slide_context or len(low_pooled) == 0:
            return h
        rc = low_grid_rc.long()
        r0, c0 = rc[:, 0].min(), rc[:, 1].min()
        r = rc[:, 0] - r0
        c = rc[:, 1] - c0
        H = int(r.max().item()) + 1
        W = int(c.max().item()) + 1
        canvas = h.new_zeros((1, h.shape[-1], H, W))
        mask = h.new_zeros((1, 1, H, W))
        canvas[0, :, r, c] = h.transpose(0, 1)
        mask[0, 0, r, c] = 1.0
        canvas = self.ctx1(canvas, mask)
        canvas = self.ctx2(canvas, mask)
        return canvas[0, :, r, c].transpose(0, 1)

    def forward(
        self,
        low_pooled: torch.Tensor,
        low_grid_rc: torch.Tensor,
        parents: torch.Tensor,
        slots: torch.Tensor,
        low_s3: torch.Tensor | None = None,
        low_s2: torch.Tensor | None = None,
    ):
        """Return (pred_morph [N, 768], child_logit [N], parent_logit [M]).

        ``low_s3`` and ``low_s2`` can be passed either indexed per child ([N, C]) or
        per parent ([M, 16, C]); both shapes are handled cleanly.
        """
        h_parent = self.encode_parents(low_pooled, low_grid_rc)
        parts = [h_parent[parents], self.slot_embed(slots)]
        if self.use_spatial_tokens:
            if low_s3 is None:
                raise ValueError("SpatialTokenPMF requires low_s3 when use_spatial_tokens=True")
            tok3 = low_s3[parents, slots] if low_s3.ndim == 3 else low_s3
            parts.append(self.s3_proj(tok3.float()))
            if self.s2_proj is not None:
                if low_s2 is None:
                    raise ValueError("SpatialTokenPMF requires low_s2 when s2_dim > 0")
                tok2 = low_s2[parents, slots] if low_s2.ndim == 3 else low_s2
                parts.append(self.s2_proj(tok2.float()))
        h_child = self.child_mlp(torch.cat(parts, dim=-1))
        pred_morph = self.morph_head(h_child)
        child_logit = self.child_risk_head(h_child).squeeze(-1)
        parent_logit = self.parent_risk_head(h_parent).squeeze(-1)
        return pred_morph, child_logit, parent_logit
