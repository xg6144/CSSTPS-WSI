"""Phikon-v2 (owkin/phikon-v2, DINOv2 ViT-Large/16) pathology foundation model loader and spatial token extractor."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F
from transformers.models.dinov2.modeling_dinov2 import Dinov2Model


MODEL_ID = "owkin/phikon-v2"
EMBED_DIM = 1024


def load_phikon_v2(device: str | torch.device = "cuda:0") -> Dinov2Model:
    model = Dinov2Model.from_pretrained(MODEL_ID)
    model.requires_grad_(False).eval()
    return model.to(device)


@torch.inference_mode()
def encode_phikon_cls(model: Dinov2Model, pixels: torch.Tensor) -> torch.Tensor:
    """Return CLS embeddings [B, 1024] in float16."""
    with torch.autocast(pixels.device.type, dtype=torch.bfloat16):
        out = model(pixel_values=pixels)
        return out.last_hidden_state[:, 0].half()


@torch.inference_mode()
def encode_phikon_with_spatial(model: Dinov2Model, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cls [B, 1024], spatial_4x4 [B, 16, 1024]) in float16 from a single forward pass."""
    with torch.autocast(pixels.device.type, dtype=torch.bfloat16):
        out = model(pixel_values=pixels)
        cls = out.last_hidden_state[:, 0].half()
        patches = out.last_hidden_state[:, 1:]  # [B, 196, 1024] -> 14x14 grid
        side = math.isqrt(patches.shape[1])
        grid = patches.transpose(1, 2).reshape(len(pixels), patches.shape[-1], side, side)
        spatial = F.adaptive_avg_pool2d(grid, (4, 4)).permute(0, 2, 3, 1).reshape(len(pixels), 16, patches.shape[-1]).half()
        return cls, spatial
