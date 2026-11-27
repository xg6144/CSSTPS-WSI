"""Fine segmentation of actually observed ROI feature pyramids only."""

from collections.abc import Sequence

from torch import Tensor, nn
import torch.nn.functional as F


class ObservedROIDecoder(nn.Module):
    """Input: actual encoder maps [N,C,H,W], ordered fine to coarse.

    A pooled embedding is insufficient. This module does not manufacture
    fine-resolution maps for unobserved tissue and is disabled in phase 1.
    """

    def __init__(self, in_channels: Sequence[int] = (192, 384, 768), width: int = 64):
        super().__init__()
        if not in_channels or min(in_channels) <= 0 or width < 8 or width % 8:
            raise ValueError("Need feature levels and a positive width divisible by 8")
        self.in_channels = tuple(in_channels)
        self.lateral = nn.ModuleList([nn.Conv2d(channels, width, 1) for channels in in_channels])
        self.refine = nn.ModuleList([
            nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
            for _ in in_channels
        ])
        self.output = nn.Conv2d(width, 1, 1)

    def forward(self, features: Sequence[Tensor], output_size: tuple[int, int] = (256, 256)) -> Tensor:
        if len(features) != len(self.in_channels):
            raise ValueError("Wrong number of observed spatial feature levels")
        for i, (values, channels) in enumerate(zip(features, self.in_channels)):
            if values.ndim != 4 or values.shape[1] != channels:
                raise ValueError("Observed ROI feature channels do not match")
            if values.shape[0] != features[0].shape[0]:
                raise ValueError("All feature levels must describe the same ROIs")
            if i and any(a < b for a, b in zip(features[i - 1].shape[-2:], values.shape[-2:])):
                raise ValueError("Feature levels must be ordered fine to coarse")
        merged = None
        for index in reversed(range(len(features))):
            lateral = self.lateral[index](features[index])
            if merged is not None:
                lateral = lateral + F.interpolate(merged, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            merged = self.refine[index](lateral)
        return F.interpolate(self.output(merged), size=output_size, mode="bilinear", align_corners=False)
