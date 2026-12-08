"""Threaded on-demand tile reading and CTransPath stage feature maps."""

from concurrent.futures import ThreadPoolExecutor
import math
import threading

import torch

from pmf.wsi import WSITileDataset


class SlideReader:
    """Reuse independent OpenSlide handles in each reader thread across selection rounds."""

    def __init__(self, image, metadata, arrays, encoder, device):
        self.image, self.metadata, self.arrays = image, metadata, arrays
        self.encoder, self.device = encoder, device
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.local = threading.local()
        self.handles = []

    def tile(self, scale, idx):
        if not hasattr(self.local, scale):
            source = WSITileDataset(self.image, self.arrays[scale + "_xy_level0"], self.metadata,
                                    2. if scale == "low" else .5)
            setattr(self.local, scale, source)
            self.handles.append(source)
        return getattr(self.local, scale)[int(idx)]

    def encode(self, scale, indices):
        blocks = []
        for start in range(0, len(indices), 96):
            batch = indices[start:start + 96]
            pixels = torch.stack(list(self.pool.map(lambda i: self.tile(scale, i), batch)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                blocks.append(self.encoder(pixels.to(self.device)).half())
        return torch.cat(blocks)

    def close(self):
        self.pool.shutdown()
        for source in self.handles:
            source.close()


def pyramid(encoder, pixels):
    x = encoder.patch_embed(pixels)
    if encoder.absolute_pos_embed is not None:
        x = x + encoder.absolute_pos_embed
    x = encoder.pos_drop(x)
    maps = []
    for index, stage in enumerate(encoder.layers):
        for block in stage.blocks:
            x = block(x)
        if index:
            values = encoder.norm(x) if index == 3 else x
            side = math.isqrt(values.shape[1])
            maps.append(values.transpose(1, 2).reshape(len(x), values.shape[-1], side, side))
        if stage.downsample is not None:
            x = stage.downsample(x)
    return maps
