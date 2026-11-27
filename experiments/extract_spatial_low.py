"""Extract 4x4 spatially aligned 5x CTransPath tokens (stage 2: 384-d, stage 3: 768-d) for CAMELYON16 development slides.

Each 5x parent tile (512x512 um, resized to 224x224) covers a 4x4 grid of 20x child tiles (128x128 um).
Using CTransPath's existing pyramid feature maps (14x14@384 and 7x7@768) in the exact same 5x forward pass
incurs zero extra WSI reads and zero extra backbone FLOPs, while preserving within-parent spatial layout.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.encoder import load_ctranspath, sha256_file
from .anchored_readout import setup
from .field_segmentation import pyramid
from .whole_grid_data import ENCODER, ROOT, manifest
from .whole_grid_timing import SlideReader


OUT = ROOT / "data/features/camelyon16_spatial_low"


@torch.inference_mode()
def extract_slide(encoder, row, device, dest: Path):
    with h5py.File(row.feature_path, "r") as h:
        meta = json.loads(h.attrs["metadata_json"])
        low_xy = h["low_xy_level0"][:]
        cached_low = h["low_features"][:]
    arrays = {"low_xy_level0": low_xy}
    reader = SlideReader(row.image_path, meta, arrays, encoder, device)
    s2_blocks, s3_blocks, pooled_blocks = [], [], []
    try:
        indices = np.arange(len(low_xy))
        for start in range(0, len(indices), 96):
            batch = indices[start:start + 96]
            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                levels = pyramid(encoder, pixels)
                # levels[1]: [B, 384, 14, 14], levels[2]: [B, 768, 7, 7]
                p2 = F.adaptive_avg_pool2d(levels[1], (4, 4)).permute(0, 2, 3, 1).reshape(len(batch), 16, 384).half()
                p3 = F.adaptive_avg_pool2d(levels[2], (4, 4)).permute(0, 2, 3, 1).reshape(len(batch), 16, 768).half()
                pooled = encoder.avgpool(levels[2].flatten(2)).flatten(1).half()
            s2_blocks.append(p2.cpu().numpy())
            s3_blocks.append(p3.cpu().numpy())
            pooled_blocks.append(pooled.cpu().numpy())
    finally:
        reader.close()

    s2 = np.concatenate(s2_blocks, axis=0)
    s3 = np.concatenate(s3_blocks, axis=0)
    pooled_all = np.concatenate(pooled_blocks, axis=0)
    max_diff = float(np.max(np.abs(pooled_all.astype(np.float32) - cached_low.astype(np.float32))))
    if max_diff > 0.25:
        raise RuntimeError(f"{row.slide_id}: pooled mismatch vs cached low_features ({max_diff:.4f})")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as out:
        out.create_dataset("low_spatial_s2", data=s2)
        out.create_dataset("low_spatial_s3", data=s3)
        out.attrs["slide_id"] = row.slide_id
        out.attrs["encoder_sha256"] = ENCODER
        out.attrs["max_pooled_diff"] = max_diff
        out.attrs["complete"] = True
    tmp.replace(dest)
    return max_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--roles", nargs="+", default=["fit", "dev44", "dev54"])
    args = parser.parse_args()

    device = setup(42, args.device)
    weights = ROOT / "weights/ctranspath/ctranspath.pth"
    if sha256_file(weights) != ENCODER:
        raise ValueError("Unexpected CTransPath checkpoint")
    encoder = load_ctranspath(weights, device=device)

    frames = [manifest(r) for r in args.roles]
    df = pd.concat(frames, ignore_index=True).sort_values("slide_id").reset_index(drop=True)
    subset = df.iloc[args.shard::args.shards]
    done = 0
    for row in subset.itertuples(index=False):
        dest = OUT / f"{row.slide_id}.h5"
        if dest.exists():
            with h5py.File(dest, "r") as h:
                if h.attrs.get("complete", False) and h.attrs.get("slide_id") == row.slide_id:
                    done += 1
                    continue
        diff = extract_slide(encoder, row, device, dest)
        done += 1
        if done % 10 == 0 or done == len(subset):
            print(f"[shard {args.shard}] {done}/{len(subset)} ({row.slide_id}, max_diff={diff:.4f})", flush=True)


if __name__ == "__main__":
    main()
