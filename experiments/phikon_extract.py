"""4-GPU sharded Phikon-v2 feature & 4x4 spatial-token extraction for CAMELYON16 fit + dev78 slides."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.phikon import MODEL_ID, encode_phikon_cls, encode_phikon_with_spatial, load_phikon_v2
from pmf.wsi import WSITileDataset
from .anchored_readout import setup
from .field_verifier_pilot import development
from .whole_grid_data import ROOT, manifest


OUT = ROOT / "data/features/camelyon16_phikon_v2"
NEG_FIT_MAX_HIGH = 2048


class PhikonSlideReader:
    def __init__(self, image: str, meta: dict, low_xy: np.ndarray, high_xy: np.ndarray):
        self.image, self.meta = image, meta
        self.xy = {"low": low_xy, "high": high_xy}
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.local = threading.local()
        self.handles = []

    def tile(self, scale: str, idx: int) -> torch.Tensor:
        if not hasattr(self.local, scale):
            ds = WSITileDataset(self.image, self.xy[scale], self.meta, 2.0 if scale == "low" else 0.5)
            setattr(self.local, scale, ds)
            self.handles.append(ds)
        return getattr(self.local, scale)[int(idx)]

    def close(self):
        self.pool.shutdown()
        for h in self.handles:
            h.close()


@torch.inference_mode()
def extract_slide(model, row, is_neg_fit: bool, device: torch.device, dest: Path):
    with h5py.File(row.feature_path, "r") as h:
        meta = json.loads(h.attrs["metadata_json"])
        low_xy = h["low_xy_level0"][:]
        high_xy = h["high_xy_level0"][:]
        low_rc = h["low_grid_rc"][:]
        high_rc = h["high_grid_rc"][:]
        parents = h["parent_indices"][:]

    n_low = len(low_xy)
    n_high = len(high_xy)
    if is_neg_fit and n_high > NEG_FIT_MAX_HIGH:
        # Deterministic per-slide subsample of normal 20x tiles for fit negatives.
        seed = int.from_bytes(row.slide_id.encode()[:8].ljust(8, b"0"), "little") % (2**31)
        rng = np.random.default_rng(seed)
        high_idx = np.sort(rng.choice(n_high, size=NEG_FIT_MAX_HIGH, replace=False)).astype(np.int32)
    else:
        high_idx = np.arange(n_high, dtype=np.int32)

    reader = PhikonSlideReader(row.image_path, meta, low_xy, high_xy)
    low_cls_list, low_sp_list, high_cls_list = [], [], []
    try:
        for start in range(0, n_low, 128):
            batch = np.arange(start, min(start + 128, n_low))
            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
            cls, sp = encode_phikon_with_spatial(model, pixels)
            low_cls_list.append(cls.cpu().numpy())
            low_sp_list.append(sp.cpu().numpy())

        for start in range(0, len(high_idx), 128):
            batch = high_idx[start:start + 128]
            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), batch))).to(device)
            cls = encode_phikon_cls(model, pixels)
            high_cls_list.append(cls.cpu().numpy())
    finally:
        reader.close()

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as out:
        out.create_dataset("low_features", data=np.concatenate(low_cls_list, axis=0))
        out.create_dataset("low_spatial", data=np.concatenate(low_sp_list, axis=0))
        out.create_dataset("high_features", data=np.concatenate(high_cls_list, axis=0))
        out.create_dataset("high_subset_idx", data=high_idx)
        out.create_dataset("low_grid_rc", data=low_rc)
        out.create_dataset("high_grid_rc", data=high_rc)
        out.create_dataset("parent_indices", data=parents)
        out.attrs["slide_id"] = row.slide_id
        out.attrs["model_id"] = MODEL_ID
        out.attrs["full_high"] = bool(len(high_idx) == n_high)
        out.attrs["complete"] = True
    tmp.replace(dest)


def target_slides() -> pd.DataFrame:
    fit_df = manifest("fit")[["slide_id", "binary_label", "image_path", "feature_path"]].copy()
    fit_df["is_neg_fit"] = fit_df["binary_label"].eq(0)
    dev_df = development()[["slide_id", "image_path", "feature_path"]].copy()
    dev_df["binary_label"] = -1
    dev_df["is_neg_fit"] = False
    df = pd.concat([fit_df, dev_df], ignore_index=True).sort_values("slide_id").reset_index(drop=True)
    if not df.slide_id.is_unique:
        raise ValueError("Duplicate slide_id in target_slides")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=4)
    args = parser.parse_args()

    device = setup(42, args.device)
    model = load_phikon_v2(device)
    df = target_slides()
    subset = df.iloc[args.shard::args.shards]
    t0 = time.perf_counter()
    done = 0
    for row in subset.itertuples(index=False):
        dest = OUT / f"{row.slide_id}.h5"
        if dest.exists():
            with h5py.File(dest, "r") as h:
                if h.attrs.get("complete", False) and h.attrs.get("slide_id") == row.slide_id:
                    done += 1
                    continue
        extract_slide(model, row, bool(row.is_neg_fit), device, dest)
        done += 1
        if done % 5 == 0 or done == len(subset):
            print(f"[shard {args.shard}] {done}/{len(subset)} ({row.slide_id}, {time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
