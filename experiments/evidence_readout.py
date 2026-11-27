"""Obtain continuous lesion evidence on actual 20x reads and fix its normal-tissue scale."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from pmf.encoder import sha256_file
from pmf.observed_evidence import fuse_evidence, local_tumor_logit
from .cam17plus_cohort import freeze_json
from .field_segmentation import pyramid
from .focus_rank_cohort import ROOT, STUDY
from .focus_rank_fit import linear
from .focus_rank_predict import Inference
from .whole_grid_data import manifest, normalize
from .whole_grid_timing import SlideReader


OUT = ROOT/"runs/experiments/pmf_evidence_feedback_v1"


def save_npz(path, **arrays):
    """Publish only completed files, including when shards are restarted concurrently."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if sha256_file(temporary) != sha256_file(path):
                    raise ValueError(f"Existing output differs: {path}")
        finally:
            temporary.unlink(missing_ok=True)


@torch.inference_mode()
def read_tiles(model, reader, indices):
    signals, packed = [], []
    for start in range(0, len(indices), 64):
        ids = indices[start:start+64]
        pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), ids))).to(model.device)
        with torch.autocast(model.device.type, dtype=torch.bfloat16):
            levels = pyramid(model.encoder, pixels)
            pooled = model.encoder.avgpool(levels[-1].flatten(2)).flatten(1).half()
            logits = model.decoder([level.half().float() for level in levels], (64, 64))
        probabilities = F.avg_pool2d(logits.float().sigmoid(), 4)[:, 0]
        verifier = linear(normalize(pooled, "high", model.stats), model.models["verifier"])
        signals.append(torch.stack([verifier, local_tumor_logit(probabilities)], dim=1).cpu().numpy())
        packed.append(np.packbits((probabilities >= .5).flatten(1).cpu().numpy(), axis=1))
    return np.concatenate(signals), np.concatenate(packed)


def calibrate(device):
    model = Inference(device)
    normal = manifest("fit").query("binary_label == 0").sort_values("slide_id")
    verifier = json.loads((STUDY/"fit_inventory.json").read_text())["verifier"]
    decoder = json.loads((STUDY/"decoder_training.json").read_text())["slides"]
    rng = np.random.default_rng(20261124)
    values, tiles = [], {}
    for row in normal.itertuples(index=False):
        with h5py.File(row.feature_path) as h:
            xy = h["high_xy_level0"][:]
            meta = json.loads(h.attrs["metadata_json"])
        excluded = set(decoder[row.slide_id])
        for ids in verifier[row.slide_id].values():
            excluded.update(ids)
        pool = np.setdiff1d(np.arange(len(xy)), list(excluded))
        ids = rng.choice(pool, size=min(64, len(pool)), replace=False)
        tiles[row.slide_id] = ids.tolist()
        reader = SlideReader(row.image_path, meta, {"high_xy_level0": xy}, model.encoder, model.device)
        try:
            values.append(read_tiles(model, reader, ids)[0])
        finally:
            reader.close()
    x = np.concatenate(values)
    if not np.isfinite(x).all() or len(normal) != 101:
        raise ValueError("Invalid normal fit material")
    calibration = dict(median=np.median(x, axis=0).tolist(), q99=np.quantile(x, .99, axis=0).tolist())
    calibration["threshold"] = float(np.quantile(fuse_evidence(x, calibration), .99))
    save_npz(OUT/"normal_fit_signals.npz", **dict(zip(tiles, values)))
    freeze_json(OUT/"calibration.json", {**calibration, "fit_tiles": len(x), "tile_ids": tiles,
        "model": model.token, "normal_fit_signals_sha256": sha256_file(OUT/"normal_fit_signals.npz"),
        "protocol_sha256": sha256_file(OUT/"protocol.json")})
    print(f"{len(normal)} fit normal slides, {len(x)} tiles, trigger {calibration['threshold']:.5f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    calibrate(parser.parse_args().device)
