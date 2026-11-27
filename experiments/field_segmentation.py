"""Few-mask training and blind dense ROI inference with the existing PMF segmentation decoder."""

import argparse
import json
import math
import os
from pathlib import Path
import time

import h5py
import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.encoder import load_ctranspath, sha256_file
from pmf.segmentation import ObservedROIDecoder
from pmf.wsi import WSITileDataset
from .anchored_readout import setup
from .cam17_cohort import EXTERNAL
from .train import atomic_json
from .whole_grid_data import ENCODER, LABELS, OUTPUT, ROOT, manifest
from .whole_grid_timing import SlideReader


SEG = EXTERNAL / "segmentation"
PROTOCOL = EXTERNAL / "segmentation_protocol.json"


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


def sources():
    paths = [PROTOCOL, OUTPUT / "design.json", ROOT / "pmf/segmentation.py", ROOT / "pmf/wsi.py",
             ROOT / "experiments/field_segmentation.py", ROOT / "experiments/field_segmentation_score.py",
             ROOT / "weights/ctranspath/ctranspath.pth"]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}


def training_tiles(row, h, rng):
    if not row.binary_label:
        return rng.choice(len(h["high_features"]), size=min(8, len(h["high_features"])), replace=False)
    with np.load(LABELS / (row.slide_id + ".npz")) as mask:
        tumor, labels = mask["tumor_fraction"], mask["diagnostic_label"]
    groups = ((tumor >= .5, 96), ((tumor > 0) & (tumor < .5), 48), (labels == 0, 32))
    picks = []
    for condition, count in groups:
        allowed = np.flatnonzero(condition)
        picks.extend(rng.choice(allowed, size=min(count, len(allowed)), replace=False))
    return np.sort(np.asarray(picks, dtype=int))


def patch_truth(mask, xy, meta, exhaustive):
    # Sample the same 128-micron physical field as the RGB tile. Off-slide and unknown remain ignored.
    spacing = np.array([meta["mpp_x"], meta["mpp_y"]])
    level = mask.get_best_level_for_downsample(2. / math.sqrt(np.prod(spacing)))
    ds = mask.level_downsamples[level]
    size = np.ceil(128. / (ds * spacing)).astype(int) + 1
    values = np.asarray(mask.read_region(tuple(map(int, xy)), level, tuple(size)))[:, :, 0]
    centers = (np.arange(64) + .5) * 2.
    xx = (centers / (ds * spacing[0])).astype(int)
    yy = (centers / (ds * spacing[1])).astype(int)
    values = values[np.ix_(yy, xx)]
    target = np.full((64, 64), -1, dtype=np.int8)
    if exhaustive:
        target[values == 1] = 0
    target[values == 2] = 1
    return target


@torch.no_grad()
def training_data(encoder, device):
    rng = np.random.default_rng(42)
    annotated = set(json.loads((OUTPUT / "design.json").read_text())["mask7"])
    maps, targets, inventory = [[], [], []], [], {}
    max_equivalence_error = 0.
    for row in manifest("fit").itertuples(index=False):
        if row.binary_label and row.slide_id not in annotated:
            continue
        with h5py.File(row.feature_path) as h:
            meta = json.loads(h.attrs["metadata_json"])
            tiles = training_tiles(row, h, rng)
            xy = h["high_xy_level0"][:][tiles]
        if not len(tiles):
            continue
        images = WSITileDataset(row.image_path, xy, meta, .5)
        mask = openslide.OpenSlide(row.mask_path) if row.binary_label else None
        kept = []
        try:
            for start in range(0, len(tiles), 24):
                local = np.arange(start, min(start + 24, len(tiles)))
                truth = np.stack([patch_truth(mask, xy[i], meta, bool(row.exhaustive_annotation)) for i in local]
                                 if mask is not None else [np.zeros((64, 64), dtype=np.int8) for _ in local])
                valid = (truth >= 0).any(axis=(1, 2))
                if not np.any(valid):
                    continue
                pixels = torch.stack([images[i] for i in local[valid]]).to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    features = pyramid(encoder, pixels)
                    if not targets:
                        # Check the tapped final map reproduces the official global pooled encoder features.
                        ref = encoder(pixels).float()
                        pooled = encoder.avgpool(features[-1].flatten(2)).flatten(1).float()
                        max_equivalence_error = float((ref - pooled).abs().max())
                        torch.testing.assert_close(ref, pooled, atol=.002, rtol=.002)
                for container, values in zip(maps, features):
                    container.append(values.half())
                targets.append(torch.as_tensor(truth[valid], device=device))
                kept.extend(tiles[local[valid]].tolist())
        finally:
            images.close()
            if mask is not None:
                mask.close()
        inventory[row.slide_id] = kept
    return [torch.cat(v) for v in maps], torch.cat(targets), inventory, max_equivalence_error


def dense_loss(logits, truth):
    valid = truth >= 0
    label = (truth > 0).float()
    bce = F.binary_cross_entropy_with_logits(logits[valid], label[valid])
    probabilities = logits.sigmoid() * valid
    intersection = (probabilities * label).sum((-2, -1))
    denominator = (probabilities + label).sum((-2, -1))
    dice = 1. - (2 * intersection + 1) / (denominator + 1)
    return bce + dice.mean()


def train(device):
    SEG.mkdir(exist_ok=True)
    if (SEG / "model.pt").exists():
        raise FileExistsError("A frozen dense decoder already exists")
    device = setup(42, device)
    weights = ROOT / "weights/ctranspath/ctranspath.pth"
    if sha256_file(weights) != ENCODER:
        raise ValueError("Dense encoder provenance mismatch")
    encoder = load_ctranspath(weights, device=device)
    maps, truth, inventory, equivalence = training_data(encoder, device)
    decoder = ObservedROIDecoder(width=32).to(device)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=3e-4, weight_decay=1e-4)
    history = []
    for epoch in range(25):
        losses = []
        for part in np.array_split(np.random.default_rng(42 + epoch).permutation(len(truth)), math.ceil(len(truth) / 16)):
            batch = torch.as_tensor(part, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                output = decoder([v[batch].float() for v in maps], (64, 64))
                loss = dense_loss(output[:, 0].float(), truth[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        print(f"Dense fit epoch {epoch + 1}/25, loss {history[-1]:.4f}", flush=True)
    torch.save({"model": decoder.state_dict(), "seed": 42, "width": 32}, SEG / "model.pt")
    atomic_json(SEG / "fit_tiles.json", inventory)
    atomic_json(SEG / "lock.json", {"model_sha256": sha256_file(SEG / "model.pt"), "sources": sources(),
                "fit_slide_ids": sorted(inventory), "fit_tiles": len(truth), "loss": history,
                "positive_pixels": int((truth == 1).sum()), "unknown_pixels": int((truth == -1).sum()),
                "original_encoder_pooling_max_error": equivalence, "threshold": .5})


@torch.inference_mode()
def dense_slide(row, encoder, decoder, device, output):
    with h5py.File(row.feature_path) as h:
        meta = json.loads(h.attrs["metadata_json"])
        arrays = {"high_xy_level0": h["high_xy_level0"][:]}
    # The complete reference scans all tissue. Sparse methods subsequently retain only observations
    # recorded by the independent frozen acquisition policy. All tile forwards are independent.
    reader = SlideReader(row.image_path, meta, arrays, encoder, device)
    n = len(arrays["high_xy_level0"])
    packed = np.empty((n, 32), dtype=np.uint8)
    try:
        for start in range(0, n, 64):
            end = min(start + 64, n)
            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), range(start, end)))).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                levels = pyramid(encoder, pixels)
                logits = decoder([v.half().float() for v in levels], (64, 64))
            decision = F.avg_pool2d(logits.float().sigmoid(), 4)[:, 0] >= .5
            packed[start:end] = np.packbits(decision.flatten(1).cpu().numpy(), axis=1)
    finally:
        reader.close()
    part = output.with_suffix(".part")
    with part.open("wb") as f:
        np.save(f, packed, allow_pickle=False)
    os.replace(part, output)


def predict(device, shard, shards):
    torch.set_num_threads(1)
    device = torch.device(device)
    lock = json.loads((SEG / "lock.json").read_text())
    if lock["sources"] != sources() or lock["model_sha256"] != sha256_file(SEG / "model.pt"):
        raise ValueError("Dense model lock mismatch")
    encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=device)
    decoder = ObservedROIDecoder(width=32).to(device).eval()
    decoder.load_state_dict(torch.load(SEG / "model.pt", map_location=device, weights_only=True)["model"])
    frame = pd.read_csv(EXTERNAL / "cohort.csv", usecols=["slide_id", "feature_path", "image_path"])
    pending = list(frame.sort_values("slide_id").iloc[shard::shards].itertuples(index=False))
    directory = SEG / "blind"
    directory.mkdir(exist_ok=True)
    while pending:
        ready = [row for row in pending if Path(row.feature_path).exists()]
        for row in ready:
            dest = directory / (row.slide_id + ".npy")
            if not dest.exists():
                dense_slide(row, encoder, decoder, device, dest)
            pending.remove(row)
            print(f"Dense prediction completed {row.slide_id}", flush=True)
        if pending and not ready:
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "predict"))
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "train":
        train(args.device)
    else:
        predict(args.device, args.shard, args.shards)
