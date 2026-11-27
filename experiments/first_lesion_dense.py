"""Boundary supervision and dense hard-normal mining with a fit-only recall constraint."""

import argparse
import hashlib
import json
import os
from types import SimpleNamespace

import h5py
import numpy as np
import openslide
import torch
import torch.nn.functional as F

from pmf.encoder import load_ctranspath, sha256_file
from pmf.segmentation import ObservedROIDecoder
from .anchored_readout import setup
from .field_segmentation import SEG, dense_loss, patch_truth, pyramid
from .field_segmentation_score import whole_truth
from .field_verifier_pilot import OUT as PILOT, development
from .first_lesion import PLAN, STUDY
from .train import atomic_json
from .whole_grid_data import ENCODER, LABELS, OUTPUT, ROOT, check_h5, manifest
from .whole_grid_timing import SlideReader


DENSE = STUDY / "dense"
ARMS = ("random", "hard")


def base_decoder(device):
    path = SEG / "model.pt"
    if sha256_file(path) != json.loads((SEG / "lock.json").read_text())["model_sha256"]:
        raise ValueError("Changed original segmentation decoder")
    model = ObservedROIDecoder(width=32).to(device).eval()
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device)["model"])
    return model


def adapted_head(arm, device):
    path = DENSE / (arm + ".pt")
    lock = json.loads((DENSE / "lock.json").read_text())
    if lock["plan"] != sha256_file(PLAN) or lock["heads"][arm] != sha256_file(path):
        raise ValueError("Changed dense adaptation checkpoint")
    payload = torch.load(path, weights_only=True, map_location=device)
    layer = torch.nn.Conv2d(32, 1, 1).to(device).eval()
    layer.load_state_dict(payload["head"])
    return layer, payload["threshold"]


def encoder_model(device):
    path = ROOT / "weights/ctranspath/ctranspath.pth"
    if sha256_file(path) != ENCODER:
        raise ValueError("Unexpected CTransPath weights")
    return load_ctranspath(path, device=device)


def head_logits(head, hidden):
    with torch.autocast(hidden.device.type, dtype=torch.bfloat16):
        raw = head(hidden.float())
        return F.interpolate(raw, size=(64, 64), mode="bilinear", align_corners=False)[:, 0].float()


def probability8(logits):
    return F.avg_pool2d(logits[:, None].sigmoid(), 4)[:, 0]


@torch.no_grad()
def hidden_tiles(reader, ids, encoder, base, device):
    hidden = []
    for start in range(0, len(ids), 64):
        chunk = ids[start:start+64]
        pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), chunk))).to(device)
        # The frozen 1x1 convolution casts its FP32 input directly to BF16 under autocast.
        hook = base.output.register_forward_pre_hook(lambda _m, inputs: hidden.append(inputs[0].detach().bfloat16()))
        try:
            with torch.autocast(device.type, dtype=torch.bfloat16):
                features = pyramid(encoder, pixels)
                outputs = base([v.half().float() for v in features], (64, 64))[:, 0].float()
        finally:
            hook.remove()
        if not start:
            torch.testing.assert_close(head_logits(base.output, hidden[-1]), outputs, atol=0, rtol=0)
    joined = torch.cat(hidden)
    if len(joined) != len(ids):
        raise ValueError("Expected one dense feature map per actual tile")
    return joined


def dense_ids(row, pilot, rng):
    if not row.binary_label:
        r = pilot[row.slide_id]
        return np.union1d(r["hard"], r["random"]).astype(int)
    with np.load(LABELS / (row.slide_id + ".npz")) as z:
        frac, local = z["tumor_fraction"], z["diagnostic_label"]
    tiles = []
    for condition, limit in (((frac > 0) & (frac < .9), 128), (frac >= .9, 96), (local == 0, 32)):
        allowed = np.flatnonzero(condition)
        tiles.extend(rng.choice(allowed, min(limit, len(allowed)), replace=False))
    return np.sort(np.asarray(tiles, dtype=int))


def reference_pixels(truth, grid):
    offsets = np.arange(16)
    yy = grid[:, 0, None] * 16 + offsets
    xx = grid[:, 1, None] * 16 + offsets
    valid = (yy[:, :, None] < truth.shape[0]) & (xx[:, None, :] < truth.shape[1])
    return truth[np.minimum(yy, truth.shape[0]-1)[:, :, None], np.minimum(xx, truth.shape[1]-1)[:, None, :]] & valid


def recall_threshold(predictions):
    """Largest threshold retaining each calibration case's baseline true-positive count."""
    thresholds = []
    for base, new, truth in predictions:
        need = int((base[truth] >= .5).sum())
        if need:
            values = new[truth]
            thresholds.append(float(np.partition(values, len(values) - need)[len(values) - need]))
    if not thresholds:
        raise ValueError("Calibration contained no baseline true positives")
    return min(thresholds)


def calibration_ids(frame):
    key = lambda s: hashlib.sha256(("dense-cal:" + s).encode()).digest()
    positives = frame[frame.binary_label.eq(1)]
    chosen = [min(g.slide_id, key=key) for _, g in positives.groupby("lesion_class")]
    return set(chosen + sorted(frame[frame.binary_label.eq(0)].slide_id, key=key)[:20])


@torch.no_grad()
def training_material(encoder, base, device):
    rng = np.random.default_rng(42)
    fit = manifest("fit")
    annotated = json.loads((OUTPUT / "design.json").read_text())["mask7"]
    fit = fit[fit.binary_label.eq(0) | fit.slide_id.isin(annotated)]
    calibration = calibration_ids(fit)
    pilot = {r["slide_id"]: r for r in json.loads((PILOT / "fit_tiles.json").read_text())}
    maps, targets, arm_ids = [], [], {arm: [] for arm in ARMS}
    held, inventory, offset = [], {}, 0
    for row in fit.itertuples(index=False):
        ids = dense_ids(row, pilot, rng)
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            meta = json.loads(h.attrs["metadata_json"])
            xy = h["high_xy_level0"][:]
            grid = h["high_grid_rc"][:][ids]
        reader = SlideReader(row.image_path, meta, {"high_xy_level0": xy}, encoder, device)
        try:
            x = hidden_tiles(reader, ids, encoder, base, device)
        finally:
            reader.close()
        with torch.no_grad():
            old = probability8(head_logits(base.output, x)).cpu().numpy()
        if row.slide_id in calibration:
            if row.binary_label:
                truth, _ = whole_truth(SimpleNamespace(stage=row.lesion_class, mask_path=row.mask_path), meta)
                mask8 = reference_pixels(truth, grid)
            else:
                mask8 = np.zeros(old.shape, dtype=bool)
            held.append((row.slide_id, bool(row.binary_label), x, old, mask8))
            inventory[row.slide_id] = {"role": "calibration", "ids": ids.tolist()}
            continue
        if row.binary_label:
            with openslide.OpenSlide(row.mask_path) as mask:
                y = np.stack([patch_truth(mask, xy[i], meta, bool(row.exhaustive_annotation)) for i in ids])
            valid = (y >= 0).any((1, 2))
            x, y, ids = x[valid], y[valid], ids[valid]
            views = {arm: np.arange(len(ids)) for arm in ARMS}
        else:
            y = np.zeros((len(x), 64, 64), dtype=np.int8)
            seq = rng.permutation(len(ids))
            k = min(8, len(ids) // 2)
            if not k:
                raise ValueError("Missing hard-negative comparison candidates")
            common, rest = seq[:k], seq[k:]
            area = (old >= .5).mean((1, 2))
            order = np.lexsort((ids[rest], -old[rest].mean((1, 2)), -area[rest]))
            views = {"random": np.r_[common, rest[:k]], "hard": np.r_[common, rest[order[:k]]]}
        keep = np.union1d(views["random"], views["hard"])
        maps.append(x[keep])
        targets.append(torch.as_tensor(y[keep], device=device))
        inventory[row.slide_id] = {"role": "train", **{k: ids[v].tolist() for k, v in views.items()}}
        for arm, view in views.items():
            arm_ids[arm].extend(offset + np.searchsorted(keep, view))
        offset += len(keep)
    return torch.cat(maps), torch.cat(targets), arm_ids, held, inventory


def fit(device):
    DENSE.mkdir(exist_ok=True)
    if (DENSE / "lock.json").exists():
        raise FileExistsError("Dense adaptation is already locked")
    device = setup(42, device)
    encoder, base = encoder_model(device), base_decoder(device)
    x, truth, choices, held, inventory = training_material(encoder, base, device)
    atomic_json(DENSE / "tile_inventory.json", inventory)
    valid_border = (truth > 0) & (F.max_pool2d((truth == 0).float()[:, None], 5, stride=1, padding=2)[:, 0] > 0)
    calibration, models = {}, {}
    for arm in ARMS:
        head = torch.nn.Conv2d(32, 1, 1).to(device)
        head.load_state_dict(base.output.state_dict())
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.0001)
        ids = np.asarray(choices[arm])
        for epoch in range(15):
            sequence = np.random.default_rng(42 + epoch).permutation(ids)
            for start in range(0, len(sequence), 16):
                ix = sequence[start:start + 16]
                output = head_logits(head, x[ix])
                border = valid_border[ix]
                loss = dense_loss(output, truth[ix])
                if border.any():
                    loss = loss + .5 * F.softplus(-output[border]).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        head.eval()
        with torch.no_grad():
            predictions = [(sid, positive, old, probability8(head_logits(head, features)).cpu().numpy(), target)
                           for sid, positive, features, old, target in held]
        threshold = recall_threshold([(old, p, gt) for _, positive, old, p, gt in predictions if positive])
        calibration[arm] = {}
        for sid, positive, old, new, gt in predictions:
            original_tp = int((old[gt] >= .5).sum())
            adapted_tp = int((new[gt] >= threshold).sum())
            if adapted_tp < original_tp:
                raise ValueError("Fit calibration recall constraint failed")
            calibration[arm][sid] = {"positive": positive, "reference_pixels": int(gt.sum()), "base_tp": original_tp,
                "adapted_tp": adapted_tp, "base_fp": int((old[~gt] >= .5).sum()),
                "adapted_fp": int((new[~gt] >= threshold).sum())}
        dest = DENSE / (arm + ".pt")
        torch.save({"head": head.state_dict(), "threshold": threshold}, dest)
        models[arm] = sha256_file(dest)
        print(f"{arm}: {len(ids)} training tiles, threshold {threshold:.6f}", flush=True)
    atomic_json(DENSE / "calibration.json", calibration)
    atomic_json(DENSE / "lock.json", {"plan": sha256_file(PLAN), "heads": models,
                "inventory": sha256_file(DENSE / "tile_inventory.json"), "calibration": sha256_file(DENSE / "calibration.json"),
                "train_cases": sum(r["role"] == "train" for r in inventory.values()), "calibration_cases": len(held),
                "train_tiles_per_arm": {k:len(v) for k,v in choices.items()}, "calibration_pretrained_on_same_fit_pool": True})


@torch.inference_mode()
def predict(device, shard, shards):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    device = setup(42, device)
    encoder, base = encoder_model(device), base_decoder(device)
    heads = {arm: adapted_head(arm, device) for arm in ARMS}
    folder = DENSE / "predictions"
    folder.mkdir(exist_ok=True)
    lock = sha256_file(DENSE / "lock.json")
    for row in development()[["slide_id", "image_path", "feature_path"]].iloc[shard::shards].itertuples(index=False):
        path = folder / (row.slide_id + ".npz")
        tracefile = STUDY / "traces" / path.name
        if path.exists():
            with np.load(path) as z:
                if z["lock"].item() != lock or z["trace"].item() != sha256_file(tracefile):
                    raise ValueError("Incompatible dense prediction")
            continue
        with np.load(tracefile) as z:
            ids = np.union1d(z["refreshed_10_ids"], z["first_lesion_10_ids"])
        with h5py.File(row.feature_path) as h:
            meta = json.loads(h.attrs["metadata_json"])
            xy = h["high_xy_level0"][:]
        reader = SlideReader(row.image_path, meta, {"high_xy_level0": xy}, encoder, device)
        masks = {k: [] for k in ("original", "hard_cal", "hard_half", "random_cal", "random_half")}
        try:
            for start in range(0, len(ids), 64):
                batch = ids[start:start + 64]
                hidden = hidden_tiles(reader, batch, encoder, base, device)
                binary = {"original": probability8(head_logits(base.output, hidden)) >= .5}
                for arm, (head, threshold) in heads.items():
                    p = probability8(head_logits(head, hidden))
                    binary[arm + "_cal"], binary[arm + "_half"] = p >= threshold, p >= .5
                for key, foreground in binary.items():
                    masks[key].append(np.packbits(foreground.flatten(1).cpu().numpy(), axis=1))
        finally:
            reader.close()
        temp = path.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez_compressed(f, ids=ids, lock=lock, trace=sha256_file(tracefile),
                                **{k: np.concatenate(v) for k,v in masks.items()})
        os.replace(temp, path)
        print(f"Dense paired predictions {row.slide_id}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "predict"))
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if args.stage == "fit":
        fit(args.device)
    else:
        predict(args.device, args.shard, args.shards)
