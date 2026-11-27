"""Count sparse foreground predictions against all annotated tumor on an 8-micron WSI grid."""

import json
import math

import h5py
import numpy as np
import openslide
import pandas as pd

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import patient_bootstrap
from .cam17_cohort import EXTERNAL
from .train import atomic_json


def whole_truth(row, meta):
    height = math.ceil(meta["height"] * meta["mpp_y"] / 8.)
    width = math.ceil(meta["width"] * meta["mpp_x"] / 8.)
    if row.stage == "negative":
        return None, (height, width)
    with openslide.OpenSlide(row.mask_path) as mask:
        if mask.dimensions[0] < meta["width"] or mask.dimensions[1] < meta["height"]:
            raise ValueError("Dense mask dimensions mismatch")
        level = mask.get_best_level_for_downsample(8 / math.sqrt(meta["mpp_x"] * meta["mpp_y"]))
        ds = mask.level_downsamples[level]
        view = mask.read_region((0, 0), level, (math.ceil(meta["width"] / ds), math.ceil(meta["height"] / ds)))
        values = np.asarray(view)[:, :, 0]
    yy = np.floor((np.arange(height) + .5) * 8 / (meta["mpp_y"] * ds)).astype(int)
    xx = np.floor((np.arange(width) + .5) * 8 / (meta["mpp_x"] * ds)).astype(int)
    inside_y = ((np.arange(height) + .5) * 8 < meta["height"] * meta["mpp_y"]) & (yy < values.shape[0])
    inside_x = ((np.arange(width) + .5) * 8 < meta["width"] * meta["mpp_x"]) & (xx < values.shape[1])
    truth = np.zeros((height, width), dtype=bool)
    truth[np.ix_(inside_y, inside_x)] = values[np.ix_(yy[inside_y], xx[inside_x])] == 2
    return truth, (height, width)


def tile_counts(mask_bits, grid, truth, physical_size):
    height_um, width_um = physical_size
    if len(mask_bits) != len(grid) or len(np.unique(grid, axis=0)) != len(grid):
        raise ValueError("Dense prediction grid mismatch")
    pred, target, intersection = (np.zeros(len(grid), dtype=np.int64) for _ in range(3))
    offset = np.arange(16)
    for start in range(0, len(grid), 1024):
        end = min(start + 1024, len(grid))
        region = np.unpackbits(mask_bits[start:end], axis=1).reshape(-1, 16, 16).astype(bool)
        r, c = grid[start:end].T
        y, x = r[:, None] * 16 + offset, c[:, None] * 16 + offset
        valid = ((y[:, :, None] + .5) * 8 < height_um) & ((x[:, None, :] + .5) * 8 < width_um)
        region &= valid
        pred[start:end] = region.sum((1, 2))
        if truth is not None:
            yy, xx = np.minimum(y, truth.shape[0] - 1), np.minimum(x, truth.shape[1] - 1)
            gt = truth[yy[:, :, None], xx[:, None, :]] & valid
            target[start:end] = gt.sum((1, 2))
            intersection[start:end] = (region & gt).sum((1, 2))
    return pred, target, intersection


def main():
    base = EXTERNAL / "segmentation"
    cohort = pd.read_csv(EXTERNAL / "cohort.csv").sort_values("slide_id")
    paths = {p.stem: p for p in (base / "blind").glob("*.npy")}
    point_hashes = json.loads((EXTERNAL / "predictions_lock.json").read_text())
    if set(paths) != set(cohort.slide_id) or set(point_hashes) != set(paths):
        raise ValueError("Complete acquisition and dense prediction locks are required for scoring")
    hashes = {k: sha256_file(p) for k, p in paths.items()}
    lock_path = base / "blind_hashes.json"
    if lock_path.exists() and json.loads(lock_path.read_text()) != hashes:
        raise ValueError("Blind dense outputs changed since first scoring")
    atomic_json(lock_path, hashes)
    rows = []
    for row in cohort.itertuples(index=False):
        with h5py.File(row.feature_path) as h:
            meta = json.loads(h.attrs["metadata_json"])
            grid = h["high_grid_rc"][:]
        truth, _ = whole_truth(row, meta)
        total = int(truth.sum()) if truth is not None else 0
        if row.stage == "micro" and total == 0:
            raise ValueError("External micro slide has empty rasterized tumor reference")
        pred, target, intersection = tile_counts(np.load(paths[row.slide_id], allow_pickle=False), grid, truth,
                                                  (meta["height"] * meta["mpp_y"], meta["width"] * meta["mpp_x"]))
        path = EXTERNAL / "blind_predictions" / (row.slide_id + ".json")
        if sha256_file(path) != point_hashes[row.slide_id]:
            raise ValueError("Observation trajectory changed")
        predictions = json.loads(path.read_text())
        for policy, record in predictions["points"].items():
            ids = record["acquired"]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate observed region in segmentation")
            foreground, seen, tp = (int(v[ids].sum()) for v in (pred, target, intersection))
            rows.append({"slide_id": row.slide_id, "subject": row.subject, "center": row.center, "stage": row.stage,
                         "policy": policy, "total_gt": total, "observed_gt": seen, "tp": tp, "foreground": foreground,
                         "whole_dice": 2 * tp / (foreground + total) if total else np.nan,
                         "observed_dice": 2 * tp / (foreground + seen) if foreground + seen else np.nan,
                         "tumor_fraction_observed": seen / total if total else np.nan,
                         "fp_square_mm": (foreground - tp) * 64e-6})
    table = pd.DataFrame(rows)
    table.to_csv(base / "per_slide.csv", index=False)
    positive = table[table.stage.eq("micro")]
    summary = positive.groupby("policy")[["whole_dice", "observed_dice", "tumor_fraction_observed"]].mean()
    summary["normal_mean_fp_square_mm"] = table[table.stage.eq("negative")].groupby("policy").fp_square_mm.mean()
    summary.to_csv(base / "summary.csv")
    w = patient_bootstrap(cohort.subject, cohort.center)
    w = w[:, cohort.stage.eq("micro")]
    w = w[w.sum(1) > 0]
    wide = positive.pivot(index="slide_id", columns="policy", values="whole_dice").loc[cohort[cohort.stage == "micro"].slide_id]
    effects = []
    for comp in ("coverage", "static", "full"):
        difference = (wide.refreshed - wide[comp]).to_numpy()
        boot = (w @ difference) / w.sum(1)
        effects.append({"first": "refreshed", "second": comp, "mean_dice_delta": difference.mean(),
                        "lower95": np.quantile(boot, .025), "upper95": np.quantile(boot, .975)})
    pd.DataFrame(effects).to_csv(base / "paired.csv", index=False)


if __name__ == "__main__":
    main()
