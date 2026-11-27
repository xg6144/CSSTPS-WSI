"""Test anatomically aligned 5x CTransPath tokens in the existing ten-percent planner."""

import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from pmf.encoder import load_ctranspath, sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.whole_grid_field import child_slots, observe
from .anchored_readout import setup
from .cam17_score import cluster_auc, truth_at_tile_centers
from .field_controls import CoarseScore, DIR
from .field_segmentation import pyramid
from .field_verifier_pilot import OUT, POLICIES, bootstrap_weights, check_lock, development, logistic
from .train import atomic_json
from .whole_grid_data import ROOT, check_h5, local_teacher, manifest, normalize, selected_features, statistics
from .whole_grid_field import load_field
from .whole_grid_timing import SlideReader


PLAN = OUT / "spatial_protocol.json"
LAYOUTS = ("base", "spatial", "shifted")


def spatial_tokens(row, h, parent_ids, encoder, device):
    coords = {"low_xy_level0": h["low_xy_level0"][:]}
    reader = SlideReader(row.image_path, json.loads(h.attrs["metadata_json"]), coords, encoder, device)
    tokens, errors = [], []
    reference = h["low_features"][:]
    try:
        for start in range(0, len(parent_ids), 64):
            chunk = parent_ids[start:start + 64]
            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), chunk))).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                last = pyramid(encoder, pixels)[-1]
                pooled = encoder.avgpool(last.flatten(2)).flatten(1).half()
            cached = torch.as_tensor(reference[chunk], device=device)
            errors.append((pooled.float() - cached.float()).abs().max())
            spots = F.interpolate(last.float(), size=(4, 4), mode="bilinear", align_corners=False)
            tokens.append(spots.permute(0, 2, 3, 1).reshape(len(chunk), 16, -1))
    finally:
        reader.close()
    error = float(torch.stack(errors).max())
    # Different batch sizes can alter BF16 rounding. Spatial and pooled features use the same crop.
    if error > .05:
        raise ValueError(f"Low-power raw/cache mismatch on {row.slide_id}: {error}")
    return torch.cat(tokens), error


@torch.inference_mode()
def fit(device):
    if (OUT / "spatial_probe.pt").exists():
        raise FileExistsError("The spatial probe is already fitted")
    lock = check_lock()
    device = setup(42, device)
    encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=device)
    stats = statistics(device)
    inventory = {r["slide_id"]: r for r in json.loads((OUT / "fit_tiles.json").read_text())}
    x, y, errors = [], [], []
    for row in manifest("fit").itertuples(index=False):
        if row.slide_id not in inventory:
            continue
        case = inventory[row.slide_id]
        idx = np.asarray(case["base_0"] + case["base_1"], dtype=int)
        label = np.r_[np.zeros(len(case["base_0"]), dtype=int), np.ones(len(case["base_1"]), dtype=int)]
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            parents, inverse = np.unique(h["parent_indices"][:][idx], return_inverse=True)
            slot = child_slots(h["high_grid_rc"][:][idx])
            tokens, error = spatial_tokens(row, h, parents, encoder, device)
        x.append(normalize(tokens[inverse, slot], "low", stats).float().cpu().numpy())
        y.append(label)
        errors.append(error)
    targets = np.concatenate(y)
    probe = logistic(np.concatenate(x), targets)
    torch.save(probe, OUT / "spatial_probe.pt")
    atomic_json(OUT / "spatial_lock.json", {"pilot_sha256": lock, "plan_sha256": sha256_file(PLAN),
                "probe_sha256": sha256_file(OUT / "spatial_probe.pt"), "examples": len(targets),
                "positive": int(targets.sum()), "fitted_slides": len(x), "max_low_pool_cache_error": max(errors)})


class SpatialPrior(torch.nn.Module):
    def __init__(self, model, scores):
        super().__init__()
        self.model = model
        self.register_buffer("scores", scores)

    def forward(self, low, parents, slots):
        prior, tail, _ = self.model(low, parents, slots)
        local = self.scores[parents, slots]
        sums = torch.zeros(len(low), device=low.device).scatter_add_(0, parents, local)
        counts = torch.bincount(parents, minlength=len(low)).clamp_min(1)
        return prior + local - (sums / counts)[parents], tail, None

    def updated_scores(self, *args):
        return self.model.updated_scores(*args)


def layout_scores(scores, layout):
    if layout == "spatial":
        return scores
    if layout == "shifted":
        return scores.reshape(-1, 4, 4).roll((2, 2), (1, 2)).flatten(1)
    raise ValueError("Invalid spatial layout")


@torch.inference_mode()
def predict(device, shard, shards):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    prior_lock = check_lock()
    lockfile = OUT / "spatial_lock.json"
    meta = json.loads(lockfile.read_text())
    if (meta["pilot_sha256"] != prior_lock or meta["plan_sha256"] != sha256_file(PLAN) or
            meta["probe_sha256"] != sha256_file(OUT / "spatial_probe.pt")):
        raise ValueError("Spatial model lock changed")
    device = setup(42, device)
    encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=device)
    state = torch.load(OUT / "spatial_probe.pt", map_location=device, weights_only=True)
    models = {"refreshed": load_field("mask7", device),
              "coarse": CoarseScore(torch.load(DIR / "coarse.pt", weights_only=True, map_location=device)).eval()}
    stats, teacher = statistics(device), local_teacher("mask7", device)
    folder = OUT / "spatial_predictions"
    folder.mkdir(exist_ok=True)
    cases = development()[["slide_id", "feature_path", "image_path"]].iloc[shard::shards]
    for row in cases.itertuples(index=False):
        path = folder / (row.slide_id + ".npz")
        if path.exists():
            with np.load(path) as z:
                if z["lock"].item() != sha256_file(lockfile):
                    raise ValueError("Cached spatial trace belongs to a different model")
            continue
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            low = normalize(h["low_features"][:], "low", stats)
            parents = torch.as_tensor(h["parent_indices"][:], device=device)
            grid = h["high_grid_rc"][:]
            slots = torch.as_tensor(child_slots(grid), device=device).long()
            features, error = spatial_tokens(row, h, np.arange(len(low)), encoder, device)
            spots = F.linear(normalize(features, "low", stats).float(), state["weight"], state["bias"]).squeeze(-1)
            pack = {"lock": sha256_file(lockfile), "raw_pool_max_error": error}
            for policy, base in models.items():
                for layout in LAYOUTS:
                    model = base if layout == "base" else SpatialPrior(base, layout_scores(spots, layout))
                    key = policy + "_" + layout
                    child, tail, _ = model(low, parents, slots)
                    priority = .5 * child + .5 * tail[parents]
                    logits = []
                    def reveal(indices):
                        value = teacher(normalize(selected_features(h, indices), "high", stats))
                        logits.append(value)
                        return value.clamp(-18, 18)
                    traversal = "static" if policy == "coarse" else "refreshed"
                    ids, _, _ = observe(model, low, parents, grid, reveal, 10, traversal)
                    pack[key + "_ids"] = ids
                    pack[key + "_logits"] = torch.cat(logits).cpu().numpy()
                    pack[key + "_prior"] = priority.cpu().numpy()
        with np.load(OUT / "development_predictions" / path.name) as baseline:
            for policy in POLICIES:
                indices = baseline["ids"][baseline[policy]]
                np.testing.assert_array_equal(indices, pack[policy + "_base_ids"])
                np.testing.assert_allclose(baseline["scores"][0, baseline[policy]],
                                           pack[policy + "_base_logits"], atol=1e-5, rtol=1e-6)
        temp = path.with_suffix(".part")
        with temp.open("wb") as file:
            np.savez_compressed(file, **pack)
        os.replace(temp, path)
        print(f"Spatial matched acquisition {row.slide_id}", flush=True)


def mixed_parent_concordance(labels, eligible, parents, scores):
    positive = np.isin(labels, eligible)
    values = []
    for parent in np.unique(parents[positive]):
        ids = np.flatnonzero(parents == parent)
        p, n = scores[ids[positive[ids]]], scores[ids[labels[ids] == 0]]
        if len(p) and len(n):
            diff = p[:, None] - n[None, :]
            values.append(np.mean((diff > 0) + .5 * (diff == 0)))
    return float(np.mean(values)) if values else np.nan, len(values)


def evaluate():
    frame = development()
    all_matches, observations, deltas, rows = {}, [], [], []
    lock = sha256_file(OUT / "spatial_lock.json")
    for row in frame.itertuples(index=False):
        labels, eligible = truth_at_tile_centers(row)
        with h5py.File(row.feature_path) as h:
            grid, parents = h["high_grid_rc"][:], h["parent_indices"][:]
        case = all_matches[row.slide_id] = {}
        with np.load(OUT / "spatial_predictions" / (row.slide_id + ".npz")) as z:
            if z["lock"].item() != lock:
                raise ValueError("Incompatible spatial trace")
            for policy in POLICIES:
                for layout in LAYOUTS:
                    key = policy + "_" + layout
                    ids, logits = z[key + "_ids"], z[key + "_logits"]
                    if len(ids) != len(grid) // 10 or len(np.unique(ids)) != len(ids):
                        raise ValueError("Invalid budget")
                    peak = peak_indices(grid, ids, logits)
                    case[key] = match_lesions(logits[peak], labels[ids[peak]], eligible)
                    auc, count = mixed_parent_concordance(labels, eligible, parents, z[key + "_prior"])
                    reached = len(set(labels[ids]).intersection(eligible))
                    observations.append({"role": row.role, "slide_id": row.slide_id, "stage": row.stage, "policy": policy,
                        "layout": layout, "lesions": len(eligible), "reached": reached, "mixed_parents": count,
                        "within_parent_concordance": auc, "top3": np.sort(np.clip(logits, -18, 18))[-3:].mean()})
    cases = pd.DataFrame(observations)
    cases.to_csv(OUT / "spatial_per_slide.csv", index=False)
    for role, sub in frame.groupby("role"):
        weights = bootstrap_weights(sub.reset_index(drop=True))
        positive = sub.stage.eq("micro").to_numpy()
        sampled = {}
        for (policy, layout), g in cases[cases.role == role].groupby(["policy", "layout"]):
            key = policy + "_" + layout
            g = g.set_index("slide_id").loc[sub.slide_id]
            series = [all_matches[s][key] for s in sub.slide_id]
            curve = froc_weighted(froc_inputs(series), weights)
            valid = g.within_parent_concordance.notna().to_numpy()
            mixed_w = weights[:, valid]
            with np.errstate(divide="ignore", invalid="ignore"):
                metrics = {"froc": curve.mean(1), "sensitivity_one_fp": curve[:, 2],
                           "lesion_reach": (weights @ g.reached.to_numpy()) / (weights @ g.lesions.to_numpy()),
                           "slide_reach": (weights[:, positive] @ (g.reached.to_numpy()[positive] > 0)) /
                                          weights[:, positive].sum(1),
                           "top3_auroc": cluster_auc(g.top3.to_numpy()[None], positive, weights),
                           "within_parent_concordance": (mixed_w @ g.within_parent_concordance.to_numpy()[valid]) /
                                                        mixed_w.sum(1)}
            sampled[policy, layout] = metrics
            rows.append({"role": role, "policy": policy, "layout": layout, "lesions": int(g.lesions.sum()),
                         "reached": int(g.reached.sum()), "mixed_slides": valid.sum(),
                         "mixed_parents": g.mixed_parents.sum(), **{k: v[0] for k, v in metrics.items()}})
        pairs = [((p, "spatial"), (p, cmp)) for p in POLICIES for cmp in ("base", "shifted")]
        pairs += [(("refreshed", "spatial"), ("coarse", "spatial"))]
        for a, b in pairs:
            for metric, first in sampled[a].items():
                diff = first - sampled[b][metric]
                lo, hi = np.nanquantile(diff[1:], [.025, .975])
                deltas.append({"role": role, "first": "/".join(a), "second": "/".join(b), "metric": metric,
                               "delta": diff[0], "lower95": lo, "upper95": hi})
    pd.DataFrame(rows).to_csv(OUT / "spatial_summary.csv", index=False)
    pd.DataFrame(deltas).to_csv(OUT / "spatial_paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict", "evaluate"))
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.stage == "fit":
            fit(args.device)
        elif args.stage == "predict":
            predict(args.device, args.shard, args.shards)
        else:
            evaluate()
