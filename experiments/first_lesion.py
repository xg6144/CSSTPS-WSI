"""Fit and run distinct-lesion discovery on the fixed CAMELYON16 development population."""

import argparse
import json
import math
import os
from pathlib import Path

import h5py
import numpy as np
import openslide
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_search import SearchContext, discovery_targets, round_sizes
from pmf.whole_grid_field import observe
from .anchored_readout import setup
from .cam17_score import evaluation_components
from .field_controls import CoarseScore, DIR
from .field_verifier_pilot import OUT as PILOT, development
from .train import atomic_json
from .whole_grid_data import LABELS, OUTPUT, ROOT, check_h5, local_teacher, manifest, normalize, selected_features, statistics
from .whole_grid_field import load_field


STUDY = ROOT / "runs/experiments/first_lesion_v1"
PLAN = STUDY / "protocol.json"
BUDGETS = (1, 5, 10)
POLICIES = ("coverage", "coarse", "refreshed", "diverse", "any_lesion", "first_lesion")


def verifier(device):
    path = PILOT / "verifiers.pt"
    if sha256_file(path) != json.loads((PILOT / "pilot_lock.json").read_text())["verifier_sha256"]:
        raise ValueError("Hard-negative verifier does not match the fitted model")
    head = torch.load(path, map_location=device, weights_only=True)["hard_tile"]
    return lambda high: torch.nn.functional.linear(high.float(), head["weight"], head["bias"]).flatten()


def coarse_model(device):
    path = DIR / "coarse.pt"
    if sha256_file(path) != json.loads((DIR / "lock.json").read_text())[str(path)]:
        raise ValueError("Changed direct-coarse model")
    return CoarseScore(torch.load(path, map_location=device, weights_only=True)).eval()


def load_discovery():
    lock = json.loads((STUDY / "fit_lock.json").read_text())
    if lock["plan"] != sha256_file(PLAN) or lock["model"] != sha256_file(STUDY / "heads.npz"):
        raise ValueError("Changed discovery head or protocol")
    with np.load(STUDY / "heads.npz") as data:
        return {arm: {k: data[arm + "_" + k] for k in ("weight", "bias")} for arm in ("any_lesion", "first_lesion")}


def fit_reference(row, h):
    grid = h["high_grid_rc"][:]
    if not row.binary_label:
        return np.zeros(len(grid), dtype=int), [], np.ones(len(grid), bool)
    meta = json.loads(h.attrs["metadata_json"])
    with openslide.OpenSlide(row.mask_path) as mask:
        level = mask.get_best_level_for_downsample(8. / math.sqrt(meta["mpp_x"] * meta["mpp_y"]))
        ds = mask.level_downsamples[level]
        size = (math.ceil(meta["width"] / ds), math.ceil(meta["height"] / ds))
        values = np.asarray(mask.read_region((0, 0), level, size))[:, :, 0]
    if not np.isin(np.unique(values), [0, 1, 2]).all():
        raise ValueError("Unknown tumor mask ontology")
    components, eligible = evaluation_components(values == 2, ds * meta["mpp_y"], ds * meta["mpp_x"])
    centers = np.floor((h["high_xy_level0"][:] + 64 / np.array([meta["mpp_x"], meta["mpp_y"]])) / ds).astype(int)
    x, y = centers.T
    inside = (x >= 0) & (x < components.shape[1]) & (y >= 0) & (y < components.shape[0])
    labels = np.zeros(len(grid), dtype=int)
    labels[inside] = components[y[inside], x[inside]]
    with np.load(LABELS / (row.slide_id + ".npz")) as z:
        normal = (z["diagnostic_label"] == 0) & (labels == 0) & bool(row.exhaustive_annotation)
    return labels, eligible, normal


def state_examples(labels, eligible, normal, observed, utility, rng):
    available = np.ones(len(labels), bool)
    available[observed] = False
    ids, groups = [], []
    for component in eligible:
        pool = np.flatnonzero((labels == component) & available)
        if len(pool):
            pick = rng.choice(pool, min(32, len(pool)), replace=False)
            ids.extend(pick)
            groups.extend(np.full(len(pick), 1. / len(pick)))
    neg = np.flatnonzero(normal & available)
    if len(neg):
        hard = neg[np.argsort(-utility[neg], kind="stable")[:64]]
        rest = np.setdiff1d(neg, hard)
        pick = np.r_[hard, rng.choice(rest, min(64, len(rest)), replace=False)]
        ids.extend(pick)
        groups.extend(np.full(len(pick), 1. / len(pick)))
    return np.asarray(ids, dtype=int), np.asarray(groups)


@torch.inference_mode()
def fit(device):
    if (STUDY / "fit_lock.json").exists():
        raise FileExistsError("Completed discovery fit already exists")
    device = setup(42, device)
    field, coarse = load_field("mask7", device), coarse_model(device)
    stats, teacher = statistics(device), local_teacher("mask7", device)
    annotated = set(json.loads((OUTPUT / "design.json").read_text())["mask7"])
    rng = np.random.default_rng(42)
    features, targets, weights, inventory = [], [], [], {}
    for row in manifest("fit").itertuples(index=False):
        if row.binary_label and row.slide_id not in annotated:
            continue
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            labels, eligible, normal = fit_reference(row, h)
            grid = h["high_grid_rc"][:]
            low = normalize(h["low_features"][:], "low", stats)
            parents = torch.as_tensor(h["parent_indices"][:], device=device)
            ctx = SearchContext(field, coarse, low, parents, grid)
            inventory[row.slide_id] = {"eligible": len(eligible), "eligible_with_center":
                len(np.intersect1d(labels, eligible)), "positive": int(row.binary_label)}
            def reveal(ids):
                return teacher(normalize(selected_features(h, ids), "high", stats)).clamp(-18, 18)
            for budget in BUDGETS:
                for base, policy in ((field, "refreshed"), (coarse, "static")):
                    order, logits, sizes = observe(base, low, parents, grid, reveal, budget, policy)
                    for end in np.cumsum(sizes)[:-1]:
                        ids, evidence = order[:end], logits[:end]
                        priority = ctx.priority(ids, evidence)
                        take, group = state_examples(labels, eligible, normal, ids, priority, rng)
                        if not len(take):
                            continue
                        any_hit, first_hit = discovery_targets(labels, eligible, ids)
                        features.append(ctx.features(ids, evidence, priority)[take])
                        targets.append(np.column_stack((any_hit[take], first_hit[take])))
                        weights.append(group)
        if len(inventory) % 20 == 0:
            print(f"Prepared {len(inventory)} fit slides", flush=True)
    x, y, w = np.concatenate(features), np.concatenate(targets), np.concatenate(weights)
    fitted, counts = {}, {}
    for j, arm in enumerate(("any_lesion", "first_lesion")):
        labels = y[:, j]
        balanced = np.where(labels, .5 / w[labels].sum(), .5 / w[~labels].sum()) * w * len(labels)
        model = LogisticRegression(C=.01, max_iter=500, random_state=42).fit(x, labels, sample_weight=balanced)
        if model.n_iter_.max() >= 500:
            raise ValueError("Discovery head did not converge")
        fitted[arm + "_weight"] = model.coef_[0].astype(np.float32)
        fitted[arm + "_bias"] = model.intercept_[0].astype(np.float32)
        counts[arm] = int(labels.sum())
    if counts["first_lesion"] >= counts["any_lesion"] or not counts["first_lesion"]:
        raise ValueError("First-hit training did not contain novel and repeated lesions")
    np.savez(STUDY / "heads.npz", **fitted)
    atomic_json(STUDY / "fit_lock.json", {"plan": sha256_file(PLAN), "model": sha256_file(STUDY / "heads.npz"),
                "source": sha256_file(Path(__file__)), "policy_source": sha256_file(ROOT / "pmf/lesion_search.py"),
                "tile_examples": len(y), "positive_examples": counts, "unique_fit_cases": len(inventory),
                "inventory": inventory})


@torch.inference_mode()
def predict(device, shard, shards):
    device = setup(42, device)
    heads, field, coarse = load_discovery(), load_field("mask7", device), coarse_model(device)
    stats, teacher, ranker = statistics(device), local_teacher("mask7", device), verifier(device)
    lock = sha256_file(STUDY / "fit_lock.json")
    output = STUDY / "traces"
    output.mkdir(exist_ok=True)
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    cases = development()[["slide_id", "feature_path"]].iloc[shard::shards]
    for row in cases.itertuples(index=False):
        path = output / (row.slide_id + ".npz")
        if path.exists():
            with np.load(path) as z:
                if z["lock"].item() != lock:
                    raise ValueError("Incompatible trajectory cache")
            continue
        record = {"lock": lock}
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            grid = h["high_grid_rc"][:]
            low = normalize(h["low_features"][:], "low", stats)
            parents = torch.as_tensor(h["parent_indices"][:], device=device)
            ctx = SearchContext(field, coarse, low, parents, grid)
            for budget in BUDGETS:
                for policy in POLICIES:
                    read, scores = [], []
                    def reveal(indices):
                        high = normalize(selected_features(h, indices), "high", stats)
                        read.append(indices.copy())
                        scores.append(ranker(high).cpu().numpy())
                        return teacher(high).clamp(-18, 18)
                    if policy in ("diverse", "first_lesion", "any_lesion"):
                        ids, _, _ = ctx.observe(budget, policy, reveal, heads.get(policy))
                    else:
                        base = coarse if policy == "coarse" else field
                        ids, _, _ = observe(base, low, parents, grid, reveal, budget, "static" if policy == "coarse" else policy)
                    np.testing.assert_array_equal(ids, np.concatenate(read))
                    if len(np.unique(ids)) != len(grid) * budget // 100:
                        raise ValueError("Acquisition accounting failed")
                    key = f"{policy}_{budget}"
                    record[key + "_ids"] = ids
                    record[key + "_scores"] = np.concatenate(scores)
                    if budget == 10 and policy in ("coarse", "refreshed"):
                        with np.load(PILOT / "development_predictions" / path.name) as old:
                            np.testing.assert_array_equal(ids, old["ids"][old[policy]])
                            ai = list(old["arms"]).index("hard_tile")
                            np.testing.assert_allclose(record[key + "_scores"], old["scores"][ai, old[policy]],
                                                       rtol=1e-5, atol=1e-5)
        temp = path.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez_compressed(f, **record)
        os.replace(temp, path)
        print(f"Locked all budgets for {row.slide_id}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("fit", "predict"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    with threadpool_limits(limits=2):
        if args.stage == "fit":
            fit(args.device)
        else:
            predict(args.device, args.shard, args.shards)
