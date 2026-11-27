"""Paired WSI comparisons, actual tumor-tile reach and the registered official-test decision."""

import json
import math

import h5py
import numpy as np
import openslide
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
import torch
from .diagnostic_masks import rectangle_fractions
from .train import atomic_json
from .utility_metrics import bootstrap_seedmean_auc
from .whole_grid_data import LABELS, OUTPUT, PLAN, REGIMES, SEEDS, manifest
from .whole_grid_heads import TRIALS


def mask_fraction(row):
    existing = LABELS / (row.slide_id + ".npz")
    if existing.exists():
        with np.load(existing) as f:
            return f["tumor_fraction"]
    with h5py.File(row.feature_path) as h:
        xy = h["high_xy_level0"][:]
        meta = json.loads(h.attrs["metadata_json"])
    if not row.binary_label:
        return np.zeros(len(xy), dtype=np.float32)
    with openslide.OpenSlide(row.mask_path) as mask:
        if mask.dimensions[0] < meta["width"] or mask.dimensions[1] < meta["height"]:
            raise ValueError("Inadequate annotation dimensions")
        mpp = math.sqrt(meta["mpp_x"] * meta["mpp_y"])
        level = mask.get_best_level_for_downsample(8. / mpp)
        ds = mask.level_downsamples[level]
        dims = math.ceil(meta["width"] / ds), math.ceil(meta["height"] / ds)
        values = np.asarray(mask.read_region((0, 0), level, dims))[:, :, 0]
    if not np.isin(np.unique(values), [0, 1, 2]).all():
        raise ValueError("Unexpected mask ontology")
    native_tile_size = [math.ceil(128. / meta["mpp_x"]), math.ceil(128. / meta["mpp_y"])]
    return rectangle_fractions(values == 2, xy, native_tile_size, ds)


def load_predictions():
    parts = []
    for arch, trained in TRIALS:
        for seed in SEEDS:
            path = OUTPUT / f"{arch}_{trained}_s{seed}"
            done = json.loads((path / "complete.json").read_text())
            if (done["checkpoint_sha256"] != sha256_file(path / "final.pt") or
                    done["predictions_sha256"] != sha256_file(path / "development.csv")):
                raise ValueError("Saved prediction or model mismatch")
            df = pd.read_csv(path / "development.csv").assign(architecture=arch, trained=trained, seed=seed)
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


def metrics(group):
    y, score = group.binary_label.to_numpy(), group.logit.to_numpy()
    micro = (y == 0) | group.lesion_class.eq("micro").to_numpy()
    return {"auroc": roc_auc_score(y, score), "auprc": average_precision_score(y, score),
            "micro_auroc": roc_auc_score(y[micro], score[micro]),
            "bce": float(np.mean(np.logaddexp(0., score) - y * score)),
            "mean_high_tiles": group.high_tiles.mean()}


def contrasts(data, pairs):
    keys = ["architecture", "trained", "view"]
    groups = data.groupby(keys)
    base = data.drop_duplicates("slide_id").sort_values("slide_id")
    ids = base.slide_id.tolist()
    y = base.binary_label.to_numpy()
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(20261119)
    sp = rng.integers(len(pos), size=(10000, len(pos)))
    sn = rng.integers(len(neg), size=(10000, len(neg)))
    bootstrap, means, result = {}, {}, []
    for a, b in pairs:
        for k in (a, b):
            if k not in bootstrap:
                wide = groups.get_group(k).pivot(index="seed", columns="slide_id", values="logit").loc[list(SEEDS), ids]
                if wide.isna().any().any():
                    raise ValueError("Missing paired scores")
                z = wide.to_numpy()
                bootstrap[k] = bootstrap_seedmean_auc(z, pos, neg, sp, sn)
                means[k] = float(np.mean([roc_auc_score(y, v) for v in z]))
        lo, hi = np.quantile(bootstrap[a] - bootstrap[b], [.025, .975])
        result.append({"first": "/".join(a), "second": "/".join(b), "delta": means[a] - means[b],
                       "lower95": lo, "upper95": hi, "n": len(ids)})
    return pd.DataFrame(result)


PRIMARY = ("clam", "refreshed", "refreshed")
PAIRS = [(PRIMARY, ("clam", "coverage", "coverage")), (PRIMARY, ("clam", "static", "static")),
         (PRIMARY, ("abmil", "coverage", "coverage")), (PRIMARY, ("clam", "full", "full")),
         (PRIMARY, ("abmil", "full", "full")),
         (("abmil", "refreshed", "refreshed"), ("abmil", "coverage", "coverage")),
         (("clam", "full", "refreshed"), ("clam", "full", "coverage")),
         (("abmil", "full", "refreshed"), ("abmil", "full", "coverage"))]


def reach_diagnostics():
    selections = {r: torch.load(OUTPUT / (r + "_selections.pt"), map_location="cpu", weights_only=True)
                  for r in REGIMES}
    rows = []
    for role in ("dev54", "dev44"):
        for row in manifest(role).itertuples(index=False):
            frac = mask_fraction(row)
            for regime, study in selections.items():
                slide = study[row.slide_id]
                if len(frac) != slide["n"]:
                    raise ValueError("Mask and complete tissue grid have different lengths")
                for budget in (10, 20):
                    for policy in ("coverage", "static", "refreshed"):
                        record = slide[f"{policy}_{budget}"]
                        pick = record["indices"].numpy()
                        if len(np.unique(pick)) != slide["n"] * budget // 100 or len(pick) != record["reads"]:
                            raise ValueError("Unequal realized budget")
                        rows.append({"slide_id": row.slide_id, "role": role, "regime": regime, "budget": budget,
                                     "policy": policy, "binary_label": row.binary_label, "lesion_class": row.lesion_class,
                                     "n": slide["n"], "high_tiles": len(pick), "logit": record["top3"],
                                     "initial_k": record["reads"] // 4, "hit": bool((frac[pick] >= .1).any()),
                                     "found_tiles": int((frac[pick] >= .1).sum()), "available": int((frac >= .1).sum())})
    frame = pd.DataFrame(rows)
    frame.to_csv(OUTPUT / "tile_reach.csv", index=False)
    index = ["role", "regime", "budget", "policy"]
    scores = pd.DataFrame([dict(zip(index, key), **metrics(g)) for key, g in frame.groupby(index)])
    found = frame[frame.binary_label.eq(1)].groupby(index + ["lesion_class"]).agg(
        hits=("hit", "sum"), slides=("slide_id", "size"), acquired_tumor_tiles=("found_tiles", "sum")).reset_index()
    found.to_csv(OUTPUT / "tile_reach_summary.csv", index=False)
    scores.to_csv(OUTPUT / "common_teacher_summary.csv", index=False)
    return found


def main():
    predictions = load_predictions()
    labels = pd.concat([manifest(role)[["slide_id", "binary_label", "lesion_class", "center"]].assign(role=role)
                        for role in ("dev54", "dev44")])
    frame = predictions.merge(labels, on=["slide_id", "role"], validate="many_to_one")
    if len(frame) != len(predictions):
        raise ValueError("Missing WSI outcome after freezing predictions")
    frame["probability"] = expit(frame.logit)
    frame.to_csv(OUTPUT / "development_predictions.csv", index=False)
    columns = ["role", "architecture", "trained", "view", "seed"]
    by_seed = pd.DataFrame([dict(zip(columns, k), **metrics(g)) for k, g in frame.groupby(columns)])
    by_seed.to_csv(OUTPUT / "development_by_seed.csv", index=False)
    summary = by_seed.groupby(columns[:-1])[["auroc", "auprc", "micro_auroc", "bce", "mean_high_tiles"]].mean()
    summary.to_csv(OUTPUT / "development_summary.csv")
    paired = pd.concat([contrasts(group, PAIRS).assign(role=role) for role, group in frame.groupby("role")])
    paired.to_csv(OUTPUT / "development_paired.csv", index=False)
    found = reach_diagnostics()
    micro = found[(found.role == "dev54") & (found.regime == "weak") & (found.budget == 10)
                  & (found.lesion_class == "micro")].set_index("policy").hits
    primary = paired[paired.role == "dev54"].iloc[0]
    comparison = paired[paired.role == "dev54"].iloc[2]
    passed = bool(primary.delta > 0 and comparison.delta > 0 and micro["refreshed"] >= micro["coverage"])
    atomic_json(OUTPUT / "development_decision.json", {"registered_protocol_sha256": sha256_file(PLAN),
                "positive_primary_delta": bool(primary.delta > 0), "delta_vs_coverage_clam": float(primary.delta),
                "difference_ci95": [float(primary.lower95), float(primary.upper95)],
                "delta_vs_coverage_abmil": float(comparison.delta), "micro_reach_refreshed": int(micro["refreshed"]),
                "micro_reach_coverage": int(micro["coverage"]), "official_gate_open": passed})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
