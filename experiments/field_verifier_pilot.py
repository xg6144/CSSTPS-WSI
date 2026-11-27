"""Development-only, matched verifier experiments on fixed PMF and direct-coarse acquisitions."""

import argparse
import json
import os

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from pmf.encoder import load_ctranspath, sha256_file
from pmf.lesion_evaluation import RATES, froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.segmentation import ObservedROIDecoder
from pmf.whole_grid_field import observe
from .anchored_readout import setup
from .cam17_score import cluster_auc, truth_at_tile_centers
from .field_controls import CoarseScore, DIR
from .field_segmentation import SEG, pyramid
from .field_segmentation_score import tile_counts, whole_truth
from .train import atomic_json
from .whole_grid_data import (ENCODER, LABELS, MANIFESTS, OUTPUT, ROOT, STATS, check_h5, local_teacher,
                              manifest, normalize, selected_features, statistics)
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/pmf_error_audit_v1"
PLAN = OUT / "protocol.json"
ARMS = ("original", "random_tile", "random_slide_sqrt", "hard_tile", "hard_slide_sqrt")
POLICIES = ("refreshed", "coarse")


def development():
    parts = []
    fitted = set(manifest("fit").slide_id)
    for role, expected in (("dev54", (11, 32)), ("dev44", (9, 26))):
        df = manifest(role)
        df = df[df.lesion_class.isin(("micro", "negative"))].copy()
        counts = tuple(int(df.lesion_class.eq(k).sum()) for k in ("micro", "negative"))
        if counts != expected or not df.exhaustive_annotation.all() or fitted.intersection(df.slide_id):
            raise ValueError("Incorrect development population")
        parts.append(df.assign(role=role, stage=df.lesion_class))
    result = pd.concat(parts, ignore_index=True).sort_values("slide_id")
    if not result.slide_id.is_unique:
        raise ValueError("Overlapping development slides")
    return result


def acquisitions():
    path = OUTPUT / "mask7_selections.pt"
    if sha256_file(path) != json.loads(path.with_suffix(".json").read_text())["sha256"]:
        raise ValueError("Changed original PMF trajectories")
    return torch.load(path, map_location="cpu", weights_only=True)


def training_blocks():
    stats = statistics("cpu")
    original = local_teacher("mask7", "cpu")
    seen = acquisitions()
    annotated = set(json.loads((OUTPUT / "design.json").read_text())["mask7"])
    rng = np.random.default_rng(20261119)
    extra_rng = np.random.default_rng(20261120)
    base, label, case, extra, inventory = [], [], [], {"random": [], "hard": []}, []
    for row in manifest("fit").itertuples(index=False):
        if row.binary_label and row.slide_id not in annotated:
            continue
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            grid = h["high_grid_rc"][:]
            if row.binary_label:
                with np.load(LABELS / (row.slide_id + ".npz")) as z:
                    truth = z["diagnostic_label"]
            else:
                truth = np.zeros(len(grid), dtype=np.int8)
            record = {"slide_id": row.slide_id, "stage": row.lesion_class}
            for y, limit in ((0, 96), (1, 1024)):
                valid = np.flatnonzero(truth == y)
                ids = rng.choice(valid, size=min(limit, len(valid)), replace=False)
                record[f"base_{y}"] = ids.tolist()
                if len(ids):
                    base.append(normalize(selected_features(h, ids), "high", stats).float().numpy())
                    label.append(np.full(len(ids), y))
                    case.append(np.repeat(row.slide_id, len(ids)))
            if not row.binary_label:
                trajectory = seen[row.slide_id]["refreshed_10"]["indices"].numpy()
                pool = np.setdiff1d(trajectory, record["base_0"])
                features = normalize(selected_features(h, pool), "high", stats)
                logits = original(features).numpy()
                random = peak_indices(grid, pool, extra_rng.random(len(pool)), maximum=32)
                hard = peak_indices(grid, pool, logits, maximum=32)
                k = min(len(random), len(hard))
                if not k:
                    raise ValueError("No matched additional negatives")
                for key, positions in (("random", random[:k]), ("hard", hard[:k])):
                    record[key] = pool[positions].tolist()
                    extra[key].append(features[positions].float().numpy())
            inventory.append(record)
    return np.concatenate(base), np.concatenate(label), np.concatenate(case), extra, inventory


def positive_weights(y, slide_ids):
    weights = np.ones(len(y))
    positive = np.flatnonzero(y)
    _, inverse, counts = np.unique(slide_ids[positive], return_inverse=True, return_counts=True)
    w = 1. / np.sqrt(counts[inverse])
    weights[positive] = w * (len(w) / w.sum())
    return weights


def logistic(x, y, weights=None):
    model = LogisticRegression(C=.01, class_weight="balanced", max_iter=500, random_state=42)
    model.fit(x, y, sample_weight=weights)
    if max(model.n_iter_) >= 500:
        raise ValueError("Verifier did not converge")
    return {"weight": torch.from_numpy(model.coef_.astype(np.float32)),
            "bias": torch.from_numpy(model.intercept_.astype(np.float32))}


def fit():
    if (OUT / "verifiers.pt").exists():
        raise FileExistsError("The fitted verifier pilot already exists")
    x, y, slides, extra, inventory = training_blocks()
    state = torch.load(OUTPUT / "mask7_teacher.pt", weights_only=True, map_location="cpu")
    replay = logistic(x, y)
    error = max(float((replay[k] - v).abs().max()) for k, v in state.items())
    if error > 1e-5:
        raise ValueError(f"Original detector training mismatch: {error}")
    models = {"original": state}
    for sampling, blocks in extra.items():
        add = np.concatenate(blocks)
        features = np.concatenate((x, add))
        targets = np.r_[y, np.zeros(len(add), dtype=y.dtype)]
        case_weights = np.r_[positive_weights(y, slides), np.ones(len(add))]
        models[sampling + "_tile"] = logistic(features, targets)
        models[sampling + "_slide_sqrt"] = logistic(features, targets, case_weights)
    torch.save(models, OUT / "verifiers.pt")
    atomic_json(OUT / "fit_tiles.json", inventory)
    inputs = [PLAN, STATS, OUTPUT / "mask7_teacher.pt", OUTPUT / "mask7_selections.pt",
              DIR / "coarse.pt", SEG / "model.pt", ROOT / "weights/ctranspath/ctranspath.pth", *MANIFESTS.values()]
    atomic_json(OUT / "pilot_lock.json", {"verifier_sha256": sha256_file(OUT / "verifiers.pt"),
                "inputs": {str(p.relative_to(ROOT)): sha256_file(p) for p in inputs},
                "tile_ids_sha256": sha256_file(OUT / "fit_tiles.json"), "base_positive": int(y.sum()),
                "base_negative": int(len(y) - y.sum()), "extra_per_arm": sum(map(len, extra["hard"])),
                "original_replay_max_weight_error": error})


def check_lock():
    lock = json.loads((OUT / "pilot_lock.json").read_text())
    for path, digest in lock["inputs"].items():
        if sha256_file(ROOT / path) != digest:
            raise ValueError(f"Pilot input changed: {path}")
    if sha256_file(OUT / "verifiers.pt") != lock["verifier_sha256"]:
        raise ValueError("Verifier weights changed")
    return sha256_file(OUT / "pilot_lock.json")


def dense_tiles(reader, ids, encoder, decoder, device):
    result = []
    for start in range(0, len(ids), 64):
        indices = ids[start:start + 64]
        pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), indices))).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            maps = pyramid(encoder, pixels)
            logits = decoder([v.half().float() for v in maps], (64, 64))
        binary = torch.nn.functional.avg_pool2d(logits.float().sigmoid(), 4)[:, 0] >= .5
        result.append(np.packbits(binary.flatten(1).cpu().numpy(), axis=1))
    return np.concatenate(result)


@torch.inference_mode()
def predict(device, shard, shards):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    lock = check_lock()
    device = setup(42, device)
    stats = statistics(device)
    traces = acquisitions()
    states = torch.load(OUT / "verifiers.pt", weights_only=True, map_location=device)
    original = local_teacher("mask7", device)
    coarse = CoarseScore(torch.load(DIR / "coarse.pt", weights_only=True, map_location=device)).eval()
    weights = ROOT / "weights/ctranspath/ctranspath.pth"
    if sha256_file(weights) != ENCODER:
        raise ValueError("Unexpected encoder")
    encoder = load_ctranspath(weights, device=device)
    decoder = ObservedROIDecoder(width=32).to(device).eval()
    decoder.load_state_dict(torch.load(SEG / "model.pt", weights_only=True, map_location=device)["model"])
    dest = OUT / "development_predictions"
    dest.mkdir(exist_ok=True)
    frame = development()[["slide_id", "feature_path", "image_path"]].iloc[shard::shards]
    for row in frame.itertuples(index=False):
        path = dest / (row.slide_id + ".npz")
        if path.exists():
            with np.load(path) as prior:
                if prior["lock"].item() != lock:
                    raise ValueError("Incompatible cached development prediction")
            continue
        trace = traces[row.slide_id]["refreshed_10"]
        selected = trace["indices"].numpy()
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            meta = json.loads(h.attrs["metadata_json"])
            coords = {"high_xy_level0": h["high_xy_level0"][:]}
            grid = h["high_grid_rc"][:]
            low = normalize(h["low_features"][:], "low", stats)
            parents = torch.as_tensor(h["parent_indices"][:], device=device)
            def reveal(idx):
                return original(normalize(selected_features(h, idx), "high", stats)).clamp(-18, 18)
            other, _, _ = observe(coarse, low, parents, grid, reveal, 10, "static")
            if not len(other) == len(selected) == len(grid) // 10:
                raise ValueError("Unmatched acquisition budgets")
            ids = np.union1d(selected, other)
            features = normalize(selected_features(h, ids), "high", stats).float()
        scores = np.stack([torch.nn.functional.linear(features, states[a]["weight"], states[a]["bias"])
                           .flatten().cpu().numpy() for a in ARMS])
        refreshed = np.searchsorted(ids, selected)
        coarse_positions = np.searchsorted(ids, other)
        top3 = np.sort(np.clip(scores[0, refreshed], -18, 18))[-3:].mean()
        if abs(float(top3) - trace["top3"]) > 1e-5:
            raise ValueError("Original PMF teacher score fails development replay")
        reader = SlideReader(row.image_path, meta, coords, encoder, device)
        try:
            bits = dense_tiles(reader, ids, encoder, decoder, device)
        finally:
            reader.close()
        temp = path.with_suffix(".part")
        with temp.open("wb") as f:
            np.savez_compressed(f, lock=lock, ids=ids, refreshed=refreshed, coarse=coarse_positions,
                                scores=scores, bits=bits, arms=np.asarray(ARMS))
        os.replace(temp, path)
        print(f"Predicted {row.slide_id} on {len(ids)} union tiles", flush=True)


def bootstrap_weights(frame, repeats=5000):
    rng = np.random.default_rng(20261119)
    w = np.zeros((repeats + 1, len(frame)), dtype=np.float32)
    w[0] = 1.
    for ids in frame.groupby(["center", "stage"]).indices.values():
        w[1:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1. / len(ids)), size=repeats)
    return w


def score_slide(row, lock):
    path = OUT / "development_predictions" / (row.slide_id + ".npz")
    with np.load(path) as z:
        if z["lock"].item() != lock or tuple(z["arms"]) != ARMS:
            raise ValueError("Wrong development cache")
        records = {k: z[k] for k in ("ids", "refreshed", "coarse", "scores", "bits")}
    ids, scores = records["ids"], records["scores"]
    labels, eligible = truth_at_tile_centers(row)
    with h5py.File(row.feature_path) as h:
        grid = h["high_grid_rc"][:]
        meta = json.loads(h.attrs["metadata_json"])
    truth, _ = whole_truth(row, meta)
    total = int(truth.sum()) if truth is not None else 0
    pred, _, tp = tile_counts(records["bits"], grid[ids], truth, (meta["height_um"], meta["width_um"]))
    if row.stage == "micro" and total == 0:
        raise ValueError("Empty micro reference mask")
    result, matches = [], {}
    for policy in POLICIES:
        pos = records[policy]
        actual = ids[pos]
        if len(actual) != len(np.unique(actual)) or len(actual) != len(grid) // 10:
            raise ValueError("Invalid fixed-policy observation support")
        for ai, arm in enumerate(ARMS):
            logits = scores[ai, pos]
            keep = peak_indices(grid, actual, logits)
            matches[policy, arm] = match_lesions(logits[keep], labels[actual[keep]], eligible)
            top = float(np.sort(np.clip(logits, -18, 18))[-3:].mean())
            for gate in ([False, True] if arm == "original" else [True]):
                selected = pos[logits >= 0] if gate else pos
                fg, hit = int(pred[selected].sum()), int(tp[selected].sum())
                result.append({"slide_id": row.slide_id, "role": row.role, "center": row.center, "stage": row.stage,
                               "policy": policy, "arm": arm, "gated": gate, "top3": top, "total_gt": total,
                               "tp": hit, "fp_pixels": fg - hit, "normal_fp_mm2": (fg - hit) * 64e-6,
                               "whole_dice": 2 * hit / (total + fg) if total else np.nan})
    return result, matches


def summarize(frame, cases, records):
    weights = bootstrap_weights(frame)
    positive = frame.stage.eq("micro").to_numpy()
    wpos, wneg = weights[:, positive], weights[:, ~positive]
    results, samples = [], {}
    for (policy, arm, gate), rows in cases.groupby(["policy", "arm", "gated"]):
        aligned = rows.set_index("slide_id").loc[frame.slide_id]
        matches = [records[s][policy, arm] for s in frame.slide_id]
        curves = froc_weighted(froc_inputs(matches), weights)
        measurements = {"froc": curves.mean(1), "sensitivity_one_fp": curves[:, list(RATES).index(1.)],
                        "top3_auroc": cluster_auc(aligned.top3.to_numpy()[None], positive, weights),
                        "whole_dice": (wpos @ aligned.whole_dice.to_numpy()[positive]) / wpos.sum(1),
                        "normal_fp_mm2": (wneg @ aligned.normal_fp_mm2.to_numpy()[~positive]) / wneg.sum(1),
                        "tumor_recall": (wpos @ aligned.tp.to_numpy()[positive]) /
                                        (wpos @ aligned.total_gt.to_numpy()[positive])}
        samples[policy, arm, gate] = measurements
        results.append({"policy": policy, "arm": arm, "gated": gate,
                        "slides": len(frame), "lesions": sum(m["lesions"] for m in matches),
                        **{k: float(v[0]) for k, v in measurements.items()}})
    return results, samples


def paired(samples):
    pairs = []
    for policy in POLICIES:
        original = (policy, "original", False)
        for arm in ARMS:
            pairs.append(((policy, arm, True), original))
        for weight in ("tile", "slide_sqrt"):
            pairs.append(((policy, "hard_" + weight, True), (policy, "random_" + weight, True)))
        for sampling in ("random", "hard"):
            pairs.append(((policy, sampling + "_slide_sqrt", True), (policy, sampling + "_tile", True)))
    pairs += [(("refreshed", arm, gate), ("coarse", arm, gate))
              for arm in ARMS for gate in ([True, False] if arm == "original" else [True])]
    rows = []
    for left, right in pairs:
        label = lambda key: "/".join((key[0], key[1], "gate" if key[2] else "ungated"))
        for metric, first in samples[left].items():
            d = first - samples[right][metric]
            lo, hi = np.quantile(d[1:], [.025, .975])
            rows.append({"first": label(left), "second": label(right), "metric": metric,
                         "delta": d[0], "lower95": lo, "upper95": hi})
    return rows


def evaluate():
    lock = check_lock()
    frame = development()
    data, records = [], {}
    for row in frame.itertuples(index=False):
        slides, records[row.slide_id] = score_slide(row, lock)
        data.extend(slides)
    per_slide = pd.DataFrame(data)
    per_slide.to_csv(OUT / "pilot_per_slide.csv", index=False)
    summary, deltas = [], []
    for role, sub in frame.groupby("role"):
        rows, samples = summarize(sub.reset_index(drop=True), per_slide[per_slide.role == role], records)
        summary.extend(dict(role=role, **r) for r in rows)
        deltas.extend(dict(role=role, **r) for r in paired(samples))
    pd.DataFrame(summary).to_csv(OUT / "pilot_summary.csv", index=False)
    pd.DataFrame(deltas).to_csv(OUT / "pilot_paired.csv", index=False)
    atomic_json(OUT / "pilot_predictions_sha256.json", {p.stem: sha256_file(p) for p in
                sorted((OUT / "development_predictions").glob("*.npz"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "predict", "evaluate"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.stage == "fit":
            fit()
        elif args.stage == "predict":
            predict(args.device, args.shard, args.shards)
        else:
            evaluate()
