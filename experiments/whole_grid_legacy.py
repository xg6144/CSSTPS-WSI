"""Isolate the old 512-position candidate cap at the original initial-20%-plus-128 budget."""

import json
import time

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.evidence_decoder import QueryEvidenceDecoder
from pmf.precision_acquisition import ensemble_scores
from .acquisition_data import slide_seed
from .evidence_data import OUTPUT as EVIDENCE, initialize
from .mechanism import OBSERVATION_SEED
from .mechanism_data import select
from .precision_acquisition_data import OUTPUT as PRIOR
from .train import atomic_json
from .whole_grid_data import LABELS, OUTPUT, SEEDS, check_h5, manifest, selected_features, statistics


def farthest_prefix(xy, seed, count):
    xy = np.asarray(xy, dtype=float)[:, :2]
    selected = np.zeros(len(xy), dtype=bool)
    distance = np.full(len(xy), np.inf)
    index = int(np.random.default_rng(seed).integers(len(xy)))
    answer = []
    for _ in range(count):
        answer.append(index)
        selected[index] = True
        distance = np.minimum(distance, ((xy - xy[index]) ** 2).sum(1))
        distance[selected] = -np.inf
        index = int(np.argmax(distance))
    return np.asarray(answer)


@torch.inference_mode()
def scores(h, observed, hidden, predictor, decoders, teacher, stats):
    high_xy = torch.from_numpy(h["high_coordinates"][:])
    parents = torch.from_numpy(h["parent_indices"][:])[hidden]
    low = (torch.from_numpy(h["low_features"][:]).float() - stats["low_mean"]) / stats["low_std"]
    actual = (torch.from_numpy(selected_features(h, observed)).float() - stats["high_mean"]) / stats["high_std"]
    c = predictor.correction
    with torch.autocast("cpu", dtype=torch.bfloat16):
        low_repr = c.low_projection(low[None]) + c.position(torch.from_numpy(h["low_coordinates"][:])[None])
        high_repr = c.high_projection(actual[None]) + c.position(high_xy[observed][None])
        inputs = torch.cat((low_repr + c.observation_type.weight[0], high_repr + c.observation_type.weight[1]), 1)
        context = c.context_input(c.latents, inputs)
        for layer in c.context_layers:
            context = layer(context, context)
    device = next(decoders[0].parameters()).device
    context = context.to(device)
    result = []
    for start in range(0, len(hidden), 512):
        end = start + 512
        pi = parents[start:end]
        with torch.autocast("cpu", dtype=torch.bfloat16):
            query = low_repr[:, pi] + c.position(high_xy[hidden[start:end]][None])
            # Initial observations are complete parent groups, so every hidden child has zero observed siblings.
            base = predictor.base.parent.network(low[pi][None]).float()
        query, base = query.to(device), base.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            outputs = [decoder(query, context, base)[0].half().cpu() for decoder in decoders]
        features = torch.stack(outputs)
        result.append(ensemble_scores(teacher, features, "fp32")["variance"])
    return torch.cat(result).numpy(), high_xy[hidden, :2].numpy()


@torch.inference_mode()
def main():
    path = OUTPUT / "legacy_candidate_support.csv"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor, _, teacher, _ = initialize()
    decoders = []
    hashes = {}
    for seed in SEEDS:
        src = EVIDENCE / f"evidence_rank_s{seed}" / "decoder_final.pt"
        decoder = QueryEvidenceDecoder(predictor.correction)
        decoder.load_state_dict(torch.load(src, weights_only=True, map_location="cpu")["model"])
        decoders.append(decoder.to("cuda:0").eval())
        hashes[str(src)] = sha256_file(src)
    index = json.loads((PRIOR / "cache_index.json").read_text())
    if sha256_file(PRIOR / "cache.pt") != index["cache_sha256"]:
        raise ValueError("Legacy cache provenance mismatch")
    reference = torch.load(PRIOR / "cache.pt", map_location="cpu", weights_only=True)
    stats, rows, errors, overlaps = statistics("cpu"), [], [], []
    start = time.perf_counter()
    for role in ("dev44", "fit"):
        phase = "mechanism_holdout" if role == "dev44" else "mechanism_fit"
        for row in manifest(role).itertuples(index=False):
            with h5py.File(row.feature_path) as h:
                check_h5(h, row.slide_id)
                parents = torch.from_numpy(h["parent_indices"][:])
                observed, hidden, siblings, _ = select({"slide_id": row.slide_id, "parent_indices": parents},
                            "parent_blocked", OBSERVATION_SEED, 0, phase, target_count=len(parents))
                if siblings.any():
                    raise ValueError("Legacy reference expects whole-parent observations")
                variance, xy = scores(h, observed, hidden, predictor, decoders, teacher, stats)
            old_scores = reference["scores"][row.slide_id]["fp32_variance"].numpy()
            m = len(old_scores)
            error = float(np.max(np.abs(variance[:m] - old_scores)))
            errors.append(error)
            selections = {}
            for scope, limit in (("fixed", m), ("all", len(hidden))):
                picks = np.argsort(-variance[:limit], kind="stable")[:128]
                selections[scope, "fp32"] = hidden[picks]
                selections[scope, "coverage"] = hidden[farthest_prefix(xy[:limit], slide_seed(row.slide_id), 128)]
                if scope == "fixed":
                    old = reference["orders"]["fp32_disagreement"][row.slide_id][:128].numpy()
                    overlaps.append(len(np.intersect1d(old, picks)) / 128)
                    np.testing.assert_array_equal(selections[scope, "coverage"],
                            hidden[reference["orders"]["coverage"][row.slide_id][:128].numpy()])
            # Reveal annotations only after both candidate supports and both selections were fixed.
            with np.load(LABELS / (row.slide_id + ".npz")) as labels:
                tumor = labels["tumor_fraction"] >= .1
            for (scope, policy), extra in selections.items():
                indices = np.concatenate((observed, extra))
                if len(np.unique(indices)) != len(observed) + 128:
                    raise ValueError("Legacy reveal budget mismatch")
                rows.append({"slide_id": row.slide_id, "role": role, "lesion_class": row.lesion_class,
                             "support": scope, "policy": policy, "n": len(parents), "initial": len(observed),
                             "candidates": m if scope == "fixed" else len(hidden), "actual": len(indices),
                             "initial_hit": bool(tumor[observed].any()), "hit": bool(tumor[indices].any()),
                             "extra_positive_tiles": int(tumor[extra].sum()), "fixed_score_replay_max_error": error})
        print(f"Completed legacy candidate audit on {role}", flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    atomic_json(OUTPUT / "legacy_candidate_support.json", {"seconds": time.perf_counter() - start,
                "decoders": hashes, "slides": len(errors), "max_abs_score_replay_error": max(errors),
                "min_top128_overlap": min(overlaps), "mean_top128_overlap": float(np.mean(overlaps)),
                "support_contrast_uses_same_score_per_position": True})


if __name__ == "__main__":
    main()
