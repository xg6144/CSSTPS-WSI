"""One-step feature revelation from equal query candidates and equal patch costs."""

import hashlib
import json

import torch

from pmf.query_acquisition import METHODS, acquisition_order
from pmf.encoder import sha256_file
from .evidence_data import OUTPUT as EVIDENCE, PROTOCOL, SEEDS, initialize
from .evidence_decoder import folder as evidence_folder
from .mechanism import ROOT
from .train import atomic_json
from .utility_data import load_classifier_rows, shared_index


OUTPUT = ROOT / "runs/experiments/acquisition_v1"
POLICIES = ("none",) + METHODS
EXTRA_TILES = 128
POLICY_SEED = 20261117


def slide_seed(slide_id, seed=POLICY_SEED):
    return int.from_bytes(hashlib.sha256(f"{slide_id}:{seed}".encode()).digest()[:4], "little")


@torch.no_grad()
def prepare_cache():
    torch.set_num_threads(8)
    _, _, teacher, teacher_metadata = initialize()
    sources, source_predictions = [], []
    for seed in SEEDS:
        path = evidence_folder("evidence_rank", seed) / "predictions.pt"
        sources.append({"path": str(path), "sha256": sha256_file(path)})
        source_predictions.append(torch.load(path, weights_only=True, map_location="cpu")["predictions"])
    index = shared_index()
    averages, scores = {}, {}
    orders = {policy: {} for policy in METHODS}
    provenance = []
    for role in ("fit", "holdout"):
        for row in index["protocols"][PROTOCOL][role]:
            sid = row["slide_id"]
            candidates = torch.stack([p[sid] for p in source_predictions])
            averages[sid] = candidates.float().mean(0).half()
            with torch.autocast("cpu", dtype=torch.bfloat16):
                risk = torch.stack([teacher(p[None])[0].sigmoid() for p in candidates])
            risk_mean, disagreement = risk.mean(0), risk.var(0, unbiased=False)
            payload = torch.load(row["bundle"], weights_only=True, map_location="cpu")
            coordinates = payload["batch"]["query_coordinates"][0, :, :2].numpy()
            # Actual hidden features, masks and labels are never passed to the selector.
            scores[sid] = {"risk": risk_mean, "uncertainty": disagreement,
                           "coordinates": torch.from_numpy(coordinates.copy())}
            for policy in METHODS:
                order = acquisition_order(risk_mean.numpy(), disagreement.numpy(), coordinates, policy, slide_seed(sid))
                orders[policy][sid] = torch.from_numpy(order.copy())
            provenance.append({"slide_id": sid, "role": role, "query_count": len(coordinates),
                               "query_indices_sha256": row["audit"]["query_indices_sha256"],
                               "observed_indices_sha256": row["audit"]["observed_indices_sha256"]})
    torch.save({"predictions": averages, "scores": scores, "orders": orders}, OUTPUT / "cache.pt")
    atomic_json(OUTPUT / "cache_index.json", {"source_predictions": sources, "teacher_source": teacher_metadata,
        "cache_sha256": sha256_file(OUTPUT / "cache.pt"), "slides": provenance,
        "candidate_count_max": 512, "selection_uses_actual_query_features": False,
        "selection_uses_masks_or_slide_labels": False, "query_context_updated_after_reveal": False,
        "source_choice": "evidence_rank fixed as the proposed policy source; not selected by holdout performance",
        "official_test_used": False})


def load_rows(policy, role):
    cached = torch.load(OUTPUT / "cache.pt", weights_only=True, map_location="cpu")
    rows, _ = load_classifier_rows(PROTOCOL, "observed_only", 42, role)
    for row in rows:
        sid = row["slide_id"]
        low, observed, _ = row.pop("inputs")
        predicted = cached["predictions"][sid][None]
        if policy == "none":
            acquired = torch.zeros(0, dtype=torch.long)
        else:
            acquired = cached["orders"][policy][sid][:EXTRA_TILES]
        # Reveal only after the selection was fixed by predicted evidence/positions.
        payload = torch.load(row["bundle"], weights_only=True, map_location="cpu")
        real_query = payload["oracle_query"].half()
        keep = torch.ones(predicted.shape[1], dtype=torch.bool)
        keep[acquired] = False
        row["inputs"] = (low, torch.cat((observed, real_query[:, acquired]), 1), predicted[:, keep])
        row["acquired_local_indices"] = acquired
        row["acquired_indices_sha256"] = hashlib.sha256(payload["query_indices"][acquired].numpy().tobytes()).hexdigest()
        row["additional_actual_tiles"] = len(acquired)
        row["initial_observed_count"] = row["audit"]["observed_count"]
        row["audit"] = {**row["audit"], "observed_count": row["audit"]["observed_count"] + len(acquired)}
    return rows
