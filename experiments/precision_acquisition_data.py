"""Frozen-candidate factorial: scoring precision x diagnostic readout."""

import hashlib
import json

import numpy as np
import torch

from pmf.encoder import sha256_file
from pmf.evidence_decoder import WeakPatchTeacher
from pmf.precision_acquisition import assemble_readout, ensemble_scores
from pmf.utility import UtilityAttentionClassifier
from .acquisition_data import EXTRA_TILES, OUTPUT as PRIOR
from .evidence_data import PROTOCOL, SEEDS
from .mechanism import ROOT
from .train import atomic_json
from .utility import HEAD
from .utility_data import load_classifier_rows, shared_index


OUTPUT = ROOT / "runs/experiments/precision_acquisition_v1"
POLICIES = ("bf16_disagreement", "fp32_disagreement", "coverage")
READOUTS = ("actual_only", "actual_plus_predicted")
INITIAL = ROOT / "runs/experiments/evidence_decoder_v1/cache/initial.pt"


def load_teacher():
    teacher = WeakPatchTeacher(UtilityAttentionClassifier(**HEAD)).eval()
    teacher.load_state_dict(torch.load(INITIAL, weights_only=True, map_location="cpu")["teacher"])
    return teacher


@torch.no_grad()
def prepare_cache():
    torch.set_num_threads(2)
    source = json.loads((PRIOR / "cache_index.json").read_text())
    assert sha256_file(PRIOR / "cache.pt") == source["cache_sha256"]
    prior = torch.load(PRIOR / "cache.pt", weights_only=True, map_location="cpu")
    predictions = []
    for row in source["source_predictions"]:
        assert sha256_file(row["path"]) == row["sha256"]
        predictions.append(torch.load(row["path"], weights_only=True, map_location="cpu")["predictions"])
    teacher = load_teacher()
    orders = {policy: {} for policy in POLICIES}
    scores, slides = {}, []
    score_replays = 0
    for role in ("fit", "holdout"):
        for row in shared_index()["protocols"][PROTOCOL][role]:
            sid = row["slide_id"]
            assert not sid.startswith("test_")
            features = torch.stack([prediction[sid] for prediction in predictions])
            bf16 = ensemble_scores(teacher, features, "bf16")
            fp32 = ensemble_scores(teacher, features, "fp32")
            torch.testing.assert_close(bf16["mean"], prior["scores"][sid]["risk"], atol=0, rtol=0)
            torch.testing.assert_close(bf16["variance"], prior["scores"][sid]["uncertainty"], atol=0, rtol=0)
            torch.testing.assert_close(features.float().mean(0).half(), prior["predictions"][sid], atol=0, rtol=0)
            score_replays += 1
            scores[sid] = {"bf16_mean": bf16["mean"], "bf16_variance": bf16["variance"],
                           "fp32_mean": fp32["mean"], "fp32_variance": fp32["variance"]}
            orders["bf16_disagreement"][sid] = prior["orders"]["uncertainty"][sid].clone()
            orders["coverage"][sid] = prior["orders"]["uniform"][sid].clone()
            orders["fp32_disagreement"][sid] = torch.from_numpy(
                np.argsort(-fp32["variance"].numpy(), kind="stable").copy())
            for policy in POLICIES:
                order = orders[policy][sid]
                torch.testing.assert_close(order.sort().values, torch.arange(len(features[0])), atol=0, rtol=0)
                assert len(order) >= EXTRA_TILES
            slides.append({"slide_id": sid, "role": role, "query_count": len(features[0]),
                "observed_indices_sha256": row["audit"]["observed_indices_sha256"],
                "query_indices_sha256": row["audit"]["query_indices_sha256"]})
    torch.save({"scores": scores, "orders": orders}, OUTPUT / "cache.pt")
    atomic_json(OUTPUT / "cache_index.json", {"cache_sha256": sha256_file(OUTPUT / "cache.pt"),
        "prior_cache": str(PRIOR / "cache.pt"), "prior_cache_sha256": source["cache_sha256"],
        "teacher_container": str(INITIAL), "teacher_container_sha256": sha256_file(INITIAL),
        "source_predictions": source["source_predictions"], "slides": slides,
        "exact_bf16_score_and_mean_feature_replays": score_replays,
        "selection_uses_actual_query_features": False, "selection_uses_masks_or_slide_labels": False,
        "encoder_updated": False, "predictors_updated": False, "teacher_updated": False,
        "source_predictions_storage_precision": "float16 unchanged",
        "teacher_execution_device": "cpu for both conditions; bf16 autocast vs full float32",
        "variance_computation": "float32 population variance for both conditions",
        "context_recomputed_after_reveal": False, "official_test_used": False})


def load_rows(policy, readout, role):
    if policy not in POLICIES or readout not in READOUTS:
        raise ValueError("Unknown factorial condition")
    cached = torch.load(OUTPUT / "cache.pt", weights_only=True, map_location="cpu")
    prior = torch.load(PRIOR / "cache.pt", weights_only=True, map_location="cpu")
    rows, _ = load_classifier_rows(PROTOCOL, "observed_only", 42, role)
    for row in rows:
        sid = row["slide_id"]
        low, observed, _ = row.pop("inputs")
        acquired = cached["orders"][policy][sid][:EXTRA_TILES]
        # Selection precedes loading actual hidden feature outcomes.
        payload = torch.load(row["bundle"], weights_only=True, map_location="cpu")
        predicted = prior["predictions"][sid][None]
        row["inputs"] = assemble_readout(low, observed, payload["oracle_query"].half(), predicted, acquired, readout)
        row["acquired_local_indices"] = acquired
        row["acquired_indices_sha256"] = hashlib.sha256(payload["query_indices"][acquired].numpy().tobytes()).hexdigest()
        row["initial_observed_count"] = row["audit"]["observed_count"]
        row["additional_actual_tiles"] = len(acquired)
        row["remaining_predicted_tokens"] = 0 if row["inputs"][-1] is None else row["inputs"][-1].shape[1]
        row["audit"] = {**row["audit"], "observed_count": row["audit"]["observed_count"] + len(acquired)}
    return rows
