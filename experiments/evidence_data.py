"""Frozen PMF context caches; actual hidden features remain separate targets."""

import json

import torch

from pmf.encoder import sha256_file
from pmf.evidence_decoder import QueryEvidenceDecoder, WeakPatchTeacher
from pmf.utility import UtilityAttentionClassifier
from .mechanism import ROOT
from .train import atomic_json
from .utility import HEAD
from .utility_data import OUTPUT as SOURCE, load_predictor, shared_index


OUTPUT = ROOT / "runs/experiments/evidence_decoder_v1"
PROTOCOL = "parent_blocked"
ARMS = ("mse", "normal", "evidence", "evidence_rank")
SEEDS = (42, 123, 2026)
SOURCE_SEED = 42


def initialize():
    predictor, metadata = load_predictor(PROTOCOL, "global_residual", SOURCE_SEED)
    path = SOURCE / f"{PROTOCOL}_observed_only_s42" / "final.pt"
    classifier = UtilityAttentionClassifier(**HEAD)
    classifier.load_state_dict(torch.load(path, weights_only=True, map_location="cpu")["model"])
    decoder = QueryEvidenceDecoder(predictor.correction)
    teacher = WeakPatchTeacher(classifier).eval()
    return predictor, decoder, teacher, {"predictor": metadata,
        "teacher_checkpoint": str(path), "teacher_checkpoint_sha256": sha256_file(path),
        "teacher_supervision": "172 fit slide labels; no pixel masks; location scores can be erroneous",
        "teacher_uses_unobserved_fit_images_for_distillation": True,
        "teacher_uses_unobserved_holdout_images_for_inference": False}


@torch.no_grad()
def prepare_cache():
    torch.set_num_threads(8)
    path = OUTPUT / "cache"
    path.mkdir()
    predictor, decoder, teacher, source = initialize()
    index, replay_count, max_error = shared_index(), 0, 0.
    rows = {"fit": [], "holdout": []}
    conditional = predictor.correction
    for role in rows:
        for row in index["protocols"][PROTOCOL][role]:
            assert sha256_file(row["bundle"]) == row["bundle_sha256"]
            payload = torch.load(row["bundle"], weights_only=True, map_location="cpu")
            batch = payload["batch"]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                low = conditional.low_projection(batch["low"]) + conditional.position(batch["low_coordinates"])
                high = conditional.high_projection(batch["observed"]) + conditional.position(batch["observed_coordinates"])
                context = torch.cat((low + conditional.observation_type.weight[0],
                                     high + conditional.observation_type.weight[1]), 1)
                context = conditional.context_input(conditional.latents.expand(low.shape[0], -1, -1), context)
                for layer in conditional.context_layers:
                    context = layer(context, context)
                parents = batch["query_parents"]
                query = low.gather(1, parents[..., None].expand(-1, -1, low.shape[-1])) + conditional.position(batch["query_coordinates"])
                base = predictor.base(batch).float()
                reconstructed = decoder(query, context, base)
                original = predictor(batch)
                torch.testing.assert_close(reconstructed, original, atol=0, rtol=0)
                teacher_logits = teacher(payload["oracle_query"].half())
            error = float((reconstructed - original).abs().max())
            max_error = max(max_error, error)
            data = {"inputs": (query, context, base), "target": payload["oracle_query"].half(),
                    "teacher_logits": teacher_logits, "initial_prediction": reconstructed.half(),
                    "query_indices": payload["query_indices"]}
            target = path / (row["slide_id"] + ".pt")
            torch.save(data, target)
            rows[role].append({**row, "cache": str(target), "cache_sha256": sha256_file(target)})
            replay_count += 1
    torch.save({"decoder": decoder.state_dict(), "teacher": teacher.state_dict()}, path / "initial.pt")
    atomic_json(path / "index.json", {"roles": rows, "source": source,
        "exact_source_prediction_replays": replay_count, "max_replay_error": max_error,
        "initial_sha256": sha256_file(path / "initial.pt"), "official_test_used": False,
        "pixel_masks_used": False, "teacher_features_not_forward_inputs": True})


def load_rows(role):
    index = json.loads((OUTPUT / "cache/index.json").read_text())
    result = []
    for row in index["roles"][role]:
        assert sha256_file(row["cache"]) == row["cache_sha256"]
        payload = torch.load(row["cache"], weights_only=True, map_location="cpu")
        result.append({**row, **payload})
    return result
