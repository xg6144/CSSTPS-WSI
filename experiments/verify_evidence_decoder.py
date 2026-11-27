"""Audit original query-decoder updates and replay feature/classification outputs."""

import json

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .anchored_readout import materialize, setup
from .evidence_data import ARMS, OUTPUT, SEEDS, initialize, load_rows
from .evidence_decoder import (ALL_ARMS, DECODER_EPOCHS, HEAD_EPOCHS, cache_outputs, classification_rows,
                               evaluate_head, folder, materialize_decoder)
from .mechanism import ROOT
from .refinement import tensor_hash
from .train import atomic_json
from .utility import HEAD


def main():
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == value for p, value in plan["source_sha256"].items())
    cache = json.loads((OUTPUT / "cache/index.json").read_text())
    assert cache["exact_source_prediction_replays"] == 216 and cache["max_replay_error"] == 0
    assert sha256_file(OUTPUT / "cache/initial.pt") == cache["initial_sha256"]
    source = cache["source"]
    assert sha256_file(source["predictor"]["checkpoint"]) == source["predictor"]["checkpoint_sha256"]
    assert sha256_file(source["teacher_checkpoint"]) == source["teacher_checkpoint_sha256"]
    device = setup(42, "cuda:0")
    _, decoder, teacher, _ = initialize()
    initial = tensor_hash(decoder)
    decoder.to(device)
    teacher.to(device)
    holdout = materialize_decoder(load_rows("holdout"), device)
    head_initial, decoder_parameters, feature_replays, head_replays, audits = {}, set(), 0, 0, 0
    max_logit_error = 0.
    for arm in ALL_ARMS:
        for seed in SEEDS:
            path = folder(arm, seed)
            spec = json.loads((path / "experiment.json").read_text())
            result = json.loads((path / "results.json").read_text())
            assert spec["initial_decoder_sha256"] == initial
            assert not spec["classification_masks_used"] and not result["pixel_masks_used_in_training"]
            assert not spec["official_test_used"] and spec["context_frozen"] and spec["teacher_frozen"]
            decoder_parameters.add(spec["decoder_trainable_parameters"])
            for name, expected in result["checkpoints"].items():
                assert sha256_file(path / name) == expected
            if arm in ARMS:
                audit = json.loads((path / "diagnostic_gradient_audit.json").read_text())
                assert audit["status"] == "passed" and audit["teacher_weights_frozen"]
                assert audit["groups"]["query_layers"] > 0 and audit["groups"]["mean_head"] > 0
                audits += 1
                history = [json.loads(x) for x in (path / "decoder_metrics.jsonl").read_text().splitlines()]
                assert len(history) == DECODER_EPOCHS and all(not x["holdout_evaluated"] for x in history)
                assert result["decoder_steps"] == 43 * DECODER_EPOCHS
            else:
                assert result["decoder_steps"] == 0
            head_history = [json.loads(x) for x in (path / "head_metrics.jsonl").read_text().splitlines()]
            assert len(head_history) == HEAD_EPOCHS and all(not x["holdout_evaluated"] for x in head_history)
            assert result["classification"]["steps"] == 43 * HEAD_EPOCHS
            checkpoint = torch.load(path / "decoder_final.pt", weights_only=True, map_location="cpu")
            assert checkpoint["specification"] == spec
            decoder.load_state_dict(checkpoint["model"])
            predictions, feature_metrics = cache_outputs(decoder, teacher, holdout, device)
            original_features = torch.load(path / "predictions.pt", weights_only=True, map_location="cpu")["predictions"]
            for sid, value in predictions.items():
                torch.testing.assert_close(value, original_features[sid], atol=0, rtol=0)
                feature_replays += 1
            saved_features = pd.read_csv(path / "holdout_feature_metrics.csv").set_index("slide_id").sort_index()
            feature_metrics = feature_metrics.set_index("slide_id").sort_index()
            np.testing.assert_allclose(feature_metrics.feature_mse, saved_features.feature_mse, atol=1e-7, rtol=1e-6)
            head = UtilityAttentionClassifier(**HEAD).to(device)
            saved_head = torch.load(path / "head_final.pt", weights_only=True, map_location="cpu")
            assert head_initial.setdefault(seed, saved_head["initial_sha256"]) == saved_head["initial_sha256"]
            head.load_state_dict(saved_head["model"])
            rows = materialize(classification_rows("holdout", original_features), device)
            metrics, frame = evaluate_head(head, rows, device)
            saved_frame = pd.read_csv(path / "holdout_predictions.csv").set_index("slide_id").sort_index()
            frame = frame.set_index("slide_id").sort_index()
            error = float((frame.logit - saved_frame.logit).abs().max())
            max_logit_error = max(max_logit_error, error)
            assert error < 2e-6
            assert np.array_equal(frame.actual_high_tiles, saved_frame.actual_high_tiles)
            assert np.array_equal(frame.query_indices_sha256, saved_frame.query_indices_sha256)
            assert np.array_equal(frame.observed_indices_sha256, saved_frame.observed_indices_sha256)
            for metric, value in metrics.items():
                np.testing.assert_allclose(value, result["classification"]["holdout"][metric], atol=1e-7, rtol=1e-6)
            head_replays += len(frame)
            del head, rows, original_features
    assert len(decoder_parameters) == 1
    output = {"status": "passed", "new_decoders": 12, "decoder_epochs_total": 12 * DECODER_EPOCHS,
              "classifier_heads": 15, "head_epochs_total": 15 * HEAD_EPOCHS,
              "query_decoder_trainable_parameters": decoder_parameters.pop(), "real_data_semantic_gradient_audits": audits,
              "source_prediction_exact_replays": 216, "new_feature_replays": feature_replays,
              "new_head_logit_replays": head_replays, "maximum_logit_replay_error": max_logit_error,
              "identical_head_initialization_per_seed": True, "same_actual_high_acquisition": True,
              "original_source_checkpoints_unchanged": True, "source_hashes_unchanged": True,
              "training_pixel_masks_used": False, "official_test_used": False, "independent_confirmation": False}
    atomic_json(OUTPUT / "verification.json", output)
    print(json.dumps(output))


if __name__ == "__main__":
    main()
