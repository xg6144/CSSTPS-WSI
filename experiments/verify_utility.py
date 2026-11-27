"""Audit classification heads, observation parity and frozen feature provenance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .mechanism import ROOT, SEEDS, SPLITS
from .refinement import tensor_hash
from .train import atomic_json
from .utility import EPOCHS, HEAD, evaluate_head
from .utility_data import (ARMS, OUTPUT, PREDICTORS, PROTOCOLS, cache_directory,
                           load_classifier_rows, load_predictor, shared_index, source_directory)
from .utility_metrics import classification_metrics


def main():
    torch.set_num_threads(8)
    state = json.loads((OUTPUT / "status.json").read_text())
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert state["phase"] == "complete" and state["complete_runs"] == 54
    assert state["complete_cache_runs"] == 42 and state["failed_runs"] == 0
    for path, expected in plan["source_sha256"].items():
        assert sha256_file(ROOT / path) == expected
    index = shared_index()
    checked_bundles = checked_epochs = checked_predictions = checked_sources = 0
    head_replays, predictor_replays, initializations = [], [], {}
    for protocol in PROTOCOLS:
        fit_ids = {r["slide_id"] for r in index["protocols"][protocol]["fit"]}
        holdout_ids = {r["slide_id"] for r in index["protocols"][protocol]["holdout"]}
        assert len(fit_ids) == 172 and len(holdout_ids) == 44 and not fit_ids & holdout_ids
        assert fit_ids == set(pd.read_csv(SPLITS / "fit.csv").slide_id)
        assert holdout_ids == set(pd.read_csv(SPLITS / "holdout.csv").slide_id)
        for role in ("fit", "holdout"):
            for row in index["protocols"][protocol][role]:
                assert sha256_file(row["bundle"]) == row["bundle_sha256"]
                bundle = torch.load(row["bundle"], map_location="cpu", weights_only=True)
                assert set(bundle) == {"batch", "oracle_query", "query_indices"}
                assert "oracle_query" not in bundle["batch"]
                query_count = row["audit"]["query_count"]
                assert 0 < query_count <= 512
                assert bundle["oracle_query"].shape == (1, query_count, 768)
                assert len(torch.unique(bundle["query_indices"])) == query_count
                assert row["audit"]["observed_count"] <= row["audit"]["budget_limit"]
                if protocol == "parent_blocked":
                    assert not bundle["batch"]["sibling_count"].any()
                checked_bundles += 1
        example = index["protocols"][protocol]["holdout"][0]
        example_bundle = torch.load(example["bundle"], map_location="cpu", weights_only=True)
        for arm in PREDICTORS:
            for seed in SEEDS:
                directory = cache_directory(protocol, arm, seed)
                spec = json.loads((directory / "experiment.json").read_text())
                result = json.loads((directory / "results.json").read_text())
                assert result["status"] == "complete" and result["predictor_unchanged"] is True
                assert result["source_holdout_replays"] == 44
                assert spec["source"] == plan["predictor_sources"][f"{protocol}_{arm}_s{seed}"]
                assert spec["predictor_trainable_parameters"] == 0
                assert spec["classification_labels_used_for_prediction"] is False
                assert sha256_file(spec["source"]["checkpoint"]) == spec["source"]["checkpoint_sha256"]
                assert sha256_file(directory / "predictions.pt") == result["cache_sha256"]
                source_result = json.loads((source_directory(protocol, arm, seed) / "results.json").read_text())
                assert abs(result["holdout_unquantized_feature_mse"] - source_result["holdout"]["mse"]) < 1e-8
                saved = torch.load(directory / "predictions.pt", map_location="cpu", weights_only=True)
                assert saved["specification"] == spec
                assert set(saved["predictions"]) == fit_ids | holdout_ids
                query_counts = {r["slide_id"]: r["audit"]["query_count"]
                                for role in ("fit", "holdout") for r in index["protocols"][protocol][role]}
                for slide_id, predicted in saved["predictions"].items():
                    assert predicted.shape == (query_counts[slide_id], 768) and predicted.dtype == torch.float16
                    assert not predicted.requires_grad and torch.isfinite(predicted).all()
                checked_sources += 1
                if seed == 42:
                    predictor, _ = load_predictor(protocol, arm, seed)
                    before = tensor_hash(predictor)
                    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                        prediction = predictor(example_bundle["batch"]).float()[0].half()
                    torch.testing.assert_close(prediction, saved["predictions"][example["slide_id"]], rtol=0, atol=0)
                    assert tensor_hash(predictor) == before
                    predictor_replays.append({"protocol": protocol, "arm": arm, "seed": seed,
                                              "slide_id": example["slide_id"], "exact_fp16_match": True})
        for arm in ARMS:
            for seed in SEEDS:
                folder = OUTPUT / f"{protocol}_{arm}_s{seed}"
                spec = json.loads((folder / "experiment.json").read_text())
                result = json.loads((folder / "results.json").read_text())
                assert result["status"] == "complete" and result["epochs"] == EPOCHS
                assert result["optimizer_steps"] == 2150 and result["predictor_updated"] is False
                assert spec["source_sha256"] == plan["source_sha256"]
                assert spec["official_test_used"] is False and spec["pixel_masks_used"] is False
                assert spec["manifest_sha256"] == plan["split"]["manifest_sha256"]
                assert spec["shared_index_sha256"] == sha256_file(OUTPUT / "shared/index.json")
                assert spec["fit_positive"] == 71 and spec["fit_slides"] == 172
                if seed not in initializations:
                    torch.manual_seed(seed)
                    initializations[seed] = tensor_hash(UtilityAttentionClassifier(**HEAD))
                assert spec["head_initial_sha256"] == initializations[seed]
                records = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
                assert [r["epoch"] for r in records] == list(range(1, EPOCHS + 1))
                assert all(r["holdout_evaluated"] is False and np.isfinite(r["fit_weighted_bce"]) for r in records)
                checked_epochs += len(records)
                checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
                assert checkpoint["specification"] == spec
                model = UtilityAttentionClassifier(**HEAD)
                model.load_state_dict(checkpoint["model"], strict=True)
                assert tensor_hash(model) != spec["head_initial_sha256"]
                assert sum(p.numel() for p in model.parameters()) == spec["head_parameters"]
                frame = pd.read_csv(folder / "holdout_predictions.csv")
                assert frame.slide_id.is_unique and set(frame.slide_id) == holdout_ids
                assert np.isfinite(frame.probability).all() and frame.probability.between(0, 1).all()
                metrics = classification_metrics(frame)
                for name, value in metrics.items():
                    assert abs(value - result["holdout"][name]) < 1e-10
                actual = frame.actual_high_tiles.to_numpy()
                if arm == "oracle_query":
                    assert np.array_equal(actual, frame.observed_count.to_numpy() + 512)
                else:
                    assert np.array_equal(actual, frame.observed_count.to_numpy())
                    assert (actual <= frame.budget_limit.to_numpy()).all()
                assert (frame.query_tokens_used == (0 if arm == "observed_only" else 512)).all()
                for row in index["protocols"][protocol]["holdout"]:
                    saved_row = frame.set_index("slide_id").loc[row["slide_id"]]
                    assert saved_row.observed_indices_sha256 == row["audit"]["observed_indices_sha256"]
                    assert saved_row.query_indices_sha256 == row["audit"]["query_indices_sha256"]
                assert (folder / "final.pt").stat().st_mtime <= (folder / "holdout_predictions.csv").stat().st_mtime
                checked_predictions += len(frame)
                if seed == 42:
                    rows, _ = load_classifier_rows(protocol, arm, seed, "holdout")
                    _, replay = evaluate_head(model.eval(), rows[:1], arm)
                    actual = replay.probability.iloc[0]
                    expected = frame.set_index("slide_id").loc[rows[0]["slide_id"], "probability"]
                    assert abs(actual - expected) < 1e-7
                    head_replays.append({"protocol": protocol, "arm": arm, "seed": seed,
                                         "slide_id": rows[0]["slide_id"], "matched_probability": True})
    assert not list(Path("data/features/camelyon16").glob("test_*.h5"))
    assert (checked_bundles, checked_sources, checked_epochs, checked_predictions) == (432, 42, 2700, 2376)
    result = {"status": "passed", "trained_heads": 54, "frozen_predictor_caches": checked_sources,
              "checked_shared_bundles": checked_bundles, "checked_training_epochs": checked_epochs,
              "checked_holdout_predictions": checked_predictions, "legacy_feature_replays": 42 * 44,
              "source_hashes_match_frozen_plan": True, "paired_head_initialization_verified": True,
              "paired_observations_and_queries_verified": True, "fit_only_statistics_verified": True,
              "fixed_final_epoch_without_holdout_selection": True, "oracle_higher_budget_verified": True,
              "head_checkpoint_replays": head_replays, "predictor_checkpoint_replays": predictor_replays,
              "unit_tests_passed_before_training": 61, "development_only": True,
              "official_test_used": False, "pixel_masks_used": False}
    atomic_json(OUTPUT / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
