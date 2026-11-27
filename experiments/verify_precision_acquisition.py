"""Replay every policy, actual acquisition and held-out classifier prediction."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.precision_acquisition import ensemble_scores
from pmf.query_acquisition import coverage_order
from pmf.utility import UtilityAttentionClassifier
from .acquisition_data import EXTRA_TILES, OUTPUT as PRIOR, slide_seed
from .anchored_readout import setup
from .evidence_data import PROTOCOL, SEEDS
from .mechanism import ROOT
from .precision_acquisition import EPOCHS, evaluate, folder, materialize
from .precision_acquisition_data import OUTPUT, POLICIES, READOUTS, load_rows, load_teacher
from .train import atomic_json
from .utility import HEAD
from .utility_data import shared_index


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    status = json.loads((OUTPUT / "status.json").read_text())
    assert status["phase"] == "complete" and status["complete_runs"] == 18 and status["failed_runs"] == 0
    plan = json.loads((OUTPUT / "plan.json").read_text())
    for path, expected in plan["source_sha256"].items():
        assert sha256_file(ROOT / path) == expected
    meta = json.loads((OUTPUT / "cache_index.json").read_text())
    for path, expected in ((OUTPUT / "cache.pt", meta["cache_sha256"]),
                           (meta["prior_cache"], meta["prior_cache_sha256"]),
                           (meta["teacher_container"], meta["teacher_container_sha256"])):
        assert sha256_file(path) == expected
    predictions = []
    for source in meta["source_predictions"]:
        assert sha256_file(source["path"]) == source["sha256"]
        predictions.append(torch.load(source["path"], weights_only=True, map_location="cpu")["predictions"])
    cache = torch.load(OUTPUT / "cache.pt", weights_only=True, map_location="cpu")
    prior = torch.load(PRIOR / "cache.pt", weights_only=True, map_location="cpu")
    teacher = load_teacher()
    torch.set_num_threads(2)
    score_replays, order_replays, actual_replays = 0, 0, 0
    for role in ("fit", "holdout"):
        for row in shared_index()["protocols"][PROTOCOL][role]:
            sid = row["slide_id"]
            features = torch.stack([p[sid] for p in predictions])
            for name in ("bf16", "fp32"):
                score = ensemble_scores(teacher, features, name)
                for key in ("mean", "variance"):
                    torch.testing.assert_close(score[key], cache["scores"][sid][f"{name}_{key}"], atol=0, rtol=0)
                score_replays += 1
            np.testing.assert_array_equal(cache["orders"]["bf16_disagreement"][sid].numpy(),
                np.argsort(-cache["scores"][sid]["bf16_variance"].numpy(), kind="stable"))
            np.testing.assert_array_equal(cache["orders"]["fp32_disagreement"][sid].numpy(),
                np.argsort(-cache["scores"][sid]["fp32_variance"].numpy(), kind="stable"))
            np.testing.assert_array_equal(cache["orders"]["coverage"][sid].numpy(),
                coverage_order(prior["scores"][sid]["coordinates"].numpy(), slide_seed(sid)))
            for policy in POLICIES:
                order = cache["orders"][policy][sid]
                np.testing.assert_array_equal(order.sort().values.numpy(), np.arange(len(features[0])))
                order_replays += 1
        for policy in POLICIES:
            actual = load_rows(policy, "actual_only", role)
            combined = load_rows(policy, "actual_plus_predicted", role)
            for first, second in zip(actual, combined):
                assert first["slide_id"] == second["slide_id"]
                sid = first["slide_id"]
                payload = torch.load(first["bundle"], weights_only=True, map_location="cpu")
                selected = first["acquired_local_indices"]
                assert len(selected) == EXTRA_TILES and len(selected.unique()) == EXTRA_TILES
                torch.testing.assert_close(first["inputs"][0], second["inputs"][0], atol=0, rtol=0)
                torch.testing.assert_close(first["inputs"][1], second["inputs"][1], atol=0, rtol=0)
                torch.testing.assert_close(first["inputs"][1][:, -EXTRA_TILES:], payload["oracle_query"][:, selected].half(), atol=0, rtol=0)
                assert first["inputs"][-1] is None and first["remaining_predicted_tokens"] == 0
                keep = torch.ones(first["audit"]["query_count"], dtype=torch.bool)
                keep[selected] = False
                torch.testing.assert_close(second["inputs"][-1], prior["predictions"][sid][None, keep], atol=0, rtol=0)
                assert first["audit"]["observed_count"] == second["audit"]["observed_count"] == first["initial_observed_count"] + EXTRA_TILES
                assert first["acquired_indices_sha256"] == second["acquired_indices_sha256"]
                actual_replays += 2
            del actual, combined
    del predictions, prior

    device = setup(42, args.device)
    initialization, budgets = {}, {}
    logits_replayed, maximum, legacy_count, legacy_maximum = 0, 0., 0, 0.
    parameters = set()
    for policy in POLICIES:
        for readout in READOUTS:
            rows = materialize(load_rows(policy, readout, "holdout"), device)
            for seed in SEEDS:
                path = folder(policy, readout, seed)
                spec = json.loads((path / "experiment.json").read_text())
                result = json.loads((path / "results.json").read_text())
                assert result["epochs"] == EPOCHS and result["optimizer_steps"] == EPOCHS * 43
                assert not spec["pixel_masks_used_in_training"] and not spec["official_test_used"]
                assert initialization.setdefault(seed, spec["head_initial_sha256"]) == spec["head_initial_sha256"]
                parameters.add(spec["head_parameters"])
                assert sha256_file(path / "final.pt") == result["checkpoint_sha256"]
                history = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
                assert len(history) == EPOCHS and all(not r["holdout_evaluated"] for r in history)
                assert [r["epoch"] for r in history] == list(range(1, EPOCHS + 1))
                checkpoint = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
                assert checkpoint["specification"] == spec
                model = UtilityAttentionClassifier(**HEAD).to(device)
                model.load_state_dict(checkpoint["model"])
                metrics, frame = evaluate(model, rows, device)
                expected = pd.read_csv(path / "holdout_predictions.csv").set_index("slide_id").sort_index()
                actual = frame.set_index("slide_id").sort_index()
                error = float((actual.logit - expected.logit).abs().max())
                maximum = max(maximum, error)
                assert error < 2e-6
                for name in ("acquired_indices_sha256", "actual_high_tiles", "remaining_predicted_tokens"):
                    np.testing.assert_array_equal(actual[name].to_numpy(), expected[name].to_numpy())
                for metric, value in metrics.items():
                    np.testing.assert_allclose(value, result["holdout"][metric], atol=1e-7, rtol=1e-6)
                for sid, record in actual.iterrows():
                    pair = (record.actual_high_tiles, record.actual_high_fraction)
                    assert budgets.setdefault(sid, pair) == pair
                logits_replayed += len(frame)
                if readout == "actual_plus_predicted" and policy in ("bf16_disagreement", "coverage"):
                    old_policy = "uncertainty" if policy == "bf16_disagreement" else "uniform"
                    old = pd.read_csv(PRIOR / f"{old_policy}_h{seed}" / "holdout_predictions.csv").set_index("slide_id").sort_index()
                    legacy_error = float((expected.logit - old.logit).abs().max())
                    assert legacy_error < 2e-6
                    legacy_maximum = max(legacy_maximum, legacy_error)
                    legacy_count += len(old)
            del rows
    assert len(parameters) == 1 and len(budgets) == 44
    result = {"status": "passed", "trained_classification_heads": 18, "model_epochs": 18 * EPOCHS,
        "source_files_verified": len(plan["source_sha256"]), "frozen_prediction_caches_verified": len(meta["source_predictions"]),
        "precision_score_families_replayed": score_replays, "acquisition_orders_replayed": order_replays,
        "actual_feature_input_families_replayed": actual_replays,
        "heldout_logits_replayed": logits_replayed, "maximum_logit_error": maximum,
        "legacy_control_heads_retrained": 6, "legacy_control_logits_reproduced": legacy_count,
        "maximum_legacy_control_logit_error": legacy_maximum, "same_initialization_per_head_seed": True,
        "head_parameters_each_condition": parameters.pop(), "same_actual_patch_budget_all_conditions": True,
        "masks_used_for_training_or_selection": False, "official_test_used": False,
        "cache_simulation_only": True, "independent_validation": False}
    atomic_json(OUTPUT / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
