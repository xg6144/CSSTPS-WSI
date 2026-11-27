"""Replay budgeted policies, actual-feature revelation and classification heads."""

import json

import numpy as np
import pandas as pd
import torch

from pmf.query_acquisition import METHODS, acquisition_order
from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .acquisition import EPOCHS, evaluate, folder
from .acquisition_data import EXTRA_TILES, OUTPUT, POLICIES, load_rows, slide_seed
from .anchored_readout import materialize, setup
from .evidence_data import PROTOCOL, SEEDS, initialize
from .mechanism import ROOT
from .train import atomic_json
from .utility import HEAD
from .utility_data import shared_index


def main():
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == h for p, h in plan["source_sha256"].items())
    provenance = json.loads((OUTPUT / "cache_index.json").read_text())
    assert sha256_file(OUTPUT / "cache.pt") == provenance["cache_sha256"]
    for source in provenance["source_predictions"]:
        assert sha256_file(source["path"]) == source["sha256"]
    cache = torch.load(OUTPUT / "cache.pt", weights_only=True, map_location="cpu")
    index = shared_index()
    _, _, teacher, _ = initialize()
    torch.set_num_threads(2)
    order_replays, actual_replays = 0, 0
    for role in ("fit", "holdout"):
        for row in index["protocols"][PROTOCOL][role]:
            sid = row["slide_id"]
            score = cache["scores"][sid]
            for method in METHODS:
                order = acquisition_order(score["risk"].numpy(), score["uncertainty"].numpy(),
                    score["coordinates"].numpy(), method, slide_seed(sid))
                np.testing.assert_array_equal(order, cache["orders"][method][sid].numpy())
                np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
                assert len(np.unique(order[:EXTRA_TILES])) == EXTRA_TILES
                order_replays += 1
    # Reconstruct all five actual-acquisition input families on held-out slides.
    for method in METHODS:
        rows = load_rows(method, "holdout")
        for row in rows:
            payload = torch.load(row["bundle"], weights_only=True, map_location="cpu")
            selected = row["acquired_local_indices"]
            torch.testing.assert_close(row["inputs"][1][:, -EXTRA_TILES:], payload["oracle_query"][:, selected].half(), atol=0, rtol=0)
            assert row["inputs"][-1].shape[1] == row["audit"]["query_count"] - EXTRA_TILES
            assert row["audit"]["observed_count"] == row["initial_observed_count"] + EXTRA_TILES
            assert not selected.requires_grad
            actual_replays += 1
    device = setup(42, "cuda:0")
    head_initial, count, maximum_error, parameters = {}, 0, 0., set()
    for method in POLICIES:
        rows = materialize(load_rows(method, "holdout"), device)
        for seed in SEEDS:
            path = folder(method, seed)
            result = json.loads((path / "results.json").read_text())
            spec = json.loads((path / "experiment.json").read_text())
            assert result["status"] == "complete" and result["optimizer_steps"] == 43 * EPOCHS
            assert not spec["pixel_masks_used_in_training"] and not spec["official_test_used"]
            assert spec["feature_acquisition_simulated_from_cache"]
            parameters.add(spec["head_parameters"])
            assert head_initial.setdefault(seed, spec["head_initial_sha256"]) == spec["head_initial_sha256"]
            assert sha256_file(path / "final.pt") == result["checkpoint_sha256"]
            history = [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]
            assert len(history) == EPOCHS and all(not x["holdout_evaluated"] for x in history)
            checkpoint = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
            assert checkpoint["specification"] == spec
            model = UtilityAttentionClassifier(**HEAD).to(device)
            model.load_state_dict(checkpoint["model"])
            metrics, frame = evaluate(model, rows, device)
            original = pd.read_csv(path / "holdout_predictions.csv").set_index("slide_id").sort_index()
            frame = frame.set_index("slide_id").sort_index()
            error = float((frame.logit - original.logit).abs().max())
            maximum_error = max(maximum_error, error)
            assert error < 2e-6
            for name in ("acquired_indices_sha256", "actual_high_tiles", "remaining_predicted_tokens"):
                assert np.array_equal(frame[name], original[name])
            for key, value in metrics.items():
                np.testing.assert_allclose(value, result["holdout"][key], atol=1e-7, rtol=1e-6)
            count += len(frame)
    assert len(parameters) == 1
    superseded = OUTPUT.with_name("acquisition_v1_name_conflict_superseded")
    repair_replays, repair_maximum_error = 0, 0.
    if superseded.exists():
        for method in POLICIES:
            for seed in SEEDS:
                old = pd.read_csv(superseded / folder(method, seed).name / "holdout_predictions.csv").set_index("slide_id").sort_index()
                new = pd.read_csv(folder(method, seed) / "holdout_predictions.csv").set_index("slide_id").sort_index()
                error = float((old.logit - new.logit).abs().max())
                assert error < 2e-6
                repair_maximum_error = max(repair_maximum_error, error)
                repair_replays += len(new)
    result = {"status": "passed", "classification_heads": 18, "trained_epochs": 18 * EPOCHS,
        "policy_orders_replayed": order_replays, "actual_query_feature_revelations_replayed": actual_replays,
        "heldout_head_logits_replayed": count, "max_logit_replay_error": maximum_error,
        "head_parameters_each_arm": parameters.pop(), "same_initial_head_parameters_per_seed": True,
        "same_actual_patch_budget_across_acquiring_policies": True, "pixel_masks_used_in_training": False,
        "official_test_used": False, "source_hashes_unchanged": True,
        "cache_simulation_only": True, "not_full_wsi_closed_loop": True, "no_risk_guarantee": True,
        "module_relocation_replication_logits": repair_replays, "module_relocation_max_logit_error": repair_maximum_error}
    atomic_json(OUTPUT / "verification.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
