"""Replay new readouts, fit moments, source hashes and acquisition budgets."""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from pmf.anchored_readout import AnchoredReadout
from pmf.encoder import sha256_file
from .anchored_data import ARMS, HEAD_SEEDS, OUTPUT, load_rows, moments, reference_predictions
from .anchored_readout import CONFIG, EPOCHS, evaluate, folder, materialize, score_frame, setup
from .mechanism import ROOT
from .refinement import tensor_hash
from .train import atomic_json
from .utility_data import OUTPUT as SOURCE, PROTOCOLS


def parameter_hash(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == value for p, value in plan["source_sha256"].items())
    refs = json.loads((OUTPUT / "references/index.json").read_text())
    for metadata in refs["protocols"].values():
        assert sha256_file(metadata["source_checkpoint"]) == metadata["source_checkpoint_sha256"]
    count, initial_count, parameters, initial_hashes = 0, 0, set(), {}
    device = setup(42, "cuda:0")
    max_error = 0.
    for protocol in PROTOCOLS:
        reference = pd.DataFrame(reference_predictions(protocol, "holdout")).set_index("slide_id").sort_index()
        expected_budget = None
        for arm in ARMS:
            fit, metadata = load_rows(protocol, arm, "fit")
            mean, scale = moments(fit)
            if arm in ("global_raw", "mean_query"):
                mean, scale = torch.zeros_like(mean), torch.ones_like(scale)
            if metadata is not None:
                source = metadata["source"]
                assert sha256_file(source["checkpoint"]) == source["checkpoint_sha256"]
            holdout, _ = load_rows(protocol, arm, "holdout")
            holdout = materialize(holdout, device)
            for seed in HEAD_SEEDS:
                path = folder(protocol, arm, seed)
                spec = json.loads((path / "experiment.json").read_text())
                result = json.loads((path / "results.json").read_text())
                assert result["status"] == "complete" and result["epochs"] == EPOCHS
                assert result["optimizer_steps"] == 43 * EPOCHS
                assert not spec["pixel_masks_used"] and not spec["official_test_used"]
                assert not spec["predictor_updated"] and not spec["reference_updated"]
                assert sha256_file(path / "final.pt") == result["checkpoint_sha256"]
                history = [json.loads(x) for x in (path / "metrics.jsonl").read_text().splitlines()]
                assert [x["epoch"] for x in history] == list(range(1, EPOCHS + 1))
                assert all(x["holdout_evaluated"] is False for x in history)
                torch.manual_seed(seed)
                model = AnchoredReadout(mean, scale, **CONFIG)
                assert tensor_hash(model) == spec["initial_model_sha256"]
                initial_hash = parameter_hash(model)
                key = protocol, seed
                assert initial_hashes.setdefault(key, initial_hash) == initial_hash
                initial_count += result["initial_reference_replays"]
                parameters.add(spec["trainable_parameters"])
                saved = torch.load(path / "final.pt", weights_only=True, map_location="cpu")
                assert saved["specification"] == spec
                torch.testing.assert_close(saved["model"]["mean"], mean, atol=0, rtol=0)
                torch.testing.assert_close(saved["model"]["scale"], scale, atol=0, rtol=0)
                model.load_state_dict(saved["model"])
                model.to(device)
                measured, frame = evaluate(model, holdout, device)
                original = pd.read_csv(path / "holdout_predictions.csv").set_index("slide_id").sort_index()
                frame = frame.set_index("slide_id").sort_index()
                assert original.index.equals(reference.index) and frame.index.equals(original.index)
                error = np.max(np.abs(frame.logit - original.logit))
                assert error < 2e-6
                max_error = max(max_error, float(error))
                np.testing.assert_allclose(frame.reference_logit, reference.logit, atol=0, rtol=0)
                assert np.array_equal(original.observed_indices_sha256, frame.observed_indices_sha256)
                assert np.array_equal(original.query_indices_sha256, frame.query_indices_sha256)
                if expected_budget is None:
                    expected_budget = original.actual_high_tiles.to_numpy()
                assert np.array_equal(original.actual_high_tiles, expected_budget)
                for metric, value in measured.items():
                    np.testing.assert_allclose(value, result["holdout"][metric], atol=1e-7, rtol=1e-6)
                count += len(frame)
            del fit, holdout
    assert len(parameters) == 1
    output = {"status": "passed", "completed_trials": len(PROTOCOLS) * len(ARMS) * len(HEAD_SEEDS),
              "trained_epochs": 50 * EPOCHS, "replayed_holdout_logits": count,
              "maximum_replay_absolute_error": max_error, "initial_exact_reference_equalities": initial_count,
              "identical_initial_parameters_per_head_seed_across_arms": True,
              "trainable_parameters_each_arm": parameters.pop(), "fit_only_moments_recomputed": 10,
              "same_actual_high_acquisition": True, "all_source_hashes_unchanged": True,
              "official_test_used": False, "pixel_masks_used": False, "independent_confirmation": False}
    atomic_json(OUTPUT / "verification.json", output)
    print(json.dumps(output))


if __name__ == "__main__":
    main()
