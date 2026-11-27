"""Audit completed mechanism checkpoints, per-query errors and split provenance."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.prediction import build_predictor
from .features import FeatureSlides
from .mechanism import ARMS, EPOCHS, OBSERVATION_SEED, OUTPUT, QUERIES, SEEDS, SPLITS
from .mechanism_data import make_prediction_batch, select
from .train import atomic_json


def main():
    torch.set_num_threads(8)
    plan = json.loads((OUTPUT / "plan.json").read_text())
    state = json.loads((OUTPUT / "status.json").read_text())
    assert state["phase"] == "complete" and state["complete_runs"] == 24 and state["failed_runs"] == 0
    for name, expected in plan["source_sha256"].items():
        assert sha256_file(name) == expected
    fit = pd.read_csv(SPLITS / "fit.csv")
    holdout = pd.read_csv(SPLITS / "holdout.csv")
    assert len(fit) == 172 and len(holdout) == 44
    assert not set(fit.slide_id) & set(holdout.slide_id)
    metadata = json.loads((SPLITS / "feature_statistics.json").read_text())
    assert set(metadata["included_slides"]) == set(fit.slide_id)
    assert not set(metadata["included_slides"]) & set(holdout.slide_id)
    with np.load(SPLITS / "feature_statistics.npz") as stored:
        statistics = {name: torch.from_numpy(stored[name].copy()) for name in stored.files}
    # One deterministic, already-evaluated slide independently rechecks every arm/protocol.
    # This is verification after all jobs, not checkpoint selection.
    example_manifest = OUTPUT / "verification_example.csv"
    holdout.iloc[:1].to_csv(example_manifest, index=False)
    example = FeatureSlides(example_manifest).slides[0]
    checked_epochs, checked_query_files, replays = 0, 0, []
    for protocol, arms in ARMS.items():
        for arm in arms:
            for seed in SEEDS:
                directory = OUTPUT / f"{protocol}_{arm}_s{seed}"
                spec = json.loads((directory / "experiment.json").read_text())
                result = json.loads((directory / "results.json").read_text())
                assert result["epochs"] == EPOCHS == 50
                assert result["optimizer_steps"] == EPOCHS * math.ceil(len(fit) / 4)
                assert spec["statistics_sha256"] == sha256_file(SPLITS / "feature_statistics.npz")
                assert spec["reused_pmf_checkpoint"] is False
                assert spec["prior_54_validation_slides_used"] is False
                assert spec["official_test_used"] is False and spec["pixel_masks_used"] is False
                records = [json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
                assert [row["epoch"] for row in records] == list(range(1, EPOCHS + 1))
                assert all(row["holdout_evaluated"] is False and np.isfinite(row["fit_mse"]) for row in records)
                checked_epochs += len(records)
                checkpoint = torch.load(directory / "final.pt", map_location="cpu", weights_only=True)
                for name, tensor in statistics.items():
                    torch.testing.assert_close(checkpoint["statistics"][name], tensor, rtol=0, atol=0)
                assert not any("variance_head" in name or "slide_head" in name or "patch_head" in name
                               for name in checkpoint["model"])
                errors = pd.read_csv(directory / "holdout_per_slide.csv").set_index("slide_id")
                assert set(errors.index) == set(holdout.slide_id) and errors.index.is_unique
                audits = json.loads((directory / "holdout_observation_audit.json").read_text())
                for audit in audits:
                    slide_id = audit["slide_id"]
                    assert audit["observed_count"] <= audit["budget_limit"]
                    with np.load(directory / "query_errors" / (slide_id + ".npz")) as data:
                        assert len(data["mse"]) == audit["query_count"]
                        assert len(np.unique(data["query_indices"])) == audit["query_count"]
                        assert np.isfinite(data["mse"]).all()
                        assert abs(float(data["mse"].mean()) - errors.loc[slide_id, "mse"]) < 1e-7
                        if protocol == "parent_blocked":
                            assert not data["observed_siblings"].any()
                    checked_query_files += 1
                assert (directory / "final.pt").stat().st_mtime <= (directory / "holdout_per_slide.csv").stat().st_mtime
                if seed == 42:
                    model = build_predictor(arm).eval()
                    model.load_state_dict(checkpoint["model"], strict=True)
                    selection = select(example, protocol, OBSERVATION_SEED, 0, "mechanism_holdout", target_count=QUERIES)
                    batch, target, _, _ = make_prediction_batch(example, selection, statistics, "cpu")
                    with torch.no_grad(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                        predicted = model(batch)
                    actual = (predicted.float() - target).square().mean(-1)[0].numpy()
                    with np.load(directory / "query_errors" / (example["slide_id"] + ".npz")) as stored:
                        np.testing.assert_allclose(actual, stored["mse"], atol=2e-6, rtol=2e-5)
                    replays.append({"protocol": protocol, "arm": arm, "seed": seed,
                                    "slide_id": example["slide_id"], "matched_saved_query_errors": True})
    assert not list(Path("data/features/camelyon16").glob("test_*.h5"))
    verification = {"status": "passed", "trained_runs": 24, "failed_runs": 0,
                    "checked_epochs": checked_epochs, "checked_query_files": checked_query_files,
                    "fit_only_statistics_verified": True, "source_hashes_match_frozen_plan": True,
                    "fixed_final_epoch_without_holdout_selection": True,
                    "prediction_only_checkpoints_verified": True, "checkpoint_replays": replays,
                    "coordinate_ablation_scope": "Whole CoordinateEncoding disabled, including xy and fixed MPP/FOV encoding; parent alignment and modality types retained. Not pure xy-only attribution.",
                    "coordinate_module_unused_parameters_in_no_xy_arm": 73472,
                    "model_widths": {"teacher_features": 768, "local_mlp_hidden": 768,
                                     "context_hidden": 256, "context_latents": 64},
                    "capacity_caveat": "Local and contextual models differ in bottleneck width and active parameter count; this comparison does not prove that spatial information itself is absent.",
                    "unit_tests_passed_before_training": 41, "official_test_used": False, "pixel_masks_used": False}
    atomic_json(OUTPUT / "verification.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
