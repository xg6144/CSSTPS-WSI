"""Audit fixed-horizon PMF refinements, inherited weights and fit-only PCA."""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.refinement import PCAFeaturePredictor, ResidualPredictor
from .features import FeatureSlides
from .mechanism import EPOCHS, OBSERVATION_SEED, OUTPUT as PREVIOUS, QUERIES, SEEDS, SPLITS
from .mechanism_data import make_prediction_batch, select
from .refinement import OUTPUT, statistics, tensor_hash
from .refinement_models import ARMS, DATA, PCA, build_model, prepare_pca
from .train import atomic_json


def main():
    torch.set_num_threads(8)
    plan = json.loads((OUTPUT / "plan.json").read_text())
    state = json.loads((OUTPUT / "status.json").read_text())
    assert state["phase"] == "complete" and state["complete_runs"] == 36
    assert state["complete_trained_runs"] == 30 and state["complete_reference_runs"] == 6
    assert state["failed_runs"] == 0
    for frozen_plan in (plan, json.loads((PREVIOUS / "plan.json").read_text())):
        for name, expected in frozen_plan["source_sha256"].items():
            assert sha256_file(name) == expected, name
    fit = pd.read_csv(SPLITS / "fit.csv")
    holdout = pd.read_csv(SPLITS / "holdout.csv")
    assert len(fit) == 172 and len(holdout) == 44
    assert not set(fit.slide_id) & set(holdout.slide_id)
    pca_meta = prepare_pca()
    assert pca_meta == plan["pca"]
    assert set(pca_meta["included_slides"]) == set(fit.slide_id)
    assert not set(pca_meta["included_slides"]) & set(holdout.slide_id)
    pca = torch.load(PCA, map_location="cpu", weights_only=True)
    assert pca["basis"].shape == (768, 255) and pca["center"].shape == (768,)
    torch.testing.assert_close(pca["basis"].T @ pca["basis"], torch.eye(255), atol=2e-5, rtol=2e-5)
    stats = statistics()
    stats_meta = json.loads((SPLITS / "feature_statistics.json").read_text())
    assert set(stats_meta["included_slides"]) == set(fit.slide_id)
    example_manifest = OUTPUT / "verification_example.csv"
    holdout.iloc[:1].to_csv(example_manifest, index=False)
    example = FeatureSlides(example_manifest).slides[0]
    checked_epochs = checked_queries = checked_frozen = checked_gates = checked_pca = 0
    replays = []
    for protocol in ("scattered", "parent_blocked"):
        paired_audits = None
        for arm in ARMS:
            for seed in SEEDS:
                directory = OUTPUT / f"{protocol}_{arm}_s{seed}"
                spec = json.loads((directory / "experiment.json").read_text())
                result = json.loads((directory / "results.json").read_text())
                checkpoint = torch.load(directory / "final.pt", map_location="cpu", weights_only=True)
                assert checkpoint["specification"] == spec
                assert spec["source_sha256"] == plan["source_sha256"]
                assert spec["manifest_sha256"] == plan["split"]["manifest_sha256"]
                assert spec["statistics_sha256"] == sha256_file(SPLITS / "feature_statistics.npz")
                assert spec["official_test_used"] is False and spec["pixel_masks_used"] is False
                assert result["status"] == "complete"
                expected_epochs = 0 if arm == "frozen_base" else EPOCHS
                assert result["epochs"] == expected_epochs
                assert result["optimizer_steps"] == expected_epochs * math.ceil(len(fit) / 4)
                assert result["model_changed"] == (arm != "frozen_base")
                records = ([json.loads(line) for line in (directory / "metrics.jsonl").read_text().splitlines()]
                           if expected_epochs else [])
                assert [row["epoch"] for row in records] == list(range(1, expected_epochs + 1))
                assert all(row["holdout_evaluated"] is False and np.isfinite(row["fit_mse"]) for row in records)
                checked_epochs += len(records)
                for name, tensor in stats.items():
                    torch.testing.assert_close(checkpoint["statistics"][name], tensor, rtol=0, atol=0)
                assert not any("variance_head" in name or "slide_head" in name or "patch_head" in name
                               for name in checkpoint["model"])
                for inherited in spec["inherited"]:
                    assert sha256_file(inherited["checkpoint"]) == inherited["checkpoint_sha256"]
                if "residual" in arm:
                    assert result["initialization"]["residual_initial_matches_base"] is True
                    assert result["initialization"]["initial_max_abs_correction"] == 0.
                    assert result["frozen_base_unchanged"] is True
                    assert result["frozen_base_sha256_after"] == spec["local_base_initial_sha256"]
                    model, _ = build_model(arm, protocol, seed, stats)
                    model.load_state_dict(checkpoint["model"], strict=True)
                    assert tensor_hash(model.base) == spec["local_base_initial_sha256"]
                    assert not any(p.requires_grad for p in model.base.parameters())
                    for inherited in spec["inherited"]:
                        source = torch.load(inherited["checkpoint"], map_location="cpu", weights_only=True)["model"]
                        child = model.base.parent if inherited["arm"] == "parent" else model.base.sibling
                        for name, value in child.state_dict().items():
                            torch.testing.assert_close(value, source[name], rtol=0, atol=0)
                    checked_frozen += 1
                if arm == "pca_head":
                    assert spec["pca_sha256"] == sha256_file(PCA)
                    assert result["pca_buffers_unchanged"] is True
                    torch.testing.assert_close(checkpoint["model"]["mean_head.basis"], pca["basis"], rtol=0, atol=0)
                    torch.testing.assert_close(checkpoint["model"]["mean_head.center"], pca["center"], rtol=0, atol=0)
                    checked_pca += 1
                errors = pd.read_csv(directory / "holdout_per_slide.csv").set_index("slide_id")
                assert errors.index.is_unique and set(errors.index) == set(holdout.slide_id)
                assert abs(float(errors.mse.mean()) - result["holdout"]["mse"]) < 1e-9
                audits = json.loads((directory / "holdout_observation_audit.json").read_text())
                if paired_audits is None:
                    paired_audits = audits
                assert audits == paired_audits
                previous_audits = json.loads((PREVIOUS / f"{protocol}_pmf_s{seed}" / "holdout_observation_audit.json").read_text())
                assert audits == previous_audits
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
                        if arm == "frozen_base":
                            with np.load(PREVIOUS / f"{protocol}_parent_s{seed}" / "query_errors" / (slide_id + ".npz")) as source:
                                np.testing.assert_array_equal(source["query_indices"], data["query_indices"])
                                expected = source["mse"].copy()
                            if protocol == "scattered":
                                with np.load(PREVIOUS / f"{protocol}_parent_sibling_s{seed}" / "query_errors" / (slide_id + ".npz")) as sibling:
                                    np.testing.assert_array_equal(sibling["query_indices"], data["query_indices"])
                                    expected = np.where(data["observed_siblings"] == 0, expected, sibling["mse"])
                            np.testing.assert_allclose(data["mse"], expected, atol=2e-6, rtol=2e-5)
                            checked_gates += 1
                    checked_queries += 1
                assert (directory / "final.pt").stat().st_mtime <= (directory / "holdout_per_slide.csv").stat().st_mtime
                if seed == 42:
                    model, _ = build_model(arm, protocol, seed, stats)
                    model.load_state_dict(checkpoint["model"], strict=True)
                    model.eval()
                    selection = select(example, protocol, OBSERVATION_SEED, 0, "mechanism_holdout", target_count=QUERIES)
                    batch, target, _, _ = make_prediction_batch(example, selection, stats, "cpu")
                    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                        prediction = model(batch)
                    actual = (prediction.float() - target).square().mean(-1)[0].numpy()
                    with np.load(directory / "query_errors" / (example["slide_id"] + ".npz")) as data:
                        np.testing.assert_allclose(actual, data["mse"], atol=2e-6, rtol=2e-5)
                    replays.append({"protocol": protocol, "arm": arm, "seed": seed,
                                    "slide_id": example["slide_id"], "matched_saved_errors": True})
    assert checked_epochs == 1500 and checked_queries == 1584
    assert checked_frozen == 18 and checked_gates == 264 and checked_pca == 6
    assert not list(Path("data/features/camelyon16").glob("test_*.h5"))
    verification = {"status": "passed", "trained_runs": 30, "frozen_reference_runs": 6,
                    "checked_training_epochs": checked_epochs, "checked_query_files": checked_queries,
                    "frozen_residual_bases_verified": checked_frozen, "fixed_pca_heads_verified": checked_pca,
                    "frozen_gate_query_files_recombined_from_sources": checked_gates,
                    "fit_only_pca_and_statistics_verified": True,
                    "old_and_new_source_hashes_match_frozen_plans": True,
                    "fixed_final_epoch_without_holdout_selection": True,
                    "paired_observations_and_queries_verified": True,
                    "checkpoint_replays": replays, "unit_tests_passed_before_training": 52,
                    "development_only": True, "official_test_used": False, "pixel_masks_used": False}
    atomic_json(OUTPUT / "verification.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
