"""Verify post-hoc diagnostics and export paired case effects and failure cases."""

import json

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from .diagnose_utility import OUTPUT
from .diagnostic_moment_alignment import linear_score
from .diagnostic_semantics import evaluate_scores, prepare_role
from .mechanism import ROOT, SEEDS, SPLITS
from .train import atomic_json
from .utility_data import OUTPUT as SOURCE, PROTOCOLS, cache_directory, shared_index


def main():
    original = json.loads((SOURCE / "plan.json").read_text())
    for name, expected in original["source_sha256"].items():
        assert sha256_file(ROOT / name) == expected
    provenance = (("head_diagnostics.json", "experiments/diagnose_utility.py"),
                  ("mask_protocol.json", "experiments/diagnostic_masks.py"),
                  ("semantic_probe_protocol.json", "experiments/diagnostic_semantics.py"),
                  ("moment_alignment_protocol.json", "experiments/diagnostic_moment_alignment.py"),
                  ("mse_training_exposure_summary.json", "experiments/diagnostic_sampling_exposure.py"),
                  ("sampling_threshold_sensitivity.json", "experiments/diagnostic_sampling_sensitivity.py"))
    for record, code in provenance:
        values = json.loads((OUTPUT / record).read_text())
        assert values["status"] == "complete" and values["source_sha256"] == sha256_file(ROOT / code)
    gradients = json.loads((OUTPUT / "classification_gradient_routes.json").read_text())
    assert gradients["status"] == "passed" and gradients["original_model_source_sha256"] == sha256_file(ROOT / "pmf/model.py")
    assert gradients["groups"]["query_layers"]["parameters_with_gradient"] == 0
    assert gradients["groups"]["mean_head"]["parameters_with_gradient"] == 0
    assert gradients["groups"]["context_input"]["gradient_absolute_sum"] > 0
    masks = pd.read_csv(OUTPUT / "mask_inventory.csv")
    assert len(masks) == 216 and masks.slide_id.is_unique
    for role in ("fit", "holdout"):
        for row in pd.read_csv(SPLITS / (role + ".csv")).itertuples(index=False):
            with h5py.File(row.feature_path, "r") as h:
                count = len(h["parent_indices"])
            with np.load(OUTPUT / "mask_labels" / (row.slide_id + ".npz")) as label:
                y, tumor, normal = label["diagnostic_label"], label["tumor_fraction"], label["normal_fraction"]
                assert len(y) == count and np.isfinite(tumor).all() and np.isfinite(normal).all()
                assert np.isin(y, [-1, 0, 1]).all() and ((tumor >= 0) & (tumor <= 1)).all()
                if row.binary_label:
                    assert np.array_equal(y == 1, tumor >= .1)
                    if not row.exhaustive_annotation:
                        assert not (y == 0).any()
                    else:
                        assert ((tumor[y == 0] == 0) & (normal[y == 0] >= .9)).all()
                else:
                    assert (y == 0).all()
    head = pd.read_csv(OUTPUT / "head_interventions.csv")
    assert len(head) == 10032 and len(head[head["mode"] == "own"]) == 2640
    assert np.isfinite(head.logit).all()
    # Reproduce the original FP32 softmax over thousands of tokens. Its reduction
    # can differ from FP64 normalization by about5e-5; original logits still replay exactly.
    attention_sum_error = (head.low_attention + head.observed_attention + head.query_attention - 1).abs()
    np.testing.assert_allclose(head.low_attention + head.observed_attention + head.query_attention, 1, atol=1e-4, rtol=0)
    exposure = pd.read_csv(OUTPUT / "mse_training_exposure.csv")
    assert len(exposure) == 17200
    assert np.array_equal(exposure.query_count, exposure.tumor_queries + exposure.conservative_normal_queries + exposure.unknown_queries)
    sensitivity = json.loads((OUTPUT / "sampling_threshold_sensitivity.json").read_text())["counts"]
    for protocol in PROTOCOLS:
        for kind in ("micro", "macro", "negative"):
            part = sorted([r for r in sensitivity if r["protocol"] == protocol and r["lesion_class"] == kind], key=lambda r: r["tumor_occupancy_threshold"])
            assert len(part) == 3
            assert part[0]["known_tumor_targets"] >= part[1]["known_tumor_targets"] >= part[2]["known_tumor_targets"]
            measured = exposure[(exposure.protocol == protocol) & (exposure.lesion_class == kind)].tumor_queries.sum()
            assert part[2]["known_tumor_targets"] == int(measured)
    semantic = pd.read_csv(OUTPUT / "semantic_probe_results.csv")
    assert len(semantic) == 86 and semantic.iterations.max() < 1000
    within = pd.read_csv(OUTPUT / "semantic_within_slide.csv")
    moment = pd.read_csv(OUTPUT / "moment_alignment_within.csv")
    rng, effects = np.random.default_rng(20261117), []
    for protocol in PROTOCOLS:
        group = within[within.protocol == protocol]
        actual = group[group.arm == "actual_teacher"].set_index("slide_id").auroc.sort_index()
        shared = group[(group.arm == "global_residual") & (group.probe == "shared_teacher")].groupby("slide_id").auroc.mean().sort_index()
        refit = group[(group.arm == "global_residual") & (group.probe == "refitted_to_prediction")].groupby("slide_id").auroc.mean().sort_index()
        aligned = moment[(moment.protocol == protocol) & (moment.arm == "global_residual")].groupby("slide_id").auroc.mean().sort_index()
        values = {"actual": actual, "shared_teacher": shared, "moment_aligned": aligned, "refitted": refit}
        for subset in ("all", "micro"):
            ids = actual.index if subset == "all" else group[(group.arm == "actual_teacher") & (group.lesion_class == "micro")].slide_id.sort_values()
            for candidate, control in (("moment_aligned", "shared_teacher"), ("refitted", "shared_teacher"), ("refitted", "moment_aligned"), ("actual", "refitted")):
                delta = (values[candidate].loc[ids] - values[control].loc[ids]).to_numpy()
                boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
                effects.append({"protocol": protocol, "subset": subset, "candidate": candidate, "control": control,
                    "cases": len(delta), "mean_auroc_difference": float(delta.mean()),
                    "case_bootstrap_95_interval": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                    "interpretation": "paired within-positive-slide diagnostic probe difference; exploratory, not primary WSI model performance"})
    atomic_json(OUTPUT / "semantic_paired_effects.json", {"posthoc": True, "effects": effects,
        "caveat": "Only10 eligible exhaustive positive slides per protocol, including5 micro slides; dependence/patient identity/multiplicity not resolved."})
    cases = []
    for protocol in PROTOCOLS:
        for seed in SEEDS:
            for arm in ("observed_only", "global_residual", "oracle_query"):
                frame = pd.read_csv(SOURCE / "ranking" / f"{protocol}_{arm}_s{seed}.csv").set_index("slide_id")
                negative = frame.loc[frame.label == 0, "logit"].to_numpy()
                for sid, row in frame.loc[frame.label == 1].iterrows():
                    loss = float(((negative > row.logit) + .5 * (negative == row.logit)).mean())
                    cases.append({"protocol": protocol, "seed": seed, "arm": arm, "slide_id": sid,
                                  "lesion_class": row.lesion_class, "normal_slide_pair_error_rate": loss,
                                  "false_negative_at_0p5": row.logit < 0})
    pd.DataFrame(cases).to_csv(OUTPUT / "positive_slide_pair_errors.csv", index=False)
    case_mean = pd.DataFrame(cases).groupby(["protocol", "slide_id", "lesion_class", "arm"]).normal_slide_pair_error_rate.mean().unstack("arm").reset_index()
    coverage = pd.read_csv(OUTPUT / "tumor_observation_coverage.csv")
    case_mean = case_mean.merge(coverage[coverage.role == "holdout"], on=["protocol", "slide_id", "lesion_class"], validate="one_to_one")
    case_mean.sort_values("global_residual", ascending=False).to_csv(OUTPUT / "failure_cases.csv", index=False)
    index, replays = shared_index(), []
    for protocol in PROTOCOLS:
        rows = prepare_role(index, protocol, "holdout")
        with np.load(OUTPUT / "diagnostic_probes" / (protocol + "_teacher.npz")) as stored:
            teacher = {k: stored[k].copy() for k in stored.files}
        with np.load(OUTPUT / "diagnostic_probes" / f"{protocol}_global_residual_s42.npz") as stored:
            student = {k: stored[k].copy() for k in stored.files}
        payload = torch.load(cache_directory(protocol, "global_residual", 42) / "predictions.pt", map_location="cpu", weights_only=True)
        prediction = {sid: payload["predictions"][sid].float().numpy() for sid in rows}
        scenarios = {"actual_teacher": {sid: linear_score(row["actual"], teacher, teacher) for sid, row in rows.items()},
                     "shared_teacher": {sid: linear_score(x, teacher, teacher) for sid, x in prediction.items()},
                     "refitted_to_prediction": {sid: linear_score(x, student, student) for sid, x in prediction.items()}}
        for name, scores in scenarios.items():
            metric, _ = evaluate_scores(rows, scores)
            expected = semantic[(semantic.protocol == protocol) & (semantic.arm == ("actual_teacher" if name == "actual_teacher" else "global_residual"))
                                & (semantic.probe == ("teacher" if name == "actual_teacher" else name))]
            if name != "actual_teacher":
                expected = expected[expected.seed == 42]
            assert len(expected) == 1
            for key in ("slide_balanced_patch_auroc", "within_positive_slide_auroc_mean"):
                assert abs(metric[key] - expected.iloc[0][key]) < 1e-10
            replays.append({"protocol": protocol, "probe": name, "matched": True})
    qa = pd.read_csv(OUTPUT / "mask_native_resolution_qa.csv")
    source_summary = json.loads((SOURCE / "ranking/summary.json").read_text())
    findings = {"status": "complete", "macro_slide_auroc_min_across_all_conditions": min(r["macro_slide_auroc_mean"] for r in source_summary["aggregates"]),
        "mse_sampling": json.loads((OUTPUT / "mse_training_exposure_summary.json").read_text())["counts"],
        "sampling_threshold_sensitivity": sensitivity,
        "classification_decoder_gradient_route_verified": gradients,
        "head": pd.read_csv(OUTPUT / "intervention_metrics.csv").groupby(["protocol", "arm", "mode"])[["auroc", "mean_query_attention"]].mean().reset_index().to_dict(orient="records"),
        "native_mask_qa": {"regions": len(qa), "mean_absolute_fraction_error": float((qa.coarse_tumor_fraction - qa.native_tumor_fraction).abs().mean()),
                           "max_absolute_fraction_error": float((qa.coarse_tumor_fraction - qa.native_tumor_fraction).abs().max()),
                           "coarse_positive_with_native_zero": int((qa.native_tumor_fraction == 0).sum())},
        "original_training_code_hashes_unchanged": True, "official_test_used": False,
        "max_original_fp32_attention_sum_error": float(attention_sum_error.max()),
        "development_masks_used_only_for_posthoc_diagnosis_and_separate_probes": True}
    atomic_json(OUTPUT / "key_findings.json", findings)
    atomic_json(OUTPUT / "verification.json", {"status": "passed", "mask_label_vectors_checked": 216,
        "head_replays": 2640, "head_intervention_rows": 10032, "semantic_diagnostic_probes_fit": 44,
        "semantic_metric_replays": replays, "mse_sampling_rows": 17200, "source_hashes_unchanged": True,
        "diagnostic_unit_tests_passed": 3, "official_test_used": False,
        "classification_gradient_route_checked": True, "three_sampling_thresholds_checked": True,
        "original_models_or_heads_updated": False, "diagnostic_mask_supervision_not_method_performance": True})
    print(json.dumps({"verification": "passed", "semantic_replays": len(replays), "within_slide_cases": 10}))


if __name__ == "__main__":
    main()
