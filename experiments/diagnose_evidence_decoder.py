"""Summarize task-aware decoders; masks are used only in separate diagnostics."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from .diagnose_utility import OUTPUT as DIAGNOSTICS
from .diagnostic_semantics import evaluate_scores, fit_probe, prepare_role
from .evidence_data import OUTPUT, PROTOCOL, SEEDS, load_rows
from .evidence_decoder import ALL_ARMS, folder
from .train import atomic_json
from .utility_data import shared_index
from .utility_metrics import bootstrap_seedmean_auc


def decision(features, probe):
    return {sid: ((values - probe["mean"]) / probe["scale"]) @ probe["coef"][0] + probe["intercept"][0]
            for sid, values in features.items()}


def main():
    status = json.loads((OUTPUT / "status.json").read_text())
    assert status["phase"] == "complete" and status["complete_runs"] == 15 and not status["failed_runs"]
    destination = OUTPUT / "diagnostics"
    assert not destination.exists()
    destination.mkdir()
    probe_dir = destination / "refit_probes"
    probe_dir.mkdir()
    records, frames = [], {}
    for arm in ALL_ARMS:
        for seed in SEEDS:
            path = folder(arm, seed)
            result = json.loads((path / "results.json").read_text())
            frames[arm, seed] = pd.read_csv(path / "holdout_predictions.csv").set_index("slide_id").sort_index()
            records.append({"arm": arm, "seed": seed, **result["classification"]["holdout"],
                            **{k: result["holdout_feature_metrics"][k] for k in ("feature_mse", "weak_teacher_kl", "weak_teacher_rank_kl")},
                            "decoder_seconds": result["decoder_seconds"],
                            "head_seconds": result["classification"]["training_seconds"]})
    records = pd.DataFrame(records)
    records.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    numeric = [x for x in records.select_dtypes("number").columns if x != "seed"]
    summary = []
    for arm, group in records.groupby("arm", sort=False):
        summary.append({"arm": arm, **{k + suffix: float(getattr(group[k], op)()) for k in numeric
                        for suffix, op in (("_mean", "mean"), ("_sd", "std"))}})
    pd.DataFrame(summary).to_csv(OUTPUT / "summary.csv", index=False)
    reference = frames["frozen", SEEDS[0]]
    pos, neg = np.flatnonzero(reference.label == 1), np.flatnonzero(reference.label == 0)
    rng = np.random.default_rng(20261117)
    pi, ni = rng.integers(0, len(pos), (10000, len(pos))), rng.integers(0, len(neg), (10000, len(neg)))
    samples = {arm: bootstrap_seedmean_auc(np.stack([frames[arm, s].logit.to_numpy() for s in SEEDS]), pos, neg, pi, ni)
               for arm in ALL_ARMS}
    effects = []
    for candidate, control in (("evidence", "normal"), ("evidence", "mse"), ("evidence_rank", "mse"),
                                ("evidence_rank", "normal"), ("evidence_rank", "evidence"), ("mse", "frozen")):
        low, high = np.quantile(samples[candidate] - samples[control], [.025, .975])
        point = records[records.arm == candidate].auroc.mean() - records[records.arm == control].auroc.mean()
        effects.append({"candidate": candidate, "control": control, "mean_auc_difference": float(point),
                        "ci95": [float(low), float(high)]})
    atomic_json(OUTPUT / "paired_effects.json", {"effects": effects, "resamples": 10000,
        "unit": "paired44 development WSI, fixed3 training/head seeds mean; no multiplicity correction",
        "independent_confirmation": False})

    index = shared_index()
    fit = prepare_role(index, PROTOCOL, "fit")
    holdout = prepare_role(index, PROTOCOL, "holdout")
    probe = dict(np.load(DIAGNOSTICS / "diagnostic_probes" / (PROTOCOL + "_teacher.npz")))
    metrics, within = [], []
    actual = {sid: row["actual"] for sid, row in holdout.items()}
    actual_metric, actual_within = evaluate_scores(holdout, decision(actual, probe))
    metrics.append({"arm": "actual_feature_reference", "seed": -1, "readout": "mask_teacher", **actual_metric})
    within.extend({"arm": "actual_feature_reference", "seed": -1, "readout": "mask_teacher", **r} for r in actual_within)
    weak_actual = {r["slide_id"]: r["teacher_logits"].reshape(-1).numpy() for r in load_rows("holdout")}
    weak_metric, weak_within = evaluate_scores(holdout, weak_actual)
    metrics.append({"arm": "actual_feature_weak_teacher", "seed": -1, "readout": "slide_label_teacher", **weak_metric})
    within.extend({"arm": "actual_feature_weak_teacher", "seed": -1, "readout": "slide_label_teacher", **r} for r in weak_within)
    with threadpool_limits(limits=4):
        for arm in ALL_ARMS:
            for seed in SEEDS:
                values = torch.load(folder(arm, seed) / "predictions.pt", weights_only=True, map_location="cpu")["predictions"]
                fit_features = {sid: values[sid].float().numpy() for sid in fit}
                hold_features = {sid: values[sid].float().numpy() for sid in holdout}
                shared = decision(hold_features, probe)
                scaler, classifier, meta = fit_probe(fit, fit_features)
                refit = {sid: classifier.decision_function(scaler.transform(x)) for sid, x in hold_features.items()}
                np.savez(probe_dir / f"{arm}_s{seed}.npz", mean=scaler.mean_, scale=scaler.scale_,
                         coef=classifier.coef_, intercept=classifier.intercept_)
                for readout, scores in (("shared_mask_teacher", shared), ("refit_mask_probe", refit)):
                    result, cases = evaluate_scores(holdout, scores)
                    metrics.append({"arm": arm, "seed": seed, "readout": readout, **result,
                                    **(meta if readout == "refit_mask_probe" else {})})
                    within.extend({"arm": arm, "seed": seed, "readout": readout, **r} for r in cases)
    pd.DataFrame(metrics).to_csv(destination / "semantic_metrics.csv", index=False)
    pd.DataFrame(within).to_csv(destination / "within_positive_slide.csv", index=False)
    atomic_json(destination / "protocol.json", {"status": "complete", "classification_and_decoder_training_mask_budget": 0.,
        "diagnostic_probe_fit_masks_used": True, "refit_probes": 15,
        "probe_results_are_not_zero_mask_segmentation_method_performance": True,
        "eligible_within_positive_holdout_slides": actual_metric["within_positive_slides"],
        "actual_weak_teacher_within_auroc": weak_metric["within_positive_slide_auroc_mean"],
        "teacher_assesses_actual_high_features_diagnostic_only_on_holdout": True,
        "official_test_used": False, "independent_confirmation": False})
    print(pd.DataFrame(summary)[["arm", "auroc_mean", "feature_mse_mean", "weak_teacher_kl_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
