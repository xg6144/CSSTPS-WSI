"""Mask-supervised diagnostic probes, separate from the zero-mask PMF models."""

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from pmf.encoder import sha256_file
from .diagnose_utility import OUTPUT
from .mechanism import SEEDS
from .train import atomic_json
from .utility_data import PREDICTORS, PROTOCOLS, cache_directory, shared_index


def prepare_role(index, protocol, role):
    rows = {}
    for row in index["protocols"][protocol][role]:
        data = torch.load(row["bundle"], map_location="cpu", weights_only=True)
        query = data["query_indices"].numpy()
        with np.load(OUTPUT / "mask_labels" / (row["slide_id"] + ".npz")) as labels:
            y = labels["diagnostic_label"][query].copy()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256((protocol + row["slide_id"] + role).encode()).digest()[:8], "little"))
        sampled = []
        for label in (0, 1):
            eligible = np.flatnonzero(y == label)
            sampled.extend(rng.choice(eligible, size=min(32, len(eligible)), replace=False).tolist())
        rows[row["slide_id"]] = {"actual": data["oracle_query"][0].half().float().numpy(),
                                  "label": y, "sample": np.asarray(sorted(sampled), dtype=int), "metadata": row}
    return rows


def fit_probe(rows, features):
    blocks, labels, groups = [], [], []
    for sid, row in rows.items():
        selected = row["sample"]
        if len(selected):
            blocks.append(features[sid][selected])
            labels.append(row["label"][selected])
            groups.extend([sid] * len(selected))
    x, y, groups = np.concatenate(blocks), np.concatenate(labels), np.asarray(groups)
    weight = np.zeros(len(y), dtype=float)
    for label in (0, 1):
        slides = np.unique(groups[y == label])
        for sid in slides:
            selected = (groups == sid) & (y == label)
            weight[selected] = len(y) / (2 * len(slides) * selected.sum())
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=.1, solver="lbfgs", max_iter=1000, tol=1e-5)
    model.fit(scaler.transform(x), y, sample_weight=weight)
    return scaler, model, {"samples": len(y), "positive_samples": int(y.sum()),
                           "slides": len(np.unique(groups)), "iterations": int(model.n_iter_[0]),
                           "fit_auroc": float(roc_auc_score(y, model.decision_function(scaler.transform(x)), sample_weight=weight))}


def scores(probe, features):
    scaler, model = probe
    return {sid: model.decision_function(scaler.transform(value)) for sid, value in features.items()}


def evaluate_scores(rows, prediction):
    y, values, weight, strata, within = [], [], [], [], []
    for sid, row in rows.items():
        selected = row["label"] >= 0
        if not selected.any():
            continue
        target = row["label"][selected]
        score = prediction[sid][selected]
        y.extend(target.tolist())
        values.extend(score.tolist())
        weight.extend([1. / selected.sum()] * selected.sum())
        strata.extend([row["metadata"]["lesion_class"]] * selected.sum())
        if len(np.unique(target)) == 2:
            within.append({"slide_id": sid, "lesion_class": row["metadata"]["lesion_class"],
                           "auroc": float(roc_auc_score(target, score)),
                           "positive_queries": int(target.sum()), "negative_queries": int((target == 0).sum()),
                           "positive_recall_at_zero": float((score[target == 1] >= 0).mean())})
    y, values, weight, strata = np.asarray(y), np.asarray(values), np.asarray(weight), np.asarray(strata)
    result = {"slide_balanced_patch_auroc": float(roc_auc_score(y, values, sample_weight=weight)),
              "positive_queries": int(y.sum()), "negative_queries": int((y == 0).sum()),
              "within_positive_slide_auroc_mean": float(np.mean([r["auroc"] for r in within])) if within else None,
              "within_positive_slides": len(within),
              "positive_recall_at_zero": float(np.average(values[y == 1] >= 0, weights=weight[y == 1])),
              "normal_query_fpr_at_zero": float(np.average(values[y == 0] >= 0, weights=weight[y == 0]))}
    for kind in ("micro", "macro"):
        selected = (y == 0) | ((y == 1) & (strata == kind))
        result[kind + "_patch_auroc"] = float(roc_auc_score(y[selected], values[selected], sample_weight=weight[selected])) if len(np.unique(y[selected])) == 2 else None
        subset = [r["auroc"] for r in within if r["lesion_class"] == kind]
        result[kind + "_within_slide_auroc"] = float(np.mean(subset)) if subset else None
    return result, within


def main():
    torch.set_num_threads(8)
    assert json.loads((OUTPUT / "mask_protocol.json").read_text())["status"] == "complete"
    assert not (OUTPUT / "semantic_probe_results.csv").exists()
    index = shared_index()
    models_dir = OUTPUT / "diagnostic_probes"
    models_dir.mkdir(exist_ok=True)
    results, within_rows, mse_rows, sample_rows = [], [], [], []
    with threadpool_limits(limits=8):
        for protocol in PROTOCOLS:
            fit = prepare_role(index, protocol, "fit")
            holdout = prepare_role(index, protocol, "holdout")
            teacher_fit = {sid: row["actual"] for sid, row in fit.items()}
            teacher_holdout = {sid: row["actual"] for sid, row in holdout.items()}
            scaler, model, metadata = fit_probe(fit, teacher_fit)
            teacher_probe = (scaler, model)
            teacher_score = scores(teacher_probe, teacher_holdout)
            teacher_metrics, within = evaluate_scores(holdout, teacher_score)
            results.append({"protocol": protocol, "arm": "actual_teacher", "seed": -1, "probe": "teacher", **teacher_metrics, **metadata})
            within_rows.extend({"protocol": protocol, "arm": "actual_teacher", "seed": -1, "probe": "teacher", **r} for r in within)
            np.savez(models_dir / (protocol + "_teacher.npz"), coef=model.coef_, intercept=model.intercept_, mean=scaler.mean_, scale=scaler.scale_)
            sample_rows.extend({"protocol": protocol, "slide_id": sid, "sampled_queries": len(r["sample"]),
                                "positive": int((r["label"][r["sample"]] == 1).sum()),
                                "negative": int((r["label"][r["sample"]] == 0).sum())} for sid, r in fit.items())
            for arm in PREDICTORS:
                for seed in SEEDS:
                    payload = torch.load(cache_directory(protocol, arm, seed) / "predictions.pt", map_location="cpu", weights_only=True)
                    predicted = {sid: value.float().numpy() for sid, value in payload["predictions"].items() if sid in fit or sid in holdout}
                    p_fit = {sid: predicted[sid] for sid in fit}
                    p_hold = {sid: predicted[sid] for sid in holdout}
                    p_scaler, p_model, fit_metadata = fit_probe(fit, p_fit)
                    np.savez(models_dir / f"{protocol}_{arm}_s{seed}.npz", coef=p_model.coef_, intercept=p_model.intercept_, mean=p_scaler.mean_, scale=p_scaler.scale_)
                    for kind, probe in (("shared_teacher", teacher_probe), ("refitted_to_prediction", (p_scaler, p_model))):
                        predicted_score = scores(probe, p_hold)
                        metric, within = evaluate_scores(holdout, predicted_score)
                        probe_metadata = metadata if kind == "shared_teacher" else fit_metadata
                        results.append({"protocol": protocol, "arm": arm, "seed": seed, "probe": kind, **metric, **probe_metadata})
                        within_rows.extend({"protocol": protocol, "arm": arm, "seed": seed, "probe": kind, **r} for r in within)
                    for sid, row in holdout.items():
                        error = ((p_hold[sid] - row["actual"]) ** 2).mean(1)
                        for label, name in ((1, "known_tumor"), (0, "conservative_normal"), (-1, "unknown_excluded_from_probe")):
                            selected = row["label"] == label
                            if selected.any():
                                mse_rows.append({"protocol": protocol, "arm": arm, "seed": seed, "slide_id": sid,
                                                 "lesion_class": row["metadata"]["lesion_class"], "region": name,
                                                 "queries": int(selected.sum()), "mse": float(error[selected].mean())})
                    print(json.dumps({"protocol": protocol, "arm": arm, "seed": seed,
                                      "refit_iterations": fit_metadata["iterations"]}), flush=True)
    pd.DataFrame(results).to_csv(OUTPUT / "semantic_probe_results.csv", index=False)
    pd.DataFrame(within_rows).to_csv(OUTPUT / "semantic_within_slide.csv", index=False)
    pd.DataFrame(mse_rows).to_csv(OUTPUT / "mse_by_tumor_label.csv", index=False)
    pd.DataFrame(sample_rows).to_csv(OUTPUT / "semantic_fit_samples.csv", index=False)
    atomic_json(OUTPUT / "semantic_probe_protocol.json", {"status": "complete", "source_sha256": sha256_file(__file__),
        "supervision": "development fit-partition masks, only for separate diagnostic linear probes",
        "original_pmf_weights_updated": False, "original_classification_heads_updated": False,
        "official_test_used": False, "holdout_used_to_tune_probe": False,
        "probe": "fit-only StandardScaler + LogisticRegression C0.1, per-class per-slide balanced weights, up to32 queries per label per slide",
        "shared_teacher_probe": "fit on actual teacher query features then evaluated on predicted query features",
        "refitted_probe": "same fit query labels and sampling, re-fit on each frozen predicted representation to test readout/domain mismatch",
        "negative_policy": "normal slides, or zero-tumor >=90percent normal-mask tissue on exhaustive positive slides; all other regions excluded",
        "threshold": "fixed logit0; not selected on the44 development holdout slides",
        "caveats": ["Diagnostic probes use masks and must not be reported as zero-annotation method performance.",
                    "Cross-representation teacher probing can be out of distribution; compare representation-specific probes as well.",
                    "Linear probe failure does not prove absence of all possible nonlinear tumor information.",
                    "Mask fractions are coarse; report native-resolution QA and within-positive-slide metrics to reduce slide-label shortcuts."]})


if __name__ == "__main__":
    main()
