"""Check AUROC/AP ranking before sigmoid rounding without changing trained heads."""

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .mechanism import SEEDS
from .refinement import tensor_hash
from .train import atomic_json
from .utility import HEAD, PAIRS
from .utility_data import ARMS, OUTPUT, PROTOCOLS, load_classifier_rows
from .utility_metrics import bootstrap_seedmean_auc, classification_metrics
from .utility_null_control_v2 import DIRECTORY as NULL_DIRECTORY, folder as null_folder, null_rows


def metrics_from_logits(frame):
    result = classification_metrics(frame)
    result["auroc"] = float(roc_auc_score(frame.label, frame.logit))
    result["auprc"] = float(average_precision_score(frame.label, frame.logit))
    for lesion in ("micro", "macro"):
        selected = (frame.label == 0) | (frame.lesion_class == lesion)
        subset = frame.loc[selected]
        result[lesion + "_slide_auroc"] = float(roc_auc_score(subset.label, subset.logit)) if subset.label.nunique() == 2 else None
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    assert json.loads((OUTPUT / "verification.json").read_text())["status"] == "passed"
    has_null = (NULL_DIRECTORY / "plan.json").exists()
    if has_null:
        while True:
            state = json.loads((NULL_DIRECTORY / "status.json").read_text())
            if state["phase"] == "complete":
                break
            if state["phase"] == "complete_with_failures":
                raise ValueError("Auxiliary null control failed")
            time.sleep(10)
    arms = ARMS + (("mean_query",) if has_null else ())
    out = OUTPUT / "ranking"
    out.mkdir(exist_ok=True)
    records, frames, differences = [], {}, []
    for protocol in PROTOCOLS:
        for arm in arms:
            for seed in SEEDS:
                folder = null_folder(protocol, seed) if arm == "mean_query" else OUTPUT / f"{protocol}_{arm}_s{seed}"
                checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
                model = UtilityAttentionClassifier(**HEAD)
                model.load_state_dict(checkpoint["model"], strict=True)
                model.eval()
                before = tensor_hash(model)
                if arm == "mean_query":
                    spec = json.loads((folder / "experiment.json").read_text())
                    null_plan = json.loads((NULL_DIRECTORY / "plan.json").read_text())
                    assert checkpoint["specification"] == spec
                    assert before != spec["head_initial_sha256"]
                    assert spec["source_sha256"] == null_plan["source_sha256"]
                    assert sha256_file(OUTPUT.parents[2] / "experiments/utility_null_control_v2.py") == null_plan["source_sha256"]
                    assert spec["head_initial_sha256"] == json.loads((OUTPUT / f"{protocol}_observed_only_s{seed}/experiment.json").read_text())["head_initial_sha256"]
                    records_check = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
                    assert [r["epoch"] for r in records_check] == list(range(1, 51))
                    assert all(r["holdout_evaluated"] is False and np.isfinite(r["fit_weighted_bce"]) for r in records_check)
                    assert records_check[-1]["optimizer_steps"] == 2150
                    assert (folder / "final.pt").stat().st_mtime <= (folder / "holdout_predictions.csv").stat().st_mtime
                    rows = null_rows(protocol, seed, "holdout")
                    assert all(not r["inputs"][2].any() for r in rows)
                else:
                    rows, _ = load_classifier_rows(protocol, arm, seed, "holdout")
                logits = []
                for row in rows:
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        logits.append(float(model(*row["inputs"]).float().item()))
                assert tensor_hash(model) == before
                frame = pd.read_csv(folder / "holdout_predictions.csv").set_index("slide_id")
                order = [row["slide_id"] for row in rows]
                frame = frame.loc[order].copy()
                z = np.asarray(logits, dtype=np.float64)
                # Match the original one-slide scalar kernel; CPU vector sigmoid can
                # differ by one FP32 ULP even with identical replayed logits.
                original_probability = np.asarray([
                    torch.tensor([value], dtype=torch.float32).sigmoid().item()
                    for value in logits], dtype=np.float32)
                np.testing.assert_allclose(original_probability, frame.probability, atol=1e-8, rtol=1e-7)
                frame["saved_probability_f32"] = frame.probability
                frame["logit"] = z
                frame["probability"] = np.exp(-np.logaddexp(0., -z))
                frame = frame.reset_index()
                metric = metrics_from_logits(frame)
                source = json.loads((folder / "results.json").read_text())
                delta = {"protocol": protocol, "arm": arm, "seed": seed,
                         "auroc_raw_minus_saved": metric["auroc"] - source["holdout"]["auroc"],
                         "auprc_raw_minus_saved": metric["auprc"] - source["holdout"]["auprc"],
                         "saturated_f32_predictions": int(((original_probability == 1) | (original_probability == 0)).sum())}
                differences.append(delta)
                records.append({"protocol": protocol, "arm": arm, "seed": seed, **metric,
                                "fit_auroc": source["fit"]["auroc"], "head_training_seconds": source["training_seconds"],
                                "actual_high_tiles_holdout": source["actual_high_tiles_holdout"]})
                frames[(protocol, arm, seed)] = frame.set_index("slide_id").sort_index()
                frame.to_csv(out / f"{protocol}_{arm}_s{seed}.csv", index=False)
    pd.DataFrame(records).to_csv(out / "per_seed_results.csv", index=False)
    aggregates = []
    for (protocol, arm), group in pd.DataFrame(records).groupby(["protocol", "arm"], sort=False):
        row = {"protocol": protocol, "arm": arm, "seeds": len(group)}
        for name in ("auroc", "auprc", "micro_slide_auroc", "macro_slide_auroc", "macro_f1_at_0p5", "bce", "fit_auroc", "head_training_seconds"):
            row[name + "_mean"] = float(group[name].mean())
            row[name + "_sd"] = float(group[name].std(ddof=1))
        aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(out / "summary.csv", index=False)
    rng, effects, null_effects = np.random.default_rng(20261117), [], []
    for protocol in PROTOCOLS:
        reference = frames[(protocol, "observed_only", SEEDS[0])]
        y = reference.label.to_numpy()
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        pi = rng.integers(0, len(positive), size=(10000, len(positive)))
        ni = rng.integers(0, len(negative), size=(10000, len(negative)))
        estimates, bootstrap = {}, {}
        for arm in arms:
            scores = []
            for seed in SEEDS:
                frame = frames[(protocol, arm, seed)]
                assert frame.index.equals(reference.index) and np.array_equal(frame.label, y)
                scores.append(frame.logit.to_numpy())
            estimates[arm] = np.array([roc_auc_score(y, score) for score in scores])
            bootstrap[arm] = bootstrap_seedmean_auc(np.stack(scores), positive, negative, pi, ni)
        comparisons = PAIRS + (tuple((a, "mean_query") for a in arms if a not in ("mean_query", "oracle_query", "observed_only")) if has_null else ())
        for candidate, control in comparisons:
            delta = estimates[candidate] - estimates[control]
            b = bootstrap[candidate] - bootstrap[control]
            target = null_effects if control == "mean_query" else effects
            target.append({"protocol": protocol, "candidate": candidate, "control": control, "metric": "slide_auroc",
                            "mean_difference": float(delta.mean()),
                            "stratified_slide_bootstrap_95_interval": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
                            "positive_seeds": int((delta > 0).sum()),
                            "per_seed_mean_difference": {str(seed): float(delta[i]) for i, seed in enumerate(SEEDS)}})
    original = json.loads((OUTPUT / "summary.json").read_text())
    verification = {"status": "passed", "unchanged_head_replays": len(records), "replayed_slide_predictions": len(records) * 44,
                    "primary_heads": 54, "auxiliary_posthoc_null_heads": 6 if has_null else 0,
                    "auxiliary_null_training_and_initialization_verified": has_null,
                    "checked_auxiliary_training_epochs": 300 if has_null else 0,
                    "changed_auroc_runs": sum(abs(r["auroc_raw_minus_saved"]) > 1e-12 for r in differences),
                    "max_absolute_auroc_change": max(abs(r["auroc_raw_minus_saved"]) for r in differences),
                    "max_absolute_auprc_change": max(abs(r["auprc_raw_minus_saved"]) for r in differences),
                    "original_probability_replays_match": True, "ranking_uses_raw_logits": True,
                    "same_prespecified_model_pairs": True, "model_selection_or_retraining": False,
                    "reason": "Numerical precision check after noticing saved FP32 sigmoid probabilities equal1. Original outputs retained.",
                    "differences": differences, "source_sha256": sha256_file(__file__)}
    atomic_json(out / "verification.json", verification)
    atomic_json(out / "summary.json", {**original, "aggregates": aggregates, "paired_effects": effects,
                                       "auxiliary_null_heads": 6 if has_null else 0,
                                       "posthoc_null_effects": null_effects,
                                       "ranking_score": "raw logit before sigmoid rounding",
                                       "numerical_check": {k: v for k, v in verification.items() if k != "differences"},
                                       "original_summary_sha256": sha256_file(OUTPUT / "summary.json")})
    print(json.dumps({k: v for k, v in verification.items() if k != "differences"}))


if __name__ == "__main__":
    main()
