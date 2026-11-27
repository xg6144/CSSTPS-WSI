"""Read-only head interventions and representation diagnostics after utility tests."""

import json
import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .mechanism import ROOT, SEEDS
from .train import atomic_json
from .utility import HEAD
from .utility_data import OUTPUT as SOURCE, PREDICTORS, PROTOCOLS, cache_directory, shared_index
from .utility_null_control_v2 import folder as null_folder


OUTPUT = ROOT / "runs/experiments/utility_diagnostics_v1"
ARMS = ("observed_only", "oracle_query") + PREDICTORS + ("mean_query",)


def encode_observations(model, low, observed):
    return [model.low_projection(low.float()) + model.source.weight[0],
            model.high_projection(observed.float()) + model.source.weight[1]]


def inspect_head(model, encoded, query):
    tokens = list(encoded)
    lengths = [x.shape[1] for x in tokens]
    if query is not None:
        tokens.append(model.high_projection(query.float()) + model.source.weight[2])
        lengths.append(query.shape[1])
    hidden = torch.cat(tokens, dim=1)
    score = model.attention_score(model.attention_tanh(hidden).tanh()
                                  * model.attention_sigmoid(hidden).sigmoid()).float()
    weights = score.softmax(1)
    logit = model.classifier((weights * hidden.float()).sum(1)).float().item()
    masses = [float(x.sum()) for x in weights.split(lengths, dim=1)]
    entropy = float(-(weights * weights.clamp_min(1e-30).log()).sum()) / math.log(hidden.shape[1])
    return {"logit": logit, "low_attention": masses[0], "observed_attention": masses[1],
            "query_attention": masses[2] if len(masses) == 3 else 0., "attention_entropy": entropy,
            "query_token_fraction": lengths[2] / sum(lengths) if len(lengths) == 3 else 0.}


@torch.no_grad()
def main():
    torch.set_num_threads(8)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assert not (OUTPUT / "head_interventions.csv").exists()
    assert json.loads((SOURCE / "final_validation.json").read_text())["status"] == "passed"
    plan = json.loads((SOURCE / "plan.json").read_text())
    for path, expected in plan["source_sha256"].items():
        assert sha256_file(ROOT / path) == expected
    index = shared_index()
    results, feature_rows, training, replay_count = [], [], [], 0
    for protocol in PROTOCOLS:
        common = {}
        for row in index["protocols"][protocol]["holdout"]:
            payload = torch.load(row["bundle"], map_location="cpu", weights_only=True)
            common[row["slide_id"]] = {"metadata": row, "low": payload["batch"]["low"].half(),
                                        "observed": payload["batch"]["observed"].half(),
                                        "teacher": payload["oracle_query"].half()}
        for seed in SEEDS:
            predicted = {}
            for arm in PREDICTORS:
                payload = torch.load(cache_directory(protocol, arm, seed) / "predictions.pt", map_location="cpu", weights_only=True)
                predicted[arm] = {sid: payload["predictions"][sid][None] for sid in common}
                for sid, values in predicted[arm].items():
                    truth = common[sid]["teacher"].float()[0]
                    p = values.float()[0]
                    target_variance = truth.var(0, unbiased=False).mean()
                    feature_rows.append({"protocol": protocol, "arm": arm, "seed": seed, "slide_id": sid,
                        "lesion_class": common[sid]["metadata"]["lesion_class"],
                        "mse": float((p - truth).square().mean()),
                        "query_variance_ratio": float(p.var(0, unbiased=False).mean() / target_variance),
                        "mean_error_mse": float((p.mean(0) - truth.mean(0)).square().mean()),
                        "target_query_variance": float(target_variance),
                        "prediction_query_variance": float(p.var(0, unbiased=False).mean()),
                        "prediction_norm_ratio": float(p.square().mean().sqrt() / truth.square().mean().sqrt())})
            for arm in ARMS:
                folder = null_folder(protocol, seed) if arm == "mean_query" else SOURCE / f"{protocol}_{arm}_s{seed}"
                checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
                model = UtilityAttentionClassifier(**HEAD).eval()
                model.load_state_dict(checkpoint["model"], strict=True)
                original = pd.read_csv(SOURCE / "ranking" / f"{protocol}_{arm}_s{seed}.csv").set_index("slide_id")
                source_result = json.loads((folder / "results.json").read_text())
                history = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
                training.append({"protocol": protocol, "arm": arm, "seed": seed,
                    "fit_auroc": source_result["fit"]["auroc"], "fit_bce": source_result["fit"]["bce"],
                    "holdout_bce": source_result["holdout"]["bce"],
                    "holdout_auroc": source_result["holdout"]["auroc"],
                    "first_fit_bce_below_0p01": next((r["epoch"] for r in history if r["fit_weighted_bce"] < .01), None),
                    "final_fit_weighted_bce": history[-1]["fit_weighted_bce"]})
                for sid, row in common.items():
                    teacher = row["teacher"]
                    own = (None if arm == "observed_only" else teacher if arm == "oracle_query"
                           else torch.zeros_like(teacher) if arm == "mean_query" else predicted[arm][sid])
                    modes = {"own": own}
                    if arm in PREDICTORS:
                        modes.update(drop=None, mean=torch.zeros_like(teacher), actual=teacher)
                    elif arm == "oracle_query":
                        modes.update({"replace_with_" + a: predicted[a][sid] for a in PREDICTORS})
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        encoded = encode_observations(model, row["low"], row["observed"])
                        for mode, query in modes.items():
                            values = inspect_head(model, encoded, query)
                            if mode == "own":
                                assert abs(values["logit"] - original.loc[sid, "logit"]) < 1e-6
                                replay_count += 1
                            results.append({"protocol": protocol, "arm": arm, "seed": seed,
                                "slide_id": sid, "label": row["metadata"]["label"],
                                "lesion_class": row["metadata"]["lesion_class"], "mode": mode, **values})
            print(json.dumps({"protocol": protocol, "seed": seed, "head_replays_so_far": replay_count}), flush=True)
    frame = pd.DataFrame(results)
    frame.to_csv(OUTPUT / "head_interventions.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(OUTPUT / "feature_distribution.csv", index=False)
    pd.DataFrame(training).to_csv(OUTPUT / "training_gap.csv", index=False)
    metrics = []
    for (protocol, arm, seed, mode), group in frame.groupby(["protocol", "arm", "seed", "mode"], sort=False):
        selected = (group.label == 0) | (group.lesion_class == "micro")
        metrics.append({"protocol": protocol, "arm": arm, "seed": seed, "mode": mode,
            "auroc": float(roc_auc_score(group.label, group.logit)),
            "auprc": float(average_precision_score(group.label, group.logit)),
            "micro_slide_auroc": float(roc_auc_score(group.loc[selected, "label"], group.loc[selected, "logit"])),
            "mean_query_attention": float(group.query_attention.mean()),
            "mean_query_token_fraction": float(group.query_token_fraction.mean()),
            "mean_attention_entropy": float(group.attention_entropy.mean())})
    pd.DataFrame(metrics).to_csv(OUTPUT / "intervention_metrics.csv", index=False)
    atomic_json(OUTPUT / "head_diagnostics.json", {"status": "complete", "original_head_replays": replay_count,
        "intervention_predictions": len(frame), "pixel_masks_used": False, "official_test_used": False,
        "source_sha256": sha256_file(__file__), "original_training_sources_unchanged": True,
        "caveats": ["All interventions reuse a fixed trained head and may be out of distribution; not biological causal effects or validated new models.",
                    "Variance shrinkage is compatible with a conditional mean under uncertainty and alone is not representation collapse.",
                    "Same44 development slides informed prior design; results are exploratory."]})


if __name__ == "__main__":
    main()
