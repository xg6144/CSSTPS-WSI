"""Separate fit-moment alignment from re-fitting a tumor probe's decision weights."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from pmf.encoder import sha256_file
from .diagnose_utility import OUTPUT
from .diagnostic_semantics import evaluate_scores, prepare_role
from .mechanism import SEEDS
from .train import atomic_json
from .utility_data import PREDICTORS, PROTOCOLS, cache_directory, shared_index


def linear_score(features, moments, decision):
    scaled = features.astype(np.float32, copy=True)
    scaled -= moments["mean"]
    scaled /= moments["scale"]
    return (scaled @ decision["coef"].T + decision["intercept"])[:, 0]


def main():
    assert json.loads((OUTPUT / "semantic_probe_protocol.json").read_text())["status"] == "complete"
    assert not (OUTPUT / "moment_alignment_results.csv").exists()
    results, within = [], []
    index = shared_index()
    with threadpool_limits(limits=8):
        for protocol in PROTOCOLS:
            holdout = prepare_role(index, protocol, "holdout")
            with np.load(OUTPUT / "diagnostic_probes" / (protocol + "_teacher.npz")) as stored:
                teacher = {name: stored[name].copy() for name in stored.files}
            for arm in PREDICTORS:
                for seed in SEEDS:
                    payload = torch.load(cache_directory(protocol, arm, seed) / "predictions.pt", map_location="cpu", weights_only=True)
                    with np.load(OUTPUT / "diagnostic_probes" / f"{protocol}_{arm}_s{seed}.npz") as stored:
                        prediction = {name: stored[name].copy() for name in stored.files}
                    scores = {sid: linear_score(payload["predictions"][sid].float().numpy(), prediction, teacher) for sid in holdout}
                    metrics, cases = evaluate_scores(holdout, scores)
                    results.append({"protocol": protocol, "arm": arm, "seed": seed, "probe": "predicted_fit_moments_teacher_decision", **metrics})
                    within.extend({"protocol": protocol, "arm": arm, "seed": seed, "probe": "predicted_fit_moments_teacher_decision", **row} for row in cases)
    pd.DataFrame(results).to_csv(OUTPUT / "moment_alignment_results.csv", index=False)
    pd.DataFrame(within).to_csv(OUTPUT / "moment_alignment_within.csv", index=False)
    atomic_json(OUTPUT / "moment_alignment_protocol.json", {"status": "complete", "new_training": False,
        "fit_only_moments": True, "teacher_decision_weights_unchanged": True,
        "source_sha256": sha256_file(__file__), "official_test_used": False,
        "caveat": "Moments come from the same mask-labelled diagnostic fit samples; this is an auxiliary diagnosis, not a validated zero-mask WSI method."})


if __name__ == "__main__":
    main()
