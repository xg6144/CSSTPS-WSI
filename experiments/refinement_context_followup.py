"""Explicitly post-hoc comparisons of the coordinate-free contextual correction."""

import json

import numpy as np
import pandas as pd

from pmf.encoder import sha256_file
from .mechanism import SEEDS
from .refinement import OUTPUT
from .train import atomic_json


def main():
    assert json.loads((OUTPUT / "verification.json").read_text())["status"] == "passed"
    rng = np.random.default_rng(20261116)
    effects = []
    for protocol in ("scattered", "parent_blocked"):
        for control in ("local_continue", "local_residual"):
            for metric in ("mse", "zero_sibling_mse"):
                seed_deltas = []
                for seed in SEEDS:
                    candidate = pd.read_csv(OUTPUT / f"{protocol}_global_residual_no_coords_s{seed}/holdout_per_slide.csv").set_index("slide_id").sort_index()
                    reference = pd.read_csv(OUTPUT / f"{protocol}_{control}_s{seed}/holdout_per_slide.csv").set_index("slide_id").sort_index()
                    assert candidate.index.equals(reference.index) and len(candidate) == 44
                    seed_deltas.append((reference[metric] - candidate[metric]).to_numpy())
                seed_deltas = np.stack(seed_deltas)
                delta = seed_deltas.mean(0)
                boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(1)
                effects.append({"protocol": protocol, "candidate": "global_residual_no_coords", "control": control,
                                "metric": metric, "mean_difference": float(delta.mean()),
                                "slide_bootstrap_95_interval": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
                                "positive_seeds": int((seed_deltas.mean(1) > 0).sum()),
                                "per_seed_mean_difference": {str(seed): float(seed_deltas[i].mean()) for i, seed in enumerate(SEEDS)}})
    output = {"analysis": "post_hoc", "prespecified_in_frozen_plan": False,
              "reason": "Coordinate-free contextual residual had the lowest observed mean MSE under parent blocking; inspect both protocols against both local controls.",
              "estimand": "control minus candidate MSE; positive favors candidate",
              "source_sha256": sha256_file(__file__), "paired_effects": effects,
              "limitations": ["Same44 development slides informed design and this follow-up; hypothesis-generating only.",
                              "Slide-bootstrap conditions on three seeds; patient independence is unknown and multiplicity is not adjusted.",
                              "No new training, model selection, official test or pixel-mask evaluation."]}
    atomic_json(OUTPUT / "context_posthoc_comparisons.json", output)
    for effect in effects:
        if effect["metric"] == "mse":
            print(json.dumps(effect))


if __name__ == "__main__":
    main()
