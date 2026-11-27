"""Equal-cost classification and annotation-based discovery in candidate queries."""

import json

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.query_acquisition import METHODS, acquisition_order
from .acquisition import folder
from .acquisition_data import EXTRA_TILES, OUTPUT, POLICIES, slide_seed
from .diagnose_utility import OUTPUT as DIAGNOSTICS
from .evidence_data import PROTOCOL, SEEDS
from .mechanism import OBSERVATION_SEED, SPLITS
from .mechanism_data import select
from .train import atomic_json
from .utility_data import shared_index
from .utility_metrics import bootstrap_seedmean_auc


def main():
    status = json.loads((OUTPUT / "status.json").read_text())
    assert status["phase"] == "complete" and status["complete_runs"] == 18 and not status["failed_runs"]
    assert not (OUTPUT / "summary.csv").exists()
    plan = json.loads((OUTPUT / "plan.json").read_text())
    results, frames = [], {}
    for policy in POLICIES:
        for seed in SEEDS:
            path = folder(policy, seed)
            result = json.loads((path / "results.json").read_text())
            frames[policy, seed] = pd.read_csv(path / "holdout_predictions.csv").set_index("slide_id").sort_index()
            results.append({"policy": policy, "head_seed": seed, **result["holdout"],
                            "actual_high_fraction_mean": result["actual_high_fraction_mean"],
                            "actual_high_fraction_min": result["actual_high_fraction_min"],
                            "actual_high_fraction_max": result["actual_high_fraction_max"],
                            "training_seconds": result["training_seconds"]})
    results = pd.DataFrame(results)
    results.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    summary = []
    for policy, group in results.groupby("policy", sort=False):
        row = {"policy": policy}
        for key in ("auroc", "auprc", "bce", "micro_slide_auroc", "macro_slide_auroc", "actual_high_fraction_mean"):
            row[key + "_mean"], row[key + "_sd"] = float(group[key].mean()), float(group[key].std())
        summary.append(row)
    pd.DataFrame(summary).to_csv(OUTPUT / "summary.csv", index=False)
    reference = frames["none", SEEDS[0]]
    pos, neg = np.flatnonzero(reference.label == 1), np.flatnonzero(reference.label == 0)
    rng = np.random.default_rng(20261117)
    pi, ni = rng.integers(0, len(pos), (10000, len(pos))), rng.integers(0, len(neg), (10000, len(neg)))
    samples = {policy: bootstrap_seedmean_auc(np.stack([frames[policy, s].logit.to_numpy() for s in SEEDS]), pos, neg, pi, ni)
               for policy in POLICIES}
    effects = []
    for candidate, control in (("risk", "random"), ("risk", "uniform"), ("mixture", "random"),
                                ("mixture", "uniform"), ("mixture", "risk"), ("uncertainty", "random"),
                                ("risk", "none"), ("mixture", "none")):
        difference = results[results.policy == candidate].auroc.mean() - results[results.policy == control].auroc.mean()
        low, high = np.quantile(samples[candidate] - samples[control], [.025, .975])
        effects.append({"candidate": candidate, "control": control, "mean_auc_difference": float(difference),
                        "ci95": [float(low), float(high)], "equal_actual_patch_budget": control != "none"})
    atomic_json(OUTPUT / "paired_effects.json", {"effects": effects, "resamples": 10000,
        "unit": "44paired development WSI, averaged3 fixed heads, no multiplicity correction",
        "independent_confirmation": False})

    cached = torch.load(OUTPUT / "cache.pt", weights_only=True, map_location="cpu")
    manifest = pd.read_csv(SPLITS / "holdout.csv").set_index("slide_id")
    rows = shared_index()["protocols"][PROTOCOL]["holdout"]
    discovery, fixed = [], []
    for row in rows:
        sid = row["slide_id"]
        with h5py.File(manifest.loc[sid, "feature_path"], "r") as features:
            parents = torch.from_numpy(features["parent_indices"][:])
        observed, query, _, audit = select({"slide_id": sid, "parent_indices": parents}, PROTOCOL,
            OBSERVATION_SEED, 0, "mechanism_holdout")
        assert audit == row["audit"]
        payload = torch.load(row["bundle"], weights_only=True, map_location="cpu")
        np.testing.assert_array_equal(payload["query_indices"].numpy(), query)
        with np.load(DIAGNOSTICS / "mask_labels" / (sid + ".npz")) as mask:
            tumor = mask["tumor_fraction"] >= .1
        initial, candidate = tumor[observed], tumor[query]
        score = cached["scores"][sid]
        for policy_seed in plan["dose_curve_policy_seeds"]:
            for policy in METHODS:
                order = acquisition_order(score["risk"].numpy(), score["uncertainty"].numpy(),
                    score["coordinates"].numpy(), policy, slide_seed(sid, policy_seed))
                for budget in plan["dose_curve_patch_budgets"]:
                    selected = order[:budget]
                    found = candidate[selected]
                    discovery.append({"slide_id": sid, "lesion_class": row["lesion_class"], "label": row["label"],
                        "policy": policy, "policy_seed": policy_seed, "budget": min(budget, len(query)),
                        "initial_positive_tiles": int(initial.sum()), "candidate_positive_tiles": int(candidate.sum()),
                        "acquired_positive_tiles": int(found.sum()), "candidate_has_annotated_tumor": bool(candidate.any()),
                        "annotated_tumor_seen_after": bool(initial.any() or found.any()),
                        "newly_found_positive_wsi": bool(not initial.any() and found.any()),
                        "actual_high_fraction": (len(observed) + len(selected)) / len(parents),
                        "global_candidates": len(parents), "query_candidates": len(query)})
        for policy in POLICIES:
            selected = np.zeros(0, dtype=int) if policy == "none" else cached["orders"][policy][sid][:EXTRA_TILES].numpy()
            fixed.append({"slide_id": sid, "lesion_class": row["lesion_class"], "label": row["label"], "policy": policy,
                "initial_positive_tiles": int(initial.sum()), "candidate_positive_tiles": int(candidate.sum()),
                "acquired_positive_tiles": int(candidate[selected].sum()),
                "annotated_tumor_seen_after": bool(initial.any() or candidate[selected].any()),
                "newly_found_positive_wsi": bool(not initial.any() and candidate[selected].any())})
    discovery = pd.DataFrame(discovery)
    discovery.to_csv(OUTPUT / "discovery_curves_cases.csv", index=False)
    pd.DataFrame(fixed).to_csv(OUTPUT / "fixed_policy_discovery.csv", index=False)
    aggregated = []
    for (policy, budget, kind), group in discovery[discovery.label == 1].groupby(["policy", "budget", "lesion_class"]):
        # First average policy seeds within WSI, then average slides.
        by_slide = group.groupby("slide_id")[["annotated_tumor_seen_after", "newly_found_positive_wsi", "acquired_positive_tiles"]].mean()
        aggregated.append({"policy": policy, "budget": int(budget), "lesion_class": kind, "slides": len(by_slide),
            "annotated_tumor_seen_rate": float(by_slide.annotated_tumor_seen_after.mean()),
            "mean_new_positive_wsi_count": float(by_slide.newly_found_positive_wsi.sum()),
            "mean_acquired_positive_tile_count": float(by_slide.acquired_positive_tiles.sum())})
    pd.DataFrame(aggregated).to_csv(OUTPUT / "discovery_curves_summary.csv", index=False)
    atomic_json(OUTPUT / "discovery_protocol.json", {"status": "complete", "evaluation_masks_only": True,
        "tumor_occupancy_threshold": .1, "mask_resolution_um_approx": 8,
        "discovery_case_rows": len(discovery), "primary_policy_seed_fixed": plan["policy_seed_fixed"],
        "dose_curve_policy_seeds_not_model_seeds": plan["dose_curve_policy_seeds"],
        "definition": "At least one known annotated tumor tile among initial observation plus acquired query tiles; not clinical detection/FROC",
        "unannotated_regions_not_called_normal": True, "official_test_used": False,
        "candidate_subset_limits_discovery": True, "risk_calibrated": False})
    print(pd.DataFrame(summary)[["policy", "auroc_mean", "auroc_sd", "micro_slide_auroc_mean", "actual_high_fraction_mean_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
