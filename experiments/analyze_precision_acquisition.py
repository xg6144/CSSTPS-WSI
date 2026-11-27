"""Matched-budget classification effects and separate annotation diagnostics."""

import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .acquisition_data import EXTRA_TILES
from .diagnose_utility import OUTPUT as DIAGNOSTICS
from .evidence_data import PROTOCOL, SEEDS
from .mechanism import OBSERVATION_SEED, SPLITS
from .mechanism_data import select
from .precision_acquisition import folder
from .precision_acquisition_data import OUTPUT, POLICIES, READOUTS
from .train import atomic_json
from .utility_data import shared_index
from .utility_metrics import bootstrap_seedmean_auc


def main():
    status = json.loads((OUTPUT / "status.json").read_text())
    assert status["phase"] == "complete" and status["complete_runs"] == 18 and not status["failed_runs"]
    assert not (OUTPUT / "summary.csv").exists()
    plan = json.loads((OUTPUT / "plan.json").read_text())
    results, frames, all_frames = [], {}, []
    for policy in POLICIES:
        for readout in READOUTS:
            for seed in SEEDS:
                path = folder(policy, readout, seed)
                result = json.loads((path / "results.json").read_text())
                frame = pd.read_csv(path / "holdout_predictions.csv").set_index("slide_id").sort_index()
                frames[policy, readout, seed] = frame
                all_frames.append(frame.reset_index().assign(policy=policy, readout=readout, seed=seed))
                results.append({"policy": policy, "readout": readout, "seed": seed,
                    **result["holdout"], "fit_auroc": result["fit"]["auroc"], "fit_bce": result["fit"]["bce"],
                    "actual_high_fraction_mean": result["actual_high_fraction_mean"],
                    "actual_high_fraction_min": result["actual_high_fraction_min"],
                    "actual_high_fraction_max": result["actual_high_fraction_max"],
                    "training_seconds": result["training_seconds"]})
    results = pd.DataFrame(results)
    results.to_csv(OUTPUT / "per_seed_results.csv", index=False)
    pd.concat(all_frames, ignore_index=True).to_csv(OUTPUT / "all_holdout_predictions.csv", index=False)
    summary = []
    for policy in POLICIES:
        for readout in READOUTS:
            group = results[(results.policy == policy) & (results.readout == readout)]
            row = {"policy": policy, "readout": readout}
            for key in ("auroc", "auprc", "bce", "micro_slide_auroc", "macro_slide_auroc", "fit_bce", "actual_high_fraction_mean"):
                row[key + "_mean"], row[key + "_sd"] = float(group[key].mean()), float(group[key].std())
            summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    reference = frames[POLICIES[0], READOUTS[0], SEEDS[0]]
    pos, neg = np.flatnonzero(reference.label == 1), np.flatnonzero(reference.label == 0)
    rng = np.random.default_rng(20261118)
    pi, ni = rng.integers(0, len(pos), (10000, len(pos))), rng.integers(0, len(neg), (10000, len(neg)))
    boot = {(p, r): bootstrap_seedmean_auc(np.stack([frames[p, r, s].logit.to_numpy() for s in SEEDS]), pos, neg, pi, ni)
            for p in POLICIES for r in READOUTS}
    effects = []
    for cp, cr, bp, br in plan["primary_pairs"]:
        candidate = results[(results.policy == cp) & (results.readout == cr)].auroc.mean()
        baseline = results[(results.policy == bp) & (results.readout == br)].auroc.mean()
        ci = np.quantile(boot[cp, cr] - boot[bp, br], [.025, .975])
        effects.append({"candidate_policy": cp, "candidate_readout": cr, "control_policy": bp, "control_readout": br,
            "mean_auc_difference": float(candidate - baseline), "ci95": ci.tolist()})
    interaction_samples = (boot["fp32_disagreement", "actual_plus_predicted"] - boot["fp32_disagreement", "actual_only"]
                           - boot["bf16_disagreement", "actual_plus_predicted"] + boot["bf16_disagreement", "actual_only"])
    interaction = {"definition": "(FP32 plus-pred minus actual-only) - (BF16 plus-pred minus actual-only)",
        "ci95": np.quantile(interaction_samples, [.025, .975]).tolist()}
    def auc(p, r):
        return float(results[(results.policy == p) & (results.readout == r)].auroc.mean())
    interaction["mean_auc_difference_of_differences"] = (auc("fp32_disagreement", "actual_plus_predicted")
        - auc("fp32_disagreement", "actual_only") - auc("bf16_disagreement", "actual_plus_predicted")
        + auc("bf16_disagreement", "actual_only"))
    atomic_json(OUTPUT / "paired_effects.json", {"effects": effects, "interaction": interaction,
        "resamples": 10000, "bootstrap_seed": 20261118, "unit": "44paired reused development WSI, average over3 fixed heads",
        "multiplicity_adjusted": False, "independent_confirmation": False})

    cache = torch.load(OUTPUT / "cache.pt", weights_only=True, map_location="cpu")
    manifest = pd.read_csv(SPLITS / "holdout.csv").set_index("slide_id")
    discovery = []
    for row in shared_index()["protocols"][PROTOCOL]["holdout"]:
        sid = row["slide_id"]
        with h5py.File(manifest.loc[sid, "feature_path"], "r") as features:
            parents = torch.from_numpy(features["parent_indices"][:])
        observed, query, _, audit = select({"slide_id": sid, "parent_indices": parents},
            PROTOCOL, OBSERVATION_SEED, 0, "mechanism_holdout")
        assert audit == row["audit"]
        # Orders have been fixed by the cache before opening diagnostic masks.
        orders = {policy: cache["orders"][policy][sid][:EXTRA_TILES].numpy() for policy in POLICIES}
        with np.load(DIAGNOSTICS / "mask_labels" / (sid + ".npz")) as mask:
            tumor = mask["tumor_fraction"] >= .1
        for policy, acquired in orders.items():
            discovery.append({"slide_id": sid, "label": row["label"], "lesion_class": row["lesion_class"],
                "policy": policy, "initial_positive_tiles": int(tumor[observed].sum()),
                "candidate_positive_tiles": int(tumor[query].sum()),
                "acquired_positive_tiles": int(tumor[query[acquired]].sum()),
                "annotated_tumor_seen_after": bool(tumor[observed].any() or tumor[query[acquired]].any()),
                "new_annotated_tumor_wsi": bool(not tumor[observed].any() and tumor[query[acquired]].any())})
    discovery = pd.DataFrame(discovery)
    discovery.to_csv(OUTPUT / "diagnostic_discovery_by_slide.csv", index=False)
    discovery_summary = []
    for (kind, policy), group in discovery[discovery.label == 1].groupby(["lesion_class", "policy"]):
        discovery_summary.append({"lesion_class": kind, "policy": policy, "slides": len(group),
            "annotated_tumor_seen_after": int(group.annotated_tumor_seen_after.sum()),
            "new_annotated_tumor_wsi": int(group.new_annotated_tumor_wsi.sum()),
            "acquired_positive_tiles": int(group.acquired_positive_tiles.sum())})
    pd.DataFrame(discovery_summary).to_csv(OUTPUT / "diagnostic_discovery_summary.csv", index=False)
    score_summary = []
    for role in ("fit", "holdout"):
        ids = [r["slide_id"] for r in shared_index()["protocols"][PROTOCOL][role]]
        for precision in ("bf16", "fp32"):
            values = torch.cat([cache["scores"][sid][precision + "_variance"] for sid in ids]).numpy()
            score_summary.append({"role": role, "precision": precision, "queries": len(values),
                "zero_variance_fraction": float((values == 0).mean())})
    atomic_json(OUTPUT / "diagnostic_protocol.json", {"occupancy_threshold": .1, "mask_resolution_um_approx": 8,
        "score_summary": score_summary, "fixed_policy_seed": plan["policy_seed_fixed"],
        "counts_are_known_tumor_tile_presence_not_froc_or_clinical_detection": True,
        "unknown_areas_not_used_as_normal_training_targets": True, "method_training_masks_used": False,
        "official_test_used": False})

    labels = ["BF16 disagreement", "FP32 disagreement", "Spatial coverage"]
    x = np.arange(len(POLICIES))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), constrained_layout=True)
    for axis, metric, title in zip(axes, ("auroc", "micro_slide_auroc"), ("Slide AUROC", "Micro versus normal AUROC")):
        for offset, readout, color, label in ((-.18, "actual_only", "#26788e", "Actual observations"),
                (.18, "actual_plus_predicted", "#d88927", "Actual + predicted queries")):
            group = summary.set_index(["policy", "readout"])
            means = [group.loc[(p, readout), metric + "_mean"] for p in POLICIES]
            sd = [group.loc[(p, readout), metric + "_sd"] for p in POLICIES]
            axis.bar(x + offset, means, .34, yerr=sd, capsize=3, color=color, label=label)
        axis.set_xticks(x, labels, rotation=12, ha="right")
        axis.set_ylim(.75, 1.015)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
        axis.set_axisbelow(True)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Matched acquisition budget, 44 reused development slides; mean +/- 3-head SD", fontsize=11)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"precision_readout_comparison.{extension}", dpi=180)
    plt.close(fig)
    short = {"bf16_disagreement": "BF16", "fp32_disagreement": "FP32", "coverage": "Coverage",
             "actual_only": "actual", "actual_plus_predicted": "+pred"}
    fig, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for i, row in enumerate(effects):
        lo, hi = row["ci95"]
        mean = row["mean_auc_difference"]
        axis.plot([lo, hi], [i, i], color="#26788e", linewidth=2)
        axis.plot(mean, i, "o", color="#d88927")
    names = [f"{short[r['candidate_policy']]} {short[r['candidate_readout']]} - "
             f"{short[r['control_policy']]} {short[r['control_readout']]}" for r in effects]
    axis.set_yticks(np.arange(len(effects)), names)
    axis.invert_yaxis()
    axis.axvline(0, color="black", linewidth=1, linestyle="--")
    axis.set_xlabel("Difference in mean slide AUROC; paired WSI bootstrap 95% interval")
    axis.set_title("Exploratory paired effects; 44 reused WSI, 3 fixed heads, no multiplicity adjustment", fontsize=10)
    axis.grid(axis="x", alpha=.2)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT / f"precision_readout_effects.{extension}", dpi=180)
    plt.close(fig)
    atomic_json(OUTPUT / "analysis.json", {"status": "complete", "comparison_trials": 18, "model_epochs": 900,
        "summary": summary.to_dict(orient="records"), "paired_effects": effects,
        "interaction": interaction, "discovery": discovery_summary,
        "actual_budget_mean": float(results.actual_high_fraction_mean.mean()),
        "all_comparisons_equal_actual_patch_budget": True, "same_reused44_development": True,
        "clinical_detection_or_froc": False, "official_test_used": False})
    print(summary[["policy", "readout", "auroc_mean", "auroc_sd", "micro_slide_auroc_mean", "bce_mean"]].to_string(index=False))
    print(json.dumps(effects, indent=2))


if __name__ == "__main__":
    main()
