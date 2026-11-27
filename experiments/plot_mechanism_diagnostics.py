"""Export checkpoint-diagnostic figures without changing the trained models."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    out = Path("runs/experiments/mechanism_diagnostics_v1")
    data = pd.read_csv(out / "training_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    colors = {"parent": "#64748b", "parent_sibling": "#16a34a", "context_no_xy": "#60a5fa", "pmf": "#2563eb"}
    names = {"parent": "Parent MLP", "parent_sibling": "Parent + siblings", "context_no_xy": "Context, no coords", "pmf": "PMF"}
    for ax, protocol in zip(axes, ("scattered", "parent_blocked")):
        for arm in ("parent", "parent_sibling", "context_no_xy", "pmf"):
            rows = data[(data.protocol == protocol) & (data.arm == arm)]
            if not len(rows):
                continue
            # Sparse curve points are the actually logged epochs, not interpolation of missing metrics.
            epochs = [10, 25, 40, 50]
            values = rows[[f"epoch{n}" for n in epochs]].to_numpy()
            mean, std = values.mean(0), values.std(0, ddof=1)
            ax.plot(epochs, mean, "o-", color=colors[arm], label=names[arm])
            ax.fill_between(epochs, mean-std, mean+std, color=colors[arm], alpha=.15)
        ax.set_title(protocol.replace("_", " "))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Online fit feature MSE")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Training loss: 3 seeds; observations/targets vary each epoch; shading is seed SD", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(out / ("training_diagnostics." + suffix), dpi=180)
    plt.close(fig)
    per_slide = pd.read_csv(out / "holdout_decomposition.csv")
    selected = per_slide[per_slide.protocol == "parent_blocked"]
    errors = selected.groupby("arm").mean(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    arms = ["parent", "parent_projected_to_fit_pca255", "parent_projected_to_pmf_output_space", "pmf"]
    means = [errors.loc[arm, "mse"] for arm in arms]
    by_seed = selected.groupby(["arm", "seed"]).mse.mean().groupby("arm").std()
    labels = ["Parent MLP", "Parent projected into\nfit-only PCA255 space", "Parent projected into\nlearned PMF output space", "PMF"]
    for i, (arm, value, color) in enumerate(zip(arms, means, ["#64748b", "#16a34a", "#f59e0b", "#2563eb"])):
        axes[0].errorbar(value, i, xerr=by_seed.loc[arm], fmt="o", color=color, capsize=4)
    axes[0].set_yticks(range(4), labels)
    axes[0].set_xlabel("FP32 diagnostic feature MSE (lower is better)")
    axes[0].set_title("Effect of learned output-space constraint")
    axes[0].grid(axis="x", alpha=.2)
    row = errors.loc["pmf"]
    axes[1].bar([0, 1], [row.target_within_parent_variance, row.predicted_within_parent_variance],
                color=["#64748b", "#2563eb"])
    axes[1].set_yscale("log")
    axes[1].set_xticks([0, 1], ["Actual target", "PMF prediction"])
    axes[1].set_ylabel("Within-parent feature variance (log scale)")
    axes[1].set_title("Location-dependent variation within a parent")
    axes[1].grid(axis="y", alpha=.2)
    fig.suptitle("Parent-blocked holdout; 44 slides x 3 seeds; posthoc FP32 inference, no training\nLeft: means and seed SD; right: fixed-query within-parent variance", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(out / ("representation_diagnostics." + suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
