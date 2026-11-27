"""Save standalone comparison and paired-effect figures for PMF refinements."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .refinement import OUTPUT


LABELS = {"old_pmf": "Original PMF", "frozen_base": "Frozen local base",
          "local_continue": "Local continuation", "local_residual": "Local residual",
          "global_residual_no_coords": "Global residual, no coords",
          "global_residual": "Global residual", "pca_head": "Fixed PCA head"}
ORDER = tuple(LABELS)
COLORS = ["#94a3b8", "#475569", "#6b7280", "#0891b2", "#60a5fa", "#2563eb", "#a855f7"]


def main():
    summary = json.loads((OUTPUT / "summary.json").read_text())
    frame = pd.DataFrame(summary["aggregates"]).set_index(["protocol", "arm"])
    panels = [("scattered", "mse", "Scattered: all hidden queries"),
              ("scattered", "zero_sibling_mse", "Scattered: no observed same-parent tile"),
              ("parent_blocked", "mse", "Whole-parent masking: hidden parents")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8), constrained_layout=True)
    for ax, (protocol, metric, title) in zip(axes, panels):
        group = frame.loc[protocol].loc[list(ORDER)]
        for i, arm in enumerate(ORDER):
            ax.errorbar(i, group.loc[arm, metric + "_mean"], yerr=group.loc[arm, metric + "_sd"],
                        fmt="o", color=COLORS[i], capsize=4)
        ax.set_xticks(np.arange(len(ORDER)), [LABELS[a] for a in ORDER], rotation=45, ha="right")
        ax.set_ylabel("Slide-balanced standardized-feature MSE (lower is better)")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("44 reused development slides; mean and seed SD over 3 seeds; fixed final epochs", fontsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / ("feature_error_comparison." + suffix), dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, protocol in zip(axes, ("scattered", "parent_blocked")):
        effects = [row for row in summary["paired_effects"] if row["protocol"] == protocol
                   and row["metric"] == "mse"
                   and (row["candidate"] == "global_residual" or row["control"] == "old_pmf")]
        for i, row in enumerate(effects):
            value = row["mean_difference"]
            lo, hi = row["slide_bootstrap_95_interval"]
            ax.errorbar(value, i, xerr=np.array([[max(0., value - lo)], [max(0., hi - value)]]),
                        fmt="o", color="#a855f7" if row["candidate"] == "pca_head" else "#2563eb", capsize=4)
        ax.set_yticks(range(len(effects)), [LABELS[r["candidate"]] + " vs " + LABELS[r["control"]] for r in effects])
        ax.axvline(0, color="#475569", lw=1, ls="--")
        ax.set_xlabel("Control minus candidate MSE (positive favors candidate)")
        ax.set_title(protocol.replace("_", " "))
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Descriptive slide-bootstrap 95% intervals; design used this development split", fontsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / ("paired_error_differences." + suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
