"""Export static scientific figures for the completed mechanism experiments."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    root = Path("runs/experiments/mechanism_v1")
    values = json.loads((root / "summary.json").read_text())
    frame = pd.DataFrame(values["aggregates"]).set_index(["protocol", "arm"])
    labels = {"parent": "Parent low", "sibling": "Observed siblings",
              "parent_sibling": "Parent + siblings", "context_no_xy": "Context, no coords", "pmf": "PMF"}
    colors = {"parent": "#9ca3af", "sibling": "#94a3b8", "parent_sibling": "#64748b",
              "context_no_xy": "#60a5fa", "pmf": "#2563eb"}
    panels = [("scattered", "mse", "E1: scattered observations / all queries"),
              ("scattered", "zero_sibling_mse", "E1: queries without observed siblings"),
              ("parent_blocked", "mse", "E2: whole-parent observations / hidden parents")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), constrained_layout=True)
    for ax, (protocol, metric, title) in zip(axes, panels):
        group = frame.loc[protocol]
        arms = list(group.index)
        x = np.arange(len(arms))
        ax.bar(x, group[metric + "_mean"], yerr=group[metric + "_sd"],
               color=[colors[a] for a in arms], capsize=4, alpha=.9)
        ax.set_xticks(x, [labels[a] for a in arms], rotation=35, ha="right")
        ax.set_ylabel("Slide-balanced standardized-feature MSE")
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("44 mechanism-holdout slides; 3 model seeds; bars show mean, whiskers show seed SD", fontsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(root / ("feature_error_comparison." + suffix), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for ax, protocol in zip(axes, ("scattered", "parent_blocked")):
        effects = [row for row in values["paired_effects"] if row["protocol"] == protocol
                   and row["metric"] == ("zero_sibling_mse" if protocol == "scattered" else "mse")
                   and row["control"] != "sibling"]
        for i, row in enumerate(effects):
            mean = row["mean_difference"]
            lo, hi = row["slide_bootstrap_95_interval"]
            ax.errorbar(mean, i, xerr=np.array([[mean-lo], [hi-mean]]), fmt="o", color="#2563eb", capsize=4)
        ax.set_yticks(range(len(effects)), [labels[row["control"]] for row in effects])
        ax.axvline(0, color="#475569", lw=1, ls="--")
        ax.set_xlabel("Control minus PMF MSE (positive favors PMF)")
        ax.set_title(protocol.replace("_", " "))
        ax.grid(axis="x", alpha=.2)
    fig.suptitle("Queries without observed same-parent siblings; descriptive slide-bootstrap 95% intervals", fontsize=11)
    for suffix in ("png", "pdf"):
        fig.savefig(root / ("paired_error_differences." + suffix), dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
