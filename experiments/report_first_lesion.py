"""Verify raw deployment against blind trajectories and plot the discovery experiment."""

import json

import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import peak_indices
from .cam17_cohort import EXTERNAL
from .field_verifier_pilot import development
from .first_lesion import BUDGETS, STUDY
from .first_lesion_dense import DENSE
from .train import atomic_json
from .whole_grid_data import ROOT


def verify_raw():
    frame = development().set_index("slide_id")
    cases = [("tumor_040", "refreshed", 10, ""), ("tumor_040", "first_lesion", 1, ""),
             ("tumor_040", "first_lesion", 10, ""), ("normal_133", "coarse", 5, ""),
             ("tumor_040", "refreshed", 10, "_fixed"), ("tumor_040", "diverse", 1, "")]
    report = []
    for sid, policy, budget, suffix in cases:
        key = f"{policy}_{budget}"
        path = STUDY / "raw" / f"{sid}_{key}{suffix}.npz"
        with np.load(path) as raw, np.load(STUDY / "traces" / (sid + ".npz")) as cache:
            ids, scores = cache[key + "_ids"], cache[key + "_scores"]
            np.testing.assert_array_equal(raw["acquired"], ids)
            np.testing.assert_allclose(raw["acquired_detector_scores"], scores, rtol=1e-5, atol=1e-5)
            max_error = float(np.abs(raw["acquired_detector_scores"] - scores).max())
            peaks = peak_indices(raw["high_grid_rc"], ids, scores)
            np.testing.assert_array_equal(raw["detection_indices"], ids[peaks])
            np.testing.assert_allclose(raw["detection_scores"], scores[peaks], rtol=1e-5, atol=1e-5)
            with h5py.File(frame.loc[sid, "feature_path"]) as h:
                meta = json.loads(h.attrs["metadata_json"])
                xy = h["high_xy_level0"][:][ids[peaks]]
                np.testing.assert_array_equal(raw["detection_xy_level0"], xy + 64 / np.array([meta["mpp_x"], meta["mpp_y"]]))
            metadata = json.loads(raw["metadata"].item())
            assert metadata["detector"] == "hard" and metadata["budget_percent"] == budget
            if metadata["decoder"] == "original":
                with np.load(EXTERNAL / "joint_timing" / (sid + "_full.npz")) as full:
                    np.testing.assert_array_equal(raw["tumor_8um_packed"], full["tumor_8um_packed"][ids])
            else:
                with np.load(DENSE / "predictions" / (sid + ".npz")) as dense:
                    pos = np.searchsorted(dense["ids"], ids)
                    np.testing.assert_array_equal(dense["ids"][pos], ids)
                    mask_key = "hard_half" if metadata["decoder"].endswith("-fixed") else "hard_cal"
                    np.testing.assert_array_equal(raw["tumor_8um_packed"], dense[mask_key][pos])
            if policy == "refreshed" and budget == 10:
                with np.load(EXTERNAL / "joint_timing" / (sid + "_refreshed.npz")) as legacy:
                    for name in ("logit", "top3_logit", "acquired", "high_grid_rc"):
                        np.testing.assert_array_equal(raw[name], legacy[name])
                    if metadata["decoder"] == "original":
                        np.testing.assert_array_equal(raw["tumor_8um_packed"], legacy["tumor_8um_packed"])
            report.append({"slide_id":sid, "policy":policy, "budget":budget, "tiles":len(ids),
                           "decoder":metadata["decoder"], "peaks":len(peaks), "max_score_error":max_error,
                           "exact_pixel_replay":True})
    return report


def validate_tables():
    cells = pd.read_csv(STUDY / "detection_summary.csv")
    per_lesion = pd.read_csv(STUDY / "first_hits_per_lesion.csv")
    dense = pd.read_csv(STUDY / "dense_per_slide.csv")
    dense_summary = pd.read_csv(STUDY / "dense_summary.csv")
    for row in cells.itertuples():
        subset = per_lesion.query("role == @row.role and policy == @row.policy and budget == @row.budget")
        assert len(subset) == row.lesions and (subset.first_read > 0).sum() == row.reached
        np.testing.assert_allclose(row.first_hit, (subset.first_read > 0).mean())
        assert not ((subset.round_end < subset.first_read) | (subset.first_read == 0)).any()
    for row in dense_summary.itertuples():
        sub = dense.query("role == @row.role and policy == @row.policy and decoder == @row.decoder")
        positive = sub[sub.stage == "micro"]
        normal_fp = sub[sub.stage == "negative"].fp.mean() * 64e-6
        dice = (2 * positive.tp / (positive.tp + positive.fp + positive.total_gt)).mean()
        np.testing.assert_allclose([row.pixel_recall, row.whole_dice, row.normal_fp_mm2],
                                   [positive.tp.sum() / positive.total_gt.sum(), dice, normal_fp])
    area = []
    for (role, policy), g in dense.query("stage == 'micro' and decoder == 'original'").groupby(["role", "policy"]):
        area.append({"role":role, "policy":policy, "budget":10, "positive_slides":len(g),
                     "mean_slide_tumor_fraction_observed":(g.observed_gt/g.total_gt).mean(),
                     "pooled_tumor_fraction_observed":g.observed_gt.sum()/g.total_gt.sum(),
                     "recall_inside_observed_tumor":g.tp.sum()/g.observed_gt.sum()})
    pd.DataFrame(area).to_csv(STUDY / "observed_tumor_area.csv", index=False)
    return len(cells), len(dense_summary)


def figure():
    det = pd.read_csv(STUDY / "detection_summary.csv")
    seg = pd.read_csv(STUDY / "dense_summary.csv")
    styles = {"coarse": ("Direct 5x", "#72777e", "s"), "refreshed": ("Original PMF", "#4479a9", "o"),
              "diverse": ("PMF with spacing", "#a66591", "+"),
              "any_lesion": ("Any-lesion objective", "#b17b2c", "^"), "first_lesion": ("First-lesion objective", "#00715d", "D")}
    plt.rcParams.update({"axes.spines.right":False, "axes.spines.top":False, "font.size":9, "pdf.fonttype":42})
    fig, axes = plt.subplots(3, 2, figsize=(10, 9), layout="constrained")
    for col, (role, label) in enumerate((("dev54", "43 slides, 15 lesions"), ("dev44", "35 slides, 15 lesions"))):
        axes[0,col].set_title("CAMELYON16  |  " + label, weight="bold")
        for r, (metric, ylabel) in enumerate((("first_hit", "Distinct lesions reached"), ("froc", "Six-point FROC"))):
            ax = axes[r,col]
            for policy, (name, color, marker) in styles.items():
                data=det[(det.role == role) & (det.policy == policy)].sort_values("budget")
                ax.plot(np.arange(3), data[metric], marker=marker, color=color, label=name, alpha=.92)
            ax.set_xticks(np.arange(3), [f"{n}%" for n in BUDGETS])
            ax.set(ylim=(0,1.05), ylabel=ylabel, xlabel="20x tile budget")
            ax.grid(axis="y", alpha=.18)
        if col == 0:
            axes[0,col].legend(frameon=False, fontsize=8, loc="lower right")
        ax = axes[2,col]
        series = seg[(seg.role == role) & (seg.policy == "refreshed")].set_index("decoder")
        for key, name, color, marker in (("original", "Original", "#4479a9", "o"),
                    ("hard_cal", "Mined, calibrated", "#00715d", "D"), ("hard_half", "Mined, 0.5", "#00715d", "x"),
                    ("random_cal", "Random, calibrated", "#b17b2c", "^"),
                    ("random_half", "Random, 0.5", "#b17b2c", "+")):
            point = series.loc[key]
            ax.scatter(point.normal_fp_mm2, point.pixel_recall, color=color, marker=marker, s=45, label=name)
        ax.set(xlabel="Mean false-positive area on normal slides (mm²)", ylabel="Tumor pixel recall, PMF at 10%")
        ax.grid(alpha=.18)
        if col == 0:
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle("First-lesion acquisition and boundary-aware segmentation", fontsize=14, weight="bold")
    fig.savefig(STUDY / "results.pdf", metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(STUDY / "results.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raw = verify_raw()
    cells, dense_cells = validate_tables()
    fit = json.loads((STUDY / "fit_lock.json").read_text())
    assert fit["source"] == sha256_file(ROOT / "experiments/first_lesion.py")
    assert fit["policy_source"] == sha256_file(ROOT / "pmf/lesion_search.py")
    figure()
    atomic_json(STUDY / "verification.json", {"raw_wsis":raw,"verified_detection_rows":cells,
                "verified_dense_rows":dense_cells,"tests":(STUDY / "tests_final.log").read_text().splitlines()[-1],
                "figure_sha256":sha256_file(STUDY / "results.pdf")})
