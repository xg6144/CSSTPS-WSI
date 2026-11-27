"""Cross-check the two development pilots and render a static research figure."""

import json

import h5py
import matplotlib
import numpy as np
import openslide
import pandas as pd
from scipy.ndimage import uniform_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import RATES, peak_indices
from .cam17_cohort import EXTERNAL
from .cam17_score import truth_at_tile_centers
from .field_segmentation_score import tile_counts, whole_truth
from .field_spatial_probe import LAYOUTS
from .field_verifier_pilot import ARMS, OUT, POLICIES, development
from .train import atomic_json
from .whole_grid_data import ROOT


def direct_matches(grid, ids, scores, labels, eligible):
    peaks = peak_indices(grid, ids, scores)
    observed = labels[ids[peaks]]
    top = [max(scores[peaks[observed == v]], default=-np.inf) for v in eligible]
    false = scores[peaks[observed == 0]]
    return np.asarray(top), false


def direct_froc(cases):
    tp = np.concatenate([v[0] for v in cases])
    fp = np.sort(np.concatenate([v[1] for v in cases]))
    higher_or_tied = len(fp) - np.searchsorted(fp, tp, side="left")
    return np.asarray([np.mean(np.isfinite(tp) & (higher_or_tied <= rate * len(cases))) for rate in RATES])


def verify():
    frame = development()
    pilot = pd.read_csv(OUT / "pilot_summary.csv")
    spatial = pd.read_csv(OUT / "spatial_summary.csv")
    per_slide = pd.read_csv(OUT / "pilot_per_slide.csv")
    fitter = json.loads((OUT / "fit_tiles.json").read_text())
    micro_examples = sum(len(v["base_1"]) for v in fitter if v["stage"] == "micro")
    for record in fitter:
        if record["stage"] == "negative":
            assert len(record["hard"]) == len(record["random"])
            for arm in ("random", "hard"):
                assert not set(record[arm]).intersection(record["base_0"])
    for folder in ("development_predictions", "spatial_predictions"):
        if {p.stem for p in (OUT / folder).glob("*.npz")} != set(frame.slide_id):
            raise ValueError("Incorrect prediction cases")
    samples = frame.sort_values("slide_id").groupby(["role", "stage"]).first().slide_id.to_list()
    matches, readouts, dense_results = {}, {}, 0
    replayed_traces, max_pool_error = 0, 0.
    for row in frame.itertuples(index=False):
        labels, eligible = truth_at_tile_centers(row)
        with h5py.File(row.feature_path) as h:
            grid = h["high_grid_rc"][:]
            meta = json.loads(h.attrs["metadata_json"])
        if row.slide_id in samples:
            truth, _ = whole_truth(row, meta)
        with np.load(OUT / "development_predictions" / (row.slide_id + ".npz")) as v, np.load(
                OUT / "spatial_predictions" / (row.slide_id + ".npz")) as s:
            max_pool_error = max(max_pool_error, float(s["raw_pool_max_error"]))
            for policy in POLICIES:
                pos = v[policy]
                ids = v["ids"][pos]
                for layout in LAYOUTS:
                    name = policy + "_" + layout
                    current = s[name + "_ids"]
                    scores = s[name + "_logits"]
                    assert len(current) == len(np.unique(current)) == len(grid) // 10
                    if layout == "base":
                        np.testing.assert_array_equal(ids, current)
                        np.testing.assert_allclose(scores, v["scores"][0, pos], atol=1e-5, rtol=1e-6)
                        replayed_traces += 1
                    key = (row.role, policy, layout)
                    matches.setdefault(key, []).append(direct_matches(grid, current, scores, labels, eligible))
                    readouts.setdefault(key, []).append((row.stage == "micro", np.mean(np.sort(scores.clip(-18, 18))[-3:])))
                for i, arm in enumerate(ARMS):
                    scores = v["scores"][i, pos]
                    key = (row.role, policy, arm)
                    matches.setdefault(key, []).append(direct_matches(grid, ids, scores, labels, eligible))
                    readouts.setdefault(key, []).append((row.stage == "micro", np.mean(np.sort(scores.clip(-18, 18))[-3:])))
                    if row.slide_id not in samples:
                        continue
                    variants = (False, True) if arm == "original" else (True,)
                    for gate in variants:
                        use = pos[scores >= 0] if gate else pos
                        bits = np.unpackbits(v["bits"][use], axis=1).reshape(-1, 16, 16)
                        ti, y, x = np.nonzero(bits)
                        rr, cc = grid[v["ids"][use[ti]]].T
                        y, x = 16 * rr + y, 16 * cc + x
                        ok = ((y + .5) * 8 < meta["height_um"]) & ((x + .5) * 8 < meta["width_um"])
                        hits = int(truth[y[ok], x[ok]].sum()) if truth is not None else 0
                        values = per_slide[(per_slide.slide_id == row.slide_id) & (per_slide.policy == policy)
                                           & (per_slide.arm == arm) & (per_slide.gated == gate)].iloc[0]
                        assert values.tp == hits and values.fp_pixels == ok.sum() - hits
                        assert values.total_gt == (0 if truth is None else truth.sum())
                        dense_results += 1
    errors = []
    for key, cases in matches.items():
        role, policy, method = key
        table = spatial[spatial.layout == method] if method in LAYOUTS else pilot[pilot.arm == method]
        result = table[(table.role == role) & (table.policy == policy)].iloc[0]
        curve = direct_froc(cases)
        y, scores = zip(*readouts[key])
        errors.extend([abs(curve.mean() - result.froc), abs(curve[2] - result.sensitivity_one_fp),
                       abs(roc_auc_score(y, scores) - result.top3_auroc)])
    if max(errors) > 1e-6:
        raise ValueError(f"Independent point-metric verification failed: {max(errors)}")
    e = pd.read_csv(OUT / "external_detection_stages.csv").set_index("policy").loc["refreshed"]
    assert e.unreached + e.reached_no_peak + e.peak_below_threshold + e.detected_at_one_fp == e.eligible
    historical = json.loads((EXTERNAL / "final_validation.json").read_text())["deliverables"]
    if any(sha256_file(ROOT / p) != digest for p, digest in historical.items()):
        raise ValueError("Frozen manuscript archive differs from original study")
    sources = ["field_failure_attribution", "field_verifier_pilot", "field_spatial_probe", "report_field_error_audit"]
    frozen = [OUT / name for name in ("protocol.json", "spatial_protocol.json", "pilot_lock.json", "spatial_lock.json",
              "pilot_summary.csv", "pilot_paired.csv", "spatial_summary.csv", "spatial_paired.csv",
              "external_lesion_audit.csv", "external_segmentation_errors.csv")]
    frozen += [ROOT / "experiments" / (name + ".py") for name in sources]
    atomic_json(OUT / "audit_verification.json", {"development_cases": len(frame), "compared_fixed_base_traces": replayed_traces,
                "reranked_fixed_trajectory_slide_arms": len(frame) * len(POLICIES) * len(ARMS),
                "spatial_acquisition_slide_arms": len(frame) * len(POLICIES) * len(LAYOUTS),
                "independent_auc_froc_cell_errors_max": max(errors), "checked_detector_groups": len(matches),
                "independent_dense_counts_rows": dense_results, "maximum_raw_to_cached_low_feature_error": max_pool_error,
                "fit_micro_slide_positive_tiles": micro_examples, "new_external_inferences": 0,
                "cam16_test_used": False, "original_submission_artifact_hashes_match": True,
                "sources_and_results": {str(p.relative_to(ROOT)): sha256_file(p) for p in frozen}})


def plot():
    stages = pd.read_csv(OUT / "external_detection_stages.csv").set_index("policy")
    pilot = pd.read_csv(OUT / "pilot_summary.csv").query("policy == 'refreshed'")
    spatial = pd.read_csv(OUT / "spatial_summary.csv").query("policy == 'refreshed'")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.8), layout="constrained")
    blue, orange, gray = "#184e77", "#af5227", "#626c76"
    ax = axes[0, 0]
    steps = ("eligible", "reached", "any_peak", "detected_at_one_fp")
    for key, label, color, offset in (("refreshed", "PMF", blue, 1.1), ("coarse", "Direct 5x", orange, -2.8)):
        y = stages.loc[key, list(steps)].to_numpy(dtype=int)
        ax.plot(range(4), y, marker="o", color=color, label=label)
        for x, yy in enumerate(y[1:], start=1):
            ax.text(x, yy + offset, str(yy), ha="center", color=color, fontsize=9)
    ax.set_xticks(range(4), ["Eligible", "Center\nobserved", "Peak", "At 1 FP\nper slide"])
    ax.set(ylabel="Lesions", ylim=(10, 55), title="A   Where external lesions were lost")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    cols = ("froc", "whole_dice", "tumor_recall")
    for i, (role, n, color) in enumerate((("dev54", 43, blue), ("dev44", 35, orange))):
        orig = pilot[(pilot.role == role) & (pilot.arm == "original") & ~pilot.gated].iloc[0]
        hard = pilot[(pilot.role == role) & (pilot.arm == "hard_tile")].iloc[0]
        diff = hard[list(cols)].to_numpy(float) - orig[list(cols)].to_numpy(float)
        ax.bar(np.arange(3) + (i - .5) * .31, diff, width=.30, color=color, label=f"CAM16, {n} slides")
    ax.set_xticks(range(3), ["FROC", "Whole-slide\nDice", "Tumor pixel\nrecall"])
    ax.set(ylabel="Change from original", ylim=(-.22, .15), title="B   Mining and tile-level mask rejection")
    ax.axhline(0., color=gray, lw=.8)
    ax.legend(frameon=False, loc="lower left")

    for ax, metric, title in ((axes[1, 0], "within_parent_concordance", "C   Ranking within a 5x parent"),
                              (axes[1, 1], "froc", "D   Lesion detection at 10% observation")):
        for role, n, color, marker in (("dev54", 43, blue, "o"), ("dev44", 35, orange, "s")):
            s = spatial[spatial.role == role].set_index("layout").loc[["base", "spatial", "shifted"]]
            ax.plot(np.arange(3), s[metric].to_numpy(), marker=marker, color=color, label=f"CAM16, {n} slides")
        ax.set_xticks(range(3), ["Original PMF", "Aligned 5x\nfeatures", "Shifted 5x\ncontrol"])
        ax.set(title=title, ylim=(.0, 1.05), ylabel="Concordance" if metric != "froc" else "FROC")
        if metric != "froc":
            ax.axhline(.5, color=gray, ls=":", lw=.9)
            ax.legend(frameon=False, loc="lower left")
    for ax in axes.flat:
        ax.grid(axis="y", alpha=.17)
    fig.suptitle("PMF failure analysis and exploratory CAMELYON16 experiments", fontsize=14, fontweight="bold")
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"failure_analysis.{extension}", dpi=180)
    plt.close(fig)


def pathology_examples():
    lesions = pd.read_csv(OUT / "external_lesion_audit.csv").query("policy == 'refreshed' and observed_centers == 0")
    miss = lesions.groupby("slide_id").size().idxmax()
    errors = pd.read_csv(OUT / "external_segmentation_errors.csv").query("policy == 'refreshed'")
    fp = errors[errors.tumor_fraction_observed >= .9].sort_values(["whole_dice", "slide_id"]).iloc[0].slide_id
    cohort = pd.read_csv(EXTERNAL / "cohort.csv").set_index("slide_id")
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 8.1), layout="constrained")
    origins = []
    for col, sid in enumerate((miss, fp)):
        row = cohort.loc[sid]
        with h5py.File(row.feature_path) as h:
            grid = h["high_grid_rc"][:]
            meta = json.loads(h.attrs["metadata_json"])
        truth, _ = whole_truth(row, meta)
        main = json.loads((EXTERNAL / "blind_predictions" / (sid + ".json")).read_text())
        ids = np.asarray(main["points"]["refreshed"]["acquired"])
        bits = np.load(EXTERNAL / "segmentation/blind" / (sid + ".npy"))[ids]
        side = 16 * 9
        if col == 0:
            local = lesions[lesions.slide_id == sid].sort_values(["grid_centers", "component"], ascending=[False, True])
            component = local.iloc[0].component
            labels, _ = truth_at_tile_centers(row)
            center = grid[labels == component].mean(0) * 16 + 8
        else:
            pred, _, tp = tile_counts(bits, grid[ids], truth, (meta["height_um"], meta["width_um"]))
            counts = np.zeros((meta["high_grid_rows"], meta["high_grid_cols"]))
            counts[tuple(grid[ids].T)] = pred - tp
            window = uniform_filter(counts, size=9, mode="constant")
            peak = np.unravel_index(window.argmax(), window.shape)
            center = np.asarray(peak) * 16 + 8
        y0, x0 = np.clip(np.floor(center - side / 2).astype(int), 0, np.array(truth.shape) - side)
        gt = truth[y0:y0 + side, x0:x0 + side]
        tile_masks = np.unpackbits(bits, axis=1).reshape(-1, 16, 16)
        observed, binary = (np.zeros_like(gt) for _ in range(2))
        for tile, (r, c) in zip(tile_masks, grid[ids]):
            y, x = int(16 * r - y0), int(16 * c - x0)
            if not (-16 < y < side and -16 < x < side):
                continue
            yy, xx = max(0, y), max(0, x)
            end_y, end_x = min(side, y + 16), min(side, x + 16)
            observed[yy:end_y, xx:end_x] = True
            binary[yy:end_y, xx:end_x] = tile[yy-y:end_y-y, xx-x:end_x-x]
        spacing = np.array([meta["mpp_x"], meta["mpp_y"]])
        extent_um = side * 8
        with openslide.OpenSlide(row.image_path) as slide:
            level = slide.get_best_level_for_downsample(2. / np.sqrt(spacing.prod()))
            ds = slide.level_downsamples[level]
            location = np.floor(np.array([x0, y0]) * 8. / spacing).astype(int)
            size = np.ceil(extent_um / (ds * spacing)).astype(int)
            rgb = slide.read_region(tuple(location), level, tuple(size)).convert("RGB")
        for r in range(2):
            ax = axes[r, col]
            ax.imshow(rgb, extent=(0, extent_um, extent_um, 0))
            ax.axis("off")
            ax.plot([35, 235], [extent_um-63] * 2, lw=4, color="black")
            ax.text(35, extent_um-82, "200 µm", fontsize=9, color="black",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=1))
        overlay = np.zeros((*gt.shape, 4), dtype=float)
        overlay[~observed] = [.35, .39, .45, .34]
        overlay[binary] = [.98, .40, .03, .60]
        ax = axes[1, col]
        ax.imshow(overlay, interpolation="nearest", extent=(0, extent_um, extent_um, 0))
        if gt.any() and not gt.all():
            px = (np.arange(side) + .5) * 8
            ax.contour(px, px, gt.astype(float), levels=[.5], linewidths=1.4, colors=["#007964"])
        axes[0, col].set_title(("A   Missed focus" if col == 0 else "B   High false-positive area") + "\n" + sid)
        ax.set_title(f"Reference {int(gt.sum())} pixels   |   Predicted {int(binary.sum())} pixels", fontsize=10)
        origins.append({"slide_id": sid, "x0_um": int(x0 * 8), "y0_um": int(y0 * 8), "width_um": extent_um,
                        "reference_pixels": int(gt.sum()), "predicted_pixels": int(binary.sum()),
                        "overlap_pixels": int((binary & gt).sum())})
    fig.suptitle("CAMELYON17 error examples from the original frozen PMF\n"
                 "Top: H&E    Bottom: reference contour in green, predictions in orange, unread regions in gray",
                 fontsize=11)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / ("pathology_errors." + ext), dpi=165)
    plt.close(fig)
    atomic_json(OUT / "pathology_example_regions.json", {"regions": origins,
        "selection": "Largest unreached-center count slide, zoom on its missed lesion with most eligible tile centers. "
                     "Lowest Dice slide with at least 90% tumor area observed, zoom on its highest false-positive "
                     "pixel-count 9-by-9 tile window. Retrospective illustrations."})


if __name__ == "__main__":
    verify()
    plot()
    pathology_examples()
