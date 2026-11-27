"""Render the paper's numerical content and research figures from locked outputs."""

import hashlib
import json
import math

import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import openslide
import pandas as pd
from PIL import Image
from scipy import ndimage

from pmf.lesion_evaluation import RATES
from .cam17_cohort import EXTERNAL
from .field_segmentation_score import whole_truth
from .train import atomic_json
from .whole_grid_data import OUTPUT


NAMES = {"coverage": "Spatial coverage", "static": "Static PMF", "refreshed": "Refreshed PMF", "full": "Full scan"}
PALETTE = {"coverage": "#497c95", "static": "#b88735", "refreshed": "#9b324c", "full": "#34433f"}


def comparison_figure(froc, dice):
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.25), layout="constrained")
    for policy, marker in zip(NAMES, ("o", "s", "D", "^")):
        row = froc.loc[policy]
        left.plot(RATES, [row[f"sensitivity_at_{r:g}"] for r in RATES], marker=marker, markersize=4,
                  color=PALETTE[policy], label=NAMES[policy], linewidth=1.7)
    left.set(xscale="log", xticks=RATES, ylim=(-.03, 1.03), xlabel="False positives per slide",
             ylabel="Lesion sensitivity", title="A   External lesion detection")
    left.set_xticklabels(["0.25", "0.5", "1", "2", "4", "8"])
    left.legend(frameon=False, fontsize=8, loc="best")
    table = dice[dice.stage.eq("micro")].pivot(index="slide_id", columns="policy", values="whole_dice")
    styles = ["coverage", "refreshed", "full"]
    for _, row in table.iterrows():
        right.plot(range(3), row[styles].to_numpy(), "-o", color="#a4a9ac", alpha=.7, linewidth=.65, markersize=2.6)
    for idx, policy in enumerate(styles):
        right.plot(idx, table[policy].mean(), marker="D", color=PALETTE[policy], markersize=8)
    right.set(xticks=range(3), xticklabels=["Coverage\n10%", "PMF\n10%", "Full scan\n100%"],
              ylim=(-.03,1.03), ylabel="Whole-slide foreground Dice", title="B   Paired micro-metastasis slides")
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color=".9", linewidth=.6)
        axis.set_axisbelow(True)
    for suffix in ("pdf", "png"):
        fig.savefig(EXTERNAL / f"lesion_comparison.{suffix}", dpi=210)
    plt.close(fig)


def example_figure():
    fields = pd.read_csv(EXTERNAL / "cohort.csv").query("stage == 'micro'")
    row = min(fields.itertuples(index=False), key=lambda r: hashlib.sha256(("example:" + r.slide_id).encode()).digest())
    with h5py.File(row.feature_path) as h:
        meta = json.loads(h.attrs["metadata_json"])
        grid = h["high_grid_rc"][:]
    truth, _ = whole_truth(row, meta)
    cc, count = ndimage.label(truth)
    if not count:
        raise ValueError("The prespecified example lacks an annotated region")
    sizes = np.bincount(cc[truth])
    selected = int(np.argmax(sizes))
    yy, xx = np.where(cc == selected)
    side = max(128, int(max(np.ptp(yy), np.ptp(xx))) + 64)
    yc, xc = (int(yy.min() + yy.max()) // 2, int(xx.min() + xx.max()) // 2)
    y0 = max(0, min(yc - side // 2, truth.shape[0] - side))
    x0 = max(0, min(xc - side // 2, truth.shape[1] - side))
    y1, x1 = y0 + side, x0 + side
    gt = truth[y0:y1, x0:x1]
    with openslide.OpenSlide(row.image_path) as h:
        level = h.get_best_level_for_downsample(2. / math.sqrt(meta["mpp_x"] * meta["mpp_y"]))
        ds = h.level_downsamples[level]
        p0 = (round(x0 * 8 / meta["mpp_x"]), round(y0 * 8 / meta["mpp_y"]))
        dims = (math.ceil(side * 8 / (meta["mpp_x"] * ds)), math.ceil(side * 8 / (meta["mpp_y"] * ds)))
        rgb = h.read_region(p0, level, dims).convert("RGB").resize((side * 3, side * 3), Image.Resampling.BILINEAR)
    record = json.loads((EXTERNAL / "blind_predictions" / (row.slide_id + ".json")).read_text())["points"]
    bits = np.load(EXTERNAL / "segmentation/blind" / (row.slide_id + ".npy"), allow_pickle=False)
    fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.5))
    extent = (0, side, side, 0)
    for ax, policy in zip(axes, ("reference", "coverage", "refreshed")):
        ax.imshow(rgb, extent=extent)
        if policy != "reference":
            visible = np.zeros((side, side), dtype=bool)
            prediction = np.zeros_like(visible)
            for i in record[policy]["acquired"]:
                gy, gx = grid[i] * 16
                if gy >= y1 or gx >= x1 or gy + 16 <= y0 or gx + 16 <= x0:
                    continue
                ya, xa, yb, xb = max(gy, y0), max(gx, x0), min(gy + 16, y1), min(gx + 16, x1)
                sy, sx = slice(ya - y0, yb - y0), slice(xa - x0, xb - x0)
                visible[sy, sx] = True
                patch = np.unpackbits(bits[i]).reshape(16, 16)
                prediction[sy, sx] = patch[ya - gy:yb - gy, xa - gx:xb - gx]
            shade = np.zeros((side, side, 4))
            shade[..., :3] = .38
            shade[..., 3] = (~visible) * .47
            ax.imshow(shade, extent=extent, interpolation="nearest")
            if prediction.any() and not prediction.all():
                ax.contour(prediction, [.5], colors=["#ffbd27"], linewidths=1.25, extent=extent, origin="upper")
        ax.contour(gt, [.5], colors=["#0b6955"], linewidths=.95, extent=extent, origin="upper")
        ax.set(xlim=(0, side), ylim=(side, 0), title="Reference" if policy=="reference" else NAMES[policy] + " 10%")
        ax.axis("off")
    axes[0].plot([8, 8 + 250/8], [side - 10]*2, color="black", lw=2)
    axes[0].text(8, side - 13, "250 µm", fontsize=7, color="black", bbox=dict(facecolor="white", alpha=.75, edgecolor="none", pad=1))
    handles = [Line2D([0], [0], color="#0b6955", label="Reference tumor"), Line2D([0], [0], color="#ffbd27", label="Predicted tumor"),
               Patch(facecolor=".55", alpha=.6, label="Unobserved at 20×")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=.13, top=.91, left=.01, right=.99, wspace=.045)
    for suffix in ("pdf", "png"):
        fig.savefig(EXTERNAL / f"observed_roi_example.{suffix}", dpi=210, bbox_inches="tight")
    plt.close(fig)
    return row.slide_id


def number(x, digits=3):
    return f"{float(x):.{digits}f}"


def signed(x):
    return f"{float(x):+.3f}"


def main():
    ext = json.loads((EXTERNAL / "result.json").read_text())
    dev = pd.read_csv(OUTPUT / "development_summary.csv").set_index(["role", "architecture", "trained", "view"])
    froc = pd.read_csv(EXTERNAL / "froc.csv").set_index("policy")
    ext_auc = pd.read_csv(EXTERNAL / "classification.csv").set_index(["regime", "policy", "head"])
    paired = pd.read_csv(EXTERNAL / "froc_paired.csv").set_index("second")
    sd = EXTERNAL / "segmentation"
    dice = pd.read_csv(sd / "per_slide.csv")
    segmentation = pd.read_csv(sd / "summary.csv").set_index("policy")
    ds = pd.read_csv(sd / "paired.csv").set_index("second")
    control = pd.read_csv(EXTERNAL / "controls/paired.csv").set_index(["measure", "control"])
    decision = json.loads((OUTPUT / "development_decision.json").read_text())
    timing = pd.read_csv(OUTPUT / "raw_timing/paired.csv").pivot(index="slide_id", columns="policy", values="seconds")
    joint = pd.read_csv(EXTERNAL / "joint_timing/paired.csv").pivot(index="slide_id", columns="policy", values="seconds")
    comparison_figure(froc, dice)
    example = example_figure()
    macros = {}
    def macro(key, value):
        macros[key] = str(value)

    for policy, stem in (("refreshed", "PMF"), ("coverage", "Coverage"), ("static", "Static"), ("full", "Full")):
        macro(stem + "FROC", number(froc.loc[policy, "froc"]))
        macro(stem + "Dice", number(segmentation.loc[policy, "whole_dice"]))
    def interval(row):
        return f"[{signed(row.lower95)}, {signed(row.upper95)}]"
    macro("FrocDelta", signed(paired.loc["coverage", "delta"]))
    macro("FrocCI", interval(paired.loc["coverage"]))
    macro("DiceDelta", signed(ds.loc["coverage", "mean_dice_delta"]))
    macro("DiceCI", interval(ds.loc["coverage"]))
    macro("DevDelta", signed(decision["delta_vs_coverage_clam"]))
    macro("DevCI", f"[{signed(decision['difference_ci95'][0])}, {signed(decision['difference_ci95'][1])}]")
    macro("Lesions", ext["eligible_lesions"])
    macro("PMFDetectorAUC", number(ext_auc.loc["mask7", "refreshed", "top3"].auroc))
    macro("ExampleSlide", example.replace("_", r"\_"))
    macro("RawFull", number(timing.full.median(), 2))
    macro("RawPMF", number(timing.refreshed.median(), 2))
    macro("RawCoverage", number(timing.coverage.median(), 2))
    macro("RawRatio", number((timing.full / timing.refreshed).median(), 2))
    macro("JointFull", number(joint.full.median(), 2))
    macro("JointPMF", number(joint.refreshed.median(), 2))
    macro("JointCoverage", number(joint.coverage.median(), 2))
    macro("JointRatio", number((joint.full / joint.refreshed).median(), 2))
    if paired.loc["coverage", "lower95"] > 0:
        phrase = "The paired external interval supported improved lesion detection over spatial coverage in this cohort."
    elif paired.loc["coverage", "upper95"] < 0:
        phrase = "Spatial coverage achieved higher lesion detection in the paired external comparison."
    else:
        phrase = "The paired external interval included zero, leaving the lesion-detection difference unresolved."
    macro("PrimaryInterpretation", phrase)
    for c, stem in (("no_morphology", "Ablation"), ("coarse", "Coarse")):
        macro(stem + "Effect", signed(control.loc["froc", c].delta))
        macro(stem + "CI", interval(control.loc["froc", c]))
    ablation = control.loc["froc", "no_morphology"]
    if ablation.lower95 > 0:
        interpretation = "The exploratory paired interval favored the morphology objective for lesion detection."
    elif ablation.upper95 < 0:
        interpretation = "The exploratory paired interval favored the field trained on evidence alone for lesion detection."
    else:
        interpretation = "The exploratory comparison leaves the additional lesion-detection value of the morphology objective unresolved."
    macro("AblationInterpretation", interpretation)
    b = ds.loc["coverage"]
    macro("DiceInterpretation", "The exploratory interval supported a gain in whole-slide Dice." if b.lower95 > 0 else
          "The exploratory interval supported lower whole-slide Dice." if b.upper95 < 0 else
          "The exploratory interval included zero for whole-slide Dice.")
    devrows = []
    for arch, policy, title in (("clam","coverage","Coverage + CLAM-SB"),("clam","static","Static PMF + CLAM-SB"),
                  ("clam","refreshed","Refreshed PMF + CLAM-SB"),("abmil","coverage","Coverage + gated ABMIL"),
                  ("abmil","refreshed","Refreshed PMF + gated ABMIL"),("clam","full","Full-scan CLAM-SB"),
                  ("abmil","full","Full-scan gated ABMIL")):
        first = dev.loc["dev54",arch,policy,policy]
        other = dev.loc["dev44",arch,policy,policy]
        devrows.append(" & ".join([title, "100" if policy == "full" else "10", number(first.auroc),
                                   number(first.auprc), number(other.auroc)]))
    macro("DevRows", r" \\ ".join(devrows))
    extrows = []
    for policy, name in NAMES.items():
        extrows.append(" & ".join([name, number(froc.loc[policy,"froc"]), number(segmentation.loc[policy,"whole_dice"]),
                number(segmentation.loc[policy,"normal_mean_fp_square_mm"]), number(ext_auc.loc["mask7",policy,"top3"].auroc),
                number(ext_auc.loc["mask7",policy,"clam"].auroc)]))
    macro("ExternalRows", r" \\ ".join(extrows))
    control_rows = []
    for c, title in (("coarse","Direct coarse-to-fine"),("no_morphology","Refreshed field without morphology loss")):
        control_rows.append(" & ".join([title] + [number(control.loc[m,c].comparator) for m in ("froc","whole_dice","auroc")]))
    macro("ControlRows", r" \\ ".join(control_rows))
    weakrows = []
    for arch, title in (("clam","CLAM-SB"), ("abmil","Gated ABMIL")):
        weakrows.append(" & ".join([title, number(ext_auc.loc["weak","coverage",arch].auroc),
                                   number(ext_auc.loc["weak","refreshed",arch].auroc),
                                   number(ext_auc.loc["mask7","full",arch].auroc)]))
    macro("WeakRows", r" \\ ".join(weakrows))
    percenter = pd.read_csv(EXTERNAL / "froc_centers.csv").pivot(index="center", columns="policy", values="froc")
    macro("CentersAhead", int((percenter.refreshed > percenter.coverage).sum()))
    macro("CentersTied", int(np.isclose(percenter.refreshed, percenter.coverage).sum()))
    (EXTERNAL / "manuscript_values.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + v + "}\n" for k, v in macros.items()))
    atomic_json(EXTERNAL / "report_inventory.json", {"example_slide": example, "example_rule":
                "lowest SHA256(example:slide_id) among external micro cases; crop centered on largest reference component",
                "figure_protocol": "All panel values are locked WSI results"})


if __name__ == "__main__":
    main()
