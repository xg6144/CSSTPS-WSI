"""Build the CMPB author-review PDF and a portable source and results archive."""

from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs/pmf_cmpb"
RUNS = ROOT / "runs/experiments"
EXT = RUNS / "cam17_micro_field_v1"
DEV = RUNS / "first_lesion_v1"
COMP = RUNS / "pmf_component_localization_v1"
FRESH = RUNS / "cam17plus_frozen_comparison_v1"


def component_values():
    summary = pd.read_csv(COMP / "summary.csv").set_index("arm")
    effects = pd.read_csv(COMP / "paired.csv").set_index("contrast")
    rows = []
    for arm, group, search in (("scalar_static", "Diagnostic", "Static"),
                               ("scalar_refreshed", "Diagnostic", "Refreshed"),
                               ("morph_static", "Diagnostic + morphology", "Static"),
                               ("morph_refreshed", "Diagnostic + morphology", "Refreshed")):
        point = summary.loc[arm]
        rows.append(f"{group} & {search} & {int(point.reached)} & {point.sensitivity_at_1fp:.3f} & {point.froc:.3f}")
    commands = {"ComponentRows":r" \\ ".join(rows), "FullReached":str(int(summary.loc["morph_refreshed","reached"])),
                "ScalarReached":str(int(summary.loc["scalar_static","reached"]))}
    for prefix, contrast in (("Both","full_minus_both_disabled"), ("Interaction","interaction")):
        e = effects.loc[contrast]
        commands[prefix+"Delta"] = "$" + format(e.froc_delta, "+.3f") + "$"
        commands[prefix+"CI"] = "$" + f"[{e.lower95:.3f}, {e.upper95:.3f}]" + "$"
    return "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key, value in commands.items())


def fresh_values():
    values = pd.read_csv(FRESH / "summary.csv").pivot(index="metric", columns="policy", values="value")
    paired = pd.read_csv(FRESH / "paired.csv").set_index("metric")
    cases = pd.read_csv(FRESH / "per_slide.csv").groupby("policy")
    locked = json.loads((FRESH / "prediction_lock.json").read_text())
    verification = json.loads((FRESH / "verification.json").read_text())
    rows = []
    for metric, label in (("lesion_froc", "Lesion FROC"), ("sensitivity_1fp", "Sensitivity at 1 FP/slide"),
                          ("lesion_reach", "Lesions reached (fraction)"), ("whole_slide_dice", "Whole-slide Dice"),
                          ("negative_fp_mm2", "Negative-slide FP area (mm$^2$)"),
                          ("detector_slide_auroc", "Detector slide AUROC")):
        v, e = values.loc[metric], paired.loc[metric]
        rows.append(f"{label} & {v.refreshed:.3f} & {v.coarse:.3f} & "
                    rf"\({e.delta:+.3f}\) \([{e.lower95:+.3f},{e.upper95:+.3f}]\)")
    e = paired.loc["lesion_froc"]
    commands = {"FreshRows": r" \\ ".join(rows), "FreshPMF": f"{values.loc['lesion_froc','refreshed']:.3f}",
                "FreshDirect": f"{values.loc['lesion_froc','coarse']:.3f}", "FreshDelta": rf"\({e.delta:+.3f}\)",
                "FreshCI": rf"\([{e.lower95:+.3f},{e.upper95:+.3f}]\)",
                "FreshLesions": str(verification["eligible_lesions"]),
                "FreshHigh": f"{locked['observed_20x_tiles_per_arm']:,}", "FreshCandidates": f"{locked['candidate_tiles']:,}",
                "FreshReachedPMF": str(cases.reached.sum()["refreshed"]),
                "FreshReachedDirect": str(cases.reached.sum()["coarse"])}
    return "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in commands.items())


def plot_direct_comparison(path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    curves = pd.read_csv(FRESH / "froc_curves.csv")
    first = pd.read_csv(EXT / "controls/paired.csv").query("measure == 'froc' and control == 'coarse'").iloc[0]
    test = pd.read_csv(FRESH / "paired.csv").set_index("metric").loc["lesion_froc"]
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 2.65), layout="constrained")
        for policy, name, color, marker, style in (("refreshed", "PMF", "#005D69", "o", "-"),
                ("coarse", "Direct 5×", "#93411F", "s", "--")):
            arm = curves[curves.policy.eq(policy)]
            left.plot(arm.fp_per_slide, arm.sensitivity, style, marker=marker, markersize=4,
                      linewidth=1.5, color=color, label=name)
        left.set_xscale("log", base=2)
        left.set_xticks([.25, .5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"])
        left.set(xlabel="False positives per slide", ylabel="Lesion sensitivity", ylim=(0, 1.02))
        left.set_title("Held-out test slides", loc="left", fontweight="bold", fontsize=10)
        left.legend(frameon=False, fontsize=8)
        right.axvline(0, color="#686868", linewidth=1, linestyle=":")
        for y, row in ((1, first), (0, test)):
            right.plot([row.lower95, row.upper95], [y, y], color="#005D69", linewidth=1.7, marker="|")
            right.plot(row.delta, y, "o", color="#005D69", markersize=5)
        right.set_yticks([1, 0], ["First cohort\n34 slides", "Test cohort\n54 slides"])
        right.set(ylim=(-.5, 1.5), xlabel="FROC difference (PMF minus direct 5×)")
        right.set_title("Paired differences with 95% intervals", loc="left", fontweight="bold", fontsize=10)
        right.xaxis.set_major_locator(MaxNLocator(nbins=5))
        fig.savefig(path)
        plt.close(fig)


def build():
    if any(len(line) > 85 for line in (DOC / "highlights.txt").read_text().splitlines()):
        raise ValueError("Highlights exceed the selected 85-character format")
    with TemporaryDirectory(dir=DOC) as temp:
        stage = Path(temp)
        for name in ("manuscript.tex", "highlights.txt"):
            shutil.copy2(DOC / name, stage / name)
        shutil.copy2(EXT / "manuscript_values.tex", stage / "manuscript_values.tex")
        (stage / "component_values.tex").write_text(component_values())
        (stage / "fresh_values.tex").write_text(fresh_values())
        (stage / "figures").mkdir()
        plot_direct_comparison(stage / "figures/direct_selection.pdf")
        for name, path in (("lesion_comparison.pdf",EXT / "lesion_comparison.pdf"),
                           ("observed_roi_example.pdf",EXT / "observed_roi_example.pdf"),
                           ("development_budget.pdf",DEV / "results.pdf")):
            shutil.copy2(path, stage / "figures" / name)
        sections = {
            "cam16_classification":(RUNS / "whole_grid_field_v1",
                ("protocol.json","development_summary.csv","development_paired.csv","tile_reach_summary.csv")),
            "cam17_localization":(EXT,("protocol.json","controls_protocol.json","segmentation_protocol.json",
                "result.json","froc.csv","froc_centers.csv","froc_paired.csv","classification.csv",
                "classification_paired.csv","per_slide_lesions.csv","segmentation/summary.csv","segmentation/paired.csv",
                "controls/paired.csv","joint_timing_protocol.json","joint_timing/paired.csv")),
            "cam16_followup":(DEV,("protocol.json","detection_summary.csv","detection_paired.csv","dense_summary.csv",
                "dense_paired.csv","first_hits_per_lesion.csv","observed_tumor_area.csv","verification.json")),
            "cam17_component_followup":(COMP,("protocol.json","summary.csv","paired.csv","prediction_lock.json")),
            "cam17plus_test":(FRESH, ("protocol.json","cohort.csv","eligibility.json","design_lock.json",
                "inference_lock.json","scoring_source.json","download.json","prediction_lock.json","per_slide.csv",
                "matches.json","summary.csv","paired.csv","froc_curves.csv","verification.json","reference_check.json",
                "reference_alignment.csv","reference_native_alignment.csv","first_cohort_reference_sensitivity.csv")),
        }
        for section, (folder, names) in sections.items():
            for name in names:
                dest = stage / "results" / section / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(folder / name, dest)
        prediction_files = json.loads((FRESH / "prediction_lock.json").read_text())["files"]
        for name, expected in prediction_files.items():
            dest = stage / "results/cam17plus_test" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(FRESH / name, dest)
            if sha256(dest.read_bytes()).hexdigest() != expected:
                raise ValueError("Raw prediction archive differs from the scoring lock")
        cohort = pd.read_csv(EXT / "cohort.csv")[["slide_id","subject","center","stage","image_md5"]]
        cohort.to_csv(stage / "results/cam17_localization/cohort.csv",index=False)
        shutil.copyfile(Path(__file__).with_name("pmf_component_localization.py"),
                        stage / "results/cam17_component_followup/pmf_component_localization.py")
        for name in ("cam17plus_cohort.py", "cam17plus_predict.py", "cam17plus_score.py", "cam17plus_reference_check.py"):
            shutil.copyfile(Path(__file__).with_name(name), stage / "results/cam17plus_test" / name)
        shutil.copyfile(Path(__file__).with_name("replay_cam17plus_froc.py"), stage / "replay_froc.py")
        (stage / "README.txt").write_text(
            "Predictive morphology fields for detecting lymph node micrometastases with limited high-resolution sampling\n\n"
            "This is the source and results package for author review. From this folder, run pdflatex manuscript.tex twice. "
            "TeX Live with elsarticle, lmodern, microtype, amsmath, booktabs and hyperref was used to build the PDF.\n\n"
            "The CAMELYON17 primary comparison used the original seven-mask detector and original dense decoder. "
            "In the research repository the raw inference options for this version are --policy refreshed "
            "--budget-percent 10 --detector original --decoder original. The hard-negative reranker and adapted dense "
            "head were assessed on the CAMELYON16 development subsets. A retrospective component comparison reused "
            "the previously scored CAMELYON17 challenge groups. Its 34 slide records were sealed together before computing the "
            "additional result. Its analysis script uses the study repository, locally prepared features and fitted "
            "checkpoints. Public case IDs, source-image digests and paired results are included for verification.\n\n"
            "The subsequent 54-slide comparison used disjoint CAMELYON17 official test images with CAMELYON+ references "
            "(https://doi.org/10.57760/sciencedb.16442). The original archive uses patient numbers for artificial "
            "challenge groups. To independently reproduce all six FROC operating points and the 10,000-resample primary "
            "paired interval from lesion scores, run python replay_froc.py results/cam17plus_test (requires NumPy). "
            "The predictions subfolder contains the 108 sealed NPZs with acquisition indices, point detections and "
            "8-micron foreground predictions on acquired tiles. "
            "The cam17plus analysis scripts in that folder use the research repository for raw-image preparation, "
            "inference, scoring and an exploratory first-cohort reference sensitivity analysis.\n\n"
            "The PDF contains the research text. Author details and institutional declarations are pending investigator review.\n")
        for _ in range(2):
            subprocess.run(["pdflatex","-halt-on-error","-interaction=batchmode","manuscript.tex"],
                           cwd=stage, check=True, stdout=subprocess.DEVNULL)
        messages = (stage / "manuscript.log").read_text().splitlines()
        issues = [line for line in messages if any(term in line for term in
                  ("undefined references","undefined citations","multiply defined","Overfull \\hbox"))]
        if issues:
            raise ValueError("\n".join(issues))
        members = sorted(p for p in stage.rglob("*") if p.is_file() and p.suffix not in (".aux",".out",".log",".spl"))
        digests = {p.relative_to(stage).as_posix():sha256(p.read_bytes()).hexdigest() for p in members}
        zipped = stage / "source_and_results.zip"
        with ZipFile(zipped,"w",compression=ZIP_DEFLATED,compresslevel=6) as archive:
            for path in members:
                archive.write(path, path.relative_to(stage))
            archive.writestr("SHA256SUMS", "".join(f"{digest}  {name}\n" for name,digest in digests.items()))
        with ZipFile(zipped) as archive:
            if archive.testzip() or any(sha256(archive.read(name)).hexdigest()!=digest for name,digest in digests.items()):
                raise ValueError("Source archive failed verification")
        for name in ("manuscript_values.tex","component_values.tex","fresh_values.tex","manuscript.pdf","source_and_results.zip"):
            os.replace(stage / name, DOC / name)
        (DOC / "figures").mkdir(exist_ok=True)
        for path in (stage / "figures").iterdir():
            os.replace(path,DOC / "figures" / path.name)
        print(f"Verified {len(members)} archived files")


if __name__ == "__main__":
    build()
