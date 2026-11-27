"""Check the paired scores, quantify freedom to choose tiles, and plot the completed comparison."""

import json
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pmf.encoder import sha256_file
from pmf.lesion_search import round_sizes
from .cam17plus_cohort import XMLS, freeze, freeze_json
from .focus_rank_breadth import OUT as BREADTH, exchangeable
from .focus_rank_cohort import ROOT, STUDY
from .focus_rank_predict import PREDS
from .focus_rank_score import reference


def describe_external_misses():
    """Attribute the primary arm's errors after scoring, without refitting a threshold."""
    lesions = pd.read_csv(STUDY/"per_lesion.csv")
    primary = lesions[lesions.role.eq("external") & lesions.arm.eq("enriched_focus_pmf")]
    cohort = pd.read_csv(STUDY/"external_cohort.csv").set_index("slide_id")
    records = []
    with ZipFile(XMLS) as archive:
        for sid, foci in primary.groupby("slide_id"):
            with np.load(PREDS/(sid+".npz")) as z:
                grid, ids = z["grid"], z["enriched_focus_pmf"]
                row = cohort.loc[sid]
                meta = json.loads(z["metadata"].item())
                _, labels, eligible, _ = reference(row, grid, meta, archive)
            np.testing.assert_array_equal(sorted(foci.component), sorted(eligible))
            _, parents = np.unique(grid//4, axis=0, return_inverse=True)
            rounds = np.split(ids, np.cumsum(round_sizes(len(grid), 10))[:-1])
            # The first round is uniform. Later rounds reserve their first fifth for coverage.
            by_risk = np.concatenate([batch[len(batch)//5:] for batch in rounds[1:]])
            for focus in foci.itertuples(index=False):
                candidates = np.flatnonzero(labels == focus.component)
                available = np.unique(parents[candidates])
                observed = int((labels[ids] == focus.component).sum())
                if observed != focus.observed_centers:
                    raise ValueError(f"Disagreement with sealed reach for {sid}, focus {focus.component}")
                records.append(dict(slide_id=sid, component=focus.component, area_mm2=focus.area_mm2,
                    small=focus.small, candidate_centers=len(candidates), candidate_regions=len(available),
                    visited_regions=len(np.intersect1d(available, parents[ids])),
                    risk_selected_regions=len(np.intersect1d(available, parents[by_risk])),
                    observed_centers=observed, peak=focus.peak, detected_1fp=focus.detected_1fp))
    table = pd.DataFrame(records)
    table["outcome"] = np.select(
        [table.detected_1fp, table.peak.notna(), table.observed_centers.gt(0), table.candidate_centers.gt(0)],
        ["detected", "peak_below_operating_point", "no_matching_peak", "candidate_not_observed"],
        default="no_candidate_in_grid")
    freeze(STUDY/"external_focus_attribution.csv", table.to_csv(index=False).encode())


def verify():
    checks = json.loads((STUDY/"evaluation.json").read_text())
    for name, digest in checks["files"].items():
        if sha256_file(STUDY/(name+".csv")) != digest:
            raise ValueError(f"Changed metric table {name}")
    summary = pd.read_csv(STUDY/"summary.csv")
    interim = STUDY/"development_checked.csv"
    if interim.is_file():
        preview = pd.read_csv(interim).sort_values(["role","arm"]).reset_index(drop=True)
        final = summary[summary.role.ne("external")].sort_values(["role","arm"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(preview,final,rtol=1e-7,atol=1e-8)
    slides = pd.read_csv(STUDY/"per_slide.csv")
    foci = pd.read_csv(STUDY/"per_lesion.csv")
    pairs = pd.read_csv(STUDY/"paired.csv")
    roles = slides.drop_duplicates("slide_id").set_index("slide_id").role
    rows = []
    replayed_slides = replayed_tiles = 0
    for sid, role in roles.items():
        with np.load(PREDS/(sid+".npz")) as z:
            if role != "external":
                legacy = ROOT/"runs/experiments/pmf_failure_20261124/development_predictions"/(sid+".npz")
                with np.load(legacy) as previous:
                    np.testing.assert_array_equal(previous["coarse_ids"],z["original_direct"])
                replayed_slides += 1
                replayed_tiles += len(z["original_direct"])
            for panel in ("original","enriched"):
                direct, focus, local = (z[panel+"_"+key] for key in ("direct","focus","focus_pmf"))
                room = exchangeable(z["grid"], focus)
                changed = len(np.setdiff1d(local,focus))
                if changed > room:
                    raise ValueError("More swaps than allowed by regional quotas")
                rows.append(dict(role=role,panel=panel,slide_id=sid,reads=len(focus),
                    parent_rank_swaps=len(np.setdiff1d(focus,direct)),child_swaps=changed,child_swap_limit=room))
    counts = pd.DataFrame(rows).groupby(["role","panel"]).sum(numeric_only=True).reset_index()
    counts["child_swaps_percent"] = 100*counts.child_swaps/counts.reads
    counts["child_swap_limit_percent"] = 100*counts.child_swap_limit/counts.reads
    freeze(STUDY/"allocation.csv",counts.to_csv(index=False).encode())
    for row in summary.itertuples(index=False):
        part = foci[(foci.role == row.role)&(foci.arm == row.arm)]
        slide = slides[(slides.role == row.role)&(slides.arm == row.arm)]
        np.testing.assert_allclose([part.reached.sum(),part.detected_1fp.sum(),(part.small&part.reached).sum(),
            slide[slide.stage.eq("negative")].fp_mm2.mean(),slide.dice.mean(),slide.reads.sum()],
            [row.reached,row.detected_1fp,row.small_reached,row.negative_fp_mm2,row.dice,row.reads],atol=1e-8)
    for p in pairs.itertuples(index=False):
        role = summary[summary.role == p.role].set_index("arm")
        np.testing.assert_allclose(role.loc[p.first,p.metric]-role.loc[p.second,p.metric],p.delta,atol=1e-7)
    cap = pd.read_csv(BREADTH/"summary.csv")
    for row in cap[cap.arm.isin(["standard","standard_pmf"])].itertuples(index=False):
        source = "enriched_focus" if row.arm == "standard" else "enriched_focus_pmf"
        ref = summary[(summary.role == row.role)&(summary.arm == source)].iloc[0]
        np.testing.assert_allclose([row.froc,row.negative_fp_mm2,row.reach,row.dice,row.observed_tumor_fraction],
            ref[["froc","negative_fp_mm2","reach","dice","observed_tumor_fraction"]].to_numpy(float),atol=1e-7)
    freeze_json(STUDY/"report_verification.json",dict(slides=len(roles),paired_effects_checked=len(pairs),
        raw_trajectories=checks["policy_traces"],verified_reference_replays=4,
        archived_direct_slides_reproduced=replayed_slides,archived_direct_tiles_in_exact_order=replayed_tiles,
        allocation_sha256=sha256_file(STUDY/"allocation.csv")))
    return summary,pairs,cap


def plot(summary, pairs, cap):
    fig, axes = plt.subplots(1,3,figsize=(12.7,4.7),layout="constrained")
    roles = ("dev44","dev54","external")
    labels = ("Development, 35 WSI","Development, 43 WSI","External, 22 WSI")
    colors = ("#22547c","#ae5c27","#277359")
    arms = ("enriched_direct","enriched_focus","enriched_focus_pmf")
    ticks = ("Direct 5×","Focus rank","Focus rank\n+ PMF")
    ax = axes[0]
    for role,label,color in zip(roles,labels,colors):
        group = summary[summary.role == role].set_index("arm").loc[list(arms)]
        ax.plot(range(3),group.froc,"o-",label=label,color=color,linewidth=1.8)
    ax.set(xticks=range(3),xticklabels=ticks,ylabel="Lesion FROC",ylim=(0,1),
           title="A   Fixed 10% observation budget")
    ax.legend(frameon=False,fontsize=8,loc="lower left")
    ax = axes[1]
    subset = pairs[(pairs.metric == "froc") & (pairs.role == "external") & pairs["first"].eq("enriched_focus_pmf")]
    labels = ("Parent and\nchild change","Child change\nonly")
    for i,b in enumerate(("enriched_direct","enriched_focus")):
        row=subset[subset.second == b].iloc[0]
        ax.plot([row.lower95,row.upper95],[i,i],color="#277359",linewidth=2)
        ax.scatter(row.delta,i,color="#277359",s=38,zorder=3)
    ax.axvline(0,color="#666",linestyle=":",linewidth=1)
    ax.set(yticks=[0,1],yticklabels=labels,ylim=(-.65,1.65),xlabel="Paired difference in FROC",
           title="B   External 95% intervals")
    ax = axes[2]
    for role,label,color in zip(roles[:2],("35 WSI","43 WSI"),colors):
        g=cap[cap.role == role].set_index("arm").loc[["standard","cap4"]]
        ax.plot([0,1],100*g.exchanged/g.reads,"o-",label=label,color=color)
    ax.set(xticks=[0,1],xticklabels=["Original region\nallocation","Up to four reads\nbefore moving on¹"],
           xlim=(-.15,1.15),ylabel="20× selections changed by PMF (%)",ylim=(0,None),
           title="C   Within-region choices")
    ax.legend(frameon=False,fontsize=8)
    for ax in axes:
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
    fig.supxlabel("¹ Coverage reads are always honored. The capped allocation was tested only on development slides.",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(STUDY/("focus_rank_results."+ext),dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot(*verify())
    describe_external_misses()
