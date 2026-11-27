"""Verify the two development experiments and display their paired effects."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from .cam17plus_cohort import freeze, freeze_json
from .evidence_feedback import OUT, ROOT, ROUTES, verify_lock
from .evidence_feedback_score import main as score


def freeze_evaluator():
    files = [OUT/"protocol.json", OUT/"design.json", ROOT/"experiments/evidence_feedback_score.py",
        ROOT/"experiments/focus_rank_score.py", ROOT/"experiments/replay_cam17plus_froc.py",
        ROOT/"experiments/field_failure_attribution.py", ROOT/"pmf/lesion_evaluation.py"]
    freeze_json(OUT/"scoring_design.json",{str(f.relative_to(ROOT)):sha256_file(f) for f in files})


def figure(summary, paired):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), layout="constrained")
    left, right = axes
    roles = ("dev44","dev54")
    colors = ("#166675","#923c24")
    labels = ("35 slides", "43 slides")
    arms = ["static_verifier", "static_fused", "adaptive_verifier", "adaptive_fused"]
    for role, color, label in zip(roles, colors, labels):
        values = summary[summary.role.eq(role)].set_index("arm").loc[arms, "froc"]
        for i in (0,2):
            left.plot([i, i+1], values.iloc[i:i+2], "o-", color=color, lw=2,
                      label=label if not i else None)
    left.set(xticks=range(4), xticklabels=["Static\nverifier","Static\nfused","Adaptive\nverifier","Adaptive\nfused"],
             xlim=(-.25,3.25), ylim=(0, 1.02), ylabel="Lesion FROC", title="A   Same 10% high-resolution budget")
    left.legend(frameon=False, loc="lower left")
    comparisons = [("static_fused","static_verifier"), ("adaptive_fused","static_fused"),
                   ("adaptive_fused","shuffled_fused"), ("adaptive_fused","regional_feedback_fused")]
    for j,(role,color,label) in enumerate(zip(roles,colors,labels)):
        for i,(first,second) in enumerate(comparisons):
            rows = paired[paired.role.eq(role) & paired.metric.eq("froc") &
                          paired["first"].eq(first) & paired.second.eq(second)]
            row = rows.iloc[0]
            y = 3-i + (.10 if j == 0 else -.10)
            right.plot([row.lower95,row.upper95],[y,y],color=color,lw=1.8)
            right.scatter(row.delta,y,color=color,s=28,zorder=3)
    right.axvline(0, color="#7b7b7b", linestyle=":", zorder=0)
    right.set(yticks=[3,2,1,0],yticklabels=["Add pixel evidence\n(same observed tiles)",
              "Add feedback\n(same fused readout)","Real vs. shuffled\nfeedback",
              "With vs. without\nPMF morphology"],ylim=(-.45,3.45),xlabel="Paired FROC difference",
              title="B   Paired 95% bootstrap intervals")
    for ax in axes:
        ax.grid(axis="y", color="#bdc7c8", alpha=.4)
        ax.spines[["right","top"]].set_visible(False)
    fig.supxlabel("Each CAMELYON16 development subset contains 15 eligible lesions. Calibration used fit-normal tissue.", fontsize=9)
    for ext in ("png", "pdf"):
        fig.savefig(OUT/("evidence_feedback_results."+ext), dpi=175)
    plt.close(fig)


def report():
    verify_lock(OUT/"scoring_design.json")
    lock = json.loads((OUT/"evaluation.json").read_text())
    if lock["input_sha"] != sha256_file(OUT/"prediction_lock.json"):
        raise ValueError("Evaluation and prediction archives differ")
    for name,digest in lock["tables"].items():
        if digest != sha256_file(OUT/(name+".csv")):
            raise ValueError(f"Changed results for {name}")
    per = pd.read_csv(OUT/"per_slide.csv")
    summary = pd.read_csv(OUT/"summary.csv")
    paired = pd.read_csv(OUT/"paired.csv")
    foci = pd.read_csv(OUT/"paired_foci.csv")
    actions = per.groupby(["role","route"])[["reads","local_reads","across_regions","swapped","new_regions"]].sum().reset_index()
    actions["changed_percent"] = 100*actions.swapped/actions.reads
    freeze(OUT/"actions.csv", actions.to_csv(index=False).encode())
    for role, group in summary.groupby("role"):
        metrics = group.set_index("arm")
        if metrics.reads.nunique() != 1:
            raise ValueError("Unmatched budgets")
        for route in ROUTES:
            fields = ["reads","reached","small_reached","dice","observed_tumor_fraction","negative_fp_mm2"]
            np.testing.assert_array_equal(metrics.loc[route+"_fused",fields],metrics.loc[route+"_verifier",fields])
        for row in paired[paired.role.eq(role)].itertuples(index=False):
            np.testing.assert_allclose(row.delta, metrics.loc[row.first,row.metric]-metrics.loc[row.second,row.metric],atol=1e-7)
        for row in foci[foci.role.eq(role)&foci.subgroup.eq("all")].itertuples(index=False):
            assert row.gained-row.lost == metrics.loc[row.first,row.event]-metrics.loc[row.second,row.event]
    replay = pd.read_csv(OUT/"static_replay.csv")
    timing = pd.read_csv(OUT/"single_policy/timings.csv")
    if len(timing) != 4 or len(replay) != 2*lock["slides"]:
        raise ValueError("Incomplete raw replays")
    freeze_json(OUT/"verification.json",dict(slides=lock["slides"], observed_routes=lock["slides"]*len(ROUTES),
        slide_readout_combinations=lock["slides"]*len(ROUTES)*2, paired_effects=len(paired),
        static_reference_reads_per_route={r:int(g.reads.sum()) for r,g in replay.groupby("route")},
        max_archived_logit_error=float(replay.max_logit_difference.max()),
        archived_pixel_disagreements=int(replay.differing_mask_pixels.sum()), isolated_slides=len(timing),
        isolated_reads=int(timing.unique_raw_reads.sum()), action_table_sha256=sha256_file(OUT/"actions.csv")))
    figure(summary,paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze-evaluator","score","report"))
    args = parser.parse_args()
    if args.action == "freeze-evaluator":
        freeze_evaluator()
    elif args.action == "score":
        verify_lock(OUT/"scoring_design.json")
        with threadpool_limits(limits=2):
            score()
    else:
        report()
