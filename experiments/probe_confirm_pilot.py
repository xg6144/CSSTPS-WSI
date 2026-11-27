"""Fast cache pilot comparing Direct 5x, Focus, and Probe-then-Confirm across 2%, 5%, 10% budgets."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.focus_selection import select_parents, select_within_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.probe_confirm import observe_probe_confirm
from pmf.whole_grid_field import child_slots
from .cam17_score import truth_at_tile_centers
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import STUDY
from .focus_rank_fit import linear
from .whole_grid_data import ROOT, manifest, normalize, statistics
from .whole_grid_field import load_field


OUT = ROOT / "runs/experiments/probe_confirm_pilot_v1"


def calibrate_threshold(models, stats, device, quantile: float = 0.99) -> float:
    """Compute normal-tile verifier logit quantile strictly from the 101 negative fit slides."""
    fit_df = manifest("fit")
    neg_df = fit_df[fit_df.binary_label.eq(0)]
    rng = np.random.default_rng(20261124)
    vals = []
    for row in neg_df.itertuples(index=False):
        with h5py.File(row.feature_path, "r") as h:
            n = len(h["high_features"])
            pick = np.sort(rng.choice(n, size=min(128, n), replace=False))
            feats = normalize(h["high_features"][pick], "high", stats)
            logits = linear(feats, models["verifier"]).cpu().numpy()
            vals.append(logits)
    all_vals = np.concatenate(vals)
    return float(np.quantile(all_vals, quantile))


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    stats = statistics(device)
    models = torch.load(STUDY / "rankers.pt", weights_only=True, map_location=device)
    field = load_field("weak", device)

    thresh_999 = calibrate_threshold(models, stats, device, 0.999)
    thresh_9995 = calibrate_threshold(models, stats, device, 0.9995)
    print(f"Calibrated normal verifier thresholds: q999={thresh_999:.4f}, q9995={thresh_9995:.4f}", flush=True)

    dev = development().reset_index(drop=True)
    # Preload per-slide cached data once so all budgets/policies run in seconds.
    slide_cache = {}
    for row in dev.itertuples(index=False):
        with h5py.File(row.feature_path, "r") as h:
            low_raw = h["low_features"][:]
            high_raw = h["high_features"][:]
            grid = h["high_grid_rc"][:]
            low_rc = h["low_grid_rc"][:]
            parents = h["parent_indices"][:]
        low = normalize(low_raw, "low", stats)
        high = normalize(high_raw, "high", stats)
        high_scores = linear(high, models["verifier"]).cpu().numpy()
        direct_scores = linear(low, models["enriched_direct"]).cpu().numpy()
        focus_scores = linear(low, models["enriched_focus"]).cpu().numpy()
        slots = torch.as_tensor(child_slots(grid), device=device, dtype=torch.long)
        _, _, morph = field(low, torch.as_tensor(parents, device=device), slots, morphology=True)
        pmf_child = linear(morph, models["verifier"]).cpu().numpy()

        if row.stage == "negative":
            labels = np.zeros(len(grid), dtype=int)
            eligible = np.array([], dtype=int)
        else:
            labels, eligible = truth_at_tile_centers(row)

        slide_cache[row.slide_id] = dict(
            grid=grid, low_rc=low_rc, parents=parents, high_scores=high_scores,
            direct_scores=direct_scores, focus_scores=focus_scores, pmf_child=pmf_child,
            labels=labels, eligible=eligible,
        )

    budgets = (2, 5, 10)
    policies = (
        "direct",
        "focus",
        "pc_cap2_morton",
        "pc_cap2_pmf",
        "pc_cap4_morton",
        "pc_cap4_pmf",
    )

    summary_rows = []
    for budget in budgets:
        cases = {}
        reaches = {}
        for row in dev.itertuples(index=False):
            c = slide_cache[row.slide_id]
            grid, parents, low_rc = c["grid"], c["parents"], c["low_rc"]
            high_scores = c["high_scores"]

            def reveal(ids, hs=high_scores):
                return hs[ids]

            for pol in policies:
                if pol == "direct":
                    ids = np.concatenate(select_parents(grid, parents, c["direct_scores"], budget=budget))
                    sc = high_scores[ids]
                elif pol == "focus":
                    ids = np.concatenate(select_parents(grid, parents, c["focus_scores"], budget=budget))
                    sc = high_scores[ids]
                elif pol == "pc_cap2_morton":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, c["focus_scores"], None, reveal,
                        budget_percent=budget, probe_cap=2, confirm_threshold=thresh_9995,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "pc_cap2_pmf":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, c["focus_scores"], c["pmf_child"], reveal,
                        budget_percent=budget, probe_cap=2, confirm_threshold=thresh_9995,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "pc_cap4_morton":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, c["focus_scores"], None, reveal,
                        budget_percent=budget, probe_cap=4, confirm_threshold=thresh_9995,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "pc_cap4_pmf":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, c["focus_scores"], c["pmf_child"], reveal,
                        budget_percent=budget, probe_cap=4, confirm_threshold=thresh_9995,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                peaks = peak_indices(grid, ids, sc)
                cases[row.slide_id, pol] = match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"])
                reached = sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"])
                reaches[row.slide_id, pol] = (reached, len(c["eligible"]))

        for role, group in dev.groupby("role"):
            group = group.reset_index(drop=True)
            for pol in policies:
                recs = [cases[sid, pol] for sid in group.slide_id]
                curve = froc_weighted(froc_inputs(recs), np.ones((1, len(group)), dtype=np.float32))[0]
                froc = float(np.mean(curve))
                sens1 = float(curve[2])
                tot_reach = sum(reaches[sid, pol][0] for sid in group.slide_id)
                tot_les = sum(reaches[sid, pol][1] for sid in group.slide_id)
                summary_rows.append(dict(
                    budget=budget, role=role, policy=pol,
                    froc=round(froc, 4), sens_1fp=round(sens1, 4),
                    reached=f"{tot_reach}/{tot_les}",
                ))

    df = pd.DataFrame(summary_rows)
    df.to_csv(OUT / "summary.csv", index=False)
    print("\n=== Probe-then-Confirm Pilot (Existing Pooled PMF vs Direct/Focus) ===")
    for budget in budgets:
        print(f"\n--- Budget {budget}% ---")
        sub = df[df.budget == budget].pivot(index="policy", columns="role", values=["froc", "sens_1fp", "reached"])
        print(sub.to_string())


if __name__ == "__main__":
    main()
