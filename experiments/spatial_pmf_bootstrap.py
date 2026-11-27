"""Paired bootstrap CI and FP/TP diagnostic for Spatial-Token PMF + Probe-then-Confirm."""

from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from .anchored_readout import setup
from .cam17_score import truth_at_tile_centers
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import STUDY
from .focus_rank_fit import linear
from .replay_cam17plus_froc import weighted_sensitivity
from .spatial_pmf_train import OUT, compute_spatial_stats, load_slide_tensors, train_variant
from .whole_grid_data import manifest, normalize, statistics


def main():
    device = setup(42, "cuda:0")
    stats = statistics(device)
    rankers = torch.load(STUDY / "rankers.pt", weights_only=True, map_location=device)
    verifier_state = rankers["verifier"]
    fit_df = manifest("fit")
    sp_stats = {k: torch.as_tensor(v, device=device) for k, v in compute_spatial_stats(fit_df).items()}

    # Load the 3 already-trained checkpoints + train 1 more ablation (no_context, spatial_only) if needed.
    fit_cache = None
    variants = {}
    specs = {
        "st_pmf_full": dict(use_spatial_tokens=True, use_slide_context=True, morph_weight=1.0),
        "st_pmf_no_spatial": dict(use_spatial_tokens=False, use_slide_context=True, morph_weight=1.0),
        "st_pmf_no_context": dict(use_spatial_tokens=True, use_slide_context=False, morph_weight=1.0),
        "st_pmf_no_morph": dict(use_spatial_tokens=True, use_slide_context=True, morph_weight=0.0),
    }
    for name, kw in specs.items():
        ckpt = OUT / f"{name}.pt"
        if ckpt.exists():
            m = SpatialTokenPMF(use_spatial_tokens=kw["use_spatial_tokens"], use_slide_context=kw["use_slide_context"]).to(device)
            m.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
            m.eval()
            variants[name] = m
        else:
            if fit_cache is None:
                fit_cache = [load_slide_tensors(row, stats, sp_stats, verifier_state, device) for row in fit_df.itertuples(index=False)]
            variants[name] = train_variant(name, fit_cache, verifier_state, device, epochs=20, **kw)

    # Normal threshold calibration (strictly on 101 negative fit slides)
    with torch.inference_mode():
        _run_eval(variants, verifier_state, rankers, fit_df, stats, sp_stats, device)


def _run_eval(variants, verifier_state, rankers, fit_df, stats, sp_stats, device):
    neg_fit = fit_df[fit_df.binary_label.eq(0)]
    rng = np.random.default_rng(20261124)
    neg_logits = []
    for row in neg_fit.itertuples(index=False):
        with h5py.File(row.feature_path, "r") as h:
            n = len(h["high_features"])
            pick = np.sort(rng.choice(n, size=min(256, n), replace=False))
            neg_logits.append(linear(normalize(h["high_features"][pick], "high", stats), verifier_state).cpu().numpy())
    confirm_t = max(0.0, float(np.quantile(np.concatenate(neg_logits), 0.9999)))

    dev_df = development().reset_index(drop=True)
    dev_data = {}
    for row in dev_df.itertuples(index=False):
        d = load_slide_tensors(row, stats, sp_stats, verifier_state, device)
        direct_p = linear(d["low"], rankers["enriched_direct"]).cpu().numpy()
        focus_p = linear(d["low"], rankers["enriched_focus"]).cpu().numpy()
        if row.stage == "negative":
            labels, eligible = np.zeros(len(d["grid_np"]), dtype=int), np.array([], dtype=int)
        else:
            labels, eligible = truth_at_tile_centers(row)
        preds = {}
        for name, net in variants.items():
            pred_m, child_l, parent_l = net(d["low"], d["low_rc"], d["parents"], d["slots"], low_s3=d["s3"], low_s2=d["s2"])
            m_logit = linear(pred_m, verifier_state)
            c_score = child_l.cpu().numpy() if "no_morph" in name else (0.5 * child_l + 0.5 * m_logit).cpu().numpy()
            max_c = torch.full((len(d["low"]),), -20.0, device=device)
            max_c.scatter_reduce_(0, d["parents"], torch.as_tensor(c_score, device=device), reduce="amax", include_self=False)
            p_score = (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
            preds[name] = dict(child=c_score, parent=p_score)
        dev_data[row.slide_id] = dict(
            grid=d["grid_np"], low_rc=d["low_rc_np"], parents=d["parents_np"],
            high_scores=d["teacher"].cpu().numpy(),
            direct_p=direct_p, focus_p=focus_p, labels=labels, eligible=eligible, preds=preds,
        )

    policies = ("direct", "focus", "st_pmf_pc2", "st_pmf_pc4", "no_spatial_pc2", "no_context_pc2", "no_morph_pc2")
    for budget in (1, 2, 5, 10):
        cases = {}
        for row in dev_df.itertuples(index=False):
            c = dev_data[row.slide_id]
            grid, parents, low_rc, hs = c["grid"], c["parents"], c["low_rc"], c["high_scores"]
            reveal = lambda ids, scores=hs: scores[ids]
            for pol in policies:
                if pol == "direct":
                    ids = np.concatenate(select_parents(grid, parents, c["direct_p"], budget=budget))
                    sc = hs[ids]
                elif pol == "focus":
                    ids = np.concatenate(select_parents(grid, parents, c["focus_p"], budget=budget))
                    sc = hs[ids]
                elif pol == "st_pmf_pc2":
                    p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["st_pmf_full"]["parent"]
                    ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["st_pmf_full"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                elif pol == "st_pmf_pc4":
                    p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["st_pmf_full"]["parent"]
                    ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["st_pmf_full"]["child"], reveal, budget_percent=budget, probe_cap=4, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                elif pol == "no_spatial_pc2":
                    p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["st_pmf_no_spatial"]["parent"]
                    ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["st_pmf_no_spatial"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                elif pol == "no_context_pc2":
                    p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["st_pmf_no_context"]["parent"]
                    ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["st_pmf_no_context"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                elif pol == "no_morph_pc2":
                    p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["st_pmf_no_morph"]["parent"]
                    ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["st_pmf_no_morph"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                peaks = peak_indices(grid, ids, sc)
                cases[row.slide_id, pol] = match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"])

        print(f"\n================ Budget {budget}% ================")
        # Evaluate on combined dev (78 slides, 30 lesions) AND per-split paired bootstrap vs direct!
        for label, group in [("dev44", dev_df[dev_df.role == "dev44"]), ("dev54", dev_df[dev_df.role == "dev54"]), ("combined78", dev_df)]:
            group = group.reset_index(drop=True)
            w = bootstrap_weights(group)
            base_recs = [cases[sid, "direct"] for sid in group.slide_id]
            base_froc = weighted_sensitivity(base_recs, w).mean(axis=1)
            print(f"  [{label}] direct FROC={base_froc[0]:.4f} (1FP_thr={one_fp_threshold(base_recs):.2f})")
            for pol in ("focus", "st_pmf_pc2", "st_pmf_pc4", "no_spatial_pc2", "no_context_pc2", "no_morph_pc2"):
                recs = [cases[sid, pol] for sid in group.slide_id]
                f = weighted_sensitivity(recs, w).mean(axis=1)
                diff = f - base_froc
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                sig = " **SIG**" if lo > 0 else ""
                print(f"    {pol:16s}: FROC={f[0]:.4f}  delta={diff[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]  1FP_thr={one_fp_threshold(recs):.2f}{sig}")


if __name__ == "__main__":
    main()
