"""Train and evaluate FP-Suppressed Spatial-Token PMF (suppressing verifier FPs on negative training slides)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import match_lesions, peak_indices
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from .anchored_readout import setup
from .cam17_score import truth_at_tile_centers
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import STUDY
from .focus_rank_fit import linear
from .replay_cam17plus_froc import weighted_sensitivity
from .spatial_pmf_train import compute_spatial_stats, load_slide_tensors
from .whole_grid_data import ROOT, manifest, normalize, statistics


OUT = ROOT / "runs/experiments/spatial_pmf_fpsup_v1"


def train_fpsup(
    name: str,
    fit_cache: list[tuple[bool, dict]],
    verifier_state: dict,
    device: torch.device,
    use_spatial_tokens: bool = True,
    use_slide_context: bool = True,
    morph_weight: float = 1.0,
    distill_weight: float = 1.0,
    epochs: int = 20,
    seed: int = 42,
):
    ckpt = OUT / f"{name}.pt"
    model = SpatialTokenPMF(
        use_spatial_tokens=use_spatial_tokens,
        use_slide_context=use_slide_context,
    ).to(device)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
        model.eval()
        return model

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(fit_cache))
        ep_morph, ep_dist, ep_par = 0.0, 0.0, 0.0
        for idx in order:
            is_neg, d = fit_cache[int(idx)]
            n = len(d["parents"])
            if n > 2048:
                # On positive slides: sample highest-evidence tiles; on negative slides: mine hardest verifier FPs!
                top_idx = torch.topk(d["teacher"], k=min(512, n)).indices
                rand_idx = torch.randint(0, n, (2048 - len(top_idx),), device=device)
                sel = torch.cat([top_idx, rand_idx])
            else:
                sel = torch.arange(n, device=device)

            p_sel = d["parents"][sel]
            s_sel = d["slots"][sel]
            s3_sel = d["s3"][p_sel, s_sel]
            s2_sel = d["s2"][p_sel, s_sel]
            target_h = d["high"][sel].float()

            # FP-Suppression: on confirmed negative slides (slide label = 0, zero masks),
            # clamp diagnostic targets to negative (-10.0) so the model does NOT learn to hunt verifier FPs!
            if is_neg:
                target_t = torch.full((len(sel),), -10.0, device=device)
            else:
                target_t = d["teacher"][sel].float().clamp(-10.0, 10.0)

            pred_m, child_l, parent_l = model(d["low"], d["low_rc"], p_sel, s_sel, low_s3=s3_sel, low_s2=s2_sel)

            loss = pred_m.new_zeros(())
            if morph_weight > 0:
                l_l1 = F.smooth_l1_loss(pred_m, target_h)
                l_cos = (1.0 - F.cosine_similarity(pred_m, target_h, dim=-1)).mean()
                l_morph = l_l1 + 0.5 * l_cos
                loss = loss + morph_weight * l_morph
                ep_morph += float(l_morph.detach())

            if distill_weight > 0:
                p_tgt = torch.sigmoid(target_t / 2.0)
                l_child = F.binary_cross_entropy_with_logits(child_l / 2.0, p_tgt) + 0.05 * F.smooth_l1_loss(child_l, target_t)

                m_par = len(d["low"])
                has_child = torch.zeros(m_par, dtype=torch.bool, device=device)
                has_child[d["parents"]] = True
                if is_neg:
                    par_target = torch.full((m_par,), -10.0, device=device)
                else:
                    par_target = torch.full((m_par,), -10.0, device=device)
                    par_target.scatter_reduce_(0, d["parents"], d["teacher"].float().clamp(-10.0, 10.0), reduce="amax", include_self=False)
                l_par = F.binary_cross_entropy_with_logits(parent_l[has_child] / 2.0, torch.sigmoid(par_target[has_child] / 2.0))
                loss = loss + distill_weight * (l_child + 0.5 * l_par)
                ep_dist += float(l_child.detach())
                ep_par += float(l_par.detach())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if (epoch + 1) in (1, 10, epochs):
            dt = time.perf_counter() - t0
            print(f"[{name}] ep {epoch+1:02d}/{epochs} ({dt:.1f}s) morph={ep_morph/len(fit_cache):.4f} child={ep_dist/len(fit_cache):.4f} par={ep_par/len(fit_cache):.4f}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    model.eval()
    return model


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda:0")
    stats = statistics(device)
    rankers = torch.load(STUDY / "rankers.pt", weights_only=True, map_location=device)
    verifier_state = rankers["verifier"]
    fit_df = manifest("fit")
    sp_stats = {k: torch.as_tensor(v, device=device) for k, v in compute_spatial_stats(fit_df).items()}

    print(f"Loading {len(fit_df)} fit slides to GPU...", flush=True)
    fit_cache = [
        (row.binary_label == 0, load_slide_tensors(row, stats, sp_stats, verifier_state, device))
        for row in fit_df.itertuples(index=False)
    ]

    specs = {
        "fpsup_full": dict(use_spatial_tokens=True, use_slide_context=True, morph_weight=1.0),
        "fpsup_no_spatial": dict(use_spatial_tokens=False, use_slide_context=True, morph_weight=1.0),
        "fpsup_no_context": dict(use_spatial_tokens=True, use_slide_context=False, morph_weight=1.0),
        "fpsup_no_morph": dict(use_spatial_tokens=True, use_slide_context=True, morph_weight=0.0),
    }
    variants = {
        name: train_fpsup(name, fit_cache, verifier_state, device, epochs=20, **kw)
        for name, kw in specs.items()
    }

    with torch.inference_mode():
        # Normal threshold calibration (strictly on 101 negative fit slides)
        neg_fit = fit_df[fit_df.binary_label.eq(0)]
        rng = np.random.default_rng(20261124)
        neg_logits = []
        for row in neg_fit.itertuples(index=False):
            with h5py.File(row.feature_path, "r") as h:
                n = len(h["high_features"])
                pick = np.sort(rng.choice(n, size=min(256, n), replace=False))
                neg_logits.append(linear(normalize(h["high_features"][pick], "high", stats), verifier_state).cpu().numpy())
        confirm_t = max(0.0, float(np.quantile(np.concatenate(neg_logits), 0.9999)))
        print(f"Confirm threshold: {confirm_t:.3f}", flush=True)

        dev_df = development().reset_index(drop=True)
        dev_data = {}
        morph_metrics = {k: [] for k in variants}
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
                mse = float(F.mse_loss(pred_m, d["high"].float()).item())
                cos = float(F.cosine_similarity(pred_m, d["high"].float(), dim=-1).mean().item())
                morph_metrics[name].append((mse, cos))

                # Use FP-suppressed child_l directly (no raw verifier(pred_m) FP harvesting!)
                c_score = child_l.cpu().numpy()
                max_c = torch.full((len(d["low"]),), -20.0, device=device)
                max_c.scatter_reduce_(0, d["parents"], child_l, reduce="amax", include_self=False)
                p_score = (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
                preds[name] = dict(child=c_score, parent=p_score)
            dev_data[row.slide_id] = dict(
                grid=d["grid_np"], low_rc=d["low_rc_np"], parents=d["parents_np"],
                high_scores=d["teacher"].cpu().numpy(),
                direct_p=direct_p, focus_p=focus_p, labels=labels, eligible=eligible, preds=preds,
            )

        print("\n=== Morphology Feature Prediction Quality (FP-Suppressed) ===")
        for name, vals in morph_metrics.items():
            print(f"  {name:20s}: MSE={np.mean([v[0] for v in vals]):.4f}, Cosine={np.mean([v[1] for v in vals]):.4f}")

        policies = ("direct", "focus", "fpsup_full_pc2", "fpsup_full_pc4", "fpsup_no_spatial_pc2", "fpsup_no_context_pc2", "fpsup_no_morph_pc2")
        summary_rows = []
        for budget in (1, 2, 5, 10):
            cases, reaches = {}, {}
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
                    elif pol == "fpsup_full_pc2":
                        p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["fpsup_full"]["parent"]
                        ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["fpsup_full"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                    elif pol == "fpsup_full_pc4":
                        p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["fpsup_full"]["parent"]
                        ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["fpsup_full"]["child"], reveal, budget_percent=budget, probe_cap=4, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                    elif pol == "fpsup_no_spatial_pc2":
                        p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["fpsup_no_spatial"]["parent"]
                        ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["fpsup_no_spatial"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                    elif pol == "fpsup_no_context_pc2":
                        p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["fpsup_no_context"]["parent"]
                        ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["fpsup_no_context"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                    elif pol == "fpsup_no_morph_pc2":
                        p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["fpsup_no_morph"]["parent"]
                        ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["fpsup_no_morph"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                    peaks = peak_indices(grid, ids, sc)
                    cases[row.slide_id, pol] = match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"])
                    reaches[row.slide_id, pol] = (sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]), len(c["eligible"]))

            print(f"\n================ Budget {budget}% (FP-Suppressed) ================")
            for label, group in [("dev44", dev_df[dev_df.role == "dev44"]), ("dev54", dev_df[dev_df.role == "dev54"]), ("combined78", dev_df)]:
                group = group.reset_index(drop=True)
                w = bootstrap_weights(group)
                base_recs = [cases[sid, "direct"] for sid in group.slide_id]
                base_froc = weighted_sensitivity(base_recs, w).mean(axis=1)
                base_r = sum(reaches[sid, "direct"][0] for sid in group.slide_id)
                tot_l = sum(reaches[sid, "direct"][1] for sid in group.slide_id)
                print(f"  [{label}] direct FROC={base_froc[0]:.4f} reach={base_r}/{tot_l} (1FP_thr={one_fp_threshold(base_recs):.2f})")
                for pol in ("focus", "fpsup_full_pc2", "fpsup_full_pc4", "fpsup_no_spatial_pc2", "fpsup_no_context_pc2", "fpsup_no_morph_pc2"):
                    recs = [cases[sid, pol] for sid in group.slide_id]
                    f = weighted_sensitivity(recs, w).mean(axis=1)
                    diff = f - base_froc
                    lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                    r = sum(reaches[sid, pol][0] for sid in group.slide_id)
                    sig = " **SIG**" if lo > 0 else ""
                    print(f"    {pol:22s}: FROC={f[0]:.4f}  delta={diff[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]  reach={r:2d}/{tot_l}  1FP_thr={one_fp_threshold(recs):.2f}{sig}")
                    summary_rows.append(dict(budget=budget, split=label, policy=pol, froc=f[0], delta=diff[0], lo95=lo, hi95=hi, reach=r, lesions=tot_l, thr_1fp=one_fp_threshold(recs)))

        pd.DataFrame(summary_rows).to_csv(OUT / "bootstrap_summary.csv", index=False)


if __name__ == "__main__":
    main()
