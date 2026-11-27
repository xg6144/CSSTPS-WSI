"""Train and evaluate Spatial-Token PMF (ST-PMF) with ablations on CAMELYON16 development slides."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots
from .anchored_readout import setup
from .cam17_score import truth_at_tile_centers
from .extract_spatial_low import OUT as SPATIAL_DIR
from .field_verifier_pilot import development
from .focus_rank_cohort import STUDY
from .focus_rank_fit import linear
from .whole_grid_data import ROOT, manifest, normalize, statistics


OUT = ROOT / "runs/experiments/spatial_pmf_v1"


def compute_spatial_stats(fit_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute per-channel mean/std of 5x spatial tokens strictly on the 172 fit slides."""
    stats_path = OUT / "spatial_stats.npz"
    if stats_path.exists():
        with np.load(stats_path) as z:
            return {k: z[k] for k in z.files}
    s2_sum = np.zeros(384, dtype=np.float64)
    s2_sq = np.zeros(384, dtype=np.float64)
    s3_sum = np.zeros(768, dtype=np.float64)
    s3_sq = np.zeros(768, dtype=np.float64)
    count = 0
    for row in fit_df.itertuples(index=False):
        with h5py.File(SPATIAL_DIR / f"{row.slide_id}.h5", "r") as h:
            s2 = h["low_spatial_s2"][:].reshape(-1, 384).astype(np.float64)
            s3 = h["low_spatial_s3"][:].reshape(-1, 768).astype(np.float64)
        s2_sum += s2.sum(0)
        s2_sq += (s2 * s2).sum(0)
        s3_sum += s3.sum(0)
        s3_sq += (s3 * s3).sum(0)
        count += len(s2)
    s2_mean = (s2_sum / count).astype(np.float32)
    s2_std = np.sqrt(np.maximum(s2_sq / count - s2_mean**2, 1e-6)).astype(np.float32)
    s3_mean = (s3_sum / count).astype(np.float32)
    s3_std = np.sqrt(np.maximum(s3_sq / count - s3_mean**2, 1e-6)).astype(np.float32)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(stats_path, s2_mean=s2_mean, s2_std=s2_std, s3_mean=s3_mean, s3_std=s3_std)
    return dict(s2_mean=s2_mean, s2_std=s2_std, s3_mean=s3_mean, s3_std=s3_std)


def load_slide_tensors(row, stats, sp_stats, verifier_state, device):
    with h5py.File(row.feature_path, "r") as h:
        low_raw = h["low_features"][:]
        high_raw = h["high_features"][:]
        low_rc = h["low_grid_rc"][:]
        high_rc = h["high_grid_rc"][:]
        parents = h["parent_indices"][:]
    with h5py.File(SPATIAL_DIR / f"{row.slide_id}.h5", "r") as sh:
        s2_raw = sh["low_spatial_s2"][:]
        s3_raw = sh["low_spatial_s3"][:]

    low = normalize(low_raw, "low", stats)
    high = normalize(high_raw, "high", stats)
    s2 = ((torch.as_tensor(s2_raw, device=device).float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).half()
    s3 = ((torch.as_tensor(s3_raw, device=device).float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).half()
    slots = torch.as_tensor(child_slots(high_rc), device=device, dtype=torch.long)
    parents_t = torch.as_tensor(parents, device=device, dtype=torch.long)
    low_rc_t = torch.as_tensor(low_rc, device=device, dtype=torch.long)
    teacher_logits = linear(high, verifier_state).detach()
    return dict(
        low=low, high=high, s2=s2, s3=s3,
        low_rc=low_rc_t, parents=parents_t, slots=slots,
        teacher=teacher_logits,
        grid_np=high_rc, low_rc_np=low_rc, parents_np=parents,
    )


def train_variant(
    name: str,
    fit_cache: list[dict],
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
            d = fit_cache[int(idx)]
            n = len(d["parents"])
            # Sample up to 2048 children per slide: half uniform, half highest teacher evidence so rare lesions get strong gradient.
            if n > 2048:
                k_top = 512
                top_idx = torch.topk(d["teacher"], k=min(k_top, n)).indices
                rand_idx = torch.randint(0, n, (2048 - len(top_idx),), device=device)
                sel = torch.cat([top_idx, rand_idx])
            else:
                sel = torch.arange(n, device=device)

            p_sel = d["parents"][sel]
            s_sel = d["slots"][sel]
            s3_sel = d["s3"][p_sel, s_sel]
            s2_sel = d["s2"][p_sel, s_sel]
            target_h = d["high"][sel].float()
            target_t = d["teacher"][sel].float()

            pred_m, child_l, parent_l = model(d["low"], d["low_rc"], p_sel, s_sel, low_s3=s3_sel, low_s2=s2_sel)

            loss = pred_m.new_zeros(())
            if morph_weight > 0:
                l_l1 = F.smooth_l1_loss(pred_m, target_h)
                l_cos = (1.0 - F.cosine_similarity(pred_m, target_h, dim=-1)).mean()
                # Also align verifier projection of predicted morphology with teacher logit!
                morph_logit = linear(pred_m, verifier_state)
                l_m_prob = F.binary_cross_entropy_with_logits(morph_logit / 2.0, torch.sigmoid(target_t / 2.0))
                l_morph = l_l1 + 0.5 * l_cos + 0.25 * l_m_prob
                loss = loss + morph_weight * l_morph
                ep_morph += float(l_morph.detach())

            if distill_weight > 0:
                # Temperature-2 Bernoulli distillation + smooth L1 on logits for calibrated ranking.
                p_tgt = torch.sigmoid(target_t / 2.0)
                l_child = F.binary_cross_entropy_with_logits(child_l / 2.0, p_tgt) + 0.05 * F.smooth_l1_loss(child_l, target_t.clamp(-10, 10))
                # Parent-level max teacher distillation.
                m_par = len(d["low"])
                par_max = torch.full((m_par,), -10.0, device=device)
                par_max.scatter_reduce_(0, d["parents"], d["teacher"].float().clamp(-10, 10), reduce="amax", include_self=False)
                has_child = torch.zeros(m_par, dtype=torch.bool, device=device)
                has_child[d["parents"]] = True
                l_par = F.binary_cross_entropy_with_logits(parent_l[has_child] / 2.0, torch.sigmoid(par_max[has_child] / 2.0))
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

    torch.save(model.state_dict(), ckpt)
    model.eval()
    return model


@torch.inference_mode()
def evaluate_all(models_dict, verifier_state, rankers, dev_df, stats, sp_stats, device):
    # First calibrate confirmation threshold strictly from normal fit slides (q9999 -> ~0-1 FP per slide).
    fit_df = manifest("fit")
    neg_fit = fit_df[fit_df.binary_label.eq(0)]
    rng = np.random.default_rng(20261124)
    neg_logits = []
    for row in neg_fit.itertuples(index=False):
        with h5py.File(row.feature_path, "r") as h:
            n = len(h["high_features"])
            pick = np.sort(rng.choice(n, size=min(256, n), replace=False))
            feats = normalize(h["high_features"][pick], "high", stats)
            neg_logits.append(linear(feats, verifier_state).cpu().numpy())
    neg_all = np.concatenate(neg_logits)
    # 99.95% and 99.99% normal quantiles
    t_9995 = float(np.quantile(neg_all, 0.9995))
    t_9999 = float(np.quantile(neg_all, 0.9999))
    print(f"Normal verifier calibration: q9995={t_9995:.3f}, q9999={t_9999:.3f}, max={neg_all.max():.3f}", flush=True)
    # Use a strict confirmation threshold (> 0.0 logit, i.e., prob > 0.5) so normal slides do not hijack budget!
    confirm_t = max(0.0, t_9999)
    print(f"Using Probe-then-Confirm threshold: {confirm_t:.3f}", flush=True)

    # Preload dev slides and compute predictions for all variants.
    dev_data = {}
    morph_metrics = {k: [] for k in models_dict}
    for row in dev_df.itertuples(index=False):
        d = load_slide_tensors(row, stats, sp_stats, verifier_state, device)
        direct_p = linear(d["low"], rankers["enriched_direct"]).cpu().numpy()
        focus_p = linear(d["low"], rankers["enriched_focus"]).cpu().numpy()
        if row.stage == "negative":
            labels = np.zeros(len(d["grid_np"]), dtype=int)
            eligible = np.array([], dtype=int)
        else:
            labels, eligible = truth_at_tile_centers(row)

        preds = {}
        for name, net in models_dict.items():
            pred_m, child_l, parent_l = net(d["low"], d["low_rc"], d["parents"], d["slots"], low_s3=d["s3"], low_s2=d["s2"])
            mse = float(F.mse_loss(pred_m, d["high"].float()).item())
            cos = float(F.cosine_similarity(pred_m, d["high"].float(), dim=-1).mean().item())
            morph_metrics[name].append((mse, cos))

            m_logit = linear(pred_m, verifier_state)
            # Combine predicted-morphology verifier logit and distilled child logit (for no_morph, use child_l only).
            if "no_morph" in name:
                c_score = child_l.cpu().numpy()
            else:
                c_score = (0.5 * child_l + 0.5 * m_logit).cpu().numpy()
            # Undiluted parent score: max child score per parent + parent_l!
            m_par = len(d["low"])
            c_t = torch.as_tensor(c_score, device=device)
            max_c = torch.full((m_par,), -20.0, device=device)
            max_c.scatter_reduce_(0, d["parents"], c_t, reduce="amax", include_self=False)
            p_score = (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
            preds[name] = dict(child=c_score, parent=p_score, morph_only=m_logit.cpu().numpy())

        dev_data[row.slide_id] = dict(
            grid=d["grid_np"], low_rc=d["low_rc_np"], parents=d["parents_np"],
            high_scores=d["teacher"].cpu().numpy(),
            direct_p=direct_p, focus_p=focus_p,
            labels=labels, eligible=eligible, preds=preds,
        )

    print("\n=== Morphology Feature Prediction Quality (Dev 78 slides) ===")
    for name, vals in morph_metrics.items():
        mses = [v[0] for v in vals]
        coss = [v[1] for v in vals]
        print(f"  {name:20s}: MSE={np.mean(mses):.4f}, Cosine={np.mean(coss):.4f}")

    # Evaluate across 2%, 5%, 10% budgets!
    budgets = (2, 5, 10)
    policy_names = (
        "direct",
        "focus",
        "st_pmf_uncapped",
        "st_pmf_pc2",
        "st_pmf_pc4",
        "st_pmf_morph_only_pc2",
        "ablation_no_spatial_pc2",
        "ablation_no_morph_pc2",
        "focus_pc2_morton",
    )

    rows = []
    for budget in budgets:
        cases, reaches = {}, {}
        for row in dev_df.itertuples(index=False):
            c = dev_data[row.slide_id]
            grid, parents, low_rc, hs = c["grid"], c["parents"], c["low_rc"], c["high_scores"]

            def reveal(ids, scores=hs):
                return scores[ids]

            st_full = c["preds"]["st_pmf_full"]
            st_nosp = c["preds"]["st_pmf_no_spatial"]
            st_nom = c["preds"]["st_pmf_no_morph"]
            # Blend focus_p (calibrated 7-mask parent ranker) with undiluted ST-PMF parent score.
            st_par = 0.5 * c["focus_p"] + 0.5 * st_full["parent"]
            nosp_par = 0.5 * c["focus_p"] + 0.5 * st_nosp["parent"]
            nom_par = 0.5 * c["focus_p"] + 0.5 * st_nom["parent"]

            for pol in policy_names:
                if pol == "direct":
                    ids = np.concatenate(select_parents(grid, parents, c["direct_p"], budget=budget))
                    sc = hs[ids]
                elif pol == "focus":
                    ids = np.concatenate(select_parents(grid, parents, c["focus_p"], budget=budget))
                    sc = hs[ids]
                elif pol == "st_pmf_uncapped":
                    ids = np.concatenate(select_parents(grid, parents, st_par, budget=budget))
                    sc = hs[ids]
                elif pol == "st_pmf_pc2":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, st_par, st_full["child"], reveal,
                        budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "st_pmf_pc4":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, st_par, st_full["child"], reveal,
                        budget_percent=budget, probe_cap=4, confirm_threshold=confirm_t,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "st_pmf_morph_only_pc2":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, st_par, st_full["morph_only"], reveal,
                        budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "ablation_no_spatial_pc2":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, nosp_par, st_nosp["child"], reveal,
                        budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "ablation_no_morph_pc2":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, nom_par, st_nom["child"], reveal,
                        budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                elif pol == "focus_pc2_morton":
                    ids, sc, _ = observe_probe_confirm(
                        grid, parents, low_rc, c["focus_p"], None, reveal,
                        budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t,
                        deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                peaks = peak_indices(grid, ids, sc)
                cases[row.slide_id, pol] = match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"])
                reached = sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"])
                reaches[row.slide_id, pol] = (reached, len(c["eligible"]))

        for role, group in dev_df.groupby("role"):
            group = group.reset_index(drop=True)
            for pol in policy_names:
                recs = [cases[sid, pol] for sid in group.slide_id]
                curve = froc_weighted(froc_inputs(recs), np.ones((1, len(group)), dtype=np.float32))[0]
                rows.append(dict(
                    budget=budget, role=role, policy=pol,
                    froc=round(float(np.mean(curve)), 4),
                    sens_1fp=round(float(curve[2]), 4),
                    reached=f"{sum(reaches[sid, pol][0] for sid in group.slide_id)}/{sum(reaches[sid, pol][1] for sid in group.slide_id)}",
                ))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "summary.csv", index=False)
    for budget in budgets:
        print(f"\n=== Budget {budget}% ===")
        print(res[res.budget == budget].pivot(index="policy", columns="role", values=["froc", "sens_1fp", "reached"]).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, args.device)
    stats = statistics(device)
    rankers = torch.load(STUDY / "rankers.pt", weights_only=True, map_location=device)
    verifier_state = rankers["verifier"]

    fit_df = manifest("fit")
    sp_np = compute_spatial_stats(fit_df)
    sp_stats = {k: torch.as_tensor(v, device=device) for k, v in sp_np.items()}

    print(f"Loading {len(fit_df)} fit slides to GPU...", flush=True)
    fit_cache = [load_slide_tensors(row, stats, sp_stats, verifier_state, device) for row in fit_df.itertuples(index=False)]
    print("Loaded fit slides.", flush=True)

    models_dict = {
        "st_pmf_full": train_variant(
            "st_pmf_full", fit_cache, verifier_state, device,
            use_spatial_tokens=True, use_slide_context=True, morph_weight=1.0, distill_weight=1.0, epochs=args.epochs,
        ),
        "st_pmf_no_spatial": train_variant(
            "st_pmf_no_spatial", fit_cache, verifier_state, device,
            use_spatial_tokens=False, use_slide_context=True, morph_weight=1.0, distill_weight=1.0, epochs=args.epochs,
        ),
        "st_pmf_no_morph": train_variant(
            "st_pmf_no_morph", fit_cache, verifier_state, device,
            use_spatial_tokens=True, use_slide_context=True, morph_weight=0.0, distill_weight=1.0, epochs=args.epochs,
        ),
    }

    dev_df = development().reset_index(drop=True)
    evaluate_all(models_dict, verifier_state, rankers, dev_df, stats, sp_stats, device)


if __name__ == "__main__":
    main()
