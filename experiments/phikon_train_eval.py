"""Train and evaluate Phikon-v2 (ViT-Large/16) Direct 5x, Focus 5x, and FP-Suppressed Spatial-Token PMF."""

from __future__ import annotations

import json
import math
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
from pmf.phikon import EMBED_DIM
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots
from .anchored_readout import setup
from .cam17_score import truth_at_tile_centers
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights, development, logistic
from .first_lesion import fit_reference
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phikon_extract import OUT as FEAT_DIR
from .replay_cam17plus_froc import weighted_sensitivity
from .whole_grid_data import LABELS, ROOT, manifest


OUT = ROOT / "runs/experiments/phikon_spatial_pmf_v1"


def compute_stats(fit_df: pd.DataFrame) -> dict[str, np.ndarray]:
    path = OUT / "stats.npz"
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    sums = {k: np.zeros(EMBED_DIM, dtype=np.float64) for k in ("low", "high", "sp")}
    sqs = {k: np.zeros(EMBED_DIM, dtype=np.float64) for k in ("low", "high", "sp")}
    cnts = {k: 0 for k in ("low", "high", "sp")}
    for row in fit_df.itertuples(index=False):
        with h5py.File(FEAT_DIR / f"{row.slide_id}.h5", "r") as h:
            lo = h["low_features"][:].astype(np.float64)
            hi = h["high_features"][:].astype(np.float64)
            sp = h["low_spatial"][:].reshape(-1, EMBED_DIM).astype(np.float64)
        for k, arr in (("low", lo), ("high", hi), ("sp", sp)):
            sums[k] += arr.sum(0)
            sqs[k] += (arr * arr).sum(0)
            cnts[k] += len(arr)
    out = {}
    for k in ("low", "high", "sp"):
        mean = (sums[k] / cnts[k]).astype(np.float32)
        std = np.sqrt(np.maximum(sqs[k] / cnts[k] - mean**2, 1e-6)).astype(np.float32)
        out[f"{k}_mean"] = mean
        out[f"{k}_std"] = std
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return out


def norm(x, key: str, stats: dict) -> torch.Tensor:
    t = torch.as_tensor(x, device=stats[f"{key}_mean"].device).float()
    return ((t - stats[f"{key}_mean"]) / stats[f"{key}_std"]).half()


def fit_verifier_and_rankers(fit_df: pd.DataFrame, stats_cpu: dict):
    ckpt = OUT / "rankers.pt"
    if ckpt.exists():
        return torch.load(ckpt, weights_only=True, map_location="cpu")

    panels = json.loads((FOCUS_STUDY / "panels.json").read_text())
    common = set(panels["common"])
    enriched = set(panels["enriched"])

    # 1. Fit 5-mask 20x verifier with hard-negative round (same protocol as focus_rank_fit.py).
    rng = np.random.default_rng(20261119)
    vx, vy, neg_pools = [], [], []
    for row in fit_df.itertuples(index=False):
        if row.binary_label and row.slide_id not in common:
            continue
        with h5py.File(FEAT_DIR / f"{row.slide_id}.h5", "r") as h:
            hi = norm(h["high_features"][:], "high", stats_cpu).float().numpy()
            sub_idx = h["high_subset_idx"][:]
        if row.binary_label:
            with np.load(LABELS / f"{row.slide_id}.npz") as z:
                local = z["diagnostic_label"][sub_idx]
            for label, limit in ((0, 96), (1, 1024)):
                elig = np.flatnonzero(local == label)
                pick = rng.choice(elig, size=min(limit, len(elig)), replace=False)
                if len(pick):
                    vx.append(hi[pick])
                    vy.append(np.full(len(pick), label))
        else:
            pick = rng.choice(len(hi), size=min(96, len(hi)), replace=False)
            vx.append(hi[pick])
            vy.append(np.zeros(len(pick), dtype=int))
            neg_pools.append(hi)
    base_v = logistic(np.concatenate(vx), np.concatenate(vy))
    # Mine top-32 hard negatives per negative slide (matching ~3,232 hard negatives in focus_rank_fit.py)
    hard_x = []
    for pool in neg_pools:
        sc = linear(torch.from_numpy(pool), base_v).numpy()
        top = np.argsort(-sc, kind="stable")[:32]
        hard_x.append(pool[top])
    vx.extend(hard_x)
    vy.extend([np.zeros(len(a), dtype=int) for a in hard_x])
    verifier = logistic(np.concatenate(vx), np.concatenate(vy))

    # 2. Fit 7-mask enriched Direct 5x and Focus 5x parent rankers.
    rng = np.random.default_rng(42)
    px, py, focus_bags, neg_parents = [], [], [], []
    for row in fit_df.itertuples(index=False):
        if row.binary_label and row.slide_id not in enriched:
            continue
        with h5py.File(FEAT_DIR / f"{row.slide_id}.h5", "r") as h:
            lo = norm(h["low_features"][:], "low", stats_cpu).float().numpy()
            parent = h["parent_indices"][:]
            present = np.unique(parent)
        if row.binary_label:
            with h5py.File(row.feature_path, "r") as orig_h:
                labels, eligible, _ = fit_reference(row, orig_h)
            with np.load(LABELS / f"{row.slide_id}.npz") as mask:
                frac, local = mask["tumor_fraction"], mask["diagnostic_label"]
            pos = np.unique(parent[frac >= 0.1])
            neg = np.setdiff1d(present, np.unique(parent[local != 0]))
            for focus in eligible:
                cand = np.unique(parent[(labels == focus) & (frac > 0)])
                if len(cand):
                    focus_bags.append(torch.from_numpy(lo[cand]).double())
        else:
            pos, neg = np.empty(0, int), present
            neg_parents.append(lo[present])
        for grp, y, count in ((neg, 0, 96), (pos, 1, 512)):
            ch = rng.choice(grp, min(count, len(grp)), replace=False)
            if len(ch):
                px.append(lo[ch])
                py.append(np.full(len(ch), y))
    direct = logistic(np.concatenate(px), np.concatenate(py))

    rng = np.random.default_rng(20261124)
    norm_mat = []
    for x in neg_parents:
        sc = linear(torch.from_numpy(x), direct).numpy()
        top = np.argsort(-sc, kind="stable")[:16]
        rest = np.setdiff1d(np.arange(len(x)), top)
        sel = np.r_[top, rng.choice(rest, min(16, len(rest)), replace=False)]
        norm_mat.append(x[sel])
    normals = torch.from_numpy(np.concatenate(norm_mat)).double()
    base_w = direct["weight"].flatten().double()
    delta = torch.nn.Parameter(torch.zeros_like(base_w))
    opt = torch.optim.LBFGS([delta], max_iter=80, line_search_fn="strong_wolfe", tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        w = base_w + delta
        utils = torch.stack([torch.logsumexp(bag @ w, dim=0) - math.log(len(bag)) for bag in focus_bags])
        loss = F.softplus((normals @ w)[:, None] - utils).mean() + 0.5 * delta.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    focus = dict(weight=(base_w + delta.detach()).float()[None], bias=direct["bias"])

    models = dict(verifier=verifier, direct=direct, focus=focus)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(models, ckpt)
    return models


def load_slide(row, stats, verifier_state, device):
    with h5py.File(FEAT_DIR / f"{row.slide_id}.h5", "r") as h:
        lo = norm(h["low_features"][:], "low", stats)
        sp = norm(h["low_spatial"][:], "sp", stats)
        hi = norm(h["high_features"][:], "high", stats)
        sub_idx = h["high_subset_idx"][:]
        low_rc = h["low_grid_rc"][:]
        high_rc = h["high_grid_rc"][:]
        parents_full = h["parent_indices"][:]
    parents_sub = parents_full[sub_idx]
    slots_sub = child_slots(high_rc[sub_idx])
    teacher = linear(hi, verifier_state).detach()
    return dict(
        low=lo, sp=sp, high=hi,
        low_rc=torch.as_tensor(low_rc, device=device, dtype=torch.long),
        parents=torch.as_tensor(parents_sub, device=device, dtype=torch.long),
        slots=torch.as_tensor(slots_sub, device=device, dtype=torch.long),
        teacher=teacher,
        grid_np=high_rc, low_rc_np=low_rc, parents_np=parents_full,
    )


def train_st_pmf(name: str, fit_cache, device, use_spatial_tokens: bool, epochs: int = 20, seed: int = 42):
    ckpt = OUT / f"{name}.pt"
    model = SpatialTokenPMF(
        s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
        use_spatial_tokens=use_spatial_tokens, use_slide_context=False,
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
        ep_m, ep_c, ep_p = 0.0, 0.0, 0.0
        for idx in order:
            is_neg, d = fit_cache[int(idx)]
            n = len(d["parents"])
            if n > 2048:
                top_idx = torch.topk(d["teacher"], k=min(512, n)).indices
                rand_idx = torch.randint(0, n, (2048 - len(top_idx),), device=device)
                sel = torch.cat([top_idx, rand_idx])
            else:
                sel = torch.arange(n, device=device)

            p_sel = d["parents"][sel]
            s_sel = d["slots"][sel]
            sp_sel = d["sp"][p_sel, s_sel]
            target_h = d["high"][sel].float()
            target_t = torch.full((len(sel),), -10.0, device=device) if is_neg else d["teacher"][sel].float().clamp(-10.0, 10.0)

            pred_m, child_l, parent_l = model(d["low"], d["low_rc"], p_sel, s_sel, low_s3=sp_sel)
            l_morph = F.smooth_l1_loss(pred_m, target_h) + 0.5 * (1.0 - F.cosine_similarity(pred_m, target_h, dim=-1)).mean()
            l_child = F.binary_cross_entropy_with_logits(child_l / 2.0, torch.sigmoid(target_t / 2.0)) + 0.05 * F.smooth_l1_loss(child_l, target_t)

            m_par = len(d["low"])
            has_child = torch.zeros(m_par, dtype=torch.bool, device=device)
            has_child[d["parents"]] = True
            if is_neg:
                par_t = torch.full((m_par,), -10.0, device=device)
            else:
                par_t = torch.full((m_par,), -10.0, device=device)
                par_t.scatter_reduce_(0, d["parents"], d["teacher"].float().clamp(-10.0, 10.0), reduce="amax", include_self=False)
            l_par = F.binary_cross_entropy_with_logits(parent_l[has_child] / 2.0, torch.sigmoid(par_t[has_child] / 2.0))

            loss = l_morph + l_child + 0.5 * l_par
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_m += float(l_morph.detach())
            ep_c += float(l_child.detach())
            ep_p += float(l_par.detach())
        sched.step()
        if (epoch + 1) in (1, 10, epochs):
            print(f"[{name}] ep {epoch+1:02d}/{epochs} ({time.perf_counter()-t0:.1f}s) morph={ep_m/len(fit_cache):.4f} child={ep_c/len(fit_cache):.4f} par={ep_p/len(fit_cache):.4f}", flush=True)

    torch.save(model.state_dict(), ckpt)
    model.eval()
    return model


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda:0")
    fit_df = manifest("fit")
    stats_np = compute_stats(fit_df)
    stats_cpu = {k: torch.as_tensor(v) for k, v in stats_np.items()}
    stats = {k: torch.as_tensor(v, device=device) for k, v in stats_np.items()}

    rankers_cpu = fit_verifier_and_rankers(fit_df, stats_cpu)
    rankers = {k: {p: v.to(device) for p, v in st.items()} for k, st in rankers_cpu.items()}
    verifier_state = rankers["verifier"]

    print(f"Loading {len(fit_df)} Phikon-v2 fit slides to GPU...", flush=True)
    fit_cache = [(row.binary_label == 0, load_slide(row, stats, verifier_state, device)) for row in fit_df.itertuples(index=False)]

    models = {
        "phikon_st_pmf": train_st_pmf("phikon_st_pmf", fit_cache, device, use_spatial_tokens=True, epochs=20),
        "phikon_no_spatial": train_st_pmf("phikon_no_spatial", fit_cache, device, use_spatial_tokens=False, epochs=20),
    }

    with torch.inference_mode():
        # Calibrate confirmation threshold strictly from negative fit slides (q9999)
        neg_vals = [d["teacher"].cpu().numpy() for is_neg, d in fit_cache if is_neg]
        confirm_t = max(0.0, float(np.quantile(np.concatenate(neg_vals), 0.9999)))
        (OUT / "calibration.json").write_text(json.dumps({"confirm_threshold": confirm_t}, indent=2))
        print(f"Phikon-v2 calibrated confirm threshold (q9999): {confirm_t:.3f}", flush=True)

        dev_df = development().reset_index(drop=True)
        dev_data = {}
        morph_stats = {k: [] for k in models}
        for row in dev_df.itertuples(index=False):
            d = load_slide(row, stats, verifier_state, device)
            direct_p = linear(d["low"], rankers["direct"]).cpu().numpy()
            focus_p = linear(d["low"], rankers["focus"]).cpu().numpy()
            if row.stage == "negative":
                labels, eligible = np.zeros(len(d["grid_np"]), dtype=int), np.array([], dtype=int)
            else:
                labels, eligible = truth_at_tile_centers(row)
            preds = {}
            for name, net in models.items():
                pred_m, child_l, parent_l = net(d["low"], d["low_rc"], d["parents"], d["slots"], low_s3=d["sp"])
                mse = float(F.mse_loss(pred_m, d["high"].float()).item())
                cos = float(F.cosine_similarity(pred_m, d["high"].float(), dim=-1).mean().item())
                morph_stats[name].append((mse, cos))
                max_c = torch.full((len(d["low"]),), -20.0, device=device)
                max_c.scatter_reduce_(0, d["parents"], child_l, reduce="amax", include_self=False)
                p_score = (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
                preds[name] = dict(child=child_l.cpu().numpy(), parent=p_score)
            dev_data[row.slide_id] = dict(
                grid=d["grid_np"], low_rc=d["low_rc_np"], parents=d["parents_np"],
                high_scores=d["teacher"].cpu().numpy(),
                direct_p=direct_p, focus_p=focus_p, labels=labels, eligible=eligible, preds=preds,
            )

        print("\n=== Phikon-v2 Morphology Prediction Quality (Dev 78 slides) ===")
        for name, vals in morph_stats.items():
            print(f"  {name:20s}: MSE={np.mean([v[0] for v in vals]):.4f}, Cosine={np.mean([v[1] for v in vals]):.4f}")

        policies = ("direct", "focus", "phikon_st_pmf_pc2", "phikon_no_spatial_pc2")
        rows = []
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
                    elif pol == "phikon_st_pmf_pc2":
                        p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["phikon_st_pmf"]["parent"]
                        ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["phikon_st_pmf"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                    elif pol == "phikon_no_spatial_pc2":
                        p = 0.5 * c["focus_p"] + 0.5 * c["preds"]["phikon_no_spatial"]["parent"]
                        ids, sc, _ = observe_probe_confirm(grid, parents, low_rc, p, c["preds"]["phikon_no_spatial"]["child"], reveal, budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                    peaks = peak_indices(grid, ids, sc)
                    cases[row.slide_id, pol] = match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"])
                    reaches[row.slide_id, pol] = (sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]), len(c["eligible"]))

            print(f"\n================ PHIKON-V2 DEV BUDGET {budget}% ================")
            for label, group in [("dev44", dev_df[dev_df.role == "dev44"]), ("dev54", dev_df[dev_df.role == "dev54"]), ("combined78", dev_df)]:
                group = group.reset_index(drop=True)
                w = bootstrap_weights(group)
                base_recs = [cases[sid, "direct"] for sid in group.slide_id]
                base_froc = weighted_sensitivity(base_recs, w).mean(axis=1)
                base_r = sum(reaches[sid, "direct"][0] for sid in group.slide_id)
                tot_l = sum(reaches[sid, "direct"][1] for sid in group.slide_id)
                print(f"  [{label:10s}] direct FROC={base_froc[0]:.4f} reach={base_r:2d}/{tot_l} thr={one_fp_threshold(base_recs):.2f}")
                for pol in policies[1:]:
                    recs = [cases[sid, pol] for sid in group.slide_id]
                    f = weighted_sensitivity(recs, w).mean(axis=1)
                    diff = f - base_froc
                    lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                    r = sum(reaches[sid, pol][0] for sid in group.slide_id)
                    sig = " **SIG**" if lo > 0 else ""
                    print(f"    {pol:22s}: FROC={f[0]:.4f} delta={diff[0]:+.4f} [{lo:+.4f}, {hi:+.4f}] reach={r:2d}/{tot_l} thr={one_fp_threshold(recs):.2f}{sig}")
                    rows.append(dict(budget=budget, split=label, policy=pol, froc=f[0], delta=diff[0], lo95=lo, hi95=hi, reach=r, lesions=tot_l))
        pd.DataFrame(rows).to_csv(OUT / "dev_summary.csv", index=False)


if __name__ == "__main__":
    main()
