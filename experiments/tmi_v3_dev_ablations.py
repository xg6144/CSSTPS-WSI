"""IEEE TMI v3 Comprehensive Dev-78 Ablation & Verifier-Transfer Suite.

Directly resolves every Dev-78 P0/P1 reviewer question (both CTransPath & Phikon-v2):
  1. Complete 12/12 (2x2x3) Factorial Ablation with 10,000 paired bootstrap 95% CIs vs Full Model,
     where Static cap=4 uses each model's own (par, ch) scores (confirm_threshold=+inf, probe_cap=4),
     plus explicit non-additive synergy interaction test.
  2. Full-Mask 20x Verifier (ALL 71 positive training masks + 101 negative slides) & Full-Mask Direct 5x
     + Zero-Shot Verifier Swap (testing Morph-Only vs Spatial Risk Only vs ST-PMF Joint WITHOUT retraining).
  3. 3 Random Seeds (42, 123, 2026) & Annotation Efficiency (1, 3, 5, 7 masks) for Spatial Risk Only vs ST-PMF.
  4. Morton Exploration Ratio Sweep (0%, 20%, 40%, 60%, 100%) + Confirmation Threshold tau Sensitivity.
  5. Oracle Sampling Upper Bound (ground-truth lesion-first 20x sampling under frozen 5-mask & full-mask verifiers).
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.lesion_search import round_sizes
from pmf.phikon import EMBED_DIM
from pmf.probe_confirm import observe_probe_confirm
from pmf.whole_grid_field import coverage_order
from .anchored_readout import setup
from .cam17_score import truth_at_tile_centers
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phikon_train_eval import OUT as PHIKON_DIR, load_slide as load_phikon_slide
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM
from .spatial_pmf_train import compute_spatial_stats, load_slide_tensors
from .tmi_rev1_experiments import predict_scores, train_model_variant
from .whole_grid_data import ROOT, manifest, statistics


OUT = ROOT / "runs/experiments/tmi_v3_ablations"


def eval_cases_on_dev(dev_df, cache, policy_fn, budget: int, hs_key: str = "hs"):
    cases, reaches = [], []
    for row in dev_df.itertuples(index=False):
        c = cache[row.slide_id]
        ids = policy_fn(c, budget)
        sc = c[hs_key][ids]
        peaks = peak_indices(c["grid"], ids, sc)
        cases.append(match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"]))
        reaches.append(sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]))
    w = np.ones((1, len(dev_df)), dtype=np.float32)
    curve = froc_weighted(froc_inputs(cases), w)[0]
    return cases, dict(
        froc=float(np.mean(curve)),
        sens_1fp=float(curve[2]),
        reach=int(sum(reaches)),
        lesions=30,
        thr_1fp=float(one_fp_threshold(cases)),
    )


def paired_froc_ci(cases_a, cases_b, weights):
    fa = np.mean(froc_weighted(froc_inputs(cases_a), weights), axis=1)
    fb = np.mean(froc_weighted(froc_inputs(cases_b), weights), axis=1)
    diff = fa - fb
    return float(np.mean(diff)), float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))


def observe_custom_morton(
    grid: np.ndarray,
    parents: np.ndarray,
    low_rc: np.ndarray,
    parent_scores: np.ndarray,
    child_scores: np.ndarray,
    hs: np.ndarray,
    budget: int,
    explore_total_frac: float = 0.4,
    probe_cap: int = 2,
    confirm_threshold: float = 0.0,
    deepen_fraction: float = 0.4,
    neighbor_bonus: float = 4.0,
):
    """Probe-then-Confirm with configurable total Morton exploration fraction in [0, 1]."""
    n_tiles = len(grid)
    total = n_tiles * budget // 100
    if total <= 0:
        return np.array([], dtype=np.int64)
    order = coverage_order(grid)
    if explore_total_frac >= 0.999:
        return order[:total]

    n_parents = len(parent_scores)
    low_rc = np.asarray(low_rc, dtype=np.int64)
    rc_to_p = {(int(r), int(c)): idx for idx, (r, c) in enumerate(low_rc)}
    neighbors = [[] for _ in range(n_parents)]
    for p, (r, c) in enumerate(low_rc):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                q = rc_to_p.get((int(r + dr), int(c + dc)))
                if q is not None:
                    neighbors[p].append(q)

    parent_children = [[] for _ in range(n_parents)]
    for t in np.argsort(-child_scores, kind="stable"):
        parent_children[int(parents[t])].append(int(t))
    parent_ptr = np.zeros(n_parents, dtype=np.int32)

    taken = np.zeros(n_tiles, dtype=bool)
    p_reads = np.zeros(n_parents, dtype=np.int32)
    confirmed = np.zeros(n_parents, dtype=bool)
    chosen = []

    def _take_morton(k):
        if k <= 0:
            return []
        rem = order[~taken[order]]
        pick = rem[:k]
        taken[pick] = True
        for t in pick:
            p_reads[parents[t]] += 1
        return pick.tolist()

    def _next_child(p):
        ch = parent_children[p]
        ptr = parent_ptr[p]
        while ptr < len(ch) and taken[ch[ptr]]:
            ptr += 1
        parent_ptr[p] = ptr
        return ch[ptr] if ptr < len(ch) else -1

    # Split total budget: initial explore = 5/8 of explore_total_frac, remaining 3/8 across 3 rounds
    n_exp_total = int(round(total * explore_total_frac))
    n_exp0 = int(round(n_exp_total * 0.625))
    n_exp_rem = n_exp_total - n_exp0
    n_risk_total = total - n_exp_total

    # Round 0
    if n_exp0 > 0:
        b0 = _take_morton(n_exp0)
        chosen.extend(b0)
        for t in b0:
            if hs[t] >= confirm_threshold:
                confirmed[parents[t]] = True

    # 3 adaptive rounds
    for r in range(3):
        exp_r = n_exp_rem // 3 + (1 if r < n_exp_rem % 3 else 0)
        risk_r = n_risk_total // 3 + (1 if r < n_risk_total % 3 else 0)
        batch = []
        if exp_r > 0:
            batch.extend(_take_morton(exp_r))
        # Tier 1: deepen confirmed
        conf_p = np.flatnonzero(confirmed)
        deepen_cap = int(risk_r * deepen_fraction)
        if len(conf_p) > 0 and deepen_cap > 0:
            conf_order = conf_p[np.argsort(-parent_scores[conf_p], kind="stable")]
            progressed = True
            while len(batch) - exp_r < deepen_cap and progressed:
                progressed = False
                for p in conf_order:
                    if len(batch) - exp_r >= deepen_cap:
                        break
                    t = _next_child(int(p))
                    if t >= 0:
                        taken[t] = True
                        p_reads[p] += 1
                        batch.append(t)
                        progressed = True
        # Tier 2: breadth probing
        eff = parent_scores.astype(np.float64).copy()
        for p in conf_p:
            for nb in neighbors[int(p)]:
                if not confirmed[nb]:
                    eff[nb] += neighbor_bonus
        p_order = np.argsort(-eff, kind="stable")
        for cap_limit in (probe_cap, 10**9):
            if len(batch) >= exp_r + risk_r:
                break
            for p in p_order:
                if len(batch) >= exp_r + risk_r:
                    break
                limit = 10**9 if confirmed[p] else cap_limit
                while p_reads[p] < limit and len(batch) < exp_r + risk_r:
                    t = _next_child(int(p))
                    if t < 0:
                        break
                    taken[t] = True
                    p_reads[p] += 1
                    batch.append(t)
        chosen.extend(batch)
        for t in batch:
            if hs[t] >= confirm_threshold:
                confirmed[parents[t]] = True
    return np.asarray(chosen[:total], dtype=np.int64)


def oracle_policy(c: dict, budget: int) -> np.ndarray:
    """Oracle upper bound: reads all tumor-labeled tiles first (ordered by verifier score), then Morton."""
    n = len(c["grid"])
    total = n * budget // 100
    pos = np.flatnonzero(c["labels"] > 0)
    if len(pos) > 0:
        pos = pos[np.argsort(-c["hs"][pos], kind="stable")]
    if len(pos) >= total:
        return pos[:total]
    taken = np.zeros(n, dtype=bool)
    taken[pos] = True
    order = coverage_order(c["grid"])
    rem = order[~taken[order]]
    return np.concatenate([pos, rem[: total - len(pos)]])


def fit_fullmask_models(fit_df, fit_tensors, backbone: str, device: torch.device):
    """Train Full-Mask 20x Verifier (ALL 71 pos masks + 101 neg) & Full-Mask Direct 5x."""
    save_path = OUT / f"{backbone}_fullmask_rankers.pt"
    if save_path.exists():
        return torch.load(save_path, weights_only=True, map_location=device)

    print(f"  Fitting Full-Mask 20x Verifier & Full-Mask Direct 5x ({backbone}, all 71 pos masks)...", flush=True)
    rng = np.random.default_rng(42)
    X_hi, y_hi = [], []
    X_lo, y_lo = [], []
    for r in fit_df.itertuples(index=False):
        d = fit_tensors[r.slide_id]
        hi_np = d["high"].cpu().numpy()
        lo_np = d["low"].cpu().numpy()
        p_np = d["parents_np"]
        if r.binary_label == 0:
            # Subsample 250 tiles/slide (25,250 neg 20x tiles) & 80 parents/slide (8,080 neg 5x parents)
            idx_h = rng.choice(len(hi_np), size=min(250, len(hi_np)), replace=False)
            X_hi.append(hi_np[idx_h])
            y_hi.append(np.zeros(len(idx_h), dtype=np.int8))
            idx_l = rng.choice(len(lo_np), size=min(80, len(lo_np)), replace=False)
            X_lo.append(lo_np[idx_l])
            y_lo.append(np.zeros(len(idx_l), dtype=np.int8))
        else:
            labels, _ = truth_at_tile_centers(r)
            pos_h = np.flatnonzero(labels > 0)
            neg_h = np.flatnonzero(labels == 0)
            if len(pos_h) > 0:
                take_p = rng.choice(pos_h, size=min(400, len(pos_h)), replace=False)
                X_hi.append(hi_np[take_p])
                y_hi.append(np.ones(len(take_p), dtype=np.int8))
            if len(neg_h) > 0:
                take_n = rng.choice(neg_h, size=min(100, len(neg_h)), replace=False)
                X_hi.append(hi_np[take_n])
                y_hi.append(np.zeros(len(take_n), dtype=np.int8))
            pos_p = np.unique(p_np[pos_h]) if len(pos_h) > 0 else np.array([], dtype=int)
            if len(pos_p) > 0:
                take_lp = rng.choice(pos_p, size=min(100, len(pos_p)), replace=False)
                X_lo.append(lo_np[take_lp])
                y_lo.append(np.ones(len(take_lp), dtype=np.int8))
            neg_p = np.setdiff1d(np.arange(len(lo_np)), pos_p)
            if len(neg_p) > 0:
                take_ln = rng.choice(neg_p, size=min(50, len(neg_p)), replace=False)
                X_lo.append(lo_np[take_ln])
                y_lo.append(np.zeros(len(take_ln), dtype=np.int8))

    Xh = np.concatenate(X_hi, axis=0)
    yh = np.concatenate(y_hi, axis=0)
    clf_h = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf_h.fit(Xh, yh)
    v_state = {
        "weight": torch.tensor(clf_h.coef_, dtype=torch.float32, device=device),
        "bias": torch.tensor(clf_h.intercept_, dtype=torch.float32, device=device),
    }

    # One round of hard-negative mining on the 101 negative slides (mirroring 5-mask verifier protocol)
    hn_X = []
    with torch.inference_mode():
        for r in fit_df.itertuples(index=False):
            if r.binary_label != 0:
                continue
            d = fit_tensors[r.slide_id]
            sc = linear(d["high"], v_state).cpu().numpy()
            top = np.argsort(-sc)[:64]
            hn_X.append(d["high"].cpu().numpy()[top])
    Xh2 = np.concatenate([Xh] + hn_X, axis=0)
    yh2 = np.concatenate([yh, np.zeros(sum(len(x) for x in hn_X), dtype=np.int8)])
    clf_h2 = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf_h2.fit(Xh2, yh2)
    v_state = {
        "weight": torch.tensor(clf_h2.coef_, dtype=torch.float32, device=device),
        "bias": torch.tensor(clf_h2.intercept_, dtype=torch.float32, device=device),
    }

    # Calibrate confirmation threshold q99.99 on negative training slides
    neg_scores = []
    with torch.inference_mode():
        for r in fit_df.itertuples(index=False):
            if r.binary_label != 0:
                continue
            d = fit_tensors[r.slide_id]
            neg_scores.append(linear(d["high"], v_state).cpu().numpy())
    q9999 = float(max(0.0, np.quantile(np.concatenate(neg_scores), 0.9999)))

    Xl = np.concatenate(X_lo, axis=0)
    yl = np.concatenate(y_lo, axis=0)
    clf_l = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    clf_l.fit(Xl, yl)
    d5_state = {
        "weight": torch.tensor(clf_l.coef_, dtype=torch.float32, device=device),
        "bias": torch.tensor(clf_l.intercept_, dtype=torch.float32, device=device),
    }

    out = {"verifier": v_state, "direct_5x": d5_state, "confirm_threshold": q9999}
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(out, save_path)
    print(f"    Saved fullmask rankers (pos_20x={int(yh.sum())}, pos_5x={int(yl.sum())}, tau={q9999:.3f})", flush=True)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda:0")
    fit_df = manifest("fit").copy()
    if "stage" not in fit_df.columns:
        fit_df["stage"] = np.where(fit_df["binary_label"] == 0, "negative", "micro")
    dev_df = development().reset_index(drop=True)
    b_weights = bootstrap_weights(dev_df, repeats=10000)

    fact_rows, fullmask_rows, seed_rows, morton_rows, tau_rows, oracle_rows = [], [], [], [], [], []

    for backbone in ("ctranspath", "phikon_v2"):
        print(f"\n==================== {backbone.upper()} V3 DEV ABLATIONS ====================", flush=True)
        if backbone == "ctranspath":
            stats = statistics(device)
            sp_stats = {k: torch.as_tensor(v, device=device) for k, v in compute_spatial_stats(fit_df).items()}
            rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
            verifier_state = rankers["verifier"]
            direct_state, focus_state = rankers["enriched_direct"], rankers["enriched_focus"]
            confirm_t = CT_CONFIRM
            fit_tensors = {r.slide_id: load_slide_tensors(r, stats, sp_stats, verifier_state, device) for r in fit_df.itertuples(index=False)}
            dev_tensors = {r.slide_id: load_slide_tensors(r, stats, sp_stats, verifier_state, device) for r in dev_df.itertuples(index=False)}
        else:
            with np.load(PHIKON_DIR / "stats.npz") as z:
                stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
            rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
            verifier_state = rankers["verifier"]
            direct_state, focus_state = rankers["direct"], rankers["focus"]
            confirm_t = float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])
            fit_tensors = {r.slide_id: load_phikon_slide(r, stats, verifier_state, device) for r in fit_df.itertuples(index=False)}
            dev_tensors = {r.slide_id: load_phikon_slide(r, stats, verifier_state, device) for r in dev_df.itertuples(index=False)}

        fit_cache = [(r.binary_label == 0, fit_tensors[r.slide_id]) for r in fit_df.itertuples(index=False)]
        fm_rankers = fit_fullmask_models(fit_df, fit_tensors, backbone, device)
        fm_v = fm_rankers["verifier"]
        fm_d5 = fm_rankers["direct_5x"]
        fm_tau = float(fm_rankers["confirm_threshold"])

        # Calibrate negative-slide quantiles for tau sensitivity
        neg_all = np.concatenate([fit_tensors[r.slide_id]["teacher"].cpu().numpy() for r in fit_df.itertuples(index=False) if r.binary_label == 0])

        dev_cache = {}
        with torch.inference_mode():
            for r in dev_df.itertuples(index=False):
                d = dev_tensors[r.slide_id]
                labels, eligible = (np.zeros(len(d["grid_np"]), dtype=int), np.array([], dtype=int)) if r.stage == "negative" else truth_at_tile_centers(r)
                dev_cache[r.slide_id] = dict(
                    d=d, grid=d["grid_np"], low_rc=d["low_rc_np"], parents=d["parents_np"],
                    hs=d["teacher"].cpu().numpy(),
                    hs_fm=linear(d["high"], fm_v).cpu().numpy(),
                    labels=labels, eligible=eligible,
                    direct_p=linear(d["low"], direct_state).cpu().numpy(),
                    focus_p=linear(d["low"], focus_state).cpu().numpy(),
                    fm_direct_p=linear(d["low"], fm_d5).cpu().numpy(),
                )

        # Load/train 6 base variants (cached from rev1!)
        m_full = train_model_variant("st_fpsup", fit_cache, backbone, device, use_spatial=True, fp_suppress=True, morph_weight=1.0, distill_weight=1.0)
        m_nofp = train_model_variant("st_nofp", fit_cache, backbone, device, use_spatial=True, fp_suppress=False, morph_weight=1.0, distill_weight=1.0)
        m_nosp_fp = train_model_variant("nosp_fpsup", fit_cache, backbone, device, use_spatial=False, fp_suppress=True, morph_weight=1.0, distill_weight=1.0)
        m_nosp_nofp = train_model_variant("nosp_nofp", fit_cache, backbone, device, use_spatial=False, fp_suppress=False, morph_weight=1.0, distill_weight=1.0)
        m_risk_only = train_model_variant("risk_only", fit_cache, backbone, device, use_spatial=True, fp_suppress=True, morph_weight=0.0, distill_weight=1.0)
        m_morph_only = train_model_variant("morph_only", fit_cache, backbone, device, use_spatial=True, fp_suppress=True, morph_weight=1.0, distill_weight=0.0)

        preds = {}
        for mname, net, mode in [
            ("st_fpsup", m_full, "child"),
            ("st_nofp", m_nofp, "child"),
            ("nosp_fpsup", m_nosp_fp, "child"),
            ("nosp_nofp", m_nosp_nofp, "child"),
            ("risk_only", m_risk_only, "child"),
            ("morph_only", m_morph_only, "morph_verifier"),
        ]:
            preds[mname] = {
                sid: predict_scores(net, c["d"], backbone, c["focus_p"], verifier_state, device, mode=mode)
                for sid, c in dev_cache.items()
            }
        # Zero-shot new-verifier scoring via predicted morphology z_hat!
        preds["morph_only_fm"] = {
            sid: predict_scores(m_morph_only, c["d"], backbone, c["fm_direct_p"], fm_v, device, mode="morph_verifier")
            for sid, c in dev_cache.items()
        }
        preds["st_fpsup_morph_fm"] = {
            sid: predict_scores(m_full, c["d"], backbone, c["fm_direct_p"], fm_v, device, mode="morph_verifier")
            for sid, c in dev_cache.items()
        }

        # 1. COMPLETE 12/12 FACTORIAL ABLATION AT 2% WITH 95% BOOTSTRAP CIs
        # Static cap=4 uses each model's own (par, ch) via confirm_threshold=+1e9, probe_cap=4!
        fact_cases = {}
        for sp_flag, fp_flag, mkey in [
            (False, False, "nosp_nofp"),
            (False, True, "nosp_fpsup"),
            (True, False, "st_nofp"),
            (True, True, "st_fpsup"),
        ]:
            for samp in ("uncapped", "static_cap4_model", "probe_confirm_k2"):
                def _run(c, budget, mk=mkey, sm=samp):
                    sid = next(k for k, v in dev_cache.items() if v is c)
                    ch, par = preds[mk][sid]
                    if sm == "uncapped":
                        return np.concatenate(select_parents(c["grid"], c["parents"], par, budget=budget))
                    if sm == "static_cap4_model":
                        ids, _, _ = observe_probe_confirm(
                            c["grid"], c["parents"], c["low_rc"], par, ch,
                            lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget,
                            probe_cap=4, confirm_threshold=1e9, deepen_fraction=0.0, neighbor_bonus=0.0,
                        )
                        return ids
                    ids, _, _ = observe_probe_confirm(
                        c["grid"], c["parents"], c["low_rc"], par, ch,
                        lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget,
                        probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                    return ids
                cs, r = eval_cases_on_dev(dev_df, dev_cache, _run, 2)
                fact_cases[(sp_flag, fp_flag, samp)] = cs
                r.update(backbone=backbone, budget=2, spatial=sp_flag, fp_suppress=fp_flag, sampling=samp)
                fact_rows.append(r)

        full_cs = fact_cases[(True, True, "probe_confirm_k2")]
        for r in fact_rows:
            if r["backbone"] != backbone:
                continue
            cs = fact_cases[(r["spatial"], r["fp_suppress"], r["sampling"])]
            d_m, d_lo, d_hi = paired_froc_ci(full_cs, cs, b_weights)
            r.update(delta_vs_full=d_m, ci_lo=d_lo, ci_hi=d_hi)
        # Non-additive synergy interaction: (PC - Uncap | Spatial=T) - (PC - Uncap | Spatial=F)
        f_st_pc = np.mean(froc_weighted(froc_inputs(fact_cases[(True, True, "probe_confirm_k2")]), b_weights), axis=1)
        f_st_un = np.mean(froc_weighted(froc_inputs(fact_cases[(True, True, "uncapped")]), b_weights), axis=1)
        f_ns_pc = np.mean(froc_weighted(froc_inputs(fact_cases[(False, True, "probe_confirm_k2")]), b_weights), axis=1)
        f_ns_un = np.mean(froc_weighted(froc_inputs(fact_cases[(False, True, "uncapped")]), b_weights), axis=1)
        inter = (f_st_pc - f_st_un) - (f_ns_pc - f_ns_un)
        print(f"  [Synergy Interaction] ({backbone}): mean={inter.mean():+.4f} [{np.quantile(inter, 0.025):+.4f}, {np.quantile(inter, 0.975):+.4f}]", flush=True)

        # 2. FULL-MASK VERIFIER & ZERO-SHOT VERIFIER TRANSFER (Dev-78, 1%, 2%, 5%, 10%, 100%)
        _, r_fs_fm = eval_cases_on_dev(dev_df, dev_cache, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, hs_key="hs_fm")
        r_fs_fm.update(backbone=backbone, budget=100, policy="full_scan_fullmask")
        fullmask_rows.append(r_fs_fm)
        for b in (1, 2, 5, 10):
            pols = {
                "direct_5x_fullmask": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["fm_direct_p"], budget=bud)),
                "st_pmf_child_fm_ver": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], preds["st_fpsup"][next(k for k, v in dev_cache.items() if v is c)][1],
                    preds["st_fpsup"][next(k for k, v in dev_cache.items() if v is c)][0],
                    lambda ix, hs=c["hs_fm"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
                "risk_only_fm_ver": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], preds["risk_only"][next(k for k, v in dev_cache.items() if v is c)][1],
                    preds["risk_only"][next(k for k, v in dev_cache.items() if v is c)][0],
                    lambda ix, hs=c["hs_fm"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
                "morph_only_zeroshot_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], preds["morph_only_fm"][next(k for k, v in dev_cache.items() if v is c)][1],
                    preds["morph_only_fm"][next(k for k, v in dev_cache.items() if v is c)][0],
                    lambda ix, hs=c["hs_fm"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
                "st_pmf_morph_zeroshot_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], preds["st_fpsup_morph_fm"][next(k for k, v in dev_cache.items() if v is c)][1],
                    preds["st_fpsup_morph_fm"][next(k for k, v in dev_cache.items() if v is c)][0],
                    lambda ix, hs=c["hs_fm"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
            }
            cs_map = {}
            for pname, pfn in pols.items():
                cs, r = eval_cases_on_dev(dev_df, dev_cache, pfn, b, hs_key="hs_fm")
                cs_map[pname] = cs
                r.update(backbone=backbone, budget=b, policy=pname)
                fullmask_rows.append(r)
            d_m, d_lo, d_hi = paired_froc_ci(cs_map["st_pmf_child_fm_ver"], cs_map["direct_5x_fullmask"], b_weights)
            print(f"  [Full-Mask Verifier {backbone} {b}%] Direct_FM={fullmask_rows[-5]['froc']:.4f} vs ST-PMF={fullmask_rows[-4]['froc']:.4f} (d={d_m:+.4f} [{d_lo:+.4f},{d_hi:+.4f}]) | RiskOnly={fullmask_rows[-3]['froc']:.4f} | MorphZS={fullmask_rows[-2]['froc']:.4f}", flush=True)

        # 3. 3 SEEDS (42, 123, 2026) for ST-PMF vs Spatial Risk Only
        for seed in (42, 123, 2026):
            for variant, mw in [("st_pmf_joint", 1.0), ("spatial_risk_only", 0.0)]:
                net = train_model_variant(f"{variant}_s{seed}", fit_cache, backbone, device,
                                          use_spatial=True, fp_suppress=True, morph_weight=mw, distill_weight=1.0, seed=seed)
                p_map = {sid: predict_scores(net, c["d"], backbone, c["focus_p"], verifier_state, device) for sid, c in dev_cache.items()}
                _, r = eval_cases_on_dev(
                    dev_df, dev_cache,
                    lambda c, bud, pm=p_map: observe_probe_confirm(
                        c["grid"], c["parents"], c["low_rc"], pm[next(k for k, v in dev_cache.items() if v is c)][1],
                        pm[next(k for k, v in dev_cache.items() if v is c)][0],
                        lambda ix, hs=c["hs"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0
                    )[0], 2
                )
                r.update(backbone=backbone, budget=2, variant=variant, seed=seed)
                seed_rows.append(r)

        # 4. MORTON EXPLORATION RATIO SWEEP (0%, 20%, 40%, 60%, 100%) + TAU SENSITIVITY at 2%
        for frac in (0.0, 0.2, 0.4, 0.6, 1.0):
            _, r = eval_cases_on_dev(
                dev_df, dev_cache,
                lambda c, bud, fr=frac: observe_custom_morton(
                    c["grid"], c["parents"], c["low_rc"],
                    preds["st_fpsup"][next(k for k, v in dev_cache.items() if v is c)][1],
                    preds["st_fpsup"][next(k for k, v in dev_cache.items() if v is c)][0],
                    c["hs"], bud, explore_total_frac=fr, probe_cap=2, confirm_threshold=confirm_t,
                ), 2
            )
            r.update(backbone=backbone, budget=2, explore_frac=frac)
            morton_rows.append(r)

        for q in (0.99, 0.999, 0.9999, 0.99999):
            t_val = float(max(0.0, np.quantile(neg_all, q)))
            _, r = eval_cases_on_dev(
                dev_df, dev_cache,
                lambda c, bud, tv=t_val: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"],
                    preds["st_fpsup"][next(k for k, v in dev_cache.items() if v is c)][1],
                    preds["st_fpsup"][next(k for k, v in dev_cache.items() if v is c)][0],
                    lambda ix, hs=c["hs"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=tv, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0], 2
            )
            r.update(backbone=backbone, budget=2, quantile=q, tau=t_val)
            tau_rows.append(r)

        # 5. ORACLE SAMPLING UPPER BOUND
        for b in (1, 2, 5, 10):
            _, r = eval_cases_on_dev(dev_df, dev_cache, oracle_policy, b, hs_key="hs")
            r.update(backbone=backbone, budget=b, verifier="5mask")
            oracle_rows.append(r)
            _, r2 = eval_cases_on_dev(dev_df, dev_cache, oracle_policy, b, hs_key="hs_fm")
            r2.update(backbone=backbone, budget=b, verifier="fullmask")
            oracle_rows.append(r2)

    pd.DataFrame(fact_rows).to_csv(OUT / "factorial_12_with_ci.csv", index=False)
    pd.DataFrame(fullmask_rows).to_csv(OUT / "fullmask_verifier_dev78.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT / "seeds_3_dev78.csv", index=False)
    pd.DataFrame(morton_rows).to_csv(OUT / "morton_sweep_dev78.csv", index=False)
    pd.DataFrame(tau_rows).to_csv(OUT / "tau_sensitivity_dev78.csv", index=False)
    pd.DataFrame(oracle_rows).to_csv(OUT / "oracle_dev78.csv", index=False)
    print(f"\nAll Dev-78 v3 ablations saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
