"""P0 Revision Experiments for IEEE TMI v2:
  1. Full Scan (100%) FROC, 1FP sensitivity, and 20x verifier tile AUROC/AUPRC on CAMELYON16 Dev 78 (both backbones)
     and CAMELYON17 Cohort-34 (CTransPath cached features).
  2. Complete 2x2x2 Factorial Ablation (Spatial Tokens x FP-Suppression x Sampling [Cap16 / Static Cap4 / Probe-Confirm k=2]).
  3. Morphology Necessity Ablation (Spatial Risk Only vs Morphology-Only+Verifier vs ST-PMF Joint vs Shuffled 4x4 Tokens).
  4. Hyperparameter Sensitivity (k in {1,2,4}, alpha in {0.2,0.4,0.6}, gamma in {0,2,4,8}, neg_clamp in {-2,-5,-10}).
"""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import h5py
import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.phikon import EMBED_DIM
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from .anchored_readout import setup
from .cam17_score import evaluation_components, truth_at_tile_centers
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import development
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phase3_baselines import select_diverse_coarse
from .phikon_train_eval import OUT as PHIKON_DIR, load_slide as load_phikon_slide
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM
from .spatial_pmf_train import compute_spatial_stats, load_slide_tensors
from .whole_grid_data import LABELS, ROOT, manifest, normalize, statistics


OUT = ROOT / "runs/experiments/tmi_rev1_ablations"


def eval_policy_on_dev(dev_df, cache, policy_fn, budget: int):
    cases, reaches = [], []
    for row in dev_df.itertuples(index=False):
        c = cache[row.slide_id]
        ids = policy_fn(c, budget)
        sc = c["hs"][ids]
        peaks = peak_indices(c["grid"], ids, sc)
        cases.append(match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"]))
        reaches.append(sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]))
    w = np.ones((1, len(dev_df)), dtype=np.float32)
    curve = froc_weighted(froc_inputs(cases), w)[0]
    return dict(
        froc=float(np.mean(curve)),
        sens_1fp=float(curve[2]),
        reach=int(sum(reaches)),
        lesions=30,
        thr_1fp=float(one_fp_threshold(cases)),
    )


def train_model_variant(
    ckpt_name: str,
    fit_cache: list[tuple[bool, dict]],
    backbone: str,
    device: torch.device,
    use_spatial: bool = True,
    fp_suppress: bool = True,
    morph_weight: float = 1.0,
    distill_weight: float = 1.0,
    neg_clamp: float = -10.0,
    epochs: int = 20,
    seed: int = 42,
):
    ckpt = OUT / f"{backbone}_{ckpt_name}.pt"
    if backbone == "ctranspath":
        model = SpatialTokenPMF(s3_dim=768, s2_dim=384, out_dim=768, hidden=256,
                                use_spatial_tokens=use_spatial, use_slide_context=False).to(device)
    else:
        model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                use_spatial_tokens=use_spatial, use_slide_context=False).to(device)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
        model.eval()
        return model

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for idx in rng.permutation(len(fit_cache)):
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
            target_h = d["high"][sel].float()
            if fp_suppress and is_neg:
                target_t = torch.full((len(sel),), neg_clamp, device=device)
            else:
                target_t = d["teacher"][sel].float().clamp(-10.0, 10.0)

            if backbone == "ctranspath":
                pred_m, child_l, parent_l = model(d["low"], d["low_rc"], p_sel, s_sel,
                                                  low_s3=d["s3"][p_sel, s_sel], low_s2=d["s2"][p_sel, s_sel])
            else:
                pred_m, child_l, parent_l = model(d["low"], d["low_rc"], p_sel, s_sel, low_s3=d["sp"][p_sel, s_sel])

            loss = pred_m.new_zeros(())
            if morph_weight > 0:
                l_morph = F.smooth_l1_loss(pred_m, target_h) + 0.5 * (1.0 - F.cosine_similarity(pred_m, target_h, dim=-1)).mean()
                loss = loss + morph_weight * l_morph
            if distill_weight > 0:
                l_child = F.binary_cross_entropy_with_logits(child_l / 2.0, torch.sigmoid(target_t / 2.0)) + 0.05 * F.smooth_l1_loss(child_l, target_t)
                m_par = len(d["low"])
                has_child = torch.zeros(m_par, dtype=torch.bool, device=device)
                has_child[d["parents"]] = True
                if fp_suppress and is_neg:
                    par_t = torch.full((m_par,), neg_clamp, device=device)
                else:
                    par_t = torch.full((m_par,), -10.0, device=device)
                    par_t.scatter_reduce_(0, d["parents"], d["teacher"].float().clamp(-10.0, 10.0), reduce="amax", include_self=False)
                l_par = F.binary_cross_entropy_with_logits(parent_l[has_child] / 2.0, torch.sigmoid(par_t[has_child] / 2.0))
                loss = loss + distill_weight * (l_child + 0.5 * l_par)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    model.eval()
    return model


@torch.inference_mode()
def predict_scores(model, d, backbone, focus_p, verifier_state, device, mode="child", shuffle_slots=False):
    slots = d["slots"]
    if shuffle_slots:
        # Deterministically permute the 16 intra-parent child slots per parent
        rng = torch.Generator(device=device).manual_seed(20261124)
        perm = torch.randperm(16, generator=rng, device=device)
        slots = perm[slots]
    if backbone == "ctranspath":
        pred_m, child_l, parent_l = model(d["low"], d["low_rc"], d["parents"], slots, low_s3=d["s3"], low_s2=d["s2"])
    else:
        pred_m, child_l, parent_l = model(d["low"], d["low_rc"], d["parents"], slots, low_s3=d["sp"])

    if mode == "morph_verifier":
        c_t = linear(pred_m, verifier_state)
    else:
        c_t = child_l
    max_c = torch.full((len(d["low"]),), -20.0, device=device)
    max_c.scatter_reduce_(0, d["parents"], c_t, reduce="amax", include_self=False)
    par = 0.5 * focus_p + 0.5 * (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
    return c_t.cpu().numpy(), par


def compute_cam17_cohort34_fullscan(device):
    """Compute exact 100% Full-Scan FROC & tile AUROC on cached CAMELYON17 Cohort-34 (CTransPath)."""
    c34 = pd.read_csv(ROOT / "runs/experiments/cam17_micro_field_v1/cohort.csv")
    stats = statistics(device)
    rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
    verifier_state = rankers["verifier"]
    cases, reaches, all_y, all_s = [], [], [], []
    with torch.inference_mode():
        for row in c34.itertuples(index=False):
            with h5py.File(row.feature_path, "r") as h:
                hi = normalize(h["high_features"][:], "high", stats)
                grid = h["high_grid_rc"][:]
                meta = json.loads(h.attrs["metadata_json"])
            sc = linear(hi, verifier_state).cpu().numpy()
            mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
            dims = (meta["width"], meta["height"])
            xy = np.floor(grid[:, ::-1].astype(np.float64) * 128.0 / mpp) + 64.0 / mpp
            if row.stage == "negative":
                labels, eligible = np.zeros(len(grid), dtype=np.int32), np.array([], dtype=np.int32)
            else:
                with openslide.OpenSlide(row.mask_path) as ms:
                    lvl = ms.get_best_level_for_downsample(8.0 / np.sqrt(mpp.prod()))
                    ds = ms.level_downsamples[lvl]
                    size = tuple(np.ceil(np.array(dims) / ds).astype(int))
                    native = np.asarray(ms.read_region((0, 0), lvl, size))[:, :, 0] == 2
                comps, eligible = evaluation_components(native, *(mpp[::-1] * ds))
                xi = np.floor(xy[:, 0] / ds).astype(np.int64)
                yi = np.floor(xy[:, 1] / ds).astype(np.int64)
                labels = np.zeros(len(grid), dtype=np.int32)
                valid = (xi >= 0) & (yi >= 0) & (xi < comps.shape[1]) & (yi < comps.shape[0])
                labels[valid] = comps[yi[valid], xi[valid]]
            ids = np.arange(len(grid), dtype=np.int64)
            peaks = peak_indices(grid, ids, sc)
            cases.append(match_lesions(sc[peaks], labels[ids[peaks]], eligible))
            reaches.append(sum(int(np.any(labels == f)) for f in eligible))
            all_y.append((labels > 0).astype(np.int8))
            all_s.append(sc)
    w = np.ones((1, len(c34)), dtype=np.float32)
    curve = froc_weighted(froc_inputs(cases), w)[0]
    y_cat, s_cat = np.concatenate(all_y), np.concatenate(all_s)
    res = dict(
        dataset="cam17_cohort34", backbone="ctranspath", budget=100,
        froc=float(np.mean(curve)), sens_1fp=float(curve[2]),
        reach=int(sum(reaches)), lesions=51, thr_1fp=float(one_fp_threshold(cases)),
        tile_auroc=float(roc_auc_score(y_cat, s_cat)),
        tile_auprc=float(average_precision_score(y_cat, s_cat)),
    )
    print(f"\n[Full Scan 100%] CAMELYON17 Cohort-34 (CTransPath): FROC={res['froc']:.4f}, 1FP={res['sens_1fp']:.3f}, reach={res['reach']}/51, thr={res['thr_1fp']:.2f}, Tile AUROC={res['tile_auroc']:.4f}, AUPRC={res['tile_auprc']:.4f}")
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    device = setup(42, "cuda:0")
    fit_df = manifest("fit")
    dev_df = development().reset_index(drop=True)

    fullscan_rows = [compute_cam17_cohort34_fullscan(device)]
    factorial_rows = []
    morph_rows = []
    sens_rows = []

    for backbone in ("ctranspath", "phikon_v2"):
        print(f"\n==================== {backbone.upper()} P0 ABLATIONS ====================", flush=True)
        if backbone == "ctranspath":
            stats = statistics(device)
            sp_stats = {k: torch.as_tensor(v, device=device) for k, v in compute_spatial_stats(fit_df).items()}
            rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
            verifier_state = rankers["verifier"]
            direct_state, focus_state = rankers["enriched_direct"], rankers["enriched_focus"]
            confirm_t = CT_CONFIRM
            fit_cache = [(r.binary_label == 0, load_slide_tensors(r, stats, sp_stats, verifier_state, device)) for r in fit_df.itertuples(index=False)]
            dev_tensors = {r.slide_id: load_slide_tensors(r, stats, sp_stats, verifier_state, device) for r in dev_df.itertuples(index=False)}
        else:
            with np.load(PHIKON_DIR / "stats.npz") as z:
                stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
            rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
            verifier_state = rankers["verifier"]
            direct_state, focus_state = rankers["direct"], rankers["focus"]
            confirm_t = float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])
            fit_cache = [(r.binary_label == 0, load_phikon_slide(r, stats, verifier_state, device)) for r in fit_df.itertuples(index=False)]
            dev_tensors = {r.slide_id: load_phikon_slide(r, stats, verifier_state, device) for r in dev_df.itertuples(index=False)}

        # Build dev cache + compute 100% Full Scan FROC & Verifier Tile AUROC/AUPRC!
        dev_cache = {}
        all_y, all_s = [], []
        for r in dev_df.itertuples(index=False):
            d = dev_tensors[r.slide_id]
            labels, eligible = (np.zeros(len(d["grid_np"]), dtype=int), np.array([], dtype=int)) if r.stage == "negative" else truth_at_tile_centers(r)
            hs = d["teacher"].cpu().numpy()
            dev_cache[r.slide_id] = dict(
                d=d, grid=d["grid_np"], low_rc=d["low_rc_np"], parents=d["parents_np"],
                hs=hs, labels=labels, eligible=eligible,
                direct_p=linear(d["low"], direct_state).cpu().numpy(),
                focus_p=linear(d["low"], focus_state).cpu().numpy(),
            )
            all_y.append((labels > 0).astype(np.int8))
            all_s.append(hs)

        fs = eval_policy_on_dev(dev_df, dev_cache, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100)
        y_cat, s_cat = np.concatenate(all_y), np.concatenate(all_s)
        fs.update(dataset="cam16_dev78", backbone=backbone, budget=100,
                  tile_auroc=float(roc_auc_score(y_cat, s_cat)),
                  tile_auprc=float(average_precision_score(y_cat, s_cat)))
        fullscan_rows.append(fs)
        print(f"  [Full Scan 100%] Dev78 ({backbone}): FROC={fs['froc']:.4f}, 1FP={fs['sens_1fp']:.3f}, reach={fs['reach']}/30, thr={fs['thr_1fp']:.2f}, Tile AUROC={fs['tile_auroc']:.4f}, AUPRC={fs['tile_auprc']:.4f}", flush=True)

        # Train the needed model variants (~20s each on H100!)
        m_full = train_model_variant("st_fpsup", fit_cache, backbone, device, use_spatial=True, fp_suppress=True, morph_weight=1.0, distill_weight=1.0)
        m_nofp = train_model_variant("st_nofp", fit_cache, backbone, device, use_spatial=True, fp_suppress=False, morph_weight=1.0, distill_weight=1.0)
        m_nosp_fp = train_model_variant("nosp_fpsup", fit_cache, backbone, device, use_spatial=False, fp_suppress=True, morph_weight=1.0, distill_weight=1.0)
        m_nosp_nofp = train_model_variant("nosp_nofp", fit_cache, backbone, device, use_spatial=False, fp_suppress=False, morph_weight=1.0, distill_weight=1.0)
        m_risk_only = train_model_variant("risk_only", fit_cache, backbone, device, use_spatial=True, fp_suppress=True, morph_weight=0.0, distill_weight=1.0)
        m_morph_only = train_model_variant("morph_only", fit_cache, backbone, device, use_spatial=True, fp_suppress=True, morph_weight=1.0, distill_weight=0.0)

        # Precompute per-slide predictions for each trained model
        preds = {}
        for mname, net, mode, shuf in [
            ("st_fpsup", m_full, "child", False),
            ("st_nofp", m_nofp, "child", False),
            ("nosp_fpsup", m_nosp_fp, "child", False),
            ("nosp_nofp", m_nosp_nofp, "child", False),
            ("risk_only", m_risk_only, "child", False),
            ("morph_only", m_morph_only, "morph_verifier", False),
            ("shuffled_st", m_full, "child", True),
        ]:
            preds[mname] = {
                sid: predict_scores(net, c["d"], backbone, c["focus_p"], verifier_state, device, mode=mode, shuffle_slots=shuf)
                for sid, c in dev_cache.items()
            }

        # 2. Full Factorial Ablation (2x2x3: Spatial x FP-Suppress x Sampling [Uncapped / Static Cap4 / Probe-Confirm k=2]) at 2% & 5%
        for b in (1, 2, 5, 10):
            for sp_flag, fp_flag, mkey in [
                (False, False, "nosp_nofp"),
                (False, True, "nosp_fpsup"),
                (True, False, "st_nofp"),
                (True, True, "st_fpsup"),
            ]:
                for samp in ("uncapped", "static_cap4", "probe_confirm_k2"):
                    def _run(c, budget, mk=mkey, sm=samp):
                        sid = next(k for k, v in dev_cache.items() if v is c)
                        ch, par = preds[mk][sid]
                        if sm == "uncapped":
                            return np.concatenate(select_parents(c["grid"], c["parents"], par, budget=budget))
                        if sm == "static_cap4":
                            return select_diverse_coarse(c["grid"], c["parents"], par, budget=budget, cap=4)
                        ids, _, _ = observe_probe_confirm(
                            c["grid"], c["parents"], c["low_rc"], par, ch,
                            lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget,
                            probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                        return ids
                    r = eval_policy_on_dev(dev_df, dev_cache, _run, b)
                    r.update(backbone=backbone, budget=b, spatial=sp_flag, fp_suppress=fp_flag, sampling=samp)
                    factorial_rows.append(r)

        # 3. Morphology Necessity & Shuffled 4x4 Token Ablation (using Probe-Confirm k=2)
        for b in (1, 2, 5, 10):
            for mkey, mlabel in [
                ("risk_only", "Spatial Risk Only (no morph loss)"),
                ("morph_only", "Morphology Only + Verifier"),
                ("shuffled_st", "Shuffled 4x4 Spatial Tokens"),
                ("st_fpsup", "ST-PMF Joint (Ours)"),
            ]:
                def _run_m(c, budget, mk=mkey):
                    sid = next(k for k, v in dev_cache.items() if v is c)
                    ch, par = preds[mk][sid]
                    ids, _, _ = observe_probe_confirm(
                        c["grid"], c["parents"], c["low_rc"], par, ch,
                        lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget,
                        probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0,
                    )
                    return ids
                r = eval_policy_on_dev(dev_df, dev_cache, _run_m, b)
                r.update(backbone=backbone, budget=b, variant=mlabel)
                morph_rows.append(r)

        # 4. Hyperparameter Sensitivity at 2% budget (k, alpha, gamma, neg_clamp)
        for k_val in (1, 2, 4):
            def _rk(c, budget, kv=k_val):
                sid = next(k for k, v in dev_cache.items() if v is c)
                ch, par = preds["st_fpsup"][sid]
                ids, _, _ = observe_probe_confirm(c["grid"], c["parents"], c["low_rc"], par, ch, lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget, probe_cap=kv, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                return ids
            r = eval_policy_on_dev(dev_df, dev_cache, _rk, 2)
            r.update(backbone=backbone, param="probe_cap_k", value=str(k_val))
            sens_rows.append(r)

        for a_val in (0.2, 0.4, 0.6):
            def _ra(c, budget, av=a_val):
                sid = next(k for k, v in dev_cache.items() if v is c)
                ch, par = preds["st_fpsup"][sid]
                ids, _, _ = observe_probe_confirm(c["grid"], c["parents"], c["low_rc"], par, ch, lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=av, neighbor_bonus=4.0)
                return ids
            r = eval_policy_on_dev(dev_df, dev_cache, _ra, 2)
            r.update(backbone=backbone, param="deepen_alpha", value=str(a_val))
            sens_rows.append(r)

        for g_val in (0.0, 2.0, 4.0, 8.0):
            def _rg(c, budget, gv=g_val):
                sid = next(k for k, v in dev_cache.items() if v is c)
                ch, par = preds["st_fpsup"][sid]
                ids, _, _ = observe_probe_confirm(c["grid"], c["parents"], c["low_rc"], par, ch, lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=gv)
                return ids
            r = eval_policy_on_dev(dev_df, dev_cache, _rg, 2)
            r.update(backbone=backbone, param="neighbor_gamma", value=str(g_val))
            sens_rows.append(r)

        for nc in (-2.0, -5.0, -10.0):
            m_nc = m_full if nc == -10.0 else train_model_variant(f"clamp_{int(abs(nc))}", fit_cache, backbone, device, use_spatial=True, fp_suppress=True, neg_clamp=nc)
            nc_preds = {sid: predict_scores(m_nc, c["d"], backbone, c["focus_p"], verifier_state, device) for sid, c in dev_cache.items()}
            def _rnc(c, budget, npd=nc_preds):
                sid = next(k for k, v in dev_cache.items() if v is c)
                ch, par = npd[sid]
                ids, _, _ = observe_probe_confirm(c["grid"], c["parents"], c["low_rc"], par, ch, lambda ix, hs=c["hs"]: hs[ix], budget_percent=budget, probe_cap=2, confirm_threshold=confirm_t, deepen_fraction=0.4, neighbor_bonus=4.0)
                return ids
            r = eval_policy_on_dev(dev_df, dev_cache, _rnc, 2)
            r.update(backbone=backbone, param="neg_clamp", value=str(nc))
            sens_rows.append(r)

    pd.DataFrame(fullscan_rows).to_csv(OUT / "fullscan_summary.csv", index=False)
    pd.DataFrame(factorial_rows).to_csv(OUT / "factorial_ablation.csv", index=False)
    pd.DataFrame(morph_rows).to_csv(OUT / "morphology_ablation.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(OUT / "hyperparam_sensitivity.csv", index=False)

    print("\n=== FACTORIAL ABLATION @ 2% BUDGET (Dev 78) ===")
    fdf = pd.DataFrame(factorial_rows)
    print(fdf[fdf.budget == 2][["backbone", "spatial", "fp_suppress", "sampling", "froc", "reach", "thr_1fp"]].to_string(index=False))

    print("\n=== MORPHOLOGY & SHUFFLED TOKEN ABLATION @ 2% BUDGET (Dev 78) ===")
    mdf = pd.DataFrame(morph_rows)
    print(mdf[mdf.budget == 2][["backbone", "variant", "froc", "sens_1fp", "reach", "thr_1fp"]].to_string(index=False))

    print("\n=== HYPERPARAMETER SENSITIVITY @ 2% BUDGET (Dev 78) ===")
    sdf = pd.DataFrame(sens_rows)
    print(sdf[["backbone", "param", "value", "froc", "reach", "thr_1fp"]].to_string(index=False))


if __name__ == "__main__":
    main()
