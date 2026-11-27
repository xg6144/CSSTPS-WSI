"""Phase 4: Single-shot confirmatory evaluation on the sealed official CAMELYON16 test set (129 WSIs).

Evaluates frozen CTransPath and Phikon-v2 models across 1%, 2%, 5%, and 10% budgets with zero tuning:
  - spatial_coverage, diverse_5x, direct, focus, no_spatial_pc2, st_pmf_pc2 (Ours)
Reports 6-point FROC, 1 FP/WSI sensitivity, lesion reach, and top-3 slide AUROC on:
  (1) All 129 official test slides (macro + micro + negative)
  (2) Micrometastasis + Negative subset
with 10,000 paired stratified slide bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from io import BytesIO

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import openslide
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from pmf.encoder import load_ctranspath, sha256_file
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import match_lesions, peak_indices
from pmf.phikon import EMBED_DIM, encode_phikon_with_spatial, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots
from pmf.wsi import build_tissue_grid
from .anchored_readout import setup
from .cam17_score import evaluation_components
from .cam17plus_cohort import freeze
from .field_failure_attribution import one_fp_threshold
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phase3_baselines import select_baseline
from .phikon_external import LazyPhikonVerifier
from .phikon_extract import PhikonSlideReader
from .phikon_train_eval import OUT as PHIKON_DIR, norm as phikon_norm
from .replay_cam17plus_froc import weighted_sensitivity
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, LazyTileVerifier, encode_low_with_spatial
from .spatial_pmf_fp_suppress import OUT as CT_FPSUP_DIR
from .spatial_pmf_train import OUT as CT_ST_DIR
from .whole_grid_data import ENCODER, ROOT, normalize, statistics
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/phase4_cam16_test_v1"
TEST_MANIFEST = ROOT / "data/manifests/camelyon16_test.csv"
BUDGETS = (1, 2, 5, 10)
POLICIES = ("spatial_coverage", "diverse_5x", "direct", "focus", "no_spatial_pc2", "st_pmf_pc2")


def lock_protocol():
    OUT.mkdir(parents=True, exist_ok=True)
    lock_path = OUT / "protocol_lock.json"
    if lock_path.exists():
        return
    files = [
        TEST_MANIFEST,
        ROOT / "weights/ctranspath/ctranspath.pth",
        FOCUS_STUDY / "rankers.pt",
        CT_FPSUP_DIR / "fpsup_no_context.pt",
        CT_FPSUP_DIR / "fpsup_no_spatial.pt",
        PHIKON_DIR / "rankers.pt",
        PHIKON_DIR / "phikon_st_pmf.pt",
        PHIKON_DIR / "phikon_no_spatial.pt",
        PHIKON_DIR / "calibration.json",
    ]
    payload = {str(p.relative_to(ROOT)): sha256_file(p) for p in files}
    lock_path.write_text(json.dumps(payload, indent=2))


def load_test_manifest() -> pd.DataFrame:
    df = pd.read_csv(TEST_MANIFEST)
    if len(df) != 129 or not df.slide_id.is_unique or not df.official_split.eq("test").all():
        raise ValueError(f"Unexpected official test manifest: {len(df)} rows")
    df["abs_image"] = df["image_path"].map(lambda p: str(ROOT / p))
    df["abs_mask"] = df["mask_path"].map(lambda p: str(ROOT / p))
    return df.sort_values("slide_id").reset_index(drop=True)


@torch.inference_mode()
def run_predict(backbone: str, device_str: str, shard: int, shards: int):
    lock_protocol()
    device = setup(42, device_str)
    pred_dir = OUT / f"preds_{backbone}"
    pred_dir.mkdir(parents=True, exist_ok=True)

    if backbone == "ctranspath":
        weights = ROOT / "weights/ctranspath/ctranspath.pth"
        if sha256_file(weights) != ENCODER:
            raise ValueError("Unexpected CTransPath weights")
        encoder = load_ctranspath(weights, device=device)
        stats = statistics(device)
        with np.load(CT_ST_DIR / "spatial_stats.npz") as z:
            sp_stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
        verifier_state = rankers["verifier"]
        direct_state, focus_state = rankers["enriched_direct"], rankers["enriched_focus"]
        st_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_context.pt", weights_only=True, map_location=device))
        st_model.eval()
        ns_model = SpatialTokenPMF(use_spatial_tokens=False, use_slide_context=True).to(device)
        ns_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_spatial.pt", weights_only=True, map_location=device))
        ns_model.eval()
        confirm_t = CT_CONFIRM
    else:
        encoder = load_phikon_v2(device)
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
        verifier_state = rankers["verifier"]
        direct_state, focus_state = rankers["direct"], rankers["focus"]
        st_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(PHIKON_DIR / "phikon_st_pmf.pt", weights_only=True, map_location=device))
        st_model.eval()
        ns_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=False, use_slide_context=False).to(device)
        ns_model.load_state_dict(torch.load(PHIKON_DIR / "phikon_no_spatial.pt", weights_only=True, map_location=device))
        ns_model.eval()
        confirm_t = float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

    df = load_test_manifest()
    subset = df.iloc[shard::shards]
    t0 = time.perf_counter()

    for idx_i, row in enumerate(subset.itertuples(index=False), 1):
        dest = pred_dir / f"{row.slide_id}.npz"
        if dest.exists():
            continue
        meta, arrays, _ = build_tissue_grid(row.abs_image)
        grid, parents, low_rc = arrays["high_grid_rc"], arrays["parent_indices"], arrays["low_grid_rc"]
        slots_t = torch.as_tensor(child_slots(grid), device=device, dtype=torch.long)
        parents_t = torch.as_tensor(parents, device=device, dtype=torch.long)
        low_rc_t = torch.as_tensor(low_rc, device=device, dtype=torch.long)

        if backbone == "ctranspath":
            reader = SlideReader(row.abs_image, meta, arrays, encoder, device)
            lazy = LazyTileVerifier(reader, stats, verifier_state, device, len(grid))
            try:
                low_raw, s2_raw, s3_raw = encode_low_with_spatial(reader, meta["low_tiles"], encoder, device)
                low = normalize(low_raw, "low", stats)
                s2 = ((s2_raw.float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).half()
                s3 = ((s3_raw.float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).half()
                direct_p = linear(low, direct_state).cpu().numpy()
                focus_p = linear(low, focus_state).cpu().numpy()

                _, st_child_l, st_par_l = st_model(low, low_rc_t, parents_t, slots_t, low_s3=s3, low_s2=s2)
                _, ns_child_l, ns_par_l = ns_model(low, low_rc_t, parents_t, slots_t, low_s3=s3, low_s2=s2)
                out_arrays = _run_all_policies(
                    row.slide_id, meta, grid, parents, low_rc, len(low), parents_t,
                    direct_p, focus_p, st_child_l, st_par_l, ns_child_l, ns_par_l,
                    lazy.reveal, confirm_t, device,
                )
            finally:
                reader.close()
        else:
            reader = PhikonSlideReader(row.abs_image, meta, arrays["low_xy_level0"], arrays["high_xy_level0"])
            lazy = LazyPhikonVerifier(reader, encoder, stats, verifier_state, device, len(grid))
            try:
                lo_list, sp_list = [], []
                for start in range(0, meta["low_tiles"], 128):
                    batch = np.arange(start, min(start + 128, meta["low_tiles"]))
                    pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
                    cls, sp = encode_phikon_with_spatial(encoder, pixels)
                    lo_list.append(cls)
                    sp_list.append(sp)
                low = phikon_norm(torch.cat(lo_list), "low", stats)
                sp = phikon_norm(torch.cat(sp_list), "sp", stats)
                direct_p = linear(low, direct_state).cpu().numpy()
                focus_p = linear(low, focus_state).cpu().numpy()

                _, st_child_l, st_par_l = st_model(low, low_rc_t, parents_t, slots_t, low_s3=sp)
                _, ns_child_l, ns_par_l = ns_model(low, low_rc_t, parents_t, slots_t, low_s3=sp)
                out_arrays = _run_all_policies(
                    row.slide_id, meta, grid, parents, low_rc, len(low), parents_t,
                    direct_p, focus_p, st_child_l, st_par_l, ns_child_l, ns_par_l,
                    lazy.reveal, confirm_t, device,
                )
            finally:
                reader.close()

        union = np.flatnonzero(lazy.seen).astype(np.int32)
        out_arrays["union"] = union
        out_arrays["scores"] = lazy.scores[union]
        buf = BytesIO()
        np.savez_compressed(buf, **out_arrays)
        freeze(dest, buf.getvalue())
        if idx_i % 5 == 0 or idx_i == len(subset):
            print(f"[test129 {backbone} shard {shard}] {idx_i}/{len(subset)} ({row.slide_id}, {time.perf_counter()-t0:.1f}s)", flush=True)


def _run_all_policies(
    slide_id, meta, grid, parents, low_rc, n_low, parents_t,
    direct_p, focus_p, st_child_l, st_par_l, ns_child_l, ns_par_l,
    reveal_fn, confirm_t, device,
):
    max_st = torch.full((n_low,), -20.0, device=device)
    max_st.scatter_reduce_(0, parents_t, st_child_l, reduce="amax", include_self=False)
    st_par = 0.5 * focus_p + 0.5 * (0.5 * max_st + 0.5 * st_par_l).cpu().numpy()
    st_child = st_child_l.cpu().numpy()

    max_ns = torch.full((n_low,), -20.0, device=device)
    max_ns.scatter_reduce_(0, parents_t, ns_child_l, reduce="amax", include_self=False)
    ns_par = 0.5 * focus_p + 0.5 * (0.5 * max_ns + 0.5 * ns_par_l).cpu().numpy()
    ns_child = ns_child_l.cpu().numpy()

    out = dict(slide_id=slide_id, grid=grid, metadata=json.dumps(meta))
    for b in BUDGETS:
        for pol in POLICIES:
            if pol in ("spatial_coverage", "diverse_5x"):
                ids = select_baseline(pol, grid, parents, direct_p, b)
                reveal_fn(ids)
            elif pol == "direct":
                ids = np.concatenate(select_parents(grid, parents, direct_p, budget=b))
                reveal_fn(ids)
            elif pol == "focus":
                ids = np.concatenate(select_parents(grid, parents, focus_p, budget=b))
                reveal_fn(ids)
            elif pol == "no_spatial_pc2":
                ids, _, _ = observe_probe_confirm(
                    grid, parents, low_rc, ns_par, ns_child, reveal_fn,
                    budget_percent=b, probe_cap=2, confirm_threshold=confirm_t,
                    deepen_fraction=0.4, neighbor_bonus=4.0,
                )
            elif pol == "st_pmf_pc2":
                ids, _, _ = observe_probe_confirm(
                    grid, parents, low_rc, st_par, st_child, reveal_fn,
                    budget_percent=b, probe_cap=2, confirm_threshold=confirm_t,
                    deepen_fraction=0.4, neighbor_bonus=4.0,
                )
            out[f"b{b}_{pol}"] = ids.astype(np.int32)
    return out


def stratified_slide_bootstrap(labels_bin: np.ndarray, reps: int = 10000, seed: int = 20261124) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = np.zeros((reps, len(labels_bin)), dtype=np.float32)
    for cls in np.unique(labels_bin):
        idx = np.flatnonzero(labels_bin == cls)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=reps)
    return np.vstack([np.ones((1, len(labels_bin)), dtype=np.float32), w])


def run_score():
    df = load_test_manifest()
    print("Official CAMELYON16 Test Set composition:")
    print(df["lesion_class"].value_counts().to_string())

    # Precompute official CAMELYON16 ground-truth components once for all 129 slides.
    gt_cache = {}
    for row in df.itertuples(index=False):
        with np.load(OUT / f"preds_ctranspath/{row.slide_id}.npz", allow_pickle=False) as z:
            grid = z["grid"]
            meta = json.loads(z["metadata"].item())
        mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
        dims = (meta["width"], meta["height"])
        xy = np.floor(grid[:, ::-1].astype(np.float64) * 128.0 / mpp) + 64.0 / mpp
        if row.label == "normal":
            labels = np.zeros(len(grid), dtype=np.int32)
            eligible = np.array([], dtype=np.int32)
        else:
            with openslide.OpenSlide(row.abs_mask) as mask_s:
                level = mask_s.get_best_level_for_downsample(8.0 / np.sqrt(mpp.prod()))
                ds = mask_s.level_downsamples[level]
                size = tuple(np.ceil(np.array(dims) / ds).astype(int))
                native = np.asarray(mask_s.read_region((0, 0), level, size))[:, :, 0] == 2
            components, eligible = evaluation_components(native, *(mpp[::-1] * ds))
            x_idx = np.floor(xy[:, 0] / ds).astype(np.int64)
            y_idx = np.floor(xy[:, 1] / ds).astype(np.int64)
            labels = np.zeros(len(grid), dtype=np.int32)
            valid = (x_idx >= 0) & (y_idx >= 0) & (x_idx < components.shape[1]) & (y_idx < components.shape[0])
            labels[valid] = components[y_idx[valid], x_idx[valid]]
        gt_cache[row.slide_id] = (labels, eligible)

    all_rows = []
    subsets = [
        ("all129", df),
        ("micro_neg", df[df["lesion_class"].isin(["micro", "negative"])].reset_index(drop=True)),
    ]

    for backbone in ("ctranspath", "phikon_v2"):
        pred_dir = OUT / f"preds_{backbone}"
        cases, reaches, top3_scores = {}, {}, {}
        for row in df.itertuples(index=False):
            labels, eligible = gt_cache[row.slide_id]
            with np.load(pred_dir / f"{row.slide_id}.npz", allow_pickle=False) as z:
                grid, union, scores = z["grid"], z["union"], z["scores"]
                for b in BUDGETS:
                    for pol in POLICIES:
                        ids = z[f"b{b}_{pol}"]
                        pos = np.searchsorted(union, ids)
                        np.testing.assert_array_equal(union[pos], ids)
                        sc = scores[pos]
                        peaks = peak_indices(grid, ids, sc)
                        cases[row.slide_id, b, pol] = match_lesions(sc[peaks], labels[ids[peaks]], eligible)
                        reaches[row.slide_id, b, pol] = (sum(int(np.any(labels[ids] == f)) for f in eligible), len(eligible))
                        top3_scores[row.slide_id, b, pol] = float(np.sort(sc)[-min(3, len(sc)):].mean())

        for sub_name, sub_df in subsets:
            y_bin = (sub_df["label"] == "tumor").astype(int).to_numpy()
            w = stratified_slide_bootstrap(y_bin, reps=10000, seed=20261124)
            tot_lesions = sum(reaches[sid, 1, "direct"][1] for sid in sub_df.slide_id)
            print(f"\n================ CAMELYON16 OFFICIAL TEST: {backbone.upper()} [{sub_name}: {len(sub_df)} slides, {tot_lesions} lesions] ================")
            for b in BUDGETS:
                ours_recs = [cases[sid, b, "st_pmf_pc2"] for sid in sub_df.slide_id]
                ours_froc = weighted_sensitivity(ours_recs, w).mean(axis=1)
                print(f"  [Budget {b:2d}%]")
                for pol in POLICIES:
                    recs = [cases[sid, b, pol] for sid in sub_df.slide_id]
                    curve = weighted_sensitivity(recs, w)
                    f = curve.mean(axis=1)
                    diff = ours_froc - f
                    lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                    r = sum(reaches[sid, b, pol][0] for sid in sub_df.slide_id)
                    auc = float(roc_auc_score(y_bin, [top3_scores[sid, b, pol] for sid in sub_df.slide_id]))
                    sig = " **OURS>BASE SIG**" if (pol != "st_pmf_pc2" and lo > 0) else ""
                    print(f"    {pol:18s}: FROC={f[0]:.4f} (1FP={curve[0,2]:.3f}) AUROC={auc:.4f} reach={r:3d}/{tot_lesions} ours-pol={diff[0]:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}")
                    all_rows.append(dict(
                        backbone=backbone, subset=sub_name, slides=len(sub_df), lesions=tot_lesions,
                        budget=b, policy=pol, froc=f[0], sens_1fp=curve[0,2], slide_auroc=auc,
                        reach=r, ours_minus_pol=diff[0], lo95=lo, hi95=hi, thr_1fp=one_fp_threshold(recs),
                    ))

    out_csv = OUT / "official_test129_summary.csv"
    pd.DataFrame(all_rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--backbone", choices=("ctranspath", "phikon_v2"), required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=4)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.cmd == "predict":
        run_predict(args.backbone, args.device, args.shard, args.shards)
    else:
        run_score()


if __name__ == "__main__":
    main()
