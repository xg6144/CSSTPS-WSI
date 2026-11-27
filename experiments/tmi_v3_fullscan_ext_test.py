"""IEEE TMI v3 4-GPU Full-Scan (100%), External Morphology OOD, Full-Mask Verifier,
Prefix-Nested Path Check, 2% 5-Stage Failure Attribution, and 30-WSI Runtime Benchmark.

Runs per-slide 100% 20x + 5x inference ONCE per WSI across 4x H100 GPUs (using
multi-threaded OpenSlide reading + batch 256 GPU encoding, ~6-8s/WSI) on:
  - Sealed Official CAMELYON16 Test Set (129 WSIs, 226 lesions)
  - External CAMELYON17 All-110 (110 WSIs, 131 lesions)
for BOTH CTransPath and Phikon-v2, caching compact per-slide .npz summaries
(grid, parents, low_rc, labels, eligible, hs_5mask, hs_fullmask, direct_p, focus_p,
 fm_direct_p, st_ch, st_par, risk_ch, risk_par, morph_fm_ch, morph_fm_par) so all
post-hoc / confirmatory evaluations and 10,000-resample paired bootstrap CIs run
in seconds!
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import openslide
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

from pmf.encoder import load_ctranspath, sha256_file
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices
from pmf.phikon import EMBED_DIM, encode_phikon_with_spatial, load_phikon_v2
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots, coverage_order
from pmf.wsi import build_tissue_grid
from .anchored_readout import setup
from .cam17_score import evaluation_components
from .cam17plus_cohort import XMLS, freeze, xml_polygons
from .cam17plus_score import center_labels, rasterize
from .field_failure_attribution import one_fp_threshold
from .field_verifier_pilot import bootstrap_weights
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .phase4_cam16_test import load_test_manifest
from .phikon_extract import PhikonSlideReader
from .phikon_train_eval import OUT as PHIKON_DIR, norm as phikon_norm
from .replay_cam17plus_froc import weighted_sensitivity
from .spatial_pmf_external import CONFIRM_THRESHOLD as CT_CONFIRM, encode_low_with_spatial, load_external_manifest
from .spatial_pmf_fp_suppress import OUT as CT_FPSUP_DIR
from .spatial_pmf_train import OUT as CT_ST_DIR
from .tmi_rev1_experiments import OUT as REV1_DIR
from .tmi_v3_dev_ablations import OUT as V3_DEV_DIR
from .whole_grid_data import ENCODER, ROOT, normalize, statistics
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/tmi_v3_fullscan"
BUDGETS = (1, 2, 5, 10)


class FastTileLoader:
    """Thread-safe multi-worker OpenSlide tile reader for rapid 100% 20x WSI scanning."""

    def __init__(self, image_path: str, mpp_x: float, mpp_y: float, is_phikon: bool):
        self.image_path = image_path
        self.mpp_x = float(mpp_x)
        self.mpp_y = float(mpp_y)
        self.is_phikon = is_phikon
        with openslide.OpenSlide(image_path) as slide:
            ds_target = 0.5 / np.sqrt(self.mpp_x * self.mpp_y)
            self.level = slide.get_best_level_for_downsample(ds_target)
            self.ds = float(slide.level_downsamples[self.level])
        self.read_w = max(1, int(round(128.0 / (self.mpp_x * self.ds))))
        self.read_h = max(1, int(round(128.0 / (self.mpp_y * self.ds))))
        if is_phikon:
            self.tf = transforms.Compose([
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ])

    def _read_chunk(self, rc_chunk: np.ndarray) -> torch.Tensor:
        out = torch.empty((len(rc_chunk), 3, 224, 224), dtype=torch.float32)
        with openslide.OpenSlide(self.image_path) as slide:
            for i, (r, c) in enumerate(rc_chunk):
                x = int(np.floor(float(c) * 128.0 / self.mpp_x))
                y = int(np.floor(float(r) * 128.0 / self.mpp_y))
                img = slide.read_region((x, y), self.level, (self.read_w, self.read_h)).convert("RGB")
                out[i] = self.tf(img)
        return out

    def encode_all_20x(self, grid_rc: np.ndarray, encoder, device: torch.device, workers: int = 8, batch_size: int = 256) -> tuple[torch.Tensor, float, float]:
        n = len(grid_rc)
        chunks = [grid_rc[i : i + batch_size] for i in range(0, n, batch_size)]
        feats = []
        t_io = 0.0
        t_gpu = 0.0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(self._read_chunk, ch) for ch in chunks]
            for fut in futs:
                t0 = time.perf_counter()
                xb = fut.result()
                t1 = time.perf_counter()
                xb = xb.to(device, non_blocking=True)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    if self.is_phikon:
                        fb = encoder(pixel_values=xb).last_hidden_state[:, 0, :].float()
                    else:
                        fb = encoder(xb).float()
                torch.cuda.synchronize(device)
                t2 = time.perf_counter()
                t_io += t1 - t0
                t_gpu += t2 - t1
                feats.append(fb.cpu())
        return torch.cat(feats, dim=0), t_io, t_gpu


def load_ground_truth(dataset: str, row, meta: dict, grid: np.ndarray):
    mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
    dims = (meta["width"], meta["height"])
    xy = np.floor(grid[:, ::-1].astype(np.float64) * 128.0 / mpp) + 64.0 / mpp
    is_neg = (row.lesion_class == "negative") if dataset == "cam16_test129" else (row.stage == "negative")
    if is_neg:
        return np.zeros(len(grid), dtype=np.int32), np.array([], dtype=np.int32)
    if dataset == "cam16_test129":
        with openslide.OpenSlide(row.abs_mask) as ms:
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
        return labels, eligible
    # CAMELYON17 external: mask_path (Cohort-34) vs xml_member (Test-54 / Cohort-22)
    if not str(getattr(row, "xml_member", "")).strip():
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
        return labels, eligible
    # Test-54 or Cohort-22: CAMELYON+ XML
    with ZipFile(XMLS) as zf:
        polys = xml_polygons(zf.read(row.xml_member))
    native = rasterize(polys, dims, mpp)
    comps, eligible = evaluation_components(native, 8.0, 8.0)
    labels = center_labels(comps, xy, mpp)
    return labels, eligible


@torch.inference_mode()
def run_scan(dataset: str, backbone: str, device_str: str, shard: int, shards: int):
    device = setup(42, device_str)
    cache_dir = OUT / f"cache_{dataset}_{backbone}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
    fm_rankers = torch.load(V3_DEV_DIR / f"{backbone}_fullmask_rankers.pt", weights_only=True, map_location=device)
    fm_v, fm_d5 = fm_rankers["verifier"], fm_rankers["direct_5x"]

    if backbone == "ctranspath":
        weights = ROOT / "weights/ctranspath/ctranspath.pth"
        encoder = load_ctranspath(weights, device=device)
        stats = statistics(device)
        with np.load(CT_ST_DIR / "spatial_stats.npz") as z:
            sp_stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
        v5_state = rankers["verifier"]
        direct_state, focus_state = rankers["enriched_direct"], rankers["enriched_focus"]
        st_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(CT_FPSUP_DIR / "fpsup_no_context.pt", weights_only=True, map_location=device))
        st_model.eval()
        rk_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
        rk_model.load_state_dict(torch.load(REV1_DIR / "ctranspath_risk_only.pt", weights_only=True, map_location=device))
        rk_model.eval()
        mo_model = SpatialTokenPMF(use_spatial_tokens=True, use_slide_context=False).to(device)
        mo_model.load_state_dict(torch.load(REV1_DIR / "ctranspath_morph_only.pt", weights_only=True, map_location=device))
        mo_model.eval()
    else:
        encoder = load_phikon_v2(device)
        with np.load(PHIKON_DIR / "stats.npz") as z:
            stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
        rankers = torch.load(PHIKON_DIR / "rankers.pt", weights_only=True, map_location=device)
        v5_state = rankers["verifier"]
        direct_state, focus_state = rankers["direct"], rankers["focus"]
        st_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=True, use_slide_context=False).to(device)
        st_model.load_state_dict(torch.load(PHIKON_DIR / "phikon_st_pmf.pt", weights_only=True, map_location=device))
        st_model.eval()
        rk_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=True, use_slide_context=False).to(device)
        rk_model.load_state_dict(torch.load(REV1_DIR / "phikon_v2_risk_only.pt", weights_only=True, map_location=device))
        rk_model.eval()
        mo_model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                   use_spatial_tokens=True, use_slide_context=False).to(device)
        mo_model.load_state_dict(torch.load(REV1_DIR / "phikon_v2_morph_only.pt", weights_only=True, map_location=device))
        mo_model.eval()

    my_rows = df.iloc[shard::shards].reset_index(drop=True)
    t_start = time.perf_counter()
    for idx, row in enumerate(my_rows.itertuples(index=False)):
        out_npz = cache_dir / f"{row.slide_id}.npz"
        if out_npz.exists():
            continue
        img_path = row.abs_image if dataset == "cam16_test129" else row.image_path
        t0 = time.perf_counter()
        meta, arrays, _ = build_tissue_grid(img_path)
        grid = arrays["high_grid_rc"]
        low_rc = arrays["low_grid_rc"]
        parents = arrays["parent_indices"]
        slots = child_slots(grid)
        t_grid = time.perf_counter() - t0

        # 1. Single 5x pass + spatial tokens
        t1 = time.perf_counter()
        if backbone == "ctranspath":
            reader = SlideReader(img_path, meta, arrays, encoder, device)
            try:
                lo_raw, s2_raw, s3_raw = encode_low_with_spatial(reader, meta["low_tiles"], encoder, device)
            finally:
                reader.close()
            lo_n = normalize(lo_raw, "low", stats)
            s2_n = ((s2_raw.float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).half()
            s3_n = ((s3_raw.float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).half()
        else:
            reader = PhikonSlideReader(img_path, meta, arrays["low_xy_level0"], arrays["high_xy_level0"])
            try:
                lo_list, sp_list = [], []
                for start in range(0, meta["low_tiles"], 128):
                    batch = np.arange(start, min(start + 128, meta["low_tiles"]))
                    pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
                    cls, sp = encode_phikon_with_spatial(encoder, pixels)
                    lo_list.append(cls)
                    sp_list.append(sp)
            finally:
                reader.close()
            lo_n = phikon_norm(torch.cat(lo_list), "low", stats)
            sp_n = phikon_norm(torch.cat(sp_list), "sp", stats)
        t_5x = time.perf_counter() - t1

        # 2. Predict ST-PMF, Spatial Risk Only, Morph-Only + linear 5x scores
        t2 = time.perf_counter()
        low_rc_t = torch.as_tensor(low_rc, dtype=torch.long, device=device)
        par_t = torch.as_tensor(parents, dtype=torch.long, device=device)
        slot_t = torch.as_tensor(slots, dtype=torch.long, device=device)
        direct_p = linear(lo_n, direct_state).cpu().numpy()
        focus_p = linear(lo_n, focus_state).cpu().numpy()
        fm_direct_p = linear(lo_n, fm_d5).cpu().numpy()

        def _pred(net, use_morph_v=None, base_p=focus_p):
            if backbone == "ctranspath":
                pm, cl, pl = net(lo_n, low_rc_t, par_t, slot_t, low_s3=s3_n, low_s2=s2_n)
            else:
                pm, cl, pl = net(lo_n, low_rc_t, par_t, slot_t, low_s3=sp_n)
            ct = linear(pm, use_morph_v) if use_morph_v is not None else cl
            mc = torch.full((len(low_rc),), -20.0, device=device)
            mc.scatter_reduce_(0, par_t, ct, reduce="amax", include_self=False)
            pp = 0.5 * base_p + 0.5 * (0.5 * mc + 0.5 * pl).cpu().numpy()
            return ct.cpu().numpy().astype(np.float32), pp.astype(np.float32)

        st_ch, st_par = _pred(st_model)
        rk_ch, rk_par = _pred(rk_model)
        mo_ch, mo_par = _pred(mo_model, use_morph_v=v5_state, base_p=focus_p)
        mo_fm_ch, mo_fm_par = _pred(mo_model, use_morph_v=fm_v, base_p=fm_direct_p)
        st_fm_ch, st_fm_par = _pred(st_model, use_morph_v=fm_v, base_p=fm_direct_p)
        t_pmf = time.perf_counter() - t2

        # 3. 100% 20x scan (fast multi-threaded I/O + batch 256 H100 GPU)
        loader = FastTileLoader(img_path, meta["mpp_x"], meta["mpp_y"], is_phikon=(backbone == "phikon_v2"))
        hi_raw, t_20x_io, t_20x_gpu = loader.encode_all_20x(grid, encoder, device, workers=8, batch_size=256)
        hi_t = hi_raw.to(device)
        hi_n = normalize(hi_t, "high", stats) if backbone == "ctranspath" else phikon_norm(hi_t, "high", stats)
        hs_5mask = linear(hi_n, v5_state).cpu().numpy().astype(np.float32)
        hs_fullmask = linear(hi_n, fm_v).cpu().numpy().astype(np.float32)

        # 4. Ground truth labels
        labels, eligible = load_ground_truth(dataset, row, meta, grid)

        np.savez_compressed(
            out_npz,
            grid=grid.astype(np.int32),
            low_rc=low_rc.astype(np.int32),
            parents=parents.astype(np.int32),
            labels=np.asarray(labels, dtype=np.int32),
            eligible=np.asarray(eligible, dtype=np.int32),
            hs_5mask=hs_5mask,
            hs_fullmask=hs_fullmask,
            direct_p=direct_p.astype(np.float32),
            focus_p=focus_p.astype(np.float32),
            fm_direct_p=fm_direct_p.astype(np.float32),
            st_ch=st_ch, st_par=st_par,
            rk_ch=rk_ch, rk_par=rk_par,
            mo_ch=mo_ch, mo_par=mo_par,
            mo_fm_ch=mo_fm_ch, mo_fm_par=mo_fm_par,
            st_fm_ch=st_fm_ch, st_fm_par=st_fm_par,
            t_grid=np.float32(t_grid), t_5x=np.float32(t_5x), t_pmf=np.float32(t_pmf),
            t_20x_io=np.float32(t_20x_io), t_20x_gpu=np.float32(t_20x_gpu),
        )
        if (idx + 1) % 5 == 0 or (idx + 1) == len(my_rows):
            elapsed = time.perf_counter() - t_start
            print(f"[{dataset}/{backbone} shard {shard}/{shards}] {idx+1}/{len(my_rows)} ({row.slide_id}, N={len(grid)}, M={len(low_rc)}, 5x={t_5x:.2f}s, 20x={t_20x_io+t_20x_gpu:.2f}s) elapsed={elapsed:.1f}s", flush=True)


def score_cached(dataset: str, backbone: str):
    """Aggregate ALL v3 metrics from cached 100% per-slide .npz files."""
    df = load_test_manifest() if dataset == "cam16_test129" else load_external_manifest()
    cache_dir = OUT / f"cache_{dataset}_{backbone}"
    fm_rankers = torch.load(V3_DEV_DIR / f"{backbone}_fullmask_rankers.pt", weights_only=True, map_location="cpu")
    fm_tau = float(fm_rankers["confirm_threshold"])
    v5_tau = CT_CONFIRM if backbone == "ctranspath" else float(json.loads((PHIKON_DIR / "calibration.json").read_text())["confirm_threshold"])

    slides = {}
    for row in df.itertuples(index=False):
        with np.load(cache_dir / f"{row.slide_id}.npz") as z:
            slides[row.slide_id] = {k: z[k] for k in z.files}

    def _eval_subset(sub_df, policy_fn, budget, hs_key="hs_5mask"):
        cases, reaches = [], []
        for row in sub_df.itertuples(index=False):
            c = slides[row.slide_id]
            ids = policy_fn(c, budget)
            sc = c[hs_key][ids]
            peaks = peak_indices(c["grid"], ids, sc)
            cases.append(match_lesions(sc[peaks], c["labels"][ids[peaks]], c["eligible"]))
            reaches.append(sum(int(np.any(c["labels"][ids] == f)) for f in c["eligible"]))
        w = np.ones((1, len(sub_df)), dtype=np.float32)
        curve = froc_weighted(froc_inputs(cases), w)[0]
        return cases, dict(
            froc=float(np.mean(curve)),
            sens_1fp=float(curve[2]),
            reach=int(sum(reaches)),
            lesions=int(sum(len(slides[r.slide_id]["eligible"]) for r in sub_df.itertuples(index=False))),
            thr_1fp=float(one_fp_threshold(cases)),
        )

    def _boot_weights(sub_df):
        if dataset == "cam16_test129":
            rng = np.random.default_rng(20261124)
            labels_bin = (sub_df["lesion_class"].to_numpy() != "negative").astype(int)
            w = np.zeros((10000, len(labels_bin)), dtype=np.float32)
            for cls in np.unique(labels_bin):
                idx = np.flatnonzero(labels_bin == cls)
                w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), size=10000)
            return w
        subj_col = "challenge_group" if "challenge_group" in sub_df.columns else "slide_id"
        ctr_col = "center" if "center" in sub_df.columns else "cohort"
        return patient_bootstrap(sub_df[subj_col].to_numpy(), sub_df[ctr_col].to_numpy(), repetitions=10000)

    subsets = [("all129", df), ("micro_neg", df[df["lesion_class"] != "macro"].reset_index(drop=True))] if dataset == "cam16_test129" else [
        ("all110", df),
        ("test54", df[df["cohort"] == "cam17_test54"].reset_index(drop=True)),
        ("cohort34", df[df["cohort"] == "cam17_cohort34"].reset_index(drop=True)),
        ("cohort22", df[df["cohort"] == "cam17_cohort22"].reset_index(drop=True)),
    ]

    summary_rows = []
    prefix_rows = []
    fail2_rows = []

    for sub_name, sub_df in subsets:
        bw = _boot_weights(sub_df)
        # 1. 100% Full Scan (5-mask & full-mask)
        cs_fs5, r_fs5 = _eval_subset(sub_df, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_5mask")
        r_fs5.update(dataset=dataset, subset=sub_name, backbone=backbone, verifier="5mask", policy="full_scan_100", budget=100,
                     delta_vs_fs=0.0, ci_lo=0.0, ci_hi=0.0)
        summary_rows.append(r_fs5)

        cs_fsfm, r_fsfm = _eval_subset(sub_df, lambda c, b: np.arange(len(c["grid"]), dtype=np.int64), 100, "hs_fullmask")
        r_fsfm.update(dataset=dataset, subset=sub_name, backbone=backbone, verifier="fullmask", policy="full_scan_100", budget=100,
                      delta_vs_fs=0.0, ci_lo=0.0, ci_hi=0.0)
        summary_rows.append(r_fsfm)

        # 2. All policies across budgets 1, 2, 5, 10
        for b in BUDGETS:
            # 5-mask verifier policies: direct, st_pmf, risk_only, morph_only
            pol5 = {
                "direct_5x": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["direct_p"], budget=bud)),
                "st_pmf_pc2": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
                "risk_only_pc2": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["rk_par"], c["rk_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
                "morph_only_pc2": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["mo_par"], c["mo_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
            }
            for pname, pfn in pol5.items():
                cs, r = _eval_subset(sub_df, pfn, b, "hs_5mask")
                fa = np.mean(froc_weighted(froc_inputs(cs), bw), axis=1)
                fb = np.mean(froc_weighted(froc_inputs(cs_fs5), bw), axis=1)
                diff = fa - fb
                r.update(dataset=dataset, subset=sub_name, backbone=backbone, verifier="5mask", policy=pname, budget=b,
                         delta_vs_fs=float(diff.mean()), ci_lo=float(np.quantile(diff, 0.025)), ci_hi=float(np.quantile(diff, 0.975)))
                summary_rows.append(r)

            # Full-mask verifier policies: direct_fullmask, st_pmf_child, risk_only, morph_only_zeroshot, st_pmf_morph_zeroshot
            polfm = {
                "direct_5x_fm": lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["fm_direct_p"], budget=bud)),
                "st_pmf_pc2_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
                "risk_only_pc2_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["rk_par"], c["rk_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
                "morph_only_zs_fm": lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["mo_fm_par"], c["mo_fm_ch"],
                    lambda ix, hs=c["hs_fullmask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=fm_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0],
            }
            for pname, pfn in polfm.items():
                cs, r = _eval_subset(sub_df, pfn, b, "hs_fullmask")
                fa = np.mean(froc_weighted(froc_inputs(cs), bw), axis=1)
                fb = np.mean(froc_weighted(froc_inputs(cs_fsfm), bw), axis=1)
                diff = fa - fb
                r.update(dataset=dataset, subset=sub_name, backbone=backbone, verifier="fullmask", policy=pname, budget=b,
                         delta_vs_fs=float(diff.mean()), ci_lo=float(np.quantile(diff, 0.025)), ci_hi=float(np.quantile(diff, 0.975)))
                summary_rows.append(r)

        # 3. Prefix-Nested Path Check on pooled subsets (1% ⊂ 2% ⊂ 5% ⊂ 10% of the same 10% trajectory!)
        if sub_name in ("all110", "all129"):
            traj10 = {
                row.slide_id: observe_probe_confirm(
                    slides[row.slide_id]["grid"], slides[row.slide_id]["parents"], slides[row.slide_id]["low_rc"],
                    slides[row.slide_id]["st_par"], slides[row.slide_id]["st_ch"],
                    lambda ix, hs=slides[row.slide_id]["hs_5mask"]: hs[ix],
                    budget_percent=10, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0]
                for row in sub_df.itertuples(index=False)
            }
            for b in BUDGETS:
                _, rp = _eval_subset(
                    sub_df,
                    lambda c, bud: traj10[next(k for k, v in slides.items() if v is c)][: max(1, len(c["grid"]) * bud // 100)],
                    b, "hs_5mask"
                )
                rp.update(dataset=dataset, subset=sub_name, backbone=backbone, prefix_budget=b)
                prefix_rows.append(rp)

        # 4. 2% Budget 5-Stage Failure Attribution on Official Test All-129
        if dataset == "cam16_test129" and sub_name == "all129":
            for pol_name, pfn in [
                ("direct_5x", lambda c, bud: np.concatenate(select_parents(c["grid"], c["parents"], c["direct_p"], budget=bud))),
                ("st_pmf_pc2", lambda c, bud: observe_probe_confirm(
                    c["grid"], c["parents"], c["low_rc"], c["st_par"], c["st_ch"],
                    lambda ix, hs=c["hs_5mask"]: hs[ix], budget_percent=bud, probe_cap=2, confirm_threshold=v5_tau, deepen_fraction=0.4, neighbor_bonus=4.0
                )[0]),
            ]:
                cases, _ = _eval_subset(sub_df, pfn, 2, "hs_5mask")
                thr = one_fp_threshold(cases)
                n_total = n_missed_parent = n_missed_child = n_low_verifier = n_nms_drop = n_detected = 0
                for row in sub_df.itertuples(index=False):
                    c = slides[row.slide_id]
                    if len(c["eligible"]) == 0:
                        continue
                    ids = pfn(c, 2)
                    obs_parents = set(c["parents"][ids].tolist())
                    sc = c["hs_5mask"][ids]
                    peaks = peak_indices(c["grid"], ids, sc)
                    peak_labels = c["labels"][ids[peaks]]
                    peak_scores = sc[peaks]
                    for f in c["eligible"]:
                        n_total += 1
                        f_tiles = np.flatnonzero(c["labels"] == f)
                        f_parents = set(c["parents"][f_tiles].tolist())
                        obs_f_mask = c["labels"][ids] == f
                        if not np.any(obs_f_mask):
                            if len(obs_parents & f_parents) == 0:
                                n_missed_parent += 1
                            else:
                                n_missed_child += 1
                        else:
                            max_obs_sc = float(np.max(sc[obs_f_mask]))
                            if max_obs_sc < thr:
                                n_low_verifier += 1
                            else:
                                pk_f = peak_scores[peak_labels == f]
                                if len(pk_f) > 0 and float(np.max(pk_f)) >= thr:
                                    n_detected += 1
                                else:
                                    n_nms_drop += 1
                fail2_rows.append(dict(
                    backbone=backbone, policy=pol_name, budget=2, thr_1fp=float(thr),
                    total_lesions=n_total, detected_1fp=n_detected,
                    missed_parent_5x=n_missed_parent, missed_child_20x=n_missed_child,
                    below_verifier_thr=n_low_verifier, nms_suppressed=n_nms_drop,
                ))

    pd.DataFrame(summary_rows).to_csv(OUT / f"summary_{dataset}_{backbone}.csv", index=False)
    if prefix_rows:
        pd.DataFrame(prefix_rows).to_csv(OUT / f"prefix_nested_{dataset}_{backbone}.csv", index=False)
    if fail2_rows:
        pd.DataFrame(fail2_rows).to_csv(OUT / f"fail2_5stage_{dataset}_{backbone}.csv", index=False)
    print(f"Scored {dataset}/{backbone} -> {OUT}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["scan", "score"], required=True)
    ap.add_argument("--dataset", choices=["cam16_test129", "cam17_ext110"], required=True)
    ap.add_argument("--backbone", choices=["ctranspath", "phikon_v2"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "scan":
        run_scan(args.dataset, args.backbone, args.device, args.shard, args.shards)
    else:
        score_cached(args.dataset, args.backbone)


if __name__ == "__main__":
    main()
