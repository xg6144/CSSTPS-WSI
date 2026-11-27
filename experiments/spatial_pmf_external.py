"""Frozen external validation of FP-Suppressed Spatial-Token PMF + Probe-then-Confirm on 110 CAMELYON17 WSIs.

Evaluates three disjoint external cohorts (cam17_test54, cam17_cohort34, cam17_cohort22) plus pooled all-110
across 1%, 2%, 5%, and 10% high-resolution budgets with zero refitting or tuning on CAMELYON17.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import openslide
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.encoder import load_ctranspath, sha256_file
from pmf.focus_selection import select_parents
from pmf.lesion_evaluation import match_lesions, patient_bootstrap, peak_indices
from pmf.probe_confirm import observe_probe_confirm
from pmf.spatial_pmf import SpatialTokenPMF
from pmf.whole_grid_field import child_slots
from pmf.wsi import build_tissue_grid
from .anchored_readout import setup
from .cam17_score import evaluation_components
from .cam17plus_cohort import RAW as CAM17_RAW, XMLS, freeze, xml_polygons
from .cam17plus_score import center_labels, rasterize
from .field_failure_attribution import one_fp_threshold
from .field_segmentation import pyramid
from .focus_rank_cohort import STUDY as FOCUS_STUDY
from .focus_rank_fit import linear
from .replay_cam17plus_froc import weighted_sensitivity
from .spatial_pmf_fp_suppress import OUT as FPSUP_OUT
from .spatial_pmf_train import OUT as ST_OUT
from .whole_grid_data import ENCODER, ROOT, normalize, statistics
from .whole_grid_timing import SlideReader


OUT = ROOT / "runs/experiments/spatial_pmf_external_v1"
PREDS = OUT / "predictions"
BUDGETS = (1, 2, 5, 10)
POLICIES = (
    "direct",
    "focus",
    "fpsup_no_context_pc2",
    "fpsup_full_pc2",
    "fpsup_full_pc4",
    "fpsup_no_spatial_pc2",
)
# Strictly calibrated on CAMELYON16 101 negative fit slides (q9999) in spatial_pmf_fp_suppress.py
CONFIRM_THRESHOLD = 0.812


def load_external_manifest() -> pd.DataFrame:
    c54 = pd.read_csv(ROOT / "runs/experiments/cam17plus_frozen_comparison_v1/cohort.csv")
    c54["cohort"] = "cam17_test54"
    c54["center"] = 0  # Official test partition lacks verified center mapping (same as manuscript).
    c54["image_path"] = c54["image_key"].map(lambda k: str(CAM17_RAW / k))
    c54["mask_path"] = ""
    c54["xml_member"] = c54["xml_member"].fillna("")

    c22 = pd.read_csv(ROOT / "runs/experiments/pmf_focus_rank_v1/external_cohort.csv")
    c22["cohort"] = "cam17_cohort22"
    c22["mask_path"] = ""
    c22["xml_member"] = c22["xml_member"].fillna("")

    c34 = pd.read_csv(ROOT / "runs/experiments/cam17_micro_field_v1/cohort.csv")
    c34["cohort"] = "cam17_cohort34"
    c34["challenge_group"] = c34["subject"]
    c34["xml_member"] = ""

    cols = ["cohort", "slide_id", "challenge_group", "center", "stage", "image_path", "mask_path", "xml_member"]
    df = pd.concat([c54[cols], c22[cols], c34[cols]], ignore_index=True)
    if not df.slide_id.is_unique:
        raise ValueError("Duplicate slide_id across external cohorts")
    return df


class LazyTileVerifier:
    """Encodes requested 20x tiles from raw WSI on demand and caches their verifier logits."""

    def __init__(self, reader: SlideReader, stats: dict, verifier_state: dict, device: torch.device, n_tiles: int):
        self.reader = reader
        self.stats = stats
        self.verifier_state = verifier_state
        self.device = device
        self.seen = np.zeros(n_tiles, dtype=bool)
        self.scores = np.empty(n_tiles, dtype=np.float32)

    @torch.inference_mode()
    def reveal(self, ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64)
        missing = ids[~self.seen[ids]]
        if len(missing):
            uniq = np.unique(missing)
            feats = normalize(self.reader.encode("high", uniq), "high", self.stats)
            logits = linear(feats, self.verifier_state).cpu().numpy().astype(np.float32)
            self.scores[uniq] = logits
            self.seen[uniq] = True
        return self.scores[ids]


@torch.inference_mode()
def encode_low_with_spatial(reader: SlideReader, n_low: int, encoder, device: torch.device):
    pooled_list, s2_list, s3_list = [], [], []
    indices = np.arange(n_low)
    for start in range(0, len(indices), 96):
        batch = indices[start:start + 96]
        pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("low", i), batch))).to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            levels = pyramid(encoder, pixels)
            p2 = F.adaptive_avg_pool2d(levels[1], (4, 4)).permute(0, 2, 3, 1).reshape(len(batch), 16, 384).half()
            p3 = F.adaptive_avg_pool2d(levels[2], (4, 4)).permute(0, 2, 3, 1).reshape(len(batch), 16, 768).half()
            pooled = encoder.avgpool(levels[2].flatten(2)).flatten(1).half()
        pooled_list.append(pooled)
        s2_list.append(p2)
        s3_list.append(p3)
    return torch.cat(pooled_list), torch.cat(s2_list), torch.cat(s3_list)


@torch.inference_mode()
def run_predict(device_str: str, shard: int, shards: int):
    device = setup(42, device_str)
    weights = ROOT / "weights/ctranspath/ctranspath.pth"
    if sha256_file(weights) != ENCODER:
        raise ValueError("Unexpected CTransPath weights")
    encoder = load_ctranspath(weights, device=device)
    stats = statistics(device)
    with np.load(ST_OUT / "spatial_stats.npz") as z:
        sp_stats = {k: torch.as_tensor(z[k], device=device) for k in z.files}
    rankers = torch.load(FOCUS_STUDY / "rankers.pt", weights_only=True, map_location=device)
    verifier_state = rankers["verifier"]

    specs = {
        "fpsup_no_context": dict(use_spatial_tokens=True, use_slide_context=False),
        "fpsup_full": dict(use_spatial_tokens=True, use_slide_context=True),
        "fpsup_no_spatial": dict(use_spatial_tokens=False, use_slide_context=True),
    }
    models = {}
    for name, kw in specs.items():
        m = SpatialTokenPMF(**kw).to(device)
        m.load_state_dict(torch.load(FPSUP_OUT / f"{name}.pt", weights_only=True, map_location=device))
        m.eval()
        models[name] = m

    df = load_external_manifest().sort_values("slide_id").reset_index(drop=True)
    subset = df.iloc[shard::shards]
    PREDS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    for idx_i, row in enumerate(subset.itertuples(index=False), 1):
        dest = PREDS / f"{row.slide_id}.npz"
        if dest.exists():
            continue
        meta, arrays, _ = build_tissue_grid(row.image_path)
        grid = arrays["high_grid_rc"]
        parents = arrays["parent_indices"]
        low_rc = arrays["low_grid_rc"]
        reader = SlideReader(row.image_path, meta, arrays, encoder, device)
        lazy = LazyTileVerifier(reader, stats, verifier_state, device, len(grid))
        try:
            low_raw, s2_raw, s3_raw = encode_low_with_spatial(reader, meta["low_tiles"], encoder, device)
            low = normalize(low_raw, "low", stats)
            s2 = ((s2_raw.float() - sp_stats["s2_mean"]) / sp_stats["s2_std"]).half()
            s3 = ((s3_raw.float() - sp_stats["s3_mean"]) / sp_stats["s3_std"]).half()
            direct_p = linear(low, rankers["enriched_direct"]).cpu().numpy()
            focus_p = linear(low, rankers["enriched_focus"]).cpu().numpy()

            slots_t = torch.as_tensor(child_slots(grid), device=device, dtype=torch.long)
            parents_t = torch.as_tensor(parents, device=device, dtype=torch.long)
            low_rc_t = torch.as_tensor(low_rc, device=device, dtype=torch.long)

            preds = {}
            for name, net in models.items():
                _, child_l, parent_l = net(low, low_rc_t, parents_t, slots_t, low_s3=s3, low_s2=s2)
                max_c = torch.full((len(low),), -20.0, device=device)
                max_c.scatter_reduce_(0, parents_t, child_l, reduce="amax", include_self=False)
                p_score = (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
                preds[name] = dict(child=child_l.cpu().numpy(), parent=p_score)

            out_arrays = dict(slide_id=row.slide_id, cohort=row.cohort, grid=grid, metadata=json.dumps(meta))
            for budget in BUDGETS:
                for pol in POLICIES:
                    if pol == "direct":
                        ids = np.concatenate(select_parents(grid, parents, direct_p, budget=budget))
                        lazy.reveal(ids)
                    elif pol == "focus":
                        ids = np.concatenate(select_parents(grid, parents, focus_p, budget=budget))
                        lazy.reveal(ids)
                    elif pol == "fpsup_no_context_pc2":
                        p = 0.5 * focus_p + 0.5 * preds["fpsup_no_context"]["parent"]
                        ids, _, _ = observe_probe_confirm(
                            grid, parents, low_rc, p, preds["fpsup_no_context"]["child"], lazy.reveal,
                            budget_percent=budget, probe_cap=2, confirm_threshold=CONFIRM_THRESHOLD,
                            deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                    elif pol == "fpsup_full_pc2":
                        p = 0.5 * focus_p + 0.5 * preds["fpsup_full"]["parent"]
                        ids, _, _ = observe_probe_confirm(
                            grid, parents, low_rc, p, preds["fpsup_full"]["child"], lazy.reveal,
                            budget_percent=budget, probe_cap=2, confirm_threshold=CONFIRM_THRESHOLD,
                            deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                    elif pol == "fpsup_full_pc4":
                        p = 0.5 * focus_p + 0.5 * preds["fpsup_full"]["parent"]
                        ids, _, _ = observe_probe_confirm(
                            grid, parents, low_rc, p, preds["fpsup_full"]["child"], lazy.reveal,
                            budget_percent=budget, probe_cap=4, confirm_threshold=CONFIRM_THRESHOLD,
                            deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                    elif pol == "fpsup_no_spatial_pc2":
                        p = 0.5 * focus_p + 0.5 * preds["fpsup_no_spatial"]["parent"]
                        ids, _, _ = observe_probe_confirm(
                            grid, parents, low_rc, p, preds["fpsup_no_spatial"]["child"], lazy.reveal,
                            budget_percent=budget, probe_cap=2, confirm_threshold=CONFIRM_THRESHOLD,
                            deepen_fraction=0.4, neighbor_bonus=4.0,
                        )
                    out_arrays[f"b{budget}_{pol}"] = ids.astype(np.int32)
        finally:
            reader.close()

        union = np.flatnonzero(lazy.seen).astype(np.int32)
        out_arrays["union"] = union
        out_arrays["scores"] = lazy.scores[union]
        buf = BytesIO()
        np.savez_compressed(buf, **out_arrays)
        freeze(dest, buf.getvalue())
        if idx_i % 5 == 0 or idx_i == len(subset):
            print(f"[shard {shard}] {idx_i}/{len(subset)} ({row.slide_id}, {time.perf_counter()-t0:.1f}s)", flush=True)


def run_score():
    df = load_external_manifest().reset_index(drop=True)
    cases = {}
    reaches = {}
    with ZipFile(XMLS) as xmls:
        for row in df.itertuples(index=False):
            path = PREDS / f"{row.slide_id}.npz"
            with np.load(path, allow_pickle=False) as z:
                grid = z["grid"]
                union = z["union"]
                scores = z["scores"]
                meta = json.loads(z["metadata"].item())

                mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
                dims = (meta["width"], meta["height"])
                xy = np.floor(grid[:, ::-1].astype(np.float64) * 128.0 / mpp) + 64.0 / mpp

                if row.stage == "negative":
                    labels = np.zeros(len(grid), dtype=np.int32)
                    eligible = np.array([], dtype=np.int32)
                elif row.xml_member:
                    truth = rasterize(xml_polygons(xmls.read(row.xml_member)), dims, mpp)
                    components, eligible = evaluation_components(truth, 8.0, 8.0)
                    labels = center_labels(components, xy, mpp)
                else:
                    with openslide.OpenSlide(row.mask_path) as mask_s:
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

                for budget in BUDGETS:
                    for pol in POLICIES:
                        ids = z[f"b{budget}_{pol}"]
                        pos = np.searchsorted(union, ids)
                        np.testing.assert_array_equal(union[pos], ids)
                        sc = scores[pos]
                        peaks = peak_indices(grid, ids, sc)
                        cases[row.slide_id, budget, pol] = match_lesions(sc[peaks], labels[ids[peaks]], eligible)
                        reached = sum(int(np.any(labels[ids] == f)) for f in eligible)
                        reaches[row.slide_id, budget, pol] = (reached, len(eligible))

    summary = []
    cohort_groups = [
        ("cam17_test54", df[df.cohort == "cam17_test54"]),
        ("cam17_cohort34", df[df.cohort == "cam17_cohort34"]),
        ("cam17_cohort22", df[df.cohort == "cam17_cohort22"]),
        ("cam17_all110", df),
    ]
    for budget in BUDGETS:
        print(f"\n==================== EXTERNAL BUDGET {budget}% ====================")
        for cname, group in cohort_groups:
            group = group.reset_index(drop=True)
            # Use center-stratified challenge-group bootstrap where center is known; unstratified for test54/all110.
            centers = group.center.to_numpy() if cname in ("cam17_cohort34", "cam17_cohort22") else np.zeros(len(group), dtype=int)
            draws = patient_bootstrap(group.challenge_group.to_numpy(), centers, repetitions=10000, seed=20261124)
            w = np.vstack([np.ones(len(group), dtype=np.float32), draws])

            base_recs = [cases[sid, budget, "direct"] for sid in group.slide_id]
            base_curve = weighted_sensitivity(base_recs, w)
            base_froc = base_curve.mean(axis=1)
            base_r = sum(reaches[sid, budget, "direct"][0] for sid in group.slide_id)
            tot_l = sum(reaches[sid, budget, "direct"][1] for sid in group.slide_id)
            print(f"  [{cname:14s}] direct FROC={base_froc[0]:.4f} (1FP={base_curve[0,2]:.3f}) reach={base_r:3d}/{tot_l} thr={one_fp_threshold(base_recs):.2f}")
            summary.append(dict(budget=budget, cohort=cname, policy="direct", froc=base_froc[0], delta=0.0, lo95=0.0, hi95=0.0, sens_1fp=base_curve[0,2], reach=base_r, lesions=tot_l, thr_1fp=one_fp_threshold(base_recs)))
            for pol in POLICIES[1:]:
                recs = [cases[sid, budget, pol] for sid in group.slide_id]
                curve = weighted_sensitivity(recs, w)
                f = curve.mean(axis=1)
                diff = f - base_froc
                lo, hi = np.quantile(diff[1:], [0.025, 0.975])
                r = sum(reaches[sid, budget, pol][0] for sid in group.slide_id)
                sig = " **SIG**" if lo > 0 else ""
                print(f"    {pol:22s}: FROC={f[0]:.4f} (1FP={curve[0,2]:.3f}) delta={diff[0]:+.4f} [{lo:+.4f}, {hi:+.4f}] reach={r:3d}/{tot_l} thr={one_fp_threshold(recs):.2f}{sig}")
                summary.append(dict(budget=budget, cohort=cname, policy=pol, froc=f[0], delta=diff[0], lo95=lo, hi95=hi, sens_1fp=curve[0,2], reach=r, lesions=tot_l, thr_1fp=one_fp_threshold(recs)))

    pd.DataFrame(summary).to_csv(OUT / "external_summary.csv", index=False)
    print(f"\nSaved {OUT / 'external_summary.csv'}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=4)
    sub.add_parser("score")
    args = parser.parse_args()
    if args.cmd == "predict":
        run_predict(args.device, args.shard, args.shards)
    else:
        run_score()


if __name__ == "__main__":
    main()
