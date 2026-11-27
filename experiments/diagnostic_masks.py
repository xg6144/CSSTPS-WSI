"""Development-only, post-hoc mask labels; never changes PMF training data."""

import json
import math

import cv2
import h5py
import numpy as np
import openslide
import pandas as pd

from pmf.encoder import sha256_file
from .diagnose_utility import OUTPUT
from .mechanism import SPLITS
from .train import atomic_json
from .utility_data import shared_index


def rectangle_fractions(binary, xy_level0, native_size, downsample):
    integral = cv2.integral(binary.astype(np.uint8), sdepth=cv2.CV_64F)
    first = np.floor(xy_level0 / downsample).astype(np.int64)
    last = np.ceil((xy_level0 + np.asarray(native_size)) / downsample).astype(np.int64)
    denominator = np.prod(last - first, axis=1)
    width, height = binary.shape[1], binary.shape[0]
    p0 = np.clip(first, 0, [width, height])
    p1 = np.clip(last, 0, [width, height])
    numerator = (integral[p1[:, 1], p1[:, 0]] - integral[p0[:, 1], p1[:, 0]]
                 - integral[p1[:, 1], p0[:, 0]] + integral[p0[:, 1], p0[:, 0]])
    return (numerator / np.maximum(denominator, 1)).astype(np.float32)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    labels_dir = OUTPUT / "mask_labels"
    labels_dir.mkdir(exist_ok=True)
    assert not (OUTPUT / "mask_inventory.csv").exists()
    index = shared_index()
    rows, coverage, qa = [], [], []
    for role in ("fit", "holdout"):
        frame = pd.read_csv(SPLITS / (role + ".csv"))
        assert (frame.official_split == "development").all()
        for row in frame.itertuples(index=False):
            with h5py.File(row.feature_path, "r") as h:
                metadata = json.loads(h.attrs["metadata_json"])
                xy = h["high_xy_level0"][:]
                grid = h["high_grid_rc"][:]
            tumor = np.zeros(len(xy), dtype=np.float32)
            normal = np.zeros(len(xy), dtype=np.float32)
            ds, annotated_pixels, candidate_coverage, mask_dimensions = None, 0, None, None
            native_size = [math.ceil(128. / metadata["mpp_x"]), math.ceil(128. / metadata["mpp_y"])]
            if row.binary_label:
                with openslide.OpenSlide(str(row.mask_path)) as mask:
                    mask_dimensions = list(mask.dimensions)
                    assert mask.dimensions[0] >= metadata["width"] and mask.dimensions[1] >= metadata["height"]
                    level = mask.get_best_level_for_downsample(8. / math.sqrt(metadata["mpp_x"] * metadata["mpp_y"]))
                    ds = mask.level_downsamples[level]
                    size = (math.ceil(metadata["width"] / ds), math.ceil(metadata["height"] / ds))
                    # Masks can be padded: crop at identical level0 coordinates, never resize to match dimensions.
                    values = np.asarray(mask.read_region((0, 0), level, size))[:, :, 0]
                    assert set(np.unique(values)).issubset({0, 1, 2})
                    tumor_binary = values == 2  # 1=automatically detected normal tissue; 0=background/unknown.
                    tumor = rectangle_fractions(tumor_binary, xy, native_size, ds)
                    normal = rectangle_fractions(values == 1, xy, native_size, ds)
                    yy, xx = np.nonzero(tumor_binary)
                    annotated_pixels = len(xx)
                    cols, nrows = metadata["high_grid_cols"], metadata["high_grid_rows"]
                    gx = np.clip(np.floor((xx + .5) * ds * metadata["mpp_x"] / 128).astype(int), 0, cols - 1)
                    gy = np.clip(np.floor((yy + .5) * ds * metadata["mpp_y"] / 128).astype(int), 0, nrows - 1)
                    counts = np.bincount(gy * cols + gx, minlength=cols * nrows)
                    selected = grid[:, 0] * cols + grid[:, 1]
                    candidate_coverage = float(counts[selected].sum() / max(annotated_pixels, 1))
                    positive = np.flatnonzero(tumor >= .1)
                    if len(positive):
                        checks = np.unique([positive[np.argmin(tumor[positive])], positive[np.argmax(tumor[positive])]])
                        for tile in checks:
                            exact = np.asarray(mask.read_region(tuple(int(v) for v in xy[tile]), 0, tuple(native_size)))[:, :, 0]
                            qa.append({"role": role, "slide_id": row.slide_id, "tile": int(tile),
                                       "coarse_tumor_fraction": float(tumor[tile]),
                                       "native_tumor_fraction": float((exact == 2).mean())})
            label = np.full(len(xy), -1, dtype=np.int8)
            if not row.binary_label:
                label[:] = 0
            else:
                label[tumor >= .1] = 1
                if bool(row.exhaustive_annotation):
                    label[(tumor == 0) & (normal >= .9)] = 0
            np.savez_compressed(labels_dir / (row.slide_id + ".npz"), tumor_fraction=tumor,
                                normal_fraction=normal, diagnostic_label=label)
            rows.append({"role": role, "slide_id": row.slide_id, "label": int(row.binary_label),
                         "lesion_class": row.lesion_class, "exhaustive_annotation": bool(row.exhaustive_annotation),
                         "candidates": len(xy), "known_positive_tiles": int((label == 1).sum()),
                         "conservative_negative_tiles": int((label == 0).sum()), "unscored_tiles": int((label < 0).sum()),
                         "mask_level_downsample": ds, "mask_tumor_pixels_at_analysis_level": annotated_pixels,
                         "annotated_area_retained_by_tissue_candidates": candidate_coverage,
                         "mask_path": str(row.mask_path), "mask_dimensions": json.dumps(mask_dimensions)})
            for protocol, roles in index["protocols"].items():
                shared = next(item for item in roles[role] if item["slide_id"] == row.slide_id)
                import torch
                payload = torch.load(shared["bundle"], map_location="cpu", weights_only=True)
                qi = payload["query_indices"].numpy()
                # Recover the original observations without loading any hidden high features into a model.
                from .features import FeatureSlides
                from .mechanism_data import select
                from .mechanism import OBSERVATION_SEED
                with h5py.File(row.feature_path, "r") as h:
                    parents = torch.from_numpy(h["parent_indices"][:])
                stub = {"slide_id": row.slide_id, "parent_indices": parents}
                phase = "mechanism_fit" if role == "fit" else "mechanism_holdout"
                oi, query, _, _ = select(stub, protocol, OBSERVATION_SEED, 0, phase)
                np.testing.assert_array_equal(qi, query)
                coverage.append({"protocol": protocol, "role": role, "slide_id": row.slide_id,
                    "lesion_class": row.lesion_class, "label": int(row.binary_label),
                    "all_candidate_tumor_tiles": int((tumor > 0).sum()),
                    "observed_tumor_tiles": int((tumor[oi] > 0).sum()),
                    "query_tumor_tiles": int((tumor[qi] > 0).sum()),
                    "query_diagnostic_positive": int((label[qi] == 1).sum()),
                    "query_diagnostic_negative": int((label[qi] == 0).sum()),
                    "observed_count": len(oi), "query_count": len(qi)})
            print(json.dumps({"role": role, "slide_id": row.slide_id, "positive_tiles": int((label == 1).sum())}), flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "mask_inventory.csv", index=False)
    pd.DataFrame(coverage).to_csv(OUTPUT / "tumor_observation_coverage.csv", index=False)
    pd.DataFrame(qa).to_csv(OUTPUT / "mask_native_resolution_qa.csv", index=False)
    atomic_json(OUTPUT / "mask_protocol.json", {"status": "complete", "fit_slides": 172, "holdout_slides": 44,
        "mask_labels": {"normal_tissue": 1, "tumor": 2, "background_or_unknown": 0},
        "analysis_target_mpp": 8., "positive_fraction_threshold": .1,
        "negative_policy": "all official normal-slide tissue candidates, or exhaustive positive-slide tiles with zero tumor and >=90percent normal-mask tissue",
        "partial_positive_slide_unannotated_regions_are_unknown": True,
        "pixel_masks_used_for_posthoc_diagnostics": True, "original_pmf_models_updated": False,
        "official_test_used": False, "not_zero_annotation_method_performance": True,
        "source_sha256": sha256_file(__file__),
        "caveat": "Mask fractions are approximately measured on a downsampled categorical pyramid; native-resolution spot QA is recorded. Not lesion-level FROC or pixel segmentation evaluation."})


if __name__ == "__main__":
    main()
