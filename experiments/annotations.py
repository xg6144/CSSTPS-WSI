"""Reference lesions from CAMELYON tumor masks and CAMELYON+ XML polygons."""

from __future__ import annotations

import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import openslide
from scipy import ndimage
from skimage.draw import polygon as draw_polygon
from skimage.measure import label, regionprops

from .common import LABELS, ROOT


def evaluation_components(tumor, dy, dx):
    if not np.any(tumor):
        return np.zeros(tumor.shape, np.int32), []
    expanded = ndimage.distance_transform_edt(~tumor, sampling=(dy, dx)) < 37.5
    components = label(ndimage.binary_fill_holes(expanded), connectivity=2)
    eligible = [r.label for r in regionprops(components, spacing=(dy, dx)) if r.axis_major_length >= 275.]
    return components, eligible


def truth_at_tile_centers(row):
    with h5py.File(row.feature_path) as h:
        meta = json.loads(h.attrs["metadata_json"])
        xy = h["high_xy_level0"][:]
    if row.stage == "negative":
        return np.zeros(len(xy), dtype=int), []
    if row.stage != "micro":
        raise ValueError("Unexpected external class")
    with openslide.OpenSlide(row.mask_path) as mask:
        if mask.dimensions[0] < meta["width"] or mask.dimensions[1] < meta["height"]:
            raise ValueError("Mask does not cover the image")
        level = mask.get_best_level_for_downsample(8. / math.sqrt(meta["mpp_x"] * meta["mpp_y"]))
        ds = mask.level_downsamples[level]
        size = (math.ceil(meta["width"] / ds), math.ceil(meta["height"] / ds))
        values = np.asarray(mask.read_region((0, 0), level, size))[:, :, 0]
    if not np.isin(np.unique(values), [0, 1, 2]).all():
        raise ValueError("Unknown external mask ontology")
    components, eligible = evaluation_components(values == 2, meta["mpp_y"] * ds, meta["mpp_x"] * ds)
    centers = np.floor((xy + 64. / np.array([meta["mpp_x"], meta["mpp_y"]])) / ds).astype(int)
    x, y = centers.T
    valid = (x >= 0) & (x < components.shape[1]) & (y >= 0) & (y < components.shape[0])
    labels = np.zeros(len(xy), dtype=int)
    labels[valid] = components[y[valid], x[valid]]
    return labels, eligible


def cam16_truth_at_tile_centers(row) -> tuple[np.ndarray, list[int]]:
    """Exact CAMELYON16 mask-to-tile-center lesion labeling for both micro and macro slides."""
    fp = Path(row.feature_path)
    if not fp.is_absolute():
        fp = ROOT / fp
    with h5py.File(fp, "r") as h:
        meta = json.loads(h.attrs["metadata_json"])
        xy = h["high_xy_level0"][:]
    if int(row.binary_label) == 0:
        return np.zeros(len(xy), dtype=np.int32), []
    mp = Path(row.mask_path)
    if not mp.is_absolute():
        mp = ROOT / mp
    with openslide.OpenSlide(str(mp)) as mask:
        level = mask.get_best_level_for_downsample(8.0 / math.sqrt(meta["mpp_x"] * meta["mpp_y"]))
        ds = float(mask.level_downsamples[level])
        size = (math.ceil(meta["width"] / ds), math.ceil(meta["height"] / ds))
        values = np.asarray(mask.read_region((0, 0), level, size))[:, :, 0]
    components, eligible = evaluation_components(values == 2, meta["mpp_y"] * ds, meta["mpp_x"] * ds)
    centers = np.floor((xy + 64.0 / np.array([meta["mpp_x"], meta["mpp_y"]])) / ds).astype(int)
    x, y = centers.T
    valid = (x >= 0) & (x < components.shape[1]) & (y >= 0) & (y < components.shape[0])
    labels = np.zeros(len(xy), dtype=np.int32)
    labels[valid] = components[y[valid], x[valid]]
    return labels, list(eligible)


def fit_reference(row, h):
    grid = h["high_grid_rc"][:]
    if not row.binary_label:
        return np.zeros(len(grid), dtype=int), [], np.ones(len(grid), bool)
    meta = json.loads(h.attrs["metadata_json"])
    with openslide.OpenSlide(row.mask_path) as mask:
        level = mask.get_best_level_for_downsample(8. / math.sqrt(meta["mpp_x"] * meta["mpp_y"]))
        ds = mask.level_downsamples[level]
        size = (math.ceil(meta["width"] / ds), math.ceil(meta["height"] / ds))
        values = np.asarray(mask.read_region((0, 0), level, size))[:, :, 0]
    if not np.isin(np.unique(values), [0, 1, 2]).all():
        raise ValueError("Unknown tumor mask ontology")
    components, eligible = evaluation_components(values == 2, ds * meta["mpp_y"], ds * meta["mpp_x"])
    centers = np.floor((h["high_xy_level0"][:] + 64 / np.array([meta["mpp_x"], meta["mpp_y"]])) / ds).astype(int)
    x, y = centers.T
    inside = (x >= 0) & (x < components.shape[1]) & (y >= 0) & (y < components.shape[0])
    labels = np.zeros(len(grid), dtype=int)
    labels[inside] = components[y[inside], x[inside]]
    with np.load(LABELS / (row.slide_id + ".npz")) as z:
        normal = (z["diagnostic_label"] == 0) & (labels == 0) & bool(row.exhaustive_annotation)
    return labels, eligible, normal


def xml_polygons(xml):
    annotations = ET.fromstring(xml).findall("./Annotations/Annotation")
    if not annotations or any(a.get("Type") != "Polygon" for a in annotations):
        return []
    polygons = []
    for annotation in annotations:
        if annotation.get("PartOfGroup") != "None":
            raise ValueError("Unresolved annotation group")
        nodes = sorted(annotation.findall("./Coordinates/Coordinate"), key=lambda c: int(c.attrib["Order"]))
        xy = np.array([(float(c.attrib["X"]), float(c.attrib["Y"])) for c in nodes])
        if (len(np.unique(xy, axis=0)) < 3 or not np.isfinite(xy).all() or
                np.abs(xy[:, 0] @ np.roll(xy[:, 1], 1) - xy[:, 1] @ np.roll(xy[:, 0], 1)) < 1):
            return []
        polygons.append(xy)
    return polygons


def rasterize(polygons, dims, mpp):
    width, height = np.asarray(dims) * mpp
    mask = np.zeros((math.ceil(height / 8.), math.ceil(width / 8.)), dtype=bool)
    for xy in polygons:
        if not ((xy >= 0).all() and (xy < np.asarray(dims)).all()):
            raise ValueError("Annotation crosses the source image bounds")
        # Sample the polygon interior at physical pixel centers (8*i + 4 microns).
        x, y = (xy * mpp / 8. - .5).T
        rr, cc = draw_polygon(y, x, shape=mask.shape)
        mask[rr, cc] = True
    if not mask.any():
        raise ValueError("Positive slide has no foreground on the evaluation grid")
    return mask


def center_labels(components, xy, mpp):
    ids = np.zeros(len(xy), dtype=np.int32)
    if components is not None:
        x, y = np.floor(xy * mpp / 8.).astype(np.int64).T
        valid = (x >= 0) & (y >= 0) & (x < components.shape[1]) & (y < components.shape[0])
        ids[valid] = components[y[valid], x[valid]]
    return ids
