"""Check how physical-center XML rasterization affects the earlier 34-slide comparison."""

import hashlib
import json
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import openslide
import pandas as pd
import requests
from scipy import ndimage
from skimage.draw import polygon
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap
from .cam17_cohort import BASE
from .cam17_score import evaluation_components
from .cam17plus_cohort import EXTERNAL, RAW, STUDY, freeze
from .cam17plus_score import center_labels, rasterize
from .field_segmentation_score import tile_counts, whole_truth


def original_contours(slide, dims, mpp, registry):
    key = "annotations/" + slide + ".xml"
    path = RAW / key
    if not path.exists():
        response = requests.get(BASE + key, timeout=30)
        response.raise_for_status()
        if hashlib.md5(response.content).hexdigest() != registry[key]:
            raise ValueError("Unverified original XML download")
        path.parent.mkdir(exist_ok=True)
        freeze(path, response.content)
    xml = path.read_bytes()
    if hashlib.md5(xml).hexdigest() != registry[key]:
        raise ValueError("Original XML digest mismatch")
    groups = {"Tumor": [], "Exclusion": []}
    for a in ET.fromstring(xml).findall("./Annotations/Annotation"):
        if a.get("Type") != "Polygon":
            raise ValueError("Unexpected contour geometry in the original cohort")
        coords = sorted(a.findall("./Coordinates/Coordinate"), key=lambda c: int(c.get("Order")))
        groups[a.attrib["PartOfGroup"]].append(np.array([(float(c.get("X")), float(c.get("Y"))) for c in coords]))
    truth = rasterize(groups["Tumor"], dims, mpp)
    for xy in groups["Exclusion"]:
        x, y = (xy * mpp / 8. - .5).T
        rr, cc = polygon(y, x, shape=truth.shape)
        truth[rr, cc] = False
    return truth


def sample_native_mask(path, mpp, region):
    native = np.zeros_like(region)
    with openslide.OpenSlide(path) as mask:
        components, _ = ndimage.label(ndimage.binary_dilation(region, iterations=3))
        for y, x in ndimage.find_objects(components):
            xx = np.floor((np.arange(x.start, x.stop) + .5) * 8 / mpp[0]).astype(int)
            for start in range(y.start, y.stop, 16):
                ys = np.arange(start, min(y.stop, start + 16))
                yy = np.floor((ys + .5) * 8 / mpp[1]).astype(int)
                origin = (int(xx[0]), int(yy[0]))
                size = (int(xx[-1] - xx[0] + 1), int(yy[-1] - yy[0] + 1))
                block = np.asarray(mask.read_region(origin, 0, size))[:, :, 0]
                native[ys, x] = block[np.ix_(yy - yy[0], xx - xx[0])] == 2
    return native


def reference_dice(first, second):
    return 2 * (first & second).sum() / float(first.sum() + second.sum())


def run():
    frame = pd.read_csv(EXTERNAL / "cohort.csv").sort_values("slide_id")
    registry = {key.lstrip("*"): digest for digest, key in
                (line.split(maxsplit=1) for line in (RAW / "checksums.md5").read_text().splitlines())}
    folders = [("blind_predictions", ".json", "predictions_lock.json"),
               ("controls/blind", ".json", "controls/blind_hashes.json"),
               ("segmentation/blind", ".npy", "segmentation/blind_hashes.json")]
    digests = [json.loads((EXTERNAL / lock).read_text()) for _, _, lock in folders]
    matches = {p: [] for p in ("refreshed", "coverage", "coarse")}
    dsc = {p: [] for p in matches}
    qc_slides = set(frame[frame.stage.eq("micro")].groupby("center").head(1).slide_id)
    qc = []
    for row in frame.itertuples(index=False):
        paths = [EXTERNAL / folder / (row.slide_id + suffix) for folder, suffix, _ in folders]
        if any(sha256_file(path) != expected[row.slide_id] for path, expected in zip(paths, digests)):
            raise ValueError("First-cohort prediction changed")
        points = json.loads(paths[0].read_text())["points"] | json.loads(paths[1].read_text())["predictions"]
        bits = np.load(paths[2], allow_pickle=False)
        with h5py.File(row.feature_path) as h:
            meta = json.loads(h.attrs["metadata_json"])
            grid, xy = h["high_grid_rc"][:], h["high_xy_level0"][:]
        mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
        truth, components, eligible = None, None, []
        if row.stage == "micro":
            truth = original_contours(row.slide_id, [meta["width"], meta["height"]], mpp, registry)
            if row.slide_id in qc_slides:
                archived, _ = whole_truth(row, meta)
                native = sample_native_mask(row.mask_path, mpp, archived | truth)
                qc.append(dict(reference_slide=row.slide_id, source_center=row.center,
                               native_foreground_sampled=int(native.sum()), xml_native_dice=reference_dice(truth, native),
                               pyramid_native_dice=reference_dice(archived, native), xml_pyramid_dice=reference_dice(truth, archived)))
            components, eligible = evaluation_components(truth, 8., 8.)
        labels = center_labels(components, xy + 64. / mpp, mpp)
        foreground, _, intersection = tile_counts(bits, grid, truth, (meta["height_um"], meta["width_um"]))
        for arm in matches:
            p = points[arm]
            matches[arm].append(match_lesions(p["scores"], labels[p["ids"]], eligible))
            ids = p["acquired"]
            if truth is not None:
                dsc[arm].append(2 * intersection[ids].sum() / (foreground[ids].sum() + truth.sum()))
    w = np.vstack([np.ones((1, len(frame))), patient_bootstrap(frame.subject, frame.center)])
    wp = w[:, frame.stage.eq("micro").to_numpy()]
    values, records = {}, []
    for arm in matches:
        values[arm] = {"froc": froc_weighted(froc_inputs(matches[arm]), w).mean(1),
                       "dice": (wp @ np.asarray(dsc[arm])) / wp.sum(1)}
    for arm in ("coverage", "coarse"):
        for metric, pmf in values["refreshed"].items():
            control = values[arm][metric]
            diff = pmf - control
            lo, hi = np.nanquantile(diff[1:], [.025, .975])
            records.append(dict(metric=metric, comparator=arm, pmf=pmf[0], control=control[0], delta=diff[0],
                                lower95=lo, upper95=hi, eligible_lesions=sum(r["lesions"] for r in matches[arm])))
    freeze(STUDY / "first_cohort_reference_sensitivity.csv", pd.DataFrame(records).to_csv(index=False).encode())
    freeze(STUDY / "reference_native_alignment.csv", pd.DataFrame(qc).to_csv(index=False).encode())
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
