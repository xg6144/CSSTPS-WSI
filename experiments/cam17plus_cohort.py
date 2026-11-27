"""Freeze the new localization cohort and acquire the original, checksum-verified WSIs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from pmf.encoder import sha256_file
from .cam17_cohort import EXTERNAL, RAW, download, list_sizes, md5
from .whole_grid_data import ROOT


STUDY = ROOT / "runs/experiments/cam17plus_frozen_comparison_v1"
PLUS = ROOT / "data/raw/camelyon_plus"
BOOK = PLUS / "Camelyon+(4-classes).xlsx"
XMLS = PLUS / "pxiel-annotations.zip"  # Spelling in ScienceDB's distribution.
FILES = {BOOK: ("ec876cb46d395a9f98b065f74ea86baa", "54adcc30944cddce3958813762410060"),
         XMLS: ("800345ae360f6cd60d32df93f22fa4e3", "806b1e162c43638631192225d2503193")}
POLICIES = ("refreshed", "coarse")


def freeze(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing frozen file differs: {path.name}")
        return
    with path.open("xb") as output:
        output.write(content)


def freeze_json(path, value):
    freeze(path, (json.dumps(value, indent=2, sort_keys=True) + "\n").encode())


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


def prepare():
    PLUS.mkdir(parents=True, exist_ok=True)
    for path, (file_id, expected) in FILES.items():
        if not path.exists():
            response = requests.get("https://china.scidb.cn/download", params={"fileId": file_id}, timeout=120)
            response.raise_for_status()
            if hashlib.md5(response.content).hexdigest() != expected:
                raise ValueError("ScienceDB download digest mismatch")
            freeze(path, response.content)
        if md5(path) != expected:
            raise ValueError(f"ScienceDB source has changed: {path.name}")
    book = pd.read_excel(BOOK).set_index("slide", verify_integrity=True)
    book = book[book.index.str.fullmatch(r"patient_1\d\d_node_[0-4]")]
    micro = book.index[book.label.eq("micro")]
    group = lambda slide: slide.split("_node_")[0]
    micro_groups = set(map(group, micro))
    with ZipFile(XMLS) as archive:
        names = {Path(n).stem: n for n in archive.namelist() if n.lower().endswith(".xml")}
        if len(names) != sum(n.lower().endswith(".xml") for n in archive.namelist()):
            raise ValueError("Repeated annotation filename")
        kept = [s for s in micro if s in names and xml_polygons(archive.read(names[s]))]
    controls = [s for s in book.index[book.label.eq("negative")] if group(s) not in micro_groups and s not in names]
    controls.sort(key=lambda s: hashlib.sha256(("pmf-fresh-c17plus-20261120:" + s).encode()).digest())
    one_per_group = {}
    for slide in controls:
        one_per_group.setdefault(group(slide), slide)
    selected = sorted(kept + list(one_per_group.values())[:len(kept)])
    checksums = {key.lstrip("*"): digest for digest, key in
                 (line.split(maxsplit=1) for line in (RAW / "checksums.md5").read_text().splitlines())}
    sizes = list_sizes("images/")
    rows = []
    for slide in selected:
        key = "images/" + slide + ".tif"
        rows.append(dict(slide_id=slide, challenge_group=group(slide), stage=book.loc[slide, "label"],
                         image_key=key, image_bytes=sizes[key], image_md5=checksums[key], xml_member=names.get(slide, "")))
    cohort = pd.DataFrame(rows)
    old = pd.read_csv(EXTERNAL / "cohort.csv")
    cam16 = pd.read_csv(ROOT / "data/manifests/camelyon16_slides.csv")
    if (len(selected) != 2 * len(kept) or not cohort.image_md5.is_unique or
            cohort.challenge_group.isin(old.subject).any() or cohort.image_md5.isin(old.image_md5).any() or
            cohort.image_md5.isin(cam16.md5).any()):
        raise ValueError("New cohort size, challenge group or image disjointness failure")
    freeze(STUDY / "cohort.csv", cohort.to_csv(index=False).encode())
    freeze_json(STUDY / "eligibility.json", {
        "source_test_WSI_with_refined_label": len(book), "micro_labels": len(micro),
        "missing_micro_xml": sorted(set(micro) - set(names)), "unsupported_micro_contours": sorted(set(micro) & set(names) - set(kept)),
        "negative_labels_with_xml_excluded": sorted(set(book.index[book.label.eq("negative")]) & set(names)),
        "included_micro": len(kept), "included_negative": len(cohort) - len(kept),
        "challenge_groups": int(cohort.challenge_group.nunique()), "bytes": int(cohort.image_bytes.sum()),
        "zero_overlap_with_previous_released_group_ids_or_image_md5": True,
        "source_md5": {p.name: d for p, (_, d) in FILES.items()}})
    sources = [STUDY / f for f in ("cohort.csv", "protocol.json", "eligibility.json")]
    sources += list(FILES) + [RAW / "checksums.md5", EXTERNAL / "model_lock.json", EXTERNAL / "controls/lock.json",
                              EXTERNAL / "segmentation/lock.json", ROOT / "experiments/whole_slide_inference.py",
                              ROOT / "experiments/cam17plus_cohort.py"]
    freeze_json(STUDY / "design_lock.json", {str(p.relative_to(ROOT)): sha256_file(p) for p in sources})
    return cohort


def load_cohort():
    for rel, digest in json.loads((STUDY / "design_lock.json").read_text()).items():
        if sha256_file(ROOT / rel) != digest:
            raise ValueError(f"Changed design input: {rel}")
    return pd.read_csv(STUDY / "cohort.csv", keep_default_na=False)


def acquire():
    cohort = load_cohort().sort_values("image_bytes")
    needed = sum(r.image_bytes for r in cohort.itertuples() if not (RAW / r.image_key).exists())
    if shutil.disk_usage(RAW).free < needed + 4 * 1024**3:
        raise OSError("Insufficient space for selected raw WSIs")
    print(f"{len(cohort)} WSIs, {needed / 1e9:.2f} GB to acquire", flush=True)
    with ThreadPoolExecutor(max_workers=96) as pool, ThreadPoolExecutor(max_workers=4) as slides:
        jobs = {slides.submit(download, pool, r.image_key, r.image_bytes, r.image_md5): r.slide_id
                for r in cohort.itertuples(index=False)}
        for i, future in enumerate(as_completed(jobs), 1):
            future.result()
            print(f"{i}/{len(cohort)} verified {jobs[future]}", flush=True)
    freeze_json(STUDY / "download.json", {"images": len(cohort), "bytes": int(cohort.image_bytes.sum()),
                "all_distributor_md5_verified": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "download"))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    else:
        acquire()
