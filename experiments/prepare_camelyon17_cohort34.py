"""Freeze the CAMELYON17 Cohort-34 (17 micrometastasis + 17 negative slides) and download it from the official S3 mirror."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from .common import atomic_json, ROOT


EXTERNAL = ROOT / "runs/experiments/cam17_micro_field_v1"
RAW = ROOT / "data/raw/camelyon17_micro"
FEATURES = ROOT / "data/features/camelyon17_micro"
BASE = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/CAMELYON17/"
BUCKET = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/"
CHUNK = 16 * 1024**2
local = threading.local()


def md5(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest()


def list_sizes(prefix):
    sizes, token = {}, None
    while True:
        params = {"list-type": "2", "prefix": "CAMELYON17/" + prefix}
        if token:
            params["continuation-token"] = token
        response = requests.get(BUCKET, params=params, timeout=30)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for obj in root.findall("{*}Contents"):
            sizes[obj.findtext("{*}Key").removeprefix("CAMELYON17/")] = int(obj.findtext("{*}Size"))
        token = root.findtext("{*}NextContinuationToken")
        if not token:
            return sizes


def prepare_cohort():
    RAW.mkdir(parents=True, exist_ok=True)
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    for name in ("checksums.md5", "stages.csv", "README.md", "license.txt"):
        path = RAW / name
        if not path.exists():
            response = requests.get(BASE + name, timeout=30)
            response.raise_for_status()
            if name == "checksums.md5" and hashlib.md5(response.content).hexdigest() != response.headers["ETag"].strip('"'):
                raise ValueError("Checksum registry does not match S3 metadata")
            path.write_bytes(response.content)
    checksums = dict((name.lstrip("*"), digest) for digest, name in
                     (line.split(maxsplit=1) for line in (RAW / "checksums.md5").read_text().splitlines()))
    for name in ("stages.csv", "README.md", "license.txt"):
        if md5(RAW / name) != checksums[name]:
            raise ValueError("Distributor metadata integrity failure")
    frame = pd.read_csv(RAW / "stages.csv")
    frame = frame[frame.patient.str.endswith(".tif")].copy()
    frame["slide_id"] = frame.patient.str.removesuffix(".tif")
    frame["subject"] = frame.slide_id.str.extract(r"^(patient_\d+)")[0]
    frame = frame[frame.subject.str[-3:].astype(int) < 100].copy()
    frame["mask"] = "masks/" + frame.slide_id + "_mask.tif"
    sizes = list_sizes("images/") | list_sizes("masks/")
    frame = frame[frame["mask"].isin(sizes)]
    positive = frame[frame.stage.eq("micro")].copy()
    if not ("annotations/" + positive.slide_id + ".xml").isin(checksums).all():
        raise ValueError("A positive external slide has no released annotation")
    selected = [positive]
    for center, cases in positive.groupby("center"):
        normal = frame[(frame.center == center) & frame.stage.eq("negative")].copy()
        normal["order"] = normal.slide_id.map(lambda s: hashlib.sha256(("cam17-control:" + s).encode()).hexdigest())
        selected.append(normal.sort_values("order").iloc[:len(cases)])
    cohort = pd.concat(selected).sort_values("slide_id").copy()
    cohort["image"] = "images/" + cohort.slide_id + ".tif"
    cohort["image_path"] = cohort.image.map(lambda s: str(RAW / s))
    cohort["mask_path"] = cohort["mask"].map(lambda s: str(RAW / s))
    cohort["feature_path"] = cohort.slide_id.map(lambda s: str(FEATURES / (s + ".h5")))
    for name in ("mask", "image"):
        cohort[name + "_bytes"] = cohort[name].map(sizes)
        cohort[name + "_md5"] = cohort[name].map(checksums)
    cam16 = pd.read_csv(ROOT / "data/manifests/camelyon16_slides.csv", usecols=["md5"])
    if (not cohort.image_md5.is_unique or cohort.image_md5.isin(cam16.md5).any() or
            cohort[["mask_bytes", "image_bytes", "image_md5"]].isna().any().any() or
            cohort.loc[cohort.stage.eq("micro"), "mask_md5"].isna().any()):
        raise ValueError("Duplicate or unverified WSI in external cohort")
    if len(positive) != 17 or len(cohort) != 34:
        raise ValueError("Distributor cohort size changed")
    columns = ["slide_id", "subject", "stage", "center", "image", "mask", "image_path", "mask_path", "feature_path",
               "image_bytes", "mask_bytes", "image_md5", "mask_md5"]
    content = cohort[columns].to_csv(index=False)
    manifest = EXTERNAL / "cohort.csv"
    if manifest.exists() and manifest.read_text() != content:
        raise ValueError("External cohort changed")
    manifest.write_text(content)
    return cohort[columns]


def fetch_range(key, part, marker_dir, total, start):
    end = min(start + CHUNK, total) - 1
    marker = marker_dir / str(start)
    if marker.exists():
        return
    if not hasattr(local, "session"):
        local.session = requests.Session()
    for attempt in range(6):
        try:
            with local.session.get(BASE + key, headers={"Range": f"bytes={start}-{end}"},
                                   stream=True, timeout=(15, 60)) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers["Content-Range"] != f"bytes {start}-{end}/{total}":
                    raise ValueError("Unexpected S3 byte range")
                written = 0
                with part.open("r+b", buffering=0) as output:
                    output.seek(start)
                    for block in response.iter_content(512 * 1024):
                        written += output.write(block)
                if written != end - start + 1:
                    raise IOError("Incomplete S3 byte range")
            marker.touch()
            return
        except (requests.RequestException, OSError, ValueError):
            if attempt == 5:
                raise
            time.sleep(min(10, 2**attempt))


def download(pool, key, size, digest):
    destination = RAW / key
    destination.parent.mkdir(exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != size or md5(destination) != digest:
            raise ValueError(f"Integrity failure in existing {key}")
        return
    part = destination.with_suffix(".part")
    marker_dir = destination.with_suffix(".chunks")
    marker_dir.mkdir(exist_ok=True)
    if not part.exists():
        if any(marker_dir.iterdir()):
            raise IOError("Orphan download resume markers")
        with part.open("xb") as out:
            out.truncate(size)
    if part.stat().st_size != size:
        raise ValueError("Unexpected partial download size")
    list(pool.map(lambda i: fetch_range(key, part, marker_dir, size, i), range(0, size, CHUNK)))
    if md5(part) != digest:
        raise ValueError(f"Distributor checksum mismatch for {key}")
    os.replace(part, destination)
    for marker in marker_dir.iterdir():
        marker.unlink()
    marker_dir.rmdir()


def main():
    cohort = prepare_cohort().sort_values("image_bytes")
    needed = sum(int(getattr(row, k + "_bytes")) for row in cohort.itertuples()
                 for k in (("image", "mask") if row.stage == "micro" else ("image",))
                 if not (RAW / getattr(row, k)).exists())
    if shutil.disk_usage(RAW).free < needed + 6 * 1024**3:
        raise IOError("Insufficient working storage for this cohort")
    print(f"Fixed {len(cohort)} slides / {cohort.subject.nunique()} patients; {needed / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(max_workers=96) as pool, ThreadPoolExecutor(max_workers=4) as slides:
        def fetch_slide(row):
            for kind in (("mask", "image") if row.stage == "micro" else ("image",)):
                download(pool, getattr(row, kind), int(getattr(row, kind + "_bytes")), getattr(row, kind + "_md5"))
            return row.slide_id

        jobs = [slides.submit(fetch_slide, row) for row in cohort.itertuples(index=False)]
        for index, job in enumerate(as_completed(jobs), start=1):
            print(f"{index}/{len(cohort)} verified {job.result()}", flush=True)
    atomic_json(EXTERNAL / "download.json", {"images": len(cohort), "tumor_masks": int(cohort.stage.eq("micro").sum()),
                "patients": int(cohort.subject.nunique()),
                "bytes": int(cohort.image_bytes.sum() + cohort.loc[cohort.stage.eq("micro"), "mask_bytes"].sum()),
                "all_matched_distributor_md5": True})


if __name__ == "__main__":
    main()
