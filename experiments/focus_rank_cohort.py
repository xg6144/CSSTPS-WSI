"""Select the annotation panels and a group-disjoint CAMELYON17 evaluation cohort."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

from pmf.encoder import sha256_file
from .cam17_cohort import CHUNK, EXTERNAL, RAW, download, fetch_range, list_sizes, md5
from .cam17plus_cohort import BOOK, FILES, XMLS, STUDY as PREVIOUS, freeze, freeze_json, xml_polygons
from .whole_grid_data import MANIFESTS, OUTPUT, ROOT, STATS, manifest


STUDY = ROOT / "runs/experiments/pmf_focus_rank_v1"
PLAN = STUDY / "protocol.json"


def ordered(ids, prefix):
    return sorted(ids, key=lambda sid: hashlib.sha256((prefix + sid).encode()).digest())


def panels():
    fit = manifest("fit").set_index("slide_id")
    original = json.loads((OUTPUT/"design.json").read_text())["mask7"]
    old = fit.loc[original]
    common = list(old[old.lesion_class == "micro"].index)
    additions = []
    for center in sorted(fit.center.unique()):
        macros = old[(old.center == center) & old.lesion_class.eq("macro")]
        common.append(ordered(macros.index, "focus-rank-keep:")[0])
        candidates = fit[fit.center.eq(center) & fit.lesion_class.eq("micro") & fit.exhaustive_annotation]
        additions.append(ordered(candidates.index.difference(original), "focus-rank-add:")[0])
    enriched = sorted(common + additions)
    if len(set(common)) != 5 or len(enriched) != 7 or sum(fit.loc[enriched].lesion_class == "micro") != 5:
        raise ValueError("Invalid annotation panel")
    value = dict(original=sorted(original), enriched=enriched, common=sorted(common),
                 hashes={str(p.relative_to(ROOT)): sha256_file(p) for p in (PLAN, STATS, *MANIFESTS.values())})
    freeze_json(STUDY/"panels.json", value)
    return value


def prepare_external():
    for path, (_, digest) in FILES.items():
        if md5(path) != digest:
            raise ValueError("Changed CAMELYON+ reference")
    old1, old2 = pd.read_csv(EXTERNAL/"cohort.csv"), pd.read_csv(PREVIOUS/"cohort.csv")
    excluded = set(old1.subject) | set(old2.challenge_group)
    excluded_hashes = set(old1.image_md5) | set(old2.image_md5) | set(pd.read_csv(ROOT/"data/manifests/camelyon16_slides.csv").md5)
    book = pd.read_excel(BOOK).set_index("slide", verify_integrity=True)
    official = pd.read_csv(RAW/"stages.csv")
    official = official[official.patient.str.endswith(".tif")].copy()
    official.index = official.patient.str.removesuffix(".tif")
    book = book.join(official[["stage", "center"]])
    book = book[book.index.str.fullmatch(r"patient_0\d\d_node_[0-4]")].copy()
    book["group"] = book.index.str.split("_node_").str[0]
    micro_groups = set(book[book.label.eq("micro")].group)
    book = book[~book.group.isin(excluded) & book.stage.eq(book.label)]
    hashes = {key.lstrip("*"): val for val, key in
              (line.split(maxsplit=1) for line in (RAW/"checksums.md5").read_text().splitlines())}
    sizes = list_sizes("images/")
    with ZipFile(XMLS) as z:
        members = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".xml")}
        selected, used = [], set(excluded)
        for center, block in book.groupby("center"):
            def take(stage, count):
                rows = []
                for sid in ordered(block[block.label.eq(stage)].index, "focus-rank-external:"):
                    group = block.at[sid, "group"]
                    key = "images/"+sid+".tif"
                    if group in used or hashes[key] in excluded_hashes:
                        continue
                    if stage == "micro" and (sid not in members or not xml_polygons(z.read(members[sid]))):
                        continue
                    if stage == "negative" and (sid in members or group in micro_groups):
                        continue
                    rows.append(dict(slide_id=sid, role="external", stage=stage, center=int(center),
                        challenge_group=group, image_key=key, image_path=str(RAW/key), image_bytes=sizes[key],
                        image_md5=hashes[key], xml_member=members.get(sid, "")))
                    used.add(group)
                    if len(rows) == count:
                        break
                return rows
            pos = take("micro", 3)
            if pos:
                neg = take("negative", len(pos))
                if len(neg) != len(pos):
                    raise ValueError("Insufficient independent matched negatives")
                selected.extend(pos + neg)
    frame = pd.DataFrame(selected).sort_values("slide_id")
    if not frame.image_md5.is_unique or not frame.challenge_group.is_unique or frame.empty:
        raise ValueError("Invalid external cohort")
    freeze(STUDY/"external_cohort.csv", frame.to_csv(index=False).encode())
    freeze_json(STUDY/"external_design.json", {str(p.relative_to(ROOT)): sha256_file(p) for p in
        (PLAN, STUDY/"external_cohort.csv", *FILES, RAW/"checksums.md5", RAW/"stages.csv",
         EXTERNAL/"cohort.csv", PREVIOUS/"cohort.csv")})
    print(frame.groupby(["center","stage"]).size().to_string(), flush=True)


def acquire_linked(pool, row, storage):
    public_path = Path(row.image_path)
    path = storage/row.image_key
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if public_path.exists():
            if public_path.stat().st_size != row.image_bytes or md5(public_path) != row.image_md5:
                raise ValueError(f"Incorrect existing image {row.slide_id}")
            return
        if not path.exists():
            part = path.with_suffix(".part")
            markers = path.with_suffix(".chunks")
            markers.mkdir(exist_ok=True)
            if not part.exists():
                if any(markers.iterdir()):
                    raise ValueError("Download markers without partial image")
                with part.open("xb") as f:
                    f.truncate(row.image_bytes)
            if part.stat().st_size != row.image_bytes:
                raise ValueError("Unexpected partial image size")
            list(pool.map(lambda start: fetch_range(row.image_key, part, markers, row.image_bytes, start),
                          range(0, row.image_bytes, CHUNK)))
            if md5(part) != row.image_md5:
                raise ValueError(f"Source checksum mismatch for {row.slide_id}")
            os.replace(part, path)
            for marker in markers.iterdir():
                marker.unlink()
            markers.rmdir()
        elif path.stat().st_size != row.image_bytes or md5(path) != row.image_md5:
            raise ValueError(f"Incorrect storage image {row.slide_id}")
        public_path.symlink_to(path.resolve())


def acquire(storage):
    frame = pd.read_csv(STUDY/"external_cohort.csv")
    needed = sum(r.image_bytes for r in frame.itertuples() if not Path(r.image_path).exists())
    print(f"{len(frame)} images, {needed/1e9:.2f} GB of new raw data", flush=True)
    root = storage if storage is not None else RAW
    root.mkdir(parents=True, exist_ok=True)
    if needed > shutil.disk_usage(root).free:
        raise OSError("Cohort exceeds free space")
    with ThreadPoolExecutor(max_workers=72) as pool, ThreadPoolExecutor(max_workers=3) as slides:
        jobs = {}
        for r in frame.itertuples():
            job = (slides.submit(acquire_linked, pool, r, storage) if storage is not None
                   else slides.submit(download, pool, r.image_key, r.image_bytes, r.image_md5))
            jobs[job] = r.slide_id
        for f in as_completed(jobs):
            f.result()
            print(f"Verified {jobs[f]}", flush=True)
    freeze_json(STUDY/"external_download.json", dict(verified=len(frame), bytes=int(frame.image_bytes.sum()),
                cohort_sha256=sha256_file(STUDY/"external_cohort.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "download"))
    parser.add_argument("--storage", type=Path, help="Volume for new images, linked into the project after MD5 verification")
    args = parser.parse_args()
    if args.action == "prepare":
        panels()
        prepare_external()
    else:
        acquire(args.storage)
