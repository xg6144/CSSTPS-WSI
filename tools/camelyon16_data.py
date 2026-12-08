#!/usr/bin/env python3
"""Prepare/resume and verify the official CAMELYON16 S3 mirror (offline helper)."""

import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw" / "camelyon16"
MANIFESTS = DATA / "manifests"
LOGS = DATA / "logs"
MANIFEST = MANIFESTS / "camelyon16_download_manifest.json"
VERIFIED = MANIFESTS / "camelyon16_verified.json"
BASE = "https://camelyon-dataset.s3.us-west-2.amazonaws.com/"
PARTIAL_ANNOTATIONS = {
    "tumor_010", "tumor_015", "tumor_018", "tumor_020", "tumor_025",
    "tumor_029", "tumor_033", "tumor_034", "tumor_044", "tumor_046",
    "tumor_051", "tumor_054", "tumor_055", "tumor_056", "tumor_067",
    "tumor_079", "tumor_085", "tumor_092", "tumor_095", "tumor_110",
}


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest_file(path):
    checksum = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def is_verified(path, row, records):
    if not path.exists():
        return False
    stat = path.stat()
    previous = records.get(row["relative_path"], {})
    return (stat.st_size == row["size"] and previous.get("md5") == row["md5"]
            and previous.get("size") == stat.st_size
            and previous.get("mtime_ns") == stat.st_mtime_ns)


def prepare():
    for directory in (RAW, MANIFESTS, LOGS):
        directory.mkdir(parents=True, exist_ok=True)
    objects = [r for r in json.loads((MANIFESTS / "camelyon16_remote_objects.json").read_text())
               if not r["key"].startswith("CAMELYON16/background_tissue/")
               and r["key"] != "CAMELYON16/pathology-tissue-background-segmentation.json"]
    checksums = {}
    for line in (RAW / "checksums.md5").read_text().splitlines():
        checksum, filename = line.split(maxsplit=1)
        checksums[filename.lstrip("*")] = checksum
    records = json.loads(VERIFIED.read_text()) if VERIFIED.exists() else {}
    rows = []
    for item in objects:
        relative = item["key"].removeprefix("CAMELYON16/")
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"Unsafe object path: {relative}")
        expected = checksums.get(relative)
        if expected is None:
            if relative != "checksums.md5":
                raise ValueError(f"No official checksum for {relative}")
            expected = digest_file(RAW / relative)
            checksum_source = "downloaded checksum list; S3 ETag also checked"
            if expected != item["etag"]:
                raise ValueError("Checksum list does not match its S3 ETag")
        else:
            checksum_source = "official checksums.md5"
        row = {**item, "relative_path": relative, "url": BASE + item["key"],
               "md5": expected, "checksum_source": checksum_source}
        rows.append(row)
        (RAW / relative).parent.mkdir(parents=True, exist_ok=True)
        target = RAW / relative
        if target.exists() and target.stat().st_size == row["size"]:
            if not is_verified(target, row, records) and digest_file(target) == expected:
                records[relative] = {"md5": expected, "size": row["size"],
                                     "mtime_ns": target.stat().st_mtime_ns}
    save_json(MANIFEST, rows)
    save_json(VERIFIED, records)
    reference_path = RAW / "evaluation" / "reference.csv"
    reference = {}
    if reference_path.exists():
        reference = {Path(r["image"]).stem: r for r in csv.DictReader(reference_path.open())}
    image_rows = []
    for row in rows:
        if not row["relative_path"].startswith("images/"):
            continue
        slide = Path(row["relative_path"]).stem
        info = reference.get(slide, {})
        split = "test" if slide.startswith("test_") else "development"
        label = info.get("type", "" if split == "test" else slide.split("_")[0])
        image_rows.append({"slide_id": slide, "official_split": split,
                           "label": label, "lesion_class": info.get("class", ""),
                           "center": info.get("center", ""),
                           "image_path": "data/raw/camelyon16/" + row["relative_path"],
                           "annotation_xml": ("data/raw/camelyon16/annotations/" + slide + ".xml")
                               if "annotations/" + slide + ".xml" in checksums else "",
                           "mask_path": "data/raw/camelyon16/masks/" + slide + "_mask.tif",
                           "exhaustive_annotation": slide not in PARTIAL_ANNOTATIONS,
                           "bytes": row["size"], "md5": row["md5"]})
    image_rows.sort(key=lambda r: r["slide_id"])
    for filename, selected in [
        ("camelyon16_slides.csv", image_rows),
        ("camelyon16_development.csv", [r for r in image_rows if r["official_split"] == "development"]),
        ("camelyon16_test.csv", [r for r in image_rows if r["official_split"] == "test"]),
    ]:
        with (MANIFESTS / filename).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(image_rows[0]))
            writer.writeheader()
            writer.writerows(selected)
    non_images = sorted([r for r in rows if not r["relative_path"].startswith("images/")],
                        key=lambda r: r["size"])
    groups = {prefix: sorted([r for r in rows if r["relative_path"].startswith("images/" + prefix)],
                            key=lambda r: r["size"]) for prefix in ("normal_", "tumor_", "test_")}
    train = []
    for index in range(max(len(groups["normal_"]), len(groups["tumor_"]))):
        for prefix in ("normal_", "tumor_"):
            if index < len(groups[prefix]):
                train.append(groups[prefix][index])
    # Make a small balanced development sample available first; start large files
    # early afterwards so that the final transfer is not a single huge slide.
    pilot = train[:12]
    ordered = (non_images + pilot + sorted(train[12:], key=lambda r: -r["size"])
               + sorted(groups["test_"], key=lambda r: -r["size"]))
    pending = [r for r in ordered if not is_verified(RAW / r["relative_path"], r, records)]
    needed = sum(max(0, r["size"] - (RAW / (r["relative_path"] + ".part")).stat().st_size)
                 if (RAW / (r["relative_path"] + ".part")).exists() else r["size"] for r in pending)
    free = shutil.disk_usage(DATA).free
    if needed + 100 * 1024**3 > free:
        raise RuntimeError(f"Insufficient space: need {needed / 1e9:.1f} GB plus 100 GiB reserve")
    transfers = []
    writeout = ("%output{>>" + str(LOGS / "camelyon16_transfers.jsonl") + "}"
                '{"file":"%{filename_effective}","http":%{http_code},'
                '"exitcode":%{exitcode},"bytes":%{size_download},'
                '"seconds":%{time_total},"speed":%{speed_download}}\n')
    for row in pending:
        if transfers:
            transfers.append("next")
        transfers.extend([
            "url = " + json.dumps(row["url"]),
            "output = " + json.dumps(str(RAW / (row["relative_path"] + ".part"))),
            "location", "fail", 'continue-at = "-"', "retry = 6", "retry-all-errors", "retry-delay = 2",
            "retry-max-time = 3600", "connect-timeout = 20", "speed-time = 120",
            "speed-limit = 1024", "write-out = " + json.dumps(writeout),
        ])
    (MANIFESTS / "camelyon16_download.curl").write_text("\n".join(transfers) + "\n")
    save_json(MANIFESTS / "camelyon16_source.json", {
        "dataset": "CAMELYON16", "source": "s3://camelyon-dataset/CAMELYON16/",
        "registry": "https://registry.opendata.aws/camelyon/", "license": "CC0",
        "prepared_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "files": len(rows), "slides": len(image_rows), "bytes": sum(r["size"] for r in rows),
        "checksum_list_sha256": hashlib.sha256((RAW / "checksums.md5").read_bytes()).hexdigest(),
        "notes": ["Official development/test splits are retained; no training split is inferred from test labels.",
                  "normal_086 was relabelled tumor_111; test_049 is excluded as a duplicate by the distributor.",
                  "20 development tumor slides have incomplete tumor annotations; do not infer background outside their polygons.",
                  "Distributed mask values: 1 normal tissue, 2 tumor; tissue masks may contain automated errors.",
                  "Auxiliary background_tissue/ objects are not included; official masks/ are included."]})
    print(json.dumps({"objects": len(rows), "slides": len(image_rows), "pending_files": len(pending),
                      "download_GB": round(needed / 1e9, 3), "free_GB": round(free / 1e9, 3)}))


def status():
    rows = json.loads(MANIFEST.read_text())
    records = json.loads(VERIFIED.read_text()) if VERIFIED.exists() else {}
    result = collections.Counter()
    for row in rows:
        path = RAW / row["relative_path"]
        partial = path.with_name(path.name + ".part")
        result["expected_bytes"] += row["size"]
        result["total_files"] += 1
        if is_verified(path, row, records):
            result["verified_files"] += 1
            result["downloaded_bytes"] += row["size"]
            result["verified_bytes"] += row["size"]
            if row["relative_path"].startswith("images/"):
                result["verified_slides"] += 1
        elif path.exists() or partial.exists():
            current = path if path.exists() else partial
            size = current.stat().st_size
            result["downloaded_bytes"] += min(size, row["size"])
            if size == row["size"]:
                result["awaiting_verification"] += 1
            else:
                result["partial_files"] += 1
    result["download_percent"] = round(100 * result["downloaded_bytes"] / result["expected_bytes"], 3)
    result["downloaded_GB"] = round(result["downloaded_bytes"] / 1e9, 3)
    result["expected_GB"] = round(result["expected_bytes"] / 1e9, 3)
    result["disk_free_GB"] = round(shutil.disk_usage(DATA).free / 1e9, 3)
    save_json(MANIFESTS / "camelyon16_status.json", dict(result))
    print(json.dumps(dict(result), indent=2))


def verify(quiet=False):
    rows = json.loads(MANIFEST.read_text())
    records = json.loads(VERIFIED.read_text()) if VERIFIED.exists() else {}
    failures = []
    newly_verified = 0
    for row in rows:
        path = RAW / row["relative_path"]
        if is_verified(path, row, records):
            continue
        partial = path.with_name(path.name + ".part")
        candidate = path if path.exists() else partial
        if not candidate.exists() or candidate.stat().st_size != row["size"]:
            continue
        checksum = digest_file(candidate)
        if checksum != row["md5"]:
            failures.append({"path": str(candidate.relative_to(ROOT)), "expected": row["md5"], "actual": checksum})
            continue
        if candidate == partial:
            os.replace(partial, path)
        records[row["relative_path"]] = {"md5": checksum, "size": row["size"],
                                        "mtime_ns": path.stat().st_mtime_ns}
        newly_verified += 1
        if newly_verified % 10 == 0:
            save_json(VERIFIED, records)
            if not quiet:
                print(f"Verified {newly_verified} additional files", flush=True)
    save_json(VERIFIED, records)
    save_json(MANIFESTS / "camelyon16_integrity_failures.json", failures)
    summary = {"newly_verified": newly_verified, "total_verified": len(records), "failures": len(failures)}
    if not quiet:
        print(json.dumps(summary))
        status()
    if failures:
        raise SystemExit(1)
    return summary


def watch():
    """Verify completed transfers locally while curl continues downloading."""
    last_bytes = -1
    last_change = time.monotonic()
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    while True:
        summary = verify(quiet=True)
        rows = json.loads(MANIFEST.read_text())
        records = json.loads(VERIFIED.read_text())
        received = 0
        for row in rows:
            path = RAW / row["relative_path"]
            if not path.exists():
                path = path.with_name(path.name + ".part")
            if path.exists():
                received += min(path.stat().st_size, row["size"])
        complete = len(records) == len(rows)
        if received != last_bytes:
            last_bytes = received
            last_change = time.monotonic()
        state = {"started_at_utc": started, "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                 "complete": complete, "verified_files": len(records), "expected_files": len(rows),
                 "received_bytes": received, "expected_bytes": sum(r["size"] for r in rows),
                 "integrity_failures": 0}
        save_json(MANIFESTS / "camelyon16_download_state.json", state)
        if summary["newly_verified"] or complete:
            print(json.dumps(state), flush=True)
        if complete:
            status()
            return
        if time.monotonic() - last_change > 7200:
            state["error"] = "No transfer progress for two hours; resume with the documented curl command."
            save_json(MANIFESTS / "camelyon16_download_state.json", state)
            raise SystemExit(state["error"])
        time.sleep(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "status", "verify", "watch"))
    args = parser.parse_args()
    {"prepare": prepare, "status": status, "verify": verify, "watch": watch}[args.command]()
