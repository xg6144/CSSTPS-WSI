"""Extract all tissue-grid features, with no lesion-mask-based tile sampling."""

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from pmf.encoder import load_ctranspath, sha256_file
from pmf.wsi import WSITileDataset, build_tissue_grid


def extract_slide(row, model, device, args, checkpoint_hash):
    destination = Path(row.feature_path)
    if destination.exists():
        with h5py.File(destination) as f:
            if f.attrs.get("complete", False) and f.attrs.get("encoder_sha256") == checkpoint_hash:
                return {"slide_id": row.slide_id, "status": "existing"}
        raise ValueError(f"Incompatible existing feature cache: {destination}")
    start = time.perf_counter()
    metadata, arrays, thumbnail = build_tissue_grid(row.image_path, args.min_tissue_fraction)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".h5.part")
    counts = {}
    with h5py.File(temporary, "w") as cache:
        cache.attrs.update({"slide_id": row.slide_id, "schema_version": 1, "complete": False,
                            "encoder": "official CTransPath", "encoder_sha256": checkpoint_hash,
                            "compute_precision": "bf16", "storage_precision": "float16",
                            "used_lesion_masks_for_sampling": False,
                            "metadata_json": json.dumps(metadata)})
        for name, values in arrays.items():
            cache.create_dataset(name, data=values)
        for scale, mpp in (("low", 2.), ("high", .5)):
            data = WSITileDataset(row.image_path, arrays[scale + "_xy_level0"], metadata, mpp)
            options = {"multiprocessing_context": "spawn", "prefetch_factor": 2} if args.workers else {}
            loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers,
                                shuffle=False, pin_memory=device.type == "cuda", **options)
            target = cache.create_dataset(scale + "_features", shape=(len(data), 768), dtype=np.float16)
            offset = 0
            for pixels in loader:
                with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    features = model(pixels.to(device, non_blocking=True))
                if features.shape[1] != 768 or not torch.isfinite(features).all():
                    raise ValueError(f"Invalid real encoder features: {row.slide_id}")
                values = features.float().cpu().numpy().astype(np.float16)
                target[offset:offset + len(values)] = values
                offset += len(values)
            data.close()
            assert offset == len(data)
            counts[scale + "_tiles"] = offset
        cache.attrs["complete"] = True
        cache.attrs["full_feature_extraction_seconds"] = time.perf_counter() - start
    os.replace(temporary, destination)
    return {"slide_id": row.slide_id, "status": "complete", **counts,
            "seconds": round(time.perf_counter() - start, 3), "path": str(destination)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/splits/camelyon16_v1/extraction_order.csv")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-tissue-fraction", type=float, default=.10)
    parser.add_argument("--max-slides", type=int)
    parser.add_argument("--weights", default="weights/ctranspath/ctranspath.pth")
    args = parser.parse_args()
    torch.set_num_threads(2)
    frame = pd.read_csv(args.manifest)
    if (frame.official_split != "development").any():
        raise ValueError("This extractor experiment only accepts development slides")
    if args.max_slides:
        frame = frame.iloc[:args.max_slides]
    frame = frame.iloc[args.shard_index::args.num_shards]
    device = torch.device(args.device)
    model = load_ctranspath(args.weights, device=str(device))
    checkpoint_hash = sha256_file(args.weights)
    log_path = Path(f"runs/experiments/extract_shard_{args.shard_index}.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    for row in frame.itertuples(index=False):
        try:
            result = extract_slide(row, model, device, args, checkpoint_hash)
        except Exception as exc:
            result = {"slide_id": row.slide_id, "status": "failed", "error": repr(exc)}
            failures.append(result)
        result["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        with log_path.open("a") as f:
            f.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)
    if failures:
        raise SystemExit(f"Feature extraction failures: {len(failures)}")


if __name__ == "__main__":
    main()
