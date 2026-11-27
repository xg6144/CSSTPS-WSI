"""Extract the external cohort with the fixed encoder as verified downloads become available."""

import argparse
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.encoder import load_ctranspath, sha256_file
from pmf.wsi import build_tissue_grid
from .cam17_cohort import EXTERNAL
from .whole_grid_data import ENCODER, ROOT, check_h5
from .whole_grid_timing import SlideReader


@torch.inference_mode()
def extract(row, encoder, device):
    out = Path(row.feature_path)
    if out.exists():
        with h5py.File(out) as h:
            check_h5(h, row.slide_id)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    metadata, arrays, _ = build_tissue_grid(row.image_path)
    reader = SlideReader(row.image_path, metadata, arrays, encoder, device)
    temp = out.with_suffix(".h5.part")
    try:
        with h5py.File(temp, "w") as h:
            h.attrs.update({"slide_id": row.slide_id, "encoder_sha256": ENCODER, "encoder": "official CTransPath",
                            "metadata_json": json.dumps(metadata), "complete": False, "schema_version": 1,
                            "compute_precision": "bf16", "storage_precision": "float16",
                            "used_lesion_masks_for_sampling": False})
            for name, values in arrays.items():
                h.create_dataset(name, data=values)
            for scale in ("low", "high"):
                n = len(arrays[scale + "_xy_level0"])
                dataset = h.create_dataset(scale + "_features", (n, 768), dtype=np.float16)
                for start_idx in range(0, n, 1536):
                    end_idx = min(n, start_idx + 1536)
                    values = reader.encode(scale, np.arange(start_idx, end_idx))
                    if not torch.isfinite(values).all():
                        raise ValueError("Non-finite external encoder output")
                    dataset[start_idx:end_idx] = values.cpu().numpy()
            h.attrs["complete"] = True
            h.attrs["full_feature_extraction_seconds"] = time.perf_counter() - start
    finally:
        reader.close()
    os.replace(temp, out)
    print(f"Extracted {row.slide_id} ({metadata['high_tiles']} high tiles)", flush=True)


def main(args):
    torch.set_num_threads(1)
    weights = ROOT / "weights/ctranspath/ctranspath.pth"
    if sha256_file(weights) != ENCODER:
        raise ValueError("Encoder provenance mismatch")
    device = torch.device(args.device)
    encoder = load_ctranspath(weights, device=device)
    df = pd.read_csv(EXTERNAL / "cohort.csv", usecols=["slide_id", "image_path", "feature_path"])
    pending = list(df.sort_values("slide_id").iloc[args.shard::args.shards].itertuples(index=False))
    while pending:
        ready = [row for row in pending if Path(row.image_path).is_file()]
        for row in ready:
            extract(row, encoder, device)
            pending.remove(row)
        if pending and not ready:
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, default=2)
    main(parser.parse_args())
