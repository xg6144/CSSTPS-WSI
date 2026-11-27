"""Run all prespecified policies from raw WSI pixels on the actual 10% observation support."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.encoder import load_ctranspath, sha256_file
from pmf.focus_selection import select_parents, select_within_parents
from pmf.segmentation import ObservedROIDecoder
from pmf.whole_grid_field import child_slots
from pmf.wsi import build_tissue_grid
from .anchored_readout import setup
from .cam17plus_cohort import freeze, freeze_json
from .field_segmentation import pyramid
from .field_verifier_pilot import development
from .focus_rank_cohort import STUDY
from .focus_rank_fit import linear
from .whole_grid_data import ENCODER, ROOT, normalize, statistics
from .whole_grid_field import load_field
from .whole_grid_timing import SlideReader


ARMS = tuple(p+"_"+s for p in ("original","enriched") for s in ("direct","focus","focus_pmf"))
PREDS = STUDY/"predictions"


def images():
    dev = development()[["slide_id","role","image_path"]]
    external = pd.read_csv(STUDY/"external_cohort.csv")[dev.columns]
    frame = pd.concat([dev, external], ignore_index=True)
    if not frame.slide_id.is_unique:
        raise ValueError("Repeated input")
    return frame


def verify_lock(path):
    for rel, digest in json.loads(path.read_text()).items():
        if sha256_file(ROOT/rel) != digest:
            raise ValueError(f"Study input changed: {rel}")
    return sha256_file(path)


class Inference:
    def __init__(self, device):
        self.token = verify_lock(STUDY/"model_lock.json")
        self.device = setup(42, device)
        weight_path = ROOT/"weights/ctranspath/ctranspath.pth"
        if sha256_file(weight_path) != ENCODER:
            raise ValueError("Incorrect encoder")
        self.encoder = load_ctranspath(weight_path, device=self.device)
        self.field = load_field("weak", self.device)
        self.stats = statistics(self.device)
        self.models = torch.load(STUDY/"rankers.pt", weights_only=True, map_location=self.device)
        self.decoder = ObservedROIDecoder(width=32).to(self.device).eval()
        self.decoder.load_state_dict(torch.load(STUDY/"decoder.pt", weights_only=True, map_location=self.device))

    @torch.inference_mode()
    def run(self, source, dest):
        meta, arrays, _ = build_tissue_grid(source)
        reader = SlideReader(source, meta, arrays, self.encoder, self.device)
        grid, parents = arrays["high_grid_rc"], arrays["parent_indices"]
        traces = {}
        try:
            low = normalize(reader.encode("low", np.arange(meta["low_tiles"])), "low", self.stats)
            loc = torch.as_tensor(child_slots(grid), device=self.device, dtype=torch.long)
            _, _, predicted = self.field(low, torch.as_tensor(parents, device=self.device), loc, morphology=True)
            child = linear(predicted, self.models["verifier"]).cpu().numpy()
            for panel in ("original","enriched"):
                for route in ("direct","focus"):
                    arm = panel+"_"+route
                    parent_score = linear(low, self.models[arm]).cpu().numpy()
                    batches = select_parents(grid, parents, parent_score)
                    traces[arm] = np.concatenate(batches)
                    if route == "focus":
                        traces[arm+"_pmf"] = np.concatenate(select_within_parents(grid, parents, batches, child))
            union = np.unique(np.concatenate(list(traces.values())))
            packed, scores = [], []
            for start in range(0, len(union), 64):
                ids = union[start:start+64]
                pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), ids))).to(self.device)
                with torch.autocast(self.device.type, dtype=torch.bfloat16):
                    levels = pyramid(self.encoder, pixels)
                    embedding = self.encoder.avgpool(levels[-1].flatten(2)).flatten(1).half()
                    logits = self.decoder([v.half().float() for v in levels], (64,64))
                high = normalize(embedding, "high", self.stats)
                scores.append(linear(high, self.models["verifier"]).cpu().numpy())
                masks = F.avg_pool2d(logits.float().sigmoid(), 4)[:,0] >= .5
                packed.append(np.packbits(masks.flatten(1).cpu().numpy(), axis=1))
        finally:
            reader.close()
        joint = dict(token=self.token, slide=Path(source).stem, grid=grid, union=union, bits=np.concatenate(packed),
                     scores=np.concatenate(scores), metadata=json.dumps(meta))
        for arm, ids in traces.items():
            if len(ids) != len(grid)//10 or len(np.unique(ids)) != len(ids):
                raise ValueError("Incorrect read budget")
            joint[arm] = ids
        stream = BytesIO()
        np.savez_compressed(stream, **joint)
        dest.parent.mkdir(exist_ok=True, parents=True)
        freeze(dest, stream.getvalue())


def predict(device, shard, shards, partition):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    model = Inference(device)
    frame = images()
    frame = frame[frame.role.eq("external") if partition == "external" else frame.role.ne("external")]
    pending = list(frame.sort_values("slide_id").iloc[shard::shards].itertuples(index=False))
    while pending:
        available = [r for r in pending if Path(r.image_path).is_file()]
        if not available:
            if partition == "development":
                raise FileNotFoundError(pending[0].image_path)
            time.sleep(3)
            continue
        for row in available:
            dest = PREDS/(row.slide_id+".npz")
            if dest.exists():
                with np.load(dest) as z:
                    if z["token"].item() != model.token or z["slide"].item() != row.slide_id:
                        raise ValueError("Existing prediction provenance differs")
            else:
                model.run(row.image_path, dest)
            pending.remove(row)
            print(f"{row.slide_id} complete, {len(pending)} remaining on worker {shard}", flush=True)


def seal():
    token = verify_lock(STUDY/"model_lock.json")
    frame = images()
    downloaded = json.loads((STUDY/"external_download.json").read_text())
    if downloaded["verified"] != sum(frame.role.eq("external")):
        raise ValueError("Raw external cohort is incomplete")
    hashes = {}
    for row in frame.itertuples(index=False):
        dest = PREDS/(row.slide_id+".npz")
        with np.load(dest, allow_pickle=False) as z:
            union, grid = z["union"], z["grid"]
            if z["token"].item() != token or z["slide"].item() != row.slide_id or z["bits"].shape != (len(union),32):
                raise ValueError(f"Incomplete prediction {row.slide_id}")
            if z["scores"].shape != (len(union),) or not np.isfinite(z["scores"]).all():
                raise ValueError("Invalid observed evidence")
            for arm in ARMS:
                ids = z[arm]
                if len(np.unique(ids)) != len(ids) or len(ids) != len(grid)//10:
                    raise ValueError("Duplicate or incorrect observation count")
            np.testing.assert_array_equal(union, np.unique(np.concatenate([z[arm] for arm in ARMS])))
            for p in ("original","enriched"):
                np.testing.assert_array_equal(grid[z[p+"_focus"]]//4, grid[z[p+"_focus_pmf"]]//4)
        hashes[row.slide_id] = sha256_file(dest)
    freeze_json(STUDY/"prediction_lock.json",dict(model=token, files=hashes))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("development","external","raw","seal"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "seal":
        seal()
    elif args.action == "raw":
        if args.image is None or args.output is None:
            parser.error("raw requires --image and --output")
        Inference(args.device).run(args.image, args.output)
    else:
        predict(args.device, args.shard, args.shards, args.action)
