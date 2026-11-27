"""Run the matched seed-42 classifiers on four prespecified raw WSIs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

import numpy as np
import pandas as pd
import torch

from pmf.encoder import load_ctranspath, sha256_file
from pmf.whole_grid_field import coverage_order, observe
from pmf.wsi import WSITileDataset, build_tissue_grid
from .train import atomic_json
from .whole_grid_data import ENCODER, OUTPUT, ROOT, local_teacher, manifest, normalize, statistics
from .whole_grid_field import load_field
from .whole_grid_heads import forward, model_for


class SlideReader:
    """Reuse independent OpenSlide handles in each reader thread across selection rounds."""

    def __init__(self, image, metadata, arrays, encoder, device):
        self.image, self.metadata, self.arrays = image, metadata, arrays
        self.encoder, self.device = encoder, device
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.local = threading.local()
        self.handles = []

    def tile(self, scale, idx):
        if not hasattr(self.local, scale):
            source = WSITileDataset(self.image, self.arrays[scale + "_xy_level0"], self.metadata,
                                    2. if scale == "low" else .5)
            setattr(self.local, scale, source)
            self.handles.append(source)
        return getattr(self.local, scale)[int(idx)]

    def encode(self, scale, indices):
        blocks = []
        for start in range(0, len(indices), 96):
            batch = indices[start:start + 96]
            pixels = torch.stack(list(self.pool.map(lambda i: self.tile(scale, i), batch)))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                blocks.append(self.encoder(pixels.to(self.device)).half())
        return torch.cat(blocks)

    def close(self):
        self.pool.shutdown()
        for source in self.handles:
            source.close()


@torch.inference_mode()
def measure(device):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    weights = ROOT / "weights/ctranspath/ctranspath.pth"
    if sha256_file(weights) != ENCODER:
        raise ValueError("Unexpected raw encoder checkpoint")
    encoder = load_ctranspath(weights, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        encoder(torch.zeros(8, 3, 224, 224, device=device))
    field, teacher, stats = load_field("weak", device), local_teacher("weak", device), statistics(device)
    models, cached_predictions = {}, {}
    for policy in ("coverage", "refreshed", "full"):
        path = OUTPUT / f"clam_{policy}_s42"
        state = torch.load(path / "final.pt", map_location=device, weights_only=True)
        models[policy] = model_for("clam").to(device).eval()
        models[policy].load_state_dict(state["model"])
        scores = pd.read_csv(path / "development.csv")
        cached_predictions[policy] = scores[(scores.role == "dev54") & (scores.view == policy)].set_index("slide_id")
    cached = torch.load(OUTPUT / "weak_selections.pt", map_location="cpu", weights_only=True)
    chosen = json.loads((OUTPUT / "design.json").read_text())["timing"]
    paths = manifest("dev54").set_index("slide_id").image_path.to_dict()
    folder = OUTPUT / "raw_timing"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261119)
    records = []
    for sid in chosen:
        for sequence, policy in enumerate(rng.permutation(["coverage", "refreshed", "full"])):
            output = folder / f"{sid}_{policy}.json"
            if output.exists():
                records.append(json.loads(output.read_text()))
                continue
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            meta, arrays, _ = build_tissue_grid(paths[sid])
            reader = SlideReader(paths[sid], meta, arrays, encoder, device)
            n = len(arrays["high_grid_rc"])
            try:
                low = normalize(reader.encode("low", np.arange(len(arrays["low_xy_level0"]))), "low", stats)
                if policy == "refreshed":
                    actual = []

                    def reveal(indices):
                        high = normalize(reader.encode("high", indices), "high", stats)
                        actual.append(high)
                        return teacher(high).clamp(-18, 18)

                    indices, _, _ = observe(field, low, torch.as_tensor(arrays["parent_indices"], device=device),
                                             arrays["high_grid_rc"], reveal, 10, policy)
                    high = torch.cat(actual)
                else:
                    indices = np.arange(n) if policy == "full" else coverage_order(arrays["high_grid_rc"])[:n // 10]
                    high = normalize(reader.encode("high", indices), "high", stats)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logit = float(forward(models[policy], "clam", low, high)[0])
            finally:
                reader.close()
            if len(indices) != len(np.unique(indices)) or len(indices) != (n if policy == "full" else n // 10):
                raise ValueError("Raw inference exceeded budget or reread tiles")
            # Persist the deployment output before stopping the clock.
            atomic_json(folder / f"{sid}_{policy}_prediction.json", {"slide_id": sid, "logit": logit,
                        "high_tile_indices": indices.tolist()})
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - start
            reference = np.arange(n) if policy == "full" else cached[sid][policy + "_10"]["indices"].numpy()
            record = {"slide_id": sid, "policy": policy, "order_on_slide": sequence + 1, "seconds": elapsed,
                      "low_tiles": len(low), "high_tiles": len(indices), "n": n, "raw_logit": logit,
                      "cached_logit": float(cached_predictions[policy].loc[sid, "logit"]),
                      "raw_cache_selection_overlap": len(np.intersect1d(reference, indices)) / len(indices)}
            atomic_json(output, record)
            records.append(record)
            print(f"{sid} {policy} {elapsed:.2f}s", flush=True)
    pd.DataFrame(records).to_csv(folder / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:3")
    measure(torch.device(parser.parse_args().device))
