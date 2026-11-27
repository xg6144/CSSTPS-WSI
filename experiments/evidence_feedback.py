"""Run fixed and feedback-guided observation policies on raw whole-slide images."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.focus_selection import select_parents, select_within_parents
from pmf.lesion_evaluation import peak_indices
from pmf.lesion_search import round_sizes
from pmf.observed_evidence import fuse_evidence, observe_neighbors
from pmf.whole_grid_field import child_slots, coverage_order
from pmf.wsi import build_tissue_grid
from .cam17plus_cohort import freeze, freeze_json
from .evidence_readout import OUT, read_tiles, save_npz
from .field_verifier_pilot import development
from .focus_rank_cohort import ROOT, STUDY
from .focus_rank_fit import linear
from .focus_rank_predict import Inference, PREDS, verify_lock
from .whole_grid_data import MANIFESTS, OUTPUT, manifest, normalize
from .whole_grid_timing import SlideReader


ROUTES = ("direct", "static", "adaptive", "shuffled", "regional_feedback")
PREDICTIONS = OUT/"predictions"


class AcquiredTiles:
    def __init__(self, model, reader, n, calibration):
        self.model, self.reader, self.calibration = model, reader, calibration
        self.seen = np.zeros(n, bool)
        self.signals = np.empty((n, 2), dtype=np.float32)
        self.bits = np.empty((n, 32), dtype=np.uint8)

    def reveal(self, ids):
        missing = ids[~self.seen[ids]]
        if len(missing):
            signals, bits = read_tiles(self.model, self.reader, missing)
            self.signals[missing], self.bits[missing] = signals, bits
            self.seen[missing] = True
        return fuse_evidence(self.signals[ids], self.calibration)


@torch.inference_mode()
def predict_slide(model, calibration, token, image, destination, routes):
    meta, arrays, _ = build_tissue_grid(image)
    grid, parents = arrays["high_grid_rc"], arrays["parent_indices"]
    reader = SlideReader(image, meta, arrays, model.encoder, model.device)
    observed = AcquiredTiles(model, reader, len(grid), calibration)
    traces = {}
    try:
        low = normalize(reader.encode("low", np.arange(meta["low_tiles"])), "low", model.stats)
        spatial_rank = np.argsort(coverage_order(grid))
        if any(route != "direct" for route in routes):
            region = linear(low, model.models["enriched_focus"]).cpu().numpy()
            regional_schedule = select_parents(grid, parents, region)
        if any(route in ("adaptive", "static", "shuffled") for route in routes):
            slots = torch.as_tensor(child_slots(grid), device=model.device, dtype=torch.long)
            _, _, morphology = model.field(low, torch.as_tensor(parents, device=model.device), slots, morphology=True)
            child = linear(morphology, model.models["verifier"]).cpu().numpy()
            morphological_schedule = select_within_parents(grid, parents, regional_schedule, child)
        for route in routes:
            if route in ("direct", "static"):
                if route == "direct":
                    direct = linear(low, model.models["enriched_direct"]).cpu().numpy()
                    schedule = select_parents(grid, parents, direct)
                else:
                    schedule = morphological_schedule
                ids = np.concatenate(schedule)
                observed.reveal(ids)
                sources = np.full(len(ids), -1, int)
            else:
                if route == "regional_feedback":
                    schedule = regional_schedule
                    ordering = np.lexsort((spatial_rank, -region[parents]))
                else:
                    schedule = morphological_schedule
                    ordering = np.lexsort((spatial_rank, -child, -region[parents]))
                ids, sources = observe_neighbors(grid, schedule, np.argsort(ordering), observed.reveal,
                                                 calibration["threshold"], shuffle=route == "shuffled")
            traces[route], traces[route+"_source"] = ids, sources
    finally:
        reader.close()
    union = np.flatnonzero(observed.seen)
    np.testing.assert_array_equal(union, np.unique(np.concatenate([traces[r] for r in routes])))
    signals = observed.signals[union]
    fused = fuse_evidence(signals, calibration)
    if len(routes) == 1:
        ids = traces[routes[0]]
        ix = np.searchsorted(union, ids)
        for name, scores in (("verifier", signals[ix, 0]), ("fused", fused[ix])):
            peaks = peak_indices(grid, ids, scores)
            traces[name+"_detection_xy_level0"] = (arrays["high_xy_level0"][ids[peaks]]
                + 64. / np.array([meta["mpp_x"], meta["mpp_y"]]))
            traces[name+"_detection_score"] = scores[peaks]
    save_npz(destination, token=token, slide=Path(image).stem, metadata=json.dumps(meta), grid=grid,
             union=union, signals=signals, fused=fused, bits=observed.bits[union], **traces)


def freeze_inputs():
    calibration = json.loads((OUT/"calibration.json").read_text())
    if (calibration["model"] != verify_lock(STUDY/"model_lock.json")
            or calibration["protocol_sha256"] != sha256_file(OUT/"protocol.json")
            or calibration["normal_fit_signals_sha256"] != sha256_file(OUT/"normal_fit_signals.npz")):
        raise ValueError("Calibration does not match study inputs")
    files = [OUT/"protocol.json", OUT/"calibration.json", STUDY/"model_lock.json", *MANIFESTS.values(),
             Path(__file__), ROOT/"pmf/observed_evidence.py", ROOT/"experiments/evidence_readout.py",
             ROOT/"pmf/lesion_search.py", ROOT/"experiments/field_verifier_pilot.py"]
    freeze_json(OUT/"design.json", {str(f.relative_to(ROOT)): sha256_file(f) for f in files})


def seal_predictions():
    token = verify_lock(OUT/"design.json")
    known = json.loads((STUDY/"development_prediction_lock.json").read_text())
    calibration = json.loads((OUT/"calibration.json").read_text())
    hashes, audit = {}, []
    for sid in development().slide_id:
        path = PREDICTIONS/(sid+".npz")
        previous = PREDS/(sid+".npz")
        if sha256_file(previous) != known["files"][sid]:
            raise ValueError("Changed original static reference")
        with np.load(path) as z, np.load(previous) as old:
            if z["token"].item() != token or z["slide"].item() != sid:
                raise ValueError("Incorrect slide or policy")
            grid, union, signals, fused = z["grid"], z["union"], z["signals"], z["fused"]
            np.testing.assert_array_equal(grid, old["grid"])
            np.testing.assert_array_equal(fused, fuse_evidence(signals, calibration))
            np.testing.assert_array_equal(union, np.unique(np.concatenate([z[r] for r in ROUTES])))
            if signals.shape != (len(union), 2) or not np.isfinite(signals).all() or z["bits"].shape != (len(union), 32):
                raise ValueError("Incomplete tile output")
            sizes = round_sizes(len(grid), 10)
            fallback = np.split(z["static"], np.cumsum(sizes)[:-1])
            same = (("direct", "enriched_direct"), ("static", "enriched_focus_pmf"))
            for route, original in same:
                ids = z[route]
                np.testing.assert_array_equal(ids, old[original])
                ix = np.searchsorted(union, ids)
                ref = np.searchsorted(old["union"], ids)
                audit.append(dict(slide_id=sid, route=route, reads=len(ids),
                    max_logit_difference=float(np.max(np.abs(signals[ix, 0]-old["scores"][ref]))),
                    differing_mask_pixels=int(np.unpackbits(z["bits"][ix] ^ old["bits"][ref]).sum())))
            for route in ROUTES:
                ids, sources = z[route], z[route+"_source"]
                if len(np.unique(ids)) != len(ids) or len(ids) != len(grid)//10 or len(sources) != len(ids):
                    raise ValueError("Incorrect observation budget")
                start = 0
                for stage, size in enumerate(sizes):
                    batch = ids[start:start+size]
                    origin = sources[start:start+size]
                    coverage = size if stage == 0 else size//5
                    if route != "direct" or stage == 0:
                        np.testing.assert_array_equal(batch[:coverage], fallback[stage][:coverage])
                    local = origin >= 0
                    if np.any(local[:coverage]) or local.sum() > (size-coverage)//4:
                        raise ValueError("Neighborhood read in a protected slot")
                    anchors = origin[local]
                    if len(anchors):
                        distance2 = np.square(grid[batch[local]] - grid[anchors]).sum(1)
                        if not np.isin(anchors, ids[:start]).all() or np.any((distance2 == 0) | (distance2 > 9)):
                            raise ValueError("Neighborhood read lacks an eligible preceding observation")
                        if route != "shuffled" and (fused[np.searchsorted(union, anchors)] <= calibration["threshold"]).any():
                            raise ValueError("Non-triggering evidence used by adaptive route")
                    start += size
        hashes[sid] = sha256_file(path)
    freeze(OUT/"static_replay.csv", pd.DataFrame(audit).to_csv(index=False).encode())
    freeze_json(OUT/"prediction_lock.json", dict(model=token, files=hashes))


def benchmark(model, calibration, token):
    destinations = OUT/"single_policy"
    frame = manifest("dev54").set_index("slide_id")
    slides = json.loads((OUTPUT/"design.json").read_text())["timing"]
    logs = []
    for sid in slides:
        output = destinations/(sid+".npz")
        torch.cuda.synchronize(model.device)
        start = time.perf_counter()
        predict_slide(model, calibration, token, frame.loc[sid, "image_path"], output, ("adaptive",))
        torch.cuda.synchronize(model.device)
        seconds = time.perf_counter() - start
        with np.load(output) as z, np.load(PREDICTIONS/(sid+".npz")) as joint:
            for k in ("adaptive", "adaptive_source"):
                np.testing.assert_array_equal(z[k], joint[k])
            pos = np.searchsorted(joint["union"], z["union"])
            for k in ("signals", "bits", "fused"):
                np.testing.assert_array_equal(z[k], joint[k][pos])
            logs.append(dict(slide_id=sid, seconds=seconds, unique_raw_reads=len(pos), candidates=len(z["grid"])))
    if not (destinations/"timings.csv").exists():
        freeze(destinations/"timings.csv", pd.DataFrame(logs).to_csv(index=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "predict", "raw", "benchmark", "seal"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--route", choices=ROUTES, default="adaptive")
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.action == "freeze":
        return freeze_inputs()
    if args.action == "seal":
        return seal_predictions()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard")
    if args.action == "raw" and (args.image is None or args.output is None):
        parser.error("raw requires --image and --output")
    token = verify_lock(OUT/"design.json")
    model = Inference(args.device)
    calibration = json.loads((OUT/"calibration.json").read_text())
    if args.action == "raw":
        return predict_slide(model, calibration, token, args.image, args.output, (args.route,))
    if args.action == "benchmark":
        return benchmark(model, calibration, token)
    frame = development().sort_values("slide_id").iloc[args.shard::args.shards]
    for i, row in enumerate(frame.itertuples(index=False), start=1):
        path = PREDICTIONS/(row.slide_id+".npz")
        if path.exists():
            with np.load(path) as z:
                if z["token"].item() != token or z["slide"].item() != row.slide_id:
                    raise ValueError("Existing output belongs to a different study")
        else:
            predict_slide(model, calibration, token, row.image_path, path, ROUTES)
        print(f"{i}/{len(frame)} {row.slide_id}", flush=True)


if __name__ == "__main__":
    main()
