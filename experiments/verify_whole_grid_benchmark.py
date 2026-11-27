"""Replay the complete observation traces and fixed model scores without fitting."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.encoder import load_ctranspath, sha256_file
from pmf.segmentation import ObservedROIDecoder
from .anchored_readout import setup
from .cam17_cohort import EXTERNAL
from .cam17_field_benchmark import freeze, head_sources, predict
from .field_segmentation import SEG, dense_slide
from .train import atomic_json
from .whole_grid_data import MANIFESTS, OUTPUT, REGIMES, ROOT, SEEDS, check_h5, local_teacher, manifest, statistics
from .whole_grid_field import load_field, slide_selections
from .whole_grid_heads import TRIALS, evaluate, model_for, provenance, views


@torch.inference_mode()
def development(device):
    device = setup(42, device)
    stats = statistics(device)
    ntraces, nscores, maxdiff = 0, 0, 0.
    for regime in REGIMES:
        saved = torch.load(OUTPUT / (regime + "_selections.pt"), map_location="cpu", weights_only=True)
        field, teacher = load_field(regime, device), local_teacher(regime, device)
        for role in MANIFESTS:
            for row in manifest(role).itertuples(index=False):
                with h5py.File(row.feature_path) as file:
                    check_h5(file, row.slide_id)
                    computed = slide_selections(file, field, teacher, stats)
                original = saved[row.slide_id]
                for key in ("n", "low_tiles"):
                    assert computed[key] == original[key]
                for key, record in computed.items():
                    if key in ("n", "low_tiles"):
                        continue
                    reference = original[key]
                    np.testing.assert_array_equal(record["indices"].numpy(), reference["indices"].numpy())
                    assert record["reads"] == reference["reads"] and record["rounds"] == reference["rounds"]
                    assert record["top3"] == reference["top3"]
                    ntraces += 1
        inputs = {}
        pairs = TRIALS if regime == "weak" else (("clam", "static"), ("clam", "refreshed"))
        for arch, policy in pairs:
            for seed in SEEDS:
                folder = (OUTPUT / f"{arch}_{policy}_s{seed}" if regime == "weak" else
                          EXTERNAL / f"mask7_clam_{policy}_s{seed}")
                complete = json.loads((folder / "complete.json").read_text())
                if regime == "weak" and complete["sources"] != provenance():
                    raise ValueError("Frozen development training source changed")
                model = model_for(arch).to(device)
                model.load_state_dict(torch.load(folder / "final.pt", map_location=device, weights_only=True)["model"])
                frame = pd.read_csv(folder / "development.csv")
                if "view" not in frame:
                    frame["view"] = policy
                for (role, view), group in frame.groupby(["role", "view"]):
                    if (role, view) not in inputs:
                        inputs[role, view] = views(manifest(role), view, saved, stats)
                    replay = evaluate(model, arch, inputs[role, view], device).set_index("slide_id").loc[group.slide_id]
                    diff = float(np.max(np.abs(replay.logit.to_numpy() - group.logit.to_numpy())))
                    maxdiff = max(maxdiff, diff)
                    assert diff == 0
                    np.testing.assert_array_equal(replay.high_tiles.to_numpy(), group.high_tiles.to_numpy())
                    nscores += len(group)
        del inputs
    files = list((ROOT / "data/features/camelyon16").glob("test_*.h5"))
    if files:
        raise ValueError("Official CAMELYON16 HDF5 files appeared")
    timing = pd.read_csv(OUTPUT / "raw_timing/paired.csv")
    assert len(timing) == 12 and np.all(timing.raw_cache_selection_overlap == 1)
    raw_diff = float(np.max(np.abs(timing.raw_logit - timing.cached_logit)))
    atomic_json(OUTPUT / "verification.json", {"unique_selection_traces": ntraces,
                "development_head_logits_replayed": nscores, "max_absolute_logit_error": maxdiff,
                "raw_classifier_runs": len(timing), "raw_to_cache_max_logit_error": raw_diff,
                "cam16_official_hdf5_count": len(files)})


@torch.inference_mode()
def external(device):
    device = setup(42, device)
    lock = freeze()
    fields = {r: load_field(r, device) for r in REGIMES}
    teachers = {r: local_teacher(r, device) for r in REGIMES}
    heads = {}
    for key, source in head_sources().items():
        model = model_for(key[2]).to(device).eval()
        model.load_state_dict(torch.load(source / "final.pt", map_location=device, weights_only=True)["model"])
        heads[key] = model
    frame = pd.read_csv(EXTERNAL / "cohort.csv", usecols=["slide_id", "image_path", "feature_path"])
    stats = statistics(device)
    n_scores, n_point_sets = 0, 0
    for row in frame.itertuples(index=False):
        saved = json.loads((EXTERNAL / "blind_predictions" / (row.slide_id + ".json")).read_text())
        assert saved.pop("slide_id") == row.slide_id and saved.pop("lock") == lock
        with h5py.File(row.feature_path) as file:
            replay = predict(file, fields, teachers, heads, stats, device)
        if replay != saved:
            raise ValueError("External frozen acquisition, points or logits do not replay exactly")
        n_scores += len(replay["readouts"])
        n_point_sets += len(replay["points"])
    dense_hash = json.loads((SEG / "blind_hashes.json").read_text())
    assert set(dense_hash) == set(frame.slide_id)
    assert all(sha256_file(SEG / "blind" / (sid + ".npy")) == checksum for sid, checksum in dense_hash.items())
    row = min(frame.itertuples(index=False), key=lambda r: hashlib.sha256(("dense-replay:" + r.slide_id).encode()).digest())
    encoder = load_ctranspath(ROOT / "weights/ctranspath/ctranspath.pth", device=device)
    decoder = ObservedROIDecoder(width=32).to(device).eval()
    decoder.load_state_dict(torch.load(SEG / "model.pt", map_location=device, weights_only=True)["model"])
    with tempfile.TemporaryDirectory(dir=SEG) as temp:
        output = Path(temp) / "replay.npy"
        dense_slide(row, encoder, decoder, device, output)
        assert sha256_file(output) == dense_hash[row.slide_id]
    atomic_json(EXTERNAL / "verification.json", {"externally_replayed_slide_scores": n_scores,
                "externally_replayed_detection_and_acquisition_sets": n_point_sets,
                "external_slides": len(frame), "exact_dense_hashes": len(dense_hash),
                "raw_dense_complete_slide_replay": row.slide_id, "exact_replay": True})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "external"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    (development if args.stage == "development" else external)(args.device)
