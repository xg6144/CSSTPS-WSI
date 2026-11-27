"""Audited observation bundles and frozen completion caches for classification."""

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from pmf.prediction import build_predictor
from .features import FeatureSlides
from .mechanism import OBSERVATION_SEED, OUTPUT as MECHANISM, QUERIES, ROOT, SPLITS, prepare
from .mechanism_data import make_prediction_batch, select
from .refinement import OUTPUT as REFINEMENT, statistics, tensor_hash
from .refinement_models import ARMS as REFINEMENT_ARMS, build_model
from .train import atomic_json


OUTPUT = ROOT / "runs/experiments/classification_utility_v1"
PREDICTORS = ("old_pmf",) + REFINEMENT_ARMS
ARMS = ("observed_only", "oracle_query") + PREDICTORS
PROTOCOLS = ("scattered", "parent_blocked")


def source_directory(protocol, arm, seed):
    return (MECHANISM / f"{protocol}_pmf_s{seed}" if arm == "old_pmf"
            else REFINEMENT / f"{protocol}_{arm}_s{seed}")


def source_metadata(protocol, arm, seed):
    folder = source_directory(protocol, arm, seed)
    spec = json.loads((folder / "experiment.json").read_text())
    result = json.loads((folder / "results.json").read_text())
    assert result["status"] == "complete" and spec["manifest_sha256"] == prepare()["manifest_sha256"]
    assert spec["protocol"] == protocol and spec["seed"] == seed
    assert spec["official_test_used"] is False and spec["pixel_masks_used"] is False
    return {"checkpoint": str(folder / "final.pt"), "checkpoint_sha256": sha256_file(folder / "final.pt"),
            "experiment_sha256": sha256_file(folder / "experiment.json"),
            "source_training_seconds": result["training_seconds"] + result.get("inherited_training_seconds", 0.),
            "source_optimizer_steps": result["optimizer_steps"] + result.get("inherited_optimizer_steps", 0)}


def load_predictor(protocol, arm, seed):
    metadata = source_metadata(protocol, arm, seed)
    checkpoint = torch.load(metadata["checkpoint"], map_location="cpu", weights_only=True)
    spec = json.loads((Path(metadata["checkpoint"]).parent / "experiment.json").read_text())
    assert checkpoint["specification"] == spec
    stats = statistics()
    for name, value in stats.items():
        torch.testing.assert_close(checkpoint["statistics"][name], value, rtol=0, atol=0)
    model = build_predictor("pmf") if arm == "old_pmf" else build_model(arm, protocol, seed, stats)[0]
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.requires_grad_(False).eval(), metadata


def prepare_shared():
    shared = OUTPUT / "shared"
    if shared.exists():
        raise ValueError("Shared utility bundles already exist; inspect before retrying")
    shared.mkdir(parents=True)
    started = time.perf_counter()
    stats = statistics()
    index = {"protocols": {p: {"fit": [], "holdout": []} for p in PROTOCOLS},
             "manifest_sha256": prepare()["manifest_sha256"],
             "statistics_sha256": sha256_file(SPLITS / "feature_statistics.npz"),
             "fixed_training_view": "mechanism_fit, observation epoch0",
             "fixed_evaluation_view": "mechanism_holdout, observation epoch0",
             "budget": .2, "queries": QUERIES, "official_test_used": False, "pixel_masks_used": False}
    for role in ("fit", "holdout"):
        slides = FeatureSlides(SPLITS / (role + ".csv"))
        lesion = slides.frame.set_index("slide_id").lesion_class.to_dict()
        for protocol in PROTOCOLS:
            folder = shared / protocol / role
            folder.mkdir(parents=True)
            for slide in slides.slides:
                phase = "mechanism_fit" if role == "fit" else "mechanism_holdout"
                chosen = select(slide, protocol, OBSERVATION_SEED, 0, phase, target_count=QUERIES)
                batch, teacher, _, audit = make_prediction_batch(slide, chosen, stats, "cpu")
                # Teacher features stay outside the forward batch. Only the explicitly
                # labelled oracle control may use them as classifier inputs.
                payload = {"batch": batch, "oracle_query": teacher.detach(),
                           "query_indices": torch.from_numpy(chosen[1].copy())}
                path = folder / (slide["slide_id"] + ".pt")
                torch.save(payload, path)
                index["protocols"][protocol][role].append({
                    "slide_id": slide["slide_id"], "label": int(slide["label"]),
                    "lesion_class": lesion[slide["slide_id"]], "bundle": str(path),
                    "bundle_sha256": sha256_file(path), "audit": audit,
                    "actual_high_tiles_oracle": audit["observed_count"] + audit["query_count"],
                    "encoder_sha256": slide["encoder_sha256"]})
            print(json.dumps({"phase": "prepared_shared", "protocol": protocol, "role": role,
                              "slides": len(slides)}), flush=True)
    index["preparation_seconds"] = time.perf_counter() - started
    atomic_json(shared / "index.json", index)
    return index


def shared_index():
    index = json.loads((OUTPUT / "shared/index.json").read_text())
    assert index["manifest_sha256"] == prepare()["manifest_sha256"]
    assert index["statistics_sha256"] == sha256_file(SPLITS / "feature_statistics.npz")
    return index


def cache_directory(protocol, arm, seed):
    return OUTPUT / "predictor_cache" / f"{protocol}_{arm}_s{seed}"


@torch.no_grad()
def cache_predictor(args):
    torch.set_num_threads(args.threads)
    output = cache_directory(args.protocol, args.arm, args.seed)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "results.json").exists() or (output / "experiment.json").exists():
        raise ValueError("Existing utility predictor cache")
    index = shared_index()
    model, source = load_predictor(args.protocol, args.arm, args.seed)
    before = tensor_hash(model)
    spec = {"protocol": args.protocol, "arm": args.arm, "seed": args.seed, "source": source,
            "shared_index_sha256": sha256_file(OUTPUT / "shared/index.json"),
            "predictor_initial_sha256": before, "predictor_trainable_parameters": 0,
            "classification_labels_used_for_prediction": False, "official_test_used": False,
            "pixel_masks_used": False, "cache_dtype": "float16; predictor forward BF16 and FP32 output"}
    atomic_json(output / "experiment.json", spec)
    predictions, errors, quantization, replays = {}, [], [], []
    started = time.perf_counter()
    for role in ("fit", "holdout"):
        for number, row in enumerate(index["protocols"][args.protocol][role]):
            assert sha256_file(row["bundle"]) == row["bundle_sha256"]
            data = torch.load(row["bundle"], map_location="cpu", weights_only=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                predicted = model(data["batch"]).float()
            assert torch.isfinite(predicted).all() and not predicted.requires_grad
            saved = predicted[0].half().contiguous()
            predictions[row["slide_id"]] = saved
            quantization.append(float((predicted[0] - saved.float()).abs().max()))
            if role == "holdout":
                mse = (predicted - data["oracle_query"]).square().mean(-1)[0].numpy()
                with np.load(source_directory(args.protocol, args.arm, args.seed) / "query_errors" / (row["slide_id"] + ".npz")) as previous:
                    np.testing.assert_array_equal(data["query_indices"].numpy(), previous["query_indices"])
                    np.testing.assert_allclose(mse, previous["mse"], atol=2e-6, rtol=2e-5)
                    replays.append(float(np.max(np.abs(mse - previous["mse"]))))
                errors.append(float(mse.mean()))
            if (number + 1) % 20 == 0:
                atomic_json(output / "state.json", {"phase": "caching", "status": "running", "role": role,
                                                     "slides_in_role": number + 1})
    after = tensor_hash(model)
    assert before == after and all(p.grad is None for p in model.parameters())
    torch.save({"predictions": predictions, "specification": spec}, output / "predictions.pt")
    result = {"status": "complete", "slides": len(predictions), "seconds": time.perf_counter() - started,
              "cache_sha256": sha256_file(output / "predictions.pt"), "source": source,
              "predictor_unchanged": True, "source_holdout_replays": len(replays),
              "max_replay_query_mse_error": max(replays), "max_cache_fp16_absolute_error": max(quantization),
              "holdout_unquantized_feature_mse": float(np.mean(errors)), "official_test_used": False,
              "pixel_masks_used": False}
    atomic_json(output / "results.json", result)
    atomic_json(output / "state.json", result)
    print(json.dumps(result), flush=True)


def classifier_inputs(bundle, arm, predicted=None):
    low, observed = bundle["batch"]["low"], bundle["batch"]["observed"]
    if arm == "observed_only":
        queries = None
    elif arm == "oracle_query":
        queries = bundle["oracle_query"]
    else:
        if predicted is None:
            raise ValueError("Completion features are required")
        queries = predicted[None]
    return low, observed, queries


def load_classifier_rows(protocol, arm, seed, role):
    index = shared_index()
    predictions, cache_meta = None, None
    if arm in PREDICTORS:
        folder = cache_directory(protocol, arm, seed)
        cache_meta = json.loads((folder / "results.json").read_text())
        assert cache_meta["status"] == "complete" and cache_meta["predictor_unchanged"] is True
        assert sha256_file(folder / "predictions.pt") == cache_meta["cache_sha256"]
        payload = torch.load(folder / "predictions.pt", map_location="cpu", weights_only=True)
        assert payload["specification"]["shared_index_sha256"] == sha256_file(OUTPUT / "shared/index.json")
        predictions = payload["predictions"]
    rows = []
    for row in index["protocols"][protocol][role]:
        bundle = torch.load(row["bundle"], map_location="cpu", weights_only=True)
        low, observed, queries = classifier_inputs(bundle, arm, None if predictions is None else predictions[row["slide_id"]])
        # The classification reader materializes only its chosen inputs, in the same
        # FP16 storage precision for actual and completed features.
        rows.append({**row, "inputs": (low.half(), observed.half(), None if queries is None else queries.half())})
    return rows, cache_meta
