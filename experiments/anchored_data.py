"""Fit-only moments and frozen observation references for readout ablations."""

import json

import numpy as np
import torch

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from .mechanism import ROOT
from .train import atomic_json
from .utility import HEAD
from .utility_data import OUTPUT as SOURCE, load_classifier_rows, shared_index


OUTPUT = ROOT / "runs/experiments/anchored_readout_v1"
PREDICTOR_SEED = 42
REFERENCE_SEED = 42
HEAD_SEEDS = (42, 123, 2026, 314, 2718)
ARMS = ("observed_adapter", "mean_query", "local_residual", "global_residual", "global_raw")


def source_arm(arm):
    return {"observed_adapter": "observed_only", "mean_query": "observed_only",
            "global_raw": "global_residual"}.get(arm, arm)


def load_rows(protocol, arm, role):
    rows, meta = load_classifier_rows(protocol, source_arm(arm), PREDICTOR_SEED, role)
    reference = torch.load(OUTPUT / "references" / (protocol + ".pt"), weights_only=True, map_location="cpu")
    for row in rows:
        low, observed, queries = row.pop("inputs")
        if arm == "observed_adapter":
            tokens = observed
        elif arm == "mean_query":
            tokens = torch.zeros(1, row["audit"]["query_count"], 768, dtype=torch.float16)
        else:
            tokens = queries
        item = reference["slides"][row["slide_id"]]
        row["inputs"] = (tokens, item["context"], item["logit"])
    return rows, meta


def moments(rows):
    """Equal-slide weighted moments, without labels or unobserved true features."""
    means, seconds = [], []
    for row in rows:
        value = row["inputs"][0][0].double()
        means.append(value.mean(0))
        seconds.append(value.square().mean(0))
    mean = torch.stack(means).mean(0)
    scale = (torch.stack(seconds).mean(0) - mean.square()).clamp_min(0).sqrt().clamp_min(.05)
    return mean.float(), scale.float()


@torch.no_grad()
def prepare_references(protocols):
    destination = OUTPUT / "references"
    destination.mkdir(parents=True)
    metadata, replay_count = {}, 0
    for protocol in protocols:
        source = SOURCE / f"{protocol}_observed_only_s{REFERENCE_SEED}" / "final.pt"
        model = UtilityAttentionClassifier(**HEAD).eval().requires_grad_(False)
        model.load_state_dict(torch.load(source, weights_only=True, map_location="cpu")["model"])
        slides = {}
        for role in ("fit", "holdout"):
            rows, _ = load_classifier_rows(protocol, "observed_only", REFERENCE_SEED, role)
            for row in rows:
                low, observed, _ = row["inputs"]
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    hidden = torch.cat((model.low_projection(low.float()) + model.source.weight[0],
                                        model.high_projection(observed.float()) + model.source.weight[1]), 1)
                    score = model.attention_score(model.attention_tanh(hidden).tanh()
                                                  * model.attention_sigmoid(hidden).sigmoid()).float()
                    context = (score.softmax(1) * hidden.float()).sum(1)
                    logit = model.classifier(context).float()
                    torch.testing.assert_close(logit.squeeze(-1), model(low, observed).float(), rtol=0, atol=0)
                slides[row["slide_id"]] = {"context": context, "logit": logit.squeeze(-1), "role": role}
                replay_count += 1
        target = destination / (protocol + ".pt")
        torch.save({"slides": slides, "source_checkpoint_sha256": sha256_file(source)}, target)
        metadata[protocol] = {"source_checkpoint": str(source), "source_checkpoint_sha256": sha256_file(source),
                              "reference_sha256": sha256_file(target), "slides": len(slides)}
    atomic_json(destination / "index.json", {"protocols": metadata, "exact_forward_replays": replay_count,
        "shared_index_sha256": sha256_file(SOURCE / "shared/index.json"), "official_test_used": False})


def reference_predictions(protocol, role):
    data = torch.load(OUTPUT / "references" / (protocol + ".pt"), weights_only=True, map_location="cpu")
    rows = []
    for row in shared_index()["protocols"][protocol][role]:
        logit = float(data["slides"][row["slide_id"]]["logit"].item())
        rows.append({"slide_id": row["slide_id"], "label": row["label"], "lesion_class": row["lesion_class"],
                     "logit": logit, "probability": float(1 / (1 + np.exp(-logit)))})
    return rows
