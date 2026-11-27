"""Matched slide readouts for whole-grid PMF, spatial sampling and full-scan controls."""

import argparse
import json
import math
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.encoder import sha256_file
from pmf.utility import UtilityAttentionClassifier
from vendor.clam_sb.model_clam import CLAM_SB
from .anchored_readout import setup
from .refinement import tensor_hash
from .train import atomic_json
from .whole_grid_data import (CLAM_SOURCE, MANIFESTS, OUTPUT, PLAN, ROOT, SEEDS, check_h5, manifest,
                              normalize, selected_features, statistics)


TRIALS = (("clam", "coverage"), ("clam", "static"), ("clam", "refreshed"), ("abmil", "coverage"),
          ("abmil", "refreshed"), ("clam", "full"), ("abmil", "full"))


def model_for(architecture):
    if architecture == "clam":
        return CLAM_SB(gate=True, size_arg="small", dropout=.25, k_sample=8, n_classes=2, embed_dim=768)
    if architecture == "abmil":
        return UtilityAttentionClassifier()
    raise ValueError("Unknown slide readout")


def forward(model, architecture, low, high, label=None):
    if architecture == "abmil":
        logit = model(low[None], high[None]).float()
        loss = F.binary_cross_entropy_with_logits(logit, label.float()) if label is not None else None
        return logit, loss
    bag = torch.cat((low, high)).float()
    logits, _, _, _, detail = model(bag, label=label, instance_eval=label is not None)
    logits = logits.float()
    loss = None
    if label is not None:
        loss = .7 * F.cross_entropy(logits, label) + .3 * detail["instance_loss"]
    return logits[:, 1] - logits[:, 0], loss


def views(frame, policy, selections, stats):
    result = []
    device = stats["low_mean"].device
    for row in frame.itertuples(index=False):
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            if policy == "full":
                features = h["high_features"][:]
            else:
                indices = selections[row.slide_id][policy + "_10"]["indices"].numpy()
                features = selected_features(h, indices)
            result.append((row.slide_id, normalize(h["low_features"][:], "low", stats),
                           normalize(features, "high", stats), torch.tensor([row.binary_label], device=device)))
    return result


@torch.inference_mode()
def evaluate(model, architecture, inputs, device):
    model.eval()
    result = []
    for sid, low, high, _ in inputs:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logit, _ = forward(model, architecture, low, high)
        result.append({"slide_id": sid, "logit": float(logit), "low_tiles": len(low), "high_tiles": len(high)})
    return pd.DataFrame(result)


def provenance():
    names = ("pmf/whole_grid_field.py", "experiments/whole_grid_data.py", "experiments/whole_grid_field.py",
             "experiments/whole_grid_heads.py", "pmf/utility.py", "pmf/evidence_decoder.py")
    paths = [ROOT / name for name in names] + [CLAM_SOURCE, PLAN, OUTPUT / "training_information_control.json",
            OUTPUT / "design.json", OUTPUT / "weak_selections.pt", OUTPUT / "weak_field.pt"]
    return {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}


def train_seed(seed, device):
    device = setup(seed, device)
    stats = statistics(device)
    sources = provenance()
    index = json.loads((OUTPUT / "weak_selections.json").read_text())
    if index["sha256"] != sha256_file(OUTPUT / "weak_selections.pt"):
        raise ValueError("Observation cache changed")
    selections = torch.load(OUTPUT / "weak_selections.pt", weights_only=True, map_location="cpu")
    frames = {role: manifest(role) for role in MANIFESTS}
    input_views = {}

    def get(role, policy):
        if (role, policy) not in input_views:
            input_views[role, policy] = views(frames[role], policy, selections, stats)
        return input_views[role, policy]

    for arch, policy in TRIALS:
        directory = OUTPUT / f"{arch}_{policy}_s{seed}"
        status = directory / "complete.json"
        if status.exists():
            previous = json.loads(status.read_text())
            if (previous["sources"] != sources or previous["checkpoint_sha256"] != sha256_file(directory / "final.pt")
                    or previous["predictions_sha256"] != sha256_file(directory / "development.csv")):
                raise ValueError("Finished head provenance mismatch")
            continue
        directory.mkdir(exist_ok=True)
        setup(seed, str(device))
        model = model_for(arch).to(device)
        initial = tensor_hash(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        fit = get("fit", policy)
        steps, history = 0, []
        start = time.perf_counter()
        for epoch in range(30):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), device=device)
            for group in optimizer.param_groups:
                group["lr"] = 1e-4 * (.1 + .9 * (1 + math.cos(math.pi * epoch / 29)) / 2)
            for step, i in enumerate(np.random.default_rng(seed + epoch).permutation(len(fit)), start=1):
                _, low, high, label = fit[i]
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    _, loss = forward(model, arch, low, high, label)
                (loss / 4).backward()
                loss_sum += loss.detach()
                if step % 4 == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
            history.append(float(loss_sum / len(fit)))
            if (epoch + 1) % 10 == 0:
                print(f"{arch}/{policy}/{seed}: epoch {epoch + 1}, loss {history[-1]:.4f}", flush=True)
        seconds = time.perf_counter() - start
        if steps != 1290 or not np.isfinite(history).all():
            raise ValueError("Incomplete head training")
        weights = {"model": model.state_dict(), "arch": arch, "policy": policy, "seed": seed,
                   "protocol_sha256": sha256_file(PLAN)}
        torch.save(weights, directory / "final.part")
        os.replace(directory / "final.part", directory / "final.pt")
        predictions = []
        for role in ("dev44", "dev54"):
            for view in (("full", "coverage", "refreshed") if policy == "full" else (policy,)):
                scores = evaluate(model, arch, get(role, view), device)
                predictions.append(scores.assign(role=role, view=view))
        pd.concat(predictions, ignore_index=True).to_csv(directory / "development.csv", index=False)
        atomic_json(status, {"seed": seed, "architecture": arch, "training_view": policy, "sources": sources,
                "epochs": 30, "optimizer_steps": steps, "initial_model_sha256": initial, "loss": history,
                "training_seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
                "checkpoint_sha256": sha256_file(directory / "final.pt"),
                "predictions_sha256": sha256_file(directory / "development.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    train_seed(args.seed, args.device)
