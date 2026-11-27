"""Train a full-tissue field on fit slides and replay budgeted observation on development."""

import argparse
import json
import time

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from pmf.encoder import sha256_file
from pmf.evidence_decoder import bernoulli_kl
from pmf.whole_grid_field import WholeGridField, child_slots, observe
from .anchored_readout import setup
from .train import atomic_json
from .whole_grid_data import (MANIFESTS, OUTPUT, PLAN, REGIMES, check_h5, fit_mask_teacher, local_teacher,
                              manifest, normalize, prepare, selected_features, statistics)


@torch.no_grad()
def fit_slides(regime, device):
    slides = []
    stats = statistics(device)
    teacher = local_teacher(regime, device)
    for row in manifest("fit").itertuples(index=False):
        with h5py.File(row.feature_path) as h:
            check_h5(h, row.slide_id)
            low = normalize(h["low_features"][:], "low", stats)
            high = normalize(h["high_features"][:], "high", stats)
            parent = h["parent_indices"][:]
            slot = child_slots(h["high_grid_rc"][:])
        lookup = np.full((len(low), 16), -1, dtype=np.int64)
        lookup[parent, slot] = np.arange(len(high))
        present = np.flatnonzero(np.any(lookup >= 0, axis=1))
        target = teacher(high).clamp(-18, 18)
        tail = np.full(len(low), -np.inf, dtype=np.float32)
        np.maximum.at(tail, parent, target.cpu().numpy())
        hard = present[np.argsort(-tail[present], kind="stable")[:max(1, len(present) // 10)]]
        slides.append((low, high, target, lookup, present, hard, torch.tensor(tail, device=device)))
    return slides


def train(regime, device):
    path = OUTPUT / (regime + "_field.pt")
    if path.exists():
        raise FileExistsError(path)
    device = setup(42, device)
    slides = fit_slides(regime, device)
    field = WholeGridField().to(device)
    optimizer = torch.optim.AdamW(field.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    history = []
    start = time.perf_counter()
    for epoch in range(24):
        losses = []
        optimizer.zero_grad(set_to_none=True)
        for step, i in enumerate(rng.permutation(len(slides)), start=1):
            low, high, target, lookup, present, hard, tail_target = slides[i]
            focus = rng.choice(hard, size=min(48, len(hard)), replace=False)
            available = np.setdiff1d(present, focus)
            random = rng.choice(available, size=min(96 - len(focus), len(available)), replace=False)
            chosen = np.concatenate((focus, random))
            parent, slot = np.nonzero(lookup[chosen] >= 0)
            real = torch.as_tensor(lookup[chosen][parent, slot], device=device)
            pi = torch.as_tensor(parent, device=device)
            si = torch.as_tensor(slot, device=device)
            ci = torch.as_tensor(chosen, device=device)
            prior, tail, prediction = field(low[ci], pi, si, morphology=True)
            density = rng.choice([.025, .05, .10, .20])
            revealed = torch.as_tensor(rng.random(len(real)) < density, device=device)
            actual = target[real]
            hidden = ~revealed
            if not hidden.any():
                raise ValueError("No masked training targets")
            indices = revealed.nonzero().flatten()
            updated = field.updated_scores(prior, pi, si, indices, actual[indices], len(ci))
            morph_loss = F.smooth_l1_loss(prediction[hidden], high[real[hidden]].float())
            loss = (.3 * morph_loss + bernoulli_kl(prior[hidden], actual[hidden]).mean()
                    + .5 * bernoulli_kl(updated[hidden], actual[hidden]).mean()
                    + .5 * bernoulli_kl(tail, tail_target[ci]).mean())
            if not torch.isfinite(loss):
                raise ValueError("Non-finite field loss")
            (loss / 4).backward()
            if step % 4 == 0:
                torch.nn.utils.clip_grad_norm_(field.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(loss.detach())
        history.append(float(torch.stack(losses).mean()))
        print(f"{regime} epoch {epoch + 1}/24 loss {history[-1]:.5f}", flush=True)
    torch.save({"model": field.state_dict(), "regime": regime, "protocol_sha256": sha256_file(PLAN)}, path)
    atomic_json(OUTPUT / (regime + "_training.json"), {"epochs": 24, "steps": 24 * len(slides) // 4,
                "seconds": time.perf_counter() - start, "loss": history, "field_sha256": sha256_file(path),
                "fitted_slides": len(slides), "source_fit_high_tiles": sum(len(s[1]) for s in slides),
                "update_gate": float(field.update_logit.detach().sigmoid())})


def load_field(regime, device):
    path = OUTPUT / (regime + "_field.pt")
    metadata = json.loads((OUTPUT / (regime + "_training.json")).read_text())
    if metadata["field_sha256"] != sha256_file(path):
        raise ValueError("Frozen field differs from training output")
    state = torch.load(path, map_location=device, weights_only=True)
    if state["protocol_sha256"] != sha256_file(PLAN) or state["regime"] != regime:
        raise ValueError("Incompatible frozen field")
    field = WholeGridField().to(device)
    field.load_state_dict(state["model"])
    return field.eval()


@torch.inference_mode()
def slide_selections(h, field, teacher, stats, budgets=(10, 20)):
    low = normalize(h["low_features"][:], "low", stats)
    parents = torch.as_tensor(h["parent_indices"][:], device=low.device)
    grid = h["high_grid_rc"][:]
    result = {"n": len(grid), "low_tiles": len(low)}
    for budget in budgets:
        for policy in ("coverage", "static", "refreshed"):
            read = []

            def reveal(indices):
                read.append(indices.copy())
                real = normalize(selected_features(h, indices), "high", stats)
                return teacher(real).clamp(-18, 18)

            indices, evidence, rounds = observe(field, low, parents, grid, reveal, budget, policy)
            np.testing.assert_array_equal(np.concatenate(read), indices)
            result[f"{policy}_{budget}"] = {"indices": torch.from_numpy(indices.copy()),
                "top3": float(evidence.topk(min(3, len(evidence))).values.mean()),
                "reads": len(indices), "rounds": rounds}
    return result


@torch.inference_mode()
def select_all(regime, device):
    destination = OUTPUT / (regime + "_selections.pt")
    if destination.exists():
        raise FileExistsError(destination)
    device = setup(42, device)
    field, teacher, stats = load_field(regime, device), local_teacher(regime, device), statistics(device)
    selections = {}
    for role in MANIFESTS:
        for row in manifest(role).itertuples(index=False):
            with h5py.File(row.feature_path) as h:
                check_h5(h, row.slide_id)
                selections[row.slide_id] = slide_selections(h, field, teacher, stats)
        print(f"{regime} stored {role} selections in memory", flush=True)
    torch.save(selections, destination)
    atomic_json(OUTPUT / (regime + "_selections.json"), {"sha256": sha256_file(destination),
                "slides": len(selections), "policies": ["coverage", "static", "refreshed"],
                "budgets_percent": [10, 20], "masks_or_labels_accessed_in_selection": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "select"))
    parser.add_argument("--regime", choices=REGIMES, default="weak")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
        if not (OUTPUT / "mask7_teacher.pt").exists():
            fit_mask_teacher()
    elif args.stage == "train":
        train(args.regime, args.device)
    else:
        select_all(args.regime, args.device)


if __name__ == "__main__":
    main()
