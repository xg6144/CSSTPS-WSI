"""Matched morphology-loss ablation and a direct seven-mask coarse-to-fine selector."""

import argparse
import json
from pathlib import Path
import time

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.evidence_decoder import bernoulli_kl
from pmf.lesion_evaluation import peak_indices
from pmf.whole_grid_field import WholeGridField, observe
from .anchored_readout import setup
from .cam17_cohort import EXTERNAL
from .train import atomic_json
from .whole_grid_data import LABELS, OUTPUT, local_teacher, manifest, normalize, selected_features, statistics
from .whole_grid_field import fit_slides


DIR = EXTERNAL / "controls"


def coarse_model():
    annotated = set(json.loads((OUTPUT / "design.json").read_text())["mask7"])
    stats, rng = statistics("cpu"), np.random.default_rng(42)
    x, y = [], []
    for row in manifest("fit").itertuples(index=False):
        if row.binary_label and row.slide_id not in annotated:
            continue
        with h5py.File(row.feature_path) as h:
            low = normalize(h["low_features"][:], "low", stats).float().numpy()
            parent = h["parent_indices"][:]
        if row.binary_label:
            with np.load(LABELS / (row.slide_id + ".npz")) as truth:
                positive = np.unique(parent[truth["tumor_fraction"] >= .1])
                any_nonnegative = np.unique(parent[truth["diagnostic_label"] != 0])
                negative = np.setdiff1d(np.unique(parent), any_nonnegative)
        else:
            negative, positive = np.unique(parent), np.empty(0, dtype=int)
        for label, group, limit in ((0, negative, 96), (1, positive, 512)):
            ids = rng.choice(group, size=min(limit, len(group)), replace=False)
            if len(ids):
                x.append(low[ids])
                y.append(np.full(len(ids), label))
    model = LogisticRegression(C=.01, class_weight="balanced", max_iter=500).fit(np.concatenate(x), np.concatenate(y))
    if max(model.n_iter_) >= 500:
        raise ValueError("Coarse comparator failed to converge")
    torch.save({"weight": torch.from_numpy(model.coef_.astype(np.float32)),
                "bias": torch.from_numpy(model.intercept_.astype(np.float32))}, DIR / "coarse.pt")


def train(weight, device):
    device = setup(42, device)
    slides = fit_slides("mask7", device)
    model = WholeGridField().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    rng = np.random.default_rng(42)
    for epoch in range(24):
        optimizer.zero_grad(set_to_none=True)
        for step, i in enumerate(rng.permutation(len(slides)), 1):
            low, high, target, lookup, present, hard, peak = slides[i]
            focus = rng.choice(hard, size=min(48, len(hard)), replace=False)
            avail = np.setdiff1d(present, focus)
            chosen = np.r_[focus, rng.choice(avail, size=min(96 - len(focus), len(avail)), replace=False)]
            parent, slot = np.nonzero(lookup[chosen] >= 0)
            ids, pi, si, ci = [torch.as_tensor(v, device=device) for v in
                              (lookup[chosen][parent, slot], parent, slot, chosen)]
            prior, tail, morph = model(low[ci], pi, si, morphology=True)
            density = rng.choice([.025, .05, .1, .2])
            seen = torch.as_tensor(rng.random(len(ids)) < density, device=device)
            actual, hidden = target[ids], ~seen
            observed = seen.nonzero().flatten()
            corrected = model.updated_scores(prior, pi, si, observed, actual[observed], len(ci))
            loss = (weight * F.smooth_l1_loss(morph[hidden], high[ids[hidden]].float())
                    + bernoulli_kl(prior[hidden], actual[hidden]).mean()
                    + .5 * bernoulli_kl(corrected[hidden], actual[hidden]).mean()
                    + .5 * bernoulli_kl(tail, peak[ci]).mean())
            (loss / 4).backward()
            if step % 4 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
    if weight:
        original = torch.load(OUTPUT / "mask7_field.pt", weights_only=True, map_location=device)["model"]
        errors = {k: float((v - original[k]).abs().max()) for k, v in model.state_dict().items()}
        if max(errors.values()) != 0:
            raise ValueError(f"Matched field training replay differs: {max(errors.values())}")
        atomic_json(DIR / "positive_weight_replay.json", {"tensors": len(errors), "max_absolute_error": 0.})
    else:
        torch.save(model.state_dict(), DIR / "no_morphology.pt")


class CoarseScore(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.register_buffer("weight", state["weight"])
        self.register_buffer("bias", state["bias"])

    def forward(self, low, parents, slots):
        score = F.linear(low.float(), self.weight, self.bias).flatten()
        return score[parents], score, None


@torch.inference_mode()
def blind(device):
    device = setup(42, device)
    if json.loads((DIR / "positive_weight_replay.json").read_text())["max_absolute_error"] != 0:
        raise ValueError("Ablation reference failed")
    files = [DIR / "no_morphology.pt", DIR / "coarse.pt", EXTERNAL / "controls_protocol.json",
             EXTERNAL / "model_lock.json", Path(__file__), Path(__file__).with_name("field_control_scores.py")]
    lock = {str(p): sha256_file(p) for p in files}
    if (DIR / "lock.json").exists() and json.loads((DIR / "lock.json").read_text()) != lock:
        raise ValueError("Secondary controls changed")
    atomic_json(DIR / "lock.json", lock)
    model = WholeGridField().to(device).eval()
    model.load_state_dict(torch.load(DIR / "no_morphology.pt", weights_only=True, map_location=device))
    coarse = CoarseScore(torch.load(DIR / "coarse.pt", weights_only=True, map_location=device)).eval()
    stats, teacher = statistics(device), local_teacher("mask7", device)
    frame = pd.read_csv(EXTERNAL / "cohort.csv", usecols=["slide_id", "feature_path"])
    pending = list(frame.itertuples(index=False))
    folder = DIR / "blind"
    folder.mkdir(exist_ok=True)
    while pending:
        ready = [row for row in pending if Path(row.feature_path).exists()]
        for row in ready:
            out = folder / (row.slide_id + ".json")
            if not out.exists():
                predictions = {}
                with h5py.File(row.feature_path) as h:
                    low = normalize(h["low_features"][:], "low", stats)
                    parent = torch.tensor(h["parent_indices"][:], device=device)
                    grid = h["high_grid_rc"][:]
                    for name, selector, policy in (("coarse", coarse, "static"), ("no_morphology", model, "refreshed")):
                        raw = []

                        def reveal(ids):
                            logits = teacher(normalize(selected_features(h, ids), "high", stats))
                            raw.append(logits)
                            return logits.clamp(-18, 18)

                        ids, clipped, _ = observe(selector, low, parent, grid, reveal, 10, policy)
                        logits = torch.cat(raw).cpu().numpy()
                        choice = peak_indices(grid, ids, logits)
                        predictions[name] = {"acquired": ids.tolist(), "ids": ids[choice].tolist(),
                            "scores": logits[choice].tolist(), "top3": float(clipped.topk(3).values.mean())}
                atomic_json(out, {"predictions": predictions, "lock": sha256_file(DIR / "lock.json")})
            pending.remove(row)
        if pending and not ready:
            time.sleep(5)
    atomic_json(DIR / "blind_hashes.json", {p.stem: sha256_file(p) for p in sorted(folder.glob("*.json"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "replay", "blind"))
    parser.add_argument("--device", default="cuda:2")
    args = parser.parse_args()
    DIR.mkdir(exist_ok=True)
    if args.stage == "fit":
        with threadpool_limits(limits=2):
            coarse_model()
        train(0., args.device)
    elif args.stage == "replay":
        train(.3, args.device)
    else:
        blind(args.device)
