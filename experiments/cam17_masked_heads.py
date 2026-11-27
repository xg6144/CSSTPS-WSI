"""Fit fixed-horizon CLAM readouts on CAMELYON16 mask-assisted field selections."""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from .anchored_readout import setup
from .cam17_cohort import EXTERNAL
from .train import atomic_json
from .whole_grid_data import OUTPUT, SEEDS, manifest, statistics
from .whole_grid_heads import evaluate, forward, model_for, views


def run(seed, device):
    device = setup(seed, device)
    path = OUTPUT / "mask7_selections.pt"
    if sha256_file(path) != json.loads((OUTPUT / "mask7_selections.json").read_text())["sha256"]:
        raise ValueError("Masked selection cache changed")
    selections = torch.load(path, weights_only=True, map_location="cpu")
    stats = statistics(device)
    for policy in ("static", "refreshed"):
        out = EXTERNAL / f"mask7_clam_{policy}_s{seed}"
        out.mkdir(exist_ok=True)
        if (out / "complete.json").exists():
            saved = json.loads((out / "complete.json").read_text())
            if saved["sha256"] != sha256_file(out / "final.pt"):
                raise ValueError("Masked CLAM checkpoint changed")
            continue
        # Reset before constructing every head to reproduce the paired CLAM initialization.
        setup(seed, str(device))
        model = model_for("clam").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
        fit = views(manifest("fit"), policy, selections, stats)
        steps = 0
        for epoch in range(30):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = 1e-4 * (.1 + .9 * (1 + math.cos(math.pi * epoch / 29)) / 2)
            for position, i in enumerate(np.random.default_rng(seed + epoch).permutation(len(fit)), start=1):
                _, low, high, label = fit[i]
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    _, loss = forward(model, "clam", low, high, label)
                (loss / 4).backward()
                if position % 4 == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
        if steps != 1290:
            raise ValueError("Incomplete masked CLAM fit")
        torch.save({"model": model.state_dict(), "arch": "clam", "seed": seed, "policy": policy}, out / "final.part")
        os.replace(out / "final.part", out / "final.pt")
        results = [evaluate(model, "clam", views(manifest(role), policy, selections, stats), device).assign(role=role)
                   for role in ("dev44", "dev54")]
        pd.concat(results).to_csv(out / "development.csv", index=False)
        atomic_json(out / "complete.json", {"sha256": sha256_file(out / "final.pt"),
                    "seed": seed, "policy": policy, "epochs": 30, "steps": steps,
                    "external_data_seen": False, "mask7_selection_sha256": sha256_file(path)})
        print(f"Frozen {policy}/{seed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.seed, args.device)
