"""Select the annotation panels and fit the linear 5x rankers and the 5-mask 20x verifier."""

from argparse import ArgumentParser
from io import BytesIO
import json
import math

import h5py
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F

from pmf.lesion_evaluation import peak_indices
from pmf.selection import coverage_order
from .annotations import fit_reference
from .common import (
    check_h5, freeze, freeze_json, LABELS, manifest, normalize, ordered, selected_features, statistics,
    STUDY
)
from .probes import linear, logistic


def original_panel():
    """Seven mask-annotated positive fit slides, stratified by center and lesion class."""
    positive = manifest("fit")
    positive = positive[positive.binary_label.eq(1)]
    strata = positive.center.astype(str) + "_" + positive.lesion_class
    draw = StratifiedShuffleSplit(n_splits=1, test_size=7, random_state=20261119)
    _, chosen = next(draw.split(positive, strata))
    return sorted(positive.iloc[chosen].slide_id)


def panels():
    fit = manifest("fit").set_index("slide_id")
    original = original_panel()
    old = fit.loc[original]
    common = list(old[old.lesion_class == "micro"].index)
    additions = []
    for center in sorted(fit.center.unique()):
        macros = old[(old.center == center) & old.lesion_class.eq("macro")]
        common.append(ordered(macros.index, "focus-rank-keep:")[0])
        candidates = fit[fit.center.eq(center) & fit.lesion_class.eq("micro") & fit.exhaustive_annotation]
        additions.append(ordered(candidates.index.difference(original), "focus-rank-add:")[0])
    enriched = sorted(common + additions)
    if len(set(common)) != 5 or len(enriched) != 7 or sum(fit.loc[enriched].lesion_class == "micro") != 5:
        raise ValueError("Invalid annotation panel")
    value = dict(original=sorted(original), enriched=enriched, common=sorted(common))
    path = STUDY/"panels.json"
    if path.exists():
        stored = json.loads(path.read_text())
        if any(stored[key] != slides for key, slides in value.items()):
            raise ValueError("Existing annotation panels differ")
    else:
        STUDY.mkdir(parents=True, exist_ok=True)
        freeze_json(path, value)
    return value


def save_weights(path, model):
    stream = BytesIO()
    torch.save(model, stream)
    freeze(path, stream.getvalue())


def fit_parent(panel):
    stats = statistics("cpu")
    rng = np.random.default_rng(42)
    features, targets, focus_bags, negatives, inventory = [], [], [], [], {}
    for r in manifest("fit").itertuples(index=False):
        if r.binary_label and r.slide_id not in panel:
            continue
        with h5py.File(r.feature_path) as h:
            check_h5(h, r.slide_id)
            low = normalize(h["low_features"][:], "low", stats).float().numpy()
            parent = h["parent_indices"][:]
            present = np.unique(parent)
            if r.binary_label:
                labels, eligible, _ = fit_reference(r, h)
                with np.load(LABELS/(r.slide_id+".npz")) as mask:
                    frac, local = mask["tumor_fraction"], mask["diagnostic_label"]
                pos = np.unique(parent[frac >= .1])
                neg = np.setdiff1d(present, np.unique(parent[local != 0]))
                bags = []
                for focus in eligible:
                    candidates = np.unique(parent[(labels == focus) & (frac > 0)])
                    if len(candidates):
                        focus_bags.append(torch.from_numpy(low[candidates]).double())
                        bags.append(dict(component=int(focus), parents=candidates.tolist()))
                inventory[r.slide_id] = dict(stage=r.lesion_class, eligible=len(eligible), bags=bags)
            else:
                pos, neg = np.empty(0,int), present
                negatives.append((r.slide_id, low[present], present))
            for group, y, count in ((neg, 0, 96), (pos, 1, 512)):
                choice = rng.choice(group, min(count, len(group)), replace=False)
                if len(choice):
                    features.append(low[choice])
                    targets.append(np.full(len(choice), y))
    direct = logistic(np.concatenate(features), np.concatenate(targets))
    normal_material, normal_ids = [], {}
    rng = np.random.default_rng(20261124)
    for sid, x, ids in negatives:
        scores = linear(torch.from_numpy(x), direct).numpy()
        top = np.argsort(-scores, kind="stable")[:16]
        rest = np.setdiff1d(np.arange(len(x)), top)
        sel = np.r_[top, rng.choice(rest, min(16,len(rest)), replace=False)]
        normal_material.append(x[sel])
        normal_ids[sid] = ids[sel].tolist()
    normals = torch.from_numpy(np.concatenate(normal_material)).double()
    base = direct["weight"].flatten().double()
    delta = torch.nn.Parameter(torch.zeros_like(base))
    optimizer = torch.optim.LBFGS([delta], max_iter=80, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        optimizer.zero_grad()
        weights = base + delta
        utilities = torch.stack([torch.logsumexp(bag @ weights, dim=0) - math.log(len(bag)) for bag in focus_bags])
        loss = F.softplus((normals @ weights)[:, None] - utilities).mean() + .5*delta.square().sum()
        loss.backward()
        return loss

    initial = float(closure().detach())
    optimizer.step(closure)
    final = float(closure().detach())
    if not math.isfinite(final) or final > initial + 1e-8:
        raise ValueError("Invalid focus-ranking fit")
    focus = dict(weight=(base+delta.detach()).float()[None], bias=direct["bias"])
    return direct, focus, dict(positive=inventory, normal=normal_ids, foci=len(focus_bags),
                               loss_initial=initial, loss_final=final, update_norm=float(delta.detach().norm()))


def fit_verifier(common):
    rng, stats = np.random.default_rng(20261119), statistics("cpu")
    x, y, inventory, normals = [], [], {}, []
    for r in manifest("fit").itertuples(index=False):
        if r.binary_label and r.slide_id not in common:
            continue
        with h5py.File(r.feature_path) as h:
            check_h5(h,r.slide_id)
            if r.binary_label:
                with np.load(LABELS/(r.slide_id+".npz")) as z:
                    local = z["diagnostic_label"]
            else:
                local = np.zeros(len(h["high_features"]), dtype=int)
            inventory[r.slide_id] = {}
            for label, limit in ((0,96),(1,1024)):
                ids = np.flatnonzero(local == label)
                chosen = rng.choice(ids, min(limit,len(ids)), replace=False)
                inventory[r.slide_id][str(label)] = chosen.tolist()
                if len(chosen):
                    x.append(normalize(selected_features(h, chosen), "high", stats).float().numpy())
                    y.append(np.full(len(chosen), label))
            if not r.binary_label:
                normals.append(r)
    initial = logistic(np.concatenate(x), np.concatenate(y))
    for r in normals:
        with h5py.File(r.feature_path) as h:
            grid = h["high_grid_rc"][:]
            order = coverage_order(grid)
            available = order[~np.isin(order, inventory[r.slide_id]["0"])][:1024]
            high = normalize(selected_features(h, available), "high", stats)
            logits = linear(high, initial).numpy()
            chosen = peak_indices(grid, available, logits, maximum=32)
            x.append(high[chosen].float().numpy())
            y.append(np.zeros(len(chosen), dtype=int))
            inventory[r.slide_id]["hard"] = available[chosen].tolist()
    return logistic(np.concatenate(x), np.concatenate(y)), inventory


def fit_rankers():
    design = panels()
    models, inventory = {}, {}
    for name in ("original","enriched"):
        direct, focus, cases = fit_parent(design[name])
        models[name+"_direct"], models[name+"_focus"] = direct, focus
        inventory[name] = cases
        print(f"{name}: {cases['foci']} fit foci, objective {cases['loss_initial']:.4f} to {cases['loss_final']:.4f}", flush=True)
    models["verifier"], inventory["verifier"] = fit_verifier(design["common"])
    save_weights(STUDY/"rankers.pt", models)
    freeze_json(STUDY/"fit_inventory.json", inventory)


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        fit_rankers()
