"""Fit the two seven-mask parent rankers and the common five-mask readouts."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import json
import math

import h5py
import numpy as np
import openslide
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from pmf.encoder import load_ctranspath, sha256_file
from pmf.lesion_evaluation import peak_indices
from pmf.segmentation import ObservedROIDecoder
from pmf.whole_grid_field import coverage_order
from pmf.wsi import WSITileDataset
from .anchored_readout import setup
from .cam17plus_cohort import freeze, freeze_json
from .field_controls import DIR
from .field_segmentation import dense_loss, patch_truth, pyramid, training_tiles
from .field_verifier_pilot import logistic
from .first_lesion import fit_reference
from .focus_rank_cohort import PLAN, STUDY, panels
from .whole_grid_data import ENCODER, LABELS, OUTPUT, ROOT, STATS, check_h5, manifest, normalize, selected_features, statistics


def save_weights(path, model):
    stream = BytesIO()
    torch.save(model, stream)
    freeze(path, stream.getvalue())


def linear(x, state):
    return F.linear(x.float(), state["weight"], state["bias"]).flatten()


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
    archived = torch.load(DIR/"coarse.pt", weights_only=True, map_location="cpu")
    for k, v in archived.items():
        torch.testing.assert_close(models["original_direct"][k], v, rtol=1e-5, atol=1e-5)
    models["verifier"], inventory["verifier"] = fit_verifier(design["common"])
    save_weights(STUDY/"rankers.pt", models)
    freeze_json(STUDY/"fit_inventory.json", inventory)


@torch.no_grad()
def dense_material(common, encoder, device):
    maps, targets, inventory = [[], [], []], [], {}
    rng = np.random.default_rng(42)
    for r in manifest("fit").itertuples(index=False):
        if r.binary_label and r.slide_id not in common:
            continue
        with h5py.File(r.feature_path) as h:
            check_h5(h, r.slide_id)
            meta = json.loads(h.attrs["metadata_json"])
            ids = training_tiles(r, h, rng)
            xy = h["high_xy_level0"][:][ids]
        if not len(ids):
            continue
        reader = WSITileDataset(r.image_path, xy, meta, .5)
        mask = openslide.OpenSlide(r.mask_path) if r.binary_label else None
        kept = []
        try:
            for start in range(0, len(ids), 24):
                batch = np.arange(start, min(start+24, len(ids)))
                if mask:
                    truth = np.stack([patch_truth(mask, xy[i], meta, bool(r.exhaustive_annotation)) for i in batch])
                else:
                    truth = np.zeros((len(batch),64,64), dtype=np.int8)
                valid = (truth >= 0).any((1,2))
                if not valid.any():
                    continue
                pixels = torch.stack([reader[i] for i in batch[valid]]).to(device)
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    values = pyramid(encoder, pixels)
                for blocks, v in zip(maps, values):
                    blocks.append(v.half())
                targets.append(torch.as_tensor(truth[valid], device=device))
                kept.extend(ids[batch[valid]].tolist())
        finally:
            reader.close()
            if mask is not None:
                mask.close()
        inventory[r.slide_id] = kept
    return [torch.cat(v) for v in maps], torch.cat(targets), inventory


def fit_decoder(device_name):
    common = panels()["common"]
    device = setup(42, device_name)
    path = ROOT/"weights/ctranspath/ctranspath.pth"
    if sha256_file(path) != ENCODER:
        raise ValueError("Encoder weights changed")
    maps, truth, inventory = dense_material(common, load_ctranspath(path, device=device), device)
    model = ObservedROIDecoder(width=32).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    losses = []
    for epoch in range(25):
        values = []
        for ids in np.array_split(np.random.default_rng(42+epoch).permutation(len(truth)), math.ceil(len(truth)/16)):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model([x[ids].float() for x in maps], (64,64))
                loss = dense_loss(logits[:,0].float(), truth[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            values.append(loss.detach())
        losses.append(float(torch.stack(values).mean()))
    save_weights(STUDY/"decoder.pt", {k:v.cpu() for k,v in model.state_dict().items()})
    freeze_json(STUDY/"decoder_training.json", dict(slides=inventory, loss=losses, training_tiles=len(truth)))


def seal():
    design = panels()
    ranked = json.loads((STUDY/"fit_inventory.json").read_text())
    dense = json.loads((STUDY/"decoder_training.json").read_text())
    fit = manifest("fit")
    normal = set(fit[fit.binary_label.eq(0)].slide_id)
    for panel in ("original","enriched"):
        if set(ranked[panel]["positive"]) != set(design[panel]) or set(ranked[panel]["normal"]) != normal:
            raise ValueError("Incorrect panel access")
    expected = set(design["common"]) | normal
    if set(ranked["verifier"]) != expected or set(dense["slides"]) != expected:
        raise ValueError("Shared model accessed an unexpected slide")
    files = [PLAN, STUDY/"panels.json", STUDY/"external_design.json", STUDY/"rankers.pt", STUDY/"decoder.pt",
             STUDY/"fit_inventory.json", STUDY/"decoder_training.json", OUTPUT/"weak_field.pt",
             Path(__file__), ROOT/"experiments/focus_rank_cohort.py", ROOT/"experiments/focus_rank_predict.py",
             ROOT/"experiments/focus_rank_score.py", ROOT/"pmf/focus_selection.py", STATS,
             ROOT/"weights/ctranspath/ctranspath.pth", OUTPUT/"weak_training.json", OUTPUT/"protocol.json",
             DIR/"coarse.pt", ROOT/"pmf/whole_grid_field.py", ROOT/"pmf/wsi.py", ROOT/"pmf/lesion_evaluation.py",
             ROOT/"experiments/field_segmentation.py", ROOT/"experiments/cam17_score.py",
             ROOT/"experiments/field_segmentation_score.py", ROOT/"experiments/whole_grid_timing.py"]
    freeze_json(STUDY/"model_lock.json", {str(p.relative_to(ROOT)):sha256_file(p) for p in files})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("rankers","decoder","seal"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.action == "rankers":
            torch.set_num_threads(2)
            fit_rankers()
        elif args.action == "decoder":
            fit_decoder(args.device)
        else:
            seal()
