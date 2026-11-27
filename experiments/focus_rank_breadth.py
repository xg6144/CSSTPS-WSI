"""Development-only cap on redundant regional reads, with matched child-position control."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.focus_selection import select_within_parents
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.lesion_search import round_sizes
from pmf.whole_grid_field import child_slots, coverage_order
from pmf.wsi import build_tissue_grid
from .cam17plus_cohort import freeze, freeze_json
from .field_segmentation import pyramid
from .field_segmentation_score import tile_counts
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import ROOT, STUDY
from .focus_rank_fit import linear
from .focus_rank_predict import Inference, PREDS, verify_lock
from .focus_rank_score import SMALL_MM2, ratio, reference
from .replay_cam17plus_froc import weighted_sensitivity
from .whole_grid_data import normalize
from .whole_grid_timing import SlideReader


OUT = STUDY/"breadth_dev"
ARMS = ("standard","standard_pmf","cap4","cap4_pmf")


def capped(grid, parent, scores):
    order = coverage_order(grid)
    seen = np.zeros(len(grid), bool)
    used = np.zeros(len(scores), int)
    batches = []
    for stage, size in enumerate(round_sizes(len(grid), 10)):
        remaining = order[~seen[order]]
        n = size if stage == 0 else size//5
        forced = remaining[:n]
        np.add.at(used, parent[forced], 1)
        risk = []
        if size > n:
            pool = remaining[n:]
            for tile in pool[np.argsort(-scores[parent[pool]], kind="stable")]:
                p = parent[tile]
                if used[p] < 4:
                    risk.append(tile)
                    used[p] += 1
                if len(risk) == size-n:
                    break
        if len(risk) != size-n:
            raise ValueError("Region cap cannot fill this read budget")
        batch = np.r_[forced, np.asarray(risk,dtype=int)]
        seen[batch] = True
        batches.append(batch)
    return batches


def exchangeable(grid, ids):
    _, p = np.unique(grid//4, axis=0, return_inverse=True)
    batches = np.split(ids, np.cumsum(round_sizes(len(grid),10))[:-1])
    forced = np.r_[batches[0], *(b[:len(b)//5] for b in batches[1:])]
    capacity = np.bincount(p)
    acquired = np.bincount(p[ids],minlength=len(capacity))
    fixed = np.bincount(p[forced],minlength=len(capacity))
    return int(np.minimum(acquired-fixed,capacity-acquired).sum())


@torch.inference_mode()
def predict(device, shard, shards):
    system = Inference(device)
    token = verify_lock(OUT/"design.json")
    for row in development().sort_values("slide_id").iloc[shard::shards].itertuples(index=False):
        dest = OUT/(row.slide_id+".npz")
        if dest.exists():
            with np.load(dest) as z:
                if z["token"].item() != token:
                    raise ValueError("Different development-only experiment")
            continue
        meta, arrays, _ = build_tissue_grid(row.image_path)
        grid, parents = arrays["high_grid_rc"],arrays["parent_indices"]
        reader = SlideReader(row.image_path,meta,arrays,system.encoder,system.device)
        prior_path = PREDS/(row.slide_id+".npz")
        with np.load(prior_path) as z:
            np.testing.assert_array_equal(z["grid"],grid)
            if z["token"].item() != system.token:
                raise ValueError("Primary model mismatch")
            old_ids, old_scores, old_bits = z["union"], z["scores"], z["bits"]
            states = dict(standard=z["enriched_focus"], standard_pmf=z["enriched_focus_pmf"])
        try:
            low = normalize(reader.encode("low",np.arange(meta["low_tiles"])),"low",system.stats)
            slots = torch.as_tensor(child_slots(grid),device=system.device,dtype=torch.long)
            _, _, pred = system.field(low,torch.as_tensor(parents,device=system.device),slots,morphology=True)
            score = linear(low,system.models["enriched_focus"]).cpu().numpy()
            child = linear(pred,system.models["verifier"]).cpu().numpy()
            restricted = capped(grid,parents,score)
            states["cap4"] = np.concatenate(restricted)
            states["cap4_pmf"] = np.concatenate(select_within_parents(grid, parents, restricted, child))
            union = np.unique(np.concatenate(list(states.values())))
            reused, new_pos, old_pos = np.intersect1d(union,old_ids,return_indices=True)
            scores = np.empty(len(union),dtype=old_scores.dtype)
            bits = np.empty((len(union),32),dtype=old_bits.dtype)
            scores[new_pos], bits[new_pos] = old_scores[old_pos], old_bits[old_pos]
            missing = np.flatnonzero(~np.isin(union,reused))
            for start in range(0, len(missing), 64):
                pos = missing[start:start+64]
                pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high",i),union[pos]))).to(system.device)
                with torch.autocast(system.device.type,dtype=torch.bfloat16):
                    levels = pyramid(system.encoder,pixels)
                    embedding = system.encoder.avgpool(levels[-1].flatten(2)).flatten(1).half()
                    logits = system.decoder([v.half().float() for v in levels], (64,64))
                scores[pos] = linear(normalize(embedding,"high",system.stats),system.models["verifier"]).cpu().numpy()
                masks = F.avg_pool2d(logits.float().sigmoid(),4)[:,0] >= .5
                bits[pos] = np.packbits(masks.flatten(1).cpu().numpy(),axis=1)
        finally:
            reader.close()
        payload = BytesIO()
        np.savez_compressed(payload, token=token, base_sha=sha256_file(prior_path), union=union, scores=scores,
                            bits=bits, **states)
        freeze(dest,payload.getvalue())
        print(row.slide_id,flush=True)


def score():
    frame = development().sort_values("slide_id")
    pred_lock = json.loads((OUT/"prediction_lock.json").read_text())
    if verify_lock(OUT/"design.json") != pred_lock["model"] or set(pred_lock["files"]) != set(frame.slide_id):
        raise ValueError("Different sealed study")
    stats, cases = [], {}
    for row in frame.itertuples(index=False):
        primary = PREDS/(row.slide_id+".npz")
        path = OUT/(row.slide_id+".npz")
        if sha256_file(path) != pred_lock["files"][row.slide_id]:
            raise ValueError("Changed pilot prediction")
        with np.load(path) as z, np.load(primary) as orig:
            if z["base_sha"].item() != sha256_file(primary):
                raise ValueError("Source predictions changed")
            meta,grid = json.loads(orig["metadata"].item()),orig["grid"]
            truth, labels, eligible, areas = reference(row,grid,meta,None)
            union, values = z["union"],z["scores"]
            pred,seen,tp = tile_counts(z["bits"],grid[union],truth,(meta["height_um"],meta["width_um"]))
            small = [f for f in eligible if areas[f] <= SMALL_MM2]
            for arm in ARMS:
                ids = z[arm]
                ix = np.searchsorted(union,ids)
                np.testing.assert_array_equal(union[ix],ids)
                kept = peak_indices(grid,ids,values[ix])
                cases[row.slide_id,arm] = match_lesions(values[ix][kept],labels[ids[kept]],eligible)
                target = int(truth.sum()) if truth is not None else 0
                a,b = int(pred[ix].sum()), int(tp[ix].sum())
                base = arm.removesuffix("_pmf")
                stats.append(dict(role=row.role,slide_id=row.slide_id,arm=arm,lesions=len(eligible),
                    reached=len(np.intersect1d(labels[ids],eligible)),small=len(small),small_reached=len(np.intersect1d(labels[ids],small)),
                    tumor=target,seen=int(seen[ix].sum()),dice=2*b/(a+target) if target else np.nan,
                    fp_mm2=(a-b)*64e-6, reads=len(ids), exchangeable=exchangeable(grid,z[base]),
                    exchanged=len(np.setdiff1d(z[base+"_pmf"],z[base]))))
    per = pd.DataFrame(stats)
    rows, diffs = [], []
    for role,group in frame.groupby("role"):
        w = bootstrap_weights(group.reset_index(drop=True))
        pos = group.stage.eq("micro").to_numpy()
        samples = {}
        for arm in ARMS:
            d = per[per.arm.eq(arm)].set_index("slide_id").loc[group.slide_id]
            rec = [cases[s,arm] for s in group.slide_id]
            curve = weighted_sensitivity(rec,w)
            np.testing.assert_allclose(curve[0],froc_weighted(froc_inputs(rec),w[:1])[0],atol=1e-7)
            metrics = dict(froc=curve.mean(1),sensitivity_1fp=curve[:,2],
                reach=ratio(w@d.reached.to_numpy(),w@d.lesions.to_numpy()),
                small_reach=ratio(w@d.small_reached.to_numpy(),w@d.small.to_numpy()),
                observed_tumor_fraction=ratio(w@d.seen.to_numpy(),w@d.tumor.to_numpy()),
                dice=ratio(w[:,pos]@d.dice.to_numpy()[pos],w[:,pos].sum(1)),
                negative_fp_mm2=ratio(w[:,~pos]@d.fp_mm2.to_numpy()[~pos],w[:,~pos].sum(1)))
            samples[arm]=metrics
            rows.append(dict(role=role,arm=arm,slides=len(d),lesions=d.lesions.sum(),reached=d.reached.sum(),
                small=d.small.sum(),small_reached=d.small_reached.sum(),reads=d.reads.sum(),exchangeable=d.exchangeable.sum(),
                exchanged=d.exchanged.sum(),**{k:v[0] for k,v in metrics.items()}))
        for a,b in (("cap4_pmf","cap4"),("standard_pmf","standard"),("cap4","standard"),("cap4_pmf","standard_pmf")):
            for metric, sample in samples[a].items():
                delta=sample-samples[b][metric]
                lo,hi=np.nanquantile(delta[1:],[.025,.975])
                diffs.append(dict(role=role,first=a,second=b,metric=metric,delta=delta[0],lower95=lo,upper95=hi))
    for name,table in (("summary",pd.DataFrame(rows)),("paired",pd.DataFrame(diffs)),("per_slide",per)):
        freeze(OUT/(name+".csv"),table.to_csv(index=False).encode())


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","predict","seal","score"))
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--shards",type=int,default=1)
    args=p.parse_args()
    if args.action == "freeze":
        files=(Path(__file__),OUT/"protocol.json",STUDY/"model_lock.json")
        freeze_json(OUT/"design.json",{str(f.relative_to(ROOT)):sha256_file(f) for f in files})
    elif args.action == "predict":
        if not 0 <= args.shard < args.shards:
            p.error("Invalid shard")
        predict(args.device,args.shard,args.shards)
    elif args.action == "seal":
        token = verify_lock(OUT/"design.json")
        files = {}
        for sid in development().slide_id:
            f = OUT/(sid+".npz")
            with np.load(f) as z:
                if z["token"].item()!=token:
                    raise ValueError("Wrong study token")
            files[sid] = sha256_file(f)
        freeze_json(OUT/"prediction_lock.json",dict(model=token,files=files))
    else:
        with threadpool_limits(limits=2):
            score()
