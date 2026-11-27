"""Replay the sealed policies with original 5x images and logged observations to audit each ranking decision."""

import argparse
import json
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.encoder import load_ctranspath, sha256_file
from pmf.lesion_search import round_sizes
from pmf.whole_grid_field import coverage_order, observe
from pmf.wsi import build_tissue_grid
from .cam17_score import evaluation_components, truth_at_tile_centers
from .cam17plus_cohort import POLICIES, RAW, ROOT, STUDY, XMLS, freeze, freeze_json, load_cohort, xml_polygons
from .cam17plus_paired_errors import OUT
from .cam17plus_predict import destination, model_lock
from .cam17plus_score import center_labels, rasterize
from .first_lesion import coarse_model
from .field_verifier_pilot import development
from .whole_grid_data import normalize, statistics
from .whole_grid_field import load_field
from .whole_grid_timing import SlideReader


class RecordScores:
    def __init__(self, model):
        self.model = model
        self.updates = []

    def __call__(self, low, parents, slots):
        prior, tail, other = self.model(low, parents, slots)
        self.parent_tail = tail[parents]
        self.initial = (.5 * prior + .5 * self.parent_tail).cpu().numpy()
        return prior, tail, other

    def updated_scores(self, *args):
        scores = self.model.updated_scores(*args)
        self.updates.append((.5 * scores + .5 * self.parent_tail).cpu().numpy())
        return scores


def decisions(grid, ids, recorder, labels, eligible):
    order = coverage_order(grid)
    parent = np.unique(grid // 4, axis=0, return_inverse=True)[1]
    target_parents = {c: np.unique(parent[labels == c]) for c in eligible}
    sizes = round_sizes(len(grid), 10)
    np.testing.assert_array_equal(ids[:sizes[0]], order[:sizes[0]])
    seen = np.zeros(len(grid), bool)
    seen[ids[:sizes[0]]] = True
    cursor = sizes[0]
    steps, lesions, contexts = [], [], []
    for i, size in enumerate(sizes[1:]):
        remaining = order[~seen[order]]
        explore = size // 5
        pool, quota = remaining[explore:], size-explore
        before = pool[np.argsort(-recorder.initial[pool], kind="stable")]
        after = pool[np.argsort(-(recorder.updates[i] if recorder.updates else recorder.initial)[pool], kind="stable")]
        batch = ids[cursor:cursor+size]
        np.testing.assert_array_equal(batch, np.r_[remaining[:explore], after[:quota]])
        steps.append(dict(round=i+2, quota=quota, changed=len(np.setdiff1d(after[:quota], before[:quota]))))
        for component in eligible:
            first, second = (np.flatnonzero(labels[ranked] == component) for ranked in (before, after))
            lesions.append(dict(component=int(component), round=i+2, pool=len(pool), quota=quota,
                seen_before=bool((labels[seen] == component).any()), seen_in_round=bool((labels[batch] == component).any()),
                best_static_rank=int(first[0]+1) if len(first) else None,
                best_updated_rank=int(second[0]+1) if len(second) else None))
            same_region = np.isin(parent, target_parents[component])
            context = dict(component=int(component), round=i+2, quota=quota,
                           parent_in_initial_coverage=bool(same_region[ids[:sizes[0]]].any()),
                           parent_in_exploration=bool(same_region[batch[:explore]].any()),
                           parent_in_risk_selection=bool(same_region[batch[explore:]].any()))
            for stage, ranks, positions in (("static", before, first), ("updated", after, second)):
                region_positions = np.flatnonzero(same_region[ranks])
                context[stage+"_best_parent_tile_rank"] = int(region_positions[0]+1) if len(region_positions) else None
                local_rank = None
                if len(positions):
                    best = positions[0]
                    local_rank = int(np.count_nonzero(parent[ranks[:best+1]] == parent[ranks[best]]))
                context[stage+"_rank_in_own_parent"] = local_rank
            contexts.append(context)
        seen[batch] = True
        cursor += size
    return steps, lesions, contexts


@torch.inference_mode()
def replay(device_name, shard, shards):
    if not 0 <= shard < shards:
        raise ValueError("Invalid shard")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device(device_name)
    if model_lock() != json.loads((STUDY/"inference_lock.json").read_text()):
        raise ValueError("Frozen model provenance mismatch")
    cohort = load_cohort()
    lock = json.loads((STUDY/"prediction_lock.json").read_text())
    encoder = load_ctranspath(ROOT/"weights/ctranspath/ctranspath.pth", device=device)
    field, direct, stats = load_field("mask7", device), coarse_model(device), statistics(device)
    folder = OUT/"rank_replay"
    folder.mkdir(exist_ok=True)
    context_folder = OUT/"rank_context"
    context_folder.mkdir(exist_ok=True)
    with ZipFile(XMLS) as xmls:
        for row in cohort.iloc[shard::shards].itertuples(index=False):
            image = RAW/row.image_key
            meta, arrays, _ = build_tissue_grid(image)
            reader = SlideReader(image, meta, arrays, encoder, device)
            try:
                low = normalize(reader.encode("low", np.arange(meta["low_tiles"])), "low", stats)
            finally:
                reader.close()
            grid = arrays["high_grid_rc"]
            parents = torch.as_tensor(arrays["parent_indices"], device=device)
            labels, eligible = np.zeros(len(grid), dtype=int), []
            if row.stage == "micro":
                mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
                truth = rasterize(xml_polygons(xmls.read(row.xml_member)), (meta["width"],meta["height"]), mpp)
                cc, eligible = evaluation_components(truth, 8., 8.)
                labels = center_labels(cc, arrays["high_xy_level0"] + 64./mpp, mpp)
            result, contexts = {}, {}
            for arm in POLICIES:
                path = destination(row.slide_id, arm)
                if sha256_file(path) != lock["files"][str(path.relative_to(STUDY))]:
                    raise ValueError("Archived observation changed")
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["high_grid_rc"], grid)
                    ids, evidence = z["acquired"], z["acquired_detector_scores"]
                cursor = 0
                def reveal(batch):
                    nonlocal cursor
                    end = cursor + len(batch)
                    np.testing.assert_array_equal(batch, ids[cursor:end])
                    real = torch.as_tensor(evidence[cursor:end], device=device).clamp(-18,18)
                    cursor = end
                    return real
                recorder = RecordScores(field if arm == "refreshed" else direct)
                acquired, _, _ = observe(recorder, low, parents, grid, reveal, 10, "refreshed" if arm=="refreshed" else "static")
                np.testing.assert_array_equal(ids, acquired)
                steps, lesion_ranks, contexts[arm] = decisions(grid, ids, recorder, labels, eligible)
                result[arm] = {"steps": steps, "lesion_ranks": lesion_ranks}
            freeze_json(folder/(row.slide_id+".json"), result)
            freeze_json(context_folder/(row.slide_id+".json"), contexts)


def summarize():
    frame = load_cohort()
    folder = OUT/"rank_replay"
    if {p.stem for p in folder.glob("*.json")} != set(frame.slide_id):
        raise ValueError("Incomplete decision replay")
    contexts, steps, ranks = [], [], []
    for row in frame.itertuples(index=False):
        for arm, result in json.loads((folder/(row.slide_id+".json")).read_text()).items():
            prefix = dict(slide_id=row.slide_id, policy=arm, stage=row.stage)
            steps.extend({**prefix, **s} for s in result["steps"])
            ranks.extend({**prefix, **s} for s in result["lesion_ranks"])
        context = json.loads((OUT/"rank_context"/(row.slide_id+".json")).read_text())
        for arm, values in context.items():
            contexts.extend(dict(slide_id=row.slide_id, policy=arm, stage=row.stage, **s) for s in values)
    for name, data in (("test_decision_changes",steps),("test_decision_ranks",ranks),("test_decision_context",contexts)):
        freeze(OUT/(name+".csv"), pd.DataFrame(data).to_csv(index=False).encode())


def development_capacity():
    """Per-focus geometric upper bounds with exactly the archived number of reads in each 5x field."""
    rows = []
    for row in development().query("stage == 'micro'").itertuples(index=False):
        labels, eligible = truth_at_tile_centers(row)
        with h5py.File(row.feature_path) as features, np.load(OUT/"development_predictions"/(row.slide_id+".npz")) as z:
            parent = features["parent_indices"][:]
            for arm in ("coarse", "refreshed"):
                acquired = z[arm+"_ids"]
                quota = np.bincount(parent[acquired], minlength=parent.max()+1)
                for focus in eligible:
                    possible = np.bincount(parent[labels == focus], minlength=len(quota))
                    rows.append(dict(slide_id=row.slide_id, role=row.role, policy=arm, focus=focus,
                        acquired_centers=int((labels[acquired] == focus).sum()),
                        max_centers_at_same_parent_counts=int(np.minimum(quota, possible).sum())))
    freeze(OUT/"development_parent_capacity.csv", pd.DataFrame(rows).to_csv(index=False).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay","summarize","development-capacity"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.action == "replay":
        replay(args.device, args.shard, args.shards)
    elif args.action == "summarize":
        summarize()
    else:
        development_capacity()
