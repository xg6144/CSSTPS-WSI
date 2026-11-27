"""Cross the acquisition prior, observed-evidence update and detector on CAMELYON16 development slides."""

import argparse
from io import BytesIO
import json

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from pmf.whole_grid_field import child_slots, observe
from .anchored_readout import setup
from .cam17_score import cluster_auc, truth_at_tile_centers
from .cam17plus_cohort import freeze, freeze_json
from .cam17plus_paired_errors import OUT
from .field_verifier_pilot import OUT as PILOT, bootstrap_weights, check_lock, development, logistic, training_blocks
from .first_lesion import coarse_model
from .replay_cam17plus_froc import weighted_sensitivity
from .whole_grid_data import OUTPUT, ROOT, check_h5, local_teacher, normalize, selected_features, statistics
from .whole_grid_field import load_field


ROUTES = ("coarse", "coarse_feedback", "field_static", "refreshed")
READOUTS = ("original", "hard", "hard_stage_balanced")
TRACES = OUT / "development_predictions"


class DirectWithFieldUpdate:
    """Use direct parent priorities; copy only the field's within-parent correction from observed scores."""
    def __init__(self, direct, field, original_prior):
        self.direct, self.field, self.original_prior = direct, field, original_prior

    def __call__(self, low, parents, slots):
        return self.direct(low, parents, slots)

    def updated_scores(self, prior, parents, slots, observed, observed_evidence, n_parents):
        corrected = self.field.updated_scores(self.original_prior, parents, slots, observed, observed_evidence, n_parents)
        return prior + (corrected - self.original_prior)


def npz_bytes(values):
    buf = BytesIO()
    np.savez_compressed(buf, **values)
    return buf.getvalue()


def fit_readout():
    check_lock()
    x, labels, slides, extra, inventory = training_blocks()
    pilot_lock = json.loads((PILOT / "pilot_lock.json").read_text())
    if (sha256_file(PILOT / "fit_tiles.json") != pilot_lock["tile_ids_sha256"] or
            inventory != json.loads((PILOT / "fit_tiles.json").read_text())):
        raise ValueError("Training example identities do not match the hard-negative control")
    added = np.concatenate(extra["hard"])
    features = np.concatenate((x, added))
    y = np.r_[labels, np.zeros(len(added), dtype=labels.dtype)]
    stages = {r["slide_id"]: r["stage"] for r in inventory}
    weights = np.ones(len(features))
    counts = {}
    for stage in ("micro", "macro"):
        ids = np.flatnonzero((labels == 1) & np.isin(slides, [s for s,g in stages.items() if g == stage]))
        counts[stage] = len(ids)
        weights[ids] = labels.sum() / (2*len(ids))
    if sum(counts.values()) != y.sum() or not np.isclose(weights[y == 1].sum(), y.sum()):
        raise ValueError("Positive-class balance changed")
    new = logistic(features, y, weights)
    freeze(OUT / "stage_balanced.npz", npz_bytes({k: v.numpy() for k,v in new.items()}))
    freeze_json(OUT / "development_lock.json", {"sha256": {str(f.relative_to(ROOT)): sha256_file(f) for f in
        (OUT/"protocol.json", OUT/"stage_balanced.npz", ROOT/"experiments/pmf_prior_feedback_pilot.py",
         PILOT/"pilot_lock.json", PILOT/"verifiers.pt", OUTPUT/"mask7_field.pt", OUTPUT/"mask7_teacher.pt",
         ROOT/"runs/experiments/cam17_micro_field_v1/controls/coarse.pt", ROOT/"pmf/whole_grid_field.py")},
        "positive_tile_examples": counts, "added_hard_normal_tiles": len(added),
        "positive_mask_slides": {k: sum(r["stage"] == k and bool(r["base_1"]) for r in inventory) for k in counts}})


def check_dev_lock():
    lock = json.loads((OUT/"development_lock.json").read_text())
    for rel, digest in lock["sha256"].items():
        if sha256_file(ROOT/rel) != digest:
            raise ValueError(f"Development pilot input changed: {rel}")
    return sha256_file(OUT/"development_lock.json")


@torch.inference_mode()
def predict(device_name):
    token = check_dev_lock()
    device = setup(42, device_name)
    direct, field = coarse_model(device), load_field("mask7", device)
    original = local_teacher("mask7", device)
    hard = torch.load(PILOT/"verifiers.pt", weights_only=True, map_location=device)["hard_tile"]
    with np.load(OUT/"stage_balanced.npz") as data:
        balanced = {k: torch.as_tensor(data[k], device=device) for k in data.files}
    stats = statistics(device)
    old_hashes = json.loads((PILOT/"pilot_predictions_sha256.json").read_text())
    TRACES.mkdir(exist_ok=True)
    for row in development()[["slide_id","feature_path"]].itertuples(index=False):
        prefix = TRACES/(row.slide_id+".npz")
        previous = PILOT/"development_predictions"/prefix.name
        if sha256_file(previous) != old_hashes[row.slide_id]:
            raise ValueError("Archived development predictions changed")
        saved = {"lock": token}
        with h5py.File(row.feature_path) as h, np.load(previous) as old:
            check_h5(h, row.slide_id)
            low = normalize(h["low_features"][:], "low", stats)
            parents, grid = torch.as_tensor(h["parent_indices"][:], device=device), h["high_grid_rc"][:]
            slots = torch.as_tensor(child_slots(grid), device=device, dtype=torch.long)
            original_prior = field(low, parents, slots)[0]
            anchored = DirectWithFieldUpdate(direct, field, original_prior)
            policies = ((direct,"static"), (anchored,"refreshed"), (field,"static"), (field,"refreshed"))
            for name, (selector, mode) in zip(ROUTES, policies):
                observations, logits = [], []
                def reveal(ids):
                    observations.append(ids.copy())
                    high = normalize(selected_features(h, ids), "high", stats)
                    score = original(high)
                    other = [F.linear(high.float(), head["weight"], head["bias"]).flatten() for head in (hard, balanced)]
                    logits.append(torch.stack([score, *other]).cpu().numpy())
                    return score.clamp(-18, 18)
                ids, _, _ = observe(selector, low, parents, grid, reveal, 10, mode)
                values = np.concatenate(logits, axis=1)
                np.testing.assert_array_equal(ids, np.concatenate(observations))
                if len(ids) != len(grid)//10 or len(np.unique(ids)) != len(ids):
                    raise ValueError("Incorrect 20x read budget")
                if name in ("coarse","refreshed"):
                    ix = old[name]
                    np.testing.assert_array_equal(ids, old["ids"][ix])
                    for j, old_name in enumerate(("original","hard_tile")):
                        np.testing.assert_allclose(values[j], old["scores"][list(old["arms"]).index(old_name), ix],
                                                   atol=2.e-5, rtol=1.e-5)
                saved[name+"_ids"], saved[name+"_scores"] = ids, values
        freeze(prefix, npz_bytes(saved))
    hashes = {r.slide_id: sha256_file(TRACES/(r.slide_id+".npz")) for r in development().itertuples()}
    freeze_json(OUT/"development_prediction_lock.json", hashes)


def score():
    token = check_dev_lock()
    frame = development().sort_values("slide_id").reset_index(drop=True)
    hashes = json.loads((OUT/"development_prediction_lock.json").read_text())
    if set(hashes) != set(frame.slide_id):
        raise ValueError("Incomplete pilot predictions")
    records, matches, overlap = [], {}, []
    for row in frame.itertuples(index=False):
        path = TRACES/(row.slide_id+".npz")
        if sha256_file(path) != hashes[row.slide_id]:
            raise ValueError("Development prediction changed")
        labels, eligible = truth_at_tile_centers(row)
        with h5py.File(row.feature_path) as h, np.load(path) as z:
            if z["lock"].item() != token:
                raise ValueError("Changed prediction provenance")
            grid = h["high_grid_rc"][:]
            for route in ROUTES:
                ids = z[route+"_ids"]
                for j, reader in enumerate(READOUTS):
                    values = z[route+"_scores"][j]
                    peaks = peak_indices(grid, ids, values)
                    matches[row.slide_id,route,reader] = match_lesions(values[peaks], labels[ids[peaks]], eligible)
                    records.append(dict(slide_id=row.slide_id, role=row.role, route=route, readout=reader, reads=len(ids),
                        eligible=len(eligible), reached=len(set(labels[ids]) & set(eligible)), top3=np.sort(values.clip(-18,18))[-3:].mean()))
            a, b = z["coarse_ids"], z["coarse_feedback_ids"]
            overlap.append(dict(slide_id=row.slide_id, role=row.role, reads=len(a),
                                coarse_shared_with_feedback=len(np.intersect1d(a,b)),
                                field_shared_with_feedback=len(np.intersect1d(z["field_static_ids"],z["refreshed_ids"]))))
    data = pd.DataFrame(records)
    report, effects = [], []
    for role, sub in frame.groupby("role"):
        w = bootstrap_weights(sub.reset_index(drop=True))
        y = sub.stage.eq("micro").to_numpy()
        samples = {}
        for route in ROUTES:
            for reader in READOUTS:
                cases = [matches[s,route,reader] for s in sub.slide_id]
                points = weighted_sensitivity(cases, w)
                np.testing.assert_allclose(points[0], froc_weighted(froc_inputs(cases), w[:1])[0], atol=1e-7)
                samples[route,reader] = points.mean(1)
                part = data[(data.route == route) & (data.readout == reader)].set_index("slide_id").loc[sub.slide_id]
                report.append(dict(role=role, slides=len(sub), route=route, readout=reader, eligible=part.eligible.sum(),
                    reached=part.reached.sum(), froc=points[0].mean(), sensitivity_1fp=points[0,2],
                    detector_auroc=cluster_auc(part.top3.to_numpy()[None], y, w[:1])[0], total_reads=part.reads.sum()))
        contrasts = [((a,r),(b,r)) for a,b in (("coarse_feedback","coarse"),("coarse_feedback","refreshed"),
                    ("refreshed","field_static"),("field_static","coarse"),("refreshed","coarse")) for r in READOUTS]
        contrasts += [((a,r),(a,b)) for a in ROUTES for r,b in (("hard","original"),("hard_stage_balanced","hard"))]
        for first, second in contrasts:
            delta = samples[first] - samples[second]
            lo, hi = np.nanquantile(delta[1:], [.025,.975])
            effects.append(dict(role=role, first_route=first[0], first_readout=first[1],
                second_route=second[0], second_readout=second[1], froc_delta=delta[0], lower95=lo, upper95=hi))
    summary = pd.DataFrame(report)
    old = pd.read_csv(PILOT/"pilot_summary.csv")
    for r in summary[summary.route.isin(["refreshed","coarse"]) & summary.readout.isin(["original","hard"])].itertuples():
        index = (old.role == r.role) & (old.policy == r.route)
        ref = old[index & (old.arm == ("original" if r.readout == "original" else "hard_tile"))]
        np.testing.assert_allclose(ref.froc, r.froc, atol=1e-7)
    for name, result in (("development_summary",summary),("development_paired",pd.DataFrame(effects)),
                         ("development_cases", data), ("development_overlap",pd.DataFrame(overlap))):
        freeze(OUT/(name+".csv"), result.to_csv(index=False).encode())
    print(summary[["role","route","readout","eligible","reached","froc","sensitivity_1fp"]].round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit","predict","score"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.action == "fit":
            torch.set_num_threads(2)
            fit_readout()
        elif args.action == "predict":
            predict(args.device)
        else:
            score()
