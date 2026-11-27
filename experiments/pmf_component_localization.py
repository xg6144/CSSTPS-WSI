"""Cross the original morphology objective and the inference update on the reused CAMELYON17 cohort."""

import argparse
import fcntl
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices
from pmf.whole_grid_field import WholeGridField, observe
from .anchored_readout import setup
from .cam17_cohort import EXTERNAL
from .cam17_score import truth_at_tile_centers
from .field_controls import DIR
from .train import atomic_json
from .whole_grid_data import OUTPUT, ROOT, STATS, local_teacher, normalize, selected_features, statistics
from .whole_grid_field import load_field


STUDY = ROOT / "runs/experiments/pmf_component_localization_v1"
ARMS = ("morph_static", "morph_refreshed", "scalar_static", "scalar_refreshed")


def checked_json(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f"Changed upstream artifact {path}")
    return json.loads(path.read_text())


@torch.inference_mode()
def route(h, model, mode, teacher, stats, device):
    grid = h["high_grid_rc"][:]
    parents = torch.as_tensor(h["parent_indices"][:], device=device)
    low = normalize(h["low_features"][:], "low", stats)
    scores, reads = [], []

    def reveal(ids):
        evidence = teacher(normalize(selected_features(h, ids), "high", stats))
        scores.append(evidence)
        reads.append(ids.copy())
        return evidence.clamp(-18, 18)

    ids, _, _ = observe(model, low, parents, grid, reveal, 10, mode)
    np.testing.assert_array_equal(np.concatenate(reads), ids)
    if len(np.unique(ids)) != len(grid) // 10 or len(ids) != len(np.unique(ids)):
        raise ValueError("Incorrect 20x budget")
    values = torch.cat(scores).cpu().numpy()
    peaks = peak_indices(grid, ids, values)
    return {"acquired":ids.tolist(), "ids":ids[peaks].tolist(), "scores":values[peaks].tolist()}


def run(device_name):
    device = setup(42, device_name)
    masks = json.loads((EXTERNAL / "model_lock.json").read_text())
    controls = json.loads((DIR / "lock.json").read_text())
    cohort = EXTERNAL / "cohort.csv"
    for path in (cohort, STATS, OUTPUT / "mask7_teacher.pt", OUTPUT / "mask7_field.pt"):
        if sha256_file(path) != masks[str(path.relative_to(ROOT))]:
            raise ValueError(f"Changed original input {path}")
    checkpoint = DIR / "no_morphology.pt"
    if sha256_file(checkpoint) != controls[str(checkpoint)]:
        raise ValueError("Changed scalar-only field")
    upstream = json.loads((EXTERNAL / "predictions_lock.json").read_text())
    upstream_control = json.loads((DIR / "blind_hashes.json").read_text())
    frame = pd.read_csv(cohort, usecols=["slide_id", "feature_path"]).sort_values("slide_id")
    if set(frame.slide_id) != set(upstream) or set(upstream) != set(upstream_control):
        raise ValueError("Incomplete upstream cohort")
    scalar = WholeGridField().to(device).eval()
    scalar.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
    models = {"morph":load_field("mask7", device), "scalar":scalar}
    teacher, stats = local_teacher("mask7", device), statistics(device)
    predictions, max_error = {}, 0.
    for row in frame.itertuples(index=False):
        sid = row.slide_id
        original = checked_json(EXTERNAL / "blind_predictions" / f"{sid}.json", upstream[sid])["points"]
        control = checked_json(DIR / "blind" / f"{sid}.json", upstream_control[sid])["predictions"]
        references = {"morph_static":original["static"], "morph_refreshed":original["refreshed"],
                      "scalar_refreshed":control["no_morphology"]}
        entry = {"coverage":original["coverage"], "coarse":control["coarse"]}
        with h5py.File(row.feature_path) as h:
            for arm in ARMS:
                model, mode = arm.split("_")
                saved = route(h, models[model], mode, teacher, stats, device)
                if arm in references:
                    ref = references[arm]
                    for field in ("acquired", "ids"):
                        np.testing.assert_array_equal(saved[field], ref[field])
                    np.testing.assert_allclose(saved["scores"], ref["scores"], rtol=0, atol=1e-5)
                    max_error = max(max_error, np.max(np.abs(np.subtract(saved["scores"], ref["scores"]))))
                entry[arm] = saved
        predictions[sid] = entry
    output = STUDY / "predictions.json"
    atomic_json(output, predictions)
    sources = [Path(__file__), STUDY / "protocol.json", EXTERNAL / "model_lock.json", DIR / "lock.json",
               EXTERNAL / "predictions_lock.json", DIR / "blind_hashes.json", output]
    atomic_json(STUDY / "prediction_lock.json", {"sha256":{str(p.relative_to(ROOT)):sha256_file(p) for p in sources},
                "slides":len(frame), "replayed_routes":len(frame)*3, "max_score_difference":float(max_error)})


def score():
    lock = json.loads((STUDY / "prediction_lock.json").read_text())
    for name, digest in lock["sha256"].items():
        if sha256_file(ROOT / name) != digest:
            raise ValueError(f"Changed prediction or input {name}")
    frame = pd.read_csv(EXTERNAL / "cohort.csv").sort_values("slide_id")
    predictions = json.loads((STUDY / "predictions.json").read_text())
    if set(predictions) != set(frame.slide_id):
        raise ValueError("Incomplete predictions")
    arms = (*ARMS, "coarse", "coverage")
    matched, reaches = {k:[] for k in arms}, dict.fromkeys(arms, 0)
    for row in frame.itertuples(index=False):
        labels, eligible = truth_at_tile_centers(row)
        for arm in arms:
            obs = predictions[row.slide_id][arm]
            matched[arm].append(match_lesions(obs["scores"], labels[obs["ids"]], eligible))
            reaches[arm] += len(np.intersect1d(labels[obs["acquired"]], eligible))
    weights = np.vstack((np.ones(len(frame)), patient_bootstrap(frame.subject, frame.center)))
    samples, summary = {}, []
    for arm in arms:
        inputs = froc_inputs(matched[arm])
        curves = froc_weighted(inputs, weights)
        samples[arm] = curves.mean(axis=1).astype(float)
        summary.append({"arm":arm, "slides":len(frame), "patients":frame.subject.nunique(),
                        "lesions":int(inputs[2].sum()), "reached":reaches[arm],
                        "froc":samples[arm][0], "sensitivity_at_1fp":curves[0,2]})
    contrasts = {"morphology_static": {"morph_static":1, "scalar_static":-1},
                 "morphology_refreshed": {"morph_refreshed":1, "scalar_refreshed":-1},
                 "update_with_morphology": {"morph_refreshed":1, "morph_static":-1},
                 "update_without_morphology": {"scalar_refreshed":1, "scalar_static":-1},
                 "interaction": {"morph_refreshed":1, "morph_static":-1, "scalar_refreshed":-1, "scalar_static":1},
                 "full_minus_both_disabled": {"morph_refreshed":1, "scalar_static":-1},
                 "full_minus_direct_5x": {"morph_refreshed":1, "coarse":-1},
                 "full_minus_coverage": {"morph_refreshed":1, "coverage":-1}}
    effects = []
    for name, terms in contrasts.items():
        diff = sum(sign * samples[arm] for arm, sign in terms.items())
        ci = np.nanquantile(diff[1:], [.025, .975])
        effects.append({"contrast":name, "froc_delta":diff[0], "lower95":ci[0], "upper95":ci[1],
                        "valid_resamples":int(np.isfinite(diff[1:]).sum())})
    effects = pd.DataFrame(effects).set_index("contrast")
    external = pd.read_csv(EXTERNAL / "froc_paired.csv").set_index("second")
    control = pd.read_csv(DIR / "paired.csv").query("measure == 'froc'").set_index("control")
    for name, ref in (("morphology_refreshed",control.loc["no_morphology"]),
                      ("update_with_morphology",external.loc["static"]),
                      ("full_minus_direct_5x",control.loc["coarse"]), ("full_minus_coverage",external.loc["coverage"])):
        np.testing.assert_allclose(effects.loc[name, ["froc_delta","lower95","upper95"]],
                                   ref[["delta","lower95","upper95"]].to_numpy(dtype=float), atol=2e-6, rtol=0)
    pd.DataFrame(summary).to_csv(STUDY / "summary.csv", index=False)
    effects.to_csv(STUDY / "paired.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    with (STUDY / "protocol.json").open() as guard, threadpool_limits(limits=2):
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not (STUDY / "prediction_lock.json").exists():
            run(args.device)
        score()
