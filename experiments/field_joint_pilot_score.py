"""Cross frozen routing and verifier changes using only the actual tiles of each trajectory."""

import json

import h5py
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, peak_indices
from .cam17_score import cluster_auc, truth_at_tile_centers
from .field_verifier_pilot import OUT, POLICIES, bootstrap_weights, check_lock, development
from .report_field_error_audit import direct_froc
from .train import atomic_json
from .whole_grid_data import normalize, selected_features, statistics


@torch.inference_mode()
def run():
    lock = check_lock()
    spatial_path = OUT / "spatial_lock.json"
    if json.loads(spatial_path.read_text())["pilot_sha256"] != lock:
        raise ValueError("Mismatched spatial and verifier pilots")
    frame = development()
    stats = statistics("cpu")
    states = torch.load(OUT / "verifiers.pt", weights_only=True, map_location="cpu")
    observations, matches = [], {}
    for row in frame.itertuples(index=False):
        labels, eligible = truth_at_tile_centers(row)
        path = OUT / "spatial_predictions" / (row.slide_id + ".npz")
        with h5py.File(row.feature_path) as h, np.load(path) as z:
            if z["lock"].item() != sha256_file(spatial_path):
                raise ValueError("Changed trajectory source")
            grid = h["high_grid_rc"][:]
            for policy in POLICIES:
                for layout in ("base", "spatial"):
                    key = policy + "_" + layout
                    ids = z[key + "_ids"]
                    if len(ids) != len(np.unique(ids)) or len(ids) != len(grid) // 10:
                        raise ValueError("Incorrect high-resolution budget")
                    x = normalize(selected_features(h, ids), "high", stats).float()
                    for arm in ("original", "random_tile", "hard_tile"):
                        logits = torch.nn.functional.linear(x, states[arm]["weight"], states[arm]["bias"]).flatten().numpy()
                        if arm == "original":
                            np.testing.assert_allclose(logits, z[key + "_logits"], rtol=1e-5, atol=1e-5)
                            logits = z[key + "_logits"]
                        peak = peak_indices(grid, ids, logits)
                        match = match_lesions(logits[peak], labels[ids[peak]], eligible)
                        matches[row.slide_id, policy, layout, arm] = match
                        observations.append({"role": row.role, "slide_id": row.slide_id, "policy": policy, "layout": layout,
                                             "detector": arm, "top3": np.mean(np.sort(logits.clip(-18, 18))[-3:])})
    data = pd.DataFrame(observations)
    results, effects = [], []
    pilot = pd.read_csv(OUT / "pilot_summary.csv")
    spatial = pd.read_csv(OUT / "spatial_summary.csv")
    for role, sub in frame.groupby("role"):
        weights = bootstrap_weights(sub.reset_index(drop=True))
        y = sub.stage.eq("micro").to_numpy()
        sampled = {}
        for (policy, layout, arm), g in data.query("role == @role").groupby(["policy", "layout", "detector"]):
            records = [matches[sid, policy, layout, arm] for sid in sub.slide_id]
            inputs = froc_inputs(records)
            curves = froc_weighted(inputs, weights)
            independent = direct_froc([(np.array([-np.inf if s is None else s for s in r["tp"]]),
                                        np.asarray(r["fp"])) for r in records])
            np.testing.assert_allclose(curves[0], independent, atol=1e-7)
            scores = g.set_index("slide_id").loc[sub.slide_id, "top3"].to_numpy()
            result = {"froc": curves.mean(1), "sensitivity_one_fp": curves[:, 2],
                      "top3_auroc": cluster_auc(scores[None], y, weights)}
            if layout == "base" or arm == "original":
                if layout == "base":
                    ref = pilot.query("role == @role and policy == @policy and arm == @arm").iloc[0]
                else:
                    ref = spatial.query("role == @role and policy == @policy and layout == @layout").iloc[0]
                for metric, values in result.items():
                    np.testing.assert_allclose(values[0], ref[metric], atol=1e-6)
            sampled[policy, layout, arm] = result
            results.append({"role": role, "policy": policy, "layout": layout, "detector": arm,
                            **{k: v[0] for k, v in result.items()}})
        pairs = [(("refreshed", "spatial", d), (p, l, d)) for d in ("original", "random_tile", "hard_tile")
                 for p, l in (("refreshed", "base"), ("coarse", "spatial"))]
        pairs.extend([(("refreshed", "spatial", "hard_tile"), ("refreshed", "base", "original")),
                      (("refreshed", "spatial", "hard_tile"), ("refreshed", "spatial", "random_tile"))])
        for a, b in pairs:
            for metric, values in sampled[a].items():
                delta = values - sampled[b][metric]
                lo, hi = np.quantile(delta[1:], [.025, .975])
                effects.append({"role": role, "first": "/".join(a), "second": "/".join(b), "metric": metric,
                                "delta": delta[0], "lower95": lo, "upper95": hi})
    pd.DataFrame(results).to_csv(OUT / "joint_summary.csv", index=False)
    pd.DataFrame(effects).to_csv(OUT / "joint_paired.csv", index=False)
    atomic_json(OUT / "joint_verification.json", {"cases": len(frame), "records": len(data),
                "input_sha256": {p.name: sha256_file(p) for p in (OUT / "combined_protocol.json", OUT / "pilot_lock.json",
                spatial_path)}, "summary_sha256": sha256_file(OUT / "joint_summary.csv"),
                "independent_froc_curves": len(results)})


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        torch.set_num_threads(2)
        run()
