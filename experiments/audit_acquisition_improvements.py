"""Read-only development audit of acquisition precision and search bottlenecks.

This does not train a model, select a checkpoint, or estimate clinical detection.
Masks are used only after acquisition orders have been fixed, for diagnostics.
Run once with: python -m experiments.audit_acquisition_improvements
"""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
import torch

from pmf.encoder import sha256_file
from pmf.evidence_decoder import WeakPatchTeacher
from pmf.utility import UtilityAttentionClassifier
from .acquisition_data import EXTRA_TILES, OUTPUT as ACQUISITION, slide_seed
from .evidence_data import PROTOCOL
from .mechanism import OBSERVATION_SEED, ROOT, SPLITS
from .mechanism_data import select
from .train import atomic_json
from .utility import HEAD
from .utility_data import shared_index


OUTPUT = ROOT / "runs/experiments/acquisition_improvement_audit_v1"
DIAGNOSTICS = ROOT / "runs/experiments/utility_diagnostics_v1"


def rank_order(values):
    return np.argsort(-values, kind="stable")


def rho(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def warm_coverage(coordinates, observed_coordinates, budget):
    """Farthest-first initialized with observations, not an empty reference set."""
    xy = np.asarray(coordinates, dtype=float)
    distance = cKDTree(observed_coordinates).query(xy)[0] ** 2
    chosen = []
    for _ in range(min(budget, len(xy))):
        current = int(np.argmax(distance))
        chosen.append(current)
        distance = np.minimum(distance, ((xy - xy[current]) ** 2).sum(1))
        distance[chosen] = -np.inf
    result = np.asarray(chosen, dtype=np.int64)
    assert len(np.unique(result)) == len(result)
    return result


def summarize_precision(frame):
    result = {}
    for role, rows in frame.groupby("role", sort=False):
        n = int(rows.queries.sum())
        result[role] = {
            "slides": len(rows), "queries": n,
            "bf16_zero_variance_fraction": float(rows.bf16_zero_variance.sum() / n),
            "fp32_zero_variance_fraction": float(rows.fp32_zero_variance.sum() / n),
            "uncertainty_top128_overlap_fraction_mean": float(rows.uncertainty_top128_overlap.mean()),
            "risk_top128_overlap_fraction_mean": float(rows.risk_top128_overlap.mean()),
            "uncertainty_rank_correlation_mean": float(rows.uncertainty_rank_correlation.mean()),
            "bf16_uncertainty_vs_feature_error_spearman_mean": float(rows.bf16_vs_mse.mean()),
            "fp32_uncertainty_vs_feature_error_spearman_mean": float(rows.fp32_vs_mse.mean()),
            "bf16_uncertainty_vs_teacher_probability_error_spearman_mean": float(rows.bf16_vs_teacher_error.mean()),
            "fp32_uncertainty_vs_teacher_probability_error_spearman_mean": float(rows.fp32_vs_teacher_error.mean()),
        }
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(exist_ok=False)
    source_meta = json.loads((ACQUISITION / "cache_index.json").read_text())
    assert sha256_file(ACQUISITION / "cache.pt") == source_meta["cache_sha256"]
    cache = torch.load(ACQUISITION / "cache.pt", weights_only=True, map_location="cpu")
    predictions = []
    for row in source_meta["source_predictions"]:
        assert sha256_file(row["path"]) == row["sha256"]
        predictions.append(torch.load(row["path"], weights_only=True, map_location="cpu")["predictions"])
    initial_path = ROOT / "runs/experiments/evidence_decoder_v1/cache/initial.pt"
    teacher = WeakPatchTeacher(UtilityAttentionClassifier(**HEAD)).eval()
    teacher.load_state_dict(torch.load(initial_path, weights_only=True, map_location="cpu")["teacher"])
    teacher_sha = sha256_file(initial_path)
    atomic_json(OUTPUT / "protocol.json", {
        "status": "started", "script_sha256": sha256_file(__file__),
        "source_cache_sha256": source_meta["cache_sha256"],
        "teacher_container_sha256": teacher_sha,
        "source_predictions": source_meta["source_predictions"],
        "purpose": "Exploratory diagnosis of existing 172 fit / 44 development slides; no training or checkpoint selection",
        "official_test_used": False, "new_model_training_runs": 0,
        "candidate_ceiling_thresholds": [0.01, 0.1],
        "primary_occupancy_threshold": 0.1, "acquired_tiles": EXTRA_TILES,
        "candidate_pool": "Same fixed <=512 hidden queries as existing pilot",
        "fp32_change": "Frozen weak teacher linear layers run in float32; all source predicted features unchanged (float16 cache)",
        "new_coverage": "Diagnostic warm-start farthest-first using initially observed tile positions",
        "masks": "Posthoc diagnostic outcomes only, never supplied to selection functions",
        "risk_interpretation": "Uncalibrated weak teacher probability; neither variance nor risk is a certified miss probability",
    })
    precision, ceilings, discoveries, coverage = [], [], [], []
    replay_count, max_replay_error = 0, 0.
    index = shared_index()
    for role in ("fit", "holdout"):
        manifest = pd.read_csv(SPLITS / f"{role}.csv").set_index("slide_id")
        for row in index["protocols"][PROTOCOL][role]:
            sid = row["slide_id"]
            assert sid in manifest.index and not sid.startswith("test_")
            payload = torch.load(row["bundle"], weights_only=True, map_location="cpu")
            q = payload["query_indices"].numpy()
            source_features = [p[sid][None] for p in predictions]
            with torch.autocast("cpu", dtype=torch.bfloat16):
                old_prob = torch.stack([teacher(x)[0].sigmoid() for x in source_features])
            bf_risk = old_prob.mean(0).numpy()
            bf_variance = old_prob.var(0, unbiased=False).numpy()
            for key, value in (("risk", bf_risk), ("uncertainty", bf_variance)):
                expected = cache["scores"][sid][key].numpy()
                np.testing.assert_array_equal(value, expected)
                max_replay_error = max(max_replay_error, float(np.max(np.abs(value - expected))))
            replay_count += 1
            new_prob = torch.stack([teacher(x)[0].sigmoid() for x in source_features])
            fp_risk, fp_variance = new_prob.mean(0).numpy(), new_prob.var(0, unbiased=False).numpy()
            actual = payload["oracle_query"].float()
            actual_teacher = teacher(actual)[0].sigmoid().numpy()
            ensemble = cache["predictions"][sid][None].float()
            mse = (ensemble - actual).square().mean(-1)[0].numpy()
            teacher_error = (actual_teacher - fp_risk) ** 2
            bf_top = rank_order(bf_variance)[:EXTRA_TILES]
            fp_top = rank_order(fp_variance)[:EXTRA_TILES]
            n = len(fp_top)
            precision.append({"slide_id": sid, "role": role, "lesion_class": row["lesion_class"],
                "queries": len(q), "bf16_zero_variance": int((bf_variance == 0).sum()),
                "fp32_zero_variance": int((fp_variance == 0).sum()),
                "uncertainty_top128_overlap": len(set(bf_top) & set(fp_top)) / n,
                "risk_top128_overlap": len(set(rank_order(bf_risk)[:n]) & set(rank_order(fp_risk)[:n])) / n,
                "uncertainty_rank_correlation": rho(bf_variance, fp_variance),
                "bf16_vs_mse": rho(bf_variance, mse), "fp32_vs_mse": rho(fp_variance, mse),
                "bf16_vs_teacher_error": rho(bf_variance, teacher_error),
                "fp32_vs_teacher_error": rho(fp_variance, teacher_error),
                "risk_uncertainty_top128_overlap": len(set(rank_order(bf_risk)[:n]) & set(bf_top)) / n})

            with h5py.File(manifest.loc[sid, "feature_path"], "r") as features:
                parents = torch.from_numpy(features["parent_indices"][:])
                xy = features["high_coordinates"][:, :2].astype(float)
            observed, selected_query, _, audit = select({"slide_id": sid, "parent_indices": parents},
                PROTOCOL, OBSERVATION_SEED, 0, f"mechanism_{role}")
            assert audit == row["audit"]
            np.testing.assert_array_equal(q, selected_query)
            np.testing.assert_array_equal(xy[q].astype(np.float32), cache["scores"][sid]["coordinates"].numpy())
            remaining = np.ones(len(parents), dtype=bool)
            remaining[observed] = False
            # All alternative orders are fixed before opening the mask outcome file.
            orders = {policy: values[sid][:n].numpy() for policy, values in cache["orders"].items()}
            orders["fp32_uncertainty"] = fp_top
            orders["fp32_risk"] = rank_order(fp_risk)[:n]
            orders["warm_coverage"] = warm_coverage(xy[q], xy[observed], n)
            initial_distance = cKDTree(xy[observed]).query(xy[q])[0]
            for policy, selected in orders.items():
                assert len(selected) == n and len(np.unique(selected)) == n
                after_distance = cKDTree(np.concatenate((xy[observed], xy[q[selected]]))).query(xy[q])[0]
                coverage.append({"slide_id": sid, "role": role, "policy": policy,
                    "new_tile_initial_distance_mean": float(initial_distance[selected].mean()),
                    "candidate_nearest_observation_p95_after": float(np.quantile(after_distance, .95)),
                    "candidate_nearest_observation_max_after": float(after_distance.max()),
                    "distinct_new_parents": len(np.unique(parents.numpy()[q[selected]]))})
            with np.load(DIAGNOSTICS / "mask_labels" / (sid + ".npz")) as labels:
                fractions = labels["tumor_fraction"].copy()
            for threshold in (.01, .1):
                tumor = fractions >= threshold
                initial = bool(tumor[observed].any())
                ceilings.append({"slide_id": sid, "role": role, "lesion_class": row["lesion_class"],
                    "label": row["label"], "threshold": threshold, "total_tiles": len(parents),
                    "initial_tiles": len(observed), "hidden_tiles": int(remaining.sum()), "query_tiles": len(q),
                    "query_fraction_of_hidden": len(q) / remaining.sum(),
                    "initial_annotated_tumor_seen": initial, "all_tissue_annotated_tumor_seen": bool(tumor.any()),
                    "query_annotated_tumor_seen": bool(tumor[q].any()),
                    "candidate_can_rescue_initial_miss": bool(not initial and tumor[q].any()),
                    "full_pool_can_rescue_initial_miss": bool(not initial and tumor[remaining].any()),
                    "annotated_tumor_tiles_full": int(tumor.sum()),
                    "annotated_tumor_tiles_query": int(tumor[q].sum())})
            tumor = fractions >= .1
            for policy, selected in orders.items():
                discoveries.append({"slide_id": sid, "role": role, "lesion_class": row["lesion_class"],
                    "label": row["label"], "policy": policy, "acquired_tiles": n,
                    "initial_positive_tiles": int(tumor[observed].sum()),
                    "candidate_positive_tiles": int(tumor[q].sum()),
                    "acquired_positive_tiles": int(tumor[q[selected]].sum()),
                    "annotated_tumor_seen_after": bool(tumor[observed].any() or tumor[q[selected]].any())})
        print(json.dumps({"completed_role": role, "rows": len(precision)}), flush=True)

    precision, ceilings = pd.DataFrame(precision), pd.DataFrame(ceilings)
    discoveries, coverage = pd.DataFrame(discoveries), pd.DataFrame(coverage)
    precision.to_csv(OUTPUT / "precision_by_slide.csv", index=False)
    ceilings.to_csv(OUTPUT / "candidate_ceiling_by_slide.csv", index=False)
    discoveries.to_csv(OUTPUT / "diagnostic_discovery_by_slide.csv", index=False)
    coverage.to_csv(OUTPUT / "spatial_coverage_by_slide.csv", index=False)
    # Reproduce the prior pilot's published diagnostic counts, not a new classifier.
    old = pd.read_csv(ACQUISITION / "fixed_policy_discovery.csv")
    checked = 0
    for row in old.itertuples():
        if row.policy == "none":
            continue
        found = discoveries[(discoveries.role == "holdout") & (discoveries.slide_id == row.slide_id) &
                            (discoveries.policy == row.policy)].iloc[0]
        assert bool(found.annotated_tumor_seen_after) == bool(row.annotated_tumor_seen_after)
        assert int(found.acquired_positive_tiles) == row.acquired_positive_tiles
        checked += 1
    summaries = []
    for (role, threshold, kind), group in ceilings.groupby(["role", "threshold", "lesion_class"]):
        summaries.append({"role": role, "threshold": threshold, "lesion_class": kind,
            "slides": len(group), "initial_tumor_seen": int(group.initial_annotated_tumor_seen.sum()),
            "query_can_rescue_initial_miss": int(group.candidate_can_rescue_initial_miss.sum()),
            "full_pool_can_rescue_initial_miss": int(group.full_pool_can_rescue_initial_miss.sum()),
            "all_tissue_tumor_seen": int(group.all_tissue_annotated_tumor_seen.sum()),
            "query_fraction_hidden_median": float(group.query_fraction_of_hidden.median())})
    discovery_summary = []
    for (role, kind, policy), group in discoveries.groupby(["role", "lesion_class", "policy"]):
        discovery_summary.append({"role": role, "lesion_class": kind, "policy": policy,
            "slides": len(group), "annotated_tumor_seen_after": int(group.annotated_tumor_seen_after.sum()),
            "acquired_positive_tiles": int(group.acquired_positive_tiles.sum())})
    pd.DataFrame(summaries).to_csv(OUTPUT / "candidate_ceiling_summary.csv", index=False)
    pd.DataFrame(discovery_summary).to_csv(OUTPUT / "diagnostic_discovery_summary.csv", index=False)
    final = {"status": "complete", "precision": summarize_precision(precision),
        "candidate_ceiling": summaries, "diagnostic_discovery": discovery_summary,
        "exact_original_score_replays": replay_count, "maximum_original_score_error": max_replay_error,
        "prior_diagnostic_outcomes_reproduced": checked, "model_training_runs": 0,
        "clinical_detection_or_froc": False, "official_test_used": False,
        "generalization_claim": False,
        "caveats": ["The same development slides have already informed prior research choices.",
                    "Fewer zero variances does not establish better uncertainty calibration or model accuracy.",
                    "All precision comparisons use identical source features and fixed teacher weights.",
                    "Occupancy counts refer to known coarse annotations, not lesion detection or segmentation.",
                    "Warm coverage is a posthoc diagnostic proposal, not an independently validated policy."]}
    atomic_json(OUTPUT / "findings.json", final)
    print(json.dumps({"precision": final["precision"], "candidate_ceiling": summaries,
                      "verification": {"original_scores": replay_count, "prior_outcomes": checked}}, indent=2))


if __name__ == "__main__":
    main()
