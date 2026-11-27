"""Compare the two fixed selector controls to PMF with identical lesion and pixel readouts."""

import json

import h5py
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap
from .cam17_cohort import EXTERNAL
from .cam17_score import cluster_auc, truth_at_tile_centers
from .field_controls import DIR
from .field_segmentation_score import tile_counts, whole_truth


def main():
    hashes = json.loads((DIR / "blind_hashes.json").read_text())
    dense_dir = EXTERNAL / "segmentation"
    dense_hashes = json.loads((dense_dir / "blind_hashes.json").read_text())
    reference = json.loads((EXTERNAL / "lesion_matches.json").read_text())["refreshed"]
    base_scores = pd.read_csv(EXTERNAL / "slide_predictions.csv").query(
        "regime == 'mask7' and policy == 'refreshed' and head == 'top3'").set_index("slide_id")
    base_dice = pd.read_csv(dense_dir / "per_slide.csv").query("policy == 'refreshed'").set_index("slide_id")
    frame = pd.read_csv(EXTERNAL / "cohort.csv").sort_values("slide_id")
    if set(hashes) != set(frame.slide_id) or set(dense_hashes) != set(hashes):
        raise ValueError("Incomplete companion or dense task predictions")
    policies = ("coarse", "no_morphology")
    matches = {p: [] for p in policies}
    data = []
    for row in frame.itertuples(index=False):
        source = DIR / "blind" / (row.slide_id + ".json")
        dense = dense_dir / "blind" / (row.slide_id + ".npy")
        if sha256_file(source) != hashes[row.slide_id] or sha256_file(dense) != dense_hashes[row.slide_id]:
            raise ValueError("Locked predictions changed")
        labels, eligible = truth_at_tile_centers(row)
        with h5py.File(row.feature_path) as h:
            meta = json.loads(h.attrs["metadata_json"])
            grid = h["high_grid_rc"][:]
        truth, _ = whole_truth(row, meta)
        pred, _, tp = tile_counts(np.load(dense, allow_pickle=False), grid, truth, (meta["height_um"], meta["width_um"]))
        total = truth.sum() if truth is not None else 0
        control = json.loads(source.read_text())
        if control["lock"] != sha256_file(DIR / "lock.json"):
            raise ValueError("Companion model changed")
        for policy, saved in control["predictions"].items():
            matches[policy].append(match_lesions(saved["scores"], labels[saved["ids"]], eligible))
            ids = saved["acquired"]
            dice = 2 * tp[ids].sum() / (total + pred[ids].sum()) if total else np.nan
            data.append({"slide_id": row.slide_id, "policy": policy, "top3": saved["top3"], "whole_dice": dice})
    data = pd.DataFrame(data)
    data.to_csv(DIR / "per_slide.csv", index=False)
    weights = patient_bootstrap(frame.subject, frame.center)
    weights = np.vstack([np.ones((1, len(frame)), dtype=np.float32), weights])
    y = frame.stage.eq("micro").to_numpy()
    def summarize(rows, scores, dice):
        w = weights[:, y]
        with np.errstate(invalid="ignore", divide="ignore"):
            sampled_dice = (w @ dice[y]) / w.sum(1)
        return {"froc": froc_weighted(froc_inputs(rows), weights).mean(1),
                "auroc": cluster_auc(scores[None], y, weights), "whole_dice": sampled_dice}

    ids = frame.slide_id
    central = summarize(reference, base_scores.loc[ids, "logit"].to_numpy(), base_dice.loc[ids, "whole_dice"].to_numpy())
    records = []
    for policy in policies:
        group = data[data.policy.eq(policy)].set_index("slide_id").loc[ids]
        comparison = summarize(matches[policy], group.top3.to_numpy(), group.whole_dice.to_numpy())
        for measure, values in central.items():
            effect = values - comparison[measure]
            records.append({"measure": measure, "control": policy, "pmf": values[0], "comparator": comparison[measure][0],
                            "delta": effect[0], "lower95": np.nanquantile(effect[1:], .025),
                            "upper95": np.nanquantile(effect[1:], .975)})
    pd.DataFrame(records).to_csv(DIR / "paired.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
