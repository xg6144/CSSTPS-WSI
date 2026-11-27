"""Count mask-positive targets in the exact50-epoch historical MSE sampler."""

import json

import h5py
import numpy as np
import pandas as pd
import torch

from pmf.encoder import sha256_file
from .diagnose_utility import OUTPUT
from .mechanism import EPOCHS, OBSERVATION_SEED, SPLITS
from .mechanism_data import select
from .train import atomic_json
from .utility_data import PROTOCOLS


def main():
    assert not (OUTPUT / "mse_training_exposure.csv").exists()
    frame = pd.read_csv(SPLITS / "fit.csv")
    rows = []
    for record in frame.itertuples(index=False):
        with h5py.File(record.feature_path, "r") as h:
            stub = {"slide_id": record.slide_id, "parent_indices": torch.from_numpy(h["parent_indices"][:])}
        with np.load(OUTPUT / "mask_labels" / (record.slide_id + ".npz")) as stored:
            label = stored["diagnostic_label"].copy()
        for protocol in PROTOCOLS:
            for epoch in range(EPOCHS):
                observed, query, _, _ = select(stub, protocol, OBSERVATION_SEED, epoch, "mechanism_fit")
                selected = label[query]
                rows.append({"protocol": protocol, "slide_id": record.slide_id, "lesion_class": record.lesion_class,
                             "epoch": epoch + 1, "query_count": len(query),
                             "tumor_queries": int((selected == 1).sum()),
                             "conservative_normal_queries": int((selected == 0).sum()),
                             "unknown_queries": int((selected < 0).sum()),
                             "tumor_query_fraction": float((selected == 1).mean()),
                             "observed_tumor_tiles": int((label[observed] == 1).sum())})
    data = pd.DataFrame(rows)
    data.to_csv(OUTPUT / "mse_training_exposure.csv", index=False)
    summary = []
    for protocol in PROTOCOLS:
        group = data[data.protocol == protocol]
        total = int(group.query_count.sum())
        for kind in ("micro", "macro", "negative"):
            part = group[group.lesion_class == kind]
            summary.append({"protocol": protocol, "lesion_class": kind,
                            "all_training_query_exposures": total,
                            "class_query_exposures": int(part.query_count.sum()),
                            "known_tumor_query_exposures": int(part.tumor_queries.sum()),
                            "known_tumor_share_of_all_query_exposures": float(part.tumor_queries.sum() / total),
                            "slide_balanced_loss_fraction_for_known_tumor": float(part.tumor_query_fraction.sum() / len(group))})
    atomic_json(OUTPUT / "mse_training_exposure_summary.json", {"status": "complete", "epochs": EPOCHS,
        "fit_slides": len(frame), "counts": summary, "official_test_used": False,
        "pixel_masks_used_for_posthoc_diagnostics": True, "source_sha256": sha256_file(__file__),
        "note": "Exact historical phase/epoch sampling, not an extrapolation of the fixed classification view. Each inherited/refinement50epoch phase replays this schedule; exposure proportions remain the same.",
        "unannotated_regions_are_not_called_background": True})


if __name__ == "__main__":
    main()
