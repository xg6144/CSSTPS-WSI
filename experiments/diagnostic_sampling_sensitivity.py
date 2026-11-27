"""Check sparse-tumor exposure across three pre-declared occupancy thresholds."""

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
    frame = pd.read_csv(SPLITS / "fit.csv")
    counts, totals = {}, {p: 0 for p in PROTOCOLS}
    for row in frame.itertuples(index=False):
        with h5py.File(row.feature_path, "r") as h:
            stub = {"slide_id": row.slide_id, "parent_indices": torch.from_numpy(h["parent_indices"][:])}
        with np.load(OUTPUT / "mask_labels" / (row.slide_id + ".npz")) as values:
            fraction = values["tumor_fraction"].copy()
        for protocol in PROTOCOLS:
            for epoch in range(EPOCHS):
                _, query, _, _ = select(stub, protocol, OBSERVATION_SEED, epoch, "mechanism_fit")
                totals[protocol] += len(query)
                for threshold in (0., .01, .1):
                    selected = fraction[query] > 0 if threshold == 0 else fraction[query] >= threshold
                    key = (protocol, row.lesion_class, threshold)
                    counts[key] = counts.get(key, 0) + int(selected.sum())
    output = [{"protocol": protocol, "lesion_class": kind, "tumor_occupancy_threshold": threshold,
               "known_tumor_targets": number, "all_targets": totals[protocol],
               "known_tumor_fraction": number / totals[protocol]}
              for (protocol, kind, threshold), number in counts.items()]
    atomic_json(OUTPUT / "sampling_threshold_sensitivity.json", {"status": "complete", "counts": output,
        "source_sha256": sha256_file(__file__), "original_models_updated": False, "official_test_used": False,
        "definition": "threshold0 means any nonzero tumor fraction in the approximately8micron categorical mask; thresholds0.01 and0.1 use >=.",
        "note": "Counts concern annotated tumor only. Unannotated positive-slide areas remain unknown."})
    print(json.dumps([r for r in output if r["lesion_class"] == "micro"]))


if __name__ == "__main__":
    main()
