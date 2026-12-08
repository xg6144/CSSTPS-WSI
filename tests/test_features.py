"""Feature caches: manifest checks, fit-only statistics and selective HDF5 reads."""

import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from experiments.common import selected_features
from experiments.prepare_fit_holdout_split import FeatureSlides, fit_statistics


def fake_slide():
    return {"slide_id": "training_case", "label": 1,
            "low_features": torch.randn(4, 768), "high_features": torch.randn(19, 768),
            "low_coordinates": torch.randn(4, 5), "high_coordinates": torch.randn(19, 5),
            "parent_indices": torch.arange(19) % 4}


def test_feature_loader_rejects_official_test_manifest(tmp_path):
    path = tmp_path / "forbidden.csv"
    pd.DataFrame([{"official_split": "test", "feature_path": "unused"}]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="test data"):
        FeatureSlides(path)


def test_statistics_are_fitted_only_on_supplied_training_slides(tmp_path):
    cache = tmp_path / "train.h5"
    with h5py.File(cache, "w") as f:
        f.attrs["complete"] = True
        f.attrs["encoder_sha256"] = "fixed_checkpoint"
        for name, value in fake_slide().items():
            if isinstance(value, torch.Tensor):
                if "features" in name:
                    value = torch.full_like(value, 3.)
                f.create_dataset(name, data=value.numpy())
    path = tmp_path / "train.csv"
    pd.DataFrame([{"official_split": "development", "feature_path": str(cache),
                   "slide_id": "train", "binary_label": 1}]).to_csv(path, index=False)
    data = FeatureSlides(path)
    stats = fit_statistics(data, tmp_path / "statistics")
    torch.testing.assert_close(stats["high_mean"], torch.full((768,), 3.))
    assert (stats["high_std"] > 0).all()
    metadata = json.loads((tmp_path / "statistics.json").read_text())
    assert metadata["included_slides"] == ["train"]
    assert metadata["validation_included"] is False


@pytest.mark.parametrize("chunked", [False, True])
def test_selective_hdf5_preserves_read_order_and_rejects_duplicate_rows(tmp_path, chunked):
    values = np.arange(80, dtype=np.float16).reshape(20, 4)
    with h5py.File(tmp_path / "features.h5", "w") as h:
        h.create_dataset("high_features", data=values, chunks=(5, 4) if chunked else None)
    with h5py.File(tmp_path / "features.h5") as h:
        np.testing.assert_array_equal(selected_features(h, [17, 1, 4]), values[[17, 1, 4]])
        with pytest.raises(ValueError):
            selected_features(h, [3, 3])
        with pytest.raises(IndexError):
            selected_features(h, [-1])
