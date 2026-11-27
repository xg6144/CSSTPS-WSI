import hashlib
import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from experiments.features import FeatureSlides, fit_statistics, make_batch, observation_indices


def fake_slide():
    return {"slide_id": "training_case", "label": 1,
            "low_features": torch.randn(4, 768), "high_features": torch.randn(19, 768),
            "low_coordinates": torch.randn(4, 5), "high_coordinates": torch.randn(19, 5),
            "parent_indices": torch.arange(19) % 4}


@pytest.mark.parametrize("budget", [0., .05, .1, .2, 1.])
def test_real_data_batch_has_exact_budget_and_no_target_leakage(budget):
    slide = fake_slide()
    observed, targets = observation_indices(slide, budget, 42, 0, 512)
    assert len(observed) == int(budget * 19)
    assert not set(observed) & set(targets)
    batch, target, audit = make_batch(slide, budget, 42, 0, torch.device("cpu"))
    assert batch.observed_features.shape[1] == audit["budget_limit"]
    assert target.shape[1] == 19 - len(observed)
    torch.testing.assert_close(batch.observed_features[0], slide["high_features"][observed])


def test_observations_are_reproducible_independently_of_model_rng():
    slide = fake_slide()
    first = observation_indices(slide, .2, 42, 3)
    torch.randn(1000)
    np.random.seed(999)
    second = observation_indices(slide, .2, 42, 3)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a, b)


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
