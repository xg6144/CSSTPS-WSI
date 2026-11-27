from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.features import FeatureSlides
from experiments.train import load_pretrain_checkpoint, save_checkpoint, train_phase
from pmf import PMFConfig, PredictiveMorphologyField


def tiny_model():
    torch.set_num_threads(2)
    config = PMFConfig(low_dim=10, high_dim=12, hidden_dim=16, num_heads=4,
                       num_latents=4, context_layers=1, query_layers=1, fourier_bands=1)
    model = PredictiveMorphologyField(config)
    model.set_feature_statistics(torch.zeros(10), torch.ones(10), torch.zeros(12), torch.ones(12))
    return model


@pytest.mark.parametrize("corruption", [None, "seed", "statistics", "phase"])
def test_checkpoint_reuse_requires_same_data_initialization_and_pretrain_phase(tmp_path, corruption):
    source = tiny_model()
    target = tiny_model()
    specification = {"scope": "full", "variant": "mse", "budget": .2, "seed": 42,
                     "observation_seed": 20261116, "target_queries": 8,
                     "train_manifest_sha256": "training_split", "validation_manifest_sha256": "validation_split",
                     "model": asdict(source.config), "official_test_used": False,
                     "supervision": "slide labels only; no masks"}
    expected = dict(specification)
    metadata = {"phase": "pretrain", "epoch": 3}
    if corruption == "seed":
        specification["seed"] = 123
    elif corruption == "statistics":
        source.high_mean.fill_(1.)
    elif corruption == "phase":
        metadata["phase"] = "finetune"
    (tmp_path / "experiment.json").write_text(json.dumps(specification))
    (tmp_path / "results.json").write_text(json.dumps({"status": "complete", "phases": {
        "pretrain": {"best_epoch": 3, "seconds": 10.}}}))
    path = tmp_path / "pretrain_best.pt"
    save_checkpoint(path, source, source.config, metadata)
    if corruption:
        with pytest.raises(ValueError):
            load_pretrain_checkpoint(target, path, expected)
    else:
        provenance = load_pretrain_checkpoint(target, path, expected)
        assert len(provenance["checkpoint_sha256"]) == 64
        for name, value in source.state_dict().items():
            torch.testing.assert_close(target.state_dict()[name], value)


@pytest.mark.parametrize("weight", [0., .1])
def test_finetune_switch_changes_only_auxiliary_training_path(tmp_path, weight):
    torch.manual_seed(42)
    model = tiny_model()
    data = FeatureSlides.__new__(FeatureSlides)
    data.slides = [{"slide_id": f"case_{label}", "label": label,
                    "low_features": torch.randn(4, 10), "high_features": torch.randn(19, 12),
                    "low_coordinates": torch.randn(4, 5), "high_coordinates": torch.randn(19, 5),
                    "parent_indices": torch.arange(19) % 4} for label in [0, 1]]
    before_predictor = model.mean_head[-1].weight.detach().clone()
    before_classifier = model.slide_head[-1].weight.detach().clone()
    args = SimpleNamespace(lr=3e-4, seed=42, variant="mse", budget=.2, observation_seed=20261116,
                           target_queries=8, finetune_prediction_weight=weight, accumulate=2, patience=10)
    train_phase(model, data, data, model.config, args, torch.device("cpu"), tmp_path, "finetune", 1)
    assert not torch.equal(before_classifier, model.slide_head[-1].weight)
    assert torch.equal(before_predictor, model.mean_head[-1].weight) == (weight == 0.)
    state = json.loads((tmp_path / "state.json").read_text())
    assert state["prediction_loss_active"] == (weight > 0.)
