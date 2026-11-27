import numpy as np
import pytest
import torch

from experiments.mechanism_data import make_prediction_batch, select
from pmf import PMFConfig
from pmf.prediction import ConditionalFeaturePredictor, LocalFeaturePredictor


def sample_slide():
    torch.set_num_threads(2)
    torch.manual_seed(17)
    parents = torch.repeat_interleave(torch.arange(6), torch.tensor([1, 3, 16, 7, 12, 2]))
    return {"slide_id": "mechanism_case", "parent_indices": parents,
            "low_features": torch.randn(6, 12), "high_features": torch.randn(len(parents), 12),
            "low_coordinates": torch.randn(6, 5), "high_coordinates": torch.randn(len(parents), 5)}


def stats():
    return {"low_mean": torch.zeros(12), "low_std": torch.ones(12),
            "high_mean": torch.zeros(12), "high_std": torch.ones(12)}


@pytest.mark.parametrize("budget", [0., .05, .2, .8])
def test_parent_blocking_obeys_tile_budget_and_never_splits_a_parent(budget):
    slide = sample_slide()
    observed, query, siblings, audit = select(slide, "parent_blocked", 42, 0, "holdout", budget, 512)
    parents = slide["parent_indices"].numpy()
    assert len(observed) <= int(budget * len(parents))
    assert audit["unused_budget"] == int(budget * len(parents)) - len(observed)
    assert not siblings.any()
    assert not set(parents[observed]) & set(parents[query])
    for parent in set(parents[observed]):
        assert set(np.flatnonzero(parents == parent)) <= set(observed)


def test_selection_is_paired_across_model_rng_and_keeps_full_low_slide():
    slide = sample_slide()
    first = select(slide, "scattered", 42, 0, "holdout")
    torch.randn(200)
    second = select(slide, "scattered", 42, 0, "holdout")
    assert first[-1] == second[-1]
    scattered = make_prediction_batch(slide, first, stats(), "cpu")[0]
    blocked = make_prediction_batch(slide, select(slide, "parent_blocked", 42, 0, "holdout"), stats(), "cpu")[0]
    torch.testing.assert_close(scattered["low"], blocked["low"])
    torch.testing.assert_close(scattered["low_coordinates"], blocked["low_coordinates"])


def test_hidden_high_features_never_enter_any_prediction_input():
    slide = sample_slide()
    selection = select(slide, "scattered", 42, 0, "holdout")
    before, target_before, _, _ = make_prediction_batch(slide, selection, stats(), "cpu")
    slide["high_features"][selection[1]] += 100.
    after, target_after, _, _ = make_prediction_batch(slide, selection, stats(), "cpu")
    for name in before:
        torch.testing.assert_close(before[name], after[name])
    assert not torch.equal(target_before, target_after)
    assert target_after.requires_grad is False


def test_sibling_pool_uses_only_actual_observations_and_zero_for_missing_parent():
    slide = sample_slide()
    selection = select(slide, "scattered", 42, 0, "holdout")
    batch, _, _, _ = make_prediction_batch(slide, selection, stats(), "cpu")
    observed, query = selection[:2]
    for i, q in enumerate(query):
        same = observed[slide["parent_indices"][observed].numpy() == slide["parent_indices"][q].item()]
        expected = slide["high_features"][same].mean(0) if len(same) else torch.zeros(12)
        torch.testing.assert_close(batch["sibling_mean"][0, i], expected)


def tiny_config():
    return PMFConfig(low_dim=12, high_dim=12, hidden_dim=32, num_heads=4,
                     num_latents=8, context_layers=1, query_layers=1, fourier_bands=2)


def test_geometry_free_predictor_is_invariant_to_coordinate_values():
    slide = sample_slide()
    batch, _, _, _ = make_prediction_batch(slide, select(slide, "scattered", 42, 0, "holdout"), stats(), "cpu")
    model = ConditionalFeaturePredictor(False, tiny_config()).eval()
    original = model(batch)
    changed = dict(batch)
    for name in ("low_coordinates", "observed_coordinates", "query_coordinates"):
        changed[name] = torch.randn_like(batch[name]) * 10
    torch.testing.assert_close(original, model(changed))


def test_context_predictor_has_no_classifier_and_backpropagates_only_prediction():
    slide = sample_slide()
    batch, target, _, _ = make_prediction_batch(slide, select(slide, "parent_blocked", 42, 0, "holdout"), stats(), "cpu")
    model = ConditionalFeaturePredictor(True, tiny_config())
    assert not any("variance" in name or "slide_head" in name or "patch_head" in name for name, _ in model.named_parameters())
    loss = (model(batch) - target).square().mean()
    loss.backward()
    assert model.context_input.attention.in_proj_weight.grad.abs().sum() > 0
    assert model.mean_head[-1].weight.grad.abs().sum() > 0


def test_local_parent_control_cannot_use_high_observations():
    slide = sample_slide()
    batch, _, _, _ = make_prediction_batch(slide, select(slide, "scattered", 42, 0, "holdout"), stats(), "cpu")
    model = LocalFeaturePredictor("parent", dimension=12, hidden=24).eval()
    original = model(batch)
    changed = dict(batch, observed=torch.randn_like(batch["observed"]),
                   sibling_mean=torch.randn_like(batch["sibling_mean"]))
    torch.testing.assert_close(original, model(changed))


def test_coordinate_arms_start_with_identical_non_coordinate_weights():
    torch.manual_seed(42)
    spatial = ConditionalFeaturePredictor(True, tiny_config())
    torch.manual_seed(42)
    no_xy = ConditionalFeaturePredictor(False, tiny_config())
    for name, tensor in spatial.state_dict().items():
        torch.testing.assert_close(tensor, no_xy.state_dict()[name])
