import dataclasses

import pytest
import torch

from pmf import PMFConfig, PredictiveMorphologyField
from pmf.acquisition import ObservationBudget, select_candidates
from pmf.losses import gaussian_feature_nll, masked_feature_mse, masked_patch_bce, masked_pixel_loss
from pmf.segmentation import ObservedROIDecoder
from pmf.smoke import synthetic_batch


@pytest.fixture
def setup_model():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = PMFConfig(low_dim=10, high_dim=12, hidden_dim=32, num_heads=4,
                       num_latents=8, context_layers=1, query_layers=1, query_chunk_size=5)
    model = PredictiveMorphologyField(config)
    model.set_feature_statistics(torch.zeros(10), torch.ones(10), torch.zeros(12), torch.ones(12))
    return model, synthetic_batch(config, torch.device("cpu"))


def test_targets_do_not_receive_gradients_but_context_does(setup_model):
    model, batch = setup_model
    output = model(batch)
    target = torch.randn_like(output.predicted_features, requires_grad=True)
    loss = gaussian_feature_nll(output.predicted_features, output.feature_log_variance, target, output.hidden_query_mask)
    loss.backward()
    assert target.grad is None
    assert model.latents.grad.abs().sum() > 0
    assert torch.isfinite(model.latents.grad).all()
    assert model.variance_head[-1].weight.grad.abs().sum() > 0


def test_query_density_cannot_change_slide_diagnosis(setup_model):
    model, batch = setup_model
    model.eval()
    first = model(batch)
    doubled = dataclasses.replace(
        batch, query_coordinates=batch.query_coordinates.repeat(1, 2, 1),
        query_parent_indices=batch.query_parent_indices.repeat(1, 2),
        query_valid=batch.query_valid.repeat(1, 2),
        query_to_observed=batch.query_to_observed.repeat(1, 2),
    )
    second = model(doubled)
    torch.testing.assert_close(first.slide_logits, second.slide_logits)
    torch.testing.assert_close(first.predicted_features, second.predicted_features[:, :17])


def test_chunking_does_not_change_field_predictions(setup_model):
    model, batch = setup_model
    model.eval()
    chunked = model(batch)
    model.config = dataclasses.replace(model.config, query_chunk_size=100)
    unchunked = model(batch)
    torch.testing.assert_close(chunked.predicted_features, unchunked.predicted_features, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(chunked.field_logits, unchunked.field_logits, atol=2e-6, rtol=1e-5)


def test_observed_field_uses_real_evidence(setup_model):
    model, batch = setup_model
    output = model(batch)
    torch.testing.assert_close(output.field_logits[:, 0], output.observed_patch_logits[:, 0])
    assert output.field_is_observed[:, 0].all()
    assert not output.hidden_query_mask[:, 0].any()
    assert (output.feature_uncertainty[:, 0] == 0).all()


def test_zero_high_resolution_observations_are_supported(setup_model):
    model, batch = setup_model
    batch = dataclasses.replace(batch, observed_features=batch.observed_features[:, :0],
                                observed_coordinates=batch.observed_coordinates[:, :0],
                                observed_parent_indices=batch.observed_parent_indices[:, :0],
                                observed_valid=batch.observed_valid[:, :0], query_to_observed=None)
    output = model(batch)
    assert torch.isfinite(output.slide_logits).all()
    assert output.observed_patch_logits.shape == (2, 0)
    assert output.hidden_query_mask.all()


def test_padding_cannot_change_diagnosis_or_produce_nan(setup_model):
    model, batch = setup_model
    model.eval()
    batch.low_valid[:, -1] = False
    batch.observed_valid[:, -1] = False
    batch.query_valid[:, -1] = False
    batch.observed_parent_indices.clamp_(max=6)
    batch.query_parent_indices.clamp_(max=6)
    # Preserve the mapped observation/query relation after changing parents.
    batch.query_parent_indices[:, 0] = batch.observed_parent_indices[:, 0]
    original = model(batch)
    batch.low_features[:, -1] = torch.nan
    batch.low_coordinates[:, -1] = torch.nan
    batch.observed_features[:, -1] = torch.nan
    batch.observed_coordinates[:, -1] = torch.nan
    batch.query_coordinates[:, -1] = torch.nan
    batch.observed_parent_indices[:, -1] = -500
    batch.query_parent_indices[:, -1] = 500
    batch.query_to_observed[:, -1] = 500
    poisoned = model(batch)
    torch.testing.assert_close(original.slide_logits, poisoned.slide_logits)
    torch.testing.assert_close(original.predicted_features, poisoned.predicted_features)
    assert torch.isfinite(poisoned.field_logits).all()


def test_no_valid_low_resolution_context_is_rejected(setup_model):
    model, batch = setup_model
    batch.low_valid[0] = False
    with pytest.raises(ValueError, match="at least one"):
        model(batch)


def test_mapped_coordinates_must_match_real_observation(setup_model):
    model, batch = setup_model
    batch.query_coordinates[:, 0, 0] += 0.5
    with pytest.raises(ValueError, match="coordinates differ"):
        model(batch)


def test_statistics_must_be_explicit_and_positive():
    config = PMFConfig(low_dim=10, high_dim=12, hidden_dim=32, num_heads=4)
    model = PredictiveMorphologyField(config)
    with pytest.raises(ValueError, match="statistics"):
        model(synthetic_batch(config, torch.device("cpu")))
    with pytest.raises(ValueError, match="positive"):
        model.set_feature_statistics(torch.zeros(10), torch.zeros(10), torch.zeros(12), torch.ones(12))


@pytest.mark.parametrize("loss_function", [gaussian_feature_nll, masked_feature_mse])
def test_unknown_feature_targets_are_ignored(loss_function):
    prediction = torch.randn(2, 3, 4, requires_grad=True)
    target = torch.full_like(prediction, torch.nan)
    valid = torch.zeros(2, 3, dtype=torch.bool)
    args = [prediction, torch.zeros_like(prediction), target, valid] if loss_function is gaussian_feature_nll else [prediction, target, valid]
    loss = loss_function(*args)
    assert loss == 0
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert prediction.grad.abs().sum() == 0


def test_unannotated_patches_do_not_become_negative_examples():
    logits = torch.randn(2, 3, requires_grad=True)
    labels = torch.full((2, 3), -1)
    loss = masked_patch_bce(logits, labels, torch.ones(2, 3, dtype=torch.bool))
    assert loss == 0
    loss.backward()
    assert logits.grad.abs().sum() == 0


def test_budget_cannot_be_exceeded_or_double_charged():
    budget = ObservationBudget(19, 0.1)
    assert budget.limit == 1
    budget.record([5])
    with pytest.raises(ValueError, match="budget exceeded"):
        budget.record([6])
    with pytest.raises(ValueError, match="Duplicate"):
        budget.record([5])
    assert budget.observed == {5}
    assert select_candidates(budget, 100) == []


def test_acquisition_uses_only_remaining_budget_and_unseen_candidates():
    budget = ObservationBudget(10, 0.5)
    budget.record([9])
    selected = select_candidates(budget, 100, method="score", scores=torch.arange(10.))
    assert selected == [8, 7, 6, 5]
    budget.record(selected)
    assert budget.remaining == 0


def test_observed_roi_decoder_and_unknown_pixel_mask():
    decoder = ObservedROIDecoder((4, 8, 16), width=8)
    features = [torch.randn(2, c, s, s) for c, s in [(4, 8), (8, 4), (16, 2)]]
    logits = decoder(features, output_size=(32, 32))
    assert logits.shape == (2, 1, 32, 32)
    targets = torch.full_like(logits, -1)
    result = masked_pixel_loss(logits, targets)
    assert result["total"] == 0
    result["total"].backward()
    assert decoder.output.weight.grad.abs().sum() == 0


def test_positive_and_negative_rois_both_receive_supervision():
    logits = torch.zeros(2, 1, 8, 8, requires_grad=True)
    targets = torch.zeros_like(logits)
    targets[0, :, 2:4, 2:4] = 1
    targets[:, :, 0] = -1
    loss = masked_pixel_loss(logits, targets)["total"]
    loss.backward()
    assert logits.grad[:, :, 0].abs().sum() == 0
    assert logits.grad[0, :, 2:4, 2:4].mean() < 0
    assert logits.grad[1, :, 1:].mean() > 0
