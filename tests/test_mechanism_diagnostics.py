import torch

from experiments.diagnose_mechanism import group_decomposition, output_support, project
from pmf import PMFConfig
from pmf.prediction import ConditionalFeaturePredictor


def test_within_between_error_decomposition_handles_unequal_parent_sizes():
    torch.manual_seed(42)
    parents = torch.tensor([0, 0, 0, 1, 1, 2])
    target = torch.randn(6, 11)
    prediction = torch.randn(6, 11)
    result = group_decomposition(prediction, target, parents)
    assert abs(result["mse"] - result["between_parent_mse"] - result["within_parent_mse"]) < 1e-6


def test_constant_per_parent_predictor_has_no_within_parent_variation():
    parents = torch.tensor([0, 0, 1, 1, 1])
    target = torch.randn(5, 11)
    prediction = torch.randn(2, 11)[parents]
    result = group_decomposition(prediction, target, parents)
    assert result["predicted_within_parent_variance"] < 1e-12
    assert abs(result["within_parent_mse"] - result["target_within_parent_variance"]) < 1e-6


def test_layernorm_readout_affine_support_and_target_oracle_bound():
    config = PMFConfig(low_dim=12, high_dim=40, hidden_dim=16, num_heads=4,
                       num_latents=4, context_layers=1, query_layers=1)
    model = ConditionalFeaturePredictor(True, config)
    basis, offset, rank = output_support(model)
    assert rank <= config.hidden_dim - 1
    with torch.no_grad():
        prediction = model.mean_head(torch.randn(25, config.hidden_dim))
        target = torch.randn_like(prediction)
        torch.testing.assert_close(project(prediction, basis, offset), prediction, atol=2e-6, rtol=2e-5)
        oracle = project(target, basis, offset)
        assert (oracle-target).square().mean() <= (prediction-target).square().mean() + 1e-6
