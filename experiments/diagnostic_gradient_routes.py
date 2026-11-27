"""Synthetic autograd audit of the original PMF classification dependency graph."""

import json

import torch

from pmf import PMFConfig, PredictiveMorphologyField
from pmf.encoder import sha256_file
from pmf.smoke import synthetic_batch
from .diagnose_utility import OUTPUT


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = PMFConfig(low_dim=10, high_dim=12, hidden_dim=32, num_heads=4,
                       num_latents=8, context_layers=1, query_layers=1, query_chunk_size=5)
    model = PredictiveMorphologyField(config)
    model.set_feature_statistics(torch.zeros(10), torch.ones(10), torch.zeros(12), torch.ones(12))
    output = model(synthetic_batch(config, torch.device("cpu")))
    torch.nn.functional.binary_cross_entropy_with_logits(output.slide_logits, torch.tensor([0., 1.])).backward()
    groups = {}
    for name in ("low_projection", "context_input", "query_layers", "mean_head", "variance_head", "patch_head", "slide_head"):
        params = [p for n, p in model.named_parameters() if n.startswith(name + ".")]
        groups[name] = {"parameters": sum(p.numel() for p in params),
                        "parameters_with_gradient": sum(p.numel() for p in params if p.grad is not None),
                        "gradient_absolute_sum": sum(float(p.grad.abs().sum()) for p in params if p.grad is not None)}
    assert groups["query_layers"]["parameters_with_gradient"] == groups["mean_head"]["parameters_with_gradient"] == 0
    assert groups["context_input"]["gradient_absolute_sum"] > 0
    result = {"status": "passed", "synthetic_graph_audit_only": True, "groups": groups,
              "original_model_source_sha256": sha256_file("pmf/model.py"), "source_sha256": sha256_file(__file__),
              "interpretation": "Original PMF slide loss reaches shared context but has no direct path through query-specific decoder/mean head. Current utility study freezes feature predictors entirely; neither setting directly trains predicted-query outputs for diagnostic readout."}
    (OUTPUT / "classification_gradient_routes.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
