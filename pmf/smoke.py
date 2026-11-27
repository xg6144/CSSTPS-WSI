"""Synthetic forward/backward validation; never loads the real WSI dataset."""

import argparse
import dataclasses
import json
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

from .model import PMFBatch, PMFConfig, PredictiveMorphologyField
from .losses import gaussian_feature_nll, masked_patch_bce, masked_pixel_loss
from .segmentation import ObservedROIDecoder


def synthetic_batch(config: PMFConfig, device: torch.device, batch_size: int = 2) -> PMFBatch:
    b, nl, no, nq = batch_size, 8, 6, 17
    low_coords = torch.rand(b, nl, 5, device=device)
    low_coords[..., :2] = low_coords[..., :2] * 2 - 1
    low_coords[..., 2:] = 2  # MPP=2.0; field of view=512um
    obs_parent = torch.randint(nl, (b, no), device=device)
    query_parent = torch.randint(nl, (b, nq), device=device)
    obs_coords = low_coords.gather(1, obs_parent[..., None].expand(-1, -1, 5)).clone()
    obs_coords[..., :2] += 0.05 * torch.rand(b, no, 2, device=device)
    obs_coords[..., 2:] = 0  # MPP=0.5; field of view=128um
    query_coords = low_coords.gather(1, query_parent[..., None].expand(-1, -1, 5)).clone()
    query_coords[..., :2] += 0.05 * torch.rand(b, nq, 2, device=device)
    query_coords[..., 2:] = 0
    query_coords[:, 0] = obs_coords[:, 0]
    query_parent[:, 0] = obs_parent[:, 0]
    mapping = torch.full((b, nq), -1, dtype=torch.long, device=device)
    mapping[:, 0] = 0
    return PMFBatch(
        low_features=torch.randn(b, nl, config.low_dim, device=device),
        low_coordinates=low_coords,
        observed_features=torch.randn(b, no, config.high_dim, device=device),
        observed_coordinates=obs_coords,
        observed_parent_indices=obs_parent,
        query_coordinates=query_coords,
        query_parent_indices=query_parent,
        low_valid=torch.ones(b, nl, dtype=torch.bool, device=device),
        observed_valid=torch.ones(b, no, dtype=torch.bool, device=device),
        query_valid=torch.ones(b, nq, dtype=torch.bool, device=device),
        query_to_observed=mapping,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pmf_v0.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--with-roi-decoder", action="store_true")
    parser.add_argument("--output", default="runs/pmf_smoke.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    config = PMFConfig(**yaml.safe_load(Path(args.config).read_text())["model"])
    device = torch.device(args.device)
    model = PredictiveMorphologyField(config).to(device)
    model.set_feature_statistics(torch.zeros(config.low_dim), torch.ones(config.low_dim),
                                 torch.zeros(config.high_dim), torch.ones(config.high_dim))
    batch = synthetic_batch(config, device)
    targets = torch.randn(2, 17, config.high_dim, device=device, requires_grad=True)
    decoder = ObservedROIDecoder().to(device) if args.with_roi_decoder else None
    parameters = list(model.parameters()) + ([] if decoder is None else list(decoder.parameters()))
    optimizer = torch.optim.AdamW(parameters, lr=3e-4, weight_decay=1e-4)
    amp_enabled = args.amp and device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
        output = model(batch)
        prediction = gaussian_feature_nll(output.predicted_features, output.feature_log_variance,
                                          model.standardize_high(targets), output.hidden_query_mask)
        classification = F.binary_cross_entropy_with_logits(output.slide_logits, torch.tensor([0., 1.], device=device))
        patch_targets = torch.randint(2, (2, 17), device=device).float()
        patch_targets[:, -3:] = -1
        patch = masked_patch_bce(output.predicted_patch_logits, patch_targets, output.hidden_query_mask)
        total = prediction + classification + 0.1 * patch
        roi_shape = None
        if decoder is not None:
            maps = [torch.randn(2, channels, size, size, device=device)
                    for channels, size in [(192, 28), (384, 14), (768, 7)]]
            roi_logits = decoder(maps)
            roi_targets = torch.zeros_like(roi_logits)
            roi_targets[0, :, 64:128, 64:128] = 1
            roi_targets[:, :, :16] = -1
            total = total + masked_pixel_loss(roi_logits, roi_targets)["total"]
            roi_shape = list(roi_logits.shape)
    if not torch.isfinite(total):
        raise RuntimeError("Nonfinite synthetic loss")
    total.backward()
    if targets.grad is not None:
        raise RuntimeError("Frozen teacher targets received gradients")
    if model.latents.grad is None or not torch.isfinite(model.latents.grad).all():
        raise RuntimeError("Context encoder did not receive finite gradients")
    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    if not torch.isfinite(grad_norm):
        raise RuntimeError("Nonfinite gradients")
    optimizer.step()
    report = {
        "data_source": "synthetic_only", "trained_on_camelyon16": False,
        "torch_version": torch.__version__, "device": str(device), "bf16_autocast": amp_enabled,
        "model_config": dataclasses.asdict(config),
        "pmf_parameters": sum(p.numel() for p in model.parameters()),
        "roi_decoder_parameters": 0 if decoder is None else sum(p.numel() for p in decoder.parameters()),
        "slide_shape": list(output.slide_logits.shape),
        "feature_shape": list(output.predicted_features.shape), "roi_shape": roi_shape,
        "prediction_nll": prediction.item(), "classification_bce": classification.item(),
        "synthetic_total_loss": total.item(), "gradient_norm_before_clip": grad_norm.item(),
        "teacher_gradients_blocked": targets.grad is None, "optimizer_step_completed": True,
        "performance_evaluation": False,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
