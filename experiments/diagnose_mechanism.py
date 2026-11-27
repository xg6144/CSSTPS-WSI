"""Posthoc checkpoint diagnostics; no model fitting, masks or official test data."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.prediction import build_predictor
from .features import FeatureSlides
from .mechanism import OUTPUT as TRAINED, SPLITS, OBSERVATION_SEED
from .mechanism_data import select, make_prediction_batch
from .train import atomic_json


OUT = Path("runs/experiments/mechanism_diagnostics_v1")


def group_decomposition(prediction, target, parents):
    _, inverse = torch.unique(parents, return_inverse=True)
    counts = torch.bincount(inverse)
    pred_sum = prediction.new_zeros((len(counts), prediction.shape[-1]))
    true_sum = torch.zeros_like(pred_sum)
    pred_sum.index_add_(0, inverse, prediction)
    true_sum.index_add_(0, inverse, target)
    pred_mean = (pred_sum / counts[:, None])[inverse]
    true_mean = (true_sum / counts[:, None])[inverse]
    pred_residual, true_residual = prediction - pred_mean, target - true_mean
    between = (pred_mean - true_mean).square().mean()
    within = (pred_residual - true_residual).square().mean()
    full = (prediction - target).square().mean()
    assert torch.allclose(full, between + within, atol=1e-6)
    return {"mse": full.item(), "between_parent_mse": between.item(), "within_parent_mse": within.item(),
            "predicted_within_parent_variance": pred_residual.square().mean().item(),
            "target_within_parent_variance": true_residual.square().mean().item(),
            "mse_if_predictions_collapsed_per_parent": (pred_mean - target).square().mean().item(),
            "duplicate_parent_query_fraction": float((counts[inverse] > 1).float().mean())}


def output_support(model):
    # LayerNorm constrains the normalized hidden vector to have zero mean.
    norm, linear = model.mean_head
    w = linear.weight.detach().double()
    d = w.shape[1]
    center = torch.eye(d, dtype=torch.float64) - torch.ones((d, d), dtype=torch.float64) / d
    a = (w * norm.weight.detach().double()[None]) @ center
    offset = linear.bias.detach().double() + w @ norm.bias.detach().double()
    u, s, _ = torch.linalg.svd(a, full_matrices=False)
    rank = int((s > s.max() * 1e-6).sum())
    return u[:, :rank].float(), offset.float(), rank


def project(values, basis, offset):
    return offset + ((values - offset) @ basis) @ basis.T


def entropy(probability):
    p = probability.clamp_min(1e-12)
    h = -(p * p.log()).sum(-1)
    return float((h / np.log(p.shape[-1])).mean())


@torch.no_grad()
def attention_diagnostics(model, batch):
    low = model.low_projection(batch["low"]) + model.position(batch["low_coordinates"])
    high = model.high_projection(batch["observed"]) + model.position(batch["observed_coordinates"])
    context = torch.cat((low + model.observation_type.weight[0], high + model.observation_type.weight[1]), 1)
    block = model.context_input
    key = block.key_norm(context)
    latents = model.latents.expand(1, -1, -1)
    update, weights = block.attention(block.query_norm(latents), key, key, need_weights=True,
                                      average_attn_weights=False)
    latents = latents + update
    latents = latents + block.ffn(latents)
    for layer in model.context_layers:
        latents = layer(latents, latents)
    h = latents[0]
    centered = h - h.mean(0)
    energies = torch.linalg.svdvals(centered).square()
    unit = F.normalize(h, dim=-1)
    gram = unit @ unit.T
    parent = batch["query_parents"]
    local = low.gather(1, parent[..., None].expand(-1, -1, low.shape[-1]))
    query = local + model.position(batch["query_coordinates"])
    result = {"context_tokens": context.shape[1], "low_tokens": low.shape[1], "high_tokens": high.shape[1],
              "context_attention_normalized_entropy": entropy(weights),
              "context_attention_high_mass": float(weights[..., low.shape[1]:].sum(-1).mean()),
              "latent_mean_pairwise_cosine": float((gram.sum() - gram.diagonal().sum()) / (len(h) * (len(h) - 1))),
              "latent_centered_energy_fraction": float(centered.square().sum() / h.square().sum()),
              "latent_centered_effective_rank": float(energies.sum().square() / energies.square().sum().clamp_min(1e-12))}
    for index, layer in enumerate(model.query_layers):
        key = layer.key_norm(latents)
        update, qw = layer.attention(layer.query_norm(query), key, key, need_weights=True,
                                     average_attn_weights=False)
        centered_update = update - update.mean(1, keepdim=True)
        result[f"query{index}_attention_normalized_entropy"] = entropy(qw)
        result[f"query{index}_context_update_centered_energy_fraction"] = float(centered_update.square().sum() / update.square().sum().clamp_min(1e-12))
        query = query + update
        query = query + layer.ffn(query)
    manual = model.mean_head(query)
    standard = model(batch)
    assert torch.allclose(manual, standard, atol=2e-5, rtol=2e-5)
    return result


def curves():
    rows = []
    for folder in TRAINED.glob("*_s*"):
        path = folder / "results.json"
        if not path.exists():
            continue
        result = json.loads(path.read_text())
        records = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        losses = [r["fit_mse"] for r in records]
        rows.append({"protocol": result["protocol"], "arm": result["arm"], "seed": result["seed"],
                     **{f"epoch{n}": losses[n - 1] for n in (1, 10, 25, 40, 50)},
                     "last10_abs_reduction": losses[39] - losses[49], "holdout_mse": result["holdout"]["mse"]})
    pd.DataFrame(rows).to_csv(OUT / "training_curves.csv", index=False)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--fit-probe-slides", type=int, default=32)
    args = parser.parse_args()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    curves()
    start = time.perf_counter()
    holdout = FeatureSlides(SPLITS / "holdout.csv")
    fit = FeatureSlides(SPLITS / "fit.csv")
    with np.load(SPLITS / "feature_statistics.npz") as f:
        stats = {name: torch.from_numpy(f[name].copy()) for name in f.files}
    rng = np.random.default_rng(20261116)
    samples = []
    # This PCA is a fit-only descriptive oracle, not a new prediction model.
    for slide in fit.slides:
        index = rng.choice(len(slide["high_features"]), size=min(192, len(slide["high_features"])), replace=False)
        samples.append((slide["high_features"][index].float() - stats["high_mean"]) / stats["high_std"])
    x = torch.cat(samples)
    center = x.mean(0)
    cov = (x - center).double().T @ (x - center).double() / (len(x) - 1)
    eig, vectors = torch.linalg.eigh(cov)
    basis = vectors[:, -255:].float()
    pca = {"fit_sample_tiles": len(x), "retained_variance_top255": float(eig[-255:].sum() / eig.sum()),
           "retained_variance_top64": float(eig[-64:].sum() / eig.sum()),
           "note": "Target-space oracle reconstruction only; does not establish conditional predictability."}
    atomic_json(OUT / "fit_feature_spectrum.json", pca)
    probe_indices = np.random.default_rng(20261116).permutation(len(fit))[:args.fit_probe_slides]
    attention_indices = set(np.random.default_rng(20261116).permutation(len(holdout))[:8].tolist())
    rows, attention_rows, fit_rows = [], [], []
    for protocol in ("scattered", "parent_blocked"):
        for seed in args.seeds:
            models = {}
            for arm in ("parent", "context_no_xy", "pmf") + (("parent_sibling",) if protocol == "scattered" else ()):
                model = build_predictor(arm).eval()
                state = torch.load(TRAINED / f"{protocol}_{arm}_s{seed}" / "final.pt", map_location="cpu", weights_only=True)
                model.load_state_dict(state["model"], strict=True)
                models[arm] = model
            q, offset, rank = output_support(models["pmf"])
            print(json.dumps({"protocol": protocol, "seed": seed, "output_affine_rank": rank}), flush=True)
            for index, slide in enumerate(holdout.slides):
                selection = select(slide, protocol, OBSERVATION_SEED, 0, "mechanism_holdout")
                batch, target, _, _ = make_prediction_batch(slide, selection, stats, "cpu")
                predictions = {arm: model(batch)[0] for arm, model in models.items()}
                y = target[0]
                parents = batch["query_parents"][0]
                for arm, prediction in predictions.items():
                    rows.append({"protocol": protocol, "seed": seed, "slide_id": slide["slide_id"], "arm": arm,
                                 **group_decomposition(prediction, y, parents)})
                for name, prediction in (("parent_projected_to_pmf_output_space", project(predictions["parent"], q, offset)),
                                         ("parent_projected_to_fit_pca255", project(predictions["parent"], basis, center)),
                                         ("oracle_pmf_output_space", project(y, q, offset)),
                                         ("oracle_fit_pca255", project(y, basis, center))):
                    rows.append({"protocol": protocol, "seed": seed, "slide_id": slide["slide_id"], "arm": name,
                                 **group_decomposition(prediction, y, parents)})
                record = {"protocol": protocol, "seed": seed, "slide_id": slide["slide_id"],
                          "arm": "pmf_inference_interventions", "output_affine_rank": rank,
                          "fp32_output_off_support_mse": float((predictions["pmf"] - project(predictions["pmf"], q, offset)).square().mean())}
                changed = dict(batch, observed=batch["observed"][:, :0],
                               observed_coordinates=batch["observed_coordinates"][:, :0])
                record["mse_if_high_observations_removed"] = float((models["pmf"](changed)[0] - y).square().mean())
                rows.append(record)
                if index in attention_indices:
                    for arm in ("pmf", "context_no_xy"):
                        attention_rows.append({"protocol": protocol, "seed": seed, "slide_id": slide["slide_id"],
                                               "arm": arm, **attention_diagnostics(models[arm], batch)})
            # Same fixed fit-only probe, final checkpoint, no gradient updates.
            for index in probe_indices:
                slide = fit.slides[int(index)]
                selection = select(slide, protocol, OBSERVATION_SEED, 49, "mechanism_fit")
                batch, target, _, _ = make_prediction_batch(slide, selection, stats, "cpu")
                for arm, model in models.items():
                    fit_rows.append({"protocol": protocol, "seed": seed, "slide_id": slide["slide_id"], "arm": arm,
                                     "mse": float((model(batch) - target).square().mean())})
            print(json.dumps({"protocol": protocol, "seed": seed, "status": "diagnosed",
                              "elapsed_seconds": time.perf_counter() - start}), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "holdout_decomposition.csv", index=False)
    pd.DataFrame(attention_rows).to_csv(OUT / "attention_diagnostics.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(OUT / "fixed_fit_probe.csv", index=False)
    summary = {"status": "complete", "model_seeds": args.seeds,
               "diagnostic_precision": "FP32 inference; primary experiment used BF16. No new gradient steps.",
               "fit_probe_slides": len(probe_indices), "holdout_slides": len(holdout),
               "attention_probe_slides_per_protocol": len(attention_indices), "fit_feature_spectrum": pca,
               "holdout_group_means": pd.DataFrame(rows).groupby(["protocol", "arm"]).mean(numeric_only=True).reset_index().to_dict("records"),
               "attention_group_means": pd.DataFrame(attention_rows).groupby(["protocol", "arm"]).mean(numeric_only=True).reset_index().to_dict("records"),
               "fit_probe_group_means": pd.DataFrame(fit_rows).groupby(["protocol", "arm"]).mean(numeric_only=True).reset_index().to_dict("records"),
               "limitations": ["Posthoc diagnostics on development data; not independent confirmation.",
                               "Output-space oracle uses target projection only as a geometric lower bound, never as a deployable prediction.",
                               "Attention weights and latent similarity are descriptive, not causal explanations.",
                               "Removing high observations at inference changes the trained input distribution; not a retrained ablation.",
                               "PCA samples are slide-balanced fit-only samples; retained variance is not tumor information preservation.",
                               "Within-parent decomposition uses only the fixed evaluation queries, not every child tile in each parent."],
               "new_neural_training_performed": False, "official_test_used": False, "pixel_masks_used": False}
    def finite(value):
        if isinstance(value, dict):
            return {k: finite(v) for k, v in value.items()}
        if isinstance(value, list):
            return [finite(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value
    atomic_json(OUT / "summary.json", finite(summary))
    print(json.dumps({"status": "complete", "seconds": time.perf_counter() - start}), flush=True)


if __name__ == "__main__":
    main()
