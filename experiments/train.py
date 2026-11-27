"""Real feature-space classification experiment; no masks or official test data."""

import argparse
from dataclasses import asdict
import datetime as dt
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
import torch
import torch.nn.functional as F
import yaml

from pmf import PMFConfig, PredictiveMorphologyField
from pmf.losses import gaussian_feature_nll, masked_feature_mse
from pmf.encoder import sha256_file
from .features import FeatureSlides, fit_statistics, make_batch


def atomic_json(path, values):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(values, indent=2) + "\n")
    os.replace(temporary, path)


def save_checkpoint(path, model, config, metadata):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "config": asdict(config), "metadata": metadata}, temporary)
    os.replace(temporary, path)


def load_pretrain_checkpoint(model, path, expected):
    """Reuse only an audited pretraining checkpoint from the same experiment."""
    path = Path(path).resolve()
    source_path = path.parent / "experiment.json"
    source = json.loads(source_path.read_text())
    for key in ("scope", "variant", "budget", "seed", "observation_seed", "target_queries",
                "train_manifest_sha256", "validation_manifest_sha256", "model"):
        if source.get(key) != expected[key]:
            raise ValueError(f"Pretraining checkpoint mismatch: {key}")
    if source.get("official_test_used") is not False or source.get("supervision") != "slide labels only; no masks":
        raise ValueError("Pretraining checkpoint has incompatible data/supervision provenance")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["config"] != expected["model"] or checkpoint["metadata"].get("phase") != "pretrain":
        raise ValueError("Expected a pretraining checkpoint with the same model configuration")
    for name in ("low_mean", "low_std", "high_mean", "high_std", "statistics_ready"):
        if not torch.equal(checkpoint["model"][name], model.state_dict()[name].detach().cpu()):
            raise ValueError(f"Pretraining checkpoint feature statistics mismatch: {name}")
    source_results = json.loads((path.parent / "results.json").read_text())
    if source_results.get("status") != "complete":
        raise ValueError("Pretraining source run must be complete")
    pretrain = source_results["phases"]["pretrain"]
    if pretrain["best_epoch"] != checkpoint["metadata"]["epoch"]:
        raise ValueError("Checkpoint does not match the source run's selected pretraining epoch")
    model.load_state_dict(checkpoint["model"], strict=True)
    return {"checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
            "source_experiment_sha256": sha256_file(source_path),
            "source_pretrain": pretrain,
            "note": "Pretraining cost is inherited, even though checkpoint reuse avoids repeating it."}


def feature_loss(model, output, targets, variant):
    target = model.standardize_high(targets)
    if variant == "nll":
        return gaussian_feature_nll(output.predicted_features, output.feature_log_variance, target, output.hidden_query_mask)
    if variant == "mse":
        return masked_feature_mse(output.predicted_features, target, output.hidden_query_mask)
    return output.slide_logits.sum() * 0


@torch.no_grad()
def evaluate(model, slides, args, device):
    model.eval()
    probabilities, labels, prediction_losses, bces, audits = [], [], [], [], []
    count = 0 if args.variant == "none" else args.target_queries
    for slide in slides.slides:
        # Fixed across all model seeds and variants: changing model initialization
        # must not change the validation observation locations.
        batch, targets, audit = make_batch(slide, args.budget, args.observation_seed, 0, device, count, "validation")
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(batch)
            prediction = feature_loss(model, output, targets, args.variant)
        logit = output.slide_logits.float()
        label = torch.tensor([float(slide["label"])], device=device)
        probabilities.append(logit.sigmoid().item())
        labels.append(slide["label"])
        bces.append(F.binary_cross_entropy_with_logits(logit, label).item())
        prediction_losses.append(prediction.item())
        audits.append({"slide_id": slide["slide_id"], **audit})
    predicted = np.asarray(probabilities) >= .5
    result = {"auroc": float(roc_auc_score(labels, probabilities)),
              "auprc": float(average_precision_score(labels, probabilities)),
              "macro_f1_at_0p5": float(f1_score(labels, predicted, average="macro", zero_division=0)),
              "bce": float(np.mean(bces)), "feature_loss": float(np.mean(prediction_losses)),
              "positive_slides": int(sum(labels)), "slides": len(labels),
              "observed_high_tiles": int(sum(a["observed_count"] for a in audits)),
              "candidate_high_tiles": int(sum(a["total_candidates"] for a in audits))}
    predictions = [{"slide_id": slide["slide_id"], "label": int(y), "probability": float(p)}
                   for slide, y, p in zip(slides.slides, labels, probabilities)]
    return result, predictions, audits


def train_phase(model, train, validation, config, args, device, output, phase, epochs):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    positives = sum(slide["label"] for slide in train.slides)
    positive_weight = torch.tensor((len(train) - positives) / positives, device=device)
    best_key, best_epoch, best_result = None, -1, None
    checkpoint_path = output / (phase + "_best.pt")
    elapsed_start = time.perf_counter()
    for epoch in range(epochs):
        warmup = min(5, max(1, epochs // 5))
        progress = max(0., (epoch - warmup) / max(1, epochs - warmup))
        lr = args.lr * min(1., (epoch + 1) / warmup) * (.1 + .9 * .5 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(train))
        optimizer.zero_grad(set_to_none=True)
        losses, cls_losses, prediction_losses = [], [], []
        use_prediction = args.variant != "none" and (phase == "pretrain" or args.finetune_prediction_weight > 0)
        for step, index in enumerate(order):
            slide = train.slides[int(index)]
            count = args.target_queries if use_prediction else 0
            batch, targets, audit = make_batch(slide, args.budget, args.observation_seed, epoch, device, count, phase)
            assert audit["observed_count"] <= audit["budget_limit"]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                result = model(batch)
                prediction = feature_loss(model, result, targets, args.variant) if use_prediction else result.slide_logits.sum() * 0
                if phase == "pretrain":
                    loss = prediction
                else:
                    label = torch.tensor([float(slide["label"])], device=device)
                    cls = F.binary_cross_entropy_with_logits(result.slide_logits.float(), label, pos_weight=positive_weight)
                    loss = cls + args.finetune_prediction_weight * prediction if use_prediction else cls
                    cls_losses.append(cls.item())
                prediction_losses.append(prediction.item())
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite loss on {slide['slide_id']}")
            group_start = (step // args.accumulate) * args.accumulate
            group_size = min(args.accumulate, len(train) - group_start)
            (loss / group_size).backward()
            if (step + 1) % args.accumulate == 0 or step + 1 == len(train):
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                if not torch.isfinite(norm):
                    raise RuntimeError("Nonfinite gradient norm")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            losses.append(loss.item())
        metrics, predictions, audits = evaluate(model, validation, args, device)
        key = (-metrics["feature_loss"],) if phase == "pretrain" else (metrics["auroc"], -metrics["bce"])
        record = {"phase": phase, "epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                  "train_classification_loss": float(np.mean(cls_losses)) if cls_losses else None,
                  "train_prediction_loss": float(np.mean(prediction_losses)) if use_prediction else None,
                  "prediction_loss_active": use_prediction,
                  "learning_rate": lr, "validation": metrics,
                  "elapsed_phase_seconds": round(time.perf_counter() - elapsed_start, 3)}
        with (output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        atomic_json(output / "state.json", {"status": "running", **record,
                                             "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        print(json.dumps(record), flush=True)
        if best_key is None or key > best_key:
            best_key, best_epoch, best_result = key, epoch + 1, metrics
            save_checkpoint(checkpoint_path, model, config, record)
            if phase == "finetune":
                atomic_json(output / "validation_predictions.json", predictions)
                atomic_json(output / "validation_observation_audit.json", audits)
        if epoch + 1 - best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)["model"])
    return {"best_epoch": best_epoch, "best_validation": best_result,
            "executed_epochs": epoch + 1, "seconds": time.perf_counter() - elapsed_start}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["integration", "pilot", "full"], default="pilot")
    parser.add_argument("--variant", choices=["none", "mse", "nll"], default="nll")
    parser.add_argument("--budget", type=float, default=.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--observation-seed", type=int, default=20261116)
    parser.add_argument("--pretrain-epochs", type=int, default=10)
    parser.add_argument("--init-pretrain-checkpoint", help="Reuse an audited pretraining checkpoint; requires --pretrain-epochs 0")
    parser.add_argument("--finetune-prediction-weight", type=float, default=.1,
                        help="Auxiliary prediction loss weight during classification; 0 disables it")
    parser.add_argument("--finetune-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--target-queries", type=int, default=512)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda:3")
    parser.add_argument("--config", default="configs/pmf_v0.yaml")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (not 0 <= args.budget <= 1 or args.finetune_epochs <= 0 or args.pretrain_epochs < 0
            or args.accumulate <= 0 or args.target_queries <= 0 or args.patience <= 0
            or not math.isfinite(args.finetune_prediction_weight) or args.finetune_prediction_weight < 0):
        raise ValueError("Invalid experiment budget/epoch/accumulation setting")
    if args.init_pretrain_checkpoint and (args.pretrain_epochs != 0 or args.variant == "none"):
        raise ValueError("Checkpoint reuse requires a prediction variant and --pretrain-epochs 0")
    if args.variant == "none":
        args.finetune_prediction_weight = 0.
    if args.variant != "none" and args.budget == 1:
        raise ValueError("At full observation there are no hidden targets; use the full-scan classification control")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    prefix = "" if args.scope == "full" else args.scope + "_"
    base = Path("data/splits/camelyon16_v1")
    train = FeatureSlides(base / (prefix + "train.csv"))
    validation = FeatureSlides(base / (prefix + "validation.csv"))
    assert not set(train.frame.slide_id) & set(validation.frame.slide_id)
    stats = fit_statistics(train, base / (prefix + "feature_statistics"))
    config = PMFConfig(**yaml.safe_load(Path(args.config).read_text())["model"])
    model = PredictiveMorphologyField(config).to(device)
    model.set_feature_statistics(stats["low_mean"], stats["low_std"], stats["high_mean"], stats["high_std"])
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "experiment.json").exists() or (output / "results.json").exists():
        raise SystemExit("Run already exists; choose a new output directory")
    specification = {**vars(args), "train_slides": len(train), "validation_slides": len(validation),
                     "train_manifest_sha256": sha256_file(train.manifest),
                     "validation_manifest_sha256": sha256_file(validation.manifest),
                     "model": asdict(config), "torch": torch.__version__,
                     "supervision": "slide labels only; no masks", "official_test_used": False,
                     "split_unit": "slide; patient independence not established",
                     "sampling": "scattered random; full tissue candidate grid, no high tile cap",
                     "compute_note": "Report executed and inherited pretraining cost separately; auxiliary prediction cost is additional.",
                     "started_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    specification["initialization"] = (load_pretrain_checkpoint(model, args.init_pretrain_checkpoint, specification)
                                        if args.init_pretrain_checkpoint else None)
    atomic_json(output / "experiment.json", specification)
    try:
        phases = {}
        if args.variant != "none" and args.pretrain_epochs:
            phases["pretrain"] = train_phase(model, train, validation, config, args, device, output, "pretrain", args.pretrain_epochs)
        phases["finetune"] = train_phase(model, train, validation, config, args, device, output, "finetune", args.finetune_epochs)
        metrics, predictions, audits = evaluate(model, validation, args, device)
        atomic_json(output / "validation_predictions.json", predictions)
        atomic_json(output / "validation_observation_audit.json", audits)
        summary = {"status": "complete", "scope": args.scope, "variant": args.variant,
                   "budget": args.budget, "seed": args.seed, "validation": metrics, "phases": phases,
                   "finetune_prediction_weight": args.finetune_prediction_weight,
                   "initialization": specification["initialization"],
                   "official_test_used": False, "mask_supervision_fraction": 0.,
                   "completed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
        atomic_json(output / "results.json", summary)
        atomic_json(output / "state.json", summary)
        print(json.dumps(summary), flush=True)
    except Exception as exc:
        atomic_json(output / "state.json", {"status": "failed", "error": repr(exc)})
        raise


if __name__ == "__main__":
    main()
