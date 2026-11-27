"""Zero-mask location evidence distillation, with equal-update decoder controls."""

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.encoder import sha256_file
from pmf.evidence_decoder import bernoulli_kl, evidence_rank_loss
from pmf.utility import UtilityAttentionClassifier
from .anchored_readout import materialize, score_frame, setup
from .evidence_data import (ARMS, OUTPUT, PROTOCOL, SEEDS, initialize, load_rows, prepare_cache)
from .mechanism import ROOT, prepare
from .refinement import tensor_hash
from .train import atomic_json
from .utility import HEAD, SOURCES as LEGACY_SOURCES
from .utility_data import load_classifier_rows


DECODER_EPOCHS = 20
HEAD_EPOCHS = 50
ALL_ARMS = ("frozen",) + ARMS
SOURCES = LEGACY_SOURCES + ("pmf/evidence_decoder.py", "experiments/evidence_data.py",
                           "experiments/evidence_decoder.py", "experiments/anchored_readout.py",
                           "experiments/anchored_data.py", "pmf/anchored_readout.py")


def folder(arm, seed):
    return OUTPUT / f"{arm}_s{seed}"


def decoder_objective(arm, prediction, row, teacher):
    mse = (prediction.float() - row["target"].float()).square().mean()
    score = teacher(prediction)
    normal = F.binary_cross_entropy_with_logits(score, torch.zeros_like(score)) if row["label"] == 0 else score.sum() * 0.
    semantic = bernoulli_kl(score, row["teacher_logits"]).mean()
    rank = evidence_rank_loss(score, row["teacher_logits"])
    loss = mse
    if arm in ("normal", "evidence", "evidence_rank"):
        loss = loss + .05 * normal
    if arm in ("evidence", "evidence_rank"):
        loss = loss + .1 * semantic
    if arm == "evidence_rank":
        loss = loss + .1 * rank
    return loss, {"mse": mse, "normal": normal, "semantic": semantic, "rank": rank}


def materialize_decoder(rows, device):
    for row in rows:
        row["inputs"] = tuple(x.to(device) for x in row["inputs"])
        for key in ("target", "teacher_logits", "initial_prediction"):
            row[key] = row[key].to(device)
    return rows


def gradient_audit(model, teacher, row, device):
    model.zero_grad(set_to_none=True)
    with torch.autocast(device.type, dtype=torch.bfloat16):
        score = teacher(model(*row["inputs"]))
        loss = bernoulli_kl(score, row["teacher_logits"]).mean()
    loss.backward()
    result = {}
    for group in ("query_layers", "mean_head"):
        parameters = [(n, p) for n, p in model.named_parameters() if n.startswith(group + ".")]
        result[group] = sum(float(p.grad.abs().sum()) for _, p in parameters if p.grad is not None)
        assert result[group] > 0
    assert all(p.grad is None for p in teacher.parameters())
    model.zero_grad(set_to_none=True)
    return {"status": "passed", "loss": "location teacher Bernoulli KL only; no feature MSE", "groups": result,
            "teacher_weights_frozen": True, "slide_id": row["slide_id"]}


@torch.no_grad()
def cache_outputs(model, teacher, rows, device):
    model.eval()
    predictions, records = {}, []
    for row in rows:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            value = model(*row["inputs"]).float()
            score = teacher(value)
            semantic = bernoulli_kl(score, row["teacher_logits"]).mean()
            rank = evidence_rank_loss(score, row["teacher_logits"])
        predictions[row["slide_id"]] = value[0].half().cpu()
        records.append({"slide_id": row["slide_id"], "label": row["label"], "lesion_class": row["lesion_class"],
                        "feature_mse": float((value - row["target"].float()).square().mean()),
                        "weak_teacher_kl": semantic.item(), "weak_teacher_rank_kl": rank.item(),
                        "queries": value.shape[1]})
    return predictions, pd.DataFrame(records)


@torch.no_grad()
def evaluate_head(model, rows, device):
    model.eval()
    records = []
    for row in rows:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logit = model(*row["inputs"]).float().item()
        records.append({"slide_id": row["slide_id"], "label": row["label"], "lesion_class": row["lesion_class"],
                        "logit": logit, "probability": float(1 / (1 + np.exp(-logit))),
                        "actual_high_tiles": row["audit"]["observed_count"],
                        "observed_indices_sha256": row["audit"]["observed_indices_sha256"],
                        "query_indices_sha256": row["audit"]["query_indices_sha256"]})
    frame = pd.DataFrame(records)
    return score_frame(frame), frame


def classification_rows(role, prediction):
    rows, _ = load_classifier_rows(PROTOCOL, "observed_only", 42, role)
    for row in rows:
        low, observed, _ = row["inputs"]
        row["inputs"] = (low, observed, prediction[row["slide_id"]][None])
    return rows


def train_classifier(seed, output, predictions, device):
    torch.manual_seed(seed)
    model = UtilityAttentionClassifier(**HEAD).to(device)
    initial = tensor_hash(model)
    fit = materialize(classification_rows("fit", predictions), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    weight = torch.tensor(101 / 71, device=device)
    started, steps = time.perf_counter(), 0
    for epoch in range(HEAD_EPOCHS):
        lr = 3e-4 * min(1., (epoch + 1) / 5) * (.1 + .45 * (1 + math.cos(math.pi * max(0, epoch - 5) / (HEAD_EPOCHS - 5))))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        model.train()
        losses = []
        for position, i in enumerate(np.random.default_rng(seed + epoch).permutation(len(fit))):
            row = fit[int(i)]
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logit = model(*row["inputs"]).float()
                loss = F.binary_cross_entropy_with_logits(logit, torch.tensor([float(row["label"])], device=device), pos_weight=weight)
            assert torch.isfinite(loss)
            (loss / 4).backward()
            if (position + 1) % 4 == 0:
                assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
            losses.append(loss.item())
        record = {"status": "training", "phase": "classification", "epoch": epoch + 1, "steps": steps,
                  "loss": float(np.mean(losses)), "seconds": time.perf_counter() - started, "holdout_evaluated": False}
        with (output / "head_metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        atomic_json(output / "state.json", record)
    duration = time.perf_counter() - started
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "head_config": HEAD,
                "initial_sha256": initial}, output / "head_final.pt")
    fit_metrics, fit_frame = evaluate_head(model, fit, device)
    fit_frame.to_csv(output / "fit_predictions.csv", index=False)
    del fit
    holdout = materialize(classification_rows("holdout", predictions), device)
    metrics, frame = evaluate_head(model, holdout, device)
    frame.to_csv(output / "holdout_predictions.csv", index=False)
    return {"epochs": HEAD_EPOCHS, "steps": steps, "training_seconds": duration,
            "fit": fit_metrics, "holdout": metrics, "head_initial_sha256": initial}


def worker(args):
    device = setup(args.seed, args.device)
    path = folder(args.arm, args.seed)
    assert not (path / "experiment.json").exists()
    plan = json.loads((OUTPUT / "plan.json").read_text())
    assert all(sha256_file(ROOT / p) == h for p, h in plan["source_sha256"].items())
    _, model, teacher, source = initialize()
    model.to(device)
    teacher.to(device)
    initial = tensor_hash(model)
    spec = {"arm": args.arm, "seed": args.seed, "protocol": PROTOCOL, "source": source,
        "source_sha256": plan["source_sha256"], "plan_sha256": sha256_file(OUTPUT / "plan.json"),
        "initial_decoder_sha256": initial, "decoder_trainable_parameters": sum(p.numel() for p in model.parameters()),
        "decoder_epochs": 0 if args.arm == "frozen" else DECODER_EPOCHS, "head_epochs": HEAD_EPOCHS,
        "classification_masks_used": False, "official_test_used": False, "context_frozen": True,
        "teacher_frozen": True, "query_decoder_updated": args.arm != "frozen", "device": str(device)}
    atomic_json(path / "experiment.json", spec)
    fit = materialize_decoder(load_rows("fit"), device)
    started, steps = time.perf_counter(), 0
    if args.arm != "frozen":
        audit = gradient_audit(model, teacher, fit[0], device)
        atomic_json(path / "diagnostic_gradient_audit.json", audit)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=.01)
        for epoch in range(DECODER_EPOCHS):
            lr = 1e-5 * min(1., (epoch + 1) / 2) * (.1 + .45 * (1 + math.cos(math.pi * max(0, epoch - 2) / (DECODER_EPOCHS - 2))))
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses, terms = [], {x: [] for x in ("mse", "normal", "semantic", "rank")}
            for position, i in enumerate(np.random.default_rng(args.seed + epoch).permutation(len(fit))):
                row = fit[int(i)]
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    prediction = model(*row["inputs"])
                    loss, values = decoder_objective(args.arm, prediction, row, teacher)
                assert torch.isfinite(loss)
                (loss / 4).backward()
                if (position + 1) % 4 == 0:
                    assert torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.))
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    steps += 1
                losses.append(loss.item())
                for name, value in values.items():
                    terms[name].append(value.item())
            record = {"status": "training", "phase": "decoder", "epoch": epoch + 1, "steps": steps,
                      "loss": float(np.mean(losses)), **{k: float(np.mean(v)) for k, v in terms.items()},
                      "seconds": time.perf_counter() - started, "holdout_evaluated": False}
            with (path / "decoder_metrics.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
            atomic_json(path / "state.json", record)
    decoder_seconds = time.perf_counter() - started
    assert all(p.grad is None for p in teacher.parameters())
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "specification": spec}, path / "decoder_final.pt")
    predictions, fit_metrics = cache_outputs(model, teacher, fit, device)
    fit_metrics.to_csv(path / "fit_feature_metrics.csv", index=False)
    del fit
    holdout = materialize_decoder(load_rows("holdout"), device)
    values, hold_metrics = cache_outputs(model, teacher, holdout, device)
    predictions.update(values)
    hold_metrics.to_csv(path / "holdout_feature_metrics.csv", index=False)
    del holdout
    torch.save({"predictions": predictions}, path / "predictions.pt")
    classification = train_classifier(args.seed, path, predictions, device)
    result = {"status": "complete", "arm": args.arm, "seed": args.seed, "protocol": PROTOCOL,
              "decoder_steps": steps, "decoder_seconds": decoder_seconds, "classification": classification,
              "holdout_feature_metrics": hold_metrics.select_dtypes("number").mean().to_dict(),
              "checkpoints": {name: sha256_file(path / name) for name in ("decoder_final.pt", "head_final.pt", "predictions.pt")},
              "official_test_used": False, "pixel_masks_used_in_training": False}
    atomic_json(path / "results.json", result)
    atomic_json(path / "state.json", result)


def controller(args):
    assert not OUTPUT.exists()
    OUTPUT.mkdir(parents=True)
    sources = {p: sha256_file(ROOT / p) for p in SOURCES}
    atomic_json(OUTPUT / "plan.json", {"created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "question": "Can location-wise zero-mask teacher evidence and within-slide ranking improve missing-query diagnosis?",
        "source_sha256": sources, "manifest_sha256": prepare()["manifest_sha256"], "protocol": PROTOCOL,
        "arms": ALL_ARMS, "seeds": SEEDS, "source_predictor_and_teacher_seed": 42,
        "decoder_epochs": DECODER_EPOCHS, "head_epochs": HEAD_EPOCHS, "decoder_lr": 1e-5,
        "losses": {"frozen": "no decoder update", "mse": "MSE only", "normal": "MSE+0.05negative-slide patch BCE",
                   "evidence": "normal+0.1 location-wise weak-teacher KL(T2)",
                   "evidence_rank": "evidence+0.1 high-vs-low within-slide teacher rank KL(T2), top/bottom32, gap>=1"},
        "diagnostic_targets": "Actual fit query features passed through frozen slide-label MIL patch evidence teacher, not slide labels copied over queries",
        "frozen_components": "CTransPath, local baseline, PMF context, position projections, teacher",
        "trainable_components": "Original two query decoder layers and768D mean head; fresh identical MIL head per arm/seed",
        "decoder_optimizer": "AdamW1e-5 wd0.01 clip1 accumulation4 warmup2 cosine floor0.1",
        "head_optimizer": "same original UtilityAttentionClassifier50epochs AdamW3e-4 wd1e-4 warmup5 accumulation4",
        "mask_budget_training": 0., "teacher_pixel_masks_used": False, "official_test_used": False,
        "masks_for_posthoc_diagnostics_only": True, "same_44_reused_development": True,
        "checkpoint_rule": "Final fixed20epoch decoder, final50epoch head; no holdout tuning",
        "semantic_loss_weight_prespecified": True, "workers": args.workers, "devices": args.devices,
        "no_risk_or_clinical_guarantee": True})
    prepare_cache()
    jobs = [{"arm": arm, "seed": seed, "status": "queued", "output": str(folder(arm, seed))}
            for seed in SEEDS for arm in ALL_ARMS]
    active = {}
    started = time.perf_counter()
    while True:
        for i, process in list(active.items()):
            code = process.poll()
            if code is not None:
                success = code == 0 and (Path(jobs[i]["output"]) / "results.json").exists()
                jobs[i].update(status="complete" if success else "failed", returncode=code)
                del active[i]
        for i, job in enumerate(jobs):
            if len(active) >= args.workers:
                break
            if job["status"] != "queued":
                continue
            path = Path(job["output"])
            path.mkdir()
            device = args.devices[i % len(args.devices)]
            command = [sys.executable, "-m", "experiments.evidence_decoder", "--worker", "--arm", job["arm"],
                       "--seed", str(job["seed"]), "--device", device]
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
                       CUBLAS_WORKSPACE_CONFIG=":4096:8", PYTHONWARNINGS="ignore::FutureWarning")
            with (path / "console.log").open("w") as log:
                active[i] = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            job.update(status="running", pid=active[i].pid, device=device)
        finished = all(j["status"] in ("complete", "failed") for j in jobs)
        failed = sum(j["status"] == "failed" for j in jobs)
        atomic_json(OUTPUT / "status.json", {"phase": "complete_with_failures" if finished and failed else "complete" if finished else "training",
                    "complete_runs": sum(j["status"] == "complete" for j in jobs), "failed_runs": failed,
                    "seconds": time.perf_counter() - started, "jobs": jobs})
        if finished:
            assert not failed
            return
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--arm", choices=ALL_ARMS, default="evidence_rank")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1", "cuda:2"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    worker(args) if args.worker else controller(args)


if __name__ == "__main__":
    main()
