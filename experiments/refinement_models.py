"""Audited initialization and fit-only PCA for PMF refinement experiments."""

import json
from pathlib import Path

import numpy as np
import torch

from pmf.encoder import sha256_file
from pmf.prediction import ConditionalFeaturePredictor, LocalFeaturePredictor
from pmf.refinement import AvailabilityPredictor, PCAFeaturePredictor, ResidualPredictor
from .features import FeatureSlides
from .mechanism import OUTPUT as PREVIOUS, SPLITS
from .train import atomic_json


DATA = Path("data/splits/camelyon16_refinement_v1")
PCA = DATA / "pca255.pt"
ARMS = ("frozen_base", "local_continue", "local_residual", "global_residual_no_coords", "global_residual", "pca_head")


def prepare_pca():
    expected = {"fit_manifest_sha256": sha256_file(SPLITS / "fit.csv"),
                "statistics_sha256": sha256_file(SPLITS / "feature_statistics.npz"),
                "sample_seed": 20261116, "sample_tiles_per_slide": 192, "rank": 255}
    if PCA.exists():
        meta = json.loads((DATA / "pca255.json").read_text())
        for key, value in expected.items():
            if meta[key] != value:
                raise ValueError(f"PCA provenance mismatch: {key}")
        if meta["artifact_sha256"] != sha256_file(PCA):
            raise ValueError("PCA artifact changed")
        return meta
    if DATA.exists():
        raise ValueError("Partial PCA directory exists; inspect before retrying")
    DATA.mkdir(parents=True)
    fit = FeatureSlides(SPLITS / "fit.csv")
    with np.load(SPLITS / "feature_statistics.npz") as f:
        mean = torch.from_numpy(f["high_mean"].copy())
        std = torch.from_numpy(f["high_std"].copy())
    rng = np.random.default_rng(expected["sample_seed"])
    blocks = []
    for slide in fit.slides:
        index = rng.choice(len(slide["high_features"]), size=min(192, len(slide["high_features"])), replace=False)
        blocks.append((slide["high_features"][index].float() - mean) / std)
    x = torch.cat(blocks)
    center = x.mean(0)
    centered = (x - center).double()
    eigenvalues, eigenvectors = torch.linalg.eigh(centered.T @ centered / (len(x) - 1))
    basis = eigenvectors[:, -255:].float()
    torch.save({"basis": basis, "center": center}, PCA)
    meta = {**expected, "fit_slides": len(fit), "sample_tiles": len(x),
            "retained_variance": float(eigenvalues[-255:].sum() / eigenvalues.sum()),
            "artifact_sha256": sha256_file(PCA), "included_slides": list(fit.frame.slide_id),
            "holdout_included": False, "official_test_used": False, "pixel_masks_used": False}
    atomic_json(DATA / "pca255.json", meta)
    return meta


def load_base(protocol, seed, stats):
    inherited = []

    def load(arm):
        folder = PREVIOUS / f"{protocol}_{arm}_s{seed}"
        spec = json.loads((folder / "experiment.json").read_text())
        result = json.loads((folder / "results.json").read_text())
        expected_manifests = {name: sha256_file(SPLITS / name) for name in ("fit.csv", "holdout.csv")}
        if (spec["manifest_sha256"] != expected_manifests or spec["seed"] != seed
                or spec["protocol"] != protocol or spec["arm"] != arm
                or spec["official_test_used"] is not False or spec["pixel_masks_used"] is not False
                or result["status"] != "complete" or result["epochs"] != 50):
            raise ValueError("Invalid inherited local checkpoint provenance")
        checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        if checkpoint["specification"] != spec:
            raise ValueError("Inherited checkpoint metadata does not match its experiment")
        for name, value in stats.items():
            if not torch.equal(checkpoint["statistics"][name], value):
                raise ValueError(f"Inherited feature statistics mismatch: {name}")
        model = LocalFeaturePredictor(arm)
        model.load_state_dict(checkpoint["model"], strict=True)
        inherited.append({"arm": arm, "checkpoint": str(folder / "final.pt"),
                          "checkpoint_sha256": sha256_file(folder / "final.pt"),
                          "source_spec_sha256": sha256_file(folder / "experiment.json"),
                          "source_training_seconds": result["training_seconds"],
                          "source_optimizer_steps": result["optimizer_steps"], "source_epochs": result["epochs"]})
        return model

    parent = load("parent")
    sibling = load("parent_sibling") if protocol == "scattered" else None
    return AvailabilityPredictor(parent, sibling), inherited


def build_model(arm, protocol, seed, stats):
    if arm not in ARMS:
        raise ValueError("Unknown refinement arm")
    if arm == "pca_head":
        torch.manual_seed(seed)
        data = torch.load(PCA, map_location="cpu", weights_only=True)
        return PCAFeaturePredictor(data["basis"], data["center"]), []
    base, inherited = load_base(protocol, seed, stats)
    if arm == "frozen_base":
        return base.requires_grad_(False).eval(), inherited
    if arm == "local_continue":
        return base, inherited
    torch.manual_seed(seed)
    if arm == "local_residual":
        correction = LocalFeaturePredictor("parent_sibling" if protocol == "scattered" else "parent")
    else:
        correction = ConditionalFeaturePredictor(coordinates=arm == "global_residual")
    return ResidualPredictor(base, correction), inherited
