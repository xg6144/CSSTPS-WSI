"""Strict loader for the official CTransPath checkpoint and modified timm."""

import hashlib
import importlib.util
from pathlib import Path

import torch
from torch import nn


def load_ctranspath(weights: str | Path, source: str | Path = "vendor/ctranspath/ctran.py",
                    device: str = "cuda:0") -> nn.Module:
    spec = importlib.util.spec_from_file_location("pmf_official_ctranspath", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.ctranspath()
    model.head = nn.Identity()
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.requires_grad_(False).eval()
    return model.to(device)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()
