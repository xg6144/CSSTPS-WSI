"""Training and scoring of ST-PMF variants for the factorial ablation."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from pmf.phikon import EMBED_DIM
from pmf.spatial_pmf import SpatialTokenPMF
from .common import ROOT
from .probes import linear


os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


OUT = ROOT / "runs/experiments/tmi_rev1_ablations"


@torch.inference_mode()
def predict_scores(model, d, backbone, focus_p, verifier_state, device, mode="child", shuffle_slots=False):
    slots = d["slots"]
    if shuffle_slots:
        # Deterministically permute the 16 intra-parent child slots per parent
        rng = torch.Generator(device=device).manual_seed(20261124)
        perm = torch.randperm(16, generator=rng, device=device)
        slots = perm[slots]
    if backbone == "ctranspath":
        pred_m, child_l, parent_l = model(d["low"], d["low_rc"], d["parents"], slots, low_s3=d["s3"], low_s2=d["s2"])
    else:
        pred_m, child_l, parent_l = model(d["low"], d["low_rc"], d["parents"], slots, low_s3=d["sp"])

    if mode == "morph_verifier":
        c_t = linear(pred_m, verifier_state)
    else:
        c_t = child_l
    max_c = torch.full((len(d["low"]),), -20.0, device=device)
    max_c.scatter_reduce_(0, d["parents"], c_t, reduce="amax", include_self=False)
    par = 0.5 * focus_p + 0.5 * (0.5 * max_c + 0.5 * parent_l).cpu().numpy()
    return c_t.cpu().numpy(), par


def train_model_variant(
    ckpt_name: str,
    fit_cache: list[tuple[bool, dict]],
    backbone: str,
    device: torch.device,
    use_spatial: bool = True,
    fp_suppress: bool = True,
    morph_weight: float = 1.0,
    distill_weight: float = 1.0,
    neg_clamp: float = -10.0,
    epochs: int = 20,
    seed: int = 42,
):
    ckpt = OUT / f"{backbone}_{ckpt_name}.pt"
    if backbone == "ctranspath":
        model = SpatialTokenPMF(s3_dim=768, s2_dim=384, out_dim=768, hidden=256,
                                use_spatial_tokens=use_spatial, use_slide_context=False).to(device)
    else:
        model = SpatialTokenPMF(s3_dim=EMBED_DIM, s2_dim=0, out_dim=EMBED_DIM, hidden=256,
                                use_spatial_tokens=use_spatial, use_slide_context=False).to(device)
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, weights_only=True, map_location=device))
        model.eval()
        return model

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        model.train()
        for idx in rng.permutation(len(fit_cache)):
            is_neg, d = fit_cache[int(idx)]
            n = len(d["parents"])
            if n > 2048:
                top_idx = torch.topk(d["teacher"], k=min(512, n)).indices
                rand_idx = torch.randint(0, n, (2048 - len(top_idx),), device=device)
                sel = torch.cat([top_idx, rand_idx])
            else:
                sel = torch.arange(n, device=device)
            p_sel = d["parents"][sel]
            s_sel = d["slots"][sel]
            target_h = d["high"][sel].float()
            if fp_suppress and is_neg:
                target_t = torch.full((len(sel),), neg_clamp, device=device)
            else:
                target_t = d["teacher"][sel].float().clamp(-10.0, 10.0)

            if backbone == "ctranspath":
                pred_m, child_l, parent_l = model(d["low"], d["low_rc"], p_sel, s_sel,
                                                  low_s3=d["s3"][p_sel, s_sel], low_s2=d["s2"][p_sel, s_sel])
            else:
                pred_m, child_l, parent_l = model(d["low"], d["low_rc"], p_sel, s_sel, low_s3=d["sp"][p_sel, s_sel])

            loss = pred_m.new_zeros(())
            if morph_weight > 0:
                l_morph = F.smooth_l1_loss(pred_m, target_h) + 0.5 * (1.0 - F.cosine_similarity(pred_m, target_h, dim=-1)).mean()
                loss = loss + morph_weight * l_morph
            if distill_weight > 0:
                l_child = F.binary_cross_entropy_with_logits(child_l / 2.0, torch.sigmoid(target_t / 2.0)) + 0.05 * F.smooth_l1_loss(child_l, target_t)
                m_par = len(d["low"])
                has_child = torch.zeros(m_par, dtype=torch.bool, device=device)
                has_child[d["parents"]] = True
                if fp_suppress and is_neg:
                    par_t = torch.full((m_par,), neg_clamp, device=device)
                else:
                    par_t = torch.full((m_par,), -10.0, device=device)
                    par_t.scatter_reduce_(0, d["parents"], d["teacher"].float().clamp(-10.0, 10.0), reduce="amax", include_self=False)
                l_par = F.binary_cross_entropy_with_logits(parent_l[has_child] / 2.0, torch.sigmoid(par_t[has_child] / 2.0))
                loss = loss + distill_weight * (l_child + 0.5 * l_par)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    model.eval()
    return model
