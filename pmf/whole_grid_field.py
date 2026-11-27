"""A partial-observation morphology field on the complete 5x/20x tissue grid."""

import numpy as np
import torch
from torch import nn


class WholeGridField(nn.Module):
    def __init__(self, feature_dim=768, hidden=160):
        super().__init__()
        self.parent_encoder = nn.Sequential(nn.Linear(feature_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
                                            nn.Linear(hidden, hidden), nn.GELU())
        self.offset = nn.Embedding(16, hidden)
        self.child_encoder = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
        self.morphology = nn.Linear(hidden, feature_dim)
        self.child_evidence = nn.Linear(hidden, 1)
        self.tail_evidence = nn.Linear(hidden, 1)
        self.update_logit = nn.Parameter(torch.zeros(()))
        positions = torch.cartesian_prod(torch.arange(4), torch.arange(4)).float()
        self.register_buffer("kernel", torch.exp(-torch.cdist(positions, positions).square() / (2 * 1.3**2)))

    def forward(self, low, parents, slots, morphology=False):
        coarse = self.parent_encoder(low.float())
        child = self.child_encoder(coarse[parents] + self.offset(slots))
        score = self.child_evidence(child).squeeze(-1)
        tail = self.tail_evidence(coarse).squeeze(-1)
        return score, tail, self.morphology(child) if morphology else None

    def updated_scores(self, prior, parents, slots, observed, observed_evidence, n_parents):
        """The only high-resolution inputs are scalar scores at acquired coordinates."""
        if len(observed) != len(observed_evidence):
            raise ValueError("Supply one evidence value per observed tile")
        strength = prior.new_zeros(n_parents * 16)
        residual = torch.zeros_like(strength)
        cell = parents[observed] * 16 + slots[observed]
        strength[cell] = 1.
        residual[cell] = observed_evidence.to(prior) - prior[observed]
        kernel = self.kernel.to(prior)
        support = strength.view(-1, 16) @ kernel
        correction = (residual.view(-1, 16) @ kernel) / (1. + support)
        return prior + self.update_logit.sigmoid() * correction[parents, slots]


def child_slots(grid):
    return (grid[:, 0] % 4) * 4 + grid[:, 1] % 4


def coverage_order(grid):
    """Spatially stratified, nested prefixes from a Morton curve and bit reversal."""
    grid = np.asarray(grid)
    if grid.ndim != 2 or grid.shape[1] != 2 or len(grid) == 0 or np.any(grid < 0):
        raise ValueError("Expected nonempty nonnegative grid row/column coordinates")
    y, x = grid.T.astype(np.int64)
    morton = np.zeros(len(grid), dtype=np.int64)
    for bit in range(int(grid.max()).bit_length()):
        morton |= ((x >> bit) & 1) << (2 * bit)
        morton |= ((y >> bit) & 1) << (2 * bit + 1)
    if len(np.unique(morton)) != len(grid):
        raise ValueError("Tile coordinates must be unique")
    spatial = np.argsort(morton, kind="stable")
    bits = (len(grid) - 1).bit_length()
    ranks = np.arange(1 << bits, dtype=np.int64)
    reverse = np.zeros_like(ranks)
    for bit in range(bits):
        reverse |= ((ranks >> bit) & 1) << (bits - bit - 1)
    return spatial[reverse[reverse < len(grid)]]


@torch.inference_mode()
def observe(field, low, parents, grid, reveal_evidence, budget_percent, policy):
    """Return unique acquisitions in reveal order, with one post-selection read per round."""
    if policy not in ("coverage", "static", "refreshed") or not 0 < budget_percent <= 100:
        raise ValueError("Invalid observation policy or total budget")
    n = len(grid)
    total = n * budget_percent // 100
    if not total:
        raise ValueError("The slide has no eligible observation under this budget")
    order = coverage_order(grid)
    if policy == "coverage":
        acquired = order[:total].copy()
        scores = reveal_evidence(acquired)
        return acquired, scores, [total]
    slots = torch.as_tensor(child_slots(grid), device=low.device, dtype=torch.long)
    prior, tail, _ = field(low, parents, slots)
    first = max(1, total // 4)
    sizes = [first] + [len(x) for x in np.array_split(np.arange(total - first), 3)]
    selected = np.zeros(n, dtype=bool)
    observations, outcomes = [], []
    current = prior
    for stage, size in enumerate(sizes):
        if size == 0:
            continue
        remaining = order[~selected[order]]
        if stage == 0:
            chosen = remaining[:size]
        else:
            explore = size // 5
            pool = remaining[explore:]
            priority = (.5 * current + .5 * tail[parents]).cpu().numpy()
            if not np.isfinite(priority).all():
                raise ValueError("Non-finite field scores")
            exploit = pool[np.argsort(-priority[pool], kind="stable")[:size - explore]]
            chosen = np.concatenate((remaining[:explore], exploit))
        selected[chosen] = True
        observations.append(chosen)
        evidence = reveal_evidence(chosen)
        if evidence.shape != (len(chosen),) or not torch.isfinite(evidence).all():
            raise ValueError("Invalid revealed evidence")
        outcomes.append(evidence)
        if policy == "refreshed" and stage < 3:
            indices = torch.as_tensor(np.concatenate(observations), device=low.device)
            current = field.updated_scores(prior, parents, slots, indices, torch.cat(outcomes), len(low))
    acquired = np.concatenate(observations)
    if len(acquired) != total or selected.sum() != total:
        raise RuntimeError("Unique observation budget mismatch")
    return acquired, torch.cat(outcomes), sizes
