"""Hard high-resolution tile budgets and simple acquisition controls.

These controls have no statistical lesion-miss guarantee. Scores must be
computed from low-resolution and already-observed information only.
"""

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor


@dataclass
class ObservationBudget:
    num_candidates: int
    fraction: float
    observed: set[int] = field(default_factory=set, init=False)

    def __post_init__(self):
        if self.num_candidates < 0 or not 0 <= self.fraction <= 1:
            raise ValueError("Invalid high-resolution budget")

    @property
    def limit(self) -> int:
        # Floor keeps a discrete budget strictly within the requested fraction.
        return math.floor(self.num_candidates * self.fraction)

    @property
    def remaining(self) -> int:
        return self.limit - len(self.observed)

    def record(self, indices: list[int]) -> None:
        proposed = set(indices)
        if len(proposed) != len(indices) or proposed & self.observed:
            raise ValueError("Duplicate high-resolution reads are not allowed; use the cache")
        if any(i < 0 or i >= self.num_candidates for i in proposed):
            raise ValueError("Candidate index outside the tissue grid")
        if len(indices) > self.remaining:
            raise ValueError("High-resolution observation budget exceeded")
        self.observed.update(proposed)


def select_candidates(budget: ObservationBudget, count: int, method: str = "random",
                      scores: Tensor | None = None, generator: torch.Generator | None = None) -> list[int]:
    """Return new indices; recording occurs after successful image reads/encoding.

    A failed partial read still has a time/I/O cost; end-to-end measurements must
    include it even though it does not create a usable observed feature.
    """
    if count < 0:
        raise ValueError("count must be nonnegative")
    available = [i for i in range(budget.num_candidates) if i not in budget.observed]
    count = min(count, budget.remaining, len(available))
    if count == 0:
        return []
    if method == "random":
        order = torch.randperm(len(available), generator=generator).tolist()
    elif method == "score":
        if scores is None or scores.shape != (budget.num_candidates,):
            raise ValueError("Need one score per candidate")
        selected_scores = scores.detach().cpu()[available]
        if not torch.isfinite(selected_scores).all():
            raise ValueError("Acquisition scores must be finite")
        order = torch.argsort(selected_scores, descending=True, stable=True).tolist()
    else:
        raise ValueError("Unknown acquisition control; use random or score")
    return [available[i] for i in order[:count]]

