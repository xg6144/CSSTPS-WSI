"""Linear probes: balanced logistic fit and frozen linear scoring."""

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F


def logistic(x, y, weights=None):
    model = LogisticRegression(C=.01, class_weight="balanced", max_iter=500, random_state=42)
    model.fit(x, y, sample_weight=weights)
    if max(model.n_iter_) >= 500:
        raise ValueError("Verifier did not converge")
    return {"weight": torch.from_numpy(model.coef_.astype(np.float32)),
            "bias": torch.from_numpy(model.intercept_.astype(np.float32))}


def linear(x, state):
    return F.linear(x.float(), state["weight"], state["bias"]).flatten()
