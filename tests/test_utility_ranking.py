import numpy as np
import pandas as pd
import torch

from experiments.utility_metrics import classification_metrics
from experiments.utility_ranking import metrics_from_logits


def test_raw_logit_ranking_keeps_order_lost_by_fp32_sigmoid():
    logits = torch.tensor([18., 20., -8., -5.])
    probability = logits.sigmoid().numpy()
    assert probability[0] == probability[1] == 1.
    frame = pd.DataFrame({"label": [0, 1, 0, 1], "logit": logits.numpy(),
                          "probability": probability, "lesion_class": ["negative", "micro", "negative", "macro"]})
    assert classification_metrics(frame)["auroc"] == .625
    assert metrics_from_logits(frame)["auroc"] == .75


def test_logits_and_accurate_sigmoid_give_same_rank_metrics():
    logits = np.array([-2., .3, .3, 2.])
    frame = pd.DataFrame({"label": [0, 0, 1, 1], "logit": logits,
                          "probability": np.exp(-np.logaddexp(0., -logits)),
                          "lesion_class": ["negative", "negative", "micro", "macro"]})
    original, raw = classification_metrics(frame), metrics_from_logits(frame)
    assert original["auroc"] == raw["auroc"]
    assert original["auprc"] == raw["auprc"]
