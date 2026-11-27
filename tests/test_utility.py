import copy

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
import torch

from pmf.utility import UtilityAttentionClassifier
from experiments.utility_data import classifier_inputs
from experiments.utility_metrics import bootstrap_seedmean_auc, classification_metrics


def test_classifier_is_invariant_to_within_source_token_order():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = UtilityAttentionClassifier(12, 16, 7).eval()
    low, observed, query = torch.randn(1, 4, 12), torch.randn(1, 7, 12), torch.randn(1, 5, 12)
    original = model(low, observed, query)
    shuffled = model(low[:, [2, 0, 3, 1]], observed.flip(1), query.flip(1))
    torch.testing.assert_close(original, shuffled, atol=2e-7, rtol=2e-6)


def test_query_features_can_influence_classifier_and_head_learns():
    torch.manual_seed(17)
    model = UtilityAttentionClassifier(12, 16, 7)
    low, observed, query = torch.randn(1, 4, 12), torch.randn(1, 7, 12), torch.randn(1, 5, 12, requires_grad=True)
    logits = model(low, observed, query)
    logits.square().sum().backward()
    assert query.grad.abs().sum() > 0
    assert model.classifier.weight.grad.abs().sum() > 0
    assert torch.isfinite(model(low, observed)).all()


class ForbiddenTeacher(dict):
    def __getitem__(self, key):
        if key == "oracle_query":
            raise AssertionError("Teacher query accessed outside oracle control")
        return super().__getitem__(key)


@pytest.mark.parametrize("arm", ["observed_only", "local_continue", "global_residual", "old_pmf"])
def test_nonoracle_classifier_input_never_reads_teacher(arm):
    batch = {"low": torch.randn(1, 3, 12), "observed": torch.randn(1, 4, 12)}
    bundle = ForbiddenTeacher(batch=batch)
    predicted = torch.randn(5, 12)
    low, high, query = classifier_inputs(bundle, arm, predicted)
    assert low is batch["low"] and high is batch["observed"]
    if arm == "observed_only":
        assert query is None
    else:
        torch.testing.assert_close(query, predicted[None])


def test_oracle_control_explicitly_receives_real_query_features():
    teacher = torch.randn(1, 5, 12)
    bundle = {"batch": {"low": torch.randn(1, 3, 12), "observed": torch.randn(1, 4, 12)},
              "oracle_query": teacher}
    assert classifier_inputs(bundle, "oracle_query")[2] is teacher
    with pytest.raises(ValueError, match="Completion"):
        classifier_inputs(bundle, "global_residual")


def test_bootstrap_auc_matches_sklearn_with_ties_and_repeated_slides():
    y = np.array([0, 1, 0, 1, 0, 1])
    p = np.array([[.1, .4, .4, .6, .8, .8], [.2, .4, .6, .8, .2, .4]])
    pos, neg = np.flatnonzero(y), np.flatnonzero(y == 0)
    pi = np.array([[0, 1, 2], [0, 0, 1], [2, 2, 2]])
    ni = np.array([[0, 1, 2], [2, 1, 1], [0, 2, 0]])
    actual = bootstrap_seedmean_auc(p, pos, neg, pi, ni)
    expected = []
    for positive, negative in zip(pi, ni):
        ids = np.concatenate((pos[positive], neg[negative]))
        expected.append(np.mean([roc_auc_score(y[ids], seed[ids]) for seed in p]))
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def test_subgroup_metrics_are_slide_based_and_threshold_is_fixed():
    frame = pd.DataFrame({"label": [0, 0, 1, 1], "probability": [.1, .4, .3, .9],
                          "lesion_class": ["negative", "negative", "micro", "macro"]})
    metrics = classification_metrics(frame)
    assert metrics["micro_slide_auroc"] == .5
    assert metrics["macro_slide_auroc"] == 1.
    assert metrics["sensitivity_at_0p5"] == .5
    assert metrics["specificity_at_0p5"] == 1.
