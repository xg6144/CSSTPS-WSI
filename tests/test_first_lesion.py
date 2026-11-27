from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.first_lesion_dense import hidden_tiles, recall_threshold
from experiments.first_lesion_score import first_hits
from experiments.whole_slide_inference import JointInference
from pmf.lesion_search import SearchContext, discovery_targets, round_sizes, spaced_choices
from pmf.segmentation import ObservedROIDecoder
from pmf.whole_grid_field import WholeGridField


def test_raw_adapted_decoder_reuses_fit_interpolation_and_restores_runtime():
    previous = torch.get_deterministic_debug_mode()
    seen = []

    def decoder(features, size):
        seen.append(torch.are_deterministic_algorithms_enabled())
        return features[0]

    system = SimpleNamespace(decoder_name="boundary-hard-fixed", decoder=decoder)
    features = [torch.ones(1, 4, 4, 4)]
    try:
        torch.use_deterministic_algorithms(False)
        JointInference.mask_logits(system, features)
        assert not torch.are_deterministic_algorithms_enabled()
        system.decoder_name = "original"
        JointInference.mask_logits(system, features)
        assert seen == [True, False]
    finally:
        torch.set_deterministic_debug_mode(previous)


def test_first_lesion_reward_removes_repeated_components_and_excludes_itcs():
    labels = np.array([0, 2, 2, 3, 7, 0])
    any_hit, first_hit = discovery_targets(labels, [2, 3], [1, 4])
    np.testing.assert_array_equal(any_hit, [0, 1, 1, 1, 0, 0])
    np.testing.assert_array_equal(first_hit, [0, 0, 0, 1, 0, 0])


def test_spaced_selection_accounts_for_batch_anchors_and_fills_dense_quota():
    grid = np.array([[0, 0], [0, 1], [0, 3], [0, 4], [5, 5]])
    pool = np.array([1, 2, 3, 4])
    scores = np.array([0., 10., 9., 8., 1.])
    np.testing.assert_array_equal(spaced_choices(grid, pool, scores, 2, [0]), [2, 4])
    np.testing.assert_array_equal(spaced_choices(grid, pool, scores, 4, [0]), [2, 4, 1, 3])
    assert spaced_choices(grid, pool, scores, 0).size == 0


def test_batch_completion_never_credits_a_lesion_before_its_observation():
    f, c = first_hits([0, 1, 0, 1, 2, 3], [1, 2, 3, 4], [2, 2, 2, 0])
    np.testing.assert_array_equal(f, [2, 5, 6, -1])
    np.testing.assert_array_equal(c, [2, 6, 6, -1])
    assert sum(round_sizes(119, 5)) == 5
    with pytest.raises(ValueError):
        round_sizes(50, 1)


def test_recall_constraint_preserves_each_positive_case_including_ties():
    a = np.array([.5, .9, .3])
    b = np.array([.4, .8, .4])
    mask = np.ones(3, dtype=bool)
    p = [(a, b, mask), (np.array([.6, .8]), np.array([.25, .9]), mask[:2])]
    cut = recall_threshold(p)
    assert cut == .25
    for orig, new, positive in p:
        assert (new[positive] >= cut).sum() >= (orig[positive] >= .5).sum()


def test_first_policy_reads_unique_tiles_only_after_ranking():
    torch.manual_seed(5)
    grid = np.indices((20, 20)).reshape(2, -1).T
    parents = torch.tensor((grid[:, 0] // 4) * 5 + grid[:, 1] // 4)
    low = torch.randn(25, 12)
    field = WholeGridField(feature_dim=12, hidden=8).eval()
    with torch.inference_mode():
        ctx = SearchContext(field, field, low, parents, grid)
        head = {"weight": np.zeros(13, dtype=np.float32), "bias": np.float32(0)}
        callbacks = []
        def reveal(ids):
            assert not set(ids).intersection(x for batch in callbacks for x in batch)
            callbacks.append(ids.copy())
            return torch.ones(len(ids))
        ids, scores, sizes = ctx.observe(5, "first_lesion", reveal, head)
    np.testing.assert_array_equal(ids, np.concatenate(callbacks))
    assert len(ids) == len(scores) == 20 and [len(x) for x in callbacks] == sizes


def test_dense_tap_preserves_one_feature_per_input_during_replay(monkeypatch):
    class Reader:
        class Pool:
            map = staticmethod(map)
        pool = Pool()
        def tile(self, scale, i):
            return torch.full((3, 4, 4), float(i))
    def fake_pyramid(_, pixels):
        return [pixels[:, :1].expand(-1, 8, -1, -1)]
    monkeypatch.setattr("experiments.first_lesion_dense.pyramid", fake_pyramid)
    model = ObservedROIDecoder(in_channels=(8,), width=8).eval()
    maps = hidden_tiles(Reader(), np.arange(65), None, model, torch.device("cpu"))
    assert maps.shape == (65, 8, 4, 4) and maps.dtype == torch.bfloat16
