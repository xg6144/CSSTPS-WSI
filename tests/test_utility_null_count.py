import torch

from experiments import utility_null_control_v2


def test_mean_query_control_matches_actual_available_query_count(monkeypatch):
    rows = [{"inputs": (torch.randn(1, 3, 768), torch.randn(1, 4, 768), None),
             "audit": {"query_count": count}} for count in (325, 488, 490, 512)]
    monkeypatch.setattr(utility_null_control_v2, "load_classifier_rows", lambda *args: (rows, None))
    actual = utility_null_control_v2.null_rows("scattered", 42, "fit")
    for row in actual:
        assert row["inputs"][2].shape == (1, row["audit"]["query_count"], 768)
        assert row["inputs"][2].dtype == torch.float16
        assert not row["inputs"][2].any()
