"""Precision-controlled acquisition scores and separate planning/readout inputs."""

import torch


@torch.no_grad()
def ensemble_scores(teacher, predictions, precision):
    """Score predicted features only; never accept actual query features or labels.

    The teacher's linear layers, not just the final variance, must use the
    requested precision. Source predicted features keep their existing storage
    precision. Probabilities and population variance are evaluated in float32.
    """
    if precision not in ("bf16", "fp32"):
        raise ValueError("Expected bf16 or fp32 teacher execution")
    if predictions.ndim != 3 or predictions.shape[0] < 2:
        raise ValueError("Expected at least two [query, feature] predictions")
    if not torch.isfinite(predictions).all():
        raise ValueError("Predictions must be finite")
    with torch.autocast(predictions.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
        # Preserve the original per-model sigmoid dispatch and vector shape.
        # A sigmoid on the stacked matrix can differ in its last CPU vector lane.
        probability = torch.stack([teacher(value[None])[0].float().sigmoid() for value in predictions])
    return {"mean": probability.mean(0), "variance": probability.var(0, unbiased=False)}


def assemble_readout(low, observed, actual_query, predicted_query, acquired, readout):
    """Reveal actual features only at already-selected indices.

    Predictions can guide both policies while their use by the diagnostic
    classifier is independently controlled by readout.
    """
    if readout not in ("actual_only", "actual_plus_predicted"):
        raise ValueError("Unknown readout condition")
    if actual_query.shape != predicted_query.shape or actual_query.ndim != 3:
        raise ValueError("Actual/predicted queries must have identical [batch, query, feature] shapes")
    if acquired.dtype != torch.long or acquired.ndim != 1 or len(acquired.unique()) != len(acquired):
        raise ValueError("Acquired indices must be unique one-dimensional int64 values")
    if len(acquired) and (int(acquired.min()) < 0 or int(acquired.max()) >= actual_query.shape[1]):
        raise ValueError("Acquired indices outside query candidate set")
    actual = torch.cat((observed, actual_query[:, acquired]), 1)
    remaining = None
    if readout == "actual_plus_predicted":
        keep = torch.ones(actual_query.shape[1], dtype=torch.bool, device=acquired.device)
        keep[acquired] = False
        remaining = predicted_query[:, keep]
    return low, actual, remaining
