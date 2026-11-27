"""Slide classification metrics and paired, stratified bootstrap AUROC."""

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def classification_metrics(frame):
    labels = frame.label.to_numpy(dtype=int)
    probability = frame.probability.to_numpy(dtype=float)
    prediction = probability >= .5
    clipped = np.clip(probability, 1e-7, 1 - 1e-7)
    result = {"auroc": float(roc_auc_score(labels, probability)),
              "auprc": float(average_precision_score(labels, probability)),
              "macro_f1_at_0p5": float(f1_score(labels, prediction, average="macro", zero_division=0)),
              "sensitivity_at_0p5": float(prediction[labels == 1].mean()),
              "specificity_at_0p5": float((~prediction[labels == 0]).mean()),
              "bce": float(-(labels * np.log(clipped) + (1 - labels) * np.log1p(-clipped)).mean()),
              "slides": len(frame), "positive_slides": int(labels.sum())}
    for lesion in ("micro", "macro"):
        selected = (labels == 0) | (frame.lesion_class.to_numpy() == lesion)
        y = labels[selected]
        result[lesion + "_slide_auroc"] = float(roc_auc_score(y, probability[selected])) if len(np.unique(y)) == 2 else None
    return result


def bootstrap_seedmean_auc(probability, positive, negative, positive_samples, negative_samples):
    """AUC averaged over fixed model seeds, with paired within-class slide resamples."""
    probability = np.asarray(probability)
    output = []
    for start in range(0, len(positive_samples), 250):
        pos = probability[:, positive[positive_samples[start:start + 250]]]
        neg = probability[:, negative[negative_samples[start:start + 250]]]
        comparison = pos[..., :, None] - neg[..., None, :]
        auc = ((comparison > 0) + .5 * (comparison == 0)).mean(axis=(-1, -2))
        output.append(auc.mean(axis=0))
    return np.concatenate(output)
