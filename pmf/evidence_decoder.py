"""Diagnostic objectives acting directly on PMF's query decoder and mean head."""

from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F


class QueryEvidenceDecoder(nn.Module):
    def __init__(self, conditional):
        super().__init__()
        self.query_layers = deepcopy(conditional.query_layers)
        self.mean_head = deepcopy(conditional.mean_head)
        self.query_layers.requires_grad_(True)
        self.mean_head.requires_grad_(True)
        self.chunk_size = conditional.config.query_chunk_size

    def forward(self, query, context, local_base):
        outputs = []
        for start in range(0, query.shape[1], self.chunk_size):
            hidden = query[:, start:start + self.chunk_size]
            for layer in self.query_layers:
                hidden = layer(hidden, context)
            outputs.append(self.mean_head(hidden).float())
        return local_base.detach().float() + torch.cat(outputs, 1)


class WeakPatchTeacher(nn.Module):
    """Location-wise MIL evidence; frozen weights, differentiable w.r.t. features.

    These scores have slide-label supervision, not pixel-level tumor ground truth.
    """

    def __init__(self, observation_classifier):
        super().__init__()
        self.projection = deepcopy(observation_classifier.high_projection)
        self.classifier = deepcopy(observation_classifier.classifier)
        self.register_buffer("source", observation_classifier.source.weight[1].detach().clone())
        self.requires_grad_(False)

    def forward(self, features):
        return self.classifier(self.projection(features.float()) + self.source).float().squeeze(-1)


def bernoulli_kl(student, teacher, temperature=2.):
    target = (teacher.detach().float() / temperature).sigmoid()
    entropy = F.binary_cross_entropy_with_logits(teacher.detach().float() / temperature, target, reduction="none")
    cross_entropy = F.binary_cross_entropy_with_logits(student.float() / temperature, target, reduction="none")
    return (temperature ** 2 * (cross_entropy - entropy)).clamp_min(0)


def evidence_rank_loss(student, teacher, count=32):
    student, teacher = student.reshape(-1), teacher.detach().reshape(-1)
    k = min(count, max(1, len(teacher) // 10))
    top, bottom = teacher.topk(k).indices, (-teacher).topk(k).indices
    actual_difference = teacher[top, None] - teacher[bottom][None, :]
    selected = actual_difference >= 1.
    if not selected.any():
        return student.sum() * 0.
    predicted_difference = student[top, None] - student[bottom][None, :]
    return bernoulli_kl(predicted_difference[selected], actual_difference[selected]).mean()
