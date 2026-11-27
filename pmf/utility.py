"""A common attention head for testing frozen feature-completion utility."""

import torch
from torch import nn


class UtilityAttentionClassifier(nn.Module):
    def __init__(self, feature_dim=768, hidden_dim=128, attention_dim=64):
        super().__init__()
        self.low_projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.GELU())
        self.high_projection = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.GELU())
        self.source = nn.Embedding(3, hidden_dim)
        self.attention_tanh = nn.Linear(hidden_dim, attention_dim)
        self.attention_sigmoid = nn.Linear(hidden_dim, attention_dim)
        self.attention_score = nn.Linear(attention_dim, 1)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, low, observed, queries=None):
        tokens = [self.low_projection(low.float()) + self.source.weight[0],
                  self.high_projection(observed.float()) + self.source.weight[1]]
        if queries is not None:
            tokens.append(self.high_projection(queries.float()) + self.source.weight[2])
        hidden = torch.cat(tokens, dim=1)
        scores = self.attention_score(self.attention_tanh(hidden).tanh()
                                      * self.attention_sigmoid(hidden).sigmoid()).float()
        pooled = (scores.softmax(dim=1) * hidden.float()).sum(dim=1)
        return self.classifier(pooled).squeeze(-1)
