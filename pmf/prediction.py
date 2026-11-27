"""Prediction-only controls: no diagnosis, variance or segmentation heads."""

import torch
from torch import nn

from .model import AttentionBlock, CoordinateEncoding, PMFConfig


class LocalFeaturePredictor(nn.Module):
    def __init__(self, kind, dimension=768, hidden=768):
        super().__init__()
        if kind not in ("parent", "sibling", "parent_sibling"):
            raise ValueError("Unknown local predictor")
        self.kind = kind
        inputs = dimension if kind == "parent" else dimension + 2
        if kind == "parent_sibling":
            inputs += dimension
        self.network = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.LayerNorm(hidden),
                                     nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, dimension))

    def forward(self, batch):
        parent, sibling, count = batch["parent_low"], batch["sibling_mean"], batch["sibling_count"]
        if self.kind == "parent":
            inputs = parent
        else:
            inputs = torch.cat((sibling, (count > 0).float()[..., None], count.float()[..., None] / 16.), -1)
            if self.kind == "parent_sibling":
                inputs = torch.cat((parent, inputs), -1)
        return self.network(inputs)


class ConditionalFeaturePredictor(nn.Module):
    """The PMF conditional-mean path, separated from its classification path."""

    def __init__(self, coordinates=True, config=None):
        super().__init__()
        self.config = config or PMFConfig()
        self.use_coordinates = coordinates
        c = self.config
        d = c.hidden_dim
        self.low_projection = nn.Linear(c.low_dim, d)
        self.high_projection = nn.Linear(c.high_dim, d)
        # Construct in both arms so seed-matched non-coordinate initial weights agree.
        self.coordinates = CoordinateEncoding(d, c.fourier_bands)
        self.observation_type = nn.Embedding(2, d)
        self.latents = nn.Parameter(torch.randn(1, c.num_latents, d) * .02)
        self.context_input = AttentionBlock(d, c.num_heads, c.dropout)
        self.context_layers = nn.ModuleList([AttentionBlock(d, c.num_heads, c.dropout)
                                             for _ in range(c.context_layers)])
        self.query_layers = nn.ModuleList([AttentionBlock(d, c.num_heads, c.dropout)
                                           for _ in range(c.query_layers)])
        self.mean_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, c.high_dim))

    def position(self, coords):
        if self.use_coordinates:
            return self.coordinates(coords)
        return coords.new_zeros((*coords.shape[:-1], self.config.hidden_dim))

    def forward(self, batch):
        low = self.low_projection(batch["low"]) + self.position(batch["low_coordinates"])
        high = self.high_projection(batch["observed"]) + self.position(batch["observed_coordinates"])
        context = torch.cat((low + self.observation_type.weight[0],
                             high + self.observation_type.weight[1]), 1)
        latents = self.context_input(self.latents.expand(low.shape[0], -1, -1), context)
        for layer in self.context_layers:
            latents = layer(latents, latents)
        index = batch["query_parents"]
        local = low.gather(1, index[..., None].expand(-1, -1, low.shape[-1]))
        outputs = []
        for start in range(0, local.shape[1], self.config.query_chunk_size):
            stop = start + self.config.query_chunk_size
            query = local[:, start:stop] + self.position(batch["query_coordinates"][:, start:stop])
            for layer in self.query_layers:
                query = layer(query, latents)
            outputs.append(self.mean_head(query))
        return torch.cat(outputs, 1)


def build_predictor(arm):
    if arm in ("parent", "sibling", "parent_sibling"):
        return LocalFeaturePredictor(arm)
    if arm in ("context_no_xy", "pmf"):
        return ConditionalFeaturePredictor(coordinates=arm == "pmf")
    raise ValueError(f"Unknown prediction arm: {arm}")
