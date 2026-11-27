"""A conditional spatial predictor with an observation-only diagnosis path.

Unobserved high-resolution features are intentionally absent from PMFBatch.
Training targets belong to the loss, never to the model's forward interface.
"""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class PMFConfig:
    low_dim: int = 768
    high_dim: int = 768
    hidden_dim: int = 256
    num_latents: int = 64
    num_heads: int = 8
    context_layers: int = 2
    query_layers: int = 2
    fourier_bands: int = 6
    dropout: float = 0.0
    query_chunk_size: int = 512
    log_variance_min: float = -6.0
    log_variance_max: float = 3.0
    use_coordinates: bool = True
    use_local_low_context: bool = True

    def __post_init__(self):
        positive = (self.low_dim, self.high_dim, self.hidden_dim, self.num_latents,
                    self.num_heads, self.context_layers, self.query_layers,
                    self.fourier_bands, self.query_chunk_size)
        if min(positive) <= 0:
            raise ValueError("Model dimensions and layer/chunk counts must be positive")
        if self.hidden_dim % self.num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if self.log_variance_min >= self.log_variance_max:
            raise ValueError("Invalid log variance bounds")


@dataclass
class PMFBatch:
    low_features: Tensor                 # [B, N_low, low_dim]
    low_coordinates: Tensor              # [B, N_low, 5]
    observed_features: Tensor            # [B, N_observed, high_dim]
    observed_coordinates: Tensor         # [B, N_observed, 5]
    observed_parent_indices: Tensor      # [B, N_observed], indices into low_features
    query_coordinates: Tensor            # [B, N_query, 5], contains no image features
    query_parent_indices: Tensor         # [B, N_query]
    low_valid: Tensor                     # [B, N_low], bool
    observed_valid: Tensor                # [B, N_observed], bool; zero observations OK
    query_valid: Tensor                   # [B, N_query], bool
    query_to_observed: Tensor | None = None  # [B, N_query], -1 = unobserved


@dataclass
class PMFOutput:
    slide_logits: Tensor                 # [B]
    predicted_features: Tensor           # [B, N_query, high_dim], standardized
    feature_log_variance: Tensor         # [B, N_query, high_dim]
    predicted_patch_logits: Tensor       # [B, N_query], tile tumor-presence logits
    field_logits: Tensor                 # observed logits overwrite known locations
    feature_uncertainty: Tensor          # mean feature variance, NOT lesion-miss risk
    observed_patch_logits: Tensor        # [B, N_observed]
    field_is_observed: Tensor             # [B, N_query], provenance flag
    hidden_query_mask: Tensor             # valid unobserved locations only
    context_latents: Tensor               # [B, num_latents, hidden_dim]


class CoordinateEncoding(nn.Module):
    """xy in aspect-preserving physical coordinates, plus log2 MPP and FOV."""

    def __init__(self, hidden_dim: int, bands: int):
        super().__init__()
        self.register_buffer("frequencies", 2.0 ** torch.arange(bands))
        self.projection = nn.Sequential(
            nn.Linear(5 + 4 * bands, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, coordinates: Tensor) -> Tensor:
        phase = coordinates[..., :2, None] * self.frequencies * math.pi
        encoding = torch.cat((coordinates, phase.sin().flatten(-2), phase.cos().flatten(-2)), -1)
        return self.projection(encoding)


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.key_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(4 * dim, dim), nn.Dropout(dropout),
        )

    def forward(self, query: Tensor, context: Tensor, context_valid: Tensor | None = None) -> Tensor:
        key = self.key_norm(context)
        update = self.attention(
            self.query_norm(query), key, key,
            key_padding_mask=None if context_valid is None else ~context_valid,
            need_weights=False,
        )[0]
        query = query + update
        return query + self.ffn(query)


class PredictiveMorphologyField(nn.Module):
    def __init__(self, config: PMFConfig = PMFConfig()):
        super().__init__()
        self.config = config
        d = config.hidden_dim
        self.register_buffer("low_mean", torch.zeros(config.low_dim))
        self.register_buffer("low_std", torch.ones(config.low_dim))
        self.register_buffer("high_mean", torch.zeros(config.high_dim))
        self.register_buffer("high_std", torch.ones(config.high_dim))
        self.register_buffer("statistics_ready", torch.tensor(False))
        self.low_projection = nn.Linear(config.low_dim, d)
        self.high_projection = nn.Linear(config.high_dim, d)
        self.coordinates = CoordinateEncoding(d, config.fourier_bands)
        self.observation_type = nn.Embedding(2, d)  # low actual / high actual
        self.latents = nn.Parameter(torch.randn(1, config.num_latents, d) * 0.02)
        self.context_input = AttentionBlock(d, config.num_heads, config.dropout)
        self.context_layers = nn.ModuleList([
            AttentionBlock(d, config.num_heads, config.dropout)
            for _ in range(config.context_layers)
        ])
        self.query_layers = nn.ModuleList([
            AttentionBlock(d, config.num_heads, config.dropout)
            for _ in range(config.query_layers)
        ])
        self.mean_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.high_dim))
        self.variance_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, config.high_dim))
        self.pool_v = nn.Linear(d, d // 2)
        self.pool_u = nn.Linear(d, d // 2)
        self.pool_score = nn.Linear(d // 2, 1)
        self.patch_head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1),
        )
        # Observed top-1 evidence provides a direct path for a rare positive tile.
        self.slide_head = nn.Sequential(
            nn.Linear(d + 2, d // 2), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(d // 2, 1),
        )

    @torch.no_grad()
    def set_feature_statistics(self, low_mean: Tensor, low_std: Tensor,
                               high_mean: Tensor, high_std: Tensor) -> None:
        """Statistics must be fitted on the training split only, separately by scale."""
        for name, value in (("low_mean", low_mean), ("low_std", low_std),
                            ("high_mean", high_mean), ("high_std", high_std)):
            target = getattr(self, name)
            if value.shape != target.shape or not torch.isfinite(value).all():
                raise ValueError(f"Invalid feature statistics: {name}")
            if name.endswith("std") and (value <= 0).any():
                raise ValueError(f"Feature scales must be positive: {name}")
            target.copy_(value)
        self.statistics_ready.fill_(True)

    def standardize_high(self, features: Tensor) -> Tensor:
        return (features - self.high_mean) / self.high_std

    def _position(self, coordinates: Tensor) -> Tensor:
        if self.config.use_coordinates:
            return self.coordinates(coordinates)
        return coordinates.new_zeros((*coordinates.shape[:-1], self.config.hidden_dim))

    @staticmethod
    def _clean(values: Tensor, valid: Tensor) -> Tensor:
        # Padding may contain NaNs; multiplying by zero would not remove them.
        return torch.where(valid.unsqueeze(-1), values, torch.zeros_like(values))

    @staticmethod
    def _gather(values: Tensor, indices: Tensor, valid: Tensor) -> Tensor:
        safe = torch.where(valid, indices, 0)
        return values.gather(1, safe.unsqueeze(-1).expand(-1, -1, values.shape[-1]))

    def _validate(self, batch: PMFBatch) -> None:
        c = self.config
        if not bool(self.statistics_ready):
            raise ValueError("Set training-only feature statistics before calling forward")
        if batch.low_features.ndim != 3 or batch.low_features.shape[1] == 0:
            raise ValueError("low_features must contain low-resolution observations")
        b, n_low, _ = batch.low_features.shape
        device = batch.low_features.device
        specs = [
            ("low", batch.low_features, batch.low_coordinates, batch.low_valid, c.low_dim),
            ("observed", batch.observed_features, batch.observed_coordinates, batch.observed_valid, c.high_dim),
        ]
        for name, features, coords, valid, dim in specs:
            if features.ndim != 3 or features.shape[0] != b or features.shape[2] != dim:
                raise ValueError(f"Invalid {name} feature dimensions")
            if coords.shape != (*features.shape[:2], 5) or valid.shape != features.shape[:2]:
                raise ValueError(f"Invalid {name} coordinates or mask shape")
            if valid.dtype != torch.bool:
                raise ValueError(f"{name}_valid must be boolean")
            if any(t.device != device for t in (features, coords, valid)):
                raise ValueError("All inputs must be on the same device")
            if not torch.isfinite(features[valid]).all() or not torch.isfinite(coords[valid]).all():
                raise ValueError(f"Nonfinite valid {name} inputs")
        if not batch.low_valid.any(dim=1).all():
            raise ValueError("Every slide needs at least one valid low-resolution observation")
        query = batch.query_coordinates
        if query.ndim != 3 or query.shape[0] != b or query.shape[2] != 5:
            raise ValueError("Invalid query coordinate shape")
        if batch.query_valid.shape != query.shape[:2] or batch.query_valid.dtype != torch.bool:
            raise ValueError("Invalid query_valid mask")
        if query.device != device or batch.query_valid.device != device:
            raise ValueError("All inputs must be on the same device")
        if not torch.isfinite(query[batch.query_valid]).all():
            raise ValueError("Nonfinite valid query coordinates")
        for indices, valid in ((batch.observed_parent_indices, batch.observed_valid),
                               (batch.query_parent_indices, batch.query_valid)):
            if indices.shape != valid.shape or indices.dtype != torch.long or indices.device != device:
                raise ValueError("Invalid parent indices")
            selected = indices[valid]
            if (selected < 0).any() or (selected >= n_low).any():
                raise ValueError("Parent index outside the low-resolution grid")
            safe = torch.where(valid, indices, 0)
            if not batch.low_valid.gather(1, safe)[valid].all():
                raise ValueError("A valid high-resolution tile points to a padded low-resolution tile")
        mapping = batch.query_to_observed
        if mapping is not None:
            if mapping.shape != batch.query_valid.shape or mapping.dtype != torch.long or mapping.device != device:
                raise ValueError("Invalid query_to_observed mapping")
            mapped = batch.query_valid & (mapping >= 0)
            if (mapping[batch.query_valid] < -1).any() or (mapping[mapped] >= batch.observed_features.shape[1]).any():
                raise ValueError("Observed query index outside the observed tile list")
            if mapped.any():
                safe = torch.where(mapped, mapping, 0)
                if not batch.observed_valid.gather(1, safe)[mapped].all():
                    raise ValueError("Query maps to a padded observation")
                coordinates = self._gather(batch.observed_coordinates, safe, mapped)
                if not torch.allclose(coordinates[mapped], query[mapped], atol=1e-5, rtol=1e-5):
                    raise ValueError("Mapped query and observed tile coordinates differ")
                if not torch.equal(batch.observed_parent_indices.gather(1, safe)[mapped],
                                   batch.query_parent_indices[mapped]):
                    raise ValueError("Mapped query and observed tile have different low-resolution parents")

    def forward(self, batch: PMFBatch) -> PMFOutput:
        self._validate(batch)
        c = self.config
        low_coords = self._clean(batch.low_coordinates, batch.low_valid)
        observed_coords = self._clean(batch.observed_coordinates, batch.observed_valid)
        query_coords = self._clean(batch.query_coordinates, batch.query_valid)
        low_z = (self._clean(batch.low_features, batch.low_valid) - self.low_mean) / self.low_std
        observed_z = self.standardize_high(self._clean(batch.observed_features, batch.observed_valid))
        low = self.low_projection(low_z) + self._position(low_coords)
        high = self.high_projection(observed_z) + self._position(observed_coords)
        context = torch.cat((low + self.observation_type.weight[0], high + self.observation_type.weight[1]), dim=1)
        context_valid = torch.cat((batch.low_valid, batch.observed_valid), dim=1)
        latents = self.context_input(self.latents.expand(low.shape[0], -1, -1), context, context_valid)
        for layer in self.context_layers:
            latents = layer(latents, latents)
        pool_scores = self.pool_score(self.pool_v(latents).tanh() * self.pool_u(latents).sigmoid())
        pooled = (pool_scores.softmax(dim=1) * latents).sum(dim=1)
        observed_local = self._gather(low, batch.observed_parent_indices, batch.observed_valid)
        if not c.use_local_low_context:
            observed_local = torch.zeros_like(observed_local)
        observed_logits = self.patch_head(high + observed_local + pooled[:, None]).squeeze(-1)
        observed_logits = observed_logits.masked_fill(~batch.observed_valid, 0)
        has_observed = batch.observed_valid.any(dim=1)
        if observed_logits.shape[1]:
            top_evidence = observed_logits.masked_fill(~batch.observed_valid, -torch.inf).amax(dim=1)
            top_evidence = torch.where(has_observed, top_evidence, 0)
        else:
            top_evidence = pooled.new_zeros(pooled.shape[0])
        slide = self.slide_head(torch.cat((pooled, top_evidence[:, None], has_observed[:, None].to(pooled.dtype)), -1)).squeeze(-1)
        means, log_variances, patch_logits = [], [], []
        for start in range(0, query_coords.shape[1], c.query_chunk_size):
            end = start + c.query_chunk_size
            coords = query_coords[:, start:end]
            valid = batch.query_valid[:, start:end]
            local = self._gather(low, batch.query_parent_indices[:, start:end], valid)
            if not c.use_local_low_context:
                local = torch.zeros_like(local)
            query = self._position(coords) + local
            for layer in self.query_layers:
                query = layer(query, latents)
            mean = self.mean_head(query)
            log_var = self.variance_head(query).clamp(c.log_variance_min, c.log_variance_max)
            logits = self.patch_head(self.high_projection(mean) + self._position(coords) + local + pooled[:, None]).squeeze(-1)
            means.append(self._clean(mean, valid))
            log_variances.append(self._clean(log_var, valid))
            patch_logits.append(logits.masked_fill(~valid, 0))
        shape = (*query_coords.shape[:2], c.high_dim)
        mean = torch.cat(means, 1) if means else low.new_empty(shape)
        log_var = torch.cat(log_variances, 1) if log_variances else low.new_empty(shape)
        predicted_logits = torch.cat(patch_logits, 1) if patch_logits else low.new_empty(query_coords.shape[:2])
        is_observed = torch.zeros_like(batch.query_valid)
        field = predicted_logits
        if batch.query_to_observed is not None and batch.observed_features.shape[1]:
            is_observed = batch.query_valid & (batch.query_to_observed >= 0)
            safe = torch.where(is_observed, batch.query_to_observed, 0)
            field = torch.where(is_observed, observed_logits.gather(1, safe), predicted_logits)
        uncertainty = log_var.exp().mean(dim=-1).masked_fill(~batch.query_valid, 0)
        uncertainty = uncertainty.masked_fill(is_observed, 0)
        return PMFOutput(slide, mean, log_var, predicted_logits, field, uncertainty,
                         observed_logits, is_observed, batch.query_valid & ~is_observed, latents)

