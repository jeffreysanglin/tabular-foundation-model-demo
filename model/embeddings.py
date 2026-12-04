"""Turn raw table values into cell vectors: context-only normalisation and value embedding."""
import torch
import torch.nn as nn


class ContextNormaliser:
    """Standardise each column of each table using its visible context cells only."""

    def __init__(self, clip_sd=5.0, eps=1e-6):
        self.clip_sd = clip_sd
        self.eps = eps
        self.mean = None    # [B, 1, d] after fit
        self.std = None     # [B, 1, d] after fit

    def fit(self, values, hidden_mask, n_context):
        """Compute per-table, per-column mean and SD from rows [0, n_context), ignoring hidden cells."""
        ctx = values[:, :n_context]
        visible = ~hidden_mask[:, :n_context]
        count = visible.sum(dim=1, keepdim=True).clamp(min=1)
        self.mean = (ctx * visible).sum(dim=1, keepdim=True) / count
        var = (((ctx - self.mean) * visible) ** 2).sum(dim=1, keepdim=True) / count
        self.std = var.sqrt() + self.eps          # eps: a near-constant column must not divide by 0
        return self

    def transform(self, values, clip=True):
        """Raw values -> standardised values; clipped to ±clip_sd for model inputs."""
        z = (values - self.mean) / self.std
        return z.clamp(-self.clip_sd, self.clip_sd) if clip else z

    def inverse(self, z):
        """Standardised values -> original units."""
        return z * self.std + self.mean


class ValueEmbedding(nn.Module):
    """Embed each cell's standardised value and hidden flag into a d_model-number vector."""

    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(2, config.d_model)

    def forward(self, z, hidden_mask):
        """z, hidden_mask: [B, n, d]. Returns [B, n, d, d_model]."""
        z = z.masked_fill(hidden_mask, 0.0)                         # hidden cells carry no value
        features = torch.stack([z, hidden_mask.float()], dim=-1)    # [B, n, d, 2]: value, is_hidden
        return self.proj(features)