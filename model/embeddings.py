"""Turn raw table values into cell vectors: context-only normalisation and value embedding."""
import torch
import torch.nn as nn


class ContextNormaliser:
    """Standardise each column of each table using its visible context cells only."""

    def __init__(self, clip_sd=5.0, eps=1e-6):
        self.clip_sd = clip_sd
        self.eps = eps
        self.mean = None    # [B, 1, n_cols] after fit
        self.std = None     # [B, 1, n_cols] after fit

    def fit(self, values, hidden_mask, n_context):
        """Compute per-table, per-column mean and SD from rows [0, n_context), ignoring hidden cells."""
        #Grab first n context rows
        ctx = values[:, :n_context]
        # If it doesn't have the hidden_mask, treat as visible.
        visible = ~hidden_mask[:, :n_context]
        # Count all the visible rows.
        count = visible.sum(dim=1, keepdim=True).clamp(min=1)
        # Average the context values. 
        self.mean = (ctx * visible).sum(dim=1, keepdim=True) / count
        # Get the variance
        var = (((ctx - self.mean) * visible) ** 2).sum(dim=1, keepdim=True) / count
        # Convert to std and add eps to std to avoid 0-division.
        self.std = var.sqrt() + self.eps
        return self

    def transform(self, values, clip=True):
        """Raw values -> standardised values; clipped to ±clip_sd for model inputs."""
        # Calculate the z scores
        z = (values - self.mean) / self.std
        return z.clamp(-self.clip_sd, self.clip_sd) if clip else z

    def inverse(self, z):
        """Standardised values -> original units."""
        # Back-convert to original values.
        return z * self.std + self.mean


class ValueEmbedding(nn.Module):
    """Embed each cell's standardised value (inputs), hidden flag into d_model-number vector."""

    def __init__(self, config):
        super().__init__()
        self.proj = nn.Linear(2, config.d_model)

    def forward(self, z, hidden_mask):
        """z, hidden_mask: [B, n, n_cols]. Returns [B, n, n_cols, d_model]."""
        z = z.masked_fill(hidden_mask, 0.0)                         # hidden cells carry no value
        features = torch.stack([z, hidden_mask.float()], dim=-1)    # [B, n, n_cols, 2]: value, is_hidden
        return self.proj(features)


class ColumnIdentityEmbedding(nn.Module):
    """Give each column a random tag so the model can tell columns apart without using their order."""

    def __init__(self, config):
        super().__init__()
        self.col_id_dim = config.col_id_dim
        self.proj = nn.Linear(config.col_id_dim, config.d_model)    # learned; the random ids are not

    def forward(self, B, n_cols, device, generator=None):
        """Returns [B, 1, n_cols, d_model]: one tag per table and column, shared by every row.
        Where: 
        - B = batch size
        - n_cols = number of columns in each table.
        """
        ids = torch.randn(B, n_cols, self.col_id_dim, device=device, generator=generator)   # new draw each call
        return self.proj(ids).unsqueeze(1)                                             # add a row axis of size 1