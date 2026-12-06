"""The full tabular transformer: embed a batch of tables, run the two-axis layers, predict hidden cells."""
import torch
import torch.nn as nn

from .embeddings import ColumnIdentityEmbedding, ContextNormaliser, ValueEmbedding
from .prediction_heads import (
    BinnedHead,
    GaussianHead,
    binned_ce,
    gaussian_nll,
    gaussian_to_original_units,
)
from .layers import TwoAxisLayer


class TabularModel(nn.Module):
    """Predict the hidden cells of each table in a TableBatch from its context rows."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.value_embedding = ValueEmbedding(config)
        self.column_identity = ColumnIdentityEmbedding(config)
        self.layers = nn.ModuleList(TwoAxisLayer(config) for _ in range(config.n_layers))
        self.prediction_heads = nn.ModuleDict({
            "gaussian": GaussianHead(config),
            "binned": BinnedHead(config)
        })

    def forward(self, batch, generator=None):
        """Returns each head's output (normalised units) and the normaliser fitted to this batch."""
        # Look at each columns typical value and std for context rows.
        normaliser = ContextNormaliser(self.config.clip_sd).fit(batch.inputs, batch.hidden_mask, batch.n_context)
        # Put every column on the same scale - "How many std's from col's mean?" Extremes capped at +-5
        z = normaliser.transform(batch.inputs)                             # [B, n, n_cols]
        B, n, n_cols = z.shape
        # Turn batch into embeddings and mark as hidden if masked.
        # Add together with a column identity embedding.
        x = self.value_embedding(z, batch.hidden_mask) + self.column_identity(B, n_cols, z.device, generator)
        # Perform the attention layers
        for layer in self.layers:                                          # 6 two-axis layers
            x = layer(x, batch.n_context)                                  # [B, n, n_cols, D] throughout
        # Create our outputs (still normalized).
        outputs = {name: head(x) for name, head in self.prediction_heads.items()}
        return outputs, normaliser

    def loss(self, batch, return_parts=False, generator=None):
        """Training loss on the hidden cells: Gaussian NLL + λ · binned cross-entropy, in normalised units."""
        outputs, normaliser = self(batch, generator)
        target_z = normaliser.transform(batch.targets, clip=False)
        nll = gaussian_nll(*outputs["gaussian"], target_z, batch.hidden_mask)
        bin_idx = self.prediction_heads["binned"].bin_index(target_z)
        ce = binned_ce(outputs["binned"], bin_idx, batch.hidden_mask)
        total = nll + self.config.binned_weight * ce
        if return_parts:
            res = (total, {"nll": nll, "ce": ce})
        else:
            res = total
        return res

    @torch.no_grad()
    def predict(self, batch, generator=None):
        """Mean and SD for every cell in original units, each [B, n, n_cols]; only hidden cells are meaningful."""
        outputs, normaliser = self(batch, generator)
        return gaussian_to_original_units(*outputs["gaussian"], normaliser)