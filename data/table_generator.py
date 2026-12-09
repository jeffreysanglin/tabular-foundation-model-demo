"""Turn priors into batches of training-ready tables."""
from dataclasses import dataclass

import numpy as np
import torch

from .prior_generator import CausalGraphPrior

# -------------------------------------------------------------------------------------
# Batch container
# -------------------------------------------------------------------------------------

@dataclass
class TableBatch:
    """A batch of B tables, each with n rows and n_cols columns.

    Rows [0, n_context) are context rows; the remaining rows are query rows.
    """
    inputs: torch.Tensor                 # [B, n, n_cols] float32; hidden cells set to 0
    hidden_mask: torch.Tensor            # [B, n, n_cols] bool; True where a cell is hidden
    targets: torch.Tensor                # [B, n, n_cols] float32; true values, including hidden cells
    n_context: int                       # Number of context rows
    prior_names: list                    # List of priors to use.

    def to(self, device):
        """Send a copy of the batch to the given device."""
        return TableBatch(
            inputs=self.inputs.to(device),
            hidden_mask=self.hidden_mask.to(device),
            targets=self.targets.to(device),
            n_context=self.n_context,
            prior_names=self.prior_names,
        )
    
    @classmethod
    def from_targets(cls, targets, n_context, prior_names):
        """Hide y in the query rows of a [B, n, n_cols] tensor and package it as a batch."""
        hidden_mask = torch.zeros_like(targets, dtype=torch.bool)
        hidden_mask[:, n_context:, -1] = True                   # [every table, context rows only, last column]
        inputs = targets.masked_fill(hidden_mask, 0.0)          # redact the hidden cells to 0
        return cls(inputs, hidden_mask, targets, n_context, list(prior_names)) # return the class


# -------------------------------------------------------------------------------------
# Generator
# -------------------------------------------------------------------------------------

class TableBatchGenerator:
    """Sample synthetic tables from a set of priors and hide y in the query rows."""

    def __init__(
        self,
        priors=None,
        n_rows=64,
        context_fraction=(0.5, 0.9),
        n_features_range=(1, 4),
        seed=None
    ):
        self.priors = priors if priors is not None else [CausalGraphPrior()]
        self.n_rows = n_rows
        self.context_fraction = context_fraction
        self.n_features_range = n_features_range
        self.rng = np.random.default_rng(seed)

        # Fail now, not mid-training, if a prior can't make the widest table we might ask for.
        too_narrow = [p.name for p in self.priors
                      if p.max_features is not None and p.max_features < n_features_range[1]]
        if too_narrow:
            raise ValueError(
                f"Priors {too_narrow} support fewer than {n_features_range[1]} X columns; "
                f"use n_features_range=(1, 1) with them."
            )

    def draw_table(self, n_features):
        """Return a table as an [n_rows, n_features + 1] array (X columns, then y) and the prior's name."""
        prior = self.priors[self.rng.integers(len(self.priors))]
        X, y = prior.sample_table(self.rng, self.n_rows, n_features)
        return np.column_stack([X, y]), prior.name

    def draw_batch(self, batch_size, device):
        """Return a TableBatch of batch_size tables with y hidden in the query rows."""
        # One X-column count per batch: np.stack needs every table in the batch to be the same width.
        n_features = int(self.rng.integers(self.n_features_range[0], self.n_features_range[1] + 1))
        
        # Create `batch_size` number of tables including the prior name.
        tables, names = zip(*(self.draw_table(n_features) for _ in range(batch_size)))
        targets = torch.as_tensor(np.stack(tables), dtype=torch.float32)

        # Randomly set a number of rows as "context" (for purposes of attention mask)
        # from context_fraction interval (e.g. (0.5, 0.9))
        n_context = int(self.rng.uniform(*self.context_fraction) * self.n_rows)

        # Build our hidden mask (for query rows)
        hidden_mask = torch.zeros_like(targets, dtype=torch.bool)
        hidden_mask[:, n_context:, -1] = True # hide y in query rows only

        inputs = targets.masked_fill(hidden_mask, 0.0) # Redact query row's y's to 0.

        return TableBatch(inputs, hidden_mask, targets, n_context, list(names)).to(device)