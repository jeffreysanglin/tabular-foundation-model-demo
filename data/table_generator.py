"""Turn priors into batches of training-ready tables."""
from dataclasses import dataclass

import numpy as np
import torch

from .prior_generator import LinearPrior, QuadraticPrior, log_uniform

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
        x_loc_range=(-5.0, 5.0),
        x_scale_range=(0.5, 5.0),
        seed=None
    ):
        self.priors = priors if priors is not None else [LinearPrior(), QuadraticPrior()]
        self.n_rows = n_rows
        self.context_fraction = context_fraction
        self.x_loc_range = x_loc_range
        self.x_scale_range = x_scale_range
        self.rng = np.random.default_rng(seed)

    def draw_X(self):
        """Draw the feature values for one table, with a random centre and spread."""
        loc = self.rng.uniform(*self.x_loc_range)
        scale = log_uniform(self.rng, *self.x_scale_range)
        return self.rng.normal(loc, scale, size=self.n_rows)

    def draw_table(self):
        """Return a table as an [n_rows, 2] array (columns X, y) and the prior's name."""
        # Randomly select which prior to use.
        prior = self.priors[self.rng.integers(len(self.priors))]
        # Create X with height of n_rows
        X = self.draw_X()
        # Use broadcasting to compute the prior on X and then add noise.
        fX, _ = prior.sample(self.rng, X)
        y, _ = prior.add_noise(self.rng, fX)
        # Pair X and y row by row (like zip) into an [n_rows, 2] array.
        return np.column_stack([X, y]), prior.name

    def draw_batch(self, batch_size, device):
        """Return a TableBatch of batch_size tables with y hidden in the query rows."""
        # Create `batch_size` number of tables including the prior name.
        tables, names = zip(*(self.draw_table() for _ in range(batch_size)))
        targets = torch.as_tensor(np.stack(tables), dtype=torch.float32)

        # Randomly set a number of rows as "context" (for purposes of attention mask)
        # from context_fraction interval (e.g. (0.5, 0.9))
        n_context = int(self.rng.uniform(*self.context_fraction) * self.n_rows)

        # Build our hidden mask (for query rows)
        hidden_mask = torch.zeros_like(targets, dtype=torch.bool)
        hidden_mask[:, n_context:, -1] = True # hide y in query rows only

        inputs = targets.masked_fill(hidden_mask, 0.0) # Redact query row's y's to 0.

        return TableBatch(inputs, hidden_mask, targets, n_context, list(names)).to(device)