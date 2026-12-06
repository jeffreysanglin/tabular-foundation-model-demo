"""Output heads: turn each cell's final vector into a predictive distribution."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianHead(nn.Module):
    """Predict a normal distribution N(mean, exp(log_var)) for every cell, in normalised units."""

    def __init__(self, config):
        super().__init__()
        self.log_var_min, self.log_var_max = config.log_var_range
        self.mlp = nn.Sequential(
            nn.LayerNorm(config.d_model), #Normalize outputs before predicting.
            nn.Linear(config.d_model, config.d_model), # allows from 128 to preds non-linear.
            nn.GELU(),
            nn.Linear(config.d_model, 2),                # 128 numbers -> mean, raw log-variance
        )

    def forward(self, x):
        """x: [B, n, n_cols, D]. Returns mean and log_var, each [B, n, n_cols]."""
        mean, raw_log_var = self.mlp(x).unbind(dim=-1) #unbind "un" stacks the tensor.
        return mean, self._soft_clamp(raw_log_var)

    def _soft_clamp(self, t):
        """Stretch/squash smoothly into (min, max); gradient never reaches exactly 0."""
        mid = (self.log_var_max + self.log_var_min) / 2
        half = (self.log_var_max - self.log_var_min) / 2
        return mid + half * torch.tanh((t - mid) / half) # tanh, s-curve pattern.


def gaussian_nll(mean, log_var, target, hidden_mask):
    """Average Gaussian negative log-likelihood over hidden cells only, in normalised units.

    Penalizes confident and wrong predictions most: a small sigma with a mean far from the target.

    Args:
        mean:        [B, n, n_cols] predicted mean for every cell.
        log_var:     [B, n, n_cols] predicted log-variance (log sigma^2) for every cell.
        target:      [B, n, n_cols] true values, normalised with the context statistics (not clipped).
        hidden_mask: [B, n, n_cols] bool; True for the cells the loss is scored on.

    Returns:
        Scalar tensor: the mean of nll over the hidden cells.
    """
    nll = 0.5 * (log_var + (target - mean) ** 2 * torch.exp(-log_var) + math.log(2 * math.pi))
    return nll[hidden_mask].mean()


def gaussian_to_original_units(mean, log_var, normaliser):
    """Normalised (mean, log_var) -> (mean, SD) in each table's original units."""
    return normaliser.inverse(mean), torch.exp(0.5 * log_var) * normaliser.std


class BinnedHead(nn.Module):
    """Predict a histogram over fixed bins of normalised value for every cell (a piecewise-constant distribution)."""

    def __init__(self, config):
        super().__init__()
        edges = torch.linspace(-config.clip_sd, config.clip_sd, config.n_bins + 1)   # 65 edges -> 64 bins
        self.register_buffer("edges", edges)                                         # moves with .to(device); not learned
        self.register_buffer("centres", (edges[:-1] + edges[1:]) / 2)
        self.mlp = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.n_bins),                # one score (logit) per bin
        )

    def forward(self, x):
        """x: [B, n, n_cols, D]. Returns logits [B, n, n_cols, n_bins]."""
        return self.mlp(x)

    def bin_index(self, target):
        """Bin each target falls in, [B, n, n_cols]; values beyond ±clip_sd go to the end bins."""
        # contiguous ensures tensors ordered in memory. bucketize finds the right bin.
        return torch.bucketize(target.contiguous(), self.edges[1:-1].contiguous())

    def mean(self, logits):
        """Point prediction: probability-weighted average of the bin centres, in normalised units."""
        return (logits.softmax(dim=-1) * self.centres).sum(dim=-1)


def binned_ce(logits, bin_idx, hidden_mask):
    """Cross-entropy of the true bin, averaged over hidden cells.

    Args:
        logits:      [B, n, n_cols, n_bins] bin scores for every cell.
        bin_idx:     [B, n, n_cols] index of the bin holding each true value.
        hidden_mask: [B, n, n_cols] bool; True for the cells the loss is scored on.
    """
    return F.cross_entropy(logits[hidden_mask], bin_idx[hidden_mask])     # [k, n_bins] and [k]