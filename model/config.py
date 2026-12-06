"""Hyperparameters for the tabular transformer."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Every setting the model needs, in one place."""
    d_model: int = 128                      # width of every cell's vector; Q, K, V are split into n_heads heads of d_key = d_model / n_heads
    n_heads: int = 4                        # attention heads; d_model must be divisible by n_heads. Increase n_heads to get more distinct attention patterns.
    n_layers: int = 6                       # In TabPFN tokens (cells) attend to all cells in row AND all cells in context rows. Number of times perform two-axis attention.
    d_ff: int = 512                         # width of weight layers in feed forward hidden
    dropout: float = 0.0                    # typically prevents overfitting, but unnecessary with synthetic data.
    col_id_dim: int = 32                    # random column-identity vector size; helps model know which values are in which columns. redrawn every pass. Projections learned, tags not.
    clip_sd: float = 5.0                    # After normalizing X (inputs), set any value to +-5 before embedded (including X and y cols).
    log_var_range: tuple = (-10.0, 10.0)    # clamp for the Gaussian head
    n_bins: int = 64                        # number of bins to assign prediction probabilities to. e.g. 10 could mean predicting range of 10 (from clip_sd) over 10 bins: each bin as 1 SD.
    binned_weight: float = 1.0              # Lambda: weight of the binned cross-entropy in total loss.

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")