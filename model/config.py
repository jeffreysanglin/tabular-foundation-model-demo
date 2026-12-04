"""Hyperparameters for the tabular transformer."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Every setting the model needs, in one place."""
    d_model: int = 128                      # width of each cell's K vector per token. Increasing grows D^2
    n_heads: int = 4                        # attention heads; d must be divisible by n_heads. Increase n_heads to get more distinct attention patterns.
    n_layers: int = 6                       # In TabPFN tokens (cells) attend to all cells in row AND all cells in context rows
    d_ff: int = 512                         # width of weight layers in feed forward hidden
    dropout: float = 0.0                    # typically prevents overfitting, but unnecessary with synthetic data.
    col_id_dim: int = 32                    # random column-identity vector size; helps model know which values are in which columns. redrawn every pass. Doesn't learn from this vec.
    clip_sd: float = 5.0                    # After normalizing X (inputs), set any value to +-5 before embedded.
    log_var_range: tuple = (-10.0, 10.0)    # clamp for the Gaussian head
    n_bins: int = 64                        # number of bins to assign prediction probabilities to. e.g. 10 could mean predicting 0-1, 1-2, ... 9-10.

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")