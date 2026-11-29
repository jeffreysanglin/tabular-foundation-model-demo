"""Hyperparameters for the tabular transformer."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Every setting the model needs, in one place."""
    d_model: int = 128                      # width of each cell's vector
    n_heads: int = 4                        # attention heads; must divide d_model
    n_layers: int = 6                       # two-axis layers
    d_ff: int = 512                         # feed-forward hidden width
    dropout: float = 0.0                    # fresh synthetic data every batch
    col_id_dim: int = 32                    # random column-identity vector size
    clip_sd: float = 5.0                    # clip normalised inputs to ±clip_sd
    log_var_range: tuple = (-10.0, 10.0)    # clamp for the Gaussian head
    n_bins: int = 64                        # binned head (chunk 8)

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")