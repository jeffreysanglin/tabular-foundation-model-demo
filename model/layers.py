"""Two-axis transformer layer for tables: attention across features, then across rows."""
import torch.nn as nn

from .blocks import Attention, FeedForward


class TwoAxisLayer(nn.Module):
    """One layer over a grid of cell tokens.

    1. Across features: each cell attends to the other cells in its row.
    2. Across rows: each cell attends to the same column in the context rows only.
    3. Feed-forward: each cell is processed on its own.
    """

    def __init__(self, config):
        super().__init__()
        self.across_features = Attention(config)     # attend to columns in the same row
        self.across_rows = Attention(config)         # attend to context values in same column.
        self.feed_forward = FeedForward(config)

    def forward(self, x, n_context):
        """x: [B, n, n_cols, D] (tables, rows, columns, width). Returns the same shape."""
        B, n, n_cols, D = x.shape

        # 1. Across features: one group per row  -> [B*n, n_cols, D]
        x = self.across_features(x.reshape(B * n, n_cols, D)).reshape(B, n, n_cols, D)

        # 2. Across rows: one group per column  -> [B*n_cols, n, D]
        #    Queries are all n rows; keys and values are the first n_context rows.
        x = x.transpose(1, 2).reshape(B * n_cols, n, D)
        x = self.across_rows(x, n_kv=n_context)
        x = x.reshape(B, n_cols, n, D).transpose(1, 2)    # back to [B, n, n_cols, D]

        # 3. Feed-forward on every cell
        return self.feed_forward(x)