"""Residual building blocks: multi-head attention and feed-forward."""
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    """Pre-LayerNorm multi-head attention with a residual connection.

    Every token is a query. Keys and values come from the first `n_kv` tokens,
    or from all tokens when `n_kv` is None.
    """

    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.dropout = config.dropout
        self.norm = nn.LayerNorm(config.d_model)
        self.q_proj = nn.Linear(config.d_model, config.d_model)        # W_Q
        self.kv_proj = nn.Linear(config.d_model, 2 * config.d_model)   # W_K and W_V together
        self.out_proj = nn.Linear(config.d_model, config.d_model)      # W_O

    def _split_heads(self, t):
        """[N, L, D] -> [N, heads, L, d_key], with d_key = D / heads.

        N: number of independent attention groups (e.g. rows, or columns, across the batch).
        L: number of tokens in each group (same across all heads; all tokens for queries; n_kv tokens for keys/values).
        D: width of each token's vector (d_model).
        """
        N, L, D = t.shape
        return t.reshape(N, L, self.n_heads, D // self.n_heads).transpose(1, 2)

    def forward(self, x, n_kv=None):
        """x: [N, L, D]. Returns [N, L, D]."""
        h = self.norm(x)
        kv = h if n_kv is None else h[:, :n_kv]                 # key tokens: all, or the first n_kv
        q = self._split_heads(self.q_proj(h))                    # Q = x · W_Q, per head
        k, v = (self._split_heads(t) for t in self.kv_proj(kv).chunk(2, dim=-1))   # K, V per head
        out = F.scaled_dot_product_attention(                    # softmax(Q·Kᵀ / √d_key) · V
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        )
        N, _, L, _ = out.shape
        out = out.transpose(1, 2).reshape(N, L, -1)              # join heads back to D
        return x + self.out_proj(out)                            # · W_O, then add the residual


class FeedForward(nn.Module):
    """Pre-LayerNorm two-layer MLP with a residual connection, applied to each token."""

    def __init__(self, config):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return x + self.net(x)