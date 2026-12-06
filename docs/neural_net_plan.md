# Neural Net Implementation Plan

Last updated: 2026-12-06

Build the model in `model/` over chunks 2–8, consuming `TableBatch` from `data/table_generator.py`. Chunks 2–7 are done and run end to end on CUDA; chunk 8 (binned head) is proposed. This file details the model chunks listed in `docs/implementation_plan.md`, which remains the record.

## Data flow and shapes

B = tables per batch, n = rows, n_cols = columns, D = `d_model` (128).

| Step | Module | Input | Output |
| --- | --- | --- | --- |
| 1 | `ContextNormaliser` | `inputs` [B, n, n_cols], `n_context` | normalised values [B, n, n_cols]; stats [B, 1, n_cols] |
| 2 | `ValueEmbedding` | values + `hidden_mask` as [B, n, n_cols, 2] | [B, n, n_cols, D] |
| 3 | `ColumnIdentityEmbedding` | random [B, n_cols, 32] | [B, 1, n_cols, D], added to step 2 |
| 4 | `TwoAxisLayer` × 6 | [B, n, n_cols, D] | [B, n, n_cols, D] |
| 5 | `GaussianHead` | [B, n, n_cols, D] | mean, log-variance [B, n, n_cols] |
| 5b | `BinnedHead` (chunk 8) | [B, n, n_cols, D] | logits [B, n, n_cols, 64] |
| 6 | `gaussian_to_original_units` | normalised mean, log-variance | mean and SD in original units |

Inside `TwoAxisLayer`, the two attentions are reshapes of the same tensor:

| Sub-block | Reshape | Queries | Keys and values |
| --- | --- | --- | --- |
| Across features | [B·n, n_cols, D] | every cell in the row | every cell in the row |
| Across rows | [B·n_cols, n, D] | every row | rows `[:n_context]` only |
| Feed-forward | [B, n, n_cols, D] | each cell independently | n/a |

## Chunks

| # | Chunk | File | Classes and functions | Done when | Status |
| --- | --- | --- | --- | --- | --- |
| 2 | Config and blocks | `model/config.py`, `model/blocks.py` | `ModelConfig`; `Attention` (pre-LayerNorm, residual, `F.scaled_dot_product_attention`, keys and values from the first `n_kv` tokens); `FeedForward` (pre-LayerNorm, residual, GELU) | Output shape equals input shape; excluded keys cannot change the output | Done |
| 3 | Two-axis layer | `model/layers.py` | `TwoAxisLayer` (across features, then across rows, then feed-forward) | Changing a query row leaves other rows unchanged; shuffling rows permutes outputs | Done |
| 4 | Normaliser and value embedding | `model/embeddings.py` | `ContextNormaliser` (`fit`, `transform`, `inverse`); `ValueEmbedding` (`Linear(2, D)` on [value, `is_hidden`]) | Statistics ignore query rows; a hidden cell's raw value does not change its embedding | Done |
| 5 | Column identity embedding | `model/embeddings.py` | `ColumnIdentityEmbedding` (random 32-number tag per table and column, learned `Linear(32, D)`; optional seed) | With the tags fixed, swapping columns only swaps outputs | Done |
| 6 | Gaussian head and loss | `model/prediction_heads.py` | `GaussianHead` (LayerNorm, MLP, soft-clamped log-variance); `gaussian_nll`; `gaussian_to_original_units` | Loss is finite; predictions convert back to original units | Done |
| 7 | Full model and training step | `model/tabular_model.py`, `model/__init__.py` | `TabularModel` with `forward`, `loss`, `predict`; heads in `output_heads` (`nn.ModuleDict`) | 1,609,090 parameters; loss 1.577 → −0.06 over 200 steps on one batch (CUDA) | Done |
| 8 | Binned head | `model/prediction_heads.py`, `model/tabular_model.py`, `model/config.py` | `BinnedHead` (64 bins over ±5 SD, edges as buffers, `bucketize` for the true bin, probability-weighted mean); `binned_ce`; total loss NLL + λ·CE with λ = `binned_weight` | Both heads train together; cross-entropy starts near ln 64 ≈ 4.16 and falls on one fixed batch | Proposed |

> [!WARNING]
> **Open bug on `main`:** `TabularModel.__init__` creates `self.prediction_heads`, but `forward` reads `self.output_heads`, so the first forward pass raises `AttributeError`. Chunk 8's `__init__` change (`self.output_heads = nn.ModuleDict(...)`) fixes it.

> [!IMPORTANT]
> **Chunk 6 flag (resolved):**
> - **Residual stream:** every cell, including the hidden `y`, is a 128-number vector from the embedding to the last layer; only the head reduces it.
> - **What the head reads:** μ is the mean of the predicted distribution N(μ, σ²), not the mean of the 128 numbers and not a random sample.
> - **log_var clamp:** implemented as a soft clamp (scaled tanh), so the gradient never reaches 0.
> - **Back to original units:** ŷ = μ × SD_context + mean_context, and σ_y = σ × SD_context.

Each chunk ends with a short check run locally on CUDA, collected in `model/example_model.ipynb`. Formal tests come later.

## Design choices

- **Attention code:** a small custom `Attention` class around `F.scaled_dot_product_attention`, rather than `nn.MultiheadAttention`; it shows the query, key and value projections explicitly and still uses fused GPU kernels.
- **Naming:**
  - "Across features" and "across rows", not "column attention" and "row attention", which are ambiguous.
  - Output heads live in `prediction_heads.py` and `self.output_heads`, so "head" is not confused with attention heads.
  - The column count is `n_cols`, not `d`, so it is not confused with `d_model`.
- **Loss space:** losses use normalised values; only `predict` converts to original units.
- **Targets are not clipped:** only inputs are clipped to ±5 SD, so the model can predict beyond the context range.
- **Precision:** float32 first; bfloat16 mixed precision is a later speed-up.

## Pitfalls

- **Leakage:** the normaliser uses context rows only, and row attention slices keys and values to `[:n_context]`.
- **Reshapes:** use `reshape`, not `view`, after `transpose`.
- **Division by zero:** a small epsilon is added to the context SD.
- **One `n_context` per batch:** real tables with scattered hidden rows will need a per-row attention mask (deferred).
- **Bins:** uniform bins leave the outer bins rarely used; quantile bins and neighbour-aware label smoothing are options to compare after chunk 8.

## Loss and regularisation

- **Loss:** Gaussian negative log-likelihood on hidden cells, in normalised units; chunk 8 adds λ · cross-entropy over bins.
- **Normalisation:** LayerNorm (pre-LayerNorm, plus a LayerNorm at the start of each head), not BatchNorm, which would mix statistics across tables.
- **Dropout:** 0, because every batch is new synthetic data.
- **Weight decay:** small (about 0.01, AdamW), for stability; set in the training plan.

## Out of scope

The full training loop (AdamW, warm-up and cosine schedule, gradient clipping, bfloat16, validation, checkpoints) is the next plan, after chunk 8.

## Decisions

| Decision | Choice |
| --- | --- |
| Attention implementation | Custom `Attention` with `F.scaled_dot_product_attention` |
| Sub-block names | `across_features`, `across_rows` |
| Output heads | `prediction_heads.py`, `self.output_heads` |
| Column count name | `n_cols` |
| Where checks live | `model/example_model.ipynb`, very short |
| Binned head | 64 uniform bins over ±5 SD; λ = `binned_weight` = 1 |
