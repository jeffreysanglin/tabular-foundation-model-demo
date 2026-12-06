# Neural Net Implementation Plan

Last updated: 2026-11-27

Build the model in `model/` over chunks 2–8, consuming `TableBatch` from `data/table_generator.py`. Each chunk stops for review. This file details the model chunks listed in `docs/implementation_plan.md`, which remains the record.

## Data flow and shapes

B = tables per batch, n = rows, d = columns, D = `d_model` (128).

| Step | Module | Input | Output |
| --- | --- | --- | --- |
| 1 | `ContextNormaliser` | `inputs` [B, n, d], `n_context` | normalised values [B, n, d]; stats [B, 1, d] |
| 2 | `ValueEmbedding` | values + `hidden_mask` as [B, n, d, 2] | [B, n, d, D] |
| 3 | `ColumnIdentityEmbedding` | random [B, d, 32] | [B, 1, d, D], added to step 2 |
| 4 | `TwoAxisLayer` × 6 | [B, n, d, D] | [B, n, d, D] |
| 5 | `GaussianHead` | [B, n, d, D] | mean, log-variance [B, n, d] |
| 6 | `ContextNormaliser.inverse` | normalised mean, SD | prediction in original units |

Inside `TwoAxisLayer`, the two attentions are reshapes of the same tensor:

| Sub-block | Reshape | Queries | Keys and values |
| --- | --- | --- | --- |
| Across features | [B·n, d, D] | every cell in the row | every cell in the row |
| Across rows | [B·d, n, D] | every row | rows `[:n_context]` only |
| Feed-forward | [B, n, d, D] | each cell independently | n/a |

## Chunks

| # | Chunk | File | Classes and functions | Done when |
| --- | --- | --- | --- | --- |
| 2 | Config and blocks | `model/config.py`, `model/blocks.py` | `ModelConfig` (dataclass); `Attention` (pre-LayerNorm, residual, `F.scaled_dot_product_attention`, separate query and key/value inputs); `FeedForward` (pre-LayerNorm, residual, GELU) | Output shape equals input shape; keys excluded from key/value input cannot change the output |
| 3 | Two-axis layer | `model/layers.py` | `TwoAxisLayer` (across features, then across rows, then feed-forward) | Changing a query row leaves other query rows' outputs unchanged; shuffling rows permutes outputs |
| 4 | Normaliser and value embedding | `model/embeddings.py` | `ContextNormaliser` (`fit`, `transform`, `inverse`; context rows only, clip inputs to ±5 SD); `ValueEmbedding` (`Linear(2, D)` on [value, `is_hidden`]) | Statistics ignore query rows; changing a hidden cell's raw value does not change the embedding |
| 5 | Column identity embedding | `model/embeddings.py` | `ColumnIdentityEmbedding` (random 32-number vector per table and column, `Linear(32, D)`; optional seed for repeatable predictions) | With the seed fixed, shuffling columns permutes outputs |
| 6 | Gaussian head and loss | `model/heads.py` | `GaussianHead` (MLP to mean and log-variance, clamped to −10 to 10); `gaussian_nll(mean, log_var, target, hidden_mask)`; heads held in an `nn.ModuleDict` so chunk 8 can add one | Loss is finite on a random batch; inverse-normalised mean is in the original units |
| 7 | Full model and training step | `model/tabular_model.py`, `model/__init__.py` | `TabularModel` with `forward(batch)`, `loss(batch)`, `predict(batch)` | One forward and backward pass runs on CUDA; parameter count is about 1.6 M; loss falls when overfitting one fixed batch for about 200 steps |
| 8 | Binned head | `model/heads.py` | `BinnedHead` (softmax over 64 bins spanning ±5 SD); `binned_ce`; combined loss NLL + λ·CE, λ = 1 | Both heads train together; combined loss is finite and falls on one fixed batch |

> [!IMPORTANT]
> **⚑⚑⚑ FLAG FOR CHUNK 6: review these before writing the head ⚑⚑⚑**
> - **Residual stream:** every cell, including the hidden `y`, is a 128-number vector from the embedding (chunk 4) to the last layer. Residual connections (`x + f(x)`) require that fixed width; only the head reduces it.
> - **What the head reads:** a small MLP maps the hidden `y` cell's final 128-number encoding to 2 numbers, μ and log σ². μ is the mean of the predicted distribution N(μ, σ²) for that `y`, not the mean of the 128 numbers and not a random sample.
> - **log_var clamp:** applied to the head's log σ² output before the loss. A hard clamp has zero gradient beyond its bounds; consider a soft clamp (scaled tanh).
> - **Back to original units:** ŷ = μ × SD_context + mean_context, and σ_y = σ × SD_context.

Each chunk ends with a short check you run locally on CUDA, collected in `model/example_model.ipynb` (one section per chunk, like `data/example_prior_generator.ipynb`). Formal tests come later.

## Design choices

- **Attention code:** a small custom `Attention` class around `F.scaled_dot_product_attention`, rather than `nn.MultiheadAttention`. It is about 25 lines, shows the query, key and value projections explicitly, and still uses PyTorch's fused GPU kernels.
- **Naming:** "across features" and "across rows" instead of "column attention" and "row attention". The old names are ambiguous: "column attention" could mean attention within a column or across columns.
- **Loss space:** compute losses on normalised values; convert to original units only in `predict`.
- **Targets are not clipped:** only inputs are clipped to ±5 SD. Clipping targets would stop the model predicting values beyond the context range.
- **Precision:** float32 first. Mixed precision (bfloat16 autocast) is a later speed-up, after loss curves look right.

## Pitfalls

- **Leakage:** the normaliser must use context rows only, and row attention must slice keys and values to `[:n_context]`.
- **Reshapes:** use `reshape`, not `view`, after `transpose`; a non-contiguous tensor makes `view` fail.
- **Division by zero:** add a small epsilon to the context SD; a table can have near-constant `X`.
- **One `n_context` per batch:** the slice relies on the generator's shared split. Real tables with scattered hidden rows will need a per-row attention mask (deferred).

## Out of scope

The full training loop (AdamW, warm-up and cosine schedule, evaluation, checkpoints) is the next plan, once chunk 7 shows the model can learn one batch.

## Loss and regularisation

- **Loss:** Gaussian negative log-likelihood on hidden cells only, in normalised units: ½·(log σ² + (y − μ)² / σ²), averaged. Chunk 8 adds cross-entropy over bins.
- **Normalisation:** LayerNorm (pre-LayerNorm), not BatchNorm. BatchNorm would mix statistics across different tables in a batch.
- **Dropout:** 0. Every batch is new synthetic data, so the model cannot memorise it.
- **Weight decay:** small (about 0.01, AdamW), for optimisation stability rather than overfitting; not applied to LayerNorm weights or biases. Set in the training plan.

## Decisions

| Decision | Choice |
| --- | --- |
| Attention implementation | Custom `Attention` with `F.scaled_dot_product_attention` |
| Sub-block names | `across_features`, `across_rows` |
| Where checks live | `model/example_model.ipynb`, very short |
| Binned head size | 64 bins over ±5 SD, λ = 1 |
