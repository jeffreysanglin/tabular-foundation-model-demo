# Tabular Model: Architecture and Embeddings Plan

Last updated: 2026-11-25

> This file is the record of the plan; update it at the end of each session.

Build a PyTorch transformer that treats each table cell as a token, alternates attention across columns and rows, and uses no row positional embedding. Data generation is done (chunks 0–1); model code starts at chunk 2. Work runs in nine chunks; each stops for review.

## At a glance

```
Input batch            values [B, n, d], hidden_mask, n_context
        │
Normalise each column  mean and SD from context cells only, clip to ±5 SD
        │
Cell embedding         Linear([value, is_hidden]) + random column identity → 128
        │
┌─ Two-axis layer, pre-LayerNorm, repeated 6 times ─────────────────┐
│  Column attention   →   Row attention          →   Feed-forward   │
│  (cells in one row)     (context rows only)        (512, GELU)    │
└───────────────────────────────────────────────────────────────────┘
        │
Gaussian head          mean and log-variance per hidden cell
        │
Prediction             de-normalised to the column's original scale
```

The two-axis layer is the model's core; chunks 2–3 build it, chunks 4–5 build the embedding above it, and chunk 6 builds the head below it.

## Architecture

Cell tokens with two-axis attention can predict any missing cell, which is the README goal. A row-token design is cheaper but can only predict one fixed target column.

Within each table, context rows have known values and query rows have `y` hidden; the paper calls them training and test samples. The same attention pattern runs in pretraining and on a real table: each cell sees its whole row, then its column in the context rows only.

### Worked example

One table from `LinearPrior` (about y = 2x + 1): 8 rows × 2 columns = 16 tokens.

| Row | X | y | Role |
| --- | --- | --- | --- |
| 1–5 | 0.5, 1.0, 1.5, 2.0, 3.0 | 2.1, 2.9, 4.2, 4.8, 7.1 | context |
| 6 | 1.2 | hidden (true 3.5) | query |
| 7 | 2.5 | hidden (true 6.0) | query |
| 8 | 0.8 | hidden (true 2.4) | query |

The hidden `y` cell in row 6:

1. Normalise with rows 1–5 only (mean X 1.6, mean y 4.22).
2. Embed as value 0 with `is_hidden = 1`.
3. Across the row: attend to X = 1.2.
4. Down the column: attend to the `y` cells of rows 1–5, never rows 7–8.
5. After 6 layers, output a mean and SD, for example 3.4 ± 0.2 (illustrative).

In pretraining, the loss scores the true 3.5 against that output. On a real table, 3.4 ± 0.2 is the answer.

### Starting settings

| Setting | Start value |
| --- | --- |
| Width (d_model) | 128 |
| Attention heads | 4 |
| Layers | 6, each: column attention, row attention, feed-forward (pre-LayerNorm) |
| Feed-forward width | 512, GELU |
| Dropout | 0 (each batch is fresh synthetic data) |
| Parameters | about 1.6 M |
| Table size | up to 128 rows × 8 columns |
| Output head | Gaussian mean and log-variance, NLL loss. Head code accepts a second head; a binned head is added in chunk 8, once training runs |

## Embeddings

| Component | Choice | Why |
| --- | --- | --- |
| Value (replaces word embedding) | `Linear([value, is_hidden])` to 128 | Cells are continuous; there is no vocabulary |
| Normalisation | Per column, context rows only, clip to ±5 SD | Query targets cannot leak through the scale |
| Column identity | Random 32-number vector per column (one-fourth of d_model) through a learned linear layer, resampled each pass | Separates columns without giving their order meaning |
| Row position | None | Row order carries no meaning |

Checks will confirm that shuffling rows only permutes predictions, and that a hidden cell's raw value never affects output.

## Work chunks

Chunks 0–1 are merged into `main`; chunk 2 is next. Model code goes in `model/`; formal tests come later.

| # | Chunk | Objective | Done when | Status |
| --- | --- | --- | --- | --- |
| 0 | Setup: `requirements.txt`, `utils.py`, `TODO.md`; fix `QuadraticPrior` | Setup | `check_device()` returns `"cuda"` on your machine | Approved |
| 1 | Table batch generator: `data/table_generator.py`; `draw_batch` returns `inputs`, `hidden_mask`, `targets`, `n_context` | Data | One call returns a batch of tables from both priors as tensors, with `y` hidden in query rows only | Approved |
| 2 | `ModelConfig`, attention and feed-forward blocks | 1 | Output shapes match; masked keys get zero weight | Not started |
| 3 | Two-axis layer | 1 | Queries are independent; row shuffle permutes outputs | Not started |
| 4 | Normaliser and value embedding | 2 | Statistics ignore query rows; hidden values do not leak | Not started |
| 5 | Column identity embedding | 2 | Column shuffle permutes outputs | Not started |
| 6 | Gaussian head and loss, built to accept a second head | 1 | Loss is finite; output de-normalises | Not started |
| 7 | Full model and one training step | All | One forward and backward pass on a generated batch runs on CUDA | Not started |
| 8 | Binned head alongside the Gaussian head | 1 | Both heads train together; combined loss is finite | Not started |

### Deferred

- In `TODO.md`: multi-feature priors, hiding random feature cells, datetime positional embeddings.
- Not yet planned: preparing real tables for prediction when rows with hidden `y` are scattered rather than last.

## Decisions

| Decision | Choice |
| --- | --- |
| Token | One per cell |
| Layout | `model/` package; shared helpers in root `utils.py` |
| Hardware | NVIDIA GPU with CUDA, run locally |
| Training target | Hide `y` in query rows; random cells deferred to `TODO.md` |
| Output head | Gaussian first; binned added as a second head in chunk 8 |

## Pitfalls

- Leakage: query rows must not shape normalisation or attend to each other.
- Gaussian NLL: clamp log-variance to −10 to 10, or gradients explode.
- Priors: one-feature priors will not generalise to real multi-column tables.
- Memory: row attention grows with n²; keep n at or below 128.
- Random column vectors: predictions vary slightly between draws; average several draws at inference.

## Sources

- [Hollmann et al. (2025), Nature 637, 319–326](https://www.nature.com/articles/s41586-024-08328-6): one representation per cell; attention across a row's features, then across a column's samples; test rows attend only to training rows; random feature embeddings; piecewise-constant (binned) regression output.
