# 2026-11-25: Table generator

## Context vs query rows
- "Training" and "test" rows are two kinds of row inside one table, not the two phases of the model's life. The same attention pattern runs in pretraining and at inference.
- Context rows have `y` known; query rows have `y` hidden. It is `fit` and `predict` in one forward pass.
- Each query row attends to **all** context rows (no "preceding" window, no loop; one matrix operation) and never to other query rows, so one query cannot change another's prediction.
- `n_context` is an input, not a model choice: random (50–90 %) in pretraining, set by which rows have known `y` at inference. With no known `y`, there is nothing to infer from.
- The row restriction resembles encoder–decoder cross-attention more than an LLM causal mask. `hidden_mask` is a data mask (which cells are hidden), not an attention mask.

## Positional encodings for datetime
- Ordinary tables get no row positional embedding: row order carries no meaning, and predictions should not change when rows are shuffled.
- Time series are the exception. Options: turn a datetime column into ordinary features (sine/cosine calendar terms, elapsed time), or compute a row embedding from each timestamp and add it to every cell in the row.
- Either way needs causal masking (query rows see only earlier context rows), which is where the LLM-style triangular mask applies, plus time-series priors (autoregressive, seasonal). Deferred in `TODO.md`.

## Smaller ones
- One token per cell. TabPFN's default packs two features of a row into one token, which is why it shuffles column order across an ensemble.
- Homoscedastic noise means one shared SD per table, with a different random draw for every row.

## My learnings

> [!NOTE]
> "We have the prior generator, but we also need the class that will turn those priors into viable input spreadsheets."
> The data generator became the first objective: it fixes the input format before any model code depends on it.

> [!NOTE]
> "Permutation invariance: ohhh, it's shuffling the column orders, especially due to column pairing."
> Yes. Shuffling changes which features share a token and redraws the random column vectors; averaging over shuffles smooths both out.

> [!NOTE]
> "Is anyone doing positional embeddings based on datetime columns? I imagine that could help with autoregressive data."
> Yes, in forecasting transformers. It is the one case where rows have a meaningful order.

> [!NOTE]
> "So this is more similar to the causal mask in an LLM."
> Same kind of mechanism (an attention mask), different pattern: every query sees the same fixed context set, and context rows see each other in both directions.

> [!NOTE]
> "The screenshot shows that each point gets different amounts added based on the normal distribution for that noise SD."
> Correct: rows share the distribution, not the noise value.

> [!NOTE]
> "`targets` is effectively the entire batch of raw data pre-masking."
> Yes: the full, un-normalised table. The loss reads only `targets[hidden_mask]`.

> [!NOTE]
> "`column_stack` is sort of like Python `zip`: take two sequences and pair their values."
> Row by row, yes. `zip(*...)` in `draw_batch` does the reverse: it unzips (table, name) pairs.

### From my comments in `data/table_generator.py`

> [!NOTE]
> `# Use broadcasting to compute the prior on X and then add noise.`
> Scalar parameters broadcast over the whole `X` column; the noise is drawn at full size and added element by element.

> [!NOTE]
> `# Randomly set a number of rows as "context" (for purposes of attention mask)`
> `n_context` is the boundary row attention will slice on: keys and values come from `[:n_context]`, queries from every row.

> [!NOTE]
> `# Build our hidden mask (for query rows)` and `# Redact query row's y's to 0.`
> The hidden mask marks cells; `masked_fill` zeroes them. Only query rows' `y` is hidden; context `y` stays visible.

> [!NOTE]
> `# Create X with height of n_rows`
> One `X` value per row; with multi-feature priors this becomes `(n_rows, k)`.
