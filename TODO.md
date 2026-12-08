# TODO

## Data

- [x] Multi-feature priors: tables with k feature columns plus `y`.
  - **Moved into the implementation plan:** `docs/training_plan.md`, chunk T3 (causal-graph prior with 1–4 X columns per batch), which replaces the approach sketched below.
  - `draw_X` returns shape `(n_rows, k)`, each column with its own centre and spread.
  - `LinearPrior` uses a weight vector of shape `(k,)`: `X @ m + b`.
  - `QuadraticPrior` standardises each column; decide between per-feature squared terms and pairwise interactions.
  - Every table in a batch needs the same k, or padding plus a column mask.
  - `draw_table`, `hidden_mask[..., -1]` and the model need no change.

## Training

- [ ] Hide random feature cells during training, not only `y` in the query rows, so the model learns to fill in any column (the README's imputation goal).
  - Needs priors with more than one feature column (planned in `docs/training_plan.md`, chunk T3).
  - Pair it with a binned output head: predicting `X` from `y` can have more than one valid answer (for example, a quadratic), which a single Gaussian cannot represent.

## Time-series support

- [ ] Datetime positional embeddings for autoregressive data.
  - Simplest form: turn a datetime column into ordinary feature columns (sine/cosine calendar features, elapsed time). No architecture change.
  - Fuller form: compute a row embedding from each row's timestamp and add it to every cell in that row.
  - Both need causal masking in row attention (query rows see only earlier context rows) and time-series priors (for example, autoregressive or seasonal generators).
