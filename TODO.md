# TODO

## Training

- [ ] Hide random feature cells during training, not only `y` in the query rows, so the model learns to fill in any column (the README's imputation goal).
  - Needs priors with more than one feature column.
  - Pair it with a binned output head: predicting `X` from `y` can have more than one valid answer (for example, a quadratic), which a single Gaussian cannot represent.

## Time-series support

- [ ] Datetime positional embeddings for autoregressive data.
  - Simplest form: turn a datetime column into ordinary feature columns (sine/cosine calendar features, elapsed time). No architecture change.
  - Fuller form: compute a row embedding from each row's timestamp and add it to every cell in that row.
  - Both need causal masking in row attention (query rows see only earlier context rows) and time-series priors (for example, autoregressive or seasonal generators).
