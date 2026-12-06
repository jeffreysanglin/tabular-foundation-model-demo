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

# 2026-12-04: Neural net (attention and config)

## Attention mechanics
- `Attention(Q, K, V) = softmax(Q·Kᵀ / √d_key) · V`.
- Each token's q, k, v come from its vector x times learned weights: `q = x·W_Q`, `k = x·W_K`, `v = x·W_V`. The weights are shared by all tokens; each head has its own set.
- `Q·Kᵀ` is a grid of dot products: entry (i, j) = query i · key j. Each dot product sums over the d_key numbers in one vector, never over tokens.
- d_key is the length of each q/k vector (32 here), not the number of tokens. Dividing by √d_key keeps scores at a standard deviation of about 1 whatever the head width.
- Softmax exponentiates, then divides by the total: weights are positive, sum to 1, keep the score order and sharpen differences. It is the smooth version of "pick the highest".
- Each query's output is a weighted average of **all** key tokens' V, not only the highest-weighted one. V belongs to the key tokens; the output belongs to the query and has length d_v (usually = d_key).
- Spreadsheet version: one row per (query token, key token) pair is a cross join; `MMULT(Q, TRANSPOSE(K))` gives the same scores without repeating values.

## Heads and shapes
- D = `d_model` = 128 is the width of every token's vector. Heads split that vector (4 × 32); every head sees every token. L (tokens per group) is the same in every head.
- N = independent attention groups (rows or columns across the batch). Heads split the vector; groups split the tokens.
- Head outputs are joined per token (4 × 32 = 128) and multiplied by W_O.

## Two-axis layers
- Still token against token, but restricted: each cell attends to its row (across features), then to its column in the context rows (across rows).
- Cost n·d·(n + d) instead of (n·d)² for full attention. TabPFN calls it "two-way attention"; the general idea is axial attention.
- The two attention steps run in sequence, not side by side: `across_rows` takes `across_features`' outputs as its inputs.
- Features first means a context row's `y` already carries its X when the hidden `y` compares against it, so the comparison is between X–y pairs.
- `across_rows` stays within one column: `y` cells attend to context `y` cells, and X cells to context X cells.
- X cells learn from other rows' X cells too, and can carry the `y` values of similar rows back to the hidden `y` in the next layer.

## Inside the layer
- **Residual stream:** every cell stays a 128-number vector from the embedding to the last layer, because `x + f(x)` needs a fixed width. 128 is a capacity choice, unrelated to the data's size.
- **Feed-forward block** (an MLP: linear layers with an activation between): 128 → 512 → GELU → 128. Expand into candidate features, gate them, combine back. The reverse shape of an autoencoder, and not trained to reconstruct.
- **GELU:** GELU(x) = x · Φ(x) uses capital Φ, the cumulative area, not lowercase φ, the bell curve's height. It dips below 0 (to −0.17 near x = −0.75) because x falls faster than Φ(x) shrinks; that is harmless in a hidden layer.
- **Gaussian head:** a small MLP maps the hidden `y` cell's 128-number encoding to μ and log σ². μ is the mean of the predicted distribution N(μ, σ²), not the mean of the 128 numbers and not a random sample.

## Config cheat sheet
- `d_model`: vector width; raise if underfitting.
- `n_heads`: keep each head at 32–64 numbers.
- `n_layers`: rounds of row–column exchange; first to raise if underfitting.
- `d_ff`: 4 × `d_model`.
- `dropout`: 0, because every batch is new data.
- `col_id_dim`: length of a random column tag. Like a positional embedding, but it marks identity, not order.
- `clip_sd`: clips normalised inputs, not gradients.
- `log_var_range`: clamps the head's log σ² so the loss stays finite. A hard clamp has no gradient beyond its bounds.
- `n_bins`: more bins give finer resolution but less training signal per bin. Consider quantile bins or label smoothing.

## Training choices
- Loss: Gaussian negative log-likelihood on hidden cells, in normalised units.
- LayerNorm, not BatchNorm, which would mix statistics across unrelated tables.
- Weight decay: small, for stability, not overfitting.
- Gradient clipping caps the update size when a batch produces a huge gradient.
- Mixed precision (bfloat16) runs matrix maths in 16-bit for speed and memory.

## My learnings

> [!NOTE]
> "Oh, so QKᵀ isn't a dot product?"
> It is many: one dot product per query–key pair, each summed over the vector's numbers.

> [!NOTE]
> "It only holds because we repeat token 1's Q on every row for each key token."
> That layout is a cross join. The matrix form gets the same scores without repeating anything.

> [!NOTE]
> "So why isn't d = 5?"
> d_key counts the numbers inside one vector, not the tokens. Dividing by the token count would make attention depend on table size.

> [!NOTE]
> "Only the V from the max value of softmax is applied?"
> No: every V is applied, scaled by its weight. Using only the top one (hard attention) has no gradient.

> [!NOTE]
> "The product of the softmax and V is the summed product; if d were larger, the output would be length d."
> Yes: one weighted sum per query, of length d_v.

> [!NOTE]
> "In TabPFN it's a cell attending to cells in its row, and to the same column in the context rows."
> Yes. Still token against token, just over a smaller set of tokens.

> [!NOTE]
> "The feed-forward block is really the inverse of an encoder/decoder: adding complexity, then filtering it out."
> Close: expand, gate with GELU, combine back. Without the GELU, the two matrices would collapse into one.

> [!NOTE]
> "The column ID is like a position, but it identifies the column instead of signalling order."
> Yes, and it's redrawn every pass, so order can't be learned from it.

> [!NOTE]
> "More, finer bins may not have enough signal spread across them."
> Right: the cost is statistical, not computational.

> [!NOTE]
> "L is the number of tokens, D is the items in each token's vector, and we split that vector across the heads equally."
> Yes, and D is our choice, not tied to the input data.

# 2026-12-06: Model assembly (chunks 5–8)

## Embeddings
- **Value embedding:** vector = z · w_value + is_hidden · w_hidden + b. Visible values lie along one learned direction; every hidden cell sits at one separate point.
- **Normalising:** divide by the SD (√variance), not the variance, so z is unitless and the same table in different units looks identical.
- **Column identity:** the tag is 32 random numbers per column, redrawn every call; `Linear(32, 128)` is learned. The projection learns the tags' scale and which slice of the 128-number space they occupy, so they separate columns without drowning the value.
- Tags are **added** element by element, not concatenated, which keeps every cell at 128 numbers.

## Gaussian head
- Starts with LayerNorm: the residual stream's scale drifts over 6 layers, so each cell is reset to a standard scale before the read-out (like GPT-2's final `ln_f`).
- A hidden `Linear` + GELU lets μ and σ depend non-linearly on the encoding; it costs about 16,500 parameters.
- `unbind` is the opposite of `stack`: it splits the 2 outputs per cell into `mean` and `raw_log_var`.
- **Soft clamp:** `mid + half · tanh((t − mid) / half)` keeps log σ² inside its range while the gradient never reaches 0. tanh = 2·sigmoid(2x) − 1: same S-shape, centred on 0, slope 1 at the midpoint (sigmoid's is 0.25).
- **`gaussian_nll`** is the training loss. It is a [B, n, n_cols] tensor, masked to hidden cells, then averaged to a scalar. Wrong and confident costs most; right and appropriately confident scores best.
- **Back to original units:** μ needs scale and shift (`inverse`); σ needs scale only.

## Full model
- `forward`: normalise → value embedding + column tags → 6 two-axis layers → output heads. Outputs stay in normalised units; only `predict` converts back.
- 6 layers means 6 rounds, each covering every row and column at once; each layer has its own weights.
- `nn.ModuleList` / `nn.ModuleDict`, not a plain list or dict, so PyTorch registers the parameters.
- First end-to-end run on CUDA: 1,609,090 parameters; loss 1.577 → −0.06 over 200 steps on one batch. A negative NLL is fine once σ is small and accurate.

## Binned head (chunk 8)
- 64 bins over ±5 SD (10 SD / 64 = 0.156 SD each). The head outputs one score per bin; softmax turns them into probabilities.
- Loss: cross-entropy on the bin holding the true value; total = NLL + λ · CE. CE starts near ln 64 ≈ 4.16.
- Point prediction: the probability-weighted average of the bin centres. Unlike the Gaussian, it can show two peaks.

## Practicalities
- "Head" means both attention head and output head, so the output file is `prediction_heads.py`.
- `d` (columns) clashed with `d_model` (vector width); it is now `n_cols`.
- Notebook in `model/`: put the repo root first with `sys.path.insert(0, ...)`, then restart the kernel; generic package names like `data` and `utils` can clash with installed packages.
- GitHub does not let a pull request's author approve their own pull request.

## My learnings

> [!NOTE]
> "Oh, we just need it to be the SD to normalise."
> Yes: the variance is the easy intermediate step; the square root makes it the SD.

> [!NOTE]
> "If it's learned, it can learn the scale and direction of the tags and avoid confusing true value with tag randomness."
> Exactly: the tags are random, but where and how strongly they land is learned.

> [!NOTE]
> "So `unbind` is almost the opposite of `stack`?"
> Yes: `stack` adds an axis; `unbind` removes one and returns the pieces.

> [!NOTE]
> "Is that why we need the mid and half? To centre it?"
> Yes: `mid` moves the centre, `half` sets the reach, and dividing by `half` keeps the slope at the centre equal to 1.

> [!NOTE]
> "tanh and sigmoid: similar shape, different range, and tanh is steeper."
> Yes: tanh is squeezed horizontally and stretched vertically by 2 each, so it is 4 times as steep at the midpoint.

> [!NOTE]
> "Right, because we're making it output a μ and σ separately."
> And each is scored and converted back in its own way.

> [!NOTE]
> "So `gaussian_nll` is our loss function for the optimiser?"
> Yes: `loss.backward()` computes its gradients and `optimizer.step()` lowers it.

> [!NOTE]
> "Why call it heads.py when attention is multi-headed?"
> Fair point; renamed to `prediction_heads.py`.

# For the presentation

## Two-axis layers
- **Point:** a table is a grid, so each layer attends along two axes: across a row's features, then down a column's rows.
- **Why it matters:** it respects table structure (a row is one example, a column is one variable) and costs n·d·(n + d) instead of (n·d)².
- **Visual:** the grid with one highlighted cell: arrows across its row, then down its column, stopping at the context rows.

## Context and hidden rows
- **Point:** context rows have `y` known; query rows have `y` hidden. The model learns the X–y relationship from the context in a single forward pass, like `fit` and `predict` combined.
- **Why it matters:** query rows attend only to context rows, never to each other, so one prediction cannot affect another. The same pattern runs in pretraining and on a real table.
- **Visual:** the 8-row worked example, with rows 1–5 shaded as context and rows 6–8 showing "?" for `y`.

## Column identity vectors
- **Point:** each column gets a random vector, redrawn every pass and added to all its cells, so the model can tell columns apart.
- **Why it matters:** it works like a name tag, not a position: the model cannot learn anything from column order, so it generalises to tables with any column order.
- **Visual:** two columns with different coloured tags, then the same table with the columns swapped and the predictions unchanged.
