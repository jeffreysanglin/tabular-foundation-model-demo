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

# 2026-12-06: Training plan and T1

## Two losses
- `total = nll + λ · ce`: by the chain rule, each head's own weights learn only from their own loss; the shared 6 layers get the sum of both gradients.
- Both losses target the hidden `y`'s distribution, so their gradients mostly agree (multi-task learning).
- `ce` starts near ln 64 ≈ 4.16 and `nll` near 1.5, so the binned loss dominates the shared layers early. That may help (cross-entropy gradients are bounded and steady) or hurt (features favour the histogram). Check with λ = 0 against λ = 1; remedies are a lower λ, rescaling `ce`, scheduling λ, or `x.detach()` into the binned head.
- `binned_ce` needs `hidden_mask` for the same reason as `gaussian_nll`: the head scores every cell, but visible cells are copies of the input and would teach nothing.

## Binned head details
- `edges` are the 65 fence posts between 64 bins; `centres` are their midpoints.
- `register_buffer` stores a fixed tensor that moves with `.to(device)` and is saved with the model, but is never updated by the optimiser.
- `torch.bucketize` with the 63 inner edges gives each target's bin; anything beyond ±5 SD lands in the end bins.

## Optimiser and schedule (T1)
- **Epoch** = a fixed number of steps (500), because every step draws fresh tables.
- **Scheduler:** `LambdaLR` with one `lr_factor` function: linear warm-up to the peak (3e-4), then cosine decay towards 0. Built-in alternative: `SequentialLR(LinearLR, CosineAnnealingLR)`; `OneCycleLR` also cycles momentum by default.
- **Warm-up** protects the first steps while AdamW's running averages are unreliable; `max(1, …)` only guarantees at least 1 warm-up step.
- **Decay** lets later, smaller steps settle into a good low point.
- **Weight decay is split:** weight matrices (2-D) are decayed; biases and LayerNorm weights (1-D) are not, because shrinking them only fights LayerNorm's scaling.

## LayerNorm vs ContextNormaliser
- **Linear weights** are the model's knowledge: matrices that mix numbers (W_Q, W_K, W_V, W_O, W₁, W₂).
- **LayerNorm** normalises the values flowing through the model: each cell's 128 numbers, before every attention and feed-forward block (pre-LayerNorm) and at the start of each head. Its γ (gain) and β (shift) set each feature's final scale.
- **`ContextNormaliser`** normalises the raw table values down each column, once, at the start.
- Only `ContextNormaliser` is undone after prediction, because only table values have real units. LayerNorm's output feeds learned weights that adapt to it, and the residual stream itself is never replaced, so there is nothing to undo.

## My learnings

> [!NOTE]
> "Ah, because of backpropagation using the chain rule?"
> Yes: the shared layers sit on both loss paths, so their gradients add.

> [!NOTE]
> "Can the scale imbalance actually help a bit? Can binning get the model to optimise both?"
> Plausibly: steady cross-entropy gradients can shape good shared features; the λ comparison decides.

> [!NOTE]
> "So the learning rate gradually reduces to fine-tune the training."
> Yes: large steps early for progress, small steps late to settle.

> [!NOTE]
> "LayerNorm normalises the values from the previous layer, which is different from the weights inside the linear or attention layers."
> Yes: it rescales activations each pass and never touches other layers' weights.

> [!NOTE]
> "The data is normalised multiple times; do we ever de-normalise the LayerNorms?"
> No: only the table's real units need restoring; LayerNorm's scale is absorbed by the learned weights.

## Validation
- **Where it sits:** `fit()` runs `train_epoch()` (changes the weights), then `validate()` (forward pass only, weights untouched), logs both, and saves `best.pt` when validation loss is lowest.
- **Not for overfitting here:** every training batch is new, so the training loss is already an honest estimate on unseen tables from the priors.
- **Why keep it anyway:** a repeatable baseline (the same 1,280 tables and column tags every epoch), a snapshot of the current weights rather than an epoch-long average, extra metrics (RMSE, ±1σ coverage, ideally ≈ 0.68), checkpoint selection, and fair comparisons between runs (λ = 0 vs 1). It costs about 2–4% of training compute.
- **What TabPFN does** (Hollmann et al., 2025): picks the learning rate by the lowest final *training* loss; tunes the prior and inference settings on a development set of *real* datasets; evaluates on separate real benchmarks. Its "fixed validation set size of 128" means held-out rows inside each synthetic table (our query rows), not a separate dataset.
- **The check that matters for a synthetic-data model:** tables unlike the training draws (bigger tables, other noise levels, an unseen prior, real data), which the training loss can never measure.

> [!NOTE]
> "Why do we need validation when our data is synthetic? Can't we just keep training on new synthetic data?"
> We can, and the training loss is a fair measure; validation adds a repeatable baseline, calibration metrics and fair run comparisons.

> [!NOTE]
> "So it still provides a baseline on a repeatable set."
> Yes, and TabPFN's real counterpart is a development set of real datasets.

# 2026-12-08: Priors and causal graphs

## The two TabPFN papers
- Every quote in our plans and notes is from the 2025 *Nature* paper; `docs/tabpfn_versions.md` compares it with the 2023 ICLR paper.
- Our architecture follows 2025 (cell tokens, two-way attention, column tags, binned output); our random context split is closer to 2023; our prior was simpler than both until the DAG prior.
- Neither paper had linear or quadratic families. 2023 mixed random causal graphs ("random affine mappings followed by an activation") with Bayesian neural networks; 2025 uses causal graphs whose edges are small networks, discretisation and decision trees, with noise at each edge.
- The official code (GitHub and the Zenodo archive) is inference-only: the 2025 prior generator is not published. The 2023 prior is in the `v1.0.0` release (`tabpfn/priors/mlp.py`): a sparse random MLP whose hidden units are the graph's nodes. TabICL's open prior (`soda-inria/tabicl`) is the closest analogue to the 2025 description.

## Closed forms and full distributions
- A closed-form solution is a formula you can compute directly (least squares, a Gaussian process). Averaging over random graphs, functions and noise has no formula; a PFN only needs to sample datasets from the prior, and training teaches it to approximate the Bayes-optimal answer.
- The binned head makes a two-peaked prediction representable; the prior must contain such cases for it to be learned. Example: a reversed square (X ≈ y²), where X = 4 fits y = ±2.
- "Piece-wise constant (Riemann)": an MLP maps the hidden `y` cell's vector to one probability per bin; with the fixed bin borders, that vector is a histogram-shaped density, flat within each bin.
- A full distribution is what makes sampling possible: generating data, filling gaps with realistic variation, density estimation.

## Causal-graph (DAG) prior
- **Graph (TabICL's Cauchy sampler):** each node gets a random parent score and child score; an edge i → j (i < j) appears with probability sigmoid(offset + parent score of i + child score of j). Each pair gets its own random draw. Heavy-tailed scores give hubs, sparse regions and unconnected nodes.
- **A node can have many parents and many children;** a high parent score alone does not guarantee an edge, because the child's score counts too.
- **From graph to numbers:** each node is a column, one value per row. Roots get noise; every other node, in order, gets a weighted sum of its parents plus a bias, a random activation, rescaling and per-row noise. Weights, bias and activation are drawn once per table; noise is drawn per row; rows are independent samples of one hidden rule.
- **X and `y`:** random nodes become the X columns and `y`; graphs where they share no ancestor are redrawn (TabICL). The same graph can give a forward, reversed, shared-cause or unrelated X.
- **Why it covers varied functions:** composing random functions along paths gives an enormous family of shapes; long paths act like deep networks. Weights, biases and activations can approximate almost any continuous function, and linear and quadratic are just the 2-node identity and square cases.
- **Limit:** "arbitrary" means anything the prior can generate; shapes it never produces (steps, outliers, categories in our version) stay hard.

## Plan decisions (`docs/training_plan.md`)
- The DAG prior is now T3, the next chunk and the main training prior; linear and quadratic priors stay for illustration only.
- Tables get 1–4 X columns, the same within a batch; real datasets and baselines use several columns too.
- T8 is a class demonstration notebook covering prior generation, the causal graph, column tags and two-axis attention; a bimodal example is tentative on T3.

## My learnings

> [!NOTE]
> "So the binned head is what enables the bimodal prediction?"
> It makes two peaks representable; the prior has to contain such cases for the model to learn them.

> [!NOTE]
> "The predicted y distribution is the entire vector output for a y cell's bins?"
> Yes: one hidden cell, one vector of bin probabilities, one distribution.

> [!NOTE]
> "That's partially why it can generate synthetic datasets and fill in gaps without closed-form solutions."
> Partly: the full distribution enables sampling; learning without a formula comes from the prior and in-context learning.

> [!NOTE]
> "The dice roll for 1 parenting 6 is different from 2 parenting 6?"
> Yes: every pair gets its own independent draw against its own probability.

> [!NOTE]
> "They use weights, bias and activation because those can approximate any function, linear or not."
> Yes: the universal-approximation idea, used here to generate a broad distribution of functions rather than fit one.

> [!NOTE]
> "With the DAG prior, we should be able to randomly select columns."
> Yes: pick k feature nodes instead of one; the model already handles any number of columns.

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

## Validating a model trained on synthetic data
- **Point:** with fresh synthetic tables every step, the model cannot memorise its training data, so validation is not about overfitting; it is a fixed, repeatable yardstick plus calibration checks.
- **Why it matters:** the real risk is a mismatch between the priors and real data. TabPFN picks its learning rate by training loss, tunes on a development set of real datasets, and reports on separate real benchmarks.
- **Visual:** training and validation curves falling together, beside a small table of real datasets with the model's error and ±1σ coverage next to a simple polynomial baseline.
