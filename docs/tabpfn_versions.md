# TabPFN 2023 vs 2025: Differences Relevant to This Project

Last updated: 2026-12-06

Every quote in our plans and notes is from the 2025 *Nature* article [1]. This page lists where the original 2023 paper [2] differs on points we use. Both papers were checked against the uploaded PDFs.

| Topic | 2023, ICLR [2] | 2025, *Nature* [1] | This project |
| --- | --- | --- | --- |
| Task | Classification only; regression listed as future work | Classification and regression | Regression |
| Tokens | One token per sample: "encodes each feature vector and label as a token" (§2) | One representation per cell ("assigns a separate representation to each cell"); the default encodes "two features of one example" per position (Methods, architecture) | One token per cell |
| Attention | Across samples only | Two-way: across features in a row, then across samples in a column | Two-way, features first |
| Query rows | "test samples x4 and x5 attend only to the training samples" (Fig. 1b) | "does not allow the test samples to attend to each other but only to the training data" | Same rule, both papers |
| Feature identity | Zero-padding to 100 features, scaled by K/k (App. E.2); no feature embeddings | "random feature embeddings" from "a random vector of one-fourth the size of our embeddings through a learned linear layer" | Random column tags, as in [1] |
| Layer norm | Not stated | Post-norm: "Each sublayer is followed by a residual addition and a half-precision layer norm" | **Pre-norm** (our choice, for stability) |
| Regression output | None | Piece-wise constant (binned) distribution; targets z-scored; bin borders at "the 1/5,000 quantiles" of prior targets; half-normal tails | 64 **uniform** bins over ±5 SD, beside a Gaussian head |
| Normalisation | "We use only training samples for calculating z-statistics, power transforms and all other preprocessing" (App. C.2.1) | z-score at inference; transforms "inverted at prediction time" | Context-only z-score, inverted for predictions; no power transform |
| Prior | Structural causal models and Bayesian neural networks | Structural causal models with varied edge functions, discretisation and tree structures | Linear and quadratic functions, one feature |
| Context split | "fixed size of 1024 … split it into training and validation uniformly at random" (App. E.3) | Training samples up to 2,048 with "a fixed validation set size of 128" | Random split (50–90% context), closer to [2] |
| Model size | 12 layers, width 512, feed-forward 1024, 4 heads; 25.82 M parameters (App. E.1) | Several architectures (six for classification, five for regression) | 6 layers, width 128, feed-forward 512, 4 heads; 1.6 M parameters |
| Training | 18,000 steps × 512 datasets ≈ 9.2 M datasets; 20 h on 8 RTX 2080 Ti | About 130 M datasets per model; about 2 weeks on 8 RTX 2080 Ti | 10,000 steps × 64 tables |
| Optimiser and learning rate | Adam, linear warm-up, cosine annealing; learning rates {0.001, 0.0003, 0.0001}, pick "the lowest final training loss" | Adam, linear warm-up, cosine annealing; learning rates in [0.0001, 0.0005], same selection rule | AdamW, warm-up, cosine; 3e-4 (inside both ranges) |
| Development data | "meta-validation set" of 150 OpenML datasets guiding the prior | "development datasets", non-overlapping with the test datasets | penguins and mpg |
| Test data | 18 OpenML-CC18 datasets (≤ 1,000 training samples, ≤ 100 features, ≤ 10 classes), 5 splits; plus 67 more OpenML datasets | AutoML Benchmark and OpenML-CTR23 (≤ 10,000 samples, ≤ 500 features); 10 repetitions, 90/10 splits; normalised per dataset | diabetes and Anscombe; fixed resamples |
| Ensembling | 32 permutations of feature order and class labels | Four-way (eight-way for regression) ensemble over pre- and post-processing, with feature shuffles | None yet (noted as a pitfall) |

## What this means for us

- Our architecture follows **[1]**, not [2]; cite [1] for cell tokens, two-way attention, column tags and the binned output.
- Two deliberate departures from [1]: **pre-norm** instead of post-norm, and **uniform bins** instead of 5,000 quantile-based bins. Both are worth stating in the code where they apply.
- The random context split follows [2] more closely than [1]; either is defensible.

## References

[1] Hollmann, N., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637, 319–326. https://www.nature.com/articles/s41586-024-08328-6

[2] Hollmann, N., Müller, S., Eggensperger, K. and Hutter, F. (2023). TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second. *ICLR 2023*. https://arxiv.org/abs/2207.01848
