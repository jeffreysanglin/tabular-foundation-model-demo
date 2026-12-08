# Training Plan

Last updated: 2026-12-06

Train `TabularModel` on freshly drawn synthetic tables, select checkpoints on a small development set of **real** tables, and report once on separate real **test** tables, following the protocol of Hollmann et al. (2025) [1]. The logic lives in a `training/` package and a small `data/real_datasets.py` helper; `train_model.ipynb` at the repo root drives training and, at the end, the test evaluation. This plan follows `docs/neural_net_plan.md`; `docs/implementation_plan.md` remains the record.

## What an epoch means here

There is no fixed training dataset: every step draws new tables from the priors, so the model never sees a table twice. An **epoch is a fixed number of steps** (default 500), which sets the rhythm for validation, logging and checkpoints. Because every batch is new, the training loss is already an honest measure on the priors; the real-data sets measure something the training loss cannot: whether the priors transfer to real tables.

## Three kinds of data

| Role | Data | Used for | Used when |
| --- | --- | --- | --- |
| Training | Synthetic tables from `LinearPrior` and `QuadraticPrior` | Weight updates; training loss tracks learning on the priors | Every step |
| Validation (development) | **penguins** (flipper length → body mass), **mpg** (horsepower → mpg) | Choosing `best.pt`, comparing runs (λ = 0 vs 1, learning rates), transfer diagnostics | Every epoch |
| Test | **diabetes** (BMI → progression), **Anscombe's quartet** (four 11-row sets) | Final report only; never used for any choice | Once, at the end of the notebook |

Validation and test datasets do not overlap, as in [1] ("We carefully selected datasets to be non-overlapping with our test datasets").

Each dataset is evaluated over **fixed resamples**: 20 random 64-row subsets with a 20% query split (Anscombe: all 11 rows, 2 query rows), with fixed seeds. This gives each dataset dozens of scored cells, keeps the sets repeatable, and mirrors the paper's repeated splits ("10 repetitions, each with a different random seed and train–test split") [1].

## Chunks

| # | Chunk | Files | Contents | Done when | Status |
| --- | --- | --- | --- | --- | --- |
| T1 | Training config and optimiser | `training/config.py`, `training/trainer.py` | `TrainConfig`; AdamW with weight decay off for LayerNorm weights and biases; linear warm-up then cosine decay [1] | Schedule plots as a short rise, then a smooth decay | Done |
| T2 | Training step | `training/trainer.py` | `Trainer.train_epoch()`: fresh batch per step, bfloat16 autocast, gradient clipping, logs loss, NLL and cross-entropy | Loss falls over a short run on CUDA | Done |
| R1 | Citation review and reading (Jeff) | `docs/training_plan.md`, `docs/neural_net_plan.md`, `jeffs_notes.md` | Read the 2025 *Nature* article [1]; check every quote in "Citations to add in code" against it and note its section; confirm each claim attributed to the paper in the plans and notes; verify the dataset sources and licences; then add the docstring citations in code | Every citation is confirmed or corrected, with its section noted; dataset licences are checked before the CSVs are committed | Not started |
| T3 | Real datasets and helper | `datasets/`, `data/real_datasets.py` | CSV copies of the four datasets; a very simple helper: `fetch_datasets()` (one-time download and save), `load_xy(name)`, `resampled_tables(x, y, n_splits, n_rows, query_frac, seed)` returning one `TableBatch` per dataset | Each dataset loads as a `TableBatch` with the expected shape and hidden `y` in the query rows | Not started |
| T4 | Real-data validation and diagnostics | `training/evaluation.py`, `training/trainer.py`, `training/config.py` | `evaluate(model, tables)` shared by validation and test: per-dataset NLL (normalised units), R², ±1σ coverage, plus linear and quadratic baselines fitted on each table's context rows; `Trainer` takes `val_tables` in place of the synthetic set; `best.pt` chosen by mean validation NLL; the diagnostic gate below printed each epoch | Per-dataset metrics print each epoch; the gate prints one verdict; the best checkpoint reloads and reproduces its metrics | Not started |
| T5 | Training notebook | `train_model.ipynb` | Fetch datasets once, build validation tables, train N epochs, plot training and validation curves, compare λ = 0 against λ = 1 | One complete run with plots and a λ verdict | Not started |
| T6 | Test evaluation | `train_model.ipynb` (final section) | Load `best.pt`; run `evaluate` once on diabetes and Anscombe; compare with the baselines; plot predictions against truth | Test metrics reported once, beside the baselines | Not started |

The test step lives only in the notebook, after training, so it cannot be run by accident during model selection.

### TabPFN 2023 [2] vs 2025 [1], by chunk

Our references and quotes are from the 2025 paper [1]. Where the original 2023 paper [2] differs, it is noted below; the full comparison is in `docs/tabpfn_versions.md`.

- **T1:** both papers use Adam with linear warm-up and cosine annealing, and pick the learning rate by "the lowest final training loss". Candidate rates differ: {0.001, 0.0003, 0.0001} in [2], the range [0.0001, 0.0005] in [1]. Our 3e-4 sits inside both.
- **T2:** scale differs greatly: [2] trained on about 9.2 M datasets (18,000 steps × 512) in 20 hours; [1] on about 130 M datasets in about 2 weeks, both on 8 RTX 2080 Ti GPUs. Our 10,000 steps × 64 tables is about 0.64 M tables. [2] split each synthetic table into context and held-out rows "uniformly at random", as our generator does; [1] held out a fixed 128 rows.
- **R1:** read [1] for everything we cite; read [2] only for the history above. The ICLR PDF's appendices (C.2.1, E.1–E.3) hold the 2023 details quoted in `docs/tabpfn_versions.md`.
- **T3:** both papers keep real development data separate from test data: a "meta-validation set" of 150 OpenML datasets in [2], "development datasets" in [1]. Neither uses penguins, mpg, diabetes or Anscombe; those are our choices.
- **T4:** [2] is classification only (ROC AUC, accuracy), so our regression metrics (R², RMSE, normalised per dataset) follow [1]. [2] states it uses "only training samples for calculating z-statistics", as `ContextNormaliser` does with context rows; [1] applies "z-score normalization" at inference and inverts it for predictions. Both also apply power transforms, which we skip.
- **T5:** the binned output and the λ comparison have no counterpart in [2], which had no regression output. [1] uses a binned output alone, with 5,000 quantile-based bins and half-normal tails; ours has 64 uniform bins beside a Gaussian head.
- **T6:** test protocols differ: 18 OpenML-CC18 datasets with 5 splits in [2]; the AutoML Benchmark and OpenML-CTR23 with 10 repetitions of 90/10 splits in [1]. Our fixed resamples follow [1].

## Dataset folder and helper

```
datasets/
  penguins.csv    mpg.csv    diabetes.csv    anscombe.csv
data/
  real_datasets.py  # fetch_datasets(), load_xy(name), resampled_tables(...)
```

- `fetch_datasets()` runs once (it needs the network: `seaborn.load_dataset` for penguins, mpg and Anscombe; `sklearn.datasets.load_diabetes` is bundled) and writes the CSVs, so training never depends on the network.
- `DATASETS` maps each name to its (X column, y column); missing rows are dropped.
- The files are small (tens of kB). Check each dataset's licence before committing the CSVs; otherwise add `datasets/` to `.gitignore` and rely on `fetch_datasets()`.

## Diagnostic gate

After each epoch (and as a final summary), `fit()` prints one verdict, checked in this order. Thresholds are starting defaults in `TrainConfig`.

| Condition | Printed verdict |
| --- | --- |
| Training NLL has not fallen at least 10% from epoch 1 | `Training is not progressing on the priors: check learning rate, data or model.` |
| Training NLL is falling, but best validation NLL has not improved for 3 epochs, or is worse than at epoch 1 | `Learning on the priors is not transferring to real data: the priors may be unrepresentative.` |
| Validation R² is below the better baseline on a dataset | `<dataset>: worse than a simple polynomial fit on the same context rows.` |
| Validation coverage below 0.50 | `<dataset>: overconfident on real data (σ too small).` |
| Validation coverage above 0.85 | `<dataset>: too cautious on real data (σ too large).` |
| None of the above | `Learning on the priors is transferring to real data.` |

## Metrics and scales

The datasets have very different units (grams, miles per gallon, disease scores), so RMSE in original units cannot be averaged across them.

- **Report per dataset**, then summarise, as in [1] ("We average the scores of all repetitions per dataset. Then, to average scores across datasets, we normalize per dataset").
- **R²** (scale-free; one of the paper's regression metrics [1]) for accuracy, **NLL in normalised units** for accuracy plus honest uncertainty, **±1σ coverage** (≈ 0.68 when σ is honest) for calibration.
- **Selection:** `best.pt` by mean validation NLL across the two validation datasets.
- **Baselines:** linear and quadratic least-squares fits on each table's context rows. The model has learned to choose between and average over these two shapes, so matching the better baseline with coverage near 0.68 is a good result for this toy model.

## Defaults

| Setting | Default |
| --- | --- |
| Batch size | 64 tables |
| Steps per epoch × epochs | 500 × 20 = 10,000 steps |
| Peak learning rate | 3e-4, with 5% warm-up, cosine decay |
| Weight decay | 0.01 (not on LayerNorm weights or biases) |
| Gradient clip | 1.0 (max norm) |
| Precision | bfloat16 if `torch.cuda.is_bf16_supported()`, else float32 |
| Real-data resamples | 20 per dataset, 64 rows, 20% queries, seed 1234 |
| Checkpoints | `checkpoints/` (in `.gitignore`) |

## Two losses, one model

Training minimises `total = nll + λ · ce` (λ = `binned_weight`).

- **How the gradients combine:** by the chain rule, each head's own weights get gradient only from their own loss; the 6 shared layers get the sum, ∂nll/∂θ + λ · ∂ce/∂θ. Both losses target the hidden `y`'s distribution, so their gradients mostly agree (multi-task learning).
- **Scale imbalance:** `ce` starts near ln 64 ≈ 4.16, `nll` near 1.5, so at λ = 1 the binned loss dominates the shared layers early on.
- **It may help:** cross-entropy has bounded, well-behaved gradients, while the NLL's can spike when σ is small. TabPFN uses a binned output alone for regression [1].
- **It may hurt:** the shared layers may favour the histogram, leaving the Gaussian head a worse NLL than it would reach alone.
- **How we check:** compare validation NLL for λ = 0 against λ = 1 (T5).
- **Remedies, simplest first:** lower λ or divide `ce` by ln 64; schedule λ; feed the binned head `x.detach()`; automatic loss balancing only if those fall short.

## Pitfalls

- **Test discipline:** look at the test sets once, after all choices are made. Any choice informed by test results turns them into validation data.
- **Validation is now a selection set:** after choosing `best.pt` on penguins and mpg, their scores are optimistic; report the test sets as the honest numbers.
- **Out-of-range tables:** Anscombe's 11-row tables give about 9 context rows, against 32–57 in training; treat it as a stress test of table size as well as of outliers.
- **Prior limits:** two one-feature priors with even (homoscedastic) Gaussian noise will miss outliers (Anscombe III), uneven noise (mpg) and shapes beyond quadratic.
- **Calibration:** a good NLL with coverage far from 0.68 means σ is miscalibrated.
- **Learning rate:** if the loss spikes or turns NaN, lower the peak rate or lengthen the warm-up. The paper chose its learning rate by "the lowest final training loss" [1].
- **Checkpoint size:** about 6.5 MB each; keep only the best and the latest.

## Citations to add in code

Where the code follows the paper, add a short reference in the docstring, for example `Following Hollmann et al. (2025), Nature 637, 319–326.`

| File | What follows [1] | Quote |
| --- | --- | --- |
| `model/layers.py` | Cell tokens and two-way attention | "assigns a separate representation to each cell in the table … each cell attending to the other features in its row … and then attending to the same feature across its column" |
| `model/blocks.py` / `model/layers.py` | Query rows attend only to context rows | "our inter-sample attention does not allow the test samples to attend to each other but only to the training data" |
| `model/embeddings.py` | Random column identity vectors | "a random vector of one-fourth the size of our embeddings through a learned linear layer" |
| `model/prediction_heads.py` | Binned output | "a piece-wise constant output distribution" |
| `training/trainer.py` | Warm-up and cosine schedule | "linear warmup and cosine annealing" |
| `training/evaluation.py`, `data/real_datasets.py` | Real development and test sets; repeated splits; per-dataset normalisation | quotes above |

Dataset sources, to cite in `data/real_datasets.py` (from memory; verify before committing): penguins (Horst, Hill and Gorman, `palmerpenguins`, 2020); mpg (Auto MPG, UCI Machine Learning Repository, Quinlan 1993); diabetes (Efron et al., *Annals of Statistics*, 2004, via scikit-learn); Anscombe (*The American Statistician*, 1973).

## Out of scope

Hyperparameter search, multi-feature priors, real-table inference with scattered hidden rows, and ensembling over column shuffles.

## References

[1] Hollmann, N., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637, 319–326. https://www.nature.com/articles/s41586-024-08328-6

[2] Hollmann, N., Müller, S., Eggensperger, K. and Hutter, F. (2023). TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second. *ICLR 2023*. https://arxiv.org/abs/2207.01848
