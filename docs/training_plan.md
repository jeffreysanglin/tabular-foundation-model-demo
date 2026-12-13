# Training Plan

Last updated: 2026-12-11

Train `TabularModel` on freshly drawn synthetic tables, select checkpoints on a small development set of **real** tables, and report once on separate real **test** tables, following the protocol of Hollmann et al. (2025) [1]. The logic lives in a `training/` package and a small `data/real_datasets.py` helper; `train_model.ipynb` at the repo root drives training and, at the end, the test evaluation. This plan follows `docs/neural_net_plan.md`; `docs/implementation_plan.md` remains the record.

## What an epoch means here

There is no fixed training dataset: every step draws new tables from the priors, so the model never sees a table twice. An **epoch is a fixed number of steps** (default 500), which sets the rhythm for validation, logging and checkpoints. Because every batch is new, the training loss is already an honest measure on the priors; the real-data sets measure something the training loss cannot: whether the priors transfer to real tables.

## Three kinds of data

| Role | Data | Used for | Used when |
| --- | --- | --- | --- |
| Training | Synthetic tables from `CausalGraphPrior` (T3); `LinearPrior` and `QuadraticPrior` are kept for illustration only (T8) | Weight updates; training loss tracks learning on the priors | Every step |
| Validation (development) | **penguins** (bill length, bill depth, flipper length → body mass), **mpg** (horsepower, weight, displacement, acceleration → mpg) | Choosing `best.pt`, comparing runs (the λ sweep, learning rates), transfer diagnostics | Every epoch |
| Test | **diabetes** (BMI, blood pressure, s5, age → progression), **Anscombe's quartet** (four 11-row sets, one X column each) | Final report only; never used for any choice | Once, at the end of the notebook |

Validation and test datasets do not overlap, as in [1] ("We carefully selected datasets to be non-overlapping with our test datasets").

Each dataset is evaluated over **fixed resamples**: 20 random 64-row subsets with a 20% query split (Anscombe: all 11 rows, 2 query rows), with fixed seeds. This gives each dataset dozens of scored cells, keeps the sets repeatable, and mirrors the paper's repeated splits ("10 repetitions, each with a different random seed and train–test split") [1].

## Chunks

| # | Chunk | Files | Contents | Done when | Status |
| --- | --- | --- | --- | --- | --- |
| T1 | Training config and optimiser | `training/config.py`, `training/trainer.py` | `TrainConfig`; AdamW with weight decay off for LayerNorm weights and biases; linear warm-up then cosine decay [1] | Schedule plots as a short rise, then a smooth decay | Done |
| T2 | Training step | `training/trainer.py` | `Trainer.train_epoch()`: fresh batch per step, bfloat16 autocast, gradient clipping, logs loss, NLL and cross-entropy | Loss falls over a short run on CUDA | Done |
| T3 | Causal-graph (DAG) prior | `data/prior_generator.py`, `data/table_generator.py` | `CausalGraphPrior`, the main training prior: (1) a random DAG from a Cauchy sampler adapted from TabICL [3]: each node gets heavy-tailed random "parent" and "child" scores, and an edge i → j (i < j) appears with probability sigmoid(offset + parent score of i + child score of j); (2) root nodes get random noise, one value per row; (3) every other node, in order: a weighted sum of its parents plus a bias, a random activation (identity, tanh, ReLU, sine, square), rescaling to SD 1 and a little noise; weights, bias and activation are drawn once per table, noise per row; (4) a random target node becomes `y` and k other random nodes become the X columns, with k drawn per batch from 1–4 (every table in a batch has the same k, as the attention requires); graphs where X and `y` share no ancestor are redrawn, as in TabICL [3]. `sample_table` also accepts a fixed graph and activations (for T8). Each prior declares `max_features` (1 for the illustration priors), and `TableBatchGenerator` checks it when created, raising a clear error if `n_features_range` asks for more X columns than a prior supports. `draw_table` is generalised: every prior provides `sample_table(rng, n_rows)`, and `LinearPrior` and `QuadraticPrior` stay for illustration only, not training: they are the 2-node identity and square cases of the graph | Tables from the DAG prior have the expected shape [B, n, k + 1] for each drawn k and finite values; a fixed 2-node graph reproduces a line and a parabola; a quick plot shows varied shapes | Done |
| R1 | Citation review and reading (Jeff) | `docs/training_plan.md`, `docs/neural_net_plan.md`, `jeffs_notes.md` | Read the 2025 *Nature* article [1]; check every quote in "Citations to add in code" against it and note its section; confirm each claim attributed to the paper in the plans and notes; verify the dataset sources and licences; then add the docstring citations in code | Every citation is confirmed or corrected, with its section noted; dataset licences are checked before the CSVs are committed | Done |
| T4 | Real datasets and helper | `datasets/`, `data/real_datasets.py`, `data/table_generator.py` | `RealDataset` (frozen dataclass: source, X columns, y column, optional group column for Anscombe) with `fetch()` (one-time download, saving only the needed columns), `load()` and `resampled_tables(n_splits, n_rows, query_frac, seed)` returning one `TableBatch` per dataset; `DATASETS` lists the four datasets, marked validation or test; `fetch_datasets()`; `TableBatch.from_targets()` hides `y` in the query rows for both real and synthetic batches | Each dataset loads as a `TableBatch` with the expected shape and hidden `y` in the query rows | Done (CSVs git-ignored until R1 checks the licences) |
| T5 | Real-data validation and diagnostics | `training/evaluation.py`, `training/trainer.py`, `training/config.py` | `evaluate(model, tables)` shared by validation and test: per-dataset NLL (normalised units), CE, R² (Gaussian mean), R² of the binned mean (reported, not gated), ±1σ coverage, plus linear and quadratic scikit-learn baselines fitted on each table's context rows; column tags seeded per dataset so epochs are comparable; `Trainer` takes `val_tables` in place of the synthetic set; `best.pt` chosen by mean validation NLL (Gaussian only); `Trainer.diagnose()` prints the gate's verdict each epoch | Per-dataset metrics print each epoch; the gate prints one verdict; the best checkpoint reloads and reproduces its metrics | Done (dry run passed; checkpoint reload check pending the full run) |
| T6 | Training notebook | `train_model.ipynb` | Fetch datasets once; build validation tables; `run(binned_weight, **train_settings)` trains one model with its own checkpoint folder and the same seed (`TrainConfig.seed`) for starting weights and training tables; a 2-epoch dry run; a λ sweep over {0, 0.5, 1, 2}; `plot_runs(runs)` for training NLL, validation NLL and R² against the better baseline; save each run's `epoch_log` to JSON; a summary table of each run's best epoch (NLL, CE, R², binned R², coverage) in place of the two-run λ verdict | The full sweep completes on the DAG prior, with plots and a λ choice | Done (λ = 1 chosen; best checkpoint reloads and reproduces its metrics) |
| T7 | Test evaluation | `train_model.ipynb` (final section), `visuals/plots.py` | Load `best.pt`; run `evaluate` once on diabetes and Anscombe; compare with the baselines; plot predictions against truth for both heads with `plot_predictions` (Gaussian: mean ± σ; binned: probability-weighted mean and 16th–84th percentiles) | Test metrics reported once, beside the baselines | Done (test results reported once; `visuals/plots.py` reviewed) |
| T8 | Class demonstration notebook | `tabular_model_demo.ipynb` (repo root), `visuals/diagrams.py`, `visuals/plots.py` | Built from `train_model.ipynb`, `data/example_prior_generator.ipynb` and `model/example_model.ipynb`, with markdown from `jeffs_notes.md`. Opens with the problem statement, goal (pipeline flowchart) and outline, then follows the outline: (0) setup; (1) predicting data based on context: context and query rows; (2) generating data from priors and causal graphs: the Cauchy graph sampler, graph-to-numbers diagram, graph drawings with X and y, why the prior helps, fixed and random examples; (3) two-axis attention and column ID encodings: tokens (context normalisation, value embedding), column tags against positional encodings, regular attention with a worked example, the two-axis formulas and diagrams, checks and heat maps; (4) binned and Gaussian output heads: the binning diagram, a filled-in penguins table, one cell's full distribution, a tentative two-peaked case; (5) performance against naive baselines: metric definitions, training results and the λ sweep, validation predictions, and the income evaluation (N1); (6) further improvements: what TabPFN does that we did not; (7) summary; references. No test data | Runs top to bottom on CPU in a few minutes; uses no test data | Done (proofread; section 3.6 cut under T9) |
| T9 | Review demo section 3.6 (attention heat maps) | `tabular_model_demo.ipynb`, optionally `model/blocks.py` | Decide whether section 3.6 earns its place. It recomputes layer 1's attention weights with a notebook helper and forward hooks, because `F.scaled_dot_product_attention` does not return them. Options: (a) keep as is; (b) keep, but move the helper into `Attention` as a `weights` method sharing a `_project` step with `forward` (re-run `model/example_model.ipynb` afterwards); (c) cut it, since the diagrams in 3.4 already explain the pattern | Section 3.6 is kept, simplified or removed, and the notebook still runs top to bottom | Done (section 3.6 cut) |

The test step (T7) lives only in the notebook, after training and after every choice in T6, so it cannot be run by accident during model selection. T8, the class demonstration notebook, can start once T3 exists; its trained-model section needs a checkpoint from T6, and it never touches the test sets.

## Course deliverables

These chunks cover the course submission. File names start with the topic name followed by your name: `<Topic>_<Name>`. Due **Wednesday 12/16/2026 at 6 PM EST**. The zip is named `ShortProjectName_YourLastNameYourFirstName_Final.zip` and holds the code, data sample, report and slides, with visualisation files in their own folder; the abstract, report and slides are also uploaded separately. TAs must be able to run the code without editing it. Limits from the brief: data files over 20 MB are not uploaded (a sample is submitted with the full source URL), and the whole submission stays under 30 MB.

| # | Chunk | Files | Contents | Done when | Status |
| --- | --- | --- | --- | --- | --- |
| N1 | Income prediction (a third test set) | `tabular_model_demo.ipynb` (section 7), `datasets/acs_income.csv` | The proposal's alternative task, chosen to avoid rework: Stop, Question and Frisk's arrest offense is a many-class classification, which this model does not do. `prepare_acs` downloads the American Community Survey 2018 person records for New York with `folktables` (`ACSDataSource`, saved under `datasets/acs/`, not the default `data/`), applies the ACSIncome filter (age > 16, income > $100, hours > 0, weight ≥ 1), keeps age, usual weekly hours and educational attainment as X and log₁₀ income as `y`, and saves a 5,000-row sample. Scored once with `evaluate` and `plot_predictions`, beside the linear and quadratic baselines, plus a filled-in table in dollars | The section runs end to end and reports the scores once; the sample is well under 20 MB | Done (scored once; results in demo section 5.4) |
| D1 | Demo meets the requirements | `tabular_model_demo.ipynb`, `train_model.ipynb`, `README.md` | One working demo, end to end: load data, load `best.pt` (or retrain), predict on NYPD with ±σ, compare with the baselines. The brief asks for a *single* demo, so `tabular_model_demo.ipynb` is the entry point and refers to `train_model.ipynb` for training. List what was written for this project and what was adapted (the TabICL DAG sampler, BSD-3, credited in code), since copied online examples score 0. Check comments are complete and data source URLs are present. Build the submission without `references/` (about 20 MB of copyrighted PDFs), `datasets/` (only the NYPD sample), and with at most one checkpoint (about 6.5 MB) | A fresh clone plus the README steps runs the demo top to bottom; the submission zip is under 30 MB | Done (zip built with `proj_zipper.py`, tested from a fresh folder, submitted) |
| D2 | Slides (10–20) | `<Topic>_<Name>.pptx` | The instructor's standard first slide; white background on every slide; problem statement; what the technology does (in-context learning on tables, cell tokens, two-axis attention, the causal-graph prior); demo snapshots (NYPD predictions, the λ sweep, the baselines); pros and cons; both YouTube URLs on the last slide. Draws on "For the presentation" in `jeffs_notes.md` | 10–20 slides, all white, both URLs on the last slide | Done (`proj_docs/TabularFoundationModel_AnglinJeffrey.pptx`; video links on the last slide) |
| D3 | Videos: 2 and 15 minutes | `docs/video_outlines.md` | Write the 2-minute outline first (technology summary and a quick demo overview; aired to the whole class on 12/18, so keep it to about 2 minutes; the brief's upper limit is "not (much) more than 3"), then expand it into the 15-minute outline (technology, project details, full demo, all results; at most three 15-minute parts). Record and upload both | Both videos are on YouTube; the 2-minute video runs about 2:00; both URLs recorded for D2, D4 and D5 | Done: [2-minute overview](https://youtu.be/0oz5oiwIBi0), [15-minute presentation](https://youtu.be/zfvuFoA7-pw) |
| D4 | Abstract (one page) | `<Topic>_<Name>.docx` | Name and project title; the problem; the data set; the technology demonstrated; its uses, benefits, drawbacks and challenges; our results; a short description of the working example; both YouTube URLs at the bottom | Fits on one page; both URLs at the bottom | Done (`proj_docs/TabularFoundationModel_AnglinJeffrey_Abstract.docx`) |
| D5 | Report | `<Topic>_<Name>_report.docx` (a PDF copy is optional; the Word file is required) | First page = the abstract (D4), with name and project title; name and topic in the header or footer; page numbers; problem statement, data set, installation and configuration (Python, CUDA and PyTorch, `requirements.txt`, fetching the datasets, the NYPD sample), every step needed to reproduce each example, results, what worked, what did not and why, lessons learned; both YouTube URLs at the end | A colleague could reproduce the work from the report alone; header or footer, page numbers and both URLs present | Done (`proj_docs/TabularFoundationModel_AnglinJeffrey_Report.docx`, including lessons learned) |
| D6 | Remove the working documents (last step) | `docs/` (all files, including this plan), `jeffs_notes.md`, `TODO.md`, `FinalProject_Requirements_e89.docx-1.pdf`, `README.md` | Once every other chunk is done, delete the working documents (the planning notes and the course brief) from the repository and leave them out of the submission zip: they are not part of the tutorial. Then remove the `docs/` line from the README's file structure | The working documents are gone from the repository and the zip, and the README no longer mentions them | Not started |

Order: N1, then T7 and T8 (with the NYPD example), then D1, D2 and D3. The abstract and report need the YouTube URLs, so D4 and D5 are drafted early but finished last.

Pitfalls:
- **Test discipline:** N1 and T7 results are reported once; nothing is tuned on NYPD, diabetes or Anscombe.
- **Prior mismatch:** census answers are partly categorical, which the prior never produces; the evaluation keeps 3 numeric columns, and even so, education is an ordered code with many ties and weekly hours cluster at 40.
- **Size:** the NYPD source files run from tens of MB to GB; only a small sample is committed or submitted.
- **Originality:** keep the credit for adapted code visible and point out our own extensions (the training pipeline, the real-data diagnostics, the λ sweep).
- **Length limits:** one page for the abstract and about 2 minutes for the short video are strict; draft to the limit, then cut.

## Schedule

| Day | Work |
| --- | --- |
| **Wed** | Finished T6; started T7 (`visuals/plots.py`) and T8 (demo notebook proposed) |
| **Thu** | Reviewed T7 `visuals/plots.py`; ran T7 once; ran the T8 demo notebook, including section 7 (N1); proofread T8 sections 0–3 |
| **Fri** | Proofread T8 sections 4–7; T9 (section 3.6 cut); README; third-party notices |
| **Sat** | 2- and 15-minute outlines; slides; recorded and uploaded both videos (links in D3) |
| **Sun** | Report and abstract (with the video links and lessons learned); slides finished; zip built and tested; **submitted** to Canvas: the zip, plus the notebooks, their HTML exports, abstract, report and slides uploaded separately |
| **Mon** | Buffer |
| **Tue** | Buffer |
| **Wed 12/16** | Deadline: submit by 6 PM EST |
| **Fri 12/18** | Live session, 5:30–9 PM EST (Zoom): the short video airs, then about a minute of Q&A; attendance required for full credit |

### TabPFN 2023 [2] vs 2025 [1], by chunk

Our references and quotes are from the 2025 paper [1]. Where the original 2023 paper [2] differs, it is noted below; the full comparison is in `docs/tabpfn_versions.md`.

- **T1:** both papers use Adam with linear warm-up and cosine annealing, and pick the learning rate by "the lowest final training loss". Candidate rates differ: {0.001, 0.0003, 0.0001} in [2], the range [0.0001, 0.0005] in [1]. Our 3e-4 sits inside both.
- **T2:** scale differs greatly: [2] trained on about 9.2 M datasets (18,000 steps × 512) in 20 hours; [1] on about 130 M datasets in about 2 weeks, both on 8 RTX 2080 Ti GPUs. Our 10,000 steps × 64 tables is about 0.64 M tables. [2] split each synthetic table into context and held-out rows "uniformly at random", as our generator does; [1] held out a fixed 128 rows.
- **T3:** neither paper has separate linear or quadratic priors. [2] mixed random causal graphs ("random affine mappings followed by an activation", activations from {Tanh, Leaky ReLU, ELU, Identity}) with Bayesian neural networks, half the datasets each. [1] uses causal graphs only, with edges that are small networks (activations including "identity … sine … squaring" and more), discretisation and decision trees, and "Gaussian noise" at each edge. Our version keeps [1]'s structure at a tiny scale (scalar nodes, five activations, no discretisation or trees) and takes its graph sampler from TabICL [3] rather than [1]'s growing network with redirection, whose code is not published.
- **R1:** read [1] for everything we cite; read [2] only for the history above. The ICLR PDF's appendices (C.2.1, E.1–E.3) hold the 2023 details quoted in `docs/tabpfn_versions.md`.
- **T4:** both papers keep real development data separate from test data: a "meta-validation set" of 150 OpenML datasets in [2], "development datasets" in [1]. Neither uses penguins, mpg, diabetes or Anscombe; those are our choices.
- **T5:** [2] is classification only (ROC AUC, accuracy), so our regression metrics (R² and NLL, normalised per dataset) follow [1]. [2] states it uses "only training samples for calculating z-statistics", as `ContextNormaliser` does with context rows; [1] applies "z-score normalization" at inference and inverts it for predictions. Both also apply power transforms, which we skip.
- **T6:** the binned output and the λ comparison have no counterpart in [2], which had no regression output. [1] uses a binned output alone, with 5,000 quantile-based bins and half-normal tails; ours has 64 uniform bins beside a Gaussian head.
- **T7:** test protocols differ: 18 OpenML-CC18 datasets with 5 splits in [2]; the AutoML Benchmark and OpenML-CTR23 with 10 repetitions of 90/10 splits in [1]. Our fixed resamples follow [1].

## Dataset folder and helper

```
datasets/
  penguins.csv    mpg.csv    diabetes.csv    anscombe.csv
data/
  real_datasets.py  # RealDataset, DATASETS, fetch_datasets()
```

- `fetch_datasets()` runs once (it needs the network: `seaborn.load_dataset` for penguins, mpg and Anscombe; `sklearn.datasets.load_diabetes` is bundled) and writes the CSVs, so training never depends on the network.
- `DATASETS` maps each name to a `RealDataset` (X columns, y column, and for Anscombe a group column, so each of its four sets is its own table), with up to 4 X columns per dataset; missing rows are dropped, and `y` is always the last column.
- The files are small (tens of kB). `datasets/` is in `.gitignore` for now; check each dataset's licence (R1) before committing the CSVs, otherwise keep relying on `fetch_datasets()`.

## Diagnostic gate

After each epoch (and as a final summary), `fit()` prints one verdict, checked in this order. Thresholds are starting defaults in `TrainConfig`.

| Condition | Printed verdict |
| --- | --- |
| Training NLL has not fallen by at least 0.1 nats from its average over the first 50 steps | `Training is not progressing on the priors: check learning rate, data or model.` |
| Training NLL is falling, but best validation NLL has not improved for 3 epochs, or is worse than at epoch 1 | `Learning on the priors is not transferring to real data: the priors may be unrepresentative.` |
| Validation R² (Gaussian mean) is below the better baseline on a dataset | `<dataset>: worse than a simple polynomial fit on the same context rows.` |
| Validation coverage below 0.50 | `<dataset>: overconfident on real data (σ too small).` |
| Validation coverage above 0.85 | `<dataset>: too cautious on real data (σ too large).` |
| None of the above | `Learning on the priors is transferring to real data.` |

The first check uses an absolute drop, not a percentage: NLL can be zero or negative, so a percentage of it is meaningless. The second check fires on a stalled validation NLL only while training NLL is still falling, so a run that has converged on both is not flagged. Only the first failing check is printed; the per-dataset lines above the verdict show every number.

## Metrics and scales

The datasets have very different units (grams, miles per gallon, disease scores), so RMSE in original units cannot be averaged across them.

- **Report per dataset**, then summarise, as in [1] ("We average the scores of all repetitions per dataset. Then, to average scores across datasets, we normalize per dataset").
- **R²** (scale-free; one of the paper's regression metrics [1]) for accuracy, **NLL in normalised units** for accuracy plus honest uncertainty, **±1σ coverage** (≈ 0.68 when σ is honest) for calibration.
- **Selection:** `best.pt` by mean validation NLL (Gaussian head only) across the two validation datasets, so changing λ does not change what "best" means. The binned head is judged by CE and binned R², which are reported but not gated.
- **Baselines:** on each table's context rows, a linear least-squares fit on all X columns and a quadratic fit (squares and pairwise products, with light ridge regularisation, since 4 features give 15 terms), both scikit-learn pipelines with X standardised on the context rows (`StandardScaler` + `LinearRegression`; `StandardScaler` + `PolynomialFeatures(2)` + `Ridge(alpha=1.0)`). Matching or beating the better baseline with coverage near 0.68 is a good result for this toy model.

## Defaults

| Setting | Default |
| --- | --- |
| Batch size | 64 tables |
| Steps per epoch × epochs | 500 × 20 = 10,000 steps |
| Peak learning rate | 3e-4, with 5% warm-up, cosine decay |
| Weight decay | 0.01 (not on LayerNorm weights or biases) |
| Gradient clip | 1.0 (max norm) |
| Precision | bfloat16 if `torch.cuda.is_bf16_supported()`, else float32 |
| Features per training table | 1–4 X columns, drawn per batch |
| Real-data resamples | 20 per dataset, 64 rows, 20% queries, seed 1234 |
| Binned-loss weight λ (`ModelConfig.binned_weight`) | 1.0; T6 sweeps 0, 0.5, 1 and 2 |
| Checkpoints | `checkpoints/` (in `.gitignore`) |

## Two losses, one model

Training minimises `total = nll + λ · ce` (λ = `binned_weight`).

- **How the gradients combine:** by the chain rule, each head's own weights get gradient only from their own loss; the 6 shared layers get the sum, ∂nll/∂θ + λ · ∂ce/∂θ. Both losses target the hidden `y`'s distribution, so their gradients mostly agree (multi-task learning).
- **Scale imbalance:** `ce` starts near ln 64 ≈ 4.16, `nll` near 1.5, so at λ = 1 the binned loss dominates the shared layers early on.
- **It may help:** cross-entropy has bounded, well-behaved gradients, while the NLL's can spike when σ is small. TabPFN uses a binned output alone for regression [1].
- **It may hurt:** the shared layers may favour the histogram, leaving the Gaussian head a worse NLL than it would reach alone.
- **How we check:** sweep λ over 0, 0.5, 1 and 2 (T6) and compare each run's best validation NLL, alongside CE and binned R² so the binned head's side is counted too.
- **Remedies, simplest first:** lower λ or divide `ce` by ln 64; schedule λ; feed the binned head `x.detach()`; automatic loss balancing only if those fall short.

## Pitfalls

- **Test discipline:** look at the test sets once, after all choices are made. Any choice informed by test results turns them into validation data.
- **Validation is now a selection set:** after choosing `best.pt` on penguins and mpg, their scores are optimistic; report the test sets as the honest numbers.
- **Out-of-range tables:** Anscombe's 11-row tables give about 9 context rows, against 32–57 in training; treat it as a stress test of table size as well as of outliers.
- **Prior limits:** the DAG prior is far broader than lines and parabolas, but still limited to at most 4 features, scalar nodes and continuous activations: outliers (Anscombe III), step-like rules and categorical data remain outside it.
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
| `data/prior_generator.py` (`CausalGraphPrior`) | Causal-graph prior, simplified; graph sampler adapted from TabICL [3] (BSD 3-Clause: keep its copyright notice) | "we construct a directed acyclic graph specifying the causal structure underlying the dataset"; "we propagate randomly generated noise … through the root nodes"; "At each edge, we add Gaussian noise" |
| `training/trainer.py` | Warm-up and cosine schedule | "linear warmup and cosine annealing" |
| `training/evaluation.py`, `data/real_datasets.py` | Real development and test sets; repeated splits; per-dataset normalisation | quotes above |

Dataset sources, to cite in `data/real_datasets.py` (from memory; verify before committing): penguins (Horst, Hill and Gorman, `palmerpenguins`, 2020); mpg (Auto MPG, UCI Machine Learning Repository, Quinlan 1993); diabetes (Efron et al., *Annals of Statistics*, 2004, via scikit-learn); Anscombe (*The American Statistician*, 1973).

## Out of scope

Hyperparameter search, more than 4 features, real-table inference with scattered hidden rows, and ensembling over column shuffles.

## References

[1] Hollmann, N., et al. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637, 319–326. https://www.nature.com/articles/s41586-024-08328-6

[2] Hollmann, N., Müller, S., Eggensperger, K. and Hutter, F. (2023). TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second. *ICLR 2023*. https://arxiv.org/abs/2207.01848

[3] TabICL prior library: `RandomCauchyDAG` in `src/tabicl/prior/graph_lib/_graph.py` and `check_x_y_ancestors_overlap` in `src/tabicl/prior/graph_lib/_dataset.py`. Soda team @ Inria. https://github.com/soda-inria/tabicl (BSD 3-Clause).
