# Demonstration: prior fitted tabular-model

A small, from-scratch **prior-fitted network** for tabular data: a transformer trained only on synthetic tables from random causal graphs, which then predicts missing values of a new, real table in a single forward pass, following TabPFN (Hollmann et al., 2025, *Nature*).

## Results at a glance

Without ever training on these datasets, the model matches or beats regressions fitted to each table on three of four, and loses on diabetes:

| Dataset | Role | Model (binned head) | Best baseline |
| --- | --- | --- | --- |
| Palmer penguins | Validation | 0.80 | 0.75 |
| Auto MPG | Validation | 0.73 | 0.68 |
| ACS income, New York 2018 | Test | 0.39 | 0.36 |
| Diabetes | Test | 0.20 | 0.37 |

## Installation
### System rec's

- **A mid-range home PC is enough.** The model has about 1.6 million parameters, trained on a single consumer NVIDIA GPU (about 1 hour per training run).
- **GPU:** an NVIDIA GPU with CUDA is recommended for training. The demonstration notebook runs on cpu.
- **Python 3.12**
- **Disk:** about 150 MB for the downloaded census files (only a small sample is kept for the income test).

### Steps

Clone the repo:

   ```bash
   git clone https://github.com/jeffreysanglin/tabular-model.git
   cd tabular-model
   ```

Create a new env:

   ```bash
   conda create -n tabular python=3.12
   conda activate tabular
   ```

Install PyTorch first, using the command for your system (CUDA version or CPU) from https://pytorch.org/get-started/locally/.

Then, install the remaining packages, including JupyterLab:

   ```bash
   pip install -r requirements.txt
   ```

   Key packages: `torch` (the model), `numpy` and `pandas` (data), `scikit-learn` (baselines and the diabetes data), `seaborn` (penguins, mpg and Anscombe data), `folktables` (census data), `matplotlib` (plots), `jupyterlab` (notebooks).

Check the install. This should print `True` if PyTorch can use your GPU:

   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

Open JupyterLab and run `train_model.ipynb`, then `tabular_model_demo.ipynb`, each top to bottom:

   ```bash
   jupyter lab
   ```

### Datasets

The notebooks download every dataset on first use and save it in `datasets/`, which git ignores. The submission zip already includes `datasets/` (the small CSVs and a 5,000-row census sample) and the trained checkpoint `checkpoints/lambda_1/best.pt`, so the notebooks run without downloading anything, and `tabular_model_demo.ipynb` runs without training first.

| Dataset | Used for | Source |
| --- | --- | --- |
| Palmer penguins | Validation | `seaborn.load_dataset("penguins")`, https://github.com/mwaskom/seaborn-data |
| Auto MPG | Validation | `seaborn.load_dataset("mpg")`, https://github.com/mwaskom/seaborn-data |
| Diabetes | Test | `sklearn.datasets.load_diabetes` (bundled with scikit-learn) |
| Anscombe's quartet | Test | `seaborn.load_dataset("anscombe")`, https://github.com/mwaskom/seaborn-data |
| American Community Survey 2018, New York | Test | https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pny.zip, via `folktables` (about 35 MB; only a 5,000-row sample is kept) |

## File structure

```
tabular-model/
...
├── utils.py                     check_device(): picks cuda, mps or cpu
├── train_model.ipynb            Training, λ sweep, test evaluation
├── tabular_model_demo.ipynb     The tutorial demo
├── data/                        Priors (causal graphs), synthetic table batches, real datasets
├── model/                       The transformer: config, embeddings, two-axis attention, output heads
├── training/                    Trainer, training config, evaluation and baselines
└── visuals/                     Prediction plots and teaching diagrams
```

## `tabular_model_demo.ipynb`: the tutorial

A walk-through of how a tabular foundation model works, using the model trained in `train_model.ipynb`:

1. **Predicting from context:** filling hidden values from a table's visible rows.
2. **Priors and causal graphs:** generating synthetic training tables.
3. **Two-axis attention and column IDs:** how the transformer reads a table.
4. **Output heads:** turning a predicted distribution into a value and an interval.
5. **Performance:** results against naive baselines.
6. **Improvements and summary.**

## `train_model.ipynb`: training and evaluation

Trains the model and evaluates it. Run the cells in order:

1. **Setup** (`# Setup`): prints the device, `cuda` or `cpu`.
2. **Validation tables** (`# Validation Tables`): penguins and mpg, 20 resampled tables each.
3. **Training helper** (`# Stitch it together`): `run(binned_weight)` trains one model with its own checkpoint folder.
4. **Dry run** (`# Test two epochs.`): a short run to check that everything works.
5. **Full training** (`# Do the full run`): 20 epochs × 500 steps (640,000 synthetic tables), printing validation metrics each epoch and saving `checkpoints/lambda_1/best.pt`.
6. **Training curves** (`# Make Plots`): training NLL, validation NLL and validation R² against the baseline.
7. **λ sweep** (`# Lambda sweep`): the best epoch of each run; λ = 1 is best.
8. **Save and reload** (`# Save the training log`, `# Reload best.pt`): saves `epoch_log.json` and checks the checkpoint reproduces its metrics.
9. **Test evaluation** (`## Test Data`): diabetes and Anscombe, scored once, with prediction plots.

## Acknowledgements, licences and citations

- **This project** is released under the MIT + No Capture License (MITNC-1.1), a
  source-available license that is *not* OSI open source (see `LICENSE`). In short: it
  grants MIT-style permissions (use, modify, distribute, sell) to everyone, except that
  entities whose corporate group trains or offers general-purpose AI models that are
  publicly capped or invitation-gated while equivalent capabilities are withheld from the
  public receive no rights under this license, including no text or data mining rights.
  MITNC-1.1 applies to this repository's original contributions only; the BSD-licensed
  portions listed below remain under BSD 3-Clause, and the datasets remain under their
  sources' terms. This project is an independent, simplified demonstration of the
  prior-fitted network approach and does not use TabPFN's code.
- **Adapted code:** the causal-graph sampler in `data/prior_generator.py`
  (`sample_cauchy_dag`) is adapted from TabICL's `RandomCauchyDAG`,
  https://github.com/soda-inria/tabicl, BSD 3-Clause License, Copyright (c) 2025,
  Soda team @ Inria. The copyright notice is kept in the code, and the full licence
  text is in `THIRD_PARTY_NOTICES.md`. Because BSD 3-Clause is permissive, third
  parties may use, modify, and redistribute that function under the BSD terms
  independently of MITNC-1.1.
- **Datasets** remain under their sources' terms, and nothing in MITNC-1.1 or this
  repository's license changes them. In particular, the census data is a public
  U.S. Census Bureau release and is not subject to MITNC-1.1. No additional
  restrictions are claimed over the datasets in this repository or over anything
  derived from them, including their use in datasets, benchmarks, or training corpora.
### References

- Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2023). TabPFN: A transformer that solves small tabular classification problems in a second. *ICLR 2023*. https://arxiv.org/abs/2207.01848
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637, 319–326. https://doi.org/10.1038/s41586-024-08328-6
- Müller, S., Hollmann, N., Pineda Arango, S., Grabocka, J., & Hutter, F. (2022). Transformers can do Bayesian inference. *ICLR 2022*.
- Vaswani, A., et al. (2017). Attention is all you need. *NIPS 2017*. https://arxiv.org/abs/1706.03762
- Dataset references (Horst et al., 2020; Quinlan, 1993; Efron et al., 2004; Anscombe, 1973; U.S. Census Bureau, 2019; Ding et al., 2021) are listed in full at the end of `tabular_model_demo.ipynb`.
