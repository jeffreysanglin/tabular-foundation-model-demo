# tabular-model

A small, from-scratch **prior-fitted network** for tables: a transformer trained only on synthetic tables from random causal graphs, which then predicts the missing values of a new, real table in a single forward pass, following TabPFN (Hollmann et al., 2025, *Nature*).

## Results at a glance

R² on hidden values of real tables the model never trained on, against regressions fitted to each table's own context rows:

| Dataset | Role | Model (binned head) | Best baseline |
| --- | --- | --- | --- |
| Palmer penguins | Validation | 0.80 | 0.75 |
| Auto MPG | Validation | 0.73 | 0.68 |
| ACS income, New York 2018 | Evaluation | 0.39 | 0.36 |
| Diabetes | Test | 0.20 | 0.37 |

The model matches or beats the baselines on three of the four, and loses on diabetes. Details are in `train_model.ipynb` and `tabular_model_demo.ipynb`.

## Installation

### System requirements

- **A mid-range home PC is enough.** The model has about 1.6 million parameters and was trained on a single consumer NVIDIA GPU (training took about **TODO** on that machine).
- **GPU:** an NVIDIA GPU with CUDA is recommended for training. The demo notebook runs on a CPU.
- **Python 3.12** (3.10 or later should work).
- **Disk:** about 150 MB for the downloaded census files (only a small sample is kept for the evaluation).
- **Internet** on the first run, to download the datasets.

### Steps

1. Clone the repository:

   ```bash
   git clone https://github.com/jeffreysanglin/tabular-model.git
   cd tabular-model
   ```

2. Create an environment (conda shown; `venv` works too):

   ```bash
   conda create -n tabular python=3.12
   conda activate tabular
   ```

3. Install PyTorch first, with the command for your system from https://pytorch.org/get-started/locally/ (choose your CUDA version, or CPU).

4. Install the remaining packages and JupyterLab:

   ```bash
   pip install -r requirements.txt pandas jupyterlab
   ```

   Key packages: `torch` (the model), `numpy` and `pandas` (data), `scikit-learn` (baselines and the diabetes data), `seaborn` (penguins, mpg and Anscombe data), `folktables` (census data), `matplotlib` (plots).

5. Check the install. The first command should print `True` if your GPU is usable; the second should print `1609090`, the number of model parameters:

   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   ```bash
   python -c "from model import ModelConfig, TabularModel; print(sum(p.numel() for p in TabularModel(ModelConfig()).parameters()))"
   ```

6. Start JupyterLab and run `train_model.ipynb`, then `tabular_model_demo.ipynb`, each top to bottom:

   ```bash
   jupyter lab
   ```

### Datasets

The notebooks download every dataset on first use and save it in `datasets/`, which git ignores.

| Dataset | Used for | Source |
| --- | --- | --- |
| Palmer penguins | Validation | `seaborn.load_dataset("penguins")`, https://github.com/mwaskom/seaborn-data |
| Auto MPG | Validation | `seaborn.load_dataset("mpg")`, https://github.com/mwaskom/seaborn-data |
| Diabetes | Test | `sklearn.datasets.load_diabetes` (bundled with scikit-learn) |
| Anscombe's quartet | Test | `seaborn.load_dataset("anscombe")`, https://github.com/mwaskom/seaborn-data |
| American Community Survey 2018, New York | Evaluation | https://www2.census.gov/programs-surveys/acs/data/pums/2018/1-Year/csv_pny.zip, via `folktables` (about 35 MB; only a 5,000-row sample is kept) |

## File structure

```
tabular-model/
├── README.md
├── requirements.txt             Python packages
├── utils.py                     check_device(): picks cuda, mps or cpu
├── train_model.ipynb            Training, λ sweep, test evaluation
├── tabular_model_demo.ipynb     The tutorial demo
├── data/                        Priors (causal graphs), synthetic table batches, real datasets
├── model/                       The transformer: config, embeddings, two-axis attention, output heads
├── training/                    Trainer, training config, evaluation and baselines
├── visuals/                     Prediction plots and teaching diagrams
├── docs/                        Plans and background notes
├── checkpoints/                 (created by training) trained models and logs
└── datasets/                    (created on first run) downloaded data
```

## `tabular_model_demo.ipynb`: the tutorial

A walk through how a tabular foundation model works, using the trained checkpoint from `train_model.ipynb`. Running it shows:

1. **Predicting data based on context:** how one forward pass uses a table's visible rows to fill in its hidden values.
2. **Generating data from priors and causal graphs:** how random causal graphs produce synthetic training tables, and why that teaches the model to generalise.
3. **Two-axis attention and column ID encodings:** how cells become tokens, how columns are told apart without positions, and how attention runs along rows and down columns.
4. **Binned and Gaussian output heads:** how a predicted distribution becomes a filled-in value and an interval, including a two-peaked case.
5. **Performance against naive baselines:** the metrics, training curves, validation predictions and an income evaluation on census data.
6. **Improvements based on TabPFN** and **7. Summary.**

## `train_model.ipynb`: training and evaluation

| Step | Key cell | Output |
| --- | --- | --- |
| 1. Setup | `# Setup` | The device in use (`cuda` or `cpu`) |
| 2. Validation tables | `# Validation Tables` | Penguins and mpg, each as 20 resampled 64-row tables |
| 3. Training helper | `# Stitch it together` | `run(binned_weight)`: one training run with its own checkpoint folder |
| 4. Dry run | `# Test two epochs.` | A 2-epoch, 50-step run to check everything works before the long run |
| 5. Full training | `# Do the full run` | 20 epochs × 500 steps × 64 tables (640,000 synthetic tables). Each epoch prints validation NLL, R² beside the baselines, coverage and a diagnostic verdict; `checkpoints/lambda_1/best.pt` is saved. |
| 6. Training curves | `# Make Plots` | Training NLL, validation NLL and validation R² against the best baseline |
| 7. λ sweep | `# Lambda sweep` | Best epoch of each run (λ = 0, 0.5, 1, 2), read from the checkpoints; λ = 1 is best |
| 8. Save and reload | `# Save the training log`, `# Reload best.pt` | `epoch_log.json`, and a check that the checkpoint reproduces its validation metrics |
| 9. Test evaluation | `## Test Data` | Diabetes and Anscombe, scored once, with prediction-against-truth plots for both output heads |

## Acknowledgements, licences and citations

- **This project** is released under the MIT License (see `LICENSE`). It is an independent, simplified demonstration of the prior-fitted network approach and does not use TabPFN's code.
- **Adapted code:** the causal-graph sampler in `data/prior_generator.py` (`sample_cauchy_dag`) is adapted from TabICL's `RandomCauchyDAG`, https://github.com/soda-inria/tabicl, BSD 3-Clause License, Copyright (c) 2025, Soda team @ Inria. The copyright notice is kept in the code, and the full licence text is in `THIRD_PARTY_NOTICES.md`.
- **Datasets** remain under their sources' terms; the census data is a public U.S. Census Bureau release.

### References

- Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2023). TabPFN: A transformer that solves small tabular classification problems in a second. *ICLR 2023*. https://arxiv.org/abs/2207.01848
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. *Nature*, 637, 319–326. https://doi.org/10.1038/s41586-024-08328-6
- Müller, S., Hollmann, N., Pineda Arango, S., Grabocka, J., & Hutter, F. (2022). Transformers can do Bayesian inference. *ICLR 2022*.
- Vaswani, A., et al. (2017). Attention is all you need. *NIPS 2017*. https://arxiv.org/abs/1706.03762
- Dataset references (Horst et al., 2020; Quinlan, 1993; Efron et al., 2004; Anscombe, 1973; U.S. Census Bureau, 2019; Ding et al., 2021) are listed in full at the end of `tabular_model_demo.ipynb`.
