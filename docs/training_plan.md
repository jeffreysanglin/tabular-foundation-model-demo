# Training Plan

Last updated: 2026-12-06

Train `TabularModel` on freshly drawn synthetic tables for a set number of epochs, with validation, checkpoints and plots. The logic lives in a `training/` package; a short `train_model.ipynb` at the repo root drives it. This plan follows `docs/neural_net_plan.md`; `docs/implementation_plan.md` remains the record.

**Prerequisite:** wire the binned head into `model/tabular_model.py` (import, register `"binned"`, combined loss), so training uses NLL + λ · cross-entropy.

## What an epoch means here

There is no fixed dataset: every step draws new tables from the priors, so the model never sees a table twice. An **epoch is a fixed number of steps** (default 500), which sets the rhythm for validation, logging and checkpoints. The risk is undertraining, not overfitting.

## Chunks

| # | Chunk | Files | Contents | Done when |
| --- | --- | --- | --- | --- |
| T1 | Training config and optimiser | `training/__init__.py`, `training/config.py`, `training/trainer.py` | `TrainConfig` dataclass (epochs, steps per epoch, batch size, learning rate, weight decay, warm-up fraction, gradient clip, bfloat16 on/off, seed, checkpoint folder); AdamW with weight decay off for LayerNorm weights and biases; linear warm-up then cosine decay | The learning-rate schedule plots as a short rise, then a smooth decay towards 0 |
| T2 | Training step | `training/trainer.py` | `Trainer.train_epoch()`: fresh batch per step, bfloat16 autocast, gradient clipping at 1.0, logs total loss, NLL and cross-entropy | Loss falls over a short run on CUDA |
| T3 | Validation and checkpoints | `training/trainer.py` | Fixed validation set (pre-drawn batches, fixed seed) evaluated each epoch: NLL, cross-entropy, RMSE in original units, ±1σ coverage (should be about 68%); save the best model with its configs; compare a Gaussian-only run (λ = 0) against λ = 1 | Validation metrics improve across epochs; the best checkpoint reloads and reproduces its metrics; the λ comparison shows whether the binned loss helps or hurts validation NLL |
| T4 | Training notebook | `train_model.ipynb` | Build, train N epochs, plot training and validation curves, plot predictions against truth for a few tables | One complete run with plots |
| T5 (optional) | Baseline and variety | `training/baseline.py` | Compare with a scikit-learn polynomial fit on each table's context rows; vary table size between batches | The model matches or beats the baseline on linear and quadratic tables |

## Defaults

| Setting | Default |
| --- | --- |
| Batch size | 64 tables |
| Steps per epoch × epochs | 500 × 20 = 10,000 steps |
| Peak learning rate | 3e-4, with 5% warm-up, cosine decay |
| Weight decay | 0.01 (not on LayerNorm weights or biases) |
| Gradient clip | 1.0 (max norm) |
| Precision | bfloat16 if `torch.cuda.is_bf16_supported()`, else float32 |
| Validation | 20 fixed batches, seed 1234 |
| Checkpoints | `checkpoints/`, added to `.gitignore` |

## Two losses, one model

Training minimises `total = nll + λ · ce` (λ = `binned_weight`).

- **How the gradients combine:** by the chain rule, each head's own weights get gradient only from their own loss; the 6 shared layers get the sum, ∂nll/∂θ + λ · ∂ce/∂θ. Both losses target the same thing (the hidden `y`'s distribution), so their gradients mostly agree, and the extra loss often enriches the shared features (multi-task learning).
- **Scale imbalance:** `ce` starts near ln 64 ≈ 4.16, `nll` near 1.5, so at λ = 1 the binned loss dominates the shared layers early on.
- **It may help:** cross-entropy has bounded, well-behaved gradients, while the NLL's gradients can spike when σ is small. A strong binned signal can shape the shared layers to represent the whole predictive distribution, which the Gaussian head can then read. TabPFN uses a binned output alone for regression. Whether it helps here is an empirical question.
- **It may hurt:** the shared layers may favour the histogram, leaving the Gaussian head with less suitable features and a worse NLL than it would reach alone.
- **How we check:** log `nll` and `ce` separately in training (T2) and validation (T3), and compare validation NLL for λ = 0 against λ = 1 (T3).
- **Remedies if they compete, simplest first:** lower λ, or divide `ce` by ln 64 so both start on similar scales; schedule λ (high early, lower later); feed the binned head `x.detach()` so it reads the shared features without shaping them; automatic loss balancing (learned per-loss weights) only if those fall short.

## Pitfalls

- **Fixed validation set:** new validation tables each epoch make the curves noisy and hard to compare.
- **Calibration:** a low NLL with ±1σ coverage far from 68% means σ is miscalibrated; track both.
- **Mixed precision:** keep the loss in float32; autocast does this for most loss operations.
- **Learning rate:** if the loss spikes or turns NaN, lower the peak rate or lengthen the warm-up before changing the model.
- **Prior limits:** a model trained only on one-feature linear and quadratic priors will look strong on those and generalise poorly elsewhere; multi-feature priors are in `TODO.md`.
- **Checkpoint size:** about 6.5 MB each (1.6 M float32 parameters); keep only the best and the latest.

## Out of scope

Hyperparameter search, multi-feature priors, real-table inference (scattered hidden rows) and evaluation on real datasets.
