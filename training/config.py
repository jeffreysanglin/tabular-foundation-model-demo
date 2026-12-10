"""Settings for a training run; model settings stay in ModelConfig."""
from dataclasses import dataclass


@dataclass
class TrainConfig:
    """Every training setting in one place."""
    n_epochs: int = 20                  # an epoch = steps_per_epoch fresh batches (there is no fixed dataset)
    steps_per_epoch: int = 500
    batch_size: int = 64                # tables per batch
    lr: float = 3e-4                    # peak learning rate, reached at the end of warm-up
    weight_decay: float = 0.01          # AdamW; weight matrices only
    warmup_frac: float = 0.05           # share of all steps spent ramping the learning rate up from 0
    grad_clip: float = 1.0              # maximum gradient norm per step (used in T2)
    use_bf16: bool = True               # bfloat16 autocast on CUDA if supported (used in T2)
    seed: int = 0
    val_seed: int = 1234                # column tags for evaluation
    gate_start_steps: int = 50          # "training NLL at the start" = mean of the first 50 steps
    gate_min_nll_drop: float = 0.1      # training NLL must fall at least this much (nats) to count as progress
    gate_patience: int = 3              # epochs without a new best validation NLL
    coverage_range: tuple = (0.50, 0.85) # determining whether coverage is near ~68%
    checkpoint_dir: str = "checkpoints"

    @property
    def total_steps(self):
        """All training steps across all epochs."""
        return self.n_epochs * self.steps_per_epoch