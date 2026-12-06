"""Training loop pieces: optimiser, learning-rate schedule and (from T2) the Trainer."""
import math

import torch


def build_optimizer(model, config):
    """AdamW with weight decay on weight matrices only, not on LayerNorm weights or biases."""
    decay, no_decay = [], []
    for param in model.parameters():
        (decay if param.ndim >= 2 else no_decay).append(param)     # matrices are 2-D; biases and norms are 1-D
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.lr)


def build_scheduler(optimizer, config):
    """Linear warm-up from 0 to the peak rate, then cosine decay towards 0."""
    total = config.total_steps
    warmup = max(1, int(config.warmup_frac * total))

    def lr_factor(step):
        """Multiplier on the peak rate at this step: 0 → 1 during warm-up, then 1 → 0 along a cosine."""
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


class Trainer:
    """Train a TabularModel on freshly drawn synthetic tables."""

    def __init__(self, model, table_generator, config, device):
        self.model = model.to(device)
        self.table_generator = table_generator          # TableBatchGenerator
        self.config = config                            # TrainConfig
        self.device = device
        self.optimizer = build_optimizer(self.model, config)
        self.scheduler = build_scheduler(self.optimizer, config)
        self.device_type = torch.device(device).type    # "cuda" or "cpu", for autocast
        self.use_bf16 = config.use_bf16 and self.device_type == "cuda" and torch.cuda.is_bf16_supported()
        self.history = []                               # one dict of numbers per step

    def train_step(self):
        """One update on a fresh batch; returns that step's numbers."""
        batch = self.table_generator.draw_batch(self.config.batch_size, device=self.device)
        # autocast: Pytorch picks appropriate precision for operations on the fly
        with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16, enabled=self.use_bf16):
            loss, parts = self.model.loss(batch, return_parts=True)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        return {
            "loss": loss.item(),
            **{name: value.item() for name, value in parts.items()},   # "nll", "ce"
            "grad_norm": grad_norm.item(),                              # size before clipping
            "lr": self.scheduler.get_last_lr()[0],
        }

    def train_epoch(self):
        """Run steps_per_epoch updates; returns the epoch's average of each logged number."""
        self.model.train()
        steps = [self.train_step() for _ in range(self.config.steps_per_epoch)]
        self.history.extend(steps)
        return {metric: sum(step[metric] for step in steps) / len(steps) for metric in steps[0]}