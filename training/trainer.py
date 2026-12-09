"""Training loop pieces: optimiser, learning-rate schedule and (from T2) the Trainer."""
import os
from dataclasses import asdict
import math
import torch

from data.table_generator import TableBatchGenerator
from model import ModelConfig, TabularModel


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


def load_model(path, device):
    """Rebuild a TabularModel from a checkpoint; returns the model and the checkpoint contents."""
    checkpoint = torch.load(path, map_location=device)
    model = TabularModel(ModelConfig(**checkpoint["model_config"])).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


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
        self.val_set = self._build_validation_set()
        self.epoch_log = []

    def _build_validation_set(self):
        """Pre-draw validation batches with a fixed seed, so every epoch is scored on the same tables."""
        gen = TableBatchGenerator(
            priors=self.table_generator.priors,
            n_rows=self.table_generator.n_rows,
            context_fraction=self.table_generator.context_fraction,
            seed=self.config.val_seed
        )
        return [gen.draw_batch(self.config.batch_size, device=self.device) for _ in range(self.config.val_batches)]

    def _tag_generator(self, i):
        """Seeded generator so validation batch i always gets the same column tags."""
        return torch.Generator(device=self.device).manual_seed(self.config.val_seed + i)

    @torch.no_grad()
    def validate(self):
        """Average metrics over the fixed validation set."""
        self.model.eval()
        totals = {}
        for i, batch in enumerate(self.val_set):
            with torch.autocast(device_type=self.device_type, dtype=torch.bfloat16, enabled=self.use_bf16):
                loss, parts = self.model.loss(batch, return_parts=True, generator=self._tag_generator(i))
            mean, sd = self.model.predict(batch, generator=self._tag_generator(i))
            err = (mean - batch.targets)[batch.hidden_mask]                  # original units
            metrics = {
                "loss": loss.item(),
                **{name: value.item() for name, value in parts.items()},
                "rmse": err.pow(2).mean().sqrt().item(),
                "coverage_1sd": ((err / sd[batch.hidden_mask]).abs() <= 1).float().mean().item(),
            }
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value
        return {key: value / len(self.val_set) for key, value in totals.items()}

    def save_checkpoint(self, path, epoch, val_metrics):
        """Save weights plus both configs, so the model can be rebuilt exactly."""
        torch.save({"model": self.model.state_dict(), "model_config": asdict(self.model.config),
                    "train_config": asdict(self.config), "epoch": epoch, "val": val_metrics}, path)

    def fit(self):
        """Train for n_epochs, validating each epoch; keep the best and the last checkpoint."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        best = float("inf")
        for epoch in range(1, self.config.n_epochs + 1):
            train, val = self.train_epoch(), self.validate()
            self.epoch_log.append({"epoch": epoch, "train": train, "val": val})
            print(f"epoch {epoch:3d} | train loss {train['loss']:.3f} | val nll {val['nll']:.3f} "
                  f"ce {val['ce']:.3f} rmse {val['rmse']:.3f} coverage {val['coverage_1sd']:.2f}")
            if val["loss"] < best:
                best = val["loss"]
                self.save_checkpoint(os.path.join(self.config.checkpoint_dir, "best.pt"), epoch, val)
        self.save_checkpoint(os.path.join(self.config.checkpoint_dir, "last.pt"), epoch, val)
        return self.epoch_log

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