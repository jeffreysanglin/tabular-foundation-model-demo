"""Training loop pieces: optimiser, learning-rate schedule and  the Trainer."""
import os
import numpy as np
from dataclasses import asdict
import math
import torch

from .evaluation import evaluate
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
    """Train a TabularModel on freshly drawn synthetic tables and validates on real tables."""

    def __init__(self, model, table_generator, val_tables, config, device):
        self.model = model.to(device)
        self.table_generator = table_generator          # TableBatchGenerator
        self.config = config                            # TrainConfig
        self.device = device
        self.optimizer = build_optimizer(self.model, config)
        self.scheduler = build_scheduler(self.optimizer, config)
        self.device_type = torch.device(device).type    # "cuda" or "cpu", for autocast
        self.use_bf16 = config.use_bf16 and self.device_type == "cuda" and torch.cuda.is_bf16_supported()
        self.history = []                               # one dict of numbers per step
        self.val_tables = {name: batch.to(device) for name, batch in val_tables.items()}
        self.epoch_log = []

    def validate(self):
        """Per-dataset metrics on the real validation tables, plus their mean NLL for choosing best.pt."""
        per_dataset = evaluate(self.model, self.val_tables, seed=self.config.val_seed)
        mean_nll = sum(m["nll"] for m in per_dataset.values()) / len(per_dataset)
        return per_dataset, mean_nll

    def save_checkpoint(self, path, epoch, val_metrics):
        """Save weights plus both configs, so the model can be rebuilt exactly."""
        torch.save({"model": self.model.state_dict(), "model_config": asdict(self.model.config),
                    "train_config": asdict(self.config), "epoch": epoch, "val": val_metrics}, path)
    
    def diagnose(self):
        """One verdict on the latest epoch, checking the plan's conditions in order."""
        cfg, log = self.config, self.epoch_log
        start_nll = np.mean([h["nll"] for h in self.history[:cfg.gate_start_steps]])
        if start_nll - log[-1]["train"]["nll"] < cfg.gate_min_nll_drop:
            return "Training is not progressing on the priors: check learning rate, data or model."
        val_nll = [e["val_nll"] for e in log]
        stalled = len(val_nll) - 1 - int(np.argmin(val_nll)) >= cfg.gate_patience
        train_falling = len(log) > cfg.gate_patience and \
            log[-1]["train"]["nll"] < log[-1 - cfg.gate_patience]["train"]["nll"]
        if (stalled and train_falling) or val_nll[-1] > val_nll[0]:
            return "Learning on the priors is not transferring to real data: the priors may be unrepresentative."
        for name, m in log[-1]["val"].items():
            if m["r2"] < max(m["r2_linear"], m["r2_quadratic"]):
                return f"{name}: worse than a simple polynomial fit on the same context rows."
            low, high = cfg.coverage_range
            if m["coverage_1sd"] < low:
                return f"{name}: overconfident on real data (σ too small)."
            if m["coverage_1sd"] > high:
                return f"{name}: too cautious on real data (σ too large)."
        return "Learning on the priors is transferring to real data."

    def fit(self):
        """Train for n_epochs; score real validation data each epoch; keep the best and the last checkpoint."""
        os.makedirs(self.config.checkpoint_dir, exist_ok=True)
        best = float("inf")
        for epoch in range(1, self.config.n_epochs + 1):
            train_metrics = self.train_epoch()
            # validate() returns metrics per dataset, plus the mean NLL across datasets
            val_metrics, val_nll = self.validate()
            # epoch_log entry: train numbers, val per dataset, and the mean val NLL
            self.epoch_log.append({"epoch": epoch, "train": train_metrics, "val": val_metrics, "val_nll": val_nll})
            # Printed each epoch: a summary line, one line per dataset, then the verdict.
            # RMSE is dropped: grams and mpg can't be averaged, so per-dataset R² replaces it.
            print(f"epoch {epoch:3d} | train nll {train_metrics['nll']:.3f} | val nll {val_nll:.3f}")
            for name, m in val_metrics.items():
                print(f"    {name:9s} nll {m['nll']:6.3f}  r2 {m['r2']:.2f} (linear {m['r2_linear']:.2f}, "
                      f"quadratic {m['r2_quadratic']:.2f})  coverage {m['coverage_1sd']:.2f}")
            print(f"    verdict: {self.diagnose()}")
            # best.pt chosen by mean validation NLL (Gaussian only), so changing λ doesn't change what "best" means
            if val_nll < best:
                best = val_nll
                self.save_checkpoint(os.path.join(self.config.checkpoint_dir, "best.pt"), epoch, val_metrics)
        self.save_checkpoint(os.path.join(self.config.checkpoint_dir, "last.pt"), epoch, val_metrics)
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