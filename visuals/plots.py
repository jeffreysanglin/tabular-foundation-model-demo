import numpy as np
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import r2_score


def _to_numpy(*tensors):
    return [t.float().cpu().numpy() for t in tensors]

@torch.no_grad()
def gaussian_summary(model, batch, generator=None):
    """Gaussian head, per hidden cell, in original units: true y, mean, and mean ± σ."""
    mean, sd = model.predict(batch, generator=generator)
    h = batch.hidden_mask
    # y is true y; return all three to cpu as numpy
    y, mu, s = _to_numpy(batch.targets[h], mean[h], sd[h])
    return {"head": "Gaussian", "y": y, "pred": mu, "lo": mu - s, "hi": mu + s}


@torch.no_grad()
def binned_summary(model, batch, generator=None):
    """Binned head, per hidden cell, in original units: true y, probability-weighted mean, 16th and 84th percentiles."""
    outputs, norm = model(batch, generator=generator)
    h = batch.hidden_mask
    probs = outputs["binned"].softmax(-1)[h]                      # [cells, 64]
    centres = model.prediction_heads["binned"].centres            # bin centres, normalised units
    cdf, last = probs.cumsum(-1), len(centres) - 1
    lo = centres[(cdf < 0.16).sum(-1).clamp(max=last)]            # first bin reaching 16%
    hi = centres[(cdf < 0.84).sum(-1).clamp(max=last)]            # first bin reaching 84%
    mid = (probs * centres).sum(-1)
    # get the context-rows' true std and mean for each hidden cell
    std, mean = (t.expand_as(batch.targets)[h] for t in (norm.std, norm.mean))
    # De-normalize them
    y, pred, lo, hi = _to_numpy(batch.targets[h], *(z * std + mean for z in (mid, lo, hi)))
    return {"head": "Binned", "y": y, "pred": pred, "lo": lo, "hi": hi}


def plot_predictions(model, tables, heads=(gaussian_summary, binned_summary), seed=1234):
    """Prediction against truth: one column per table, one row per head, 68% interval as error bars.

    tables: {name: TableBatch}. heads: any of gaussian_summary, binned_summary.
    """
    # pull linear layer's weight matrix from parameters
    device = next(model.parameters()).device
    # Create subplots for each output head and dataset
    fig, axes = plt.subplots(len(heads), len(tables), figsize=(6 * len(tables), 4 * len(heads)), squeeze=False)
    # Enumerate through the table name and batches
    for j, (name, batch) in enumerate(tables.items()):
        # Send batch to gpu.
        batch = batch.to(device)
        
        for i, summarise in enumerate(heads):
            # Create same tags as evaluation.
            tags = torch.Generator(device=device).manual_seed(seed + j)
            # Call bin or gauss summary function on the model, batch, and tag
            head_summary = summarise(model, batch, tags)
            y, pred = head_summary["y"], head_summary["pred"]
            # Coverage: share of true values inside the model's predicted 68%
            # interval (≈ 0.68 if honest)
            coverage = np.mean((y >= head_summary["lo"]) & (y <= head_summary["hi"]))
            # Avoid negative error from matplotlib.
            err = [
                np.clip(pred - head_summary["lo"], 0, None), # raises low pred to 0
                np.clip(head_summary["hi"] - pred, 0, None)  # raises low hi to 0.
            ]
            ax = axes[i, j]
            # x: true value, y: prediction. Below the line = underestimate; a bar
            # that misses the line = true value outside the interval
            ax.errorbar(y, pred, yerr=err, fmt="o", ms=3, alpha=0.4)
            # set chart limits.
            lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
            ax.plot(lims, lims, "k--", lw=1)                                     # perfect prediction
            # Add title and labels and stuff
            ax.set(
                title=(
                    f"{name}, {head_summary['head']}: R² {r2_score(y, pred):.2f}, "
                    f"68% coverage {coverage:.2f}"
                ),
                xlabel="true y", ylabel="prediction"
            )
    fig.tight_layout()
    return fig