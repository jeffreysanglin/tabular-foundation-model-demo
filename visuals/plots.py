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
    std, mean = (t.expand_as(batch.targets)[h] for t in (norm.std, norm.mean))
    y, pred, lo, hi = _to_numpy(batch.targets[h], *(z * std + mean for z in (mid, lo, hi)))
    return {"head": "Binned", "y": y, "pred": pred, "lo": lo, "hi": hi}


def plot_predictions(model, tables, heads=(gaussian_summary, binned_summary), seed=1234):
    """Prediction against truth: one column per table, one row per head, 68% interval as error bars.

    tables: {name: TableBatch}. heads: any of gaussian_summary, binned_summary.
    """
    device = next(model.parameters()).device
    fig, axes = plt.subplots(len(heads), len(tables), figsize=(6 * len(tables), 4 * len(heads)), squeeze=False)
    for j, (name, batch) in enumerate(tables.items()):
        batch = batch.to(device)
        for i, summarise in enumerate(heads):
            tags = torch.Generator(device=device).manual_seed(seed + j)          # same tags as evaluate
            s = summarise(model, batch, tags)
            y, pred = s["y"], s["pred"]
            coverage = np.mean((y >= s["lo"]) & (y <= s["hi"]))
            err = [np.clip(pred - s["lo"], 0, None), np.clip(s["hi"] - pred, 0, None)]
            ax = axes[i, j]
            ax.errorbar(y, pred, yerr=err, fmt="o", ms=3, alpha=0.4)
            lims = [min(y.min(), pred.min()), max(y.max(), pred.max())]
            ax.plot(lims, lims, "k--", lw=1)                                     # perfect prediction
            ax.set(title=f"{name}, {s['head']}: R² {r2_score(y, pred):.2f}, 68% coverage {coverage:.2f}",
                   xlabel="true y", ylabel="prediction")
    fig.tight_layout()
    return fig