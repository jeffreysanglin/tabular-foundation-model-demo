"""Score a model on fixed real-data tables beside simple baselines."""
import numpy as np
import torch
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# Refit from scratch on every table: .fit() discards the previous table's coefficients.
BASELINES = {
    "linear": make_pipeline(StandardScaler(), LinearRegression()),
    "quadratic": make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.0)),
}


def baseline_predictions(baseline, values, n_context):
    """Fit on each table's context rows; return query-row predictions, tables in order."""
    return np.concatenate([
        baseline.fit(t[:n_context, :-1], t[:n_context, -1]).predict(t[n_context:, :-1])
        for t in values
    ])


def _tag_generator(device, seed):
    """Validation tag generator; seeded so model gets same column tags each epoch."""
    return torch.Generator(device=device).manual_seed(seed)


@torch.no_grad()
def evaluate(model, tables, seed=1234):
    """Per-dataset metrics on the hidden cells. tables: {name: TableBatch}. Returns {name: {metric: value}}."""
    model.eval()
    device = next(model.parameters()).device
    results = {}
    for i, (name, batch) in enumerate(tables.items()):
        batch = batch.to(device)
        _, parts = model.loss(batch, return_parts=True, generator=_tag_generator(device, seed + i))
        mean, sd = model.predict(batch, generator=_tag_generator(device, seed + i))
        outputs, normaliser = model(batch, generator=_tag_generator(device, seed + i))          
        binned_z = model.prediction_heads["binned"].mean(outputs["binned"])                     
        hidden = batch.hidden_mask
        true, pred, sd = batch.targets[hidden], mean[hidden], sd[hidden]     # original units, flattened
        binned_pred = normaliser.inverse(binned_z)[hidden]                                      # new: original units
        true_np = true.float().cpu().numpy()
        values = batch.targets.float().cpu().numpy()                         # [B, n, n_cols] for the baselines
        results[name] = {
            "nll": parts["nll"].item(),                                      # normalised units: comparable across datasets
            "ce": parts["ce"].item(),
            "r2": r2_score(true_np, pred.float().cpu().numpy()),
            "r2_binned": r2_score(true_np, binned_pred.float().cpu().numpy()),                  # new: reported, not gated
            "coverage_1sd": ((pred - true).abs() <= sd).float().mean().item(),
            **{f"r2_{b}": r2_score(true_np, baseline_predictions(baseline, values, batch.n_context))
               for b, baseline in BASELINES.items()},
        }
    return results