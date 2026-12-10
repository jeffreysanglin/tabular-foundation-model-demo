# Improvement Ideas

Last updated: 2026-12-10

Ideas for lowering validation NLL after the first λ sweep (T6), plus one fix to the diagnostic gate. Nothing here is implemented yet.

## Where we are

First λ sweep: 20 epochs × 500 steps per run, one seed per λ. Numbers are from each run's best epoch.

| λ | Best val NLL (epoch) | penguins R² (best baseline 0.75) | mpg R² (best baseline 0.68) | Coverage (penguins / mpg) |
| --- | --- | --- | --- | --- |
| 0 | 0.712 (8) | 0.75 | 0.74 | 0.71 / 0.74 |
| 0.5 | 0.687 (17) | 0.80 | 0.72 | 0.73 / 0.69 |
| **1** | **0.670 (19)** | **0.80** | **0.73** | **0.74 / 0.70** |
| 2 | 0.685 (19) | 0.80 | 0.73 | 0.73 / 0.75 |

- λ = 1 is the choice. λ = 0.5 and 2 are within noise of it (under 0.02 nats with one seed); λ = 0 is about 0.04 worse and stops improving after epoch 8.
- The model beats both baselines on both validation datasets, having seen only synthetic tables.
- Coverage of 0.70–0.75 means σ is slightly wide, well inside the gate's 0.50–0.85 range.
- Validation NLL flattens after about epoch 13 while training NLL keeps falling. That points to a mismatch between the prior and real data rather than too little training.
- Training NLL swings between about 0.4 and 1.7 from epoch to epoch, with the same pattern in every run. Every run uses the same seed, so the swings come from which tables were drawn, not from the model.

## Gate fix: "not transferring" false alarms

The second check in `Trainer.diagnose` is meant to flag training that improves on synthetic tables but not on real ones. It compares a single epoch's training NLL with the epoch three back, and with swings of 0.4–1.7 that comparison is "falling" about half the time by chance. Whenever validation is flat, the warning then fires without cause, as it did in epochs 18–20 of the λ = 0 run.

Fix: compare three-epoch averages and require a real drop.

```python
        p = cfg.gate_patience
        recent = np.mean([e["train"]["nll"] for e in log[-p:]])            # last 3 epochs
        earlier = np.mean([e["train"]["nll"] for e in log[-2 * p:-p]])    # the 3 before
        train_falling = len(log) >= 2 * p and earlier - recent >= cfg.gate_min_nll_drop
```

The gate doesn't affect model selection, so changing it doesn't touch test discipline.

## Ideas, cheapest first

| # | Change | Retrain? | Expected effect | Notes |
| --- | --- | --- | --- | --- |
| 1 | **Score the binned head's NLL.** Treat the histogram as a density: NLL = CE + ln(bin width); with bin width 10/64 ≈ 0.156, NLL = CE − 1.86. | No | Unknown; it can beat the Gaussian on skewed targets | TabPFN 2025 uses only this kind of output. One line in `evaluate`; it tells us whether the bell shape is what limits the Gaussian NLL. |
| 2 | **Average over several tag seeds at inference.** Run each table with, say, 8 column-tag seeds and average the predicted distributions as a mixture. | No | A consistent small gain; averaged predictions almost always score better than one draw | TabPFN does this with feature orderings and encodings. 8 forward passes; about 15 lines of code. |
| 3 | **Make the prior look more like real data.** Root nodes are always N(0, 1), so root X columns are always symmetric and bell-shaped, while real columns such as body mass and horsepower are skewed and positive. Draw roots from a mix of normal, uniform, log-normal and exponential distributions; vary the noise per node; add activations such as `abs` and sigmoid. | Yes | Probably the largest gain: in the papers, the prior is the main lever | A small change in the root branch of `CausalGraphPrior.sample_table`. Retrain at λ = 1 only. |
| 4 | **Train longer, or use a bigger model.** | Yes | Small at the current size, given the plateau | Our 0.64 M training tables are far fewer than TabPFN's about 130 M, so scale matters eventually, but after #3. |
| 5 | **Look for extreme training tables.** Plot the step-level NLL from `trainer.history`; if a few batches have very large values, cap them or redraw very extreme graphs. | Yes | Steadier training; uncertain gain on real data | Mainly a diagnostic; it should also explain the epoch-to-epoch swings. |

Suggested order: #1 and #2 first (cheap, measurement only), then #3 as the single retraining experiment.

## Pitfalls

- **Validation wears out:** every change chosen by its penguins and mpg score makes those scores a little more optimistic. With only two validation datasets there is a real risk of tuning the prior to them specifically.
  - Change one thing at a time, and keep only changes that help **both** datasets.
  - Consider a third validation dataset, for example seaborn's `tips` (total bill, party size → tip) or `diamonds` (carat, depth, table → price, subsampled). A change that helps all three is more likely to be real.
- **One seed per run:** differences under about 0.02 nats are within noise. Repeat a promising change with two or three seeds before adopting it.
- **Test sets stay untouched:** diabetes and Anscombe are used once, in T7, after every choice here is made, so their numbers stay unbiased however many ideas are tried.
