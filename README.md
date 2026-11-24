# tabular-model
A demo of a foundational tabular model.

The model is a transformer trained only on synthetic datasets drawn from a prior. Once trained, it predicts missing values in a new table in a single forward pass, using the filled-in rows as context, without being fitted to that table.

## Contents

- `data/prior_generator.py`: function-family priors (linear and quadratic) built on a shared abstract base class, plus noise generation.
- `data/example_prior_generator.ipynb`: example usage and plots of sampled datasets.

## Acknowledgements

This project is an independent, simplified demonstration of the prior-data fitted network (PFN) approach introduced by Müller et al. (2022) and applied to tabular data in TabPFN (Hollmann et al., 2023, 2025). It does not use or reproduce TabPFN code.

## References

- Müller, S., Hollmann, N., Pineda Arango, S., Grabocka, J., & Hutter, F. (2022). *Transformers Can Do Bayesian Inference.* International Conference on Learning Representations (ICLR).
- Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2023). *TabPFN: A Transformer That Solves Small Tabular Classification Problems in a Second.* International Conference on Learning Representations (ICLR).
- Hollmann, N., et al. (2025). *Accurate predictions on small data with a tabular foundation model.* Nature.
