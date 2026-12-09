"""Small real datasets for validation and test, packaged as TableBatches."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .table_generator import TableBatch

DATA_DIR = Path(__file__).resolve().parent.parent / "datasets"

@dataclass(frozen=True)
class RealDataset:
    """One real dataset: where it comes from, which columns are X, and which is y."""
    name: str
    source: str                 # "seaborn" or "sklearn"
    x_cols: tuple               # up to 4 X columns, matching the training prior
    y_col: str
    group_col: str = None       # Anscombe: one table per group (I-IV)

    @property
    def path(self):
        return DATA_DIR / f"{self.name}.csv"

    def fetch(self):
        """Download once and save the needed columns as a CSV (needs the network for seaborn)."""
        if self.source == "seaborn":
            import seaborn as sns
            df = sns.load_dataset(self.name)
        else:
            from sklearn.datasets import load_diabetes
            df = load_diabetes(as_frame=True, scaled=False).frame
        keep = [c for c in (self.group_col, *self.x_cols, self.y_col) if c]
        DATA_DIR.mkdir(exist_ok=True)
        df[keep].dropna().to_csv(self.path, index=False)

    def load(self):
        """Return the saved CSV as a DataFrame, missing rows dropped."""
        return pd.read_csv(self.path).dropna()

    def resampled_tables(self, n_splits=20, n_rows=64, query_frac=0.2, seed=1234):
        """Return one TableBatch of n_splits random row subsets (per group), y last and hidden in query rows."""
        rng = np.random.default_rng(seed)
        # get the data from csv
        df = self.load() 
        # Handle the Anscombe file that has multiple datasets inside
        groups = [g for _, g in df.groupby(self.group_col)] if self.group_col else [df] 
        # Get X and y in order, then convert to floats.
        arrays = [g[[*self.x_cols, self.y_col]].to_numpy(dtype=float) for g in groups]
        n = min(n_rows, *(len(a) for a in arrays))           # Anscombe: all 11 rows
        tables = [a[rng.choice(len(a), size=n, replace=False)] for _ in range(n_splits) for a in arrays]
        n_context = n - max(1, round(query_frac * n))       # at least one query row
        test_tables = torch.as_tensor(np.stack(tables), dtype=torch.float32)
        return TableBatch.from_targets(test_tables, n_context, [self.name] * len(tables))


DATASETS = {d.name: d for d in [
    # Validation (development)
    RealDataset("penguins", "seaborn", ("bill_length_mm", "bill_depth_mm", "flipper_length_mm"), "body_mass_g"),
    RealDataset("mpg", "seaborn", ("horsepower", "weight", "displacement", "acceleration"), "mpg"),
    # Test: look once, at the end
    RealDataset("diabetes", "sklearn", ("bmi", "bp", "s5", "age"), "target"),
    RealDataset("anscombe", "seaborn", ("x",), "y", group_col="dataset"),
]}

def fetch_datasets():
    """One-time download of every dataset into datasets/."""
    for d in DATASETS.values():
        d.fetch()

