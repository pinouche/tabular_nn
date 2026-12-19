"""Context-only preprocessing and reproducible real-data smoke tests."""
from pathlib import Path

import numpy as np
import torch


def standardize(values, c):
    context = values[:c]
    valid = np.isfinite(context)
    count = valid.sum(axis=0).clip(min=1)
    mean = np.where(valid, context, 0).sum(axis=0) / count
    std = np.sqrt(np.where(valid, (context - mean)**2, 0).sum(axis=0) / count)
    scale = std + 1e-6
    return ((values - mean) / scale).astype(np.float32), mean, scale


def prepare(table):
    c = int(table["context"])
    x, _, _ = standardize(table["x"], c)
    y = table["y"]
    if str(table["task"]) == "regressor":
        y, _, _ = standardize(y, c)
    return torch.from_numpy(x), torch.tensor(y)


def real_tables():
    from sklearn import datasets
    from sklearn.model_selection import train_test_split

    path = Path("data/real")
    path.mkdir(parents=True, exist_ok=True)
    for name in ("iris", "wine", "breast_cancer", "diabetes"):
        regression = name == "diabetes"
        x, y = getattr(datasets, f"load_{name}")(return_X_y=True)
        a, b = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42,
                                stratify=None if regression else y)
        order = np.r_[a, b]
        np.savez_compressed(path / name, x=x[order].astype(np.float32), y=y[order],
                            context=len(a), indices=order, task="regressor" if regression else "classifier")


if __name__ == "__main__":
    real_tables()
