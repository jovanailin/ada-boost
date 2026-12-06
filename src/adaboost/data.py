"""Loading the drug dataset and splitting it. Not part of the algorithm."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_drug_data(
    path: str | Path, target: str = "Drug"
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read the CSV and return (X, y, feature_names).

    Text columns are one-hot encoded, numeric columns are kept as they are.
    y is returned exactly as stored in the file (0/1 for drugY.csv).
    """
    data = pd.read_csv(path)
    features = pd.get_dummies(data.drop(columns=target), dtype=float)
    return (
        features.to_numpy(dtype=float),
        data[target].to_numpy(),
        list(features.columns),
    )


def train_test_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle the rows with a seeded generator and cut off the last part as test."""
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples = len(y)
    n_test = int(round(test_size * n_samples))
    if not 0 < n_test < n_samples:
        raise ValueError("test_size leaves an empty train or test set")
    order = np.random.default_rng(seed).permutation(n_samples)
    train, test = order[:-n_test], order[-n_test:]
    return X[train], X[test], y[train], y[test]
