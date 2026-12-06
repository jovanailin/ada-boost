"""Gaussian naive Bayes that accepts sample weights."""

from __future__ import annotations

import numpy as np


class GaussianNaiveBayes:
    """Weighted Gaussian naive Bayes for labels -1/+1.

    For each class c and feature j, with weights w:

        prior_c  = sum of w_i in class c / sum of all w_i
        mean_cj  = weighted mean of x_ij in class c
        var_cj   = weighted variance of x_ij in class c + smoothing

    The prediction is the class with the larger log posterior

        log prior_c - 0.5 * sum_j [ log(2 pi var_cj) + (x_j - mean_cj)^2 / var_cj ]

    The smoothing term is var_smoothing times the largest feature variance.
    Without it a feature that is constant inside a class (a 0/1 dummy column,
    for example) has zero variance and the density divides by zero.
    """

    classes_ = np.array([-1, 1])

    def __init__(self, var_smoothing: float = 1e-9) -> None:
        self.var_smoothing = var_smoothing

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> "GaussianNaiveBayes":
        """Estimate priors, means and variances. Both classes must be present."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        if sample_weight is None:
            w = np.full(n_samples, 1.0 / n_samples)
        else:
            w = np.asarray(sample_weight, dtype=float)
            w = w / w.sum()

        epsilon = self.var_smoothing * X.var(axis=0).max()
        self.log_prior_ = np.zeros(2)
        self.mean_ = np.zeros((2, n_features))
        self.var_ = np.zeros((2, n_features))
        for k, label in enumerate(self.classes_):
            in_class = y == label
            w_c = w[in_class]
            if w_c.sum() <= 0:
                raise ValueError("both classes need positive total weight")
            x_c = X[in_class]
            self.log_prior_[k] = np.log(w_c.sum())
            self.mean_[k] = np.average(x_c, axis=0, weights=w_c)
            self.var_[k] = (
                np.average((x_c - self.mean_[k]) ** 2, axis=0, weights=w_c) + epsilon
            )
        return self

    def joint_log_likelihood(self, X: np.ndarray) -> np.ndarray:
        """Log prior plus log density, shape (n_samples, 2)."""
        X = np.asarray(X, dtype=float)
        columns = []
        for k in range(2):
            log_density = -0.5 * np.sum(
                np.log(2.0 * np.pi * self.var_[k])
                + (X - self.mean_[k]) ** 2 / self.var_[k],
                axis=1,
            )
            columns.append(self.log_prior_[k] + log_density)
        return np.column_stack(columns)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return -1 or +1 for every row of X."""
        scores = self.joint_log_likelihood(X)
        return np.where(scores[:, 1] > scores[:, 0], 1, -1)
