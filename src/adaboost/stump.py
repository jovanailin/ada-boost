"""A weighted decision stump: a decision tree with a single split."""

from __future__ import annotations

import numpy as np


class DecisionStump:
    """One split on one feature, trained on weighted samples with labels -1/+1.

    The rule is

        h(x) = left_value   if x[feature] <= threshold
               right_value  otherwise

    Candidate thresholds are the midpoints between consecutive distinct values
    of each feature. With weights w that sum to 1, the two criteria are:

    criterion="error" (the classic AdaBoost stump)
        weighted error = sum of w_i over the samples with h(x_i) != y_i
        The split and the two leaf values are chosen to minimise it.

    criterion="gini" (what a depth-1 scikit-learn tree does)
        impurity = W_left * gini(left) + W_right * gini(right)
        gini(node) = 1 - p_plus^2 - p_minus^2
        where p_plus and p_minus are the weighted class shares in the node.
        Each leaf then predicts its weighted majority class, so both leaves
        can end up with the same label.

    Ties between splits are resolved by taking the first feature and the
    lowest threshold. If no feature has two distinct values, the stump
    predicts the weighted majority class everywhere.
    """

    def __init__(self, criterion: str = "error") -> None:
        if criterion not in ("error", "gini"):
            raise ValueError("criterion must be 'error' or 'gini'")
        self.criterion = criterion

    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> "DecisionStump":
        """Find the best split. y must contain only -1 and +1."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n_samples, n_features = X.shape
        if sample_weight is None:
            w = np.full(n_samples, 1.0 / n_samples)
        else:
            w = np.asarray(sample_weight, dtype=float)
            w = w / w.sum()

        w_plus = np.where(y == 1, w, 0.0)
        w_minus = np.where(y == -1, w, 0.0)
        total_plus, total_minus = w_plus.sum(), w_minus.sum()

        # Fallback: no split at all, predict the weighted majority class.
        majority = 1 if total_plus >= total_minus else -1
        self.feature_: int = 0
        self.threshold_: float = np.inf
        self.left_value_: int = majority
        self.right_value_: int = majority
        best_score = np.inf

        for j in range(n_features):
            order = np.argsort(X[:, j], kind="stable")
            x_sorted = X[order, j]
            # A split is only possible between two different values.
            split_here = np.flatnonzero(x_sorted[1:] > x_sorted[:-1])
            if split_here.size == 0:
                continue

            # Weight of each class on the left side of every candidate split.
            left_plus = np.cumsum(w_plus[order])[split_here]
            left_minus = np.cumsum(w_minus[order])[split_here]
            right_plus = total_plus - left_plus
            right_minus = total_minus - left_minus

            if self.criterion == "error":
                # Each leaf predicts its majority class and so misclassifies
                # the weight of its minority class.
                score = np.minimum(left_plus, left_minus) + np.minimum(
                    right_plus, right_minus
                )
            else:
                score = _gini(left_plus, left_minus) + _gini(right_plus, right_minus)

            k = int(np.argmin(score))
            if score[k] < best_score - 1e-12:
                best_score = float(score[k])
                i = split_here[k]
                self.feature_ = j
                self.threshold_ = float((x_sorted[i] + x_sorted[i + 1]) / 2.0)
                self.left_value_ = 1 if left_plus[k] >= left_minus[k] else -1
                self.right_value_ = 1 if right_plus[k] >= right_minus[k] else -1
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return -1 or +1 for every row of X."""
        X = np.asarray(X, dtype=float)
        go_left = X[:, self.feature_] <= self.threshold_
        return np.where(go_left, self.left_value_, self.right_value_)


def _gini(w_plus: np.ndarray, w_minus: np.ndarray) -> np.ndarray:
    """Node weight times Gini impurity: W * (1 - p_plus^2 - p_minus^2)."""
    total = w_plus + w_minus
    safe_total = np.where(total > 0, total, 1.0)
    return total - (w_plus**2 + w_minus**2) / safe_total
