"""Discrete AdaBoost for two classes."""

from __future__ import annotations

from typing import Iterator, Protocol

import numpy as np

from .naive_bayes import GaussianNaiveBayes
from .stump import DecisionStump

# An error of exactly 0 would give alpha = infinity. Errors are clipped here.
MIN_ERROR = 1e-10


class WeakLearner(Protocol):
    def fit(
        self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None
    ) -> "WeakLearner": ...

    def predict(self, X: np.ndarray) -> np.ndarray: ...


class AdaBoostClassifier:
    """AdaBoost (Freund and Schapire) with labels encoded as -1/+1.

    Start with equal sample weights w_i = 1/n. In every round t:

        1. fit a weak learner h_t on the weighted sample
        2. err_t   = sum of w_i over the samples with h_t(x_i) != y_i
        3. alpha_t = 0.5 * ln((1 - err_t) / err_t)
        4. w_i     = w_i * exp(-alpha_t * y_i * h_t(x_i)), then divide by the sum

    Step 4 multiplies the weight of a wrong sample by exp(alpha_t) and of a
    correct sample by exp(-alpha_t). After normalising, h_t has a weighted
    error of exactly 0.5 on the new weights, so the next learner has to find
    something different. The final classifier is

        F(x) = sum_t alpha_t * h_t(x),   prediction = sign(F(x))

    Edge cases:
        err_t >= 0.5  the learner is no better than chance (alpha_t <= 0).
                      It is discarded and boosting stops.
        err_t == 0    alpha_t would be infinite. The error is clipped to
                      MIN_ERROR, the learner is kept and boosting stops,
                      because the weights would not change any more.

    Parameters
    ----------
    n_estimators : maximum number of boosting rounds.
    weak_learner : "stump", "naive_bayes", or "mixed". "mixed" draws one of
        the two at random in every round.
    criterion : split criterion of the stump, "error" or "gini".
    random_state : seed for the draws of "mixed". Unused otherwise.

    Attributes after fit
    --------------------
    classes_ : the two original labels, sorted. classes_[0] is encoded as -1.
    estimators_ : the fitted weak learners.
    alphas_ : weight of each learner in the vote.
    estimator_errors_ : weighted error err_t of each learner.
    train_errors_ : training error of the ensemble after each round.
    """

    def __init__(
        self,
        n_estimators: int = 50,
        weak_learner: str = "stump",
        criterion: str = "error",
        random_state: int | None = None,
    ) -> None:
        if n_estimators < 1:
            raise ValueError("n_estimators must be at least 1")
        if weak_learner not in ("stump", "naive_bayes", "mixed"):
            raise ValueError("weak_learner must be 'stump', 'naive_bayes' or 'mixed'")
        self.n_estimators = n_estimators
        self.weak_learner = weak_learner
        self.criterion = criterion
        self.random_state = random_state

    def _new_learner(self, rng: np.random.Generator) -> WeakLearner:
        kind = self.weak_learner
        if kind == "mixed":
            kind = "stump" if rng.random() < 0.5 else "naive_bayes"
        if kind == "stump":
            return DecisionStump(criterion=self.criterion)
        return GaussianNaiveBayes()

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AdaBoostClassifier":
        """Run the boosting rounds on (X, y). y may hold any two labels."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("X must be 2-dimensional with one row per label")
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("this implementation needs exactly two classes")
        y_signed = np.where(y == self.classes_[1], 1, -1)

        rng = np.random.default_rng(self.random_state)
        n_samples = len(y)
        weights = np.full(n_samples, 1.0 / n_samples)
        score = np.zeros(n_samples)

        self.estimators_: list[WeakLearner] = []
        self.alphas_: list[float] = []
        self.estimator_errors_: list[float] = []
        self.train_errors_: list[float] = []

        for _ in range(self.n_estimators):
            learner = self._new_learner(rng).fit(X, y_signed, sample_weight=weights)
            predictions = learner.predict(X)
            error = float(weights[predictions != y_signed].sum())

            if error >= 0.5:
                if not self.estimators_:
                    raise ValueError(
                        "the first weak learner is no better than chance "
                        f"(weighted error {error:.3f})"
                    )
                break

            perfect = error <= MIN_ERROR
            error = max(error, MIN_ERROR)
            alpha = 0.5 * np.log((1.0 - error) / error)

            self.estimators_.append(learner)
            self.alphas_.append(float(alpha))
            self.estimator_errors_.append(error)
            score += alpha * predictions
            self.train_errors_.append(float(np.mean(_sign(score) != y_signed)))

            if perfect:
                break

            weights = weights * np.exp(-alpha * y_signed * predictions)
            weights = weights / weights.sum()

        self.sample_weights_ = weights
        return self

    def staged_decision_function(self, X: np.ndarray) -> Iterator[np.ndarray]:
        """Yield F(x) after 1, 2, ... learners."""
        X = np.asarray(X, dtype=float)
        score = np.zeros(len(X))
        for alpha, learner in zip(self.alphas_, self.estimators_):
            score = score + alpha * learner.predict(X)
            yield score

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """F(x) = sum_t alpha_t * h_t(x). Positive means classes_[1]."""
        score = np.zeros(len(np.asarray(X)))
        for score in self.staged_decision_function(X):
            pass
        return score

    def staged_predict(self, X: np.ndarray) -> Iterator[np.ndarray]:
        """Yield the predicted labels after 1, 2, ... learners."""
        for score in self.staged_decision_function(X):
            yield self._to_labels(score)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted labels in the original encoding of y."""
        return self._to_labels(self.decision_function(X))

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Accuracy on (X, y)."""
        return float(np.mean(self.predict(X) == np.asarray(y)))

    def staged_score(self, X: np.ndarray, y: np.ndarray) -> list[float]:
        """Accuracy on (X, y) after 1, 2, ... learners."""
        y = np.asarray(y)
        return [float(np.mean(p == y)) for p in self.staged_predict(X)]

    def _to_labels(self, score: np.ndarray) -> np.ndarray:
        return np.where(_sign(score) == 1, self.classes_[1], self.classes_[0])


def _sign(score: np.ndarray) -> np.ndarray:
    """+1 where score > 0, otherwise -1. A tie (score == 0) goes to -1."""
    return np.where(score > 0, 1, -1)
