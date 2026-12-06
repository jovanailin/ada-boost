import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from adaboost import GaussianNaiveBayes


def test_hand_checked_means_variances_and_priors():
    X = np.array([[0.0], [2.0], [10.0], [14.0]])
    y = np.array([-1, -1, 1, 1])
    model = GaussianNaiveBayes(var_smoothing=0.0).fit(X, y)
    assert model.mean_.ravel() == pytest.approx([1.0, 12.0])
    assert model.var_.ravel() == pytest.approx([1.0, 4.0])
    assert np.exp(model.log_prior_) == pytest.approx([0.5, 0.5])
    assert np.array_equal(model.predict(np.array([[1.5], [11.0]])), [-1, 1])


def test_weights_shift_the_mean():
    X = np.array([[0.0], [2.0], [10.0], [14.0]])
    y = np.array([-1, -1, 1, 1])
    w = np.array([0.1, 0.3, 0.3, 0.3])
    model = GaussianNaiveBayes().fit(X, y, w)
    assert model.mean_[0, 0] == pytest.approx(1.5)  # (0.1*0 + 0.3*2) / 0.4
    assert np.exp(model.log_prior_) == pytest.approx([0.4, 0.6])


def test_matches_sklearn_with_sample_weights(drug_split):
    X_train, X_test, y_train, _ = drug_split
    y_signed = np.where(y_train == 1, 1, -1)
    w = np.random.default_rng(1).random(len(y_signed))

    mine = GaussianNaiveBayes().fit(X_train, y_signed, w)
    reference = GaussianNB().fit(X_train, y_signed, sample_weight=w)

    assert mine.joint_log_likelihood(X_test) == pytest.approx(
        reference.predict_joint_log_proba(X_test)
    )
    assert np.array_equal(mine.predict(X_test), reference.predict(X_test))


def test_zero_variance_feature_does_not_break_prediction():
    X = np.array([[0.0, 1.0], [0.0, 2.0], [1.0, 8.0], [1.0, 9.0]])
    y = np.array([-1, -1, 1, 1])
    model = GaussianNaiveBayes().fit(X, y)
    assert np.all(np.isfinite(model.joint_log_likelihood(X)))
    assert np.array_equal(model.predict(X), y)
