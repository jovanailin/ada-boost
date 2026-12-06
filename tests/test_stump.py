import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from adaboost import DecisionStump


def test_finds_the_obvious_split():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([-1, -1, 1, 1])
    stump = DecisionStump().fit(X, y)
    assert stump.feature_ == 0
    assert stump.threshold_ == 2.5  # midpoint between 2 and 3
    assert (stump.left_value_, stump.right_value_) == (-1, 1)
    assert np.array_equal(stump.predict(X), y)


def test_leaf_values_can_be_reversed():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([1, 1, -1, -1])
    stump = DecisionStump().fit(X, y)
    assert (stump.left_value_, stump.right_value_) == (1, -1)


def test_picks_the_informative_feature():
    X = np.array([[5.0, 0.0], [5.0, 1.0], [7.0, 0.0], [7.0, 1.0]])
    y = np.array([-1, 1, -1, 1])
    stump = DecisionStump().fit(X, y)
    assert stump.feature_ == 1
    assert stump.threshold_ == 0.5


def test_sample_weights_move_the_split():
    # y = [-1, +1, -1, +1]: no split is perfect.
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([-1, 1, -1, 1])
    # Almost all weight on the last two points: split between 3 and 4.
    heavy_right = DecisionStump().fit(X, y, np.array([0.05, 0.05, 0.45, 0.45]))
    assert heavy_right.threshold_ == 3.5
    # Almost all weight on the first two points: split between 1 and 2.
    heavy_left = DecisionStump().fit(X, y, np.array([0.45, 0.45, 0.05, 0.05]))
    assert heavy_left.threshold_ == 1.5


def test_constant_features_give_the_weighted_majority_class():
    X = np.ones((4, 2))
    y = np.array([1, 1, 1, -1])
    assert np.array_equal(DecisionStump().fit(X, y).predict(X), [1, 1, 1, 1])
    # Enough weight on the single negative sample flips the majority.
    w = np.array([0.1, 0.1, 0.1, 0.7])
    assert np.array_equal(DecisionStump().fit(X, y, w).predict(X), [-1, -1, -1, -1])


def test_error_criterion_is_the_brute_force_minimum():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    y = np.where(X[:, 0] + 0.5 * X[:, 1] + rng.normal(scale=0.5, size=60) > 0, 1, -1)
    w = rng.random(60)
    w /= w.sum()

    best = np.inf
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        for threshold in (values[:-1] + values[1:]) / 2:
            for left, right in [(-1, 1), (1, -1), (1, 1), (-1, -1)]:
                pred = np.where(X[:, j] <= threshold, left, right)
                best = min(best, w[pred != y].sum())

    stump = DecisionStump(criterion="error").fit(X, y, w)
    assert w[stump.predict(X) != y].sum() == pytest.approx(best)


@pytest.mark.parametrize("seed", range(5))
def test_gini_criterion_matches_a_depth_one_sklearn_tree(seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(80, 4))
    y = np.where(X[:, 1] - X[:, 2] + rng.normal(scale=0.7, size=80) > 0, 1, -1)
    w = rng.random(80)
    w /= w.sum()

    stump = DecisionStump(criterion="gini").fit(X, y, w)
    tree = DecisionTreeClassifier(max_depth=1, random_state=0).fit(X, y, sample_weight=w)

    assert stump.feature_ == tree.tree_.feature[0]
    assert stump.threshold_ == pytest.approx(tree.tree_.threshold[0])
    assert np.array_equal(stump.predict(X), tree.predict(X))


def test_unknown_criterion_is_rejected():
    with pytest.raises(ValueError):
        DecisionStump(criterion="entropy")
