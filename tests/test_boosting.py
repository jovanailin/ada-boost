import numpy as np
import pytest
from sklearn.ensemble import AdaBoostClassifier as SklearnAdaBoost
from sklearn.tree import DecisionTreeClassifier

from adaboost import AdaBoostClassifier
from adaboost.boosting import MIN_ERROR

# Four points on a line. No single split separates the +1 at x = 3.
X_LINE = np.array([[1.0], [2.0], [3.0], [4.0]])
Y_LINE = np.array([-1, -1, 1, -1])


def test_first_round_by_hand():
    # Every split has weighted error 1/4 (one of four points is wrong), so
    # alpha = 0.5 * ln(0.75 / 0.25) = 0.5 * ln 3.
    # Wrong point:   1/4 * sqrt(3)      = 0.4330
    # Correct point: 1/4 / sqrt(3)      = 0.1443 (three of them, 0.4330 in total)
    # After normalising the wrong point holds exactly 1/2, the others 1/6 each.
    model = AdaBoostClassifier(n_estimators=1).fit(X_LINE, Y_LINE)
    assert model.estimator_errors_ == pytest.approx([0.25])
    assert model.alphas_ == pytest.approx([0.5 * np.log(3.0)])
    assert model.sample_weights_ == pytest.approx([1 / 6, 1 / 6, 1 / 2, 1 / 6])


def test_second_round_by_hand():
    # With weights [1/6, 1/6, 1/2, 1/6] the best stump splits at 2.5 and
    # predicts +1 on the right. Only x = 4 is wrong: error 1/6,
    # alpha = 0.5 * ln((5/6) / (1/6)) = 0.5 * ln 5.
    model = AdaBoostClassifier(n_estimators=2).fit(X_LINE, Y_LINE)
    assert model.estimators_[1].threshold_ == 2.5
    assert model.estimator_errors_ == pytest.approx([1 / 4, 1 / 6])
    assert model.alphas_ == pytest.approx([0.5 * np.log(3.0), 0.5 * np.log(5.0)])
    # F = [-a1 - a2, -a1 - a2, -a1 + a2, -a1 + a2]
    a1, a2 = model.alphas_
    assert model.decision_function(X_LINE) == pytest.approx(
        [-a1 - a2, -a1 - a2, a2 - a1, a2 - a1]
    )


def test_three_stumps_fit_what_one_stump_cannot():
    model = AdaBoostClassifier(n_estimators=3).fit(X_LINE, Y_LINE)
    assert model.train_errors_ == pytest.approx([0.25, 0.25, 0.0])
    assert np.array_equal(model.predict(X_LINE), Y_LINE)


def test_last_learner_has_error_one_half_on_the_new_weights(drug_split):
    X_train, _, y_train, _ = drug_split
    y_signed = np.where(y_train == 1, 1, -1)
    for rounds in (1, 2, 5, 20):
        model = AdaBoostClassifier(n_estimators=rounds).fit(X_train, y_train)
        wrong = model.estimators_[-1].predict(X_train) != y_signed
        assert model.sample_weights_.sum() == pytest.approx(1.0)
        assert model.sample_weights_[wrong].sum() == pytest.approx(0.5)


def test_perfect_learner_gets_a_finite_alpha_and_stops():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([-1, -1, 1, 1])
    model = AdaBoostClassifier(n_estimators=10).fit(X, y)
    assert len(model.estimators_) == 1
    assert np.isfinite(model.alphas_[0])
    assert model.alphas_[0] == pytest.approx(0.5 * np.log((1 - MIN_ERROR) / MIN_ERROR))
    assert np.all(np.isfinite(model.sample_weights_))
    assert model.score(X, y) == 1.0


def test_stops_when_a_learner_is_no_better_than_chance():
    # The features carry no information. Round 1 predicts the majority class
    # (error 1/4). After reweighting both classes hold weight 1/2, so the
    # second stump has error 1/2 and is thrown away.
    X = np.ones((4, 1))
    y = np.array([1, 1, 1, -1])
    model = AdaBoostClassifier(n_estimators=10).fit(X, y)
    assert len(model.estimators_) == 1
    assert np.array_equal(model.predict(X), [1, 1, 1, 1])


def test_first_learner_at_chance_raises():
    X = np.ones((4, 1))
    y = np.array([1, 1, -1, -1])
    with pytest.raises(ValueError, match="no better than chance"):
        AdaBoostClassifier().fit(X, y)


def test_needs_exactly_two_classes():
    X = np.arange(6.0).reshape(-1, 1)
    with pytest.raises(ValueError):
        AdaBoostClassifier().fit(X, np.zeros(6))
    with pytest.raises(ValueError):
        AdaBoostClassifier().fit(X, np.array([0, 1, 2, 0, 1, 2]))


def test_any_two_labels_work_and_come_back_unchanged(drug_split):
    X_train, X_test, y_train, _ = drug_split
    as_01 = AdaBoostClassifier(n_estimators=10).fit(X_train, y_train)
    names = np.where(y_train == 1, "drugY", "other")
    as_text = AdaBoostClassifier(n_estimators=10).fit(X_train, names)
    signed = AdaBoostClassifier(n_estimators=10).fit(X_train, 2 * y_train - 1)

    assert list(as_01.classes_) == [0, 1]
    assert list(as_text.classes_) == ["drugY", "other"]
    assert set(as_text.predict(X_test)) <= {"drugY", "other"}
    assert np.array_equal(as_01.predict(X_test) == 1, as_text.predict(X_test) == "drugY")
    assert np.array_equal(2 * as_01.predict(X_test) - 1, signed.predict(X_test))


def test_train_errors_match_staged_predictions(drug_split):
    X_train, _, y_train, _ = drug_split
    model = AdaBoostClassifier(n_estimators=30).fit(X_train, y_train)
    staged = model.staged_score(X_train, y_train)
    assert len(staged) == 30
    assert model.train_errors_ == pytest.approx([1 - s for s in staged])
    assert staged[-1] == model.score(X_train, y_train)


def test_training_error_stays_below_the_theoretical_bound(drug_split):
    # train error <= product over t of 2 * sqrt(err_t * (1 - err_t))
    X_train, _, y_train, _ = drug_split
    model = AdaBoostClassifier(n_estimators=40).fit(X_train, y_train)
    errors = np.array(model.estimator_errors_)
    bound = np.cumprod(2 * np.sqrt(errors * (1 - errors)))
    assert np.all(np.array(model.train_errors_) <= bound + 1e-12)
    assert np.all(errors < 0.5)


def test_gini_stumps_reproduce_sklearn_round_by_round(drug_split):
    X_train, X_test, y_train, _ = drug_split
    mine = AdaBoostClassifier(n_estimators=50, criterion="gini").fit(X_train, y_train)
    reference = SklearnAdaBoost(
        DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=0
    ).fit(X_train, y_train)

    assert len(mine.estimators_) == len(reference.estimators_) == 50
    # Sex_F and Sex_M are mirror images, so a split on one equals a split on
    # the other and the two libraries may name different columns. Compare what
    # the stumps predict, not which column they report.
    for stump, tree in zip(mine.estimators_, reference.estimators_):
        assert np.array_equal(stump.predict(X_train), 2 * tree.predict(X_train) - 1)
    # scikit-learn uses alpha = ln((1 - err) / err), twice the value used here.
    assert 2 * np.array(mine.alphas_) == pytest.approx(reference.estimator_weights_)
    assert mine.estimator_errors_ == pytest.approx(reference.estimator_errors_)
    for a, b in zip(mine.staged_predict(X_test), reference.staged_predict(X_test)):
        assert np.array_equal(a, b)


def test_error_stumps_are_as_accurate_as_sklearn(drug_split):
    X_train, X_test, y_train, y_test = drug_split
    mine = AdaBoostClassifier(n_estimators=50).fit(X_train, y_train)
    reference = SklearnAdaBoost(
        DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=0
    ).fit(X_train, y_train)
    assert mine.score(X_train, y_train) == 1.0
    assert abs(mine.score(X_test, y_test) - reference.score(X_test, y_test)) <= 0.05


def test_mixed_learners_are_reproducible_with_a_seed(drug_split):
    X_train, X_test, y_train, _ = drug_split
    a = AdaBoostClassifier(20, weak_learner="mixed", random_state=3).fit(X_train, y_train)
    b = AdaBoostClassifier(20, weak_learner="mixed", random_state=3).fit(X_train, y_train)
    assert [type(m).__name__ for m in a.estimators_] == [
        type(m).__name__ for m in b.estimators_
    ]
    assert len({type(m).__name__ for m in a.estimators_}) == 2
    assert a.alphas_ == b.alphas_
    assert np.array_equal(a.predict(X_test), b.predict(X_test))


def test_naive_bayes_learners_stop_before_the_limit(drug_split):
    X_train, _, y_train, _ = drug_split
    model = AdaBoostClassifier(200, weak_learner="naive_bayes").fit(X_train, y_train)
    assert 1 <= len(model.estimators_) < 200
    assert max(model.estimator_errors_) < 0.5


def test_invalid_arguments():
    with pytest.raises(ValueError):
        AdaBoostClassifier(n_estimators=0)
    with pytest.raises(ValueError):
        AdaBoostClassifier(weak_learner="tree")
