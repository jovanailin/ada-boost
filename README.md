# AdaBoost from scratch

AdaBoost for two classes, written with NumPy only, together with the two weak learners it uses: a weighted decision
stump and a weighted Gaussian naive Bayes. scikit-learn is used only in the tests and in the notebook, as a reference
to compare against.

I wrote the first version of this as a single notebook while learning the algorithm. This version is the same idea,
refactored into a small tested package, with the mistakes of the first version fixed (listed below).

## What the algorithm is

A weak learner is a model that is only a little better than guessing. AdaBoost trains many of them in sequence. Every
training sample carries a weight. After each round the samples the last learner got wrong become heavier, so the next
learner has to deal with them. At the end the learners vote, and the more accurate ones get a larger vote.

## The maths

Labels are encoded as -1 and +1. Start with `w_i = 1/n`. In round `t`:

```
1. fit a weak learner h_t on the weighted sample
2. err_t   = sum of w_i over the samples with h_t(x_i) != y_i
3. alpha_t = 0.5 * ln((1 - err_t) / err_t)
4. w_i     = w_i * exp(-alpha_t * y_i * h_t(x_i)),  then divide all w_i by their sum
```

Final classifier: `F(x) = sum_t alpha_t * h_t(x)`, prediction `sign(F(x))`.

Step 4 multiplies a wrong sample by `exp(alpha_t)` and a correct one by `exp(-alpha_t)`. After normalising, the
samples `h_t` got wrong hold exactly half of the total weight, so on the new weights `h_t` is no better than a coin.

Two edge cases of step 3:

- `err_t = 0` gives `alpha_t = infinity`. I clip the error to `1e-10`, keep the learner and stop.
- `err_t >= 0.5` gives `alpha_t <= 0`. The learner is no better than chance. I discard it and stop.

The decision stump is `h(x) = left_value if x[feature] <= threshold else right_value`. It tries every midpoint between
two neighbouring distinct values of every feature and keeps the split with the lowest weighted error.

## How the code is organised

| File | What it does |
| --- | --- |
| `src/adaboost/boosting.py` | `AdaBoostClassifier`: the boosting loop, label encoding, edge cases, staged predictions |
| `src/adaboost/stump.py` | `DecisionStump`: one weighted split, criterion `"error"` (default) or `"gini"` |
| `src/adaboost/naive_bayes.py` | `GaussianNaiveBayes`: weighted priors, means and variances |
| `src/adaboost/data.py` | `load_drug_data` (one-hot encoding) and a seeded `train_test_split` |

```python
from adaboost import AdaBoostClassifier, load_drug_data, train_test_split

X, y, feature_names = load_drug_data("data/drugY.csv")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)

model = AdaBoostClassifier(n_estimators=50).fit(X_train, y_train)
model.score(X_test, y_test)          # 0.95
model.alphas_                        # vote weight of each stump
model.estimator_errors_              # weighted error of each stump
model.train_errors_                  # training error of the ensemble after each round
```

`weak_learner` can be `"stump"`, `"naive_bayes"` or `"mixed"`. `"mixed"` is the idea from my first version: in every
round, draw at random whether the weak learner is a stump or a naive Bayes model. The draw is seeded with `random_state`.

## Results

Data: `data/drugY.csv`, 200 patients, features age, sex, blood pressure, cholesterol, Na, K, and a 0/1 target
(45.5% of rows are class 1).

One 80/20 split (seed 42, 160 train rows, 40 test rows), 50 stumps:

| | Value |
| --- | --- |
| First stump | `K <= 0.0470`, weighted error 0.1125, alpha 1.0327 |
| Weight on the wrong samples after the first update | 0.5000 |
| Train accuracy, 50 rounds | 1.0000 (training error is 0 from round 16 on) |
| Test accuracy after 1, 10 and 50 rounds | 0.875, 0.925, 0.950 |
| Features chosen in 50 rounds | K 28 times, Na 17, Sex_F 3, BP_NORMAL 1, Age 1 |

Comparison with `sklearn.ensemble.AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=50)`:

- With `criterion="gini"` my implementation reproduces scikit-learn exactly: identical test predictions in 50 of 50
  rounds, weighted errors equal to about 3e-16, and `2 * alpha` equal to scikit-learn's estimator weights to about 1e-15.
- With the default `criterion="error"` the stumps differ, and the test accuracy on this split is the same, 0.950.

A test set of 40 rows is noisy (one row is 2.5 points), so I repeated everything on 30 random 80/20 splits:

| Model | Mean test accuracy | Std | Min | Max |
| --- | --- | --- | --- | --- |
| One stump | 0.8583 | 0.0432 | 0.775 | 0.950 |
| AdaBoost, 10 stumps | 0.9433 | 0.0300 | 0.875 | 1.000 |
| AdaBoost, 50 stumps | 0.9467 | 0.0269 | 0.900 | 1.000 |
| AdaBoost, 50 gini stumps | 0.9492 | 0.0282 | 0.900 | 1.000 |
| scikit-learn, 50 stumps | 0.9492 | 0.0282 | 0.900 | 1.000 |
| AdaBoost, naive Bayes | 0.9525 | 0.0396 | 0.850 | 1.000 |
| AdaBoost, 50 mixed | 0.9633 | 0.0370 | 0.850 | 1.000 |

The gini version and scikit-learn give identical test predictions on all 30 splits. The differences between the
boosted models are smaller than one standard deviation, so I would not rank them on this data.

Two more things the notebook shows:

- In this file the target is 1 exactly when `Na / K` is above about 15 (smallest ratio in class 1 is 15.015, largest
  in class 0 is 14.642). The border is a diagonal line, which one axis-parallel stump cannot follow. Boosting builds a
  staircase along it. If I add `Na / K` as a feature, one stump has error 0 on the training set, boosting stops after
  1 of 50 rounds with alpha 11.513, and test accuracy is 1.000.
- With naive Bayes as the only weak learner, boosting stops after 19 of 50 rounds because the next model has a
  weighted error of 0.5 or more.

## What changed from the first version

| First version | Problem | Now |
| --- | --- | --- |
| Weak learners were scikit-learn's `DecisionTreeClassifier(max_depth=1)` and `GaussianNB` | Only the outer loop was from scratch. The part that uses the sample weights was hidden in the library | `DecisionStump` and `GaussianNaiveBayes` are written with NumPy and take sample weights |
| `alpha = 0.5 * ln((1 - err) / err)`, but weights updated with `w *= exp(alpha * wrong)` | Two formulations mixed. That update needs `alpha = ln((1 - err) / err)`. With the 0.5 the wrong samples are raised by `exp(alpha)` instead of `exp(2 * alpha)` relative to the correct ones, so they end up with less than half of the weight and the next learner is pushed less than AdaBoost prescribes | `w *= exp(-alpha * y * h)`, and a test checks that the wrong samples hold exactly 0.5 of the weight after every update |
| No handling of `err = 0` | Division by zero, `alpha = inf`, and all weights become `nan` | Error clipped to `1e-10`, learner kept, boosting stops |
| No handling of `err >= 0.5` | A learner worse than chance gets a negative vote and the loop continues. Naive Bayes reaches this on this data | Learner discarded, boosting stops. If it is the first learner, `fit` raises an error |
| `random.choice` between the two learners with no seed | The same notebook gave a different model on every run. Rerunning the old code with 200 different seeds gave test accuracy between 0.90 and 1.00, so the printed 0.925 was one draw | `random_state` seeds the draw. The default is stumps only, which is deterministic |
| `np.sign` of the vote | Returns 0 on a tie, which is not a class | A tie goes to the first class, as documented |
| Labels had to be 0/1 and the column name `Drug` was written into the code (`data['Drug'] * 2 - 1`) | Works for this file only | `fit` accepts any two labels and returns predictions in the same labels. The target column is an argument of `load_drug_data` |
| Weights silently turned from a NumPy array into a pandas Series after the first update | It ran only because the row labels of `y` and of the weights happened to line up | Everything inside the package is a NumPy array |
| One test split of 40 rows, no baseline, no reference | A single number with no way to judge it | Single stump as baseline, scikit-learn as reference, 30 repeated splits |
| A `GridSearchCV` cell tuned the depth of a single decision tree | Not connected to the boosting model and its result was not used | Removed |
| README promised charts, the notebook had none, and the clone URL was a placeholder | | The notebook has seven charts and the instructions below are real |

## How to run

```bash
git clone https://github.com/jovanailin/ada-boost.git
cd ada-boost
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                  # 32 tests
jupyter notebook notebooks/walkthrough.ipynb
```

## Layout

```
ada-boost/
├── data/
│   └── drugY.csv
├── notebooks/
│   └── walkthrough.ipynb       step by step, with charts and the scikit-learn comparison
├── src/adaboost/
│   ├── __init__.py
│   ├── boosting.py
│   ├── stump.py
│   ├── naive_bayes.py
│   └── data.py
├── tests/
│   ├── conftest.py
│   ├── test_boosting.py
│   ├── test_stump.py
│   └── test_naive_bayes.py
├── pyproject.toml
└── README.md
```
