# AdaBoost from scratch

AdaBoost for two classes, written with NumPy only, together with the two weak learners it uses: a weighted decision
stump and a weighted Gaussian naive Bayes. scikit-learn is used only in the tests and in the notebook, as a reference
to compare against.

Read the full explanation in the blog post
[AdaBoost from scratch in Python with NumPy](https://jovanailin.github.io/posts/learn/06-adaboost/). For a
step-by-step run with outputs and charts, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## Results

Data: `data/drugY.csv`, 200 patients, features age, sex, blood pressure, cholesterol, Na, K, and a 0/1 target (45.5% of
rows are class 1).

- One 80/20 split (seed 42), 50 stumps: test accuracy 0.950, against 0.875 after the first round (a single stump).
- 30 random 80/20 splits: mean test accuracy 0.8583 for one stump, 0.9467 for AdaBoost with 50 stumps.
- With `criterion="gini"` the stumps match scikit-learn's `AdaBoostClassifier` with depth-1 trees: identical test
  predictions on all 30 splits.

## Usage

From the repo root, where the data file is:

```python
from adaboost import AdaBoostClassifier, load_drug_data, train_test_split

X, y, feature_names = load_drug_data("data/drugY.csv")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, seed=42)

model = AdaBoostClassifier(n_estimators=50).fit(X_train, y_train)
model.score(X_test, y_test)          # 0.95
model.alphas_                        # vote weight of each stump
```

`weak_learner` can be `"stump"` (default), `"naive_bayes"` or `"mixed"` (a random draw between the two in every round,
seeded with `random_state`).

## Run it

```bash
git clone https://github.com/jovanailin/ada-boost.git
cd ada-boost
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest
jupyter notebook notebooks/walkthrough.ipynb
```

## Layout

```
ada-boost/
├── data/drugY.csv
├── notebooks/walkthrough.ipynb
├── src/adaboost/        boosting loop, decision stump, naive Bayes, data loading
├── tests/
└── pyproject.toml
```
