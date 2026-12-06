from pathlib import Path

import pytest

from adaboost import load_drug_data, train_test_split

DATA = Path(__file__).resolve().parents[1] / "data" / "drugY.csv"


@pytest.fixture(scope="session")
def drug_split():
    X, y, _ = load_drug_data(DATA)
    return train_test_split(X, y, test_size=0.2, seed=42)
