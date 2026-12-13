import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

# Configure the app *before* it is imported: isolated data dir, no LLM, no Redis, tiny budgets.
_TMP = tempfile.mkdtemp(prefix="neuralflow-tests-")
os.environ.update({
    "DATA_ROOT": _TMP,
    "DB_PATH": os.path.join(_TMP, "test.db"),
    "REDIS_URL": "redis://127.0.0.1:1/0",
    "OPENROUTER_API_KEY": "",
    "OPTUNA_TRIALS": "4",
    "TUNE_TOP_K": "1",
    "TIME_BUDGET_S": "120",
})
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def churn_df() -> pd.DataFrame:
    """Binary target that depends on a numeric, a categorical (with NaNs) and an interaction."""
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({
        "customer_id": [f"C{i:05d}" for i in range(n)],
        "age": rng.integers(18, 80, n).astype(float),
        "plan": rng.choice(["basic", "plus", "pro", None], n, p=[0.4, 0.3, 0.2, 0.1]),
        "monthly_charge": rng.normal(60, 20, n).round(2),
        "constant": 1,
    })
    df.loc[rng.choice(n, 30, replace=False), "age"] = np.nan
    logit = -0.05 * (df["age"].fillna(45) - 45) + np.where(df["plan"] == "basic", 1.5, -0.5) \
        + 0.02 * (df["monthly_charge"] - 60)
    df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return df


@pytest.fixture
def regression_df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 300
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    city = rng.choice(["a", "b", "c"], n)
    y = 3 * x1 - 2 * x2 + np.where(city == "a", 2.0, 0.0) + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "city": city, "price": y})
