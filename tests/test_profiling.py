import numpy as np
import pandas as pd
import pytest

from backend.app.ml.profiling import guess_target_from_prompt, infer_task, profile_dataset, resolve_target


def test_drops_ids_constants_and_keeps_target_out_of_features(churn_df):
    p = profile_dataset(churn_df, "Churn")
    assert p.task_type == "classification"
    assert "customer_id" in p.dropped and "constant" in p.dropped
    assert "Churn" not in p.features
    assert set(p.numeric) == {"age", "monthly_charge"}
    assert p.categorical_low == ["plan"]
    assert p.missing_pct["age"] > 0


@pytest.mark.parametrize("values,expected", [
    (["yes", "no"] * 50, "classification"),
    ([0, 1] * 50, "classification"),
    (list(np.linspace(0, 1, 100)), "regression"),
    (list(range(100)), "regression"),
])
def test_infer_task(values, expected):
    assert infer_task(pd.Series(values)) == expected


def test_resolve_target_is_case_and_punctuation_insensitive(churn_df):
    assert resolve_target(churn_df, "churn") == "Churn"
    assert resolve_target(churn_df, "Monthly Charge") == "monthly_charge"
    assert resolve_target(churn_df, "does_not_exist") is None


def test_guess_target_prefers_longest_mention(churn_df):
    assert guess_target_from_prompt(churn_df, "predict monthly charge for each user") == "monthly_charge"


def test_unknown_target_raises(churn_df):
    with pytest.raises(ValueError):
        profile_dataset(churn_df, "nope")


def test_detects_post_outcome_column_as_target_leakage():
    """Mirrors examples/predictive_maintenance.csv: failure_type is only known after a failure."""
    rng = np.random.default_rng(0)
    n = 1000
    torque = rng.normal(40, 10, n)
    failure = (torque + rng.normal(0, 8, n) > 55).astype(int)
    df = pd.DataFrame({
        "torque": torque,
        "temp": rng.normal(300, 2, n),
        "failure_type": np.where(failure == 1, rng.choice(["Overstrain", "Heat"], n), "No Failure"),
        "reading_time": pd.date_range("2024-01-01", periods=n, freq="h").astype(str),
        "machine_failure": failure,
    })
    p = profile_dataset(df, "machine_failure")
    assert "failure_type" in p.dropped and "leakage" in p.dropped["failure_type"]
    assert p.datetime == ["reading_time"]  # dates become calendar features, not dropped
    assert "torque" in p.numeric  # strong but honest feature is kept


def test_imbalance_warning():
    df = pd.DataFrame({"x": range(200), "y": ["a"] * 190 + ["b"] * 10, "z": np.random.default_rng(0).normal(size=200)})
    p = profile_dataset(df, "y")
    assert any("Imbalanced" in w for w in p.warnings)
