import numpy as np
import pandas as pd
import pytest

from backend.app.ml import engine
from backend.app.ml.profiling import profile_dataset
from backend.app.ml.registry import resolve_metric


def _run(df, target, metric=None, trials=4):
    p = profile_dataset(df, target)
    return p, engine.run_supervised(df, p, metric, n_trials=trials, tune_top_k=1, time_budget_s=120)


def test_classification_end_to_end_and_predict_returns_original_labels(churn_df):
    p, run = _run(churn_df, "Churn", "roc_auc")
    assert run.tuning["metric"] == "roc_auc"
    ok = [r for r in run.leaderboard if r["status"] == "ok"]
    assert len(ok) >= 6
    assert [r["cv_mean"] for r in ok] == sorted((r["cv_mean"] for r in ok), reverse=True)
    # beats the majority-class baseline on rows it never saw
    assert run.holdout["baseline"]["model"] > run.holdout["baseline"]["dummy"]
    assert run.holdout["confusion_matrix"]["labels"] == ["No", "Yes"]
    # permutation importance is reported on original columns, not one-hot fragments
    assert {f["feature"] for f in run.importance} == set(p.features)

    out = engine.predict(run.bundle, [
        {"age": 25, "plan": "basic", "monthly_charge": 90},
        {"age": None, "plan": "never-seen-plan"},  # missing value + unknown category
    ])
    assert set(out["predictions"]) <= {"Yes", "No"}
    assert abs(sum(out["probabilities"][0].values()) - 1) < 1e-6
    # a column absent from every row is imputed and reported back to the caller
    out = engine.predict(run.bundle, [{"age": 40, "plan": "pro"}])
    assert out["missing_features"] == ["monthly_charge"]


def test_regression_ranks_error_metrics_ascending(regression_df):
    _, run = _run(regression_df, "price", "rmse")
    ok = [r for r in run.leaderboard if r["status"] == "ok"]
    scores = [r["cv_mean"] for r in ok]
    assert scores == sorted(scores), "lower RMSE must rank first"
    assert run.holdout["r2"] > 0.8
    preds = engine.predict(run.bundle, regression_df.drop(columns="price").head(3).to_dict("records"))["predictions"]
    assert all(isinstance(v, float) for v in preds)


def test_no_target_leakage_from_high_cardinality_noise():
    """A random 300-level category with a random target must not look predictive.

    Naive (non cross-fitted) target encoding fitted before the split scores ~1.0 here.
    """
    rng = np.random.default_rng(7)
    n = 600
    df = pd.DataFrame({
        "noise_cat": [f"k{i}" for i in rng.integers(0, 300, n)],
        "noise_num": rng.normal(size=n),
        "label": rng.choice(["a", "b"], n),
    })
    _, run = _run(df, "label", "accuracy", trials=2)
    assert run.holdout["accuracy"] < 0.62
    assert max(r["cv_mean"] for r in run.leaderboard if r["status"] == "ok") < 0.62


def test_metric_resolution_falls_back_per_task():
    assert resolve_metric("rmse", "classification").name == "f1"
    assert resolve_metric("accuracy", "regression").name == "r2"
    assert resolve_metric(None, "regression").name == "r2"
    assert resolve_metric("roc_auc", "classification").scorer == "roc_auc_ovr_weighted"


def test_tuning_critic_never_reports_a_worse_score(churn_df):
    _, run = _run(churn_df, "Churn", "f1")
    t = run.tuning
    assert t["cv_score"] >= t["baseline_cv_score"] - 1e-12
    if not t["improved"]:
        assert t["best_parameters"] == {}


def test_multiclass_with_rare_class_is_handled():
    rng = np.random.default_rng(3)
    n = 300
    x = rng.normal(size=(n, 2))
    s = x[:, 0] + 0.15 * rng.normal(size=n)  # noisy, so `a` is strong but not a perfect proxy
    y = np.where(s > 0.5, "hi", np.where(s < -0.5, "lo", "mid")).astype(object)
    y[0] = "singleton"  # one-off class is dropped instead of breaking stratification
    df = pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "y": y})
    _, run = _run(df, "y", "f1", trials=2)
    assert set(run.bundle["classes"]) == {"hi", "lo", "mid"}
    assert run.holdout["f1"] > 0.75


def test_clustering_picks_k_and_predicts():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [6, 6], [0, 8]])
    X = np.vstack([c + rng.normal(scale=0.6, size=(100, 2)) for c in centers])
    df = pd.DataFrame(X, columns=["u", "v"])
    p = profile_dataset(df, None)
    run = engine.run_clustering(df, p, k_range=range(2, 6))
    assert run.tuning["best_parameters"]["k"] == 3
    assert len(engine.predict(run.bundle, df.head(5).to_dict("records"))["predictions"]) == 5


def test_cancellation_stops_model_search(churn_df):
    p = profile_dataset(churn_df, "Churn")
    with pytest.raises(engine.Cancelled):
        engine.run_supervised(churn_df, p, should_cancel=lambda: True)
