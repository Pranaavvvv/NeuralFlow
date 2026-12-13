import numpy as np
import pandas as pd
import pytest

from backend.app.ml import engine
from backend.app.ml.features import DateFeatures, UnsafeExpression, evaluate_expression, parse_expression
from backend.app.ml.profiling import profile_dataset

COLS = ["tenure", "charges", "Contract", "Total Charges"]


@pytest.mark.parametrize("expr", [
    "__import__('os').system('x')",
    "charges.__class__",
    "charges[0]",
    "(lambda: 1)()",
    "[c for c in charges]",
    "open('x')",
    "churn / 2",                       # the target is not an allowed column
    "1 + 2",                           # must use a column
    "charges if tenure else 1",
    "0 < tenure < 5",                  # chained comparisons are ambiguous on Series
    "col('missing')",
])
def test_unsafe_or_invalid_expressions_are_rejected(expr):
    with pytest.raises(UnsafeExpression):
        parse_expression(expr, COLS)


def test_expressions_evaluate_like_pandas():
    df = pd.DataFrame({"tenure": [0, 1, 4], "charges": [10.0, 20.0, None], "Contract": ["M", "Y", "M"],
                       "Total Charges": ["5", "x", "7"]})
    np.testing.assert_allclose(evaluate_expression("charges / (tenure + 1)", df), [10, 10, np.nan])
    np.testing.assert_allclose(evaluate_expression("Contract == 'M'", df), [1, 0, 1])
    np.testing.assert_allclose(evaluate_expression("where(tenure > 0, log1p(tenure), -1)", df), [-1, np.log(2), np.log(5)])
    np.testing.assert_allclose(evaluate_expression("col('Total Charges') * 2", df), [10, np.nan, 14])
    assert evaluate_expression("charges / tenure", df).isna()[0]  # inf becomes NaN, never crashes a model


def test_date_features_are_stable_between_fit_and_predict():
    train = pd.DataFrame({"when": ["2024-01-01 10:00", "2024-03-15 18:30", "2024-06-01 00:00"]})
    t = DateFeatures().fit(train)
    out = t.transform(pd.DataFrame({"when": ["2024-01-02 09:00", "garbage"]}))
    names = list(t.get_feature_names_out())
    assert "when__hour" in names and out.shape == (2, len(names))
    assert out[0, names.index("when__elapsed_days")] == pytest.approx(23 / 24)
    assert np.isnan(out[1]).all()


def _dates_and_text_df(n=300):
    rng = np.random.default_rng(3)
    good = ["great service and fast delivery, very happy", "love the product works perfectly every day",
            "excellent support team solved it quickly"]
    bad = ["terrible experience, the item broke after a week", "awful support never answered my emails at all",
           "slow delivery and the box arrived damaged badly"]
    label = rng.integers(0, 2, n)
    review = [f"{rng.choice(good if y else bad)} order {i}" for i, y in enumerate(label)]
    dates = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    return pd.DataFrame({"review": review, "signup": dates.strftime("%Y-%m-%d"),
                         "spend": rng.normal(50, 10, n), "happy": np.where(label, "yes", "no")})


def test_dates_and_free_text_become_features():
    df = _dates_and_text_df()
    prof = profile_dataset(df, "happy")
    assert prof.datetime == ["signup"] and prof.text == ["review"]
    run = engine.run_supervised(df, prof, "accuracy", n_trials=2, tune_top_k=1, ensembles=False)
    assert run.holdout["accuracy"] > 0.9  # only the review text carries the signal
    assert {f["feature"] for f in run.importance[:1]} == {"review"}
