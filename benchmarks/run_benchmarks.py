"""Reproducible benchmark of the AutoML engine.

    python -m benchmarks.run_benchmarks            # writes benchmarks/RESULTS.md

Every score is on a holdout split that model selection and tuning never saw, next to two
reference points: a majority/mean dummy model and an untuned RandomForest on the same split.
The full pipeline runs as in production: feature-engineering agent (heuristic proposer, no LLM),
model search, Optuna, ensembles, and threshold tuning for binary targets.
"""
from __future__ import annotations

import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import get_scorer
from sklearn.pipeline import Pipeline

from backend.app.ml import engine
from backend.app.ml.feature_agent import run_feature_agent
from backend.app.ml.profiling import profile_dataset
from backend.app.ml.registry import resolve_metric

warnings.filterwarnings("ignore")
ROOT = pathlib.Path(__file__).resolve().parent.parent


def _sk(loader, target="target", **kw):
    return lambda: loader(as_frame=True, **kw).frame.rename(columns={"target": target})


CASES = [
    # name, frame factory, target, metric
    ("breast_cancer", _sk(datasets.load_breast_cancer), "target", "roc_auc"),
    ("wine (3-class)", _sk(datasets.load_wine), "target", "f1"),
    ("digits (10-class, 64 px)", _sk(datasets.load_digits), "target", "accuracy"),
    ("diabetes (regression)", _sk(datasets.load_diabetes), "target", "rmse"),
    ("telco churn sample", lambda: pd.read_csv(ROOT / "examples/telco_churn_sample.csv"), "churn", "f1"),
    ("predictive maintenance", lambda: pd.read_csv(ROOT / "examples/predictive_maintenance.csv"), "Machine_Failure", "roc_auc"),
]


def untuned_rf(df, profile, metric):
    data = engine.split(df, profile)
    rf = (RandomForestClassifier if profile.task_type == "classification" else RandomForestRegressor)(random_state=42, n_jobs=-1)
    pipe = Pipeline([("prep", engine.build_preprocessor(profile)), ("model", rf)]).fit(data.X_train, data.y_train)
    return metric.sign(get_scorer(metric.scorer)(pipe, data.X_test, data.y_test))


def main(trials: int = 25) -> None:
    rows = []
    for name, load, target, metric_name in CASES:
        df = load()
        t0 = time.time()
        profile = profile_dataset(df, target)
        metric = resolve_metric(metric_name, profile.task_type)
        rf_score = untuned_rf(df, profile, metric)
        fe = run_feature_agent(df, profile, metric)
        profile.engineered = fe["kept"]
        run = engine.run_supervised(df, profile, metric_name, n_trials=trials, tune_top_k=2, time_budget_s=900)
        b = run.holdout["baseline"]
        rows.append({
            "Dataset": name,
            "Rows x cols": f"{len(df):,} x {df.shape[1] - 1}",
            "Metric": metric.name + (" (lower is better)" if not metric.greater_is_better else ""),
            "Dummy": b["dummy"],
            "Untuned RF": round(float(rf_score), 4),
            "NeuralFlow": b["model"],
            "Selected model": run.tuning["model_name"] + (" (tuned)" if run.tuning["improved"] else " (defaults)"),
            "Features kept": f"{len(fe['kept'])}/{len(fe['decisions'])}",
            "Auto-dropped": ", ".join(f"{c} ({why.split(':')[0].split(' (')[0]})" for c, why in profile.dropped.items()) or "-",
            "Time (s)": round(time.time() - t0, 1),
        })
        print(rows[-1])
    table = pd.DataFrame(rows)
    out = ROOT / "benchmarks" / "RESULTS.md"
    out.write_text(
        "# Benchmark results\n\n"
        f"Holdout scores (20% split, never used for selection or tuning). Optuna: {trials} trials on the top-2 models, "
        "5-fold CV, then voting/stacking ensembles (kept only with a CV gain > 0.002). 'Features kept' = engineered features "
        "that survived paired-CV validation out of those proposed. Single machine, `python -m benchmarks.run_benchmarks`.\n\n"
        + table.to_markdown(index=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    np.random.seed(0)
    main()
