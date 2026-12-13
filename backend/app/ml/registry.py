"""Candidate models, their Optuna search spaces, and the metrics we can optimise."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import optuna
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR

SEED = 42


@dataclass(frozen=True)
class Candidate:
    name: str
    build: Callable[[dict], object]           # params -> unfitted estimator
    space: Callable[[optuna.Trial], dict]      # trial -> params
    max_rows: int | None = None                # skip on bigger datasets (quadratic models)


@dataclass(frozen=True)
class Metric:
    name: str
    scorer: str          # sklearn scorer string
    greater_is_better: bool = True
    tasks: tuple[str, ...] = ()

    def sign(self, value: float) -> float:
        """Convert a sklearn scorer value (always "higher is better") to the natural unit."""
        return value if self.greater_is_better else -value


METRICS: dict[str, Metric] = {
    "accuracy": Metric("accuracy", "accuracy", tasks=("classification",)),
    "balanced_accuracy": Metric("balanced_accuracy", "balanced_accuracy", tasks=("classification",)),
    "f1": Metric("f1", "f1_weighted", tasks=("classification",)),
    "roc_auc": Metric("roc_auc", "roc_auc_ovr_weighted", tasks=("classification",)),
    "r2": Metric("r2", "r2", tasks=("regression",)),
    "rmse": Metric("rmse", "neg_root_mean_squared_error", greater_is_better=False, tasks=("regression",)),
    "mae": Metric("mae", "neg_mean_absolute_error", greater_is_better=False, tasks=("regression",)),
}
DEFAULT_METRIC = {"classification": "f1", "regression": "r2"}


def resolve_metric(name: str | None, task: str) -> Metric:
    """Use the requested metric when it fits the task, otherwise a sensible default."""
    key = (name or "").lower().strip()
    m = METRICS.get(key)
    if m and task in m.tasks:
        return m
    return METRICS[DEFAULT_METRIC[task]]


def _xgb(task: str):
    from xgboost import XGBClassifier, XGBRegressor

    def build(p):
        common = dict(random_state=SEED, n_jobs=1, tree_method="hist", verbosity=0)
        return XGBClassifier(**common, **p) if task == "classification" else XGBRegressor(**common, **p)

    def space(t):
        return {
            "n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": t.suggest_int("max_depth", 2, 10),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": t.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    return Candidate("XGBoost", build, space)


def _lgbm(task: str):
    from lightgbm import LGBMClassifier, LGBMRegressor

    def build(p):
        common = dict(random_state=SEED, n_jobs=1, verbose=-1)
        return LGBMClassifier(**common, **p) if task == "classification" else LGBMRegressor(**common, **p)

    def space(t):
        return {
            "n_estimators": t.suggest_int("n_estimators", 100, 600, step=50),
            "num_leaves": t.suggest_int("num_leaves", 8, 128, log=True),
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_samples": t.suggest_int("min_child_samples", 5, 50),
            "colsample_bytree": t.suggest_float("colsample_bytree", 0.5, 1.0),
        }

    return Candidate("LightGBM", build, space)


def _catboost(task: str):
    from .compat import SkCatBoostClassifier as clf
    from .compat import SkCatBoostRegressor as reg

    def build(p):
        # 400 iterations (not CatBoost's 1000) keeps it in line with the other boosters' default budgets;
        # Optuna still searches 200-800.
        common = dict(random_seed=SEED, verbose=0, thread_count=-1, allow_writing_files=False)
        p = {"iterations": 400, **p}
        return clf(**common, **p) if task == "classification" else reg(**common, **p)

    def space(t):
        return {
            "iterations": t.suggest_int("iterations", 200, 800, step=100),
            "depth": t.suggest_int("depth", 3, 8),
            "learning_rate": t.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        }

    return Candidate("CatBoost", build, space)


def _forest(task: str, extra: bool):
    clf, reg = (ExtraTreesClassifier, ExtraTreesRegressor) if extra else (RandomForestClassifier, RandomForestRegressor)
    name = "Extra Trees" if extra else "Random Forest"

    def build(p):
        cls = clf if task == "classification" else reg
        return cls(random_state=SEED, n_jobs=-1, **p)

    def space(t):
        return {
            "n_estimators": t.suggest_int("n_estimators", 100, 500, step=50),
            "max_depth": t.suggest_int("max_depth", 3, 30, log=True),
            "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 10),
            "max_features": t.suggest_categorical("max_features", ["sqrt", "log2", 1.0]),
        }

    return Candidate(name, build, space)


def _hgb(task: str):
    def build(p):
        cls = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
        return cls(random_state=SEED, **p)

    def space(t):
        return {
            "learning_rate": t.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_leaf_nodes": t.suggest_int("max_leaf_nodes", 8, 64, log=True),
            "l2_regularization": t.suggest_float("l2_regularization", 1e-4, 10.0, log=True),
            "max_iter": t.suggest_int("max_iter", 100, 500, step=50),
        }

    return Candidate("HistGradientBoosting", build, space)


def _linear(task: str):
    if task == "classification":
        return Candidate(
            "Logistic Regression",
            lambda p: LogisticRegression(max_iter=2000, **p),
            lambda t: {"C": t.suggest_float("C", 1e-3, 100.0, log=True)},
        )
    return Candidate(
        "ElasticNet",
        lambda p: ElasticNet(max_iter=5000, random_state=SEED, **p),
        lambda t: {
            "alpha": t.suggest_float("alpha", 1e-4, 10.0, log=True),
            "l1_ratio": t.suggest_float("l1_ratio", 0.0, 1.0),
        },
    )


def _ridge():
    return Candidate("Ridge", lambda p: Ridge(**p), lambda t: {"alpha": t.suggest_float("alpha", 1e-3, 100.0, log=True)})


def _svm(task: str):
    def build(p):
        if task == "classification":
            # SVC(probability=True) is deprecated in sklearn 1.9; this is the recommended replacement
            # and gives calibrated probabilities for roc_auc and the /predict endpoint.
            return CalibratedClassifierCV(SVC(random_state=SEED, **p), ensemble=False, cv=3)
        return SVR(**p)

    def space(t):
        return {
            "C": t.suggest_float("C", 1e-2, 100.0, log=True),
            "gamma": t.suggest_categorical("gamma", ["scale", "auto"]),
        }

    return Candidate("SVM", build, space, max_rows=10_000)


def _knn(task: str):
    def build(p):
        return KNeighborsClassifier(**p) if task == "classification" else KNeighborsRegressor(**p)

    def space(t):
        return {
            "n_neighbors": t.suggest_int("n_neighbors", 3, 50, log=True),
            "weights": t.suggest_categorical("weights", ["uniform", "distance"]),
        }

    return Candidate("KNN", build, space, max_rows=50_000)


def balancing_kwargs(name: str, y) -> dict:
    """Constructor arguments that re-weight classes for an imbalanced target (empty if unsupported)."""
    import numpy as np

    if name in ("Logistic Regression", "Random Forest", "Extra Trees", "HistGradientBoosting", "LightGBM", "SVM"):
        return {"class_weight": "balanced"}
    if name == "CatBoost":
        return {"auto_class_weights": "Balanced"}
    if name == "XGBoost":
        counts = np.bincount(np.asarray(y, dtype=int))
        if len(counts) == 2 and counts[1] > 0:
            return {"scale_pos_weight": round(float(counts[0] / counts[1]), 4)}
    return {}  # KNN: no class weights


def candidates_for(task: str, n_rows: int) -> list[Candidate]:
    cands = [_linear(task)]
    if task == "regression":
        cands.append(_ridge())
    cands += [_knn(task), _svm(task), _forest(task, False), _forest(task, True), _hgb(task),
              _xgb(task), _lgbm(task), _catboost(task)]
    return [c for c in cands if c.max_rows is None or n_rows <= c.max_rows]


def get_candidate(task: str, name: str) -> Candidate:
    for c in candidates_for(task, 0):
        if c.name == name:
            return c
    raise KeyError(name)
