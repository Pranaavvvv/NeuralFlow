"""Leakage-free AutoML engine.

Design rules
------------
* The holdout split happens *before* anything is fitted. All imputation, encoding and scaling
  live inside an sklearn ``Pipeline`` so they are re-fitted inside every CV fold.
* Model selection uses K-fold CV on the training split only; the holdout is touched exactly once,
  to report the final score of the chosen model.
* Whatever wins is exactly what gets saved: the artifact is the full preprocessing + model
  pipeline, so it can score raw rows that look like the uploaded CSV.
"""
from __future__ import annotations

import math
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import optuna
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    get_scorer,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from .profiling import DatasetProfile
from .registry import SEED, Metric, candidates_for, get_candidate, resolve_metric

optuna.logging.set_verbosity(optuna.logging.WARNING)
# The ColumnTransformer emits numpy arrays; boosters fitted inside it warn about missing names.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

Log = Callable[[str], None]
CancelCheck = Callable[[], bool]


class Cancelled(RuntimeError):
    """Raised when the user stops a run; checked between models and between Optuna trials."""


def _noop(_: str) -> None:
    pass


def _never() -> bool:
    return False


# --------------------------------------------------------------------------- preprocessing

def build_preprocessor(profile: DatasetProfile, supervised: bool = True) -> ColumnTransformer:
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
    low = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False)),
    ])
    # High-cardinality columns: cross-fitted target encoding when we have a target, ordinal otherwise.
    high_enc = (
        TargetEncoder(cv=KFold(5, shuffle=True, random_state=SEED))
        if supervised
        else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    )
    high = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", high_enc), ("scale", StandardScaler())])
    transformers = []
    if profile.numeric:
        transformers.append(("num", num, profile.numeric))
    if profile.categorical_low:
        transformers.append(("cat", low, profile.categorical_low))
    if profile.categorical_high:
        transformers.append(("high", high, profile.categorical_high))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def prepare_frame(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    X = df[profile.features].copy()
    for c in profile.numeric:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    for c in profile.categorical_low + profile.categorical_high:
        X[c] = X[c].astype("string").astype(object).where(X[c].notna(), np.nan)
    return X


# --------------------------------------------------------------------------- results

@dataclass
class LeaderboardEntry:
    model_name: str
    cv_mean: float
    cv_std: float
    fit_seconds: float
    status: str = "ok"
    error: str | None = None
    extra: dict = field(default_factory=dict)

    def to_dict(self, metric: Metric | None = None) -> dict:
        def num(v: float) -> float | None:  # NaN is not valid JSON
            return None if v is None or math.isnan(v) else v

        d = {
            "model_name": self.model_name,
            "score": num(self.cv_mean),
            "cv_mean": num(self.cv_mean),
            "cv_std": num(self.cv_std),
            "fit_seconds": round(self.fit_seconds, 3),
            "status": self.status,
        }
        if metric:
            d["metric"] = metric.name
        if self.error:
            d["error"] = self.error
        d.update(self.extra)
        return d


@dataclass
class SplitData:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    label_encoder: LabelEncoder | None
    cv: object


def split(df: pd.DataFrame, profile: DatasetProfile, test_size: float = 0.2) -> SplitData:
    data = df.dropna(subset=[profile.target])
    y_raw = data[profile.target]
    le = None
    if profile.task_type == "classification":
        counts = y_raw.value_counts()
        keep = counts[counts >= 2].index
        data = data[y_raw.isin(keep)]
        y_raw = data[profile.target]
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
        if len(le.classes_) < 2:
            raise ValueError("Classification target needs at least two classes with 2+ rows each.")
        n_test = max(len(le.classes_), int(math.ceil(len(y) * test_size)))
        X_tr, X_te, y_tr, y_te = train_test_split(
            prepare_frame(data, profile), y, test_size=n_test, stratify=y, random_state=SEED
        )
        min_class = int(np.bincount(y_tr).min())
        cv = StratifiedKFold(n_splits=max(2, min(5, min_class)), shuffle=True, random_state=SEED)
    else:
        y = pd.to_numeric(y_raw, errors="coerce").to_numpy(dtype=float)
        X_tr, X_te, y_tr, y_te = train_test_split(prepare_frame(data, profile), y, test_size=test_size, random_state=SEED)
        cv = KFold(n_splits=5 if len(y_tr) >= 50 else 3, shuffle=True, random_state=SEED)
    return SplitData(X_tr, X_te, y_tr, y_te, le, cv)


def _pipe(profile: DatasetProfile, estimator) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(profile)), ("model", estimator)])


# --------------------------------------------------------------------------- model selection

def select_models(
    data: SplitData,
    profile: DatasetProfile,
    metric: Metric,
    log: Log = _noop,
    should_cancel: CancelCheck = _never,
    time_budget_s: float = 600,
) -> list[LeaderboardEntry]:
    """K-fold CV every candidate on the training split. Failures are recorded, not fatal."""
    started = time.monotonic()
    board: list[LeaderboardEntry] = []
    for cand in candidates_for(profile.task_type, len(data.X_train)):
        if should_cancel():
            raise Cancelled()
        if time.monotonic() - started > time_budget_s:
            log(f"Time budget reached, skipping {cand.name}")
            board.append(LeaderboardEntry(cand.name, float("nan"), float("nan"), 0.0, status="skipped"))
            continue
        t0 = time.monotonic()
        try:
            res = cross_validate(
                _pipe(profile, cand.build({})), data.X_train, data.y_train,
                cv=data.cv, scoring=metric.scorer, n_jobs=1, error_score="raise",
            )
            scores = metric.sign(res["test_score"])
            entry = LeaderboardEntry(cand.name, float(np.mean(scores)), float(np.std(scores)), time.monotonic() - t0)
            log(f"{cand.name:<22} {metric.name}={entry.cv_mean:.4f} ± {entry.cv_std:.4f}  ({entry.fit_seconds:.1f}s)")
        except Exception as e:  # one bad model must not sink the run
            entry = LeaderboardEntry(cand.name, float("nan"), float("nan"), time.monotonic() - t0, "failed", str(e)[:300])
            log(f"{cand.name:<22} failed: {str(e)[:120]}")
        board.append(entry)
    ranked = sorted(
        (e for e in board if e.status == "ok"),
        key=lambda e: e.cv_mean, reverse=metric.greater_is_better,
    )
    if not ranked:
        raise RuntimeError("Every candidate model failed during cross-validation.")
    return ranked + [e for e in board if e.status != "ok"]


# --------------------------------------------------------------------------- tuning

@dataclass
class TuneResult:
    model_name: str
    params: dict
    cv_mean: float
    baseline_cv_mean: float
    n_trials: int
    n_pruned: int
    improved: bool
    history: list[float]


def _better(a: float, b: float, metric: Metric) -> bool:
    return a > b if metric.greater_is_better else a < b


def tune(
    data: SplitData,
    profile: DatasetProfile,
    metric: Metric,
    leaderboard: list[LeaderboardEntry],
    top_k: int = 2,
    n_trials: int = 25,
    timeout_s: float = 300,
    log: Log = _noop,
    should_cancel: CancelCheck = _never,
) -> TuneResult:
    """Optuna TPE over the top-k models, with fold-level median pruning.

    Acts as its own critic: if tuning does not beat the default config's CV score,
    the default parameters are kept (tuning on small data often overfits the CV folds).
    """
    scorer = get_scorer(metric.scorer)
    folds = list(data.cv.split(data.X_train, data.y_train))
    contenders = [e for e in leaderboard if e.status == "ok"][:top_k]
    best: TuneResult | None = None
    per_model_timeout = timeout_s / max(1, len(contenders))

    for entry in contenders:
        cand = get_candidate(profile.task_type, entry.model_name)
        direction = "maximize" if metric.greater_is_better else "minimize"
        study = optuna.create_study(
            direction=direction,
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        )

        def objective(trial: optuna.Trial, cand=cand) -> float:
            if should_cancel():
                raise Cancelled()
            params = cand.space(trial)
            scores = []
            for step, (tr, va) in enumerate(folds):
                est = _pipe(profile, cand.build(params))
                est.fit(data.X_train.iloc[tr], data.y_train[tr])
                scores.append(metric.sign(scorer(est, data.X_train.iloc[va], data.y_train[va])))
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(scores))

        study.optimize(objective, n_trials=n_trials, timeout=per_model_timeout, catch=(ValueError,))
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        if not done:
            log(f"{cand.name}: no Optuna trial completed, keeping defaults")
            result = TuneResult(cand.name, {}, entry.cv_mean, entry.cv_mean, len(study.trials), pruned, False, [])
        else:
            improved = _better(study.best_value, entry.cv_mean, metric)
            result = TuneResult(
                cand.name,
                study.best_params if improved else {},
                study.best_value if improved else entry.cv_mean,
                entry.cv_mean,
                len(study.trials),
                pruned,
                improved,
                [t.value for t in done],
            )
            verdict = "accepted" if improved else "rejected (no gain over defaults)"
            log(f"{cand.name}: {len(study.trials)} trials ({pruned} pruned), best {metric.name}="
                f"{study.best_value:.4f} vs default {entry.cv_mean:.4f} -> {verdict}")
        if best is None or _better(result.cv_mean, best.cv_mean, metric):
            best = result
    assert best is not None
    return best


# --------------------------------------------------------------------------- final fit + evaluation

def holdout_metrics(model: Pipeline, data: SplitData, task: str) -> dict:
    pred = model.predict(data.X_test)
    if task == "classification":
        out = {
            "accuracy": accuracy_score(data.y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(data.y_test, pred),
            "f1": f1_score(data.y_test, pred, average="weighted"),
        }
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba(data.X_test)
                if proba.shape[1] == 2:
                    out["roc_auc"] = roc_auc_score(data.y_test, proba[:, 1])
                else:
                    out["roc_auc"] = roc_auc_score(data.y_test, proba, multi_class="ovr", average="weighted",
                                                   labels=np.arange(proba.shape[1]))
            except ValueError:
                pass
        labels = list(data.label_encoder.classes_) if data.label_encoder is not None else None
        out = {k: round(float(v), 4) for k, v in out.items()}
        out["confusion_matrix"] = {
            "labels": labels,
            "matrix": confusion_matrix(data.y_test, pred, labels=np.arange(len(labels))).tolist() if labels else [],
        }
        return out
    return {
        "r2": round(float(r2_score(data.y_test, pred)), 4),
        "rmse": round(float(root_mean_squared_error(data.y_test, pred)), 4),
        "mae": round(float(mean_absolute_error(data.y_test, pred)), 4),
    }


def explain(model: Pipeline, data: SplitData, metric: Metric, max_rows: int = 2000) -> list[dict]:
    """Permutation importance on the holdout, in terms of the *original* CSV columns."""
    X, y = data.X_test, data.y_test
    if len(X) > max_rows:
        idx = np.random.default_rng(SEED).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y[idx]
    res = permutation_importance(model, X, y, scoring=metric.scorer, n_repeats=5, random_state=SEED, n_jobs=1)
    order = np.argsort(res.importances_mean)[::-1]
    return [
        {"feature": X.columns[i], "importance": round(float(res.importances_mean[i]), 5),
         "std": round(float(res.importances_std[i]), 5)}
        for i in order
    ]


@dataclass
class SupervisedRun:
    leaderboard: list[dict]
    tuning: dict
    holdout: dict
    importance: list[dict]
    bundle: dict


def run_supervised(
    df: pd.DataFrame,
    profile: DatasetProfile,
    metric_name: str | None = None,
    n_trials: int = 25,
    tune_top_k: int = 2,
    time_budget_s: float = 900,
    log: Log = _noop,
    should_cancel: CancelCheck = _never,
    on_stage: Callable[[str], None] = _noop,
) -> SupervisedRun:
    metric = resolve_metric(metric_name, profile.task_type)
    if metric_name and metric.name != metric_name:
        log(f"Metric '{metric_name}' does not apply to {profile.task_type}; using {metric.name}")
    data = split(df, profile)
    log(f"Train {len(data.X_train)} rows / holdout {len(data.X_test)} rows, "
        f"{data.cv.get_n_splits()}-fold CV, optimising {metric.name}")

    on_stage("Training")
    board = select_models(data, profile, metric, log, should_cancel, time_budget_s * 0.5)
    on_stage("Tuning")
    tuned = tune(data, profile, metric, board, tune_top_k, n_trials, time_budget_s * 0.4, log, should_cancel)

    on_stage("Evaluation")
    cand = get_candidate(profile.task_type, tuned.model_name)
    model = _pipe(profile, cand.build(tuned.params)).fit(data.X_train, data.y_train)
    holdout = holdout_metrics(model, data, profile.task_type)
    dummy_cls = DummyClassifier(strategy="prior") if profile.task_type == "classification" else DummyRegressor()
    dummy = _pipe(profile, dummy_cls).fit(data.X_train, data.y_train)
    holdout["baseline"] = {
        "metric": metric.name,
        "dummy": round(float(metric.sign(get_scorer(metric.scorer)(dummy, data.X_test, data.y_test))), 4),
        "model": round(float(metric.sign(get_scorer(metric.scorer)(model, data.X_test, data.y_test))), 4),
    }
    log(f"Holdout ({len(data.X_test)} unseen rows): "
        + ", ".join(f"{k}={v}" for k, v in holdout.items() if not isinstance(v, dict)))
    importance = explain(model, data, metric)

    # Refit on train+holdout for the deployable artifact; the reported score stays the honest holdout one.
    X_all = pd.concat([data.X_train, data.X_test])
    y_all = np.concatenate([data.y_train, data.y_test])
    final = _pipe(profile, cand.build(tuned.params)).fit(X_all, y_all)

    bundle = {
        "pipeline": final,
        "task_type": profile.task_type,
        "target": profile.target,
        "features": profile.features,
        "classes": list(data.label_encoder.classes_) if data.label_encoder is not None else None,
        "metric": metric.name,
        "model_name": tuned.model_name,
        "params": tuned.params,
    }
    return SupervisedRun(
        leaderboard=[e.to_dict(metric) for e in board],
        tuning={
            "model_name": tuned.model_name,
            "best_parameters": tuned.params,
            "cv_score": tuned.cv_mean,
            "baseline_cv_score": tuned.baseline_cv_mean,
            "improved": tuned.improved,
            "n_trials": tuned.n_trials,
            "n_pruned": tuned.n_pruned,
            "history": tuned.history,
            "search_method": "Optuna TPE + median pruning",
            "metric": metric.name,
        },
        holdout=holdout,
        importance=importance,
        bundle=bundle,
    )


# --------------------------------------------------------------------------- clustering

def run_clustering(
    df: pd.DataFrame,
    profile: DatasetProfile,
    k_range: range = range(2, 9),
    log: Log = _noop,
    should_cancel: CancelCheck = _never,
    on_stage: Callable[[str], None] = _noop,
) -> SupervisedRun:
    on_stage("Training")
    X = prepare_frame(df, profile)
    prep = build_preprocessor(profile, supervised=False)
    Xt = prep.fit_transform(X)
    sample = np.random.default_rng(SEED).choice(len(Xt), min(len(Xt), 5000), replace=False)
    board: list[LeaderboardEntry] = []
    for k in k_range:
        if k >= len(Xt):
            break
        for name, est in (("KMeans", KMeans(n_clusters=k, n_init=10, random_state=SEED)),
                          ("GaussianMixture", GaussianMixture(n_components=k, random_state=SEED))):
            if should_cancel():
                raise Cancelled()
            t0 = time.monotonic()
            labels = est.fit_predict(Xt)
            if len(set(labels)) < 2:
                continue
            sil = float(silhouette_score(Xt[sample], labels[sample]))
            dbi = float(davies_bouldin_score(Xt, labels))
            board.append(LeaderboardEntry(f"{name} (k={k})", sil, 0.0, time.monotonic() - t0,
                                          extra={"k": k, "algorithm": name, "davies_bouldin": round(dbi, 4)}))
            log(f"{name:<16} k={k}  silhouette={sil:.4f}  davies_bouldin={dbi:.4f}")
    if not board:
        raise RuntimeError("Clustering produced no valid partitions.")
    board.sort(key=lambda e: e.cv_mean, reverse=True)
    best = board[0]
    on_stage("Evaluation")
    algo, k = best.extra["algorithm"], best.extra["k"]
    est = KMeans(n_clusters=k, n_init=10, random_state=SEED) if algo == "KMeans" else GaussianMixture(n_components=k, random_state=SEED)
    final = Pipeline([("prep", prep), ("model", est)]).fit(X)
    labels = final.predict(X)

    # Surrogate model: which raw columns best explain cluster membership?
    surrogate = Pipeline([("prep", build_preprocessor(profile, supervised=False)),
                          ("model", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))]).fit(X, labels)
    imp = permutation_importance(surrogate, X.iloc[sample], labels[sample], n_repeats=5, random_state=SEED)
    order = np.argsort(imp.importances_mean)[::-1]
    importance = [{"feature": X.columns[i], "importance": round(float(imp.importances_mean[i]), 5),
                   "std": round(float(imp.importances_std[i]), 5)} for i in order]
    sizes = np.bincount(labels).tolist()
    return SupervisedRun(
        leaderboard=[e.to_dict() | {"metric": "silhouette"} for e in board],
        tuning={"model_name": best.model_name, "best_parameters": {"k": k}, "cv_score": best.cv_mean,
                "search_method": f"grid over k={k_range.start}..{k_range.stop - 1}", "metric": "silhouette",
                "improved": True, "n_trials": len(board), "n_pruned": 0, "history": [e.cv_mean for e in board]},
        holdout={"silhouette": round(best.cv_mean, 4), "davies_bouldin": best.extra["davies_bouldin"], "cluster_sizes": sizes},
        importance=importance,
        bundle={"pipeline": final, "task_type": "clustering", "target": None, "features": profile.features,
                "classes": None, "metric": "silhouette", "model_name": best.model_name, "params": {"k": k}},
    )


# --------------------------------------------------------------------------- inference

def predict(bundle: dict, rows: list[dict]) -> dict:
    X = pd.DataFrame(rows)
    missing = [c for c in bundle["features"] if c not in X.columns]
    for c in missing:
        X[c] = np.nan  # the imputers inside the pipeline handle it
    X = X[bundle["features"]]
    pipe: Pipeline = bundle["pipeline"]
    pred = pipe.predict(X)
    out: dict = {"model": bundle["model_name"], "task_type": bundle["task_type"], "missing_features": missing}
    if bundle["task_type"] == "classification":
        classes = bundle["classes"]
        out["predictions"] = [classes[int(p)] for p in pred]
        if hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X)
            out["probabilities"] = [{classes[j]: round(float(p[j]), 4) for j in range(len(classes))} for p in proba]
    elif bundle["task_type"] == "regression":
        out["predictions"] = [float(p) for p in pred]
    else:
        out["predictions"] = [int(p) for p in pred]
    return out
