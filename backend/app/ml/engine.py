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
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    StackingRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    get_scorer,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from .features import DateFeatures, ExpressionFeatures, fill_text
from .profiling import DatasetProfile
from .registry import SEED, Metric, balancing_kwargs, candidates_for, get_candidate, resolve_metric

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
    numeric = profile.numeric + [spec["name"] for spec in profile.engineered]
    if numeric:
        transformers.append(("num", num, numeric))
    if profile.categorical_low:
        transformers.append(("cat", low, profile.categorical_low))
    if profile.categorical_high:
        transformers.append(("high", high, profile.categorical_high))
    if profile.datetime:
        dates = Pipeline([("expand", DateFeatures()), ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                          ("scale", StandardScaler())])
        transformers.append(("date", dates, profile.datetime))
    for col in profile.text:  # one TF-IDF per text column (the vectoriser needs a 1-D input)
        text = Pipeline([("fill", FunctionTransformer(fill_text)),
                         ("tfidf", TfidfVectorizer(max_features=200, ngram_range=(1, 2), sublinear_tf=True, min_df=1))])
        transformers.append((f"text_{col}", text, col))
    # sparse_threshold=0: always dense, so every model (HistGradientBoosting included) accepts it.
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False, sparse_threshold=0)


def prepare_frame(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    X = df[profile.features].copy()
    for c in profile.numeric:
        if X[c].dtype == bool:
            X[c] = X[c].astype(int)
    for c in profile.categorical_low + profile.categorical_high + profile.datetime + profile.text:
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
    steps = [("prep", build_preprocessor(profile)), ("model", estimator)]
    if profile.engineered:
        steps.insert(0, ("engineer", ExpressionFeatures(profile.engineered)))
    return Pipeline(steps)


class ModelFactory:
    """Builds estimators by name, adding class weights when the target is imbalanced."""

    def __init__(self, profile: DatasetProfile, y_train: np.ndarray):
        self.task = profile.task_type
        self.balanced = self.task == "classification" and profile.is_imbalanced
        self.y = y_train

    def extra(self, name: str) -> dict:
        return balancing_kwargs(name, self.y) if self.balanced else {}

    def build(self, name: str, params: dict | None = None):
        return get_candidate(self.task, name).build({**(params or {}), **self.extra(name)})

    def build_spec(self, spec: dict):
        """spec = {"kind": "single" | "voting" | "stacking", "members": [{"name", "params"}, ...]}"""
        members = [(m["name"], self.build(m["name"], m.get("params"))) for m in spec["members"]]
        if spec["kind"] == "single":
            return members[0][1]
        clf = self.task == "classification"
        if spec["kind"] == "voting":
            return VotingClassifier(members, voting="soft") if clf else VotingRegressor(members)
        if clf:
            return StackingClassifier(members, final_estimator=LogisticRegression(max_iter=2000), cv=3,
                                      stack_method="predict_proba")
        return StackingRegressor(members, final_estimator=RidgeCV(), cv=3)


def spec_name(spec: dict) -> str:
    if spec["kind"] == "single":
        return spec["members"][0]["name"]
    label = "Voting" if spec["kind"] == "voting" else "Stacking"
    return f"{label} ensemble ({' + '.join(m['name'] for m in spec['members'])})"


# --------------------------------------------------------------------------- model selection

def select_models(
    data: SplitData,
    profile: DatasetProfile,
    metric: Metric,
    log: Log = _noop,
    should_cancel: CancelCheck = _never,
    time_budget_s: float = 600,
    factory: ModelFactory | None = None,
    on_entry: Callable[[dict], None] | None = None,
) -> list[LeaderboardEntry]:
    """K-fold CV every candidate on the training split. Failures are recorded, not fatal."""
    factory = factory or ModelFactory(profile, data.y_train)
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
                _pipe(profile, factory.build(cand.name)), data.X_train, data.y_train,
                cv=data.cv, scoring=metric.scorer, n_jobs=1, error_score="raise",
            )
            scores = metric.sign(res["test_score"])
            entry = LeaderboardEntry(cand.name, float(np.mean(scores)), float(np.std(scores)), time.monotonic() - t0)
            log(f"{cand.name:<22} {metric.name}={entry.cv_mean:.4f} ± {entry.cv_std:.4f}  ({entry.fit_seconds:.1f}s)")
        except Exception as e:  # one bad model must not sink the run
            entry = LeaderboardEntry(cand.name, float("nan"), float("nan"), time.monotonic() - t0, "failed", str(e)[:300])
            log(f"{cand.name:<22} failed: {str(e)[:120]}")
        board.append(entry)
        if on_entry:
            on_entry(entry.to_dict(metric) | {"index": len(board), "total": len(candidates_for(profile.task_type, len(data.X_train)))})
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
    factory: ModelFactory | None = None,
) -> TuneResult:
    """Optuna TPE over the top-k models, with fold-level median pruning.

    Acts as its own critic: if tuning does not beat the default config's CV score,
    the default parameters are kept (tuning on small data often overfits the CV folds).
    """
    factory = factory or ModelFactory(profile, data.y_train)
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
                est = _pipe(profile, factory.build(cand.name, params))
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


# --------------------------------------------------------------------------- ensembles


def try_ensembles(
    data: SplitData,
    profile: DatasetProfile,
    metric: Metric,
    leaderboard: list[LeaderboardEntry],
    tuned: TuneResult,
    factory: ModelFactory,
    log: Log = _noop,
    should_cancel: CancelCheck = _never,
    max_rows_for_stacking: int = 20_000,
    budget_s: float = 300,
) -> tuple[dict, list[dict]]:
    """Blend the top three models (soft voting) and stack them (meta-learner on out-of-fold
    predictions). An ensemble is only kept if its CV score beats the best single tuned model."""
    single = {"kind": "single", "members": [{"name": tuned.model_name, "params": tuned.params}]}
    top = [e for e in leaderboard if e.status == "ok"][:3]
    if len(top) < 3:
        return single, []
    members = [{"name": e.model_name, "params": tuned.params if e.model_name == tuned.model_name else {}} for e in top]
    # Cost model from the measured CV times: voting ~ sum of members, stacking ~ 4x (inner 3-fold + refit).
    member_cost = sum(e.fit_seconds for e in top)
    kinds = []
    if member_cost <= budget_s:
        kinds.append("voting")
    if len(data.X_train) <= max_rows_for_stacking and member_cost * 5 <= budget_s:
        kinds.append("stacking")
    if not kinds:
        log(f"Skipping ensembles: estimated {member_cost:.0f}s+ exceeds the remaining time budget")
    best, best_score, results = single, tuned.cv_mean, []
    for kind in kinds:
        if should_cancel():
            raise Cancelled()
        spec = {"kind": kind, "members": members}
        t0 = time.monotonic()
        try:
            res = cross_validate(_pipe(profile, factory.build_spec(spec)), data.X_train, data.y_train,
                                 cv=data.cv, scoring=metric.scorer, n_jobs=1, error_score="raise")
        except Exception as e:
            log(f"{spec_name(spec)} failed: {str(e)[:120]}")
            continue
        scores = metric.sign(res["test_score"])
        mean, std = float(np.mean(scores)), float(np.std(scores))
        # An ensemble is 3x the cost to train and serve, so it has to earn that with a real margin.
        won = _better(mean, best_score + (MIN_ENSEMBLE_GAIN if metric.greater_is_better else -MIN_ENSEMBLE_GAIN), metric)
        results.append({"model_name": spec_name(spec), "kind": kind, "cv_mean": mean, "cv_std": std,
                        "fit_seconds": round(time.monotonic() - t0, 2), "selected": False})
        log(f"{spec_name(spec)}: {metric.name}={mean:.4f} ± {std:.4f} vs best single {best_score:.4f}"
            f" -> {'better' if won else 'not better'}")
        if won:
            best, best_score = spec, mean
    for r in results:
        r["selected"] = r["model_name"] == spec_name(best)
    return best, results


# --------------------------------------------------------------------------- final fit + evaluation

MIN_ENSEMBLE_GAIN = 0.002
THRESHOLD_METRICS = {"accuracy": accuracy_score, "balanced_accuracy": balanced_accuracy_score,
                     "f1": lambda y, p: f1_score(y, p, average="weighted")}


def choose_threshold(oof_proba: np.ndarray, y: np.ndarray, metric: Metric, imbalanced: bool = False) -> tuple[float, str]:
    """Pick the decision threshold for a binary model on *out-of-fold* training predictions, so the
    holdout stays untouched. Uses the optimised metric when it depends on the threshold; for
    imbalanced targets optimised on f1 (or a ranking metric), uses F1 of the positive class, since
    weighted F1 is dominated by the majority class."""
    if metric.name in THRESHOLD_METRICS and not (imbalanced and metric.name == "f1"):
        fn, objective = THRESHOLD_METRICS[metric.name], metric.name
    else:
        fn, objective = (lambda yt, yp: f1_score(yt, yp, zero_division=0)), "positive-class f1"
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [fn(y, (oof_proba >= t).astype(int)) for t in grid]
    best = float(grid[int(np.argmax(scores))])
    # Prefer 0.5 unless the tuned threshold is clearly better (avoids chasing noise).
    if fn(y, (oof_proba >= 0.5).astype(int)) >= max(scores) - 0.002:
        best = 0.5
    return best, objective


def _downsample(*arrays: np.ndarray, n: int = 120) -> list[np.ndarray]:
    if len(arrays[0]) <= n:
        return list(arrays)
    idx = np.unique(np.linspace(0, len(arrays[0]) - 1, n).round().astype(int))
    return [a[idx] for a in arrays]


def _r(v, d: int = 4) -> float | None:
    v = float(v)
    return None if math.isnan(v) or math.isinf(v) else round(v, d)


def evaluation_curves(model: Pipeline, data: SplitData, task: str, threshold: float | None) -> dict:
    """Chart data: ROC / PR / threshold sweep for binary classifiers, residuals for regression."""
    if task == "regression":
        pred = model.predict(data.X_test)
        resid = data.y_test - pred
        idx = np.random.default_rng(SEED).permutation(len(pred))[:500]
        counts, edges = np.histogram(resid, bins=20)
        return {
            "kind": "regression",
            "scatter": [{"actual": _r(data.y_test[i]), "predicted": _r(pred[i]), "residual": _r(resid[i])} for i in idx],
            "residual_hist": [{"bin": _r((edges[i] + edges[i + 1]) / 2, 3), "count": int(c)} for i, c in enumerate(counts)],
        }
    if not hasattr(model, "predict_proba"):
        return {"kind": "classification"}
    proba = model.predict_proba(data.X_test)
    out: dict = {"kind": "classification"}
    if proba.shape[1] != 2:
        return out
    p, y = proba[:, 1], data.y_test
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    fpr, tpr = _downsample(fpr, tpr)
    rec, prec = _downsample(rec[::-1], prec[::-1])
    sweep = []
    for t in np.round(np.arange(0.02, 0.981, 0.02), 2):
        yp = (p >= t).astype(int)
        sweep.append({"threshold": float(t), "precision": _r(precision_score(y, yp, zero_division=0)),
                      "recall": _r(recall_score(y, yp, zero_division=0)), "f1": _r(f1_score(y, yp, zero_division=0)),
                      "accuracy": _r(accuracy_score(y, yp)), "positive_rate": _r(yp.mean())})
    out.update({
        "positive_class": data.label_encoder.classes_[1] if data.label_encoder is not None else "1",
        "roc": [{"fpr": _r(a), "tpr": _r(b)} for a, b in zip(fpr, tpr, strict=True)],
        "roc_auc": _r(roc_auc_score(y, p)),
        "pr": [{"recall": _r(a), "precision": _r(b)} for a, b in zip(rec, prec, strict=True)],
        "average_precision": _r(average_precision_score(y, p)),
        "prevalence": _r(y.mean()),
        "threshold_sweep": sweep,
        "threshold": threshold,
    })
    return out


def _class_predictions(model: Pipeline, X: pd.DataFrame, threshold: float | None) -> np.ndarray:
    if threshold is None:
        return model.predict(X)
    return (model.predict_proba(X)[:, 1] >= threshold).astype(int)


def holdout_metrics(model: Pipeline, data: SplitData, task: str, threshold: float | None = None) -> dict:
    if task == "classification":
        pred = _class_predictions(model, data.X_test, threshold)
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
                    out["precision"] = precision_score(data.y_test, pred, zero_division=0)
                    out["recall"] = recall_score(data.y_test, pred, zero_division=0)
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
    pred = model.predict(data.X_test)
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


def feature_schema(X: pd.DataFrame, profile: DatasetProfile) -> dict:
    """Per-column ranges and levels: drives the playground form, what-if sweeps and validation."""
    schema = {}
    for c in profile.features:
        s = X[c]
        if c in profile.numeric:
            v = pd.to_numeric(s, errors="coerce").dropna()
            q = v.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).tolist() if len(v) else [0] * 5
            schema[c] = {"kind": "numeric", "min": _r(v.min()) if len(v) else 0, "max": _r(v.max()) if len(v) else 0,
                         "p01": _r(q[0]), "p99": _r(q[4]), "median": _r(q[2]),
                         "integer": bool(len(v) and np.allclose(v, v.round()))}
        elif c in profile.datetime or c in profile.text:
            schema[c] = {"kind": "datetime" if c in profile.datetime else "text",
                         "example": str(s.dropna().iloc[0]) if s.notna().any() else ""}
        else:
            levels = s.dropna().astype(str).value_counts().head(30)
            schema[c] = {"kind": "categorical", "levels": levels.index.tolist(), "mode": levels.index[0] if len(levels) else ""}
    return schema


@dataclass
class SupervisedRun:
    leaderboard: list[dict]
    tuning: dict
    holdout: dict
    importance: list[dict]
    bundle: dict
    curves: dict = field(default_factory=dict)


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
    ensembles: bool = True,
    on_entry: Callable[[dict], None] | None = None,
) -> SupervisedRun:
    from .drift import build_reference

    started = time.monotonic()
    metric = resolve_metric(metric_name, profile.task_type)
    if metric_name and metric.name != metric_name:
        log(f"Metric '{metric_name}' does not apply to {profile.task_type}; using {metric.name}")
    data = split(df, profile)
    factory = ModelFactory(profile, data.y_train)
    log(f"Train {len(data.X_train)} rows / holdout {len(data.X_test)} rows, "
        f"{data.cv.get_n_splits()}-fold CV, optimising {metric.name}")
    if factory.balanced:
        log("Imbalanced target: training with class weights")
    if profile.engineered:
        log(f"Using {len(profile.engineered)} engineered feature(s): " + ", ".join(s["name"] for s in profile.engineered))

    on_stage("Training")
    board = select_models(data, profile, metric, log, should_cancel, time_budget_s * 0.45, factory, on_entry)
    on_stage("Tuning")
    tuned = tune(data, profile, metric, board, tune_top_k, n_trials, time_budget_s * 0.3, log, should_cancel, factory)
    spec, ensemble_results = {"kind": "single", "members": [{"name": tuned.model_name, "params": tuned.params}]}, []
    remaining = time_budget_s * 0.85 - (time.monotonic() - started)
    if ensembles and remaining > 0:
        spec, ensemble_results = try_ensembles(data, profile, metric, board, tuned, factory, log, should_cancel,
                                               budget_s=remaining)
    chosen_name = spec_name(spec)
    chosen_cv = next((r["cv_mean"] for r in ensemble_results if r["selected"]), tuned.cv_mean)

    on_stage("Evaluation")
    model = _pipe(profile, factory.build_spec(spec)).fit(data.X_train, data.y_train)
    binary = profile.task_type == "classification" and len(data.label_encoder.classes_) == 2
    threshold, threshold_objective = None, None
    if binary and hasattr(model, "predict_proba"):
        oof = cross_val_predict(_pipe(profile, factory.build_spec(spec)), data.X_train, data.y_train,
                                cv=data.cv, method="predict_proba")[:, 1]
        threshold, threshold_objective = choose_threshold(oof, data.y_train, metric, profile.is_imbalanced)
        log(f"Decision threshold {threshold:.2f} (chosen on out-of-fold predictions, objective: {threshold_objective})")

    holdout = holdout_metrics(model, data, profile.task_type, threshold)
    dummy_cls = DummyClassifier(strategy="prior") if profile.task_type == "classification" else DummyRegressor()
    dummy = _pipe(profile, dummy_cls).fit(data.X_train, data.y_train)
    model_score = holdout[metric.name] if metric.name in THRESHOLD_METRICS and threshold is not None else \
        metric.sign(get_scorer(metric.scorer)(model, data.X_test, data.y_test))
    holdout["baseline"] = {
        "metric": metric.name,
        "dummy": round(float(metric.sign(get_scorer(metric.scorer)(dummy, data.X_test, data.y_test))), 4),
        "model": round(float(model_score), 4),
    }
    if threshold is not None:
        holdout["threshold"] = threshold
    log(f"Holdout ({len(data.X_test)} unseen rows): "
        + ", ".join(f"{k}={v}" for k, v in holdout.items() if not isinstance(v, dict)))
    curves = evaluation_curves(model, data, profile.task_type, threshold)
    importance = explain(model, data, metric)

    # Refit on train+holdout for the deployable artifact; the reported score stays the honest holdout one.
    X_all = pd.concat([data.X_train, data.X_test])
    y_all = np.concatenate([data.y_train, data.y_test])
    final = _pipe(profile, ModelFactory(profile, y_all).build_spec(spec)).fit(X_all, y_all)

    bundle = {
        "pipeline": final,
        "task_type": profile.task_type,
        "target": profile.target,
        "features": profile.features,
        "classes": list(data.label_encoder.classes_) if data.label_encoder is not None else None,
        "metric": metric.name,
        "model_name": chosen_name,
        "params": tuned.params,
        "spec": spec,
        "threshold": threshold,
        "class_weighted": factory.balanced,
        "engineered": profile.engineered,
        "schema": feature_schema(X_all, profile),
        "background": X_all.sample(min(len(X_all), 100), random_state=SEED).reset_index(drop=True),
        "reference": build_reference(X_all, profile, final, threshold),
    }
    return SupervisedRun(
        leaderboard=[e.to_dict(metric) for e in board],
        tuning={
            "model_name": chosen_name,
            "best_single_model": tuned.model_name,
            "best_parameters": tuned.params,
            "cv_score": chosen_cv,
            "single_model_cv_score": tuned.cv_mean,
            "baseline_cv_score": tuned.baseline_cv_mean,
            "improved": tuned.improved,
            "n_trials": tuned.n_trials,
            "n_pruned": tuned.n_pruned,
            "history": tuned.history,
            "search_method": "Optuna TPE + median pruning",
            "metric": metric.name,
            "ensembles": ensemble_results,
            "class_weighted": factory.balanced,
            "threshold": threshold,
            "threshold_objective": threshold_objective,
        },
        holdout=holdout,
        importance=importance,
        bundle=bundle,
        curves=curves,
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
    from .drift import build_reference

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
                "classes": None, "metric": "silhouette", "model_name": best.model_name, "params": {"k": k},
                "schema": feature_schema(X, profile), "reference": build_reference(X, profile, final),
                "background": X.sample(min(len(X), 100), random_state=SEED).reset_index(drop=True)},
    )


# --------------------------------------------------------------------------- inference

def to_frame(bundle: dict, rows: list[dict] | pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Raw rows -> the exact frame the pipeline was trained on (missing columns become NaN)."""
    X = pd.DataFrame(rows).copy()
    missing = [c for c in bundle["features"] if c not in X.columns]
    for c in missing:
        X[c] = np.nan  # the imputers inside the pipeline handle it
    X = X[bundle["features"]]
    schema = bundle.get("schema") or {}
    for c in X.columns:
        kind = schema.get(c, {}).get("kind")
        if kind == "numeric":
            X[c] = pd.to_numeric(X[c], errors="coerce")
        elif kind in ("categorical", "datetime", "text"):
            X[c] = X[c].astype("string").astype(object).where(X[c].notna(), np.nan)
    return X, missing


def predict(bundle: dict, rows: list[dict], threshold: float | None = None) -> dict:
    X, missing = to_frame(bundle, rows)
    pipe: Pipeline = bundle["pipeline"]
    threshold = threshold if threshold is not None else bundle.get("threshold")
    out: dict = {"model": bundle["model_name"], "task_type": bundle["task_type"], "missing_features": missing}
    if bundle["task_type"] == "classification":
        classes = bundle["classes"]
        if threshold is not None and len(classes) == 2 and hasattr(pipe, "predict_proba"):
            proba = pipe.predict_proba(X)
            pred = (proba[:, 1] >= threshold).astype(int)
            out["threshold"] = threshold
        else:
            pred = pipe.predict(X)
            proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
        out["predictions"] = [classes[int(p)] for p in pred]
        if proba is not None:
            out["probabilities"] = [{classes[j]: round(float(p[j]), 4) for j in range(len(classes))} for p in proba]
    elif bundle["task_type"] == "regression":
        out["predictions"] = [float(p) for p in pipe.predict(X)]
    else:
        out["predictions"] = [int(p) for p in pipe.predict(X)]
    return out
