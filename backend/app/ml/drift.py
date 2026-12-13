"""Data drift: compare a batch of incoming rows against the training data.

* Numeric columns: Population Stability Index on training-decile bins, plus a two-sample
  Kolmogorov-Smirnov test (statistic and asymptotic p-value) against a stored training sample.
* Categorical columns: PSI over the training levels (+ an "other" bucket for unseen ones).
* Predictions: PSI of the predicted class / value distribution (catches concept-side shifts that
  single columns miss).

PSI rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .profiling import DatasetProfile

EPS = 1e-4
OTHER = "__other__"
PSI_MODERATE, PSI_MAJOR = 0.1, 0.25


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def ks_test(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Two-sample KS statistic with the asymptotic Kolmogorov p-value (no scipy needed)."""
    x, y = np.sort(np.asarray(x, dtype=float)), np.sort(np.asarray(y, dtype=float))
    n, m = len(x), len(y)
    if n == 0 or m == 0:
        return 0.0, 1.0
    grid = np.concatenate([x, y])
    d = float(np.max(np.abs(np.searchsorted(x, grid, side="right") / n - np.searchsorted(y, grid, side="right") / m)))
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    p = 2 * sum((-1) ** (j - 1) * math.exp(-2 * j * j * lam * lam) for j in range(1, 101))
    return d, float(min(1.0, max(0.0, p)))


def severity(score: float) -> str:
    return "major" if score > PSI_MAJOR else "moderate" if score > PSI_MODERATE else "stable"


def _numeric_bins(v: np.ndarray) -> np.ndarray:
    edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
    if len(edges) < 2:
        edges = np.array([v.min() - 0.5, v.min() + 0.5])
    return edges


def _bin_props(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
    inner = edges[1:-1]
    idx = np.searchsorted(inner, v, side="right")
    return np.bincount(idx, minlength=len(edges) - 1) / max(1, len(v))


def _cat_props(s: pd.Series, levels: list[str]) -> np.ndarray:
    vals = s.astype(str).where(s.astype(str).isin(levels), OTHER)
    counts = vals.value_counts()
    return np.array([counts.get(level, 0) for level in levels + [OTHER]], dtype=float) / max(1, len(vals))


def _predictions(pipeline, X: pd.DataFrame, task: str, threshold: float | None) -> np.ndarray:
    if task == "classification" and threshold is not None and hasattr(pipeline, "predict_proba"):
        return (pipeline.predict_proba(X)[:, 1] >= threshold).astype(int)
    return np.asarray(pipeline.predict(X))


def build_reference(X: pd.DataFrame, profile: DatasetProfile, pipeline, threshold: float | None = None,
                    sample_size: int = 2000) -> dict:
    rng = np.random.default_rng(0)
    ref: dict = {"n_rows": len(X), "columns": {}}
    for c in profile.numeric:
        v = pd.to_numeric(X[c], errors="coerce").dropna().to_numpy(dtype=float)
        if not len(v):
            continue
        edges = _numeric_bins(v)
        ref["columns"][c] = {
            "kind": "numeric", "edges": edges.tolist(), "props": _bin_props(v, edges).tolist(),
            "sample": rng.choice(v, min(len(v), sample_size), replace=False).tolist(),
            "mean": float(v.mean()), "missing": float(X[c].isna().mean()),
        }
    for c in profile.categorical_low + profile.categorical_high:
        levels = X[c].dropna().astype(str).value_counts().head(30).index.tolist()
        ref["columns"][c] = {"kind": "categorical", "levels": levels,
                             "props": _cat_props(X[c].dropna(), levels).tolist(), "missing": float(X[c].isna().mean())}
    task = profile.task_type
    preds = _predictions(pipeline, X, task, threshold)
    if task == "regression":
        edges = _numeric_bins(preds.astype(float))
        ref["predictions"] = {"kind": "numeric", "edges": edges.tolist(), "props": _bin_props(preds.astype(float), edges).tolist(),
                              "mean": float(preds.mean())}
    else:
        labels = sorted(set(preds.tolist()))
        counts = pd.Series(preds).value_counts()
        ref["predictions"] = {"kind": "categorical", "levels": [str(v) for v in labels],
                              "props": [float(counts.get(v, 0)) / len(preds) for v in labels] + [0.0]}
    ref["threshold"] = threshold
    return ref


def compute_drift(bundle: dict, X: pd.DataFrame) -> dict:
    """Drift report for an incoming batch ``X`` (already shaped by ``engine.to_frame``)."""
    ref = bundle.get("reference")
    if not ref:
        raise ValueError("This model was trained before drift monitoring existed; retrain it to enable drift checks.")
    columns = []
    for c, r in ref["columns"].items():
        if c not in X.columns:
            continue
        miss_now = float(X[c].isna().mean())
        if r["kind"] == "numeric":
            v = pd.to_numeric(X[c], errors="coerce").dropna().to_numpy(dtype=float)
            if not len(v):
                continue
            edges = np.asarray(r["edges"])
            score = psi(r["props"], _bin_props(v, edges))
            d, p = ks_test(np.asarray(r["sample"]), v)
            columns.append({"feature": c, "kind": "numeric", "psi": round(score, 4), "ks_statistic": round(d, 4),
                            "ks_pvalue": round(p, 6), "train_mean": round(r["mean"], 4), "current_mean": round(float(v.mean()), 4),
                            "train_missing": round(r["missing"], 4), "current_missing": round(miss_now, 4),
                            "severity": severity(score)})
        else:
            s = X[c].dropna()
            if s.empty:
                continue
            cur = _cat_props(s, r["levels"])
            score = psi(r["props"], cur)
            shares = sorted(zip(r["levels"] + [OTHER], r["props"], cur.tolist(), strict=True),
                            key=lambda t: abs(t[2] - t[1]), reverse=True)[:3]
            columns.append({"feature": c, "kind": "categorical", "psi": round(score, 4),
                            "top_changes": [{"level": lvl, "train": round(a, 4), "current": round(b, 4)} for lvl, a, b in shares],
                            "train_missing": round(r["missing"], 4), "current_missing": round(miss_now, 4),
                            "severity": severity(score)})
    columns.sort(key=lambda d: d["psi"], reverse=True)

    pred_ref = ref.get("predictions")
    prediction = None
    if pred_ref:
        preds = _predictions(bundle["pipeline"], X, bundle["task_type"], ref.get("threshold"))
        if pred_ref["kind"] == "numeric":
            cur = _bin_props(preds.astype(float), np.asarray(pred_ref["edges"]))
        else:
            cur = _cat_props(pd.Series(preds).astype(str), pred_ref["levels"])
        score = psi(pred_ref["props"], cur)
        prediction = {"psi": round(score, 4), "severity": severity(score)}
        if pred_ref["kind"] == "categorical" and bundle.get("classes"):
            names = [bundle["classes"][int(v)] for v in pred_ref["levels"]]
            prediction["distribution"] = [{"label": n, "train": round(a, 4), "current": round(b, 4)}
                                          for n, a, b in zip(names, pred_ref["props"], cur.tolist(), strict=False)]

    drifted = [c for c in columns if c["severity"] != "stable"]
    major = [c for c in columns if c["severity"] == "major"]
    status = "major" if major or (prediction and prediction["severity"] == "major") else \
        "moderate" if drifted or (prediction and prediction["severity"] == "moderate") else "stable"
    return {
        "status": status,
        "n_rows": len(X),
        "reference_rows": ref["n_rows"],
        "drifted_features": len(drifted),
        "total_features": len(columns),
        "share_drifted": round(len(drifted) / max(1, len(columns)), 4),
        "prediction": prediction,
        "features": columns,
        "method": "PSI on training-decile bins (numeric) or levels (categorical); two-sample KS test for numeric",
    }
