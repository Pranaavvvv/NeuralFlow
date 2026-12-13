"""Local explanations and what-if analysis for a single prediction.

Shapley values are estimated with permutation sampling (Strumbelj & Kononenko, 2014): for each
sampled feature ordering and background row, features are switched from the background value to
the explained row's value one at a time, and each switch's change in model output is credited to
that feature. Averaged over orderings this is an unbiased Shapley estimate, model-agnostic (works
for ensembles and engineered features), and the contributions add up exactly to
``prediction - average prediction``. All model calls are batched into a single ``predict``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import to_frame

MAX_ROWS_PER_EXPLANATION = 4000


def _output_spec(bundle: dict, X: pd.DataFrame) -> tuple[int | None, str]:
    """Which number we explain: P(class) for classifiers, the predicted value for regressors."""
    task = bundle["task_type"]
    if task == "regression":
        return None, f"predicted {bundle['target']}"
    if task != "classification":
        raise ValueError("Explanations are available for classification and regression models.")
    classes = bundle["classes"]
    if len(classes) == 2:
        return 1, f"P({bundle['target']} = {classes[1]})"
    k = int(np.argmax(bundle["pipeline"].predict_proba(X)[0]))
    return k, f"P({bundle['target']} = {classes[k]})"


def _model_output(bundle: dict, X: pd.DataFrame, k: int | None) -> np.ndarray:
    pipe = bundle["pipeline"]
    if k is None:
        return np.asarray(pipe.predict(X), dtype=float)
    return pipe.predict_proba(X)[:, k]


def shapley_values(bundle: dict, row: dict, n_permutations: int | None = None, seed: int = 0) -> dict:
    X, missing = to_frame(bundle, [row])
    k, label = _output_spec(bundle, X)
    background, _ = to_frame(bundle, bundle["background"])
    features = list(X.columns)
    n_feat = len(features)
    n_perm = n_permutations or max(8, min(64, MAX_ROWS_PER_EXPLANATION // (n_feat + 1)))

    rng = np.random.default_rng(seed)
    x = X.iloc[0].to_numpy(dtype=object)
    B = background.to_numpy(dtype=object)
    rows = np.empty((n_perm, n_feat + 1, n_feat), dtype=object)
    perms = []
    for m in range(n_perm):
        cur = B[rng.integers(len(B))].copy()
        perm = rng.permutation(n_feat)
        perms.append(perm)
        rows[m, 0] = cur
        for step, j in enumerate(perm, start=1):
            cur = cur.copy()
            cur[j] = x[j]
            rows[m, step] = cur
    frame, _ = to_frame(bundle, pd.DataFrame(rows.reshape(-1, n_feat), columns=features))
    out = _model_output(bundle, frame, k).reshape(n_perm, n_feat + 1)

    contrib = np.zeros(n_feat)
    for m, perm in enumerate(perms):
        contrib[perm] += np.diff(out[m])
    contrib /= n_perm
    base = float(out[:, 0].mean())
    value = float(out[0, -1])
    items = [{"feature": f, "value": None if pd.isna(x[i]) else (x[i].item() if hasattr(x[i], "item") else x[i]),
              "contribution": round(float(contrib[i]), 5)} for i, f in enumerate(features)]
    items.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return {"output": label, "base_value": round(base, 5), "prediction_value": round(value, 5),
            "contributions": items, "n_permutations": n_perm, "missing_features": missing,
            "method": "Monte Carlo Shapley values (permutation sampling over a 100-row training background)"}


def _fmt_value(v) -> str:
    if isinstance(v, float):
        return f"{v:,.2f}".rstrip("0").rstrip(".")
    return str(v)


def narrate(explanation: dict, task: str) -> str:
    """Deterministic plain-English summary; the API may ask the LLM to polish it."""
    is_prob = task == "classification"

    def amount(c: float) -> str:
        return f"{abs(c) * 100:.1f} points" if is_prob else f"{abs(c):,.3g}"

    def level(v: float) -> str:
        return f"{v * 100:.1f}%" if is_prob else f"{v:,.4g}"

    contribs = [c for c in explanation["contributions"] if abs(c["contribution"]) > 1e-6]
    ups = [c for c in contribs if c["contribution"] > 0][:3]
    downs = [c for c in contribs if c["contribution"] < 0][:3]
    parts = [f"The model puts {explanation['output']} at {level(explanation['prediction_value'])}, "
             f"against an average of {level(explanation['base_value'])} across typical training rows."]
    if ups:
        parts.append("Pushing it up: " + "; ".join(
            f"{c['feature']} = {_fmt_value(c['value'])} (+{amount(c['contribution'])})" for c in ups) + ".")
    if downs:
        parts.append("Pulling it down: " + "; ".join(
            f"{c['feature']} = {_fmt_value(c['value'])} (-{amount(c['contribution'])})" for c in downs) + ".")
    return " ".join(parts)


def what_if(bundle: dict, row: dict, feature: str, n_points: int = 25) -> dict:
    """Vary one feature across its training range, holding the rest of the row fixed (an ICE curve)."""
    schema = (bundle.get("schema") or {}).get(feature)
    if schema is None:
        raise ValueError(f"Unknown feature '{feature}'")
    X, _ = to_frame(bundle, [row])
    k, label = _output_spec(bundle, X)
    if schema["kind"] == "numeric":
        lo, hi = schema["p01"], schema["p99"]
        if lo is None or hi is None or lo == hi:
            lo, hi = schema["min"], schema["max"]
        grid = np.linspace(lo, hi, n_points)
        if schema.get("integer"):
            grid = np.unique(np.round(grid))
        values: list = [float(v) for v in grid]
    elif schema["kind"] == "categorical":
        values = list(schema["levels"])
    else:
        raise ValueError("What-if analysis supports numeric and categorical features.")
    frame = pd.concat([X] * len(values), ignore_index=True)
    frame[feature] = values
    frame, _ = to_frame(bundle, frame)
    outputs = _model_output(bundle, frame, k)
    current = float(_model_output(bundle, X, k)[0])
    return {"feature": feature, "kind": schema["kind"], "output": label,
            "current": {"value": row.get(feature), "output": round(current, 5)},
            "points": [{"value": v, "output": round(float(o), 5)} for v, o in zip(values, outputs, strict=True)]}
