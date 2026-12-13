"""Feature-engineering agent: propose -> validate -> keep only what measurably helps.

1. **Propose.** The LLM sees the goal, the target and a statistical summary of every column and
   proposes new features as small expressions (``TotalCharges / (tenure + 1)``). Without an LLM,
   a deterministic proposer suggests log transforms and ratios/products of the most informative
   numeric columns.
2. **Guard.** Each expression is parsed against an allow-list (``features.parse_expression``): no
   attribute access, no imports, and only the model's input columns, so the target can never
   leak into a feature.
3. **Validate.** Greedy forward selection with *paired* 3-fold CV on the training split only
   (the holdout stays untouched): a feature is kept only if it improves the mean score by more
   than ``MIN_GAIN`` and wins on a majority of folds, averaged over a linear and a boosted probe.
"""
from __future__ import annotations

import copy
import itertools
import re
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate

from .engine import Cancelled, ModelFactory, _pipe, split
from .features import UnsafeExpression, evaluate_expression, parse_expression
from .profiling import DatasetProfile
from .registry import SEED, Metric

MIN_GAIN = 0.001
MAX_PROPOSALS = 8
PROBES = {"classification": ("Logistic Regression", "HistGradientBoosting"),
          "regression": ("Ridge", "HistGradientBoosting")}

LLM_PROMPT = """You are a senior data scientist doing feature engineering for a {task} model.
Goal: "{goal}"
Target column: "{target}" (you may NOT use it).

Input columns:
{columns}

Propose up to {n} NEW features that are likely to improve the model: ratios, rates, interactions,
log transforms of skewed amounts, flags. Each is a Python-like expression over the input columns
using only: + - * / ** %, comparisons (==, <, >=, ...), and/or/not, numbers, quoted strings for
category comparisons, and the functions log1p, log, sqrt, abs, square, clip(x, lo, hi),
where(cond, a, b), minimum(a, b), maximum(a, b), is_missing(x). Write col("Name with spaces")
for a column whose name is not a valid identifier.

Reply with JSON only:
{{"features": [{{"name": "snake_case_name", "expression": "...", "rationale": "one sentence"}}]}}"""


def _ident(c: str) -> str:
    return c if c.isidentifier() else f'col("{c}")'


def _slug(s: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()[:40] or "feature"


def describe_columns(df: pd.DataFrame, profile: DatasetProfile) -> str:
    lines = []
    for c in profile.features[:60]:
        s = df[c]
        if c in profile.numeric:
            v = pd.to_numeric(s, errors="coerce")
            lines.append(f"- {c} (numeric): min {v.min():.4g}, median {v.median():.4g}, max {v.max():.4g}, "
                         f"{s.isna().mean():.0%} missing")
        elif c in profile.text or c in profile.datetime:
            lines.append(f"- {c} ({'text' if c in profile.text else 'date'}): not usable in expressions")
        else:
            top = ", ".join(f'"{v}"' for v in s.dropna().astype(str).value_counts().head(6).index)
            lines.append(f"- {c} (categorical): {top}")
    return "\n".join(lines)


def llm_proposals(df: pd.DataFrame, profile: DatasetProfile, goal: str, ask_json: Callable[..., dict | None]) -> list[dict]:
    answer = ask_json(LLM_PROMPT.format(task=profile.task_type, goal=goal, target=profile.target,
                                        columns=describe_columns(df, profile), n=MAX_PROPOSALS), max_tokens=1200)
    feats = (answer or {}).get("features") or []
    out = []
    for f in feats[:MAX_PROPOSALS]:
        if isinstance(f, dict) and f.get("expression"):
            out.append({"name": _slug(str(f.get("name") or f["expression"])), "expression": str(f["expression"]),
                        "rationale": str(f.get("rationale", ""))[:300], "source": "llm"})
    return out


def heuristic_proposals(df: pd.DataFrame, profile: DatasetProfile, max_n: int = MAX_PROPOSALS) -> list[dict]:
    """Deterministic fallback: log of skewed amounts, ratios and products of the most informative columns."""
    data = df.dropna(subset=[profile.target])
    if len(data) > 5000:
        data = data.sample(5000, random_state=SEED)
    cols = [c for c in profile.numeric if pd.to_numeric(data[c], errors="coerce").nunique() > 2]
    if not cols:
        return []
    X = data[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    y = data[profile.target]
    if profile.task_type == "classification":
        mi = mutual_info_classif(X, y.astype(str), random_state=SEED)
    else:
        mi = mutual_info_regression(X, pd.to_numeric(y, errors="coerce").fillna(0), random_state=SEED)
    ranked = [c for _, c in sorted(zip(mi, cols, strict=True), reverse=True)][:4]
    out: list[dict] = []
    for c in ranked:
        v = X[c]
        if v.min() >= 0 and v.skew() > 1:
            out.append({"name": _slug(f"log_{c}"), "expression": f"log1p({_ident(c)})",
                        "rationale": f"{c} is right-skewed (skew {v.skew():.1f}); a log scale evens it out.", "source": "heuristic"})
    for a, b in itertools.combinations(ranked, 2):
        if X[b].min() >= 0:
            out.append({"name": _slug(f"{a}_per_{b}"), "expression": f"{_ident(a)} / ({_ident(b)} + 1)",
                        "rationale": f"Rate of {a} relative to {b}.", "source": "heuristic"})
        out.append({"name": _slug(f"{a}_x_{b}"), "expression": f"{_ident(a)} * {_ident(b)}",
                    "rationale": f"Interaction between {a} and {b}.", "source": "heuristic"})
    return out[:max_n]


def _with_features(profile: DatasetProfile, specs: list[dict]) -> DatasetProfile:
    p = copy.copy(profile)
    p.engineered = [{"name": s["name"], "expression": s["expression"]} for s in specs]
    return p


def run_feature_agent(
    df: pd.DataFrame,
    profile: DatasetProfile,
    metric: Metric,
    goal: str = "",
    ask_json: Callable[..., dict | None] | None = None,
    log: Callable[[str], None] = lambda _: None,
    should_cancel: Callable[[], bool] = lambda: False,
    max_rows: int = 5000,
) -> dict:
    if profile.task_type not in ("classification", "regression"):
        return {"enabled": False, "reason": "feature engineering runs for supervised tasks only", "decisions": [], "kept": []}

    proposals, source = [], "heuristic"
    if ask_json is not None:
        proposals = llm_proposals(df, profile, goal, ask_json)
        source = "llm" if proposals else "heuristic"
    if not proposals:
        proposals = heuristic_proposals(df, profile)
    log(f"Feature agent: {len(proposals)} proposal(s) from the {'LLM' if source == 'llm' else 'heuristic proposer'}")

    # Same split (same seed) as training, so validation never sees holdout rows.
    data = split(df, profile)
    X, y = data.X_train, data.y_train
    if len(X) > max_rows:
        idx = np.random.default_rng(SEED).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y[idx]
    if profile.task_type == "classification":
        cv = StratifiedKFold(n_splits=max(2, min(3, int(np.bincount(y).min()))), shuffle=True, random_state=SEED)
    else:
        cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    factory = ModelFactory(profile, y)
    probes = PROBES[profile.task_type]

    def fold_scores(specs: list[dict]) -> np.ndarray:
        prof = _with_features(profile, specs)
        per_probe = []
        for name in probes:
            res = cross_validate(_pipe(prof, factory.build(name)), X, y, cv=cv, scoring=metric.scorer, n_jobs=1, error_score="raise")
            per_probe.append(metric.sign(res["test_score"]))
        return np.mean(per_probe, axis=0)

    base = fold_scores([])
    baseline = float(base.mean())
    kept: list[dict] = []
    decisions: list[dict] = []
    seen = set(df.columns)
    for p in proposals:
        if should_cancel():
            raise Cancelled()
        d = {**p, "status": "rejected", "gain": None, "folds_improved": None}
        try:
            if p["name"] in seen:
                p["name"] = d["name"] = f"{p['name']}_fe"
            parse_expression(p["expression"], profile.features)
            values = evaluate_expression(p["expression"], X)
            if values.notna().mean() < 0.5 or values.nunique(dropna=True) < 2:
                raise UnsafeExpression("feature is constant or mostly missing")
        except (UnsafeExpression, KeyError, TypeError, ValueError) as e:
            d.update(status="invalid", reason=str(e)[:200])
            decisions.append(d)
            log(f"  x {p['name']}: invalid ({str(e)[:80]})")
            continue
        try:
            cand = fold_scores(kept + [p])
        except Exception as e:
            d.update(status="invalid", reason=f"training failed: {str(e)[:150]}")
            decisions.append(d)
            continue
        diff = cand - base if metric.greater_is_better else base - cand
        gain, wins = float(diff.mean()), int((diff > 0).sum())
        d.update(gain=round(gain, 5), folds_improved=f"{wins}/{len(diff)}",
                 score_before=round(float(base.mean()), 5), score_after=round(float(cand.mean()), 5))
        if gain > MIN_GAIN and wins > len(diff) / 2:
            d["status"] = "kept"
            kept.append({"name": p["name"], "expression": p["expression"]})
            seen.add(p["name"])
            base = cand
            log(f"  + {p['name']} = {p['expression']}  ({metric.name} {gain:+.4f}, better on {wins}/{len(diff)} folds) KEPT")
        else:
            d["reason"] = "no reliable gain" if gain <= MIN_GAIN else "gain not consistent across folds"
            log(f"  - {p['name']} = {p['expression']}  ({metric.name} {gain:+.4f}, {wins}/{len(diff)} folds) rejected")
        decisions.append(d)

    final = float(base.mean())
    log(f"Feature agent: kept {len(kept)}/{len(proposals)}; probe {metric.name} {baseline:.4f} -> {final:.4f}")
    return {
        "enabled": True,
        "source": source,
        "metric": metric.name,
        "probe_models": list(probes),
        "validation": f"paired {cv.get_n_splits()}-fold CV on the training split ({len(X)} rows); keep if mean gain > "
                      f"{MIN_GAIN} and better on most folds",
        "baseline_score": round(baseline, 5),
        "final_score": round(final, 5),
        "decisions": decisions,
        "kept": kept,
    }
