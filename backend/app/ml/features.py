"""Picklable feature transformers used inside the model pipeline.

Everything here ends up inside ``model.joblib``, so it must live at module level and depend only
on numpy / pandas / sklearn. The one-click export copies this file next to the model.
"""
from __future__ import annotations

import ast
import operator

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# --------------------------------------------------------------------------- dates


class DateFeatures(BaseEstimator, TransformerMixin):
    """Expand date/time columns into calendar features (year, month, day of week, hour, ...).

    ``elapsed_days`` is measured from the earliest date seen during ``fit``, so it is stable at
    prediction time. Unparseable values become NaN and are imputed by the next pipeline step.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.origin_ = {}
        self.has_time_ = {}
        for c in self.columns_:
            d = _to_datetime(X[c])
            self.origin_[c] = d.min() if d.notna().any() else pd.Timestamp("1970-01-01")
            self.has_time_[c] = bool(d.notna().any() and (d.dt.hour.fillna(0) != 0).any())
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = {}
        for c in self.columns_:
            d = _to_datetime(X[c])
            out[f"{c}__year"] = d.dt.year
            out[f"{c}__month"] = d.dt.month
            out[f"{c}__dayofweek"] = d.dt.dayofweek
            out[f"{c}__is_weekend"] = (d.dt.dayofweek >= 5).astype(float).where(d.notna())
            out[f"{c}__elapsed_days"] = (d - self.origin_[c]).dt.total_seconds() / 86400
            if self.has_time_[c]:
                out[f"{c}__hour"] = d.dt.hour
        return pd.DataFrame(out, index=X.index).astype(float).to_numpy()

    def get_feature_names_out(self, input_features=None):
        names = []
        for c in self.columns_:
            names += [f"{c}__{p}" for p in ("year", "month", "dayofweek", "is_weekend", "elapsed_days")]
            if self.has_time_[c]:
                names.append(f"{c}__hour")
        return np.array(names, dtype=object)


def _to_datetime(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, errors="coerce", format="mixed")
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_convert(None)
    return d


def fill_text(x):
    """1-D text column -> clean list of strings for TfidfVectorizer."""
    return pd.Series(np.asarray(x).ravel()).fillna("").astype(str).tolist()


# --------------------------------------------------------------------------- engineered expressions


class UnsafeExpression(ValueError):
    pass


_BINOPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
}
_CMPOPS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
    ast.Gt: operator.gt, ast.GtE: operator.ge,
}


def _num(v):
    if isinstance(v, pd.Series):
        if pd.api.types.is_numeric_dtype(v) or pd.api.types.is_bool_dtype(v):
            return v.astype(float)
        return pd.to_numeric(v, errors="coerce")
    return v


_FUNCS = {
    "log1p": lambda a: np.log1p(np.clip(_num(a), 0, None)),
    "log": lambda a: np.log(np.clip(_num(a), 1e-12, None)),
    "sqrt": lambda a: np.sqrt(np.clip(_num(a), 0, None)),
    "abs": lambda a: np.abs(_num(a)),
    "square": lambda a: _num(a) ** 2,
    "clip": lambda a, lo, hi: np.clip(_num(a), lo, hi),
    "where": lambda c, a, b: pd.Series(np.where(_num(c).fillna(0).astype(bool), _num(a), _num(b))),
    "minimum": lambda a, b: np.minimum(_num(a), _num(b)),
    "maximum": lambda a, b: np.maximum(_num(a), _num(b)),
    "is_missing": lambda a: a.isna().astype(float) if isinstance(a, pd.Series) else float(a is None),
}
MAX_EXPRESSION_LENGTH = 300


def parse_expression(expr: str, columns: list[str]) -> ast.Expression:
    """Parse and validate an engineered-feature expression against an allow-list.

    Allowed: column names (or ``col("name with spaces")``), numbers, string literals for comparisons,
    + - * / ** % //, comparisons, and/or/not, and a handful of numpy-style functions.
    Anything else (attributes, subscripts, lambdas, comprehensions, unknown names) is rejected.
    """
    if not isinstance(expr, str) or not expr.strip() or len(expr) > MAX_EXPRESSION_LENGTH:
        raise UnsafeExpression("expression must be a non-empty string under 300 characters")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as e:
        raise UnsafeExpression(f"syntax error: {e.msg}") from e
    cols = set(columns)
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.Load, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd)):
            continue
        if isinstance(node, (ast.BinOp,)) and type(node.op) in _BINOPS:
            continue
        if type(node) in _BINOPS or type(node) in _CMPOPS:
            continue
        if isinstance(node, (ast.UnaryOp, ast.BoolOp)):
            continue
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or type(node.ops[0]) not in _CMPOPS:
                raise UnsafeExpression("only single comparisons are allowed")
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, bool)) or (isinstance(node.value, str) and len(node.value) > 100):
                raise UnsafeExpression("unsupported constant")
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise UnsafeExpression("only plain function calls are allowed")
            if node.func.id == "col":
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant) or node.args[0].value not in cols:
                    raise UnsafeExpression("col() needs one existing column name")
                used.add(node.args[0].value)
            elif node.func.id not in _FUNCS:
                raise UnsafeExpression(f"function '{node.func.id}' is not allowed")
            continue
        if isinstance(node, ast.Name):
            if node.id in _FUNCS or node.id == "col":
                continue
            if node.id not in cols:
                raise UnsafeExpression(f"unknown column '{node.id}'")
            used.add(node.id)
            continue
        raise UnsafeExpression(f"'{type(node).__name__}' is not allowed")
    if not used:
        raise UnsafeExpression("expression must use at least one column")
    return tree


def evaluate_expression(expr: str, df: pd.DataFrame) -> pd.Series:
    tree = parse_expression(expr, list(df.columns))

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return df[node.id]
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](_num(ev(node.left)), _num(ev(node.right)))
        if isinstance(node, ast.UnaryOp):
            v = _num(ev(node.operand))
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.Not):
                return (v == 0).astype(float) if isinstance(v, pd.Series) else float(not v)
            return v
        if isinstance(node, ast.BoolOp):
            vals = []
            for v in node.values:
                r = ev(v)
                vals.append(_num(r).fillna(0).astype(bool) if isinstance(r, pd.Series) else bool(r))
            out = vals[0]
            for v in vals[1:]:
                out = (out & v) if isinstance(node.op, ast.And) else (out | v)
            return out
        if isinstance(node, ast.Compare):
            left, right = ev(node.left), ev(node.comparators[0])
            if isinstance(right, str) or isinstance(left, str):
                left = left.astype(str) if isinstance(left, pd.Series) else left
                right = right.astype(str) if isinstance(right, pd.Series) else right
            else:
                left, right = _num(left), _num(right)
            return _CMPOPS[type(node.ops[0])](left, right)
        if isinstance(node, ast.Call):
            if node.func.id == "col":
                return df[node.args[0].value]
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise UnsafeExpression(type(node).__name__)  # unreachable after validation

    with np.errstate(all="ignore"):
        result = ev(tree)
    if not isinstance(result, pd.Series):
        result = pd.Series(result, index=df.index)
    result = _num(result).astype(float).replace([np.inf, -np.inf], np.nan)
    result.index = df.index
    return result


class ExpressionFeatures(BaseEstimator, TransformerMixin):
    """Append engineered columns (validated expressions over the raw columns) to a DataFrame."""

    def __init__(self, specs: list[dict] | None = None):
        self.specs = specs

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for spec in self.specs or []:
            X[spec["name"]] = evaluate_expression(spec["expression"], X)
        return X
