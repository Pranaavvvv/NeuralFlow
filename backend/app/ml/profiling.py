"""Dataset profiling: column roles, task inference and data-quality warnings."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

TASKS = ("classification", "regression", "clustering")
LOW_CARDINALITY = 15
IMBALANCE_RATIO = 0.2  # minority share below which class weighting kicks in
_ID_NAME = re.compile(r"(^|_)(id|uuid|guid|key)$|^(id|index|row)$", re.IGNORECASE)


@dataclass
class DatasetProfile:
    n_rows: int
    n_cols: int
    task_type: str
    target: str | None
    numeric: list[str] = field(default_factory=list)
    categorical_low: list[str] = field(default_factory=list)
    categorical_high: list[str] = field(default_factory=list)
    datetime: list[str] = field(default_factory=list)
    text: list[str] = field(default_factory=list)
    engineered: list[dict] = field(default_factory=list)  # validated expressions from the feature agent
    dropped: dict[str, str] = field(default_factory=dict)
    missing_pct: dict[str, float] = field(default_factory=dict)
    class_balance: dict[str, float] | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def features(self) -> list[str]:
        """Raw input columns the model expects (engineered columns are derived from these)."""
        return self.numeric + self.categorical_low + self.categorical_high + self.datetime + self.text

    @property
    def is_imbalanced(self) -> bool:
        return bool(self.class_balance) and min(self.class_balance.values()) < IMBALANCE_RATIO

    def to_dict(self) -> dict:
        d = asdict(self)
        d["features"] = self.features
        return d


def _normalise_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def resolve_target(df: pd.DataFrame, hint: str | None) -> str | None:
    """Match an LLM- or user-supplied target name against real columns, tolerating case/spacing."""
    if not hint:
        return None
    if hint in df.columns:
        return hint
    wanted = _normalise_name(hint)
    for col in df.columns:
        if _normalise_name(col) == wanted:
            return col
    return None


def guess_target_from_prompt(df: pd.DataFrame, prompt: str) -> str | None:
    """Deterministic fallback when no LLM is available: pick a column the prompt mentions."""
    text = _normalise_name(prompt)
    # Prefer the longest mentioned column name so "total_charges" beats "charges".
    hits = [c for c in df.columns if _normalise_name(c) and _normalise_name(c) in text]
    if hits:
        return max(hits, key=lambda c: len(str(c)))
    return None


def infer_task(y: pd.Series, hint: str | None = None) -> str:
    """Decide classification vs regression from the target's values (the hint breaks ties)."""
    y = y.dropna()
    if y.dtype == bool or not pd.api.types.is_numeric_dtype(y):
        return "classification"
    n_unique = y.nunique()
    is_integral = np.allclose(y, np.round(y))
    if n_unique <= 2:
        return "classification"
    if is_integral and n_unique <= min(20, max(2, len(y) // 20)):
        return hint if hint in ("classification", "regression") else "classification"
    if hint == "classification" and is_integral and n_unique <= 50:
        return "classification"
    return "regression"


def _is_id_like(s: pd.Series, n_rows: int) -> bool:
    if n_rows < 20:
        return bool(_ID_NAME.search(str(s.name)))
    unique_ratio = s.nunique(dropna=True) / max(1, n_rows)
    if _ID_NAME.search(str(s.name)) and unique_ratio > 0.5:
        return True
    if not pd.api.types.is_numeric_dtype(s) and unique_ratio > 0.95:
        return True  # free-text / identifier strings
    if pd.api.types.is_integer_dtype(s) and unique_ratio == 1.0:
        diffs = s.dropna().sort_values().diff().dropna()
        return bool(len(diffs) and (diffs == 1).all())  # 0..n-1 style row counters
    return False


def _looks_like_text(s: pd.Series) -> bool:
    """Free text (reviews, descriptions, tickets): long, multi-word, mostly unique strings."""
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return False
    sample = s.dropna().astype(str).head(500)
    if len(sample) < 10:
        return False
    words = sample.str.split().str.len()
    return bool(words.mean() >= 4 and sample.str.len().mean() >= 20 and sample.nunique() / len(sample) > 0.5)


def _looks_like_datetime(s: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(s):
        return True
    if pd.api.types.is_numeric_dtype(s):
        return False
    sample = s.dropna().astype(str).head(200)
    if sample.empty or not sample.str.contains(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4}").mean() > 0.9:
        return False
    return pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean() > 0.9


LEAKAGE_THRESHOLD = 0.98


def detect_leakage(df: pd.DataFrame, target: str, prof: DatasetProfile, max_rows: int = 5000) -> dict[str, float]:
    """Flag single columns that predict the target almost perfectly on their own.

    Typical culprits are post-outcome fields ("failure_type" next to "machine_failure",
    "refund_date" next to "churned"). A shallow tree per column is scored with 3-fold CV, so a
    genuinely strong but honest feature (which still has residual error) is not flagged.
    """
    from sklearn.model_selection import cross_val_score
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    data = df.dropna(subset=[target])
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=0)
    if len(data) < 50:
        return {}
    y = data[target]
    clf = prof.task_type == "classification"
    if clf:
        y = y.astype(str)
        if y.value_counts().min() < 3:
            return {}
    else:
        y = pd.to_numeric(y, errors="coerce")
    suspects: dict[str, float] = {}
    for col in prof.features:
        if col in prof.text:
            continue
        x = data[col]
        if col in prof.numeric:
            X = x.astype(float).fillna(x.astype(float).median()).to_frame()
        else:
            X = x.astype(str).astype("category").cat.codes.to_frame()  # tree can isolate each code
        model = DecisionTreeClassifier(max_depth=6, random_state=0) if clf else DecisionTreeRegressor(max_depth=6, random_state=0)
        try:
            score = cross_val_score(model, X, y, cv=3, scoring="balanced_accuracy" if clf else "r2").mean()
        except ValueError:
            continue
        if score >= LEAKAGE_THRESHOLD:
            suspects[col] = float(score)
    return suspects


def profile_dataset(df: pd.DataFrame, target: str | None, task_hint: str | None = None) -> DatasetProfile:
    n_rows = len(df)
    if target is not None and target not in df.columns:
        raise ValueError(f"Target column '{target}' not found. Columns: {list(df.columns)}")

    task = "clustering" if target is None else infer_task(df[target], task_hint)

    prof = DatasetProfile(n_rows=n_rows, n_cols=df.shape[1], task_type=task, target=target)

    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        miss = float(s.isna().mean())
        if miss > 0:
            prof.missing_pct[col] = round(miss * 100, 2)
        if miss > 0.6:
            prof.dropped[col] = f"{miss:.0%} missing"
        elif s.nunique(dropna=True) <= 1:
            prof.dropped[col] = "constant"
        elif _looks_like_datetime(s):
            prof.datetime.append(col)
        elif _looks_like_text(s):
            prof.text.append(col)
        elif _is_id_like(s, n_rows):
            prof.dropped[col] = "identifier-like (would leak or add noise)"
        elif pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            prof.numeric.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            prof.datetime.append(col)
        elif s.nunique(dropna=True) <= LOW_CARDINALITY:
            prof.categorical_low.append(col)
        else:
            prof.categorical_high.append(col)

    if target is not None:
        for col, score in detect_leakage(df, target, prof).items():
            for bucket in (prof.numeric, prof.categorical_low, prof.categorical_high, prof.datetime):
                if col in bucket:
                    bucket.remove(col)
            prof.dropped[col] = f"suspected target leakage: predicts '{target}' alone with score {score:.3f}"
            prof.warnings.append(f"'{col}' was removed as a likely proxy for the target. Check it is known at prediction time.")

    if not prof.features:
        raise ValueError("No usable feature columns left after profiling.")

    if task == "classification":
        counts = df[target].value_counts(normalize=True)
        prof.class_balance = {str(k): round(float(v), 4) for k, v in counts.items()}
        if counts.min() < IMBALANCE_RATIO:
            prof.warnings.append(
                f"Imbalanced target: minority class is {counts.min():.1%}. Using class weights and a tuned "
                "decision threshold; prefer f1/roc_auc over accuracy."
            )
        if df[target].value_counts().min() < 2:
            prof.warnings.append("Some classes have a single example; they will be dropped.")
    if target is not None and df[target].isna().any():
        prof.warnings.append(f"{int(df[target].isna().sum())} rows with missing target will be dropped.")
    if n_rows < 100:
        prof.warnings.append(f"Only {n_rows} rows: scores will have high variance, treat them with caution.")
    return prof
