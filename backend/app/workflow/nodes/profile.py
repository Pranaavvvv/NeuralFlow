"""Profiling: work out what to predict (LLM intent with a heuristic fallback) and profile the columns."""
import json

import pandas as pd

from backend.app import llm
from backend.app.ml.profiling import guess_target_from_prompt, profile_dataset, resolve_target
from backend.app.models import PipelineState
from backend.app.paths import artifact
from backend.app.telemetry import publish_event, publish_log

NODE = "Profiling"
_UNSUPERVISED_WORDS = ("cluster", "segment", "group similar", "unsupervised", "personas")

INTENT_PROMPT = """User goal: "{prompt}"
Dataset columns (with dtype and 3 example values):
{columns}

Which column should be predicted? Reply with JSON only:
{{"task_type": "classification" | "regression" | "clustering", "target_column": "<exact column name>" | null,
  "reason": "<one sentence>"}}
Use "clustering" with a null target only when the user wants segments/groups rather than a prediction."""


def _describe_columns(df: pd.DataFrame) -> str:
    lines = []
    for c in df.columns[:60]:
        sample = ", ".join(map(str, df[c].dropna().unique()[:3]))
        lines.append(f"- {c} ({df[c].dtype}): {sample}")
    return "\n".join(lines)


def detect_intent(df: pd.DataFrame, prompt: str, target_hint: str | None) -> tuple[str | None, str | None, str]:
    """Returns (target, task_hint, source). User-specified target > LLM > keyword heuristic."""
    if target_hint:
        target = resolve_target(df, target_hint)
        if target is None:
            raise ValueError(f"Requested target column '{target_hint}' is not in the dataset.")
        return target, None, "user"

    answer = llm.ask_json(INTENT_PROMPT.format(prompt=prompt, columns=_describe_columns(df)))
    if answer:
        task = str(answer.get("task_type", "")).lower()
        if task == "clustering":
            return None, "clustering", "llm"
        target = resolve_target(df, answer.get("target_column"))
        if target is not None:
            return target, task if task in ("classification", "regression") else None, "llm"

    lowered = prompt.lower()
    if any(w in lowered for w in _UNSUPERVISED_WORDS):
        return None, "clustering", "heuristic"
    target = guess_target_from_prompt(df, prompt) or df.columns[-1]
    return target, None, "heuristic"


def profile_node(state: PipelineState) -> dict:
    sid = state["session_id"]
    publish_event(sid, NODE, "STARTED", "Detecting task and profiling columns")
    df = pd.read_csv(state["dataset_path"])
    publish_log(sid, f"Loaded {len(df):,} rows x {df.shape[1]} columns.")

    target, task_hint, source = detect_intent(df, state["prompt"], state.get("target_hint"))
    profile = profile_dataset(df, target, task_hint)

    publish_log(sid, f"Task: {profile.task_type} | target: {profile.target} (chosen by {source})")
    publish_log(sid, f"Features: {len(profile.numeric)} numeric, {len(profile.categorical_low)} categorical, "
                     f"{len(profile.categorical_high)} high-cardinality, {len(profile.datetime)} date, "
                     f"{len(profile.text)} free-text")
    for col, why in profile.dropped.items():
        publish_log(sid, f"Dropped '{col}': {why}")
    for w in profile.warnings:
        publish_log(sid, f"WARNING: {w}")

    with open(artifact(sid, "profile.json"), "w", encoding="utf-8") as f:
        json.dump(profile.to_dict() | {"intent_source": source}, f, indent=2)
    publish_event(sid, NODE, "COMPLETED", f"{profile.task_type} on '{profile.target}'")
    return {
        "task_type": profile.task_type,
        "target_column": profile.target,
        "intent_source": source,
        "profile": profile.to_dict(),
        "n_rows": len(df),
    }
