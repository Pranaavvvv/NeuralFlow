"""Feature engineering: the LLM proposes features, cross-validation decides which survive."""
import json

import pandas as pd

from backend.app import llm
from backend.app.config import FEATURE_ENGINEERING
from backend.app.ml.feature_agent import run_feature_agent
from backend.app.ml.profiling import profile_dataset
from backend.app.ml.registry import resolve_metric
from backend.app.models import PipelineState
from backend.app.paths import artifact
from backend.app.telemetry import is_cancelled, publish_event, publish_log, publish_metric

NODE = "Engineering"


def engineer_node(state: PipelineState) -> dict:
    sid = state["session_id"]
    enabled = (state.get("options") or {}).get("feature_engineering", FEATURE_ENGINEERING)
    if not enabled:
        publish_log(sid, "Feature engineering agent switched off for this run.")
        publish_event(sid, NODE, "SKIPPED", "Feature engineering disabled")
        return {"engineered_features": []}
    publish_event(sid, NODE, "STARTED", "Proposing and validating new features")
    df = pd.read_csv(state["dataset_path"])
    profile = profile_dataset(df, state.get("target_column"), state.get("task_type"))
    metric = resolve_metric(state.get("target_metric"), profile.task_type)
    report = run_feature_agent(
        df, profile, metric, goal=state.get("prompt", ""),
        ask_json=llm.ask_json if llm.get_llm() is not None else None,
        log=lambda m: publish_log(sid, m), should_cancel=lambda: is_cancelled(sid),
    )
    for d in report["decisions"]:
        publish_metric(sid, "feature_decision", d)
    with open(artifact(sid, "feature_engineering.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    publish_event(sid, NODE, "COMPLETED", f"Kept {len(report['kept'])} of {len(report['decisions'])} proposed features")
    return {"engineered_features": report["kept"]}
