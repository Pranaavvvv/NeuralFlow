from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field


class PipelineState(TypedDict, total=False):
    session_id: str
    prompt: str
    target_metric: str | None
    target_hint: str | None

    # Ingestion (with self-correcting retries for LLM-generated data)
    dataset_path: str | None
    generation_attempts: int
    generation_feedback: str | None
    data_source: str | None  # "upload" | "synthetic"

    # Profiling
    task_type: str | None  # classification | regression | clustering
    target_column: str | None
    intent_source: str | None  # "llm" | "heuristic" | "user"
    profile: dict[str, Any]

    # Feature engineering agent
    engineered_features: list[dict[str, str]]

    # Training results
    best_model_name: str | None
    metric: str | None
    cv_score: float | None
    holdout: dict[str, Any]
    n_rows: int

    # Meta
    options: dict[str, Any]
    started_at: float
    current_phase: str
    error: str | None
    failed_node: str | None
    cancelled: bool


SEARCH_PRESETS = {
    # optuna trials, models tuned, total time budget (s)
    "quick": {"trials": 8, "top_k": 1, "budget_s": 300},
    "balanced": None,  # the server defaults (OPTUNA_TRIALS, TUNE_TOP_K, TIME_BUDGET_S)
    "thorough": {"trials": 60, "top_k": 3, "budget_s": 1800},
}


class RunOptions(BaseModel):
    feature_engineering: bool = Field(default=True, description="Run the feature-engineering agent")
    ensembles: bool = Field(default=True, description="Try voting / stacking ensembles of the top 3 models")
    search: Literal["quick", "balanced", "thorough"] = Field(default="balanced", description="Tuning depth")


class OrchestrateRequest(BaseModel):
    prompt: str = Field(min_length=3, max_length=4000)
    target_metric: str | None = Field(
        default=None, description="accuracy | balanced_accuracy | f1 | roc_auc | r2 | rmse | mae (auto if omitted)"
    )
    target_column: str | None = Field(default=None, description="Skip intent detection and use this column")
    session_id: str | None = None
    options: RunOptions = Field(default_factory=RunOptions)


class PredictRequest(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=10_000)
    log: bool = Field(default=True, description="Record the rows for drift monitoring")


class ExplainRequest(BaseModel):
    row: dict[str, Any]
    narrative: bool = Field(default=True, description="Add a plain-English summary (LLM-polished when available)")


class WhatIfRequest(BaseModel):
    row: dict[str, Any]
    feature: str


class ThresholdRequest(BaseModel):
    threshold: float | None = Field(ge=0.01, le=0.99, description="null restores the tuned threshold")


# Phases streamed to the UI, in order. Terminal states: Completed | Failed | Cancelled.
PHASES = ["Queued", "Ingestion", "Profiling", "Engineering", "Training", "Tuning", "Evaluation", "Reporting", "Completed"]
