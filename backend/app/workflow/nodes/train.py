"""Training nodes: supervised AutoML or clustering. Both write the same artifact set."""
import json

import joblib
import pandas as pd

from backend.app.config import ENSEMBLES, OPTUNA_TRIALS, TIME_BUDGET_S, TUNE_TOP_K
from backend.app.ml import engine
from backend.app.ml.profiling import profile_dataset
from backend.app.models import SEARCH_PRESETS, PipelineState
from backend.app.paths import artifact
from backend.app.telemetry import is_cancelled, publish_event, publish_log, publish_metric, publish_phase


def _write_json(sid: str, name: str, payload) -> None:
    with open(artifact(sid, name), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=float)


def _persist(sid: str, run: engine.SupervisedRun) -> None:
    _write_json(sid, "leaderboard.json", run.leaderboard)
    _write_json(sid, "tuning_report.json", run.tuning)
    _write_json(sid, "holdout.json", run.holdout)
    _write_json(sid, "evaluation.json", run.curves)
    _write_json(sid, "explainability.json", {
        "method": "permutation importance on holdout (original columns)",
        "features": run.importance,
        # legacy keys kept for older UI builds
        "top_features": [f["feature"] for f in run.importance[:10]],
        "importance_scores": [max(0.0, f["importance"]) for f in run.importance[:10]],
    })
    joblib.dump(run.bundle, artifact(sid, "model.joblib"))


def _run(state: PipelineState, supervised: bool) -> dict:
    sid = state["session_id"]
    df = pd.read_csv(state["dataset_path"])
    profile = profile_dataset(df, state.get("target_column"), state.get("task_type"))
    profile.engineered = list(state.get("engineered_features") or [])

    def on_stage(phase: str):
        publish_phase(sid, phase)
        publish_event(sid, phase, "STARTED", phase)

    common = dict(log=lambda m: publish_log(sid, m), should_cancel=lambda: is_cancelled(sid), on_stage=on_stage)
    if supervised:
        opts = state.get("options") or {}
        preset = SEARCH_PRESETS.get(opts.get("search", "balanced")) or \
            {"trials": OPTUNA_TRIALS, "top_k": TUNE_TOP_K, "budget_s": TIME_BUDGET_S}
        use_ensembles = opts.get("ensembles", ENSEMBLES)
        publish_log(sid, f"Search: {opts.get('search', 'balanced')} ({preset['trials']} Optuna trials on the top "
                         f"{preset['top_k']}, {preset['budget_s']:.0f}s budget), ensembles {'on' if use_ensembles else 'off'}")
        run = engine.run_supervised(df, profile, state.get("target_metric"), n_trials=preset["trials"],
                                    tune_top_k=preset["top_k"], time_budget_s=preset["budget_s"], ensembles=use_ensembles,
                                    on_entry=lambda row: publish_metric(sid, "model_scored", row), **common)
    else:
        run = engine.run_clustering(df, profile, **common)

    for row in run.leaderboard:
        publish_metric(sid, "leaderboard_row", row)
    _persist(sid, run)
    publish_event(sid, "Evaluation", "COMPLETED", f"Best: {run.tuning['model_name']}")
    return {
        "best_model_name": run.tuning["model_name"],
        "metric": run.tuning["metric"],
        "cv_score": run.tuning["cv_score"],
        "holdout": run.holdout,
    }


def train_supervised_node(state: PipelineState) -> dict:
    return _run(state, supervised=True)


def train_clustering_node(state: PipelineState) -> dict:
    return _run(state, supervised=False)
