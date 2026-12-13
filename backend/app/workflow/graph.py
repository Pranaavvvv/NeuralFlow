"""LangGraph orchestration.

    ingest ──(retry with error feedback, up to N)──┐
      │  ▲───────────────────────────────────────────┘
      ▼
    profile_data ──► engineer ──► train_supervised ─┐
       └────────────────────────► train_clustering ─┴─► report ──► finalize ──► END
       (any node: exception or user cancel ──► halt ──► END)

Every node is wrapped so that an exception, or a user cancel, routes to a single terminal
handler that records the outcome in the DB and on the event stream. No run is ever left
"running" in the registry.
"""
from __future__ import annotations

import time
import traceback
from collections.abc import Callable

from langgraph.graph import END, StateGraph

from backend.app.config import MAX_GENERATION_ATTEMPTS
from backend.app.database import update_experiment
from backend.app.logger import get_logger
from backend.app.ml.engine import Cancelled
from backend.app.models import PipelineState
from backend.app.telemetry import is_cancelled, publish_event, publish_log, publish_phase
from backend.app.workflow.nodes.engineer import engineer_node
from backend.app.workflow.nodes.ingest import ingest_node
from backend.app.workflow.nodes.profile import profile_node
from backend.app.workflow.nodes.report import finalize_node, report_node
from backend.app.workflow.nodes.train import train_clustering_node, train_supervised_node

logger = get_logger(__name__)

Node = Callable[[PipelineState], dict]


def guarded(name: str, phase: str | None, fn: Node) -> Node:
    def run(state: PipelineState) -> dict:
        sid = state["session_id"]
        if is_cancelled(sid):
            return {"cancelled": True, "failed_node": name}
        if phase:
            publish_phase(sid, phase)
        try:
            return fn(state)
        except Cancelled:
            return {"cancelled": True, "failed_node": name}
        except Exception as e:
            logger.error(f"{name} failed: {e}\n{traceback.format_exc()}")
            publish_log(sid, f"{name} failed: {type(e).__name__}: {e}")
            return {"error": f"{type(e).__name__}: {e}", "failed_node": name}

    run.__name__ = name
    return run


def _halted(state: PipelineState) -> bool:
    return bool(state.get("error") or state.get("cancelled"))


def after_ingest(state: PipelineState) -> str:
    if _halted(state):
        return "halt"
    if state.get("dataset_path"):
        return "profile"
    if state.get("generation_attempts", 0) < MAX_GENERATION_ATTEMPTS:
        return "retry"
    return "give_up"


def after_profile(state: PipelineState) -> str:
    if _halted(state):
        return "halt"
    return "clustering" if state.get("task_type") == "clustering" else "supervised"


def next_or_halt(nxt: str) -> Callable[[PipelineState], str]:
    return lambda state: "halt" if _halted(state) else nxt


def halt_node(state: PipelineState) -> dict:
    sid = state["session_id"]
    duration = round(time.time() - state.get("started_at", time.time()), 1)
    if state.get("cancelled"):
        publish_event(sid, "System", "CANCELLED", f"Stopped by user during {state.get('failed_node')}")
        publish_phase(sid, "Cancelled")
        update_experiment(sid, status="cancelled", duration_s=duration)
        return {"current_phase": "Cancelled"}
    error = state.get("error") or (
        f"Could not generate a usable dataset after {state.get('generation_attempts')} attempts: "
        f"{(state.get('generation_feedback') or '')[:300]}"
    )
    publish_event(sid, state.get("failed_node") or "System", "FAILED", error)
    publish_phase(sid, "Failed")
    update_experiment(sid, status="failed", error=error[:2000], duration_s=duration)
    return {"current_phase": "Failed", "error": error}


def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("ingest", guarded("Ingestion", "Ingestion", ingest_node))
    g.add_node("profile_data", guarded("Profiling", "Profiling", profile_node))
    g.add_node("engineer", guarded("Engineering", "Engineering", engineer_node))
    g.add_node("train_supervised", guarded("Training", None, train_supervised_node))
    g.add_node("train_clustering", guarded("Training", None, train_clustering_node))
    g.add_node("report", guarded("Reporting", "Reporting", report_node))
    g.add_node("finalize", guarded("Finalize", None, finalize_node))
    g.add_node("halt", halt_node)

    g.set_entry_point("ingest")
    g.add_conditional_edges("ingest", after_ingest,
                            {"profile": "profile_data", "retry": "ingest", "give_up": "halt", "halt": "halt"})
    g.add_conditional_edges("profile_data", after_profile,
                            {"supervised": "engineer", "clustering": "train_clustering", "halt": "halt"})
    g.add_conditional_edges("engineer", next_or_halt("train"), {"train": "train_supervised", "halt": "halt"})
    for trainer in ("train_supervised", "train_clustering"):
        g.add_conditional_edges(trainer, next_or_halt("report"), {"report": "report", "halt": "halt"})
    g.add_conditional_edges("report", next_or_halt("finalize"), {"finalize": "finalize", "halt": "halt"})
    g.add_conditional_edges("finalize", next_or_halt("done"), {"done": END, "halt": "halt"})
    g.add_edge("halt", END)
    return g.compile()


graph = build_graph()


def run_pipeline(session_id: str, prompt: str, target_metric: str | None = None,
                 target_column: str | None = None, options: dict | None = None) -> dict:
    started = time.time()
    update_experiment(session_id, status="running")
    publish_event(session_id, "System", "STARTED", "Pipeline started")
    state = graph.invoke(
        {"session_id": session_id, "prompt": prompt, "target_metric": target_metric,
         "target_hint": target_column, "generation_attempts": 0, "started_at": started, "options": options or {}},
        {"recursion_limit": 25},
    )
    if state.get("current_phase") == "Completed":
        update_experiment(session_id, duration_s=round(time.time() - started, 1))
        publish_phase(session_id, "Completed")
        publish_event(session_id, "System", "COMPLETED", f"Finished in {time.time() - started:.0f}s")
    return state
