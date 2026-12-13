import os
import uuid

import pandas as pd

from backend.app import llm, telemetry
from backend.app.database import create_experiment, get_experiment
from backend.app.paths import artifact, raw_dataset
from backend.app.workflow import graph as graph_mod


def _session(df: pd.DataFrame | None = None) -> str:
    sid = uuid.uuid4().hex
    create_experiment(sid, "test", "auto")
    if df is not None:
        os.makedirs(os.path.dirname(raw_dataset(sid)), exist_ok=True)
        df.to_csv(raw_dataset(sid), index=False)
    return sid


def _phases(sid):
    return [e["content"] for e in telemetry.memory_events(sid) if e["type"] == "phase"]


def test_full_run_completes_and_registers_everything(churn_df):
    sid = _session(churn_df)
    state = graph_mod.run_pipeline(sid, "predict churn for each customer", "f1")
    assert state["current_phase"] == "Completed"
    exp = get_experiment(sid)
    assert exp["status"] == "completed" and exp["target_column"] == "Churn" and exp["metric"] == "f1"
    assert 0 < exp["holdout_score"] <= 1 and exp["duration_s"] > 0
    for name in ("model.joblib", "leaderboard.json", "profile.json", "holdout.json", "model_card.md",
                 "recommendation.md", "experiment_artifacts.zip"):
        assert os.path.exists(artifact(sid, name)), name
    phases = _phases(sid)
    assert phases.index("Profiling") < phases.index("Training") < phases.index("Tuning")
    assert phases[-1] == "Completed"


def test_node_failure_routes_to_halt_and_marks_experiment_failed(churn_df):
    sid = _session(churn_df)
    state = graph_mod.run_pipeline(sid, "predict it", target_column="no_such_column")
    assert state["current_phase"] == "Failed"
    exp = get_experiment(sid)
    assert exp["status"] == "failed" and "no_such_column" in exp["error"]
    assert _phases(sid)[-1] == "Failed"


def test_cancel_flag_stops_the_run(churn_df):
    sid = _session(churn_df)
    telemetry.request_cancel(sid)
    state = graph_mod.run_pipeline(sid, "predict churn")
    assert state["current_phase"] == "Cancelled"
    assert get_experiment(sid)["status"] == "cancelled"


def test_no_upload_and_no_llm_fails_with_actionable_message():
    sid = _session()
    graph_mod.run_pipeline(sid, "predict house prices")
    exp = get_experiment(sid)
    assert exp["status"] == "failed" and "OPENROUTER_API_KEY" in exp["error"]


def test_generation_self_corrects_using_error_feedback(monkeypatch):
    prompts = []
    bad = "```python\nimport os\ndf = None\n```"
    good = """```python
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
n = 400
df = pd.DataFrame({"sqft": rng.normal(1500, 300, n), "rooms": rng.integers(1, 6, n),
                   "city": rng.choice(["x", "y"], n), "age": rng.integers(0, 50, n)})
df["price"] = 100 * df["sqft"] + 5000 * df["rooms"] + rng.normal(0, 1e4, n)
```"""

    def fake_ask(prompt, max_tokens=1000):
        if "data engineer" in prompt:
            prompts.append(prompt)
            return bad if len(prompts) == 1 else good
        return None  # intent + summary fall back to heuristics

    monkeypatch.setattr(llm, "ask", fake_ask)
    sid = _session()
    state = graph_mod.run_pipeline(sid, "predict house price")
    assert state["current_phase"] == "Completed", state.get("error")
    assert len(prompts) == 2
    assert "rejected by sandbox" in prompts[1]  # the error was fed back into the retry prompt
    assert get_experiment(sid)["target_column"] == "price"
