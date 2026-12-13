import numpy as np
import pandas as pd

from backend.app.ml.feature_agent import heuristic_proposals, run_feature_agent
from backend.app.ml.profiling import profile_dataset
from backend.app.ml.registry import resolve_metric


def _ratio_df(n=600):
    """The target depends on a ratio that neither column shows on its own."""
    rng = np.random.default_rng(7)
    spend, visits = rng.uniform(10, 1000, n), rng.uniform(1, 100, n)
    noise = rng.normal(size=n)
    y = np.where(spend / (visits + 1) > np.median(spend / (visits + 1)), "high", "low")
    flip = rng.random(n) < 0.05
    y[flip] = np.where(y[flip] == "high", "low", "high")
    return pd.DataFrame({"spend": spend, "visits": visits, "noise": noise, "segment": y})


def test_agent_keeps_a_helpful_feature_and_logs_every_decision():
    df = _ratio_df()
    prof = profile_dataset(df, "segment")
    report = run_feature_agent(df, prof, resolve_metric("f1", "classification"))
    kept = {k["expression"] for k in report["kept"]}
    assert "spend / (visits + 1)" in kept
    assert report["final_score"] > report["baseline_score"]
    assert len(report["decisions"]) == len(heuristic_proposals(df, prof))
    assert all(d["status"] in ("kept", "rejected", "invalid") for d in report["decisions"])


def test_llm_proposals_are_sandboxed_and_cannot_use_the_target():
    df = _ratio_df(300)
    prof = profile_dataset(df, "segment")

    def fake_llm(prompt, max_tokens=0):
        assert "segment" in prompt  # the agent tells the LLM what the target is
        return {"features": [
            {"name": "leak", "expression": "segment == 'high'", "rationale": "cheating"},
            {"name": "evil", "expression": "__import__('os').getcwd()", "rationale": ""},
            {"name": "ratio", "expression": "spend / (visits + 1)", "rationale": "spend per visit"},
        ]}

    report = run_feature_agent(df, prof, resolve_metric("f1", "classification"), ask_json=fake_llm)
    status = {d["name"]: d["status"] for d in report["decisions"]}
    assert report["source"] == "llm"
    assert status["leak"] == "invalid" and status["evil"] == "invalid"
    assert status["ratio"] == "kept"


def test_agent_skips_clustering():
    df = _ratio_df(100).drop(columns="segment")
    prof = profile_dataset(df, None)
    assert run_feature_agent(df, prof, resolve_metric(None, "regression"))["enabled"] is False
