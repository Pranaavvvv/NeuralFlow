import io
import json
import uuid

import pytest
from fastapi.testclient import TestClient

from backend.app.celery_app import celery_app
from backend.app.main import app

celery_app.conf.task_always_eager = True  # run the pipeline inline instead of via a broker


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def _upload(client, df, name="data.csv"):
    sid = uuid.uuid4().hex
    buf = io.BytesIO(df.to_csv(index=False).encode())
    return sid, client.post(f"/api/v1/upload/{sid}", files={"file": (name, buf, "text/csv")})


def test_health_reports_degraded_without_redis(client):
    body = client.get("/health").json()
    assert body["redis"] is False and body["status"] == "degraded"


def test_rejects_path_traversal_session_ids(client):
    assert client.get("/api/v1/leaderboard/..%2F..%2Fetc").status_code in (400, 404)
    assert client.get("/api/v1/leaderboard/bad.id").status_code == 400


def test_upload_validation(client, churn_df):
    _, r = _upload(client, churn_df, "data.txt")
    assert r.status_code == 415
    _, r = _upload(client, churn_df.head(3))
    assert r.status_code == 422


def test_orchestrate_validates_metric(client):
    r = client.post("/api/v1/orchestrate", json={"prompt": "predict churn", "target_metric": "bogus"})
    assert r.status_code == 422


def test_full_flow_upload_train_inspect_predict(client, churn_df):
    sid, r = _upload(client, churn_df)
    assert r.status_code == 200 and "Churn" in r.json()["columns"]

    r = client.post("/api/v1/orchestrate", json={"prompt": "predict churn", "session_id": sid, "target_metric": "roc_auc"})
    assert r.status_code == 202

    detail = client.get(f"/api/v1/experiments/{sid}").json()
    assert detail["experiment"]["status"] == "completed"
    assert detail["profile"]["target"] == "Churn"
    assert detail["tuning"]["metric"] == "roc_auc"

    board = client.get(f"/api/v1/leaderboard/{sid}").json()
    assert board[0]["status"] == "ok" and "cv_std" in board[0]

    insights = client.get(f"/api/v1/insights/{sid}").json()
    assert insights and insights[0]["width"] == "100%"

    schema = client.get(f"/api/v1/predict/{sid}/schema").json()
    assert schema["target"] == "Churn"
    pred = client.post(f"/api/v1/predict/{sid}", json={"rows": [{"age": 30, "plan": "basic", "monthly_charge": 80}]})
    assert pred.status_code == 200 and pred.json()["predictions"][0] in ("Yes", "No")

    assert client.get(f"/api/v1/download/model/{sid}").status_code == 200
    assert client.get(f"/api/v1/download/artifacts/{sid}").status_code == 200
    assert "Model card" in client.get(f"/api/v1/recommendation/{sid}").json()["markdown"]
    assert any(m["id"] == sid for m in client.get("/api/v1/models").json())
    assert [e["content"] for e in client.get(f"/api/v1/events/{sid}").json() if e["type"] == "phase"][-1] == "Completed"

    assert client.post(f"/api/v1/stop/{sid}").json()["message"].startswith("Experiment already")
    assert client.delete(f"/api/v1/experiments/{sid}").status_code == 200
    assert client.get(f"/api/v1/experiments/{sid}").status_code == 404
    assert client.post(f"/api/v1/predict/{sid}", json={"rows": [{}]}).status_code == 404


def _train(client, df, prompt, **extra):
    sid, r = _upload(client, df)
    assert r.status_code == 200
    r = client.post("/api/v1/orchestrate", json={"prompt": prompt, "session_id": sid, **extra})
    assert r.status_code == 202
    assert client.get(f"/api/v1/experiments/{sid}").json()["experiment"]["status"] == "completed"
    return sid


def test_insight_serving_and_monitoring_endpoints(client, churn_df, regression_df):
    sid = _train(client, churn_df, "predict churn")
    res = client.get(f"/api/v1/results/{sid}").json()
    assert res["feature_engineering"]["enabled"] is True
    assert res["evaluation"]["kind"] == "classification" and res["evaluation"]["roc"]
    assert res["schema"]["plan"]["kind"] == "categorical" and res["serving"]["classes"] == ["No", "Yes"]
    phases = [e["content"] for e in client.get(f"/api/v1/events/{sid}").json() if e["type"] == "phase"]
    assert phases.index("Profiling") < phases.index("Engineering") < phases.index("Training")

    row = {"age": 25, "plan": "basic", "monthly_charge": 90}
    exp = client.post(f"/api/v1/explain/{sid}", json={"row": row}).json()
    assert exp["prediction"] in ("Yes", "No") and exp["narrative_source"] == "template"
    assert {c["feature"] for c in exp["contributions"]} == {"age", "plan", "monthly_charge"}
    wi = client.post(f"/api/v1/whatif/{sid}", json={"row": row, "feature": "age"}).json()
    assert len(wi["points"]) > 5
    assert client.post(f"/api/v1/whatif/{sid}", json={"row": row, "feature": "nope"}).status_code == 422

    # threshold override is applied to /predict and can be reset
    assert client.put(f"/api/v1/threshold/{sid}", json={"threshold": 0.99}).json()["active"] == 0.99
    pred = client.post(f"/api/v1/predict/{sid}", json={"rows": [row], "log": False}).json()
    assert pred["threshold"] == 0.99
    assert client.put(f"/api/v1/threshold/{sid}", json={"threshold": None}).json()["active"] == \
        client.get(f"/api/v1/threshold/{sid}").json()["tuned"]

    # drift: not enough traffic -> 404/422, then real traffic, then an uploaded shifted batch
    assert client.get(f"/api/v1/drift/{sid}").status_code == 404
    rows = json.loads(churn_df.drop(columns=["Churn"]).head(60).to_json(orient="records"))  # NaN -> null
    client.post(f"/api/v1/predict/{sid}", json={"rows": rows})
    traffic = client.get(f"/api/v1/drift/{sid}").json()
    assert traffic["n_rows"] == 60 and traffic["source"] == "served traffic"
    shifted = churn_df.drop(columns=["Churn"]).assign(monthly_charge=lambda d: d["monthly_charge"] * 3)
    buf = io.BytesIO(shifted.to_csv(index=False).encode())
    batch = client.post(f"/api/v1/drift/{sid}", files={"file": ("week.csv", buf, "text/csv")}).json()
    assert batch["status"] == "major" and batch["features"][0]["feature"] == "monthly_charge"

    export = client.get(f"/api/v1/export/{sid}")
    assert export.status_code == 200 and export.headers["content-type"] == "application/zip"

    sid2 = _train(client, regression_df, "predict price")
    cmp = client.get(f"/api/v1/compare?ids={sid},{sid2}").json()
    assert [c["task_type"] for c in cmp] == ["classification", "regression"]
    assert cmp[1]["holdout"]["r2"] > 0.8
    assert client.get(f"/api/v1/compare?ids={sid}").status_code == 422
    assert client.put(f"/api/v1/threshold/{sid2}", json={"threshold": 0.5}).status_code == 422


def test_run_options_switch_off_agent_and_ensembles(client, regression_df):
    sid = _train(client, regression_df, "predict price",
                 options={"feature_engineering": False, "ensembles": False, "search": "quick"})
    res = client.get(f"/api/v1/results/{sid}").json()
    assert res["config"]["options"] == {"feature_engineering": False, "ensembles": False, "search": "quick"}
    assert res["feature_engineering"] is None and res["tuning"]["ensembles"] == []
    events = client.get(f"/api/v1/events/{sid}").json()
    scored = [e["payload"] for e in events if e["type"] == "metric" and e["name"] == "model_scored"]
    assert scored and scored[-1]["index"] == scored[-1]["total"]  # live leaderboard rows, one per model
    assert any("Search: quick" in e.get("content", "") for e in events)
    bad = client.post("/api/v1/orchestrate", json={"prompt": "x y z", "options": {"search": "forever"}})
    assert bad.status_code == 422


def test_bundled_samples_load_like_an_upload(client):
    samples = client.get("/api/v1/samples").json()
    assert {s["id"] for s in samples} == {"telco-churn", "predictive-maintenance"}
    sid = uuid.uuid4().hex
    r = client.post(f"/api/v1/samples/telco-churn/load/{sid}").json()
    assert r["target"] == "churn" and "churn" in r["columns"]
    assert client.get(f"/api/v1/dataset/preview/{sid}?rows=3").json()["rows"]
    assert client.post(f"/api/v1/samples/nope/load/{sid}").status_code == 404
