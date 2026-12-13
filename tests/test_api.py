import io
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
