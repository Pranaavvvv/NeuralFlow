"""Redis-backed behaviour (Streams replay, WebSocket, cancel flags) against an in-process fake Redis."""
import io
import json
import uuid

import fakeredis
import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient

from backend.app import main, telemetry
from backend.app.celery_app import celery_app

celery_app.conf.task_always_eager = True


@pytest.fixture
def redis_server(monkeypatch):
    server = fakeredis.FakeServer()
    monkeypatch.setattr(telemetry, "_client", fakeredis.FakeRedis(server=server, decode_responses=True))
    monkeypatch.setattr(telemetry, "_down_until", 0.0)
    monkeypatch.setattr(main, "_redis", lambda: fakeredis.aioredis.FakeRedis(server=server, decode_responses=True))
    return server


def _ws_events(client, sid):
    out = []
    with client.websocket_connect(f"/api/v1/stream/{sid}") as ws:
        while True:
            try:
                out.append(json.loads(ws.receive_text()))
            except Exception:  # server closes after the terminal phase
                break
    return out


def test_late_subscriber_gets_full_history_then_stream_closes(redis_server):
    sid = uuid.uuid4().hex
    telemetry.publish_phase(sid, "Ingestion")
    telemetry.publish_log(sid, "hello")
    telemetry.publish_phase(sid, "Completed")
    assert telemetry.memory_events(sid) == []  # went to Redis, not the fallback buffer

    events = _ws_events(TestClient(main.app), sid)
    assert [e["type"] for e in events] == ["phase", "token", "phase"]
    assert events[-1]["content"] == "Completed"


def test_cancel_flag_round_trip_and_reset(redis_server):
    sid = uuid.uuid4().hex
    assert not telemetry.is_cancelled(sid)
    telemetry.request_cancel(sid)
    assert telemetry.is_cancelled(sid)
    telemetry.publish_phase(sid, "Training")
    telemetry.reset_session(sid)
    assert not telemetry.is_cancelled(sid)
    r = fakeredis.FakeRedis(server=redis_server, decode_responses=True)
    assert r.xlen(telemetry.stream_key(sid)) == 0


def test_run_events_are_ordered_from_queued_to_completed(redis_server, churn_df):
    client = TestClient(main.app)
    sid = uuid.uuid4().hex
    buf = io.BytesIO(churn_df.to_csv(index=False).encode())
    assert client.post(f"/api/v1/upload/{sid}", files={"file": ("d.csv", buf, "text/csv")}).status_code == 200
    assert client.get("/health").json()["redis"] is True

    r = client.post("/api/v1/orchestrate", json={"prompt": "predict churn", "session_id": sid})
    assert r.status_code == 202

    phases = [e["content"] for e in _ws_events(client, sid) if e["type"] == "phase"]
    assert phases[0] == "Queued" and phases[-1] == "Completed"
    order = ["Queued", "Ingestion", "Profiling", "Training", "Tuning", "Evaluation", "Reporting", "Completed"]
    assert [p for p in order if p in phases] == order
    assert [phases.index(p) for p in order] == sorted(phases.index(p) for p in order)
