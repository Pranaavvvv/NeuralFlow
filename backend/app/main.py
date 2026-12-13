import asyncio
import json
import os
import shutil
import uuid
from functools import lru_cache

import joblib
import pandas as pd
import psutil
import redis.asyncio as aioredis
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from backend.app import telemetry
from backend.app.celery_app import celery_app, run_orchestration_task
from backend.app.config import CORS_ORIGINS, MAX_UPLOAD_MB, OPENROUTER_API_KEY, REDIS_URL
from backend.app.database import (
    create_experiment,
    delete_experiment,
    delete_model,
    get_experiment,
    list_experiments,
    list_models,
    update_experiment,
)
from backend.app.ml.registry import METRICS
from backend.app.models import PHASES, OrchestrateRequest, PredictRequest
from backend.app.paths import InvalidSessionId, artifact, check_session_id, raw_dataset, session_dir

VERSION = "2.0.0"
TERMINAL_PHASES = {"Completed", "Failed", "Cancelled"}

app = FastAPI(
    title="NeuralFlow",
    version=VERSION,
    description="Autonomous AutoML orchestrator: LangGraph agents + leakage-free sklearn pipelines + Optuna.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(InvalidSessionId)
async def _bad_session(_: Request, exc: InvalidSessionId):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


def _read_json(session_id: str, name: str):
    path = artifact(session_id, name)
    if not os.path.exists(path):
        raise HTTPException(404, f"{name} not available yet for this experiment")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _redis() -> aioredis.Redis:
    return aioredis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=1)


# --------------------------------------------------------------------------- health / system

@app.get("/health")
async def health():
    r = _redis()
    try:
        await r.ping()
        redis_ok = True
    except Exception:
        redis_ok = False
    finally:
        await r.aclose()
    return {"status": "ok" if redis_ok else "degraded", "redis": redis_ok, "version": VERSION}


@app.get("/api/v1/system/config")
async def get_system_config():
    return {
        "project": "NeuralFlow",
        "version": VERSION,
        "llm_enabled": bool(OPENROUTER_API_KEY),
        "metrics": {name: list(m.tasks) for name, m in METRICS.items()},
        "phases": PHASES,
    }


@app.get("/api/v1/infrastructure/metrics")
async def get_infrastructure_metrics():
    """Real numbers only: host load, live Celery workers and queue depth."""
    mem = psutil.virtual_memory()
    workers, queued = None, None
    try:
        replies = await asyncio.to_thread(lambda: celery_app.control.inspect(timeout=0.5).ping())
        workers = len(replies or {})
    except Exception:
        pass
    r = _redis()
    try:
        queued = await r.llen("celery")
    except Exception:
        pass
    finally:
        await r.aclose()
    running = sum(1 for e in list_experiments() if e["status"] == "running")
    return {
        "cpu_usage": psutil.cpu_percent(interval=None),
        "memory_usage": mem.percent,
        "memory_used_gb": round(mem.used / 1e9, 2),
        "cpu_count": psutil.cpu_count(),
        "active_nodes": workers,
        "queued_runs": queued,
        "running_experiments": running,
    }


# --------------------------------------------------------------------------- runs

@app.post("/api/v1/upload/{session_id}")
async def upload_dataset(session_id: str, file: UploadFile = File(...)):
    check_session_id(session_id)
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(415, "Only .csv files are supported")
    path = raw_dataset(session_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    limit, size = MAX_UPLOAD_MB * 1024 * 1024, 0
    with open(path, "wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                out.close()
                os.remove(path)
                raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB")
            out.write(chunk)
    try:
        head = pd.read_csv(path, nrows=1000)
    except Exception as e:
        os.remove(path)
        raise HTTPException(422, f"Could not parse CSV: {e}") from e
    if head.shape[1] < 2 or len(head) < 10:
        os.remove(path)
        raise HTTPException(422, "CSV needs at least 2 columns and 10 rows")
    return {"session_id": session_id, "columns": list(head.columns), "bytes": size}


@app.post("/api/v1/orchestrate", status_code=202)
async def orchestrate(request: OrchestrateRequest):
    session_id = check_session_id(request.session_id) if request.session_id else str(uuid.uuid4())
    if request.target_metric and request.target_metric not in METRICS:
        raise HTTPException(422, f"Unknown metric. Choose one of {sorted(METRICS)}")
    existing = get_experiment(session_id)
    if existing and existing["status"] in ("queued", "running"):
        raise HTTPException(409, "This experiment is already running")
    create_experiment(session_id, request.prompt, request.target_metric or "auto")
    await asyncio.to_thread(telemetry.reset_session, session_id)
    telemetry.publish_phase(session_id, "Queued")  # before enqueueing, or a fast worker could overtake it
    task = run_orchestration_task.delay(session_id, request.prompt, request.target_metric, request.target_column)
    return {"session_id": session_id, "task_id": task.id}


@app.post("/api/v1/stop/{session_id}")
async def stop_execution(session_id: str):
    check_session_id(session_id)
    exp = get_experiment(session_id)
    if not exp:
        raise HTTPException(404, "Experiment not found")
    if exp["status"] not in ("queued", "running"):
        return {"message": f"Experiment already {exp['status']}"}
    # Cooperative: the worker checks this flag between models and Optuna trials and exits cleanly.
    telemetry.request_cancel(session_id)
    if exp["status"] == "queued":
        update_experiment(session_id, status="cancelled")
        telemetry.publish_phase(session_id, "Cancelled")
    return {"message": "Cancellation requested"}


@app.get("/api/v1/experiments")
async def get_experiments():
    return list_experiments()


@app.get("/api/v1/experiments/{session_id}")
async def get_experiment_detail(session_id: str):
    check_session_id(session_id)
    exp = get_experiment(session_id)
    if not exp:
        raise HTTPException(404, "Experiment not found")
    detail = {"experiment": exp}
    for key, name in [("profile", "profile.json"), ("leaderboard", "leaderboard.json"), ("tuning", "tuning_report.json"),
                      ("holdout", "holdout.json"), ("explainability", "explainability.json")]:
        try:
            detail[key] = _read_json(session_id, name)
        except HTTPException:
            detail[key] = None
    return detail


@app.delete("/api/v1/experiments/{session_id}")
async def delete_experiment_endpoint(session_id: str):
    check_session_id(session_id)
    delete_experiment(session_id)
    shutil.rmtree(session_dir(session_id), ignore_errors=True)
    _load_bundle.cache_clear()
    return {"message": "Deleted"}


@app.get("/api/v1/events/{session_id}")
async def get_events(session_id: str):
    """Full event history (useful for debugging and for clients that can't use WebSockets)."""
    check_session_id(session_id)
    r = _redis()
    try:
        entries = await r.xrange(telemetry.stream_key(session_id))
        return [json.loads(fields["data"]) for _, fields in entries]
    except Exception:
        return telemetry.memory_events(session_id)
    finally:
        await r.aclose()


# --------------------------------------------------------------------------- results

@app.get("/api/v1/dataset/preview/{session_id}")
async def preview_dataset(session_id: str, rows: int = 10):
    path = raw_dataset(session_id)
    if not os.path.exists(path):
        raise HTTPException(404, "Dataset not found")
    df = pd.read_csv(path, nrows=max(1, min(rows, 100)))
    return {"columns": list(df.columns), "rows": json.loads(df.to_json(orient="records"))}


@app.get("/api/v1/leaderboard/{session_id}")
async def get_leaderboard(session_id: str):
    return _read_json(session_id, "leaderboard.json")


@app.get("/api/v1/insights/{session_id}")
async def get_insights(session_id: str):
    """Feature importance normalised to the strongest feature (0-100) for the UI bar chart."""
    data = _read_json(session_id, "explainability.json")
    feats = [f for f in data.get("features", []) if f["importance"] > 0][:10]
    top = max((f["importance"] for f in feats), default=0)
    return [{"label": f["feature"], "width": f"{round(100 * f['importance'] / top) if top else 0}%",
             "importance": f["importance"], "std": f["std"]} for f in feats]


@app.get("/api/v1/recommendation/{session_id}")
async def get_recommendation(session_id: str):
    path = artifact(session_id, "recommendation.md")
    if not os.path.exists(path):
        raise HTTPException(404, "Recommendation not found")
    with open(path, encoding="utf-8") as f:
        return {"markdown": f.read()}


@app.get("/api/v1/download/model/{session_id}")
async def download_model(session_id: str):
    path = artifact(session_id, "model.joblib")
    if not os.path.exists(path):
        raise HTTPException(404, "Model artifact not found")
    return FileResponse(path, filename=f"neuralflow-{session_id[:8]}.joblib")


@app.get("/api/v1/download/artifacts/{session_id}")
async def download_artifacts(session_id: str):
    path = artifact(session_id, "experiment_artifacts.zip")
    if not os.path.exists(path):
        raise HTTPException(404, "Artifacts not found")
    return FileResponse(path, filename=f"neuralflow-{session_id[:8]}.zip")


@app.get("/api/v1/download/dataset/{session_id}")
async def download_dataset(session_id: str):
    path = raw_dataset(session_id)
    if not os.path.exists(path):
        raise HTTPException(404, "Dataset not found")
    return FileResponse(path, filename="dataset.csv")


# --------------------------------------------------------------------------- serving

@lru_cache(maxsize=16)
def _load_bundle(path: str, mtime: float) -> dict:
    return joblib.load(path)


@app.get("/api/v1/predict/{session_id}/schema")
async def predict_schema(session_id: str):
    profile = _read_json(session_id, "profile.json")
    return {"target": profile["target"], "task_type": profile["task_type"],
            "numeric": profile["numeric"],
            "categorical": profile["categorical_low"] + profile["categorical_high"]}


@app.post("/api/v1/predict/{session_id}")
async def predict(session_id: str, body: PredictRequest):
    from backend.app.ml.engine import predict as run_predict

    path = artifact(session_id, "model.joblib")
    if not os.path.exists(path):
        raise HTTPException(404, "No trained model for this experiment")
    bundle = _load_bundle(path, os.path.getmtime(path))
    try:
        return await asyncio.to_thread(run_predict, bundle, body.rows)
    except Exception as e:
        raise HTTPException(422, f"Prediction failed: {e}") from e


@app.get("/api/v1/models")
async def get_models():
    return list_models()


@app.delete("/api/v1/models/{model_id}")
async def delete_model_endpoint(model_id: str):
    check_session_id(model_id)
    delete_model(model_id)
    return {"message": "Deleted"}


# --------------------------------------------------------------------------- live stream

@app.websocket("/api/v1/stream/{session_id}")
async def stream(websocket: WebSocket, session_id: str):
    try:
        check_session_id(session_id)
    except InvalidSessionId:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    r = _redis()
    key = telemetry.stream_key(session_id)
    last_id = "0-0"  # replay everything already emitted, then tail
    finished = False
    close_code = 1000
    try:
        while not finished:
            batches = await r.xread({key: last_id}, block=1000, count=200)
            for _, entries in batches or []:
                for entry_id, fields in entries:
                    last_id = _text(entry_id)
                    payload = _text(fields.get("data", fields.get(b"data")))
                    await websocket.send_text(payload)
                    event = json.loads(payload)
                    finished |= event.get("type") == "phase" and event.get("content") in TERMINAL_PHASES
    except WebSocketDisconnect:
        return
    except Exception as e:
        close_code = 1011  # never leave the client hanging on a server-side error
        telemetry.logger.warning(f"WebSocket stream for {session_id} ended: {e}")
    finally:
        await r.aclose()
    try:
        await websocket.close(code=close_code)
    except RuntimeError:
        pass  # already closed by the client


def _text(v) -> str:
    return v.decode() if isinstance(v, bytes) else v
