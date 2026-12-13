import asyncio
import io
import json
import os
import shutil
import uuid
from functools import lru_cache

import joblib
import pandas as pd
import psutil
import redis.asyncio as aioredis
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response

from backend.app import llm, telemetry
from backend.app.celery_app import celery_app, run_orchestration_task
from backend.app.config import (
    CORS_ORIGINS,
    EXAMPLES_DIR,
    MAX_SERVED_ROWS_LOGGED,
    MAX_UPLOAD_MB,
    OPENROUTER_API_KEY,
    OPTUNA_TRIALS,
    REDIS_URL,
    TIME_BUDGET_S,
    TUNE_TOP_K,
)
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
from backend.app.models import PHASES, SEARCH_PRESETS, ExplainRequest, OrchestrateRequest, PredictRequest, ThresholdRequest, WhatIfRequest
from backend.app.paths import InvalidSessionId, artifact, check_session_id, raw_dataset, session_dir

VERSION = "2.1.0"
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
        "search_presets": {k: v or {"trials": OPTUNA_TRIALS, "top_k": TUNE_TOP_K, "budget_s": TIME_BUDGET_S}
                           for k, v in SEARCH_PRESETS.items()},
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

SAMPLES = {
    "telco-churn": {"file": "telco_churn_sample.csv", "title": "Telco customer churn", "target": "churn",
                    "goal": "Predict which customers will churn", "rows": 1500},
    "predictive-maintenance": {"file": "predictive_maintenance.csv", "title": "Predictive maintenance",
                               "target": "Machine_Failure", "goal": "Predict machine failures before they happen",
                               "rows": 1000},
}


@app.get("/api/v1/samples")
async def list_samples():
    return [{"id": k, **{f: v[f] for f in ("title", "target", "goal", "rows")}} for k, v in SAMPLES.items()
            if os.path.exists(os.path.join(EXAMPLES_DIR, v["file"]))]


@app.post("/api/v1/samples/{sample_id}/load/{session_id}")
async def load_sample(sample_id: str, session_id: str):
    """Copy a bundled example dataset into a session, exactly as if it had been uploaded."""
    check_session_id(session_id)
    sample = SAMPLES.get(sample_id)
    if not sample:
        raise HTTPException(404, "Unknown sample")
    path = raw_dataset(session_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copyfile(os.path.join(EXAMPLES_DIR, sample["file"]), path)
    head = pd.read_csv(path, nrows=5)
    return {"session_id": session_id, "columns": list(head.columns), "file": sample["file"],
            "target": sample["target"], "goal": sample["goal"]}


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
    options = request.options.model_dump()
    with open(artifact(session_id, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump({"prompt": request.prompt, "target_metric": request.target_metric,
                   "target_column": request.target_column, "options": options}, f)
    task = run_orchestration_task.delay(session_id, request.prompt, request.target_metric, request.target_column, options)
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


def _bundle(session_id: str) -> dict:
    path = artifact(session_id, "model.joblib")
    if not os.path.exists(path):
        raise HTTPException(404, "No trained model for this experiment")
    return _load_bundle(path, os.path.getmtime(path))


def _serving_config(session_id: str) -> dict:
    path = artifact(session_id, "serving.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _threshold(session_id: str, bundle: dict) -> float | None:
    override = _serving_config(session_id).get("threshold")
    return override if override is not None else bundle.get("threshold")


def _log_served(session_id: str, rows: list[dict]) -> None:
    """Append served rows (JSON lines) so drift can be measured on real traffic."""
    path = artifact(session_id, "served.jsonl")
    if os.path.exists(path) and os.path.getsize(path) > MAX_SERVED_ROWS_LOGGED * 2000:
        return  # rough cap (~2 KB a row) so the log cannot fill the disk
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")


@app.get("/api/v1/predict/{session_id}/schema")
async def predict_schema(session_id: str):
    profile = _read_json(session_id, "profile.json")
    out = {"target": profile["target"], "task_type": profile["task_type"],
           "numeric": profile["numeric"],
           "categorical": profile["categorical_low"] + profile["categorical_high"],
           "datetime": profile.get("datetime", []), "text": profile.get("text", [])}
    try:
        out["schema"] = _bundle(session_id).get("schema")
    except HTTPException:
        out["schema"] = None
    return out


@app.post("/api/v1/predict/{session_id}")
async def predict(session_id: str, body: PredictRequest):
    from backend.app.ml.engine import predict as run_predict

    bundle = _bundle(session_id)
    try:
        result = await asyncio.to_thread(run_predict, bundle, body.rows, _threshold(session_id, bundle))
    except Exception as e:
        raise HTTPException(422, f"Prediction failed: {e}") from e
    if body.log:
        await asyncio.to_thread(_log_served, session_id, body.rows)
    return result


@app.post("/api/v1/explain/{session_id}")
async def explain_prediction(session_id: str, body: ExplainRequest):
    """Why did the model predict this? Shapley contributions per input column, plus a narrative."""
    from backend.app.ml.engine import predict as run_predict
    from backend.app.ml.explain import narrate, shapley_values

    bundle = _bundle(session_id)
    try:
        exp = await asyncio.to_thread(shapley_values, bundle, body.row)
        pred = await asyncio.to_thread(run_predict, bundle, [body.row], _threshold(session_id, bundle))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    exp["prediction"] = pred["predictions"][0]
    exp["probabilities"] = (pred.get("probabilities") or [None])[0]
    if body.narrative:
        text = narrate(exp, bundle["task_type"])
        exp["narrative"], exp["narrative_source"] = text, "template"
        if OPENROUTER_API_KEY:
            polished = await asyncio.to_thread(llm.ask, NARRATIVE_PROMPT.format(target=bundle["target"], facts=text), 250)
            if polished:
                exp["narrative"], exp["narrative_source"] = polished.strip(), "llm"
    return exp


NARRATIVE_PROMPT = """Rewrite this model explanation for a non-technical business user in 2-3 sentences.
Keep every number exactly as given, do not add causes that are not listed, and say these are the
model's reasons, not proven causes. Target: {target}.

{facts}"""


@app.post("/api/v1/whatif/{session_id}")
async def what_if(session_id: str, body: WhatIfRequest):
    from backend.app.ml.explain import what_if as run_what_if

    bundle = _bundle(session_id)
    try:
        return await asyncio.to_thread(run_what_if, bundle, body.row, body.feature)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@app.get("/api/v1/threshold/{session_id}")
async def get_threshold(session_id: str):
    bundle = _bundle(session_id)
    return {"tuned": bundle.get("threshold"), "active": _threshold(session_id, bundle),
            "binary": bundle["task_type"] == "classification" and len(bundle.get("classes") or []) == 2}


@app.put("/api/v1/threshold/{session_id}")
async def set_threshold(session_id: str, body: ThresholdRequest):
    """Override the decision threshold used for serving (binary classifiers only)."""
    bundle = _bundle(session_id)
    if bundle["task_type"] != "classification" or len(bundle.get("classes") or []) != 2:
        raise HTTPException(422, "Thresholds apply to binary classifiers only")
    cfg = _serving_config(session_id) | {"threshold": body.threshold}
    with open(artifact(session_id, "serving.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    return {"tuned": bundle.get("threshold"), "active": _threshold(session_id, bundle)}


def _drift_report(bundle: dict, frame: pd.DataFrame) -> dict:
    from backend.app.ml.drift import compute_drift
    from backend.app.ml.engine import to_frame

    X, _ = to_frame(bundle, frame)
    return compute_drift(bundle, X)


@app.get("/api/v1/drift/{session_id}")
async def drift_from_traffic(session_id: str, last: int = Query(5000, ge=30, le=50000)):
    """Drift of the rows sent to /predict (most recent ``last``) against the training data."""
    bundle = _bundle(session_id)
    path = artifact(session_id, "served.jsonl")
    if not os.path.exists(path):
        raise HTTPException(404, "No prediction traffic logged yet. Call /predict or upload a batch.")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f.readlines()[-last:] if line.strip()]
    if len(rows) < 30:
        raise HTTPException(422, f"Need at least 30 served rows for a drift check (have {len(rows)}).")
    try:
        report = await asyncio.to_thread(_drift_report, bundle, pd.DataFrame(rows))
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return report | {"source": "served traffic"}


@app.post("/api/v1/drift/{session_id}")
async def drift_from_batch(session_id: str, file: UploadFile = File(...)):
    """Upload a CSV batch (e.g. this week's data) and compare it with the training data."""
    bundle = _bundle(session_id)
    raw = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB")
    try:
        frame = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        raise HTTPException(422, f"Could not parse CSV: {e}") from e
    if len(frame) < 30:
        raise HTTPException(422, "Need at least 30 rows for a drift check")
    try:
        report = await asyncio.to_thread(_drift_report, bundle, frame)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return report | {"source": file.filename or "uploaded batch"}


@app.get("/api/v1/export/{session_id}")
async def export_model(session_id: str):
    """Self-contained deployment package: model, FastAPI server, CLI, Dockerfile, pinned requirements."""
    from backend.app.export import build_export

    bundle = _bundle(session_id)
    data = await asyncio.to_thread(build_export, session_id, bundle)
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="neuralflow-model-{session_id[:8]}.zip"'})


# --------------------------------------------------------------------------- results + comparison

def _maybe(session_id: str, name: str):
    try:
        return _read_json(session_id, name)
    except HTTPException:
        return None


@app.get("/api/v1/results/{session_id}")
async def get_results(session_id: str):
    """Everything the results view needs in one call."""
    check_session_id(session_id)
    exp = get_experiment(session_id)
    if not exp:
        raise HTTPException(404, "Experiment not found")
    out = {"experiment": exp}
    for key, name in [("profile", "profile.json"), ("leaderboard", "leaderboard.json"), ("tuning", "tuning_report.json"),
                      ("holdout", "holdout.json"), ("evaluation", "evaluation.json"),
                      ("feature_engineering", "feature_engineering.json"), ("explainability", "explainability.json"),
                      ("config", "run_config.json")]:
        out[key] = _maybe(session_id, name)
    try:
        bundle = _bundle(session_id)
        out["schema"] = bundle.get("schema")
        out["serving"] = {"threshold": _threshold(session_id, bundle), "tuned_threshold": bundle.get("threshold"),
                          "classes": bundle.get("classes"), "model_name": bundle.get("model_name")}
    except HTTPException:
        out["schema"], out["serving"] = None, None
    return out


@app.get("/api/v1/compare")
async def compare(ids: str = Query(..., description="2-4 comma-separated experiment ids")):
    """Side-by-side summary of several experiments."""
    sids = [check_session_id(s.strip()) for s in ids.split(",") if s.strip()]
    if not 2 <= len(sids) <= 4:
        raise HTTPException(422, "Compare 2 to 4 experiments")
    out = []
    for sid in sids:
        exp = get_experiment(sid)
        if not exp:
            raise HTTPException(404, f"Experiment {sid} not found")
        profile, tuning, holdout = _maybe(sid, "profile.json"), _maybe(sid, "tuning_report.json"), _maybe(sid, "holdout.json")
        expl, fe, board = _maybe(sid, "explainability.json"), _maybe(sid, "feature_engineering.json"), _maybe(sid, "leaderboard.json")
        out.append({
            "experiment": exp,
            "task_type": (profile or {}).get("task_type"),
            "target": (profile or {}).get("target"),
            "features": (profile or {}).get("features", []),
            "dropped": (profile or {}).get("dropped", {}),
            "warnings": (profile or {}).get("warnings", []),
            "engineered": (fe or {}).get("kept", []),
            "tuning": {k: (tuning or {}).get(k) for k in ("model_name", "best_parameters", "cv_score", "metric", "n_trials",
                                                           "improved", "threshold", "class_weighted", "ensembles")},
            "holdout": {k: v for k, v in (holdout or {}).items() if not isinstance(v, (dict, list))},
            "baseline": (holdout or {}).get("baseline"),
            "top_features": [f["feature"] for f in (expl or {}).get("features", [])[:8]],
            "leaderboard": [r for r in (board or []) if r.get("status", "ok") == "ok"][:5],
        })
    return out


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
