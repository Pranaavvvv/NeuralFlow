"""SQLite experiment + model registry (WAL mode so the API and the worker can share it)."""
import os
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime

from backend.app.config import DB_PATH
from backend.app.logger import get_logger

logger = get_logger(__name__)

EXPERIMENT_COLUMNS = {
    "id": "TEXT PRIMARY KEY",
    "created_at": "TEXT NOT NULL",
    "updated_at": "TEXT",
    "status": "TEXT DEFAULT 'queued'",
    "objective": "TEXT",
    "metric": "TEXT",
    "best_model": "TEXT",
    "score": "REAL",          # cross-validated score of the chosen model
    "holdout_score": "REAL",  # score on rows the model never saw
    "task_type": "TEXT",
    "target_column": "TEXT",
    "n_rows": "INTEGER",
    "duration_s": "REAL",
    "error": "TEXT",
    "artifact_path": "TEXT",
}
UPDATABLE = set(EXPERIMENT_COLUMNS) - {"id", "created_at"}


def _now() -> str:
    return datetime.now(UTC).isoformat()


@contextmanager
def connect():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        cols = ", ".join(f"{k} {v}" for k, v in EXPERIMENT_COLUMNS.items())
        conn.execute(f"CREATE TABLE IF NOT EXISTS experiments ({cols})")
        # Lightweight migration for databases created by older versions.
        existing = {r["name"] for r in conn.execute("PRAGMA table_info(experiments)")}
        for name, ddl in EXPERIMENT_COLUMNS.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE experiments ADD COLUMN {name} {ddl.replace('PRIMARY KEY', '')}")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                session_id TEXT,
                name TEXT,
                version TEXT,
                score REAL,
                metric TEXT,
                status TEXT,
                created_at TEXT
            )
        """)


init_db()


def create_experiment(session_id: str, objective: str, metric: str) -> None:
    now = _now()
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO experiments (id, created_at, updated_at, status, objective, metric) "
            "VALUES (?, ?, ?, 'queued', ?, ?)",
            (session_id, now, now, objective, metric),
        )


def update_experiment(session_id: str, **kwargs) -> None:
    bad = set(kwargs) - UPDATABLE
    if bad:  # column names are interpolated, so never accept unknown keys
        raise ValueError(f"Unknown experiment fields: {bad}")
    kwargs["updated_at"] = _now()
    set_clause = ", ".join(f"{k} = ?" for k in kwargs)
    with connect() as conn:
        conn.execute(f"UPDATE experiments SET {set_clause} WHERE id = ?", [*kwargs.values(), session_id])


def get_experiment(session_id: str):
    with connect() as conn:
        row = conn.execute("SELECT * FROM experiments WHERE id = ?", (session_id,)).fetchone()
    return dict(row) if row else None


def list_experiments():
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM experiments ORDER BY created_at DESC")]


def delete_experiment(session_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM experiments WHERE id = ?", (session_id,))
        conn.execute("DELETE FROM models WHERE session_id = ?", (session_id,))


def upsert_model(session_id: str, name: str, score: float, metric: str) -> None:
    """One registered model per experiment; its id is the session id so downloads resolve."""
    with connect() as conn:
        prev = conn.execute("SELECT version FROM models WHERE id = ?", (session_id,)).fetchone()
        version = "v1"
        if prev and prev["version"] and prev["version"].lstrip("v").isdigit():
            version = f"v{int(prev['version'].lstrip('v')) + 1}"
        conn.execute(
            "INSERT OR REPLACE INTO models (id, session_id, name, version, score, metric, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'Ready', ?)",
            (session_id, session_id, name, version, score, metric, _now()),
        )


def list_models():
    with connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM models ORDER BY created_at DESC")]


def delete_model(model_id: str) -> None:
    with connect() as conn:
        conn.execute("DELETE FROM models WHERE id = ?", (model_id,))
