"""Run telemetry on Redis Streams.

Pub/Sub drops every message published before a subscriber connects, so a browser that
opens its WebSocket a moment after the run starts (or reloads mid-run) used to miss events.
Each session now appends to its own stream ``events:<session_id>``; the WebSocket replays
the stream from the beginning and then tails it, so every client sees the full history.

If Redis is unreachable (unit tests, a quick local run) events go to an in-process buffer
instead of failing the pipeline.
"""
from __future__ import annotations

import json
import threading
import time
from collections import defaultdict
from datetime import UTC, datetime

import redis

from backend.app.config import REDIS_URL
from backend.app.logger import get_logger

logger = get_logger(__name__)

STREAM_MAXLEN = 5000
STREAM_TTL_S = 7 * 24 * 3600

_client: redis.Redis | None = None
_down_until = 0.0
_lock = threading.Lock()
_memory: dict[str, list[dict]] = defaultdict(list)
_memory_flags: set[str] = set()


def stream_key(session_id: str) -> str:
    return f"events:{session_id}"


def cancel_key(session_id: str) -> str:
    return f"cancel:{session_id}"


def get_redis_client() -> redis.Redis | None:
    """Shared client; after a failed connect we back off for 10s instead of retrying on every event."""
    global _client, _down_until
    if time.monotonic() < _down_until:
        return None
    with _lock:
        if _client is None:
            _client = redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=2)
        return _client


def _mark_down(err: Exception) -> None:
    global _down_until
    if _down_until == 0.0:
        logger.warning(f"Redis unavailable, buffering telemetry in memory: {err}")
    _down_until = time.monotonic() + 10


def _emit(session_id: str, event: dict) -> None:
    event.setdefault("timestamp", datetime.now(UTC).isoformat())
    client = get_redis_client()
    if client is not None:
        try:
            key = stream_key(session_id)
            client.xadd(key, {"data": json.dumps(event, default=str)}, maxlen=STREAM_MAXLEN, approximate=True)
            client.expire(key, STREAM_TTL_S)
            return
        except redis.RedisError as e:
            _mark_down(e)
    _memory[session_id].append(event)


def publish_event(session_id: str, node: str, status: str, message: str) -> None:
    _emit(session_id, {"type": "node_event", "node": node, "status": status, "message": message})


def publish_phase(session_id: str, phase_name: str) -> None:
    _emit(session_id, {"type": "phase", "content": phase_name})


def publish_log(session_id: str, message: str) -> None:
    _emit(session_id, {"type": "token", "content": message + "\n"})


def publish_metric(session_id: str, name: str, payload: dict) -> None:
    """Structured progress (e.g. one leaderboard row, one Optuna trial) for live charts."""
    _emit(session_id, {"type": "metric", "name": name, "payload": payload})


def memory_events(session_id: str) -> list[dict]:
    return list(_memory.get(session_id, []))


# ---------------------------------------------------------------- cooperative cancellation
# Celery's revoke(terminate=True) does nothing under the Windows "solo" pool and kills the
# process mid-write elsewhere. Instead the API sets a flag that the pipeline polls between
# nodes, between models and between Optuna trials, and then exits cleanly.

def reset_session(session_id: str) -> None:
    """Called when a run (re)starts: forget the previous run's events and cancel flag."""
    _memory.pop(session_id, None)
    _memory_flags.discard(session_id)
    client = get_redis_client()
    if client is not None:
        try:
            client.delete(stream_key(session_id), cancel_key(session_id))
        except redis.RedisError as e:
            _mark_down(e)


def request_cancel(session_id: str) -> None:
    client = get_redis_client()
    if client is not None:
        try:
            client.set(cancel_key(session_id), "1", ex=STREAM_TTL_S)
            return
        except redis.RedisError as e:
            _mark_down(e)
    _memory_flags.add(session_id)


def is_cancelled(session_id: str) -> bool:
    if session_id in _memory_flags:
        return True
    client = get_redis_client()
    if client is None:
        return False
    try:
        return bool(client.exists(cancel_key(session_id)))
    except redis.RedisError as e:
        _mark_down(e)
        return False
