"""Per-session filesystem layout. Session ids are validated so they can never escape DATA_ROOT."""
import os
import re

from backend.app.config import DATA_ROOT

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class InvalidSessionId(ValueError):
    pass


def check_session_id(session_id: str) -> str:
    if not _SESSION_RE.fullmatch(session_id or ""):
        raise InvalidSessionId(f"Invalid session id: {session_id!r}")
    return session_id


def session_dir(session_id: str, *parts: str) -> str:
    path = os.path.join(DATA_ROOT, check_session_id(session_id), *parts)
    return path


def raw_dataset(session_id: str) -> str:
    return session_dir(session_id, "raw", "dataset.csv")


def artifacts_dir(session_id: str) -> str:
    path = session_dir(session_id, "artifacts")
    os.makedirs(path, exist_ok=True)
    return path


def artifact(session_id: str, name: str) -> str:
    return os.path.join(artifacts_dir(session_id), name)
