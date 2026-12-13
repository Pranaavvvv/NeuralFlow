"""Thin, optional LLM layer. Every caller must have a deterministic fallback for ``None``."""
from __future__ import annotations

import json
import re

from backend.app.config import LLM_BASE_URL, LLM_MODEL, LLM_TIMEOUT_S, OPENROUTER_API_KEY
from backend.app.logger import get_logger

logger = get_logger(__name__)


def get_llm(max_tokens: int = 1000):
    if not OPENROUTER_API_KEY:
        return None
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=LLM_MODEL,
        api_key=OPENROUTER_API_KEY,
        base_url=LLM_BASE_URL,
        max_tokens=max_tokens,
        timeout=LLM_TIMEOUT_S,
        max_retries=1,
        temperature=0,
    )


def ask(prompt: str, max_tokens: int = 1000) -> str | None:
    llm = get_llm(max_tokens)
    if llm is None:
        return None
    try:
        return llm.invoke(prompt).content
    except Exception as e:  # network, quota, provider errors: degrade, never crash the run
        logger.warning(f"LLM call failed: {e}")
        return None


def ask_json(prompt: str, max_tokens: int = 300) -> dict | None:
    text = ask(prompt, max_tokens)
    if not text:
        return None
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
