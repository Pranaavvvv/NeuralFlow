"""Ingestion: use the uploaded CSV, or have the LLM write a generator script.

Generation is a self-correcting loop: if the script is rejected by the sandbox, crashes, or
produces an unusable table, the error is fed back into the next prompt and the graph routes
back to this node (up to MAX_GENERATION_ATTEMPTS).
"""
import os
import re
import subprocess

import pandas as pd

from backend.app import llm
from backend.app.config import CODEGEN_TIMEOUT_S
from backend.app.models import PipelineState
from backend.app.paths import raw_dataset
from backend.app.telemetry import publish_event, publish_log
from backend.app.workflow.codegen_sandbox import UnsafeCode, run_generation_script

NODE = "Ingestion"

PROMPT = """You are a data engineer. Write Python that builds a realistic synthetic tabular dataset for:
"{objective}"

Rules:
- Use only pandas, numpy, faker, random, math, datetime, string, uuid.
- 500 to 2000 rows, at least 6 feature columns (mix numeric and categorical) and one clear target column.
- The target must genuinely depend on several features (with noise) so a model can learn it.
- Assign the final DataFrame to a variable named `df`. Do NOT read or write files, do NOT print.
- Return ONLY the code in a single ```python block.
{feedback}"""


def _extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL)
    return blocks[0] if blocks else text


def _validate(path: str) -> str | None:
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return f"generated CSV could not be read: {e}"
    if len(df) < 100:
        return f"only {len(df)} rows were generated; 500+ were requested"
    if df.shape[1] < 4:
        return f"only {df.shape[1]} columns were generated; 7+ were requested"
    return None


def ingest_node(state: PipelineState) -> dict:
    sid = state["session_id"]
    path = raw_dataset(sid)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if os.path.exists(path) and state.get("data_source") != "synthetic":
        publish_log(sid, "Using uploaded dataset.")
        publish_event(sid, NODE, "COMPLETED", "Uploaded dataset found")
        return {"dataset_path": path, "data_source": "upload"}

    attempt = state.get("generation_attempts", 0) + 1
    publish_event(sid, NODE, "RUNNING", f"Generating synthetic data (attempt {attempt})")
    feedback = state.get("generation_feedback")
    fb = f"\nYour previous attempt failed with:\n{feedback}\nFix that problem." if feedback else ""

    text = llm.ask(PROMPT.format(objective=state["prompt"], feedback=fb), max_tokens=2500)
    if text is None:
        return {"error": "No dataset uploaded and no LLM configured to generate one. "
                         "Upload a CSV or set OPENROUTER_API_KEY.", "failed_node": NODE}
    code = _extract_code(text)

    try:
        result = run_generation_script(code, path, CODEGEN_TIMEOUT_S)
        problem = (result.stderr.strip()[-1500:] or "script failed") if result.returncode != 0 else _validate(path)
    except UnsafeCode as e:
        problem = f"script rejected by sandbox: {e}"
    except subprocess.TimeoutExpired:
        problem = f"script exceeded {CODEGEN_TIMEOUT_S}s timeout"

    if problem:
        publish_log(sid, f"Generation attempt {attempt} failed: {problem.splitlines()[-1][:300]}")
        if os.path.exists(path):
            os.remove(path)
        return {"generation_attempts": attempt, "generation_feedback": problem, "data_source": "synthetic"}

    publish_log(sid, f"Synthetic dataset generated on attempt {attempt}: {result.stdout.strip()}")
    publish_event(sid, NODE, "COMPLETED", "Synthetic data generated")
    return {"dataset_path": path, "generation_attempts": attempt, "generation_feedback": None, "data_source": "synthetic"}
