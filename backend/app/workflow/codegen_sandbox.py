"""Guard rails for executing LLM-written data-generation code.

This is defence in depth, not a security boundary: for untrusted multi-tenant use the script
should run in a throwaway container (see README "Security"). What it does guarantee:

* static AST allow-list: only data libraries may be imported; no file, process, network or
  reflection primitives (``open``, ``exec``, ``__import__``, dunder access, ...);
* the script never chooses where to write: it must define ``df`` and the harness saves it;
* it runs in isolated mode (``python -I``) in an empty temp dir, with a wall-clock timeout,
  and with an environment stripped of every secret (no API keys leak to generated code).
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile

ALLOWED_IMPORTS = {"pandas", "numpy", "faker", "random", "math", "datetime", "string", "uuid", "itertools", "collections"}
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                "setattr", "delattr", "input", "breakpoint", "exit", "quit", "memoryview"}
BANNED_ATTRS = {"to_pickle", "read_pickle", "system", "popen", "load", "save", "savez", "tofile", "fromfile",
                "read_csv", "to_csv", "read_sql", "to_sql", "read_html", "read_json", "to_json", "read_parquet",
                "to_parquet", "read_excel", "to_excel", "eval", "query"}


class UnsafeCode(ValueError):
    pass


def check_code(code: str) -> None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        raise UnsafeCode(f"SyntaxError: {e}") from e
    defines_df = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    raise UnsafeCode(f"import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS or node.level:
                raise UnsafeCode(f"import from '{node.module}' is not allowed")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise UnsafeCode(f"use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in BANNED_ATTRS:
                raise UnsafeCode(f"attribute '{node.attr}' is not allowed")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            defines_df |= any(isinstance(t, ast.Name) and t.id == "df" for t in targets)
    if not defines_df:
        raise UnsafeCode("script must assign the final pandas DataFrame to a variable named `df`")


_HARNESS = """
{code}

import pandas as _pd
assert isinstance(df, _pd.DataFrame), "df must be a pandas DataFrame"
df.to_csv(OUTPUT_PATH, index=False)
print("rows=%d cols=%d" % df.shape)
"""


_ENV_ALLOW = {"PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME", "USERPROFILE", "LANG"}


def safe_env() -> dict[str, str]:
    """Allow-list (not deny-list) so new secrets added to the environment can never leak."""
    env = {k: v for k, v in os.environ.items() if k.upper() in _ENV_ALLOW}
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_generation_script(code: str, output_path: str, timeout_s: int = 60) -> subprocess.CompletedProcess:
    check_code(code)
    with tempfile.TemporaryDirectory() as workdir:
        script = os.path.join(workdir, "gen.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(f"OUTPUT_PATH = {os.path.abspath(output_path)!r}\n" + _HARNESS.format(code=code))
        return subprocess.run(
            [sys.executable, "-I", script], cwd=workdir, env=safe_env(),
            capture_output=True, text=True, encoding="utf-8", timeout=timeout_s,
        )
