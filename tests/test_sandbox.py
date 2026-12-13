import pandas as pd
import pytest

from backend.app.workflow.codegen_sandbox import UnsafeCode, check_code, run_generation_script, safe_env

GOOD = """
import numpy as np
import pandas as pd
rng = np.random.default_rng(0)
df = pd.DataFrame({"a": rng.normal(size=200), "b": rng.integers(0, 3, 200)})
df["y"] = (df["a"] > 0).astype(int)
"""


@pytest.mark.parametrize("code", [
    "import os\ndf = None",
    "import subprocess\ndf = None",
    "from pathlib import Path\ndf = None",
    "df = open('x').read()",
    "df = __import__('os')",
    "import pandas as pd\ndf = pd.DataFrame()\ndf.to_csv('/tmp/x.csv')",
    "import pandas as pd\ndf = pd.read_csv('/etc/passwd')",
    "x = ().__class__.__bases__[0]\ndf = x",
    "import numpy as np\nnp.save('x', 1)\ndf = 1",
    "x = 1",  # never defines df
    "def (:",  # syntax error
])
def test_rejects_unsafe_or_invalid_code(code):
    with pytest.raises(UnsafeCode):
        check_code(code)


def test_runs_good_code_and_harness_writes_csv(tmp_path):
    out = tmp_path / "data.csv"
    res = run_generation_script(GOOD, str(out), timeout_s=60)
    assert res.returncode == 0, res.stderr
    assert pd.read_csv(out).shape == (200, 3)


def test_secrets_are_not_passed_to_the_subprocess(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-super-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-secret")
    env = safe_env()
    assert "sk-super-secret" not in env.values() and "aws-secret" not in env.values()
    assert "PATH" in {k.upper() for k in env}
