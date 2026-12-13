"""One-click export: a self-contained, runnable deployment package for a trained model.

The zip holds the pickled pipeline plus the only NeuralFlow code it needs to unpickle
(``features.py`` for engineered/date/text features and ``compat.py`` for CatBoost), a dependency-light
``predictor.py`` (batch CSV scoring), a FastAPI ``serve.py``, pinned requirements, a Dockerfile and a
README. It runs without the rest of NeuralFlow: ``docker build -t model . && docker run -p 8080:8080 model``.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from importlib import metadata

from backend.app.paths import artifact

ML_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml")
RUNTIME_PACKAGES = ["numpy", "pandas", "scikit-learn", "joblib", "xgboost", "lightgbm", "catboost"]

PREDICTOR = '''"""Standalone scorer for a NeuralFlow model. Usage: python predictor.py input.csv [output.csv]"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # so pickled references to backend.app.ml.* resolve to the bundled copies
BUNDLE = joblib.load(os.path.join(HERE, "model.joblib"))


def to_frame(rows):
    X = pd.DataFrame(rows).copy()
    for c in BUNDLE["features"]:
        if c not in X.columns:
            X[c] = np.nan
    X = X[BUNDLE["features"]]
    for c, info in (BUNDLE.get("schema") or {}).items():
        if info["kind"] == "numeric":
            X[c] = pd.to_numeric(X[c], errors="coerce")
        else:
            X[c] = X[c].astype("string").astype(object).where(X[c].notna(), np.nan)
    return X


def predict(rows):
    X = to_frame(rows)
    pipe = BUNDLE["pipeline"]
    task = BUNDLE["task_type"]
    if task == "classification":
        classes = BUNDLE["classes"]
        proba = pipe.predict_proba(X) if hasattr(pipe, "predict_proba") else None
        threshold = BUNDLE.get("threshold")
        if threshold is not None and proba is not None and len(classes) == 2:
            idx = (proba[:, 1] >= threshold).astype(int)
        else:
            idx = pipe.predict(X)
        out = [{"prediction": classes[int(i)]} for i in idx]
        if proba is not None:
            for o, p in zip(out, proba):
                o["probabilities"] = {classes[j]: round(float(p[j]), 4) for j in range(len(classes))}
        return out
    preds = pipe.predict(X)
    return [{"prediction": float(p) if task == "regression" else int(p)} for p in preds]


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python predictor.py input.csv [output.csv]")
    df = pd.read_csv(sys.argv[1])
    results = predict(df.to_dict(orient="records"))
    df["prediction"] = [r["prediction"] for r in results]
    if results and "probabilities" in results[0]:
        for label in results[0]["probabilities"]:
            df[f"proba_{label}"] = [r["probabilities"][label] for r in results]
    if len(sys.argv) > 2:
        df.to_csv(sys.argv[2], index=False)
    else:
        print(df.to_csv(index=False))
'''

SERVE = '''"""HTTP server for the exported model: POST /predict {"rows": [{...}]}."""
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from predictor import BUNDLE, predict

app = FastAPI(title=f"{BUNDLE['model_name']} ({BUNDLE.get('target')})")


class Request(BaseModel):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=10000)


@app.get("/health")
def health():
    return {"status": "ok", "model": BUNDLE["model_name"], "task": BUNDLE["task_type"]}


@app.get("/schema")
def schema():
    return {"features": BUNDLE["features"], "schema": BUNDLE.get("schema"), "target": BUNDLE.get("target")}


@app.post("/predict")
def predict_endpoint(body: Request):
    return {"model": BUNDLE["model_name"], "results": predict(body.rows)}
'''

DOCKERFILE = '''FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /model
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home app && chown -R app /model
USER app
EXPOSE 8080
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8080"]
'''


def _requirements() -> str:
    lines = []
    for pkg in RUNTIME_PACKAGES:
        try:
            lines.append(f"{pkg}=={metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(pkg)
    return "\n".join(lines + ["fastapi>=0.110", "uvicorn>=0.29"]) + "\n"


def _readme(bundle: dict, sid: str, sample: list[dict]) -> str:
    metric_line = ""
    holdout_path = artifact(sid, "holdout.json")
    if os.path.exists(holdout_path):
        with open(holdout_path, encoding="utf-8") as f:
            b = json.load(f).get("baseline")
        if b:
            metric_line = f"Holdout {b['metric']}: **{b['model']}** (naive baseline {b['dummy']}).\n\n"
    eng = bundle.get("engineered") or []
    eng_line = ("Engineered features computed automatically inside the pipeline: "
                + ", ".join(f"`{e['name']} = {e['expression']}`" for e in eng) + ".\n\n") if eng else ""
    threshold = f"Binary decision threshold: **{bundle['threshold']}** (tuned on out-of-fold predictions).\n\n" \
        if bundle.get("threshold") is not None else ""
    return f"""# {bundle['model_name']}

Exported from NeuralFlow experiment `{sid}`. Task: **{bundle['task_type']}**, target: **{bundle.get('target')}**.

{metric_line}{threshold}{eng_line}The pipeline contains all preprocessing, so it takes raw rows shaped like the training CSV.
Input columns: {', '.join(f'`{c}`' for c in bundle['features'])}. Missing columns are imputed.

## Run with Docker

```bash
docker build -t neuralflow-model .
docker run -p 8080:8080 neuralflow-model
curl -X POST localhost:8080/predict -H "Content-Type: application/json" -d @sample_request.json
```

## Run with Python

```bash
pip install -r requirements.txt
python predictor.py your_data.csv predictions.csv     # batch scoring
uvicorn serve:app --port 8080                          # HTTP API (docs at /docs)
```

## Use in code

```python
from predictor import predict
predict({json.dumps(sample[:1], default=str)})
```
"""


def _clean(v):
    if v is None:
        return None
    try:
        import math

        if isinstance(v, float) and math.isnan(v):
            return None
    except TypeError:
        pass
    return v.item() if hasattr(v, "item") else v


def build_export(sid: str, bundle: dict) -> bytes:
    sample = [{k: _clean(v) for k, v in row.items()} for row in bundle["background"].head(2).to_dict(orient="records")] \
        if "background" in bundle else []
    root = f"neuralflow-model-{sid[:8]}/"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(artifact(sid, "model.joblib"), root + "model.joblib")
        z.writestr(root + "backend/app/__init__.py", "")
        z.writestr(root + "backend/app/ml/__init__.py", "")
        for name in ("features.py", "compat.py"):
            z.write(os.path.join(ML_DIR, name), root + "backend/app/ml/" + name)
        z.writestr(root + "predictor.py", PREDICTOR)
        z.writestr(root + "serve.py", SERVE)
        z.writestr(root + "Dockerfile", DOCKERFILE)
        z.writestr(root + "requirements.txt", _requirements())
        z.writestr(root + "sample_request.json", json.dumps({"rows": sample}, indent=2, default=str))
        z.writestr(root + "README.md", _readme(bundle, sid, sample))
        card = artifact(sid, "model_card.md")
        if os.path.exists(card):
            z.write(card, root + "MODEL_CARD.md")
    return buf.getvalue()
