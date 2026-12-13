# NeuralFlow

**An autonomous AutoML orchestrator.** Describe a goal in plain English, attach a CSV (or let an LLM
synthesise one), and NeuralFlow profiles the data, detects leakage, cross-validates 10 model families,
tunes the best ones with Optuna, reports an honest holdout score against a baseline, and serves the
winning pipeline behind a prediction API, while streaming every step to a live dashboard.

![CI](https://github.com/Pranaavvvv/NeuralFlow/actions/workflows/ci.yml/badge.svg)

<!-- Add a 20s screen recording here: upload CSV -> live pipeline -> results -> "Try the model" -->

## Why it is different from a notebook AutoML script

| Problem in typical AutoML demos | What NeuralFlow does |
|---|---|
| Preprocessing fitted on the full dataset before splitting (leakage, inflated scores) | Holdout split first; imputation, one-hot, cross-fitted target encoding and scaling live inside an sklearn `Pipeline`, refitted in every CV fold. A test proves a random 300-level category scores at chance. |
| Leaderboard from one train/test split | Stratified K-fold CV, reported as mean ± std, on the training split only |
| Reported score = score used to pick the model | The holdout is touched exactly once, after selection and tuning, and compared to a dummy baseline |
| Hyper-parameter tuning always "wins" | Optuna TPE with fold-level median pruning, plus a critic step: tuned params are kept only if they beat the defaults' CV score |
| ID columns and post-outcome fields silently used as features | Profiler drops identifiers, constants, datetimes, mostly-missing columns, and flags **target leakage** (any single column that predicts the target alone with score ≥ 0.98) |
| Saved model can't score raw data | Artifact = full preprocessing + model pipeline; `POST /predict` takes raw CSV-shaped rows, tolerating missing fields and unseen categories |
| LLM-written code executed blindly | AST allow-list, harness-controlled output, `python -I`, timeout, secret-free environment, and a **self-correcting retry loop** that feeds the error back to the LLM |
| Live logs lost on page refresh | Events go to Redis **Streams**; the WebSocket replays history, then tails |
| "Stop" kills the worker mid-write (and does nothing on Windows) | Cooperative cancellation checked between models and Optuna trials, so the run ends cleanly as `cancelled` |
| Works only with an API key | LLM is optional: intent detection and the report fall back to deterministic logic |

## Architecture

```mermaid
flowchart LR
    UI["Next.js dashboard<br/>React Query + WebSocket"] -- REST --> API["FastAPI"]
    UI <-- "replay + tail" --> API
    API -- enqueue --> Q[("Redis<br/>broker · Streams · cancel flags")]
    Q --> W["Celery worker<br/>LangGraph pipeline"]
    W -- "XADD events" --> Q
    W --> FS[("artifacts<br/>model.joblib · model card · reports")]
    W --> DB[("SQLite (WAL)<br/>experiments · model registry")]
    API --> FS
    API --> DB
    W -. optional .-> LLM["Any OpenAI-compatible LLM"]
```

### The agent graph (LangGraph)

```mermaid
flowchart TD
    S((start)) --> I[ingest]
    I -- "generation failed<br/>(error fed back)" --> I
    I -- dataset ready --> P[profile_data]
    I -- "attempts exhausted" --> H[halt]
    P -- "classification / regression" --> TS[train_supervised]
    P -- clustering --> TC[train_clustering]
    TS --> R[report]
    TC --> R
    R --> F[finalize] --> E((end))
    P & TS & TC & R & F -. "exception or user cancel" .-> H --> E
```

Inside `train_supervised` the engine (`backend/app/ml/engine.py`, plain sklearn, no infrastructure
dependencies) runs: split → K-fold CV over Logistic/ElasticNet, Ridge, KNN, SVM, Random Forest,
Extra Trees, HistGradientBoosting, XGBoost, LightGBM, CatBoost → Optuna on the top 2 → critic →
holdout evaluation vs. dummy → permutation importance on original columns → refit on all rows.
Clustering sweeps k for KMeans and Gaussian mixtures by silhouette and explains clusters with a
surrogate forest.

## Benchmarks

Scores on a 20% holdout that model selection and tuning never saw (25 Optuna trials on the top-2
models, 5-fold CV, one laptop). Full table: [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| Dataset | Rows | Metric | Dummy | Untuned RF | **NeuralFlow** | Selected |
|---|---:|---|---:|---:|---:|---|
| Breast cancer | 569 | ROC-AUC | 0.500 | 0.994 | **0.995** | SVM (tuned) |
| Digits (10-class) | 1,797 | Accuracy | 0.100 | 0.972 | **0.978** | SVM (tuned) |
| Diabetes | 442 | RMSE ↓ | 73.2 | 54.4 | **53.8** | ElasticNet (tuned) |
| Wine (3-class) | 178 | F1 | 0.218 | 1.000 | **0.972** | SVM (tuned) |
| Telco churn sample | 1,500 | F1 | 0.454 | 0.658 | **0.650** | Logistic Regression |
| Predictive maintenance | 1,000 | ROC-AUC | 0.500 | 0.967 | **0.920** | XGBoost (tuned) |

Read honestly: NeuralFlow wins on the first three and trails a plain Random Forest on the last
three, whose holdouts are tiny (36 rows for wine, about 9 positives for maintenance), so single-split
noise dominates. That is why the leaderboard reports CV mean ± std rather than one number. On the
maintenance data the profiler also removed the machine ID, a timestamp, and `Failure_Type`, a
post-outcome column that would otherwise give a meaningless ~1.000.

Reproduce with `python -m benchmarks.run_benchmarks`.

## Quick start

```bash
cp backend/.env.example backend/.env      # optional: add an OpenRouter key
docker compose up --build                  # UI :3000 · API :8000/docs
```

Then upload `examples/telco_churn_sample.csv` and ask *"Predict which customers will churn"*.

Local development (Python 3.11+, Node 22, Redis on :6379):

```bash
pip install -r requirements-dev.txt
cd frontend && npm ci && cd ..
python start_servers.py                    # worker + API + UI
pytest                                     # no Redis or LLM needed
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/v1/upload/{session_id}` | Upload a CSV (validated, size-capped) |
| `POST` | `/api/v1/orchestrate` | Start a run: `prompt`, optional `target_metric`, `target_column`, `session_id` |
| `WS` | `/api/v1/stream/{session_id}` | Live events (history replayed on connect) |
| `POST` | `/api/v1/stop/{session_id}` | Cooperative cancel |
| `GET` | `/api/v1/experiments/{session_id}` | Status, profile, leaderboard, tuning, holdout, importance |
| `POST` | `/api/v1/predict/{session_id}` | Score raw rows with the trained pipeline |
| `GET` | `/api/v1/predict/{session_id}/schema` | Expected input columns |
| `GET` | `/api/v1/download/{model,artifacts,dataset}/{session_id}` | `model.joblib`, zip with model card and reports, raw data |
| `GET` | `/health`, `/api/v1/infrastructure/metrics` | Redis status, live workers, queue depth |

Metrics: `accuracy`, `balanced_accuracy`, `f1`, `roc_auc`, `r2`, `rmse`, `mae` (an unsuitable
choice for the detected task falls back to a sensible default).

## Project layout

```
backend/app/
  ml/              engine (CV, tuning, evaluation), profiling + leakage detection, model registry
  workflow/        LangGraph graph, nodes, code-generation sandbox
  main.py          FastAPI app        telemetry.py   Redis Streams events + cancellation
  celery_app.py    task queue         database.py    SQLite experiment + model registry
frontend/          Next.js 16 dashboard
tests/             engine, profiling, sandbox, graph routing, API end-to-end
benchmarks/        reproducible benchmark script and results
examples/          sample datasets
```

## Security notes and limitations

* The code-generation guard is defence in depth, not a security boundary. For multi-tenant use, run
  generated scripts in a throwaway container (gVisor/Firecracker) with no network.
* No authentication: deploy behind your own auth proxy.
* Single-node SQLite registry; swap for Postgres to run several API replicas.
* Datetime columns are dropped rather than expanded into calendar features (planned).

## Credits

Built by [@Pranaavvvv](https://github.com/Pranaavvvv) with Raksha Bafna, who co-built the original
hackathon version. Version 2 rewrote the ML engine, agent graph, API, tests and deployment.
