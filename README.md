# NeuralFlow

**An autonomous AutoML orchestrator.** Describe a goal in plain English, attach a CSV (or let an LLM
synthesise one), and NeuralFlow profiles the data, detects leakage, lets an **AI agent engineer new
features** (kept only if cross-validation proves they help), cross-validates 10 model families, tunes and
ensembles the best, reports an honest holdout score against a baseline, and serves the winning pipeline
with **per-prediction explanations, what-if analysis, drift monitoring and a one-click deployable export**,
while streaming every step to a live dashboard.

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
| LLM "feature engineering" that is never checked | The LLM proposes features as small expressions; an AST allow-list blocks anything unsafe or anything that touches the target; each one must win a **paired CV test on the training split** (mean gain > 0.001 and better on most folds) to be kept. Every decision is logged with its score change |
| Ensembles bolted on because they sound good | Soft-voting and stacking of the top 3 are cross-validated like any model and kept only with a CV gain > 0.002, since they cost 3× to train and serve |
| Imbalanced targets scored at a 0.5 threshold | Balanced class weights, and a decision threshold chosen on **out-of-fold** predictions (holdout untouched); a slider shows the precision/recall trade-off and can change the serving threshold |
| Dates and free text dropped or mangled | Dates become calendar features (year, month, weekday, weekend, hour, elapsed days); free text becomes TF-IDF, all inside the pipeline |
| "Explainability" = one global bar chart | Monte Carlo **Shapley values** for every single prediction (they sum exactly to prediction − average), a plain-English narrative, and live what-if curves |
| No idea when the model goes stale | Drift report per column (PSI + two-sample KS test) and on the predictions themselves, from an uploaded batch or from logged `/predict` traffic |
| Model stuck inside the tool | One click exports a standalone package: model, FastAPI server, batch CLI, Dockerfile, pinned requirements (tested in CI by scoring from a clean folder) |
| Works only with an API key | LLM is optional: intent detection, feature proposals, narratives and the report fall back to deterministic logic |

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
    P -- "classification / regression" --> FE["engineer<br/>(propose → validate → keep)"]
    FE --> TS[train_supervised]
    P -- clustering --> TC[train_clustering]
    TS --> R[report]
    TC --> R
    R --> F[finalize] --> E((end))
    P & FE & TS & TC & R & F -. "exception or user cancel" .-> H --> E
```

Inside `train_supervised` the engine (`backend/app/ml/engine.py`, plain sklearn, no infrastructure
dependencies) runs: split → K-fold CV over Logistic/ElasticNet, Ridge, KNN, SVM, Random Forest,
Extra Trees, HistGradientBoosting, XGBoost, LightGBM, CatBoost (class-weighted when the target is
imbalanced) → Optuna on the top 2 → critic → voting / stacking ensembles of the top 3 → out-of-fold
threshold tuning (binary) → holdout evaluation vs. dummy, ROC / PR / residual curves → permutation
importance on original columns → refit on all rows. The saved bundle also carries a 100-row background
sample (for Shapley values), per-column ranges (for the what-if form) and reference distributions
(for drift).
Clustering sweeps k for KMeans and Gaussian mixtures by silhouette and explains clusters with a
surrogate forest.

## Benchmarks

Scores on a 20% holdout that model selection and tuning never saw. Full pipeline: feature agent
(heuristic proposer, no LLM), 5-fold CV, 25 Optuna trials on the top 2, ensembles, threshold tuning.
One laptop. Full table: [benchmarks/RESULTS.md](benchmarks/RESULTS.md).

| Dataset | Rows | Metric | Dummy | Untuned RF | **NeuralFlow** | Selected | Features kept |
|---|---:|---|---:|---:|---:|---|---|
| Breast cancer | 569 | ROC-AUC | 0.500 | 0.994 | **0.995** | SVM (tuned) | 0/8 |
| Digits (10-class) | 1,797 | Accuracy | 0.100 | 0.972 | **0.975** | Voting ensemble (SVM + Extra Trees + KNN) | 1/8 |
| Diabetes | 442 | RMSE ↓ | 73.2 | 54.4 | **52.5** | Stacking ensemble (Ridge + ElasticNet + Extra Trees) | 0/6 |
| Predictive maintenance | 1,000 | ROC-AUC | 0.500 | 0.932 | **0.971** | Voting ensemble (CatBoost + SVM + RF) | 2/8 |
| Wine (3-class) | 178 | F1 | 0.218 | 1.000 | **0.972** | Random Forest (tuned) | 1/8 |
| Telco churn sample | 1,500 | F1 | 0.454 | 0.658 | **0.650** | CatBoost (tuned) | 0/6 |

Read honestly: NeuralFlow beats an untuned Random Forest on four of six. The biggest gain is predictive
maintenance (0.920 in v2.0 → 0.971), where the feature agent kept torque × speed interactions, the
timestamp became calendar features instead of being dropped, and a voting ensemble earned its place. It
trails on wine and telco, whose holdouts are tiny (36 rows for wine), so single-split noise dominates;
that is why the leaderboard reports CV mean ± std. On the maintenance data the profiler also removed
`Failure_Type`, a post-outcome column that would otherwise give a meaningless ~1.000. The agent rejected
every proposal on breast cancer, diabetes and telco: the validation step working as intended, not a failure.

Reproduce with `python -m benchmarks.run_benchmarks`.

## Quick start

```bash
cp backend/.env.example backend/.env      # optional: add an OpenRouter key
docker compose up --build                  # UI :3000 · API :8000/docs
```

Then click **Telco customer churn** under the search bar (or drop in your own CSV) and press *Start synthesis*.
When it finishes, play with the what-if form in the Model lab, and drop `examples/telco_churn_next_month.csv`
into the drift panel.

**Run options** (the *Run options* button under the goal, or `options` in the API) are per run:

| Option | Default | Effect |
|---|---|---|
| AI feature agent | on | Propose engineered features and keep only those that win the paired CV test |
| Ensembles | on | Cross-validate voting and stacking of the top 3 models |
| Search depth | balanced | `quick`: 8 Optuna trials on the best model, 5 min budget · `balanced`: server defaults (`OPTUNA_TRIALS`, `TUNE_TOP_K`, `TIME_BUDGET_S`) · `thorough`: 60 trials on the top 3, 30 min |

`FEATURE_ENGINEERING=0` and `ENSEMBLES=0` still work as server-wide defaults for runs that don't say.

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
| `POST` | `/api/v1/orchestrate` | Start a run: `prompt`, optional `target_metric`, `target_column`, `session_id`, `options: {feature_engineering, ensembles, search}` |
| `GET` `POST` | `/api/v1/samples`, `/api/v1/samples/{id}/load/{session_id}` | Bundled example datasets, loaded into a session as if uploaded |
| `WS` | `/api/v1/stream/{session_id}` | Live events (history replayed on connect) |
| `POST` | `/api/v1/stop/{session_id}` | Cooperative cancel |
| `GET` | `/api/v1/experiments/{session_id}` | Status, profile, leaderboard, tuning, holdout, importance |
| `POST` | `/api/v1/predict/{session_id}` | Score raw rows with the trained pipeline |
| `GET` | `/api/v1/predict/{session_id}/schema` | Expected input columns |
| `GET` | `/api/v1/results/{session_id}` | Everything for the results view: curves, feature-agent log, schema, serving threshold |
| `POST` | `/api/v1/explain/{session_id}` | Shapley contributions + narrative for one row |
| `POST` | `/api/v1/whatif/{session_id}` | Model output as one feature sweeps its training range |
| `GET` `PUT` | `/api/v1/threshold/{session_id}` | Read or override the serving decision threshold (binary) |
| `GET` `POST` | `/api/v1/drift/{session_id}` | Drift of logged traffic, or of an uploaded CSV batch |
| `GET` | `/api/v1/export/{session_id}` | Deployable zip: model, FastAPI server, CLI, Dockerfile, requirements |
| `GET` | `/api/v1/compare?ids=a,b` | Side-by-side summary of 2-4 experiments |
| `GET` | `/api/v1/download/{model,artifacts,dataset}/{session_id}` | `model.joblib`, zip with model card and reports, raw data |
| `GET` | `/health`, `/api/v1/infrastructure/metrics` | Redis status, live workers, queue depth |

Metrics: `accuracy`, `balanced_accuracy`, `f1`, `roc_auc`, `r2`, `rmse`, `mae` (an unsuitable
choice for the detected task falls back to a sensible default).

## Project layout

```
backend/app/
  ml/              engine (CV, tuning, ensembles, thresholds, curves), profiling + leakage detection,
                   feature_agent, features (safe expressions, dates, text), explain (Shapley, what-if),
                   drift (PSI, KS), model registry
  export.py        one-click deployable package
  workflow/        LangGraph graph, nodes, code-generation sandbox
  main.py          FastAPI app        telemetry.py   Redis Streams events + cancellation
  celery_app.py    task queue         database.py    SQLite experiment + model registry
frontend/          Next.js 16 dashboard
tests/             engine, profiling, feature agent, expression sandbox, explanations, drift,
                   export (runs the package in a clean folder), graph routing, API end-to-end
benchmarks/        reproducible benchmark script and results
examples/          sample datasets (+ telco_churn_next_month.csv, a shifted batch for the drift demo)
```

## Security notes and limitations

* The code-generation guard is defence in depth, not a security boundary. For multi-tenant use, run
  generated scripts in a throwaway container (gVisor/Firecracker) with no network.
* No authentication: deploy behind your own auth proxy.
* Single-node SQLite registry; swap for Postgres to run several API replicas.
* No time-series mode yet: rows are split at random, so data with a time order needs a walk-forward
  split (planned).
* Shapley values are Monte Carlo estimates (default 48-64 permutations); they are exact in sum but each
  value carries sampling noise of roughly ±1 point.

## Credits

Built by [@Pranaavvvv](https://github.com/Pranaavvvv) with Raksha Bafna, who co-built the original
hackathon version. Version 2 rewrote the ML engine, agent graph, API, tests and deployment.
