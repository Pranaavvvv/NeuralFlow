"""Reporting: a deterministic model card plus an (optional) LLM-written executive summary."""
import json
import os
import zipfile

from backend.app import llm
from backend.app.database import update_experiment, upsert_model
from backend.app.models import PipelineState
from backend.app.paths import artifact, artifacts_dir
from backend.app.telemetry import publish_event, publish_log

NODE = "Reporting"


def _load(sid: str, name: str):
    with open(artifact(sid, name), encoding="utf-8") as f:
        return json.load(f)


def _fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def build_model_card(state: PipelineState) -> str:
    sid = state["session_id"]
    board, tuning, holdout = _load(sid, "leaderboard.json"), _load(sid, "tuning_report.json"), _load(sid, "holdout.json")
    profile, expl = _load(sid, "profile.json"), _load(sid, "explainability.json")
    metric = tuning["metric"]
    lines = [
        f"# Model card: {tuning['model_name']}",
        "",
        f"**Goal:** {state['prompt']}",
        f"**Task:** {profile['task_type']}  |  **Target:** `{profile['target']}`  |  "
        f"**Rows:** {profile['n_rows']:,}  |  **Optimised metric:** {metric}",
        "",
        "## Results",
        "",
        f"- Cross-validated {metric}: **{_fmt(tuning['cv_score'])}**",
    ]
    if "baseline" in holdout:
        b = holdout["baseline"]
        lines.append(f"- Holdout {b['metric']} (never seen during selection or tuning): **{_fmt(b['model'])}** "
                     f"vs. {_fmt(b['dummy'])} for a majority/mean baseline")
    scalar = {k: v for k, v in holdout.items() if not isinstance(v, (dict, list))}
    if scalar:
        lines.append("- Holdout metrics: " + ", ".join(f"{k}={_fmt(v)}" for k, v in scalar.items()))
    if tuning.get("n_trials"):
        verdict = "accepted" if tuning.get("improved") else "rejected, defaults kept (no CV gain)"
        lines.append(f"- Tuning: {tuning['search_method']}, {tuning['n_trials']} trials "
                     f"({tuning.get('n_pruned', 0)} pruned), {verdict}")
    if tuning.get("best_parameters"):
        lines.append(f"- Parameters: `{json.dumps(tuning['best_parameters'])}`")
    for e in tuning.get("ensembles") or []:
        verdict = "selected" if e["selected"] else "not selected (needs a clear gain over the best single model)"
        lines.append(f"- {e['model_name']}: CV {metric} {_fmt(e['cv_mean'])} ± {_fmt(e['cv_std'])}, {verdict}")
    if tuning.get("class_weighted"):
        lines.append("- Imbalanced target: models trained with balanced class weights")
    if tuning.get("threshold") is not None:
        lines.append(f"- Decision threshold: {tuning['threshold']:.2f} (tuned on out-of-fold training predictions "
                     f"for {tuning.get('threshold_objective')})")
    fe_path = artifact(sid, "feature_engineering.json")
    if os.path.exists(fe_path):
        fe = _load(sid, "feature_engineering.json")
        if fe.get("enabled"):
            lines += ["", "## Feature engineering agent", "",
                      f"Proposals from the {'LLM' if fe['source'] == 'llm' else 'heuristic proposer'}, validated by "
                      f"{fe['validation']}. Probe {fe['metric']}: {_fmt(fe['baseline_score'])} -> {_fmt(fe['final_score'])}.", "",
                      "| Feature | Expression | Gain | Decision |", "|---|---|---|---|"]
            for d in fe["decisions"]:
                gain = f"{d['gain']:+.4f}" if d.get("gain") is not None else "-"
                lines.append(f"| {d['name']} | `{d['expression']}` | {gain} | {d['status']} |")
    lines += ["", "## Leaderboard", "", f"| Rank | Model | {metric} (CV mean ± std) | Fit time |", "|---|---|---|---|"]
    for i, r in enumerate(board, 1):
        if r.get("status", "ok") != "ok":
            lines.append(f"| - | {r['model_name']} | {r.get('status')} | - |")
            continue
        lines.append(f"| {i} | {r['model_name']} | {_fmt(r['cv_mean'])} ± {_fmt(r['cv_std'])} | {r['fit_seconds']:.1f}s |")
    lines += ["", "## Most influential features", "", "| Feature | Importance |", "|---|---|"]
    for f in expl["features"][:10]:
        lines.append(f"| {f['feature']} | {f['importance']:.4f} ± {f['std']:.4f} |")
    lines += ["", "## Data notes", ""]
    for col, why in profile["dropped"].items():
        lines.append(f"- Dropped `{col}`: {why}")
    for w in profile["warnings"]:
        lines.append(f"- {w}")
    if not profile["dropped"] and not profile["warnings"]:
        lines.append("- No issues detected.")
    lines += ["", "## Using the model", "",
              f"`POST /api/v1/predict/{sid}` with `{{\"rows\": [{{...}}]}}`, or load `model.joblib` "
              "(a dict whose `pipeline` includes all preprocessing and accepts raw CSV-shaped rows)."]
    return "\n".join(lines) + "\n"


SUMMARY_PROMPT = """You are a principal ML engineer writing for a product manager.
Here is the model card from an AutoML run:

{card}

Write two short paragraphs: (1) what was built and how good it really is, using the holdout and
baseline numbers; (2) the most useful next steps (data, features or modelling) to improve it.
Be concrete and honest about limitations. Markdown, no headings."""


def report_node(state: PipelineState) -> dict:
    sid = state["session_id"]
    publish_event(sid, NODE, "STARTED", "Writing model card")
    card = build_model_card(state)
    with open(artifact(sid, "model_card.md"), "w", encoding="utf-8") as f:
        f.write(card)

    summary = llm.ask(SUMMARY_PROMPT.format(card=card), max_tokens=800)
    if summary:
        publish_log(sid, "Executive summary written by LLM.")
    else:
        publish_log(sid, "LLM unavailable: using the model card as the report.")
    with open(artifact(sid, "recommendation.md"), "w", encoding="utf-8") as f:
        f.write((summary.strip() + "\n\n---\n\n" if summary else "") + card)
    publish_event(sid, NODE, "COMPLETED", "Report ready")
    return {}


def finalize_node(state: PipelineState) -> dict:
    sid = state["session_id"]
    out_dir = artifacts_dir(sid)
    zip_path = os.path.join(out_dir, "experiment_artifacts.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(os.listdir(out_dir)):
            if name != "experiment_artifacts.zip":
                z.write(os.path.join(out_dir, name), name)

    holdout = state.get("holdout") or {}
    holdout_score = holdout.get("baseline", {}).get("model", holdout.get("silhouette"))
    update_experiment(
        sid,
        status="completed",
        best_model=state.get("best_model_name"),
        metric=state.get("metric"),
        score=state.get("cv_score"),
        holdout_score=holdout_score,
        task_type=state.get("task_type"),
        target_column=state.get("target_column"),
        n_rows=state.get("n_rows"),
        artifact_path=zip_path,
    )
    upsert_model(sid, f"{state.get('best_model_name')} pipeline", holdout_score or state.get("cv_score") or 0.0,
                 state.get("metric") or "")
    publish_log(sid, "Artifacts bundled and model registered.")
    return {"current_phase": "Completed"}
