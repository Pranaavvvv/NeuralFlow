"""Explanations, what-if, drift, thresholds and the export package."""
import io
import os
import subprocess
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from backend.app.ml import engine
from backend.app.ml.drift import compute_drift, ks_test, psi
from backend.app.ml.explain import narrate, shapley_values, what_if
from backend.app.ml.profiling import profile_dataset


@pytest.fixture(scope="module")
def imbalanced_run():
    rng = np.random.default_rng(11)
    n = 800
    df = pd.DataFrame({"temp": rng.normal(300, 5, n), "torque": rng.normal(40, 10, n),
                       "kind": rng.choice(["L", "M", "H"], n)})
    risk = 0.15 * (df["temp"] - 300) + 0.12 * (df["torque"] - 40) + np.where(df["kind"] == "L", 0.8, 0) - 3.2
    df["failure"] = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)
    prof = profile_dataset(df, "failure")
    return df, prof, engine.run_supervised(df, prof, "f1", n_trials=2, tune_top_k=1)


def test_imbalanced_target_gets_class_weights_threshold_and_curves(imbalanced_run):
    df, prof, run = imbalanced_run
    assert prof.is_imbalanced
    assert run.tuning["class_weighted"] is True
    assert 0.05 <= run.tuning["threshold"] <= 0.95
    assert run.tuning["threshold_objective"] == "positive-class f1"
    curves = run.curves
    assert curves["roc"][0] == {"fpr": 0.0, "tpr": 0.0} and curves["roc"][-1] == {"fpr": 1.0, "tpr": 1.0}
    assert len(curves["threshold_sweep"]) == 49 and 0 < curves["average_precision"] <= 1
    assert "recall" in run.holdout and run.holdout["threshold"] == run.tuning["threshold"]
    # every ensemble that was tried is reported, and at most one is selected
    assert sum(e["selected"] for e in run.tuning["ensembles"]) <= 1


def test_shapley_contributions_add_up_to_the_prediction(imbalanced_run):
    *_, run = imbalanced_run
    row = {"temp": 312.0, "torque": 65.0, "kind": "L"}
    exp = shapley_values(run.bundle, row)
    total = sum(c["contribution"] for c in exp["contributions"])
    assert total == pytest.approx(exp["prediction_value"] - exp["base_value"], abs=1e-3)
    assert exp["contributions"][0]["contribution"] > 0  # a hot, high-torque machine is pushed towards failure
    assert "Pushing it up" in narrate(exp, "classification")


def test_what_if_sweeps_numeric_and_categorical(imbalanced_run):
    *_, run = imbalanced_run
    row = {"temp": 300.0, "torque": 40.0, "kind": "M"}
    curve = what_if(run.bundle, row, "torque")
    outs = [p["output"] for p in curve["points"]]
    assert len(outs) >= 10 and outs[-1] > outs[0]  # more torque, more risk
    assert {p["value"] for p in what_if(run.bundle, row, "kind")["points"]} == {"L", "M", "H"}
    with pytest.raises(ValueError):
        what_if(run.bundle, row, "nope")


def test_drift_statistics():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 2000), rng.normal(0, 1, 2000)
    assert ks_test(a, b)[1] > 0.01 and ks_test(a, b + 1)[1] < 1e-6
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)
    assert psi([0.5, 0.5], [0.9, 0.1]) > 0.25


def test_drift_report_flags_shifted_columns(imbalanced_run):
    df, _, run = imbalanced_run
    same, _ = engine.to_frame(run.bundle, df.sample(300, random_state=1))
    assert compute_drift(run.bundle, same)["status"] == "stable"
    shifted = df.sample(300, random_state=2).assign(torque=lambda d: d["torque"] + 25, kind="H")
    X, _ = engine.to_frame(run.bundle, shifted)
    report = compute_drift(run.bundle, X)
    by_name = {f["feature"]: f for f in report["features"]}
    assert report["status"] == "major"
    assert by_name["torque"]["severity"] == "major" and by_name["kind"]["severity"] == "major"
    assert by_name["temp"]["severity"] == "stable"
    assert report["prediction"]["psi"] > 0.1  # more torque -> many more predicted failures


def test_threshold_override_changes_decisions(imbalanced_run):
    *_, run = imbalanced_run
    rows = [{"temp": 300 + i, "torque": 40 + 2 * i, "kind": "M"} for i in range(10)]
    strict = engine.predict(run.bundle, rows, threshold=1.0)["predictions"]
    lenient = engine.predict(run.bundle, rows, threshold=0.0)["predictions"]
    assert strict.count("1") == 0 and lenient.count("1") == 10  # labels keep the CSV's string form


def test_export_package_runs_standalone(imbalanced_run, tmp_path, monkeypatch):
    import joblib

    from backend.app import export

    df, _, run = imbalanced_run
    sid = "export-test"
    monkeypatch.setattr(export, "artifact", lambda s, name: str(tmp_path / name))
    joblib.dump(run.bundle, tmp_path / "model.joblib")
    data = export.build_export(sid, run.bundle)

    out = tmp_path / "unzipped"
    zipfile.ZipFile(io.BytesIO(data)).extractall(out)
    root = out / f"neuralflow-model-{sid[:8]}"
    names = {p.name for p in root.iterdir()}
    assert {"model.joblib", "predictor.py", "serve.py", "Dockerfile", "requirements.txt", "README.md",
            "sample_request.json", "backend"} <= names
    df.drop(columns="failure").head(20).to_csv(tmp_path / "in.csv", index=False)
    # A clean interpreter in the package folder: proves it needs nothing from this repo.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
    subprocess.run([sys.executable, "predictor.py", str(tmp_path / "in.csv"), str(tmp_path / "out.csv")],
                   cwd=root, check=True, env=env, timeout=120)
    scored = pd.read_csv(tmp_path / "out.csv")
    expected = engine.predict(run.bundle, df.drop(columns="failure").head(20).to_dict(orient="records"))["predictions"]
    assert scored["prediction"].astype(str).tolist() == [str(p) for p in expected]
    assert "proba_1" in scored.columns
