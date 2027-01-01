import asyncio
import importlib.util
import json
import shlex
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from stratum.cli import main
from stratum.data.splitter import run_split
from stratum.mcp_server import dispatch_tool
from stratum.session import get_run, save_artifact
from stratum.tools.tool_profile import run_profile


@pytest.fixture
def cli(capsys, monkeypatch):
    def call(*args, terminal=False):
        monkeypatch.setattr(sys.stdout, "isatty", lambda: terminal, raising=False)
        code = main([str(item) for item in args])
        out = capsys.readouterr().out
        return code, out if terminal else json.loads(out)
    return call


@pytest.fixture
def orders(tmp_path):
    rng = np.random.default_rng(0)
    size = rng.normal(size=120)
    late = (size + rng.normal(size=120) > 0).astype(int)
    path = tmp_path / "my orders.csv"
    pd.DataFrame({
        "size": size, "noise": rng.normal(size=120), "refund_paid": late * 10 + rng.normal(size=120) / 10,
        "ordered": pd.date_range("2024-01-01", periods=120).strftime("%Y-%m-%d")[rng.permutation(120)],
        "shop": rng.integers(0, 12, 120), "late": late,
    }).to_csv(path, index=False)
    return path


def test_inspect_leads_to_a_command_that_trains(cli, orders):
    assert cli("inspect", orders)[1]["question"] == "Which column do you want to predict?"

    code, result = cli("inspect", orders, "--target", "late")
    assert code == 0
    assert result["risks"][0]["column"] == "refund_paid"
    assert {"refund_paid", "ordered"} <= set(result["excluded_features"])
    code, text = cli("inspect", orders, "--target", "late", terminal=True)
    assert "Main risk: `refund_paid`" in text and result["next_command"] in text

    command = shlex.split(result["next_command"])[1:]
    fast = ["--model", "logistic_regression", "--params", "{}"]
    code, text = cli(*command, *fast, terminal=True)
    assert code == 0, text
    assert "better than guessing" in text and "simple guess" in text


def test_flagged_column_is_blocked_until_the_user_keeps_it(cli, orders):
    cli("inspect", orders, "--target", "late")
    base = ["train", orders, "--target", "late", "--model", "logistic_regression", "--params", "{}"]
    code, text = cli(*base, terminal=True)
    assert code == 1 and "--keep-feature refund_paid" in text
    code, result = cli(*base, "--keep-feature", "refund_paid")
    assert code == 0, result
    # The answer is remembered rather than asked again.
    risks = cli("inspect", orders, "--target", "late")[1]["risks"]
    assert "refund_paid" not in {item["column"] for item in risks}


def test_repeated_id_suggests_a_group_split(cli, tmp_path):
    data = tmp_path / "visits.csv"
    pd.DataFrame({
        "patient_id": np.repeat(range(20), 3), "x": np.random.default_rng(1).normal(size=60), "y": [0, 1, 1] * 20,
    }).to_csv(data, index=False)
    result = cli("inspect", data, "--target", "y")[1]
    assert "--group-col patient_id" in result["next_command"]


def _plan_time_validation(path):
    """An agent's design: a predefined later test set, and tuning folds that follow time."""
    rows = pd.read_csv(path)
    sid = run_profile(str(path), target="late")["sid"]
    split = run_split(str(path), "late", mode="predefined", split_col="part", sid=sid)
    plan = asyncio.run(dispatch_tool("stratum_assurance_plan", {"file": str(path), "sid": sid, "spec": {
        "experiment_id": "exp", "version": 1, "objective": "Predict late orders", "task": "classification",
        "target_column": "late", "row_unit": "one row per order", "prediction_time": "ordered",
        "feature_availability": {name: {"state": "confirmed"} for name in rows.columns.drop(["late", "part"])},
        "split_policy": {"strategy": "predefined", "split_col": "part"},
        "validation_plan": {"strategy": "time_series", "time_column": "ordered", "n_splits": 3, "rationale": "Time"},
        "primary_metric": "accuracy", "metric_direction": "maximize",
    }}))
    assert "error" not in plan, plan
    ready = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(path), "sid": sid, "split_id": split["split_id"],
    }))
    assert ready["assessment_status"] == "ready_for_training", ready
    return ["--sid", sid, "--split-id", split["split_id"]]


@pytest.mark.parametrize("design", [
    [], ["--time-col", "ordered"], ["--group-col", "shop"], "predefined", "time validation",
])
def test_exported_script_reproduces_the_model_and_rule(cli, orders, tmp_path, capsys, design):
    rows = pd.read_csv(orders)
    rows["part"] = np.where(pd.to_datetime(rows["ordered"]) < "2024-04-05", "train", "test")
    rows.to_csv(orders, index=False)
    if design == "predefined":
        split = run_split(str(orders), "late", mode="predefined", split_col="part")
        design = ["--sid", split["sid"], "--split-id", split["split_id"]]
    elif design == "time validation":
        rows.drop(columns="refund_paid").to_csv(orders, index=False)  # Its leak would block this design.
        design = _plan_time_validation(orders)
    # A predefined split's own column is never a feature, so it cannot be excluded again.
    left_out = ",".join(name for name in ("refund_paid", "ordered", "part") if name in pd.read_csv(orders, nrows=0) and not (
        name == "part" and "--split-id" in design))
    code, run = cli(
        "train", orders, "--target", "late", *design, "--model", "random_forest",
        "--params", '{"n_estimators": 20}', "--exclude-feature", left_out,
    )
    assert code == 0, run
    rule = {"positive_label": 1, "threshold": .6, "top_k": None}
    save_artifact(run["sid"], "operating_point", str(orders), model_id=run["model_id"], metadata={"rule": rule})
    script = tmp_path / "retrain.py"
    assert cli("export", run["model_id"], "--output", script)[0] == 0

    spec = importlib.util.spec_from_file_location("exported", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(str(orders), str(tmp_path / "again.joblib"))
    assert "not the CSV" not in capsys.readouterr().out
    rows = pd.read_csv(orders)
    X = rows[module.FEATURES]
    original = joblib.load(get_run(run["model_id"])["artifact_path"])
    original = getattr(original, "estimator", original)
    expected = original.predict_proba(X)
    np.testing.assert_allclose(joblib.load(tmp_path / "again.joblib").predict_proba(X), expected)
    np.testing.assert_array_equal(module.apply_rule(original, X), expected[:, 1] >= .6)
    assert len(module.split_rows(rows)[1]) == run["split_metadata"]["test_rows"]
