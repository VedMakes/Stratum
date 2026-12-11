import asyncio
import hashlib
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from stratum.mcp_server import dispatch_tool
from stratum.session import get_assurance_records, get_experiment_specs, get_run
from stratum.tools.tool_profile import run_profile


def _spec():
    return {
        "experiment_id": "exp_plan",
        "version": 1,
        "objective": "Estimate the supplied outcome",
        "task": "classification",
        "target_column": "target",
        "row_unit": "one row per observed entity",
        "prediction_time": "snapshot_time",
        "feature_availability": {"feature": {"state": "unknown"}},
        "split_policy": {"strategy": "temporal", "time_column": "snapshot_time"},
        "primary_metric": "f1",
        "metric_direction": "maximize",
    }


def test_mcp_assurance_plan_binds_real_source_and_preserves_unknowns(tmp_path):
    source = tmp_path / "input.csv"
    pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "snapshot_time": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
        "target": [0, 1, 0, 1],
    }).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")

    result = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": _spec(),
    }))

    assert "error" not in result
    assert result["assessment_status"] == "blocked"
    assert result["dataset_fingerprint"]
    assert result["findings"][0]["rule_id"] == "FEATURE_AVAILABILITY_UNKNOWN"
    assert all(item["status"] == "not_assessed" for item in result["planned_capabilities"])
    records = get_assurance_records(profile["sid"])
    assert records["findings"][0]["status"] == "blocked"
    assert get_experiment_specs(profile["sid"])[0]["dataset_fingerprint"] == result["dataset_fingerprint"]


def test_assurance_plan_rejects_wrong_session_dataset_and_absent_feature(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    data = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})
    data.to_csv(first, index=False)
    data.to_csv(second, index=False)
    profile = run_profile(str(first), target="target")

    wrong_file = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(second), "sid": profile["sid"], "spec": _spec(),
    }))
    assert "does not match this session" in wrong_file["error"]

    invalid_spec = _spec()
    invalid_spec["feature_availability"] = {"invented_feature": {"state": "confirmed"}}
    missing_feature = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(first), "sid": profile["sid"], "spec": invalid_spec,
    }))
    assert "features are absent" in missing_feature["error"]
    unsupported_metric = _spec()
    unsupported_metric["primary_metric"] = "average_precision"
    unsupported = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(first), "sid": profile["sid"], "spec": unsupported_metric,
    }))
    assert "model API does not support" in unsupported["error"]
    assert get_experiment_specs(profile["sid"]) == []


def test_training_cannot_bypass_unfinished_assurance_plan(tmp_path, monkeypatch):
    from stratum.tools import tool_train

    source = tmp_path / "input.csv"
    pd.DataFrame({"feature": [1, 2, 3, 4], "target": [0, 1, 0, 1]}).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    plan_spec = _spec()
    plan_spec["feature_availability"] = {"feature": {"state": "confirmed"}}
    planned = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": plan_spec,
    }))
    assert planned["assessment_status"] == "planned"

    def unexpected_training(*args, **kwargs):
        raise AssertionError("model fitting must not start before assurance completes")

    monkeypatch.setattr(tool_train, "core_train", unexpected_training)
    result = tool_train.run_train(str(source), "target", sid=profile["sid"])

    assert "ready_for_training assurance assessment" in result["error"]
    assert result["assessment_status"] == "planned"


def test_assurance_assess_executes_checks_and_binds_approval_to_split(tmp_path):
    from stratum.session import get_assurance_records

    source = tmp_path / "input.csv"
    rng = np.random.default_rng(17)
    pd.DataFrame({
        "feature": rng.permutation(100),
        "retained": rng.normal(size=100),
        "excluded": rng.normal(size=100),
        "target": np.tile([0, 1], 50),
    }).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    plan_spec = _spec()
    plan_spec["feature_availability"] = {
        "feature": {"state": "confirmed"},
        "retained": {"state": "confirmed"},
        "excluded": {"state": "rejected"},
    }
    plan_spec["split_policy"] = {"strategy": "stratified"}
    planned = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": plan_spec,
    }))
    assert planned["assessment_status"] == "planned"

    split = asyncio.run(dispatch_tool("stratum_split", {
        "file": str(source), "target": "target", "mode": "stratified", "sid": profile["sid"],
    }))
    assert "error" not in split
    result = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": profile["sid"], "split_id": split["split_id"],
    }))

    assert result["assessment_status"] == "ready_for_training"
    assert result["split_id"] == split["split_id"]
    assert set(result["checks"]) == {
        "provenance", "data_contract", "pandera_data_contract", "label_quality", "leakage",
        "split_contamination", "domain_decisions",
    }
    assert result["checks"]["pandera_data_contract"]["status"] in {"executed", "not_installed"}
    assert result["provider_executions"][0]["scope"] == {
        "data_fingerprint": result["dataset_fingerprint"], "split_id": split["split_id"],
    }
    assert result["training_features"] == ["feature", "retained"]
    assert result["excluded_features"] == ["excluded"]
    records = get_assurance_records(profile["sid"])
    assert records["assessments"][-1]["split_id"] == split["split_id"]
    assert records["assessments"][-1]["status"] == "ready_for_training"
    assert len(records["evidence"]) >= len(result["checks"])
    assert records["provider_executions"][-1]["scope"] == result["provider_executions"][0]["scope"]
    status = asyncio.run(dispatch_tool("stratum_status", {"sid": profile["sid"]}))
    report = asyncio.run(dispatch_tool("stratum_report", {"sid": profile["sid"]}))
    assert (
        status["assurance"]["provider_executions"][-1]["status"]
        == result["checks"]["pandera_data_contract"]["status"]
    )
    assert report["assurance"]["assessments"][-1]["assessment_id"] == result["assessment_id"]
    evidence_path = Path(urlparse(records["evidence"][0]["uri"]).path)
    assert evidence_path.is_file()
    assert hashlib.sha256(evidence_path.read_bytes()).hexdigest() == records["evidence"][0]["sha256"]


def test_approved_assessment_trains_only_confirmed_features(tmp_path, monkeypatch):
    from stratum.tools import tool_train

    source = tmp_path / "input.csv"
    rng = np.random.default_rng(23)
    pd.DataFrame({
        "approved": rng.normal(size=120),
        "also_approved": rng.normal(size=120),
        "rejected": rng.normal(size=120),
        "target": np.tile([0, 1], 60),
    }).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    plan_spec = _spec()
    plan_spec["feature_availability"] = {
        "approved": {"state": "confirmed"},
        "also_approved": {"state": "confirmed"},
        "rejected": {"state": "rejected"},
    }
    plan_spec["split_policy"] = {"strategy": "stratified"}
    asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": plan_spec,
    }))
    split = asyncio.run(dispatch_tool("stratum_split", {
        "file": str(source), "target": "target", "mode": "stratified", "sid": profile["sid"],
    }))
    assessed = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": profile["sid"], "split_id": split["split_id"],
    }))
    assert assessed["assessment_status"] == "ready_for_training"

    observed = {}

    class Result:
        study = None
        best_params = {}

        def predict(self, frame):
            return np.zeros(len(frame), dtype=int)

        def predict_proba(self, frame):
            return np.tile([0.6, 0.4], (len(frame), 1))

        def evaluate(self, frame, target):
            return {"accuracy": float(np.mean(self.predict(frame) == np.asarray(target)))}

        def get_feature_importance(self, frame, target):
            return [{"name": name, "importance": 1.0} for name in frame.columns]

        def save(self, path):
            path.write_bytes(b"model")
            return path

        def summarize_trials(self):
            return []

        def get_pipeline_spec(self):
            return {"steps": []}

    def fake_train(task, model, X, y, **kwargs):
        observed["columns"] = list(X.columns)
        observed["metric"] = kwargs["metric"]
        observed["metric_direction"] = kwargs["metric_direction"]
        return Result()

    monkeypatch.setattr(tool_train, "core_train", lambda: fake_train)
    conflicting = tool_train.run_train(
        str(source), "target", sid=profile["sid"], split_id=split["split_id"], metric="accuracy",
    )
    assert "conflicts with the active assurance specification" in conflicting["error"]
    conflicting_task = tool_train.run_train(
        str(source), "target", sid=profile["sid"], split_id=split["split_id"], task="regression",
    )
    assert "Requested task conflicts" in conflicting_task["error"]
    trained = tool_train.run_train(
        str(source), "target", sid=profile["sid"], split_id=split["split_id"],
    )

    assert "error" not in trained
    assert observed["columns"] == ["approved", "also_approved"]
    assert observed["metric"] == plan_spec["primary_metric"]
    assert observed["metric_direction"] == plan_spec["metric_direction"]
    assert get_run(trained["model_id"])["feature_names"] == observed["columns"]


def test_null_target_labels_are_reported_as_dataset_fault(tmp_path):
    from stratum.session import get_assurance_records

    source = tmp_path / "unlabeled.csv"
    pd.DataFrame({
        "feature": range(20), "target": [0, 1] * 9 + [None, None],
    }).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    plan_spec = _spec()
    plan_spec["feature_availability"] = {"feature": {"state": "confirmed"}}
    plan_spec["split_policy"] = {"strategy": "random"}
    asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": plan_spec,
    }))
    split = asyncio.run(dispatch_tool("stratum_split", {
        "file": str(source), "target": "target", "mode": "random", "sid": profile["sid"],
    }))
    assert "error" not in split

    result = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": profile["sid"], "split_id": split["split_id"],
    }))

    assert result["assessment_status"] == "failed"
    assert result["failure_type"] == "dataset_fault"
    assert result["checks"]["label_quality"]["issues"][0]["issue_type"] == "null_labels"
    assert "split_contamination" in result["checks_not_run"]
    assert get_assurance_records(profile["sid"])["assessments"][-1]["status"] == "failed"
