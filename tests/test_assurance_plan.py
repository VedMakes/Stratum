import asyncio
import hashlib
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from stratum.mcp_server import dispatch_tool
from stratum.assurance import ExperimentSpec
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


def _ready_assessment(tmp_path):
    source = tmp_path / "invalidation.csv"
    rng = np.random.default_rng(91)
    pd.DataFrame({
        "feature": rng.normal(size=120),
        "target": np.tile([0, 1], 60),
    }).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    spec = _spec()
    spec["experiment_id"] = "exp_invalidation"
    spec["feature_availability"] = {"feature": {"state": "confirmed"}}
    spec["split_policy"] = {"strategy": "stratified"}
    planned = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": spec,
    }))
    split = asyncio.run(dispatch_tool("stratum_split", {
        "file": str(source), "target": "target", "mode": "stratified", "sid": profile["sid"],
    }))
    assessed = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": profile["sid"], "split_id": split["split_id"],
    }))
    assert planned["assessment_status"] == "planned"
    assert assessed["assessment_status"] == "ready_for_training"
    return source, profile["sid"], split, planned, assessed, spec


def test_mcp_assurance_plan_binds_real_source_and_preserves_unknowns(tmp_path):
    source = tmp_path / "input.csv"
    pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "snapshot_time": ["2025-01-01", "2025-01-02", "2025-01-03", "2025-01-04"],
        "target": [0, 1, 0, 1],
    }).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")

    result = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"],
        "spec": {**_spec(), "primary_metric": "balanced_accuracy"},
    }))

    assert "error" not in result
    assert result["assessment_status"] == "blocked"
    assert result["dataset_fingerprint"]
    assert result["findings"][0]["rule_id"] == "FEATURE_AVAILABILITY_UNKNOWN"
    assert all(item["status"] == "not_assessed" for item in result["planned_capabilities"])
    records = get_assurance_records(profile["sid"])
    assert records["findings"][0]["status"] == "blocked"
    assert get_experiment_specs(profile["sid"])[0]["dataset_fingerprint"] == result["dataset_fingerprint"]
    from stratum.tools.tool_status import run_status
    status = run_status(sid=profile["sid"])
    health = status["provider_health_checks"]
    assert {item["provider"] for item in health} == {"mlflow", "pandera", "dvc"}
    assert all(item["checked_at"] for item in health)
    for item in health:
        if item["status"] == "available":
            assert item["capabilities"]
            if item["provider"] == "mlflow":
                assert "tracing" in item["capabilities"]
        else:
            assert item["capabilities"] == []
    from stratum.assurance import ProviderHealth
    from stratum.session import save_provider_health
    save_provider_health(ProviderHealth(
        provider="evidently", installed=True, version="0.0.0",
        capabilities=["evaluation", "drift"], status="available",
        checked_at="2025-01-01T00:00:00+00:00", detail=None,
    ))
    refreshed = run_status(sid=profile["sid"])
    assert {item["provider"] for item in refreshed["provider_health_checks"]} == {
        "mlflow", "pandera", "dvc",
    }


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
    unsupported_metric["primary_metric"] = "not_a_scorer"
    unsupported = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(first), "sid": profile["sid"], "spec": unsupported_metric,
    }))
    assert "Unknown primary_metric" in unsupported["error"]
    assert get_experiment_specs(profile["sid"]) == []


def test_assurance_spec_accepts_dynamic_scorer_and_checks_its_direction():
    spec = _spec()
    spec["sid"] = "session_dynamic_metric"
    spec["dataset_fingerprint"] = "sha256:dynamic-metric"
    spec["primary_metric"] = "f1_macro"
    assert ExperimentSpec.from_dict(spec).primary_metric == "f1_macro"

    spec["metric_direction"] = "minimize"
    with pytest.raises(ValueError, match="must be maximize"):
        ExperimentSpec.from_dict(spec)


def test_assurance_plan_rejects_absent_validation_time_column(tmp_path):
    source = tmp_path / "without_time.csv"
    pd.DataFrame({"feature": [1, 2, 3, 4], "target": [0, 1, 0, 1]}).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    spec = _spec()
    spec["validation_plan"] = {
        "strategy": "time_series", "time_column": "missing_time",
        "n_splits": 2, "rationale": "Explicitly requested temporal validation",
    }

    result = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": spec,
    }))

    assert "validation_plan.time_column 'missing_time' is absent" in result["error"]
    assert get_experiment_specs(profile["sid"]) == []


def test_assurance_plan_rejects_time_validation_with_group_outer_split(tmp_path):
    source = tmp_path / "group_time.csv"
    pd.DataFrame({
        "feature": range(8), "snapshot_time": pd.date_range("2025-01-01", periods=8),
        "entity": ["a", "b"] * 4, "target": [0, 1] * 4,
    }).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    spec = _spec()
    spec["feature_availability"] = {"feature": {"state": "confirmed"}}
    spec["split_policy"] = {"strategy": "group", "group_col": "entity"}
    spec["validation_plan"] = {
        "strategy": "time_series", "time_column": "snapshot_time",
        "n_splits": 2, "rationale": "Ordered validation",
    }

    result = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": spec,
    }))

    assert "requires a temporal or predefined chronological outer split" in result["error"]
    assert get_experiment_specs(profile["sid"]) == []


def test_assurance_blocks_nonchronological_predefined_outer_split(tmp_path):
    source = tmp_path / "interleaved_time.csv"
    frame = pd.DataFrame({
        "feature": np.arange(80),
        "snapshot_time": pd.date_range("2025-01-01", periods=80),
        "partition": np.where(np.arange(80) % 2 == 0, "train", "test"),
        "target": np.tile([0, 1], 40),
    }).sample(frac=1, random_state=19)
    frame.to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    spec = _spec()
    spec["feature_availability"] = {"feature": {"state": "confirmed"}}
    spec["split_policy"] = {
        "strategy": "predefined", "split_col": "partition",
        "train_value": "train", "test_value": "test",
    }
    spec["validation_plan"] = {
        "strategy": "time_series", "time_column": "snapshot_time",
        "n_splits": 3, "rationale": "Evaluate future observations",
    }
    planned = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(source), "sid": profile["sid"], "spec": spec,
    }))
    split = asyncio.run(dispatch_tool("stratum_split", {
        "file": str(source), "target": "target", "mode": "predefined",
        "split_col": "partition", "sid": profile["sid"],
    }))

    assessed = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": profile["sid"], "split_id": split["split_id"],
    }))

    assert planned["assessment_status"] == "planned"
    assert assessed["assessment_status"] == "blocked"
    assert assessed["checks"]["temporal_validation_protocol"]["status"] == "failed"
    assert any(
        finding["rule_id"] == "TEMPORAL_OUTER_SPLIT_INVALID"
        for finding in assessed["findings"]
    )


def test_provider_health_reports_unsupported_api_without_claiming_capabilities(monkeypatch):
    import stratum.tools.tool_assurance as assurance_tool

    saved = []
    monkeypatch.setattr(assurance_tool, "version", lambda _package: "0.1")
    monkeypatch.setattr(assurance_tool, "save_provider_health", saved.append)

    def unavailable_api():
        raise ImportError("API missing")

    monkeypatch.setitem(assurance_tool._PROVIDER_API_CHECKS, "example-provider", unavailable_api)
    result = assurance_tool._health("example-provider", ["example-capability"], "2026-01-01T00:00:00+00:00")

    assert result["installed"] is True
    assert result["status"] == "unsupported"
    assert result["capabilities"] == []
    assert saved[0].status == "unsupported"


def test_training_cannot_bypass_unfinished_assurance_plan(tmp_path, monkeypatch):
    from stratum.tools import tool_train

    source = tmp_path / "input.csv"
    pd.DataFrame({"feature": [1, 2, 3, 4], "target": [0, 1, 0, 1]}).to_csv(source, index=False)
    profile = run_profile(str(source), target="target")
    plan_spec = _spec()
    plan_spec["feature_availability"] = {"feature": {"state": "confirmed"}}
    plan_spec["split_policy"] = {"strategy": "stratified"}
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
    plan_spec["primary_metric"] = "balanced_accuracy"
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
        "split_contamination", "domain_decisions", "assessment_runtime",
    }
    assert result["checks"]["pandera_data_contract"]["status"] in {"executed", "not_installed"}
    from stratum.assurance_runtime import assessment_runtime_identity
    assert result["provider_executions"][0]["scope"] == {
        "data_fingerprint": result["dataset_fingerprint"], "split_id": split["split_id"],
        "assessment_runtime": assessment_runtime_identity(),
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
    assert report["experiment_specs"][-1]["experiment_id"] == result["experiment_id"]
    assert report["experiment_specs"][-1]["version"] == result["spec_version"]
    assert report["assurance"]["findings"]
    assert report["assurance"]["evidence"]
    assert report["provider_health_checks"]
    assert any(item["artifact_id"] for item in report["artifacts"])
    from stratum.html_report import render_report_html

    rendered = render_report_html(report)
    for section in (
        "Experiment specifications", "Assurance assessments and normalized evidence",
        "Provider status", "Evaluation and candidate usage", "Artifact index",
    ):
        assert section in rendered
    assert result["assessment_id"] in rendered
    assert result["experiment_id"] in rendered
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
    plan_spec["primary_metric"] = "balanced_accuracy"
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

        def evaluate(self, frame, target, positive_label=None):
            predictions = self.predict(frame)
            return {
                "accuracy": float(accuracy_score(target, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
                "f1_weighted": float(f1_score(target, predictions, average="weighted")),
            }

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
    saved_run = get_run(trained["model_id"])
    assert saved_run["training_policy"]["selection"]["metric"] == "balanced_accuracy"
    assert saved_run["evaluation"]["comparison"]["metric"] == "balanced_accuracy"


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


def test_source_change_marks_assessment_stale_and_preserves_history(tmp_path):
    source, sid, split, planned, assessed, _ = _ready_assessment(tmp_path)
    changed = pd.read_csv(source)
    changed.loc[0, "feature"] += 1
    changed.to_csv(source, index=False)

    result = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": sid, "split_id": split["split_id"],
    }))

    records = get_assurance_records(sid)
    old_assessment = next(
        item for item in records["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )
    assert "Dataset changed" in result["error"]
    assert set(result["invalidated_assessments"]) == {
        planned["assessment_id"], assessed["assessment_id"],
    }
    assert old_assessment["status"] == "stale"
    assert records["invalidations"][-1]["trigger"] == "source_fingerprint_changed"
    assert records["invalidations"][-1]["previous_status"] == "ready_for_training"
    assert records["findings"]
    assert records["provider_executions"]
    from stratum.tools.tool_status import run_status
    handoff = run_status(sid=sid)["assurance"]
    assert handoff["provider_executions"][-1]["parent_assessment_status"] == "stale"
    assert handoff["provider_executions"][-1]["assessment_stale"] is True


def test_assurance_handoff_resolves_evidence_parent_from_scope():
    from stratum.tools.tool_status import _assurance_handoff

    records = _assurance_handoff({
        "assessments": [{"assessment_id": "assess_1", "status": "ready_for_training"}],
        "findings": [],
        "provider_executions": [],
        "evidence": [{
            "evidence_id": "evidence_1",
            "scope": {"assessment_id": "assess_1"},
        }],
    })

    assert records["evidence"][0]["parent_assessment_status"] == "ready_for_training"
    assert records["evidence"][0]["assessment_stale"] is False


def test_assessment_runtime_change_stales_assessment_before_training(tmp_path, monkeypatch):
    source, sid, split, _, assessed, _ = _ready_assessment(tmp_path)
    import stratum.assurance_runtime as runtime
    current = runtime.assessment_runtime_identity()
    changed = {
        **current,
        "packages": {**current["packages"], "numpy": "different-version"},
    }

    monkeypatch.setattr(runtime, "assessment_runtime_identity", lambda: changed)

    result = asyncio.run(dispatch_tool("stratum_train", {
        "file": str(source), "target": "target", "sid": sid,
        "split_id": split["split_id"],
    }))

    records = get_assurance_records(sid)
    prior = next(
        item for item in records["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )
    assert "assessment runtime changed" in result["error"]
    assert result["assessment_status"] == "stale"
    assert result["recommended_action"] == "rerun_assurance_assessment"
    assert result["assessment_runtime_changes"][0]["current_runtime"] == changed
    assert prior["status"] == "stale"
    assert records["invalidations"][-1]["trigger"] == "assessment_runtime_changed"


def test_matching_assessment_runtime_keeps_assessment_current(tmp_path):
    from stratum.assurance_runtime import assessment_runtime_identity, assessment_runtime_mismatches

    current_runtime = assessment_runtime_identity()
    records = {"provider_executions": [{
        "assessment_id": "assessment", "provider": "pandera",
        "scope": {"assessment_runtime": current_runtime},
    }]}

    from unittest.mock import patch
    with patch("stratum.assurance_runtime.assessment_runtime_identity", return_value=current_runtime):
        assert assessment_runtime_mismatches(records["provider_executions"], "assessment") == []


def test_missing_assessment_runtime_snapshot_is_not_treated_as_current():
    from stratum.assurance_runtime import assessment_runtime_mismatches

    missing_execution = assessment_runtime_mismatches([], "assessment")
    assert missing_execution[0]["reason"] == "assessment_runtime_snapshot_missing"

    records = {"provider_executions": [{
        "assessment_id": "assessment", "provider": "pandera", "scope": {},
    }]}

    mismatches = assessment_runtime_mismatches(records["provider_executions"], "assessment")

    assert len(mismatches) == 1
    assert mismatches[0]["recorded_runtime"] is None


def test_assessment_without_required_runtime_versions_is_not_ready(tmp_path, monkeypatch):
    source, sid, split, _, _, _ = _ready_assessment(tmp_path)
    import stratum.tools.tool_assurance as assurance_tool
    from stratum.assurance_runtime import assessment_runtime_identity

    runtime = assessment_runtime_identity()
    runtime["packages"]["numpy"] = None
    monkeypatch.setattr(assurance_tool, "assessment_runtime_identity", lambda: runtime)

    result = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": sid, "split_id": split["split_id"],
    }))

    assert result["assessment_status"] == "blocked"
    assert result["checks"]["assessment_runtime"]["status"] == "not_assessed"
    assert result["checks"]["assessment_runtime"]["missing_required_distributions"] == ["numpy"]
    assert any(item["rule_id"] == "ASSESSMENT_RUNTIME_UNAVAILABLE" for item in result["findings"])


def test_status_marks_assessment_runtime_change_stale(tmp_path, monkeypatch):
    _, sid, _, _, assessed, _ = _ready_assessment(tmp_path)
    import stratum.assurance_runtime as runtime
    from stratum.tools.tool_status import run_status

    current = runtime.assessment_runtime_identity()
    changed = {
        **current,
        "packages": {**current["packages"], "scipy": "different-version"},
    }
    monkeypatch.setattr(runtime, "assessment_runtime_identity", lambda: changed)

    status = run_status(sid=sid)
    prior = next(
        item for item in status["assurance"]["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )

    assert prior["status"] == "stale"
    assert status["assurance"]["invalidations"][-1]["trigger"] == "assessment_runtime_changed"


def test_status_marks_changed_source_stale_before_training(tmp_path):
    source, sid, _, planned, assessed, _ = _ready_assessment(tmp_path)
    changed = pd.read_csv(source)
    changed.loc[0, "feature"] += 1
    changed.to_csv(source, index=False)

    from stratum.tools.tool_status import run_status
    status = run_status(sid=sid)
    prior = next(
        item for item in status["assurance"]["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )
    prior_plan = next(
        item for item in status["assurance"]["assessments"]
        if item["assessment_id"] == planned["assessment_id"]
    )

    assert prior["status"] == "stale"
    assert prior_plan["status"] == "stale"
    assert status["source_freshness"]["status"] == "stale"
    assert status["assurance"]["invalidations"][-1]["trigger"] == "source_fingerprint_changed"


def test_status_marks_modified_split_stale_before_training(tmp_path):
    _, sid, split, _, assessed, _ = _ready_assessment(tmp_path)
    partition = Path(split["test_path"])
    partition.write_bytes(partition.read_bytes() + b"\n")

    from stratum.tools.tool_status import run_status
    status = run_status(sid=sid)
    prior = next(
        item for item in status["assurance"]["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )

    assert prior["status"] == "stale"
    assert status["source_freshness"]["status"] == "stale"
    assert status["assurance"]["invalidations"][-1]["trigger"] == "split_artifact_changed"


def test_status_marks_missing_source_stale(tmp_path):
    source, sid, _, _, assessed, _ = _ready_assessment(tmp_path)
    source.unlink()

    from stratum.tools.tool_status import run_status
    status = run_status(sid=sid)
    prior = next(
        item for item in status["assurance"]["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )

    assert prior["status"] == "stale"
    assert status["source_freshness"]["status"] == "stale"
    assert status["assurance"]["invalidations"][-1]["trigger"] == "source_unavailable"


def test_decision_change_invalidates_ready_assessment(tmp_path):
    source, sid, split, _, assessed, _ = _ready_assessment(tmp_path)
    from stratum.tools.tool_decisions import run_create_decision, run_resolve_decision

    run_create_decision(
        sid=sid, decision_type="deployment_authorization",
        question="Is deployment approved?", why_it_matters="Deployment is a separate operational gate.",
    )
    records = get_assurance_records(sid)
    still_current = next(
        item for item in records["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )
    assert still_current["status"] == "ready_for_training"

    decision = run_create_decision(
        sid=sid, decision_type="row_unit", question="Does each row represent one entity?",
        why_it_matters="The row unit affects the evaluation protocol.", blocking=False,
    )

    records = get_assurance_records(sid)
    old_assessment = next(
        item for item in records["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )
    assert decision["decision_id"]
    assert old_assessment["status"] == "stale"
    assert records["invalidations"][-1]["trigger"] == "decision_created"

    reassessed = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": sid, "split_id": split["split_id"],
    }))
    assert reassessed["assessment_status"] == "ready_for_training"
    resolved = run_resolve_decision(decision["decision_id"], "approve")
    records = get_assurance_records(sid)
    reassessed_record = next(
        item for item in records["assessments"]
        if item["assessment_id"] == reassessed["assessment_id"]
    )
    assert resolved.get("decision", {}).get("status") == "resolved", resolved
    assert reassessed_record["status"] == "stale", records["invalidations"]
    assert any(
        item["assessment_id"] == reassessed["assessment_id"]
        and item["trigger"] == "decision_resolved"
        for item in records["invalidations"]
    )

    training = asyncio.run(dispatch_tool("stratum_train", {
        "file": str(source), "target": "target", "sid": sid,
        "split_id": split["split_id"],
    }))
    assert "error" in training
    assert training["assessment_status"] == "stale"


def test_new_spec_version_invalidates_only_prior_version(tmp_path):
    _, sid, _, _, assessed, spec = _ready_assessment(tmp_path)
    spec["version"] = 2
    spec["objective"] = "Reassess the same prediction objective under a new version"
    planned = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(tmp_path / "invalidation.csv"), "sid": sid, "spec": spec,
    }))

    records = get_assurance_records(sid)
    statuses = {item["assessment_id"]: item["status"] for item in records["assessments"]}
    assert planned["spec_version"] == 2
    assert statuses[assessed["assessment_id"]] == "stale"
    assert statuses[planned["assessment_id"]] == "planned"
    assert records["invalidations"][-1]["trigger"] == "experiment_spec_updated"


def test_policy_version_change_stales_prior_assessment_and_reassessments_use_new_version(
    tmp_path, monkeypatch,
):
    source, sid, split, _, assessed, _ = _ready_assessment(tmp_path)
    import stratum.tools.tool_assurance as assurance_tool

    monkeypatch.setattr(assurance_tool, "ASSURANCE_POLICY_VERSION", "1.3.0")
    result = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": sid, "split_id": split["split_id"],
    }))

    records = get_assurance_records(sid)
    old = next(item for item in records["assessments"]
               if item["assessment_id"] == assessed["assessment_id"])
    new = next(item for item in records["assessments"]
               if item["assessment_id"] == result["assessment_id"])
    assert old["status"] == "stale"
    assert new["status"] == "ready_for_training"
    assert new["policy_version"] == "1.3.0"
    assert assessed["assessment_id"] in result["invalidated_assessments"]
    assert any(
        item["assessment_id"] == assessed["assessment_id"]
        and item["trigger"] == "assurance_policy_updated"
        and item["scope"]["policy_version"] == "1.2.0"
        for item in records["invalidations"]
    )


def test_training_refuses_assessment_from_older_policy_version(tmp_path, monkeypatch):
    source, sid, split, _, assessed, _ = _ready_assessment(tmp_path)
    import stratum.tools.tool_train as train_tool

    monkeypatch.setattr(train_tool, "ASSURANCE_POLICY_VERSION", "1.3.0")
    result = asyncio.run(dispatch_tool("stratum_train", {
        "file": str(source), "target": "target", "sid": sid,
        "split_id": split["split_id"],
    }))

    records = get_assurance_records(sid)
    old = next(item for item in records["assessments"]
               if item["assessment_id"] == assessed["assessment_id"])
    assert "ready_for_training" in result["error"]
    assert result["assessment_status"] == "stale"
    assert assessed["assessment_id"] in result["invalidated_assessments"]
    assert old["status"] == "stale"


def test_status_refreshes_old_policy_assessments(tmp_path, monkeypatch):
    _, sid, _, _, assessed, _ = _ready_assessment(tmp_path)
    import stratum.tools.tool_status as status_tool

    monkeypatch.setattr(status_tool, "ASSURANCE_POLICY_VERSION", "1.3.0")
    status = status_tool.run_status(sid=sid)

    stale = next(
        item for item in status["assurance"]["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )
    assert stale["status"] == "stale"
    assert status["assurance_policy_version"] == "1.3.0"
    assert status["assurance"]["invalidations"][-1]["trigger"] == "assurance_policy_updated"


@pytest.mark.parametrize("partition", ["train", "test"])
def test_modified_saved_split_stales_assessment_for_that_split(tmp_path, partition):
    source, sid, split, _, assessed, _ = _ready_assessment(tmp_path)
    split_path = Path(split[f"{partition}_path"])
    split_path.write_bytes(split_path.read_bytes() + b"\n")

    result = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(source), "sid": sid, "split_id": split["split_id"],
    }))

    records = get_assurance_records(sid)
    stale = next(
        item for item in records["assessments"]
        if item["assessment_id"] == assessed["assessment_id"]
    )
    assert "changed after creation" in result["error"]
    assert assessed["assessment_id"] in result["invalidated_assessments"]
    assert stale["status"] == "stale"
    assert records["invalidations"][-1]["trigger"] == "split_artifact_changed"


@pytest.mark.parametrize("policy, message", [
    ({"strategy": "temporal", "time_column": "nope"}, "time_column 'nope' is absent"),
    ({"strategy": "group", "group_col": "nope"}, "group_col 'nope' is absent"),
    ({"strategy": "stratified", "sed": 1}, "Unknown split_policy fields"),
    ({"strategy": "shuffled"}, "strategy must be one of"),
    ({}, "strategy must be one of"),
])
def test_assurance_plan_rejects_bad_split_policy_before_saving(binary_csv, policy, message):
    sid = run_profile(str(binary_csv), target="target")["sid"]
    spec = {**_spec(), "feature_availability": {"age": {"state": "confirmed"}}, "split_policy": policy}

    result = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(binary_csv), "sid": sid, "spec": spec,
    }))

    assert message in result["error"]
    assert get_experiment_specs(sid) == []


def test_assurance_plan_generates_identity_and_id_column_passes_assessment(binary_csv):
    sid = run_profile(str(binary_csv), target="target")["sid"]
    spec = {
        **_spec(), "feature_availability": {"age": {"state": "confirmed"}},
        "split_policy": {"strategy": "stratified", "id_column": "customer_id"},
    }
    del spec["experiment_id"], spec["version"]

    planned = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(binary_csv), "sid": sid, "spec": spec,
    }))
    split = asyncio.run(dispatch_tool("stratum_split", {
        "file": str(binary_csv), "target": "target", "mode": "stratified", "sid": sid,
    }))
    assessed = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(binary_csv), "sid": sid, "split_id": split["split_id"],
    }))

    assert planned["experiment_id"].startswith("exp_")
    assert planned["spec_version"] == 1
    assert "error" not in assessed
    assert assessed["assessment_status"] == "ready_for_training"
