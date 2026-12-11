import asyncio

import pandas as pd

from stratum.mcp_server import dispatch_tool
from stratum.session import get_assurance_records, get_experiment_specs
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
        "primary_metric": "average_precision",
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
    assert get_experiment_specs(profile["sid"]) == []
