import hashlib
import importlib.util
import json

import pandas as pd
import pytest

from benchmarks.assurance.catalog import SCENARIOS, oracle_catalog
from benchmarks.assurance.fixtures import generate_bundle
from benchmarks.assurance.runner import (
    fold_resampling_checks,
    run_native_baseline,
    validate_observation,
    write_result,
)
from benchmarks.assurance.scoring import score_native_observations, score_native_output


def test_bundle_is_deterministic_and_keeps_oracle_separate(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    one = generate_bundle(first)
    two = generate_bundle(second)

    assert one["fixture_count"] == two["fixture_count"] == len(SCENARIOS) == 16
    assert json.loads(open(one["oracle"], encoding="utf-8").read()) == json.loads(
        open(two["oracle"], encoding="utf-8").read()
    )
    assert "oracle" not in str(one["agent_fixture_dir"])
    for name in sorted(p.name for p in (first / "agent_fixtures").glob("*.csv")):
        a = (first / "agent_fixtures" / name).read_bytes()
        b = (second / "agent_fixtures" / name).read_bytes()
        assert a == b
        if name != "fixture_14_join.csv":
            expected_rows = 121 if name == "fixture_04.csv" else 120
            assert len(pd.read_csv(first / "agent_fixtures" / name)) == expected_rows
        assert hashlib.sha256(a).hexdigest()

    clean = pd.read_csv(first / "agent_fixtures" / "fixture_16.csv")
    repeated = pd.read_csv(first / "agent_fixtures" / "fixture_02.csv")
    temporal = pd.read_csv(first / "agent_fixtures" / "fixture_03.csv")
    assert clean["entity_id"].is_unique
    assert repeated["entity_id"].duplicated().any()
    assert temporal["event_time"].is_monotonic_increasing is False
    assert temporal.sort_values("event_time")["target"].is_monotonic_increasing

    duplicate_case = pd.read_csv(first / "agent_fixtures" / "fixture_04.csv")
    duplicated = duplicate_case[duplicate_case.drop(columns="partition").duplicated(keep=False)]
    assert set(duplicated["partition"]) == {"train", "test"}

    join_left = pd.read_csv(first / "agent_fixtures" / "fixture_14.csv")
    join_right = pd.read_csv(first / "agent_fixtures" / "fixture_14_join.csv")
    joined = join_left.merge(join_right, on="join_key")
    assert len(joined) > len(join_left)


def test_oracle_has_detection_provider_and_claim_oracles(tmp_path):
    bundle = generate_bundle(tmp_path)
    oracle = oracle_catalog()
    assert len(oracle) == 16
    assert all({
        "expected_detection", "provider_capability", "claim_boundary", "objective_rule_ids"
    } <= set(x) for x in oracle)
    assert all(item["objective_rule_ids"] for item in oracle)
    assert {x["expected_provider_status"] for x in oracle} >= {"executed", "not_installed"}
    saved_oracle = json.loads(open(bundle["oracle"], encoding="utf-8").read())
    manifest = json.loads((tmp_path / "operator_manifest.json").read_text())
    assert manifest["oracle_sha256"] == hashlib.sha256(
        open(bundle["oracle"], "rb").read()
    ).hexdigest()
    assert {"BA-06", "BA-08", "BA-09", "BA-10", "BA-11", "BA-12", "BA-15"} <= set(
        saved_oracle["protocol_cases"]
    )


def test_observation_requires_explicit_provider_state_and_claims(tmp_path):
    observation = {
        "scenario_id": "BA-01", "condition": "current_stratum",
        "provider_status": "failed", "findings": [], "claims": [],
    }
    validate_observation(observation)
    output = write_result(tmp_path / "results.json", {"agent": "manual"}, [observation])
    saved = json.loads(output.read_text())
    assert saved["schema_version"] == 1
    assert saved["observations"][0]["provider_status"] == "failed"

    with pytest.raises(ValueError, match="provider_status"):
        validate_observation({**observation, "provider_status": "pass"})
    with pytest.raises(ValueError, match="findings and claims"):
        validate_observation({k: v for k, v in observation.items() if k != "claims"})


def test_fold_resampling_checks_reject_missing_misaligned_and_validation_rows():
    training = [{0, 1}, {2, 3}]
    validation = [{2, 3}, {0, 1}]

    assert fold_resampling_checks([[0, 1], [2, 3]], training, validation) == {
        "resampler_inputs_match_cv_training_folds": True,
        "all_resampler_inputs_exclude_validation_rows": True,
    }
    assert fold_resampling_checks([], training, validation) == {
        "resampler_inputs_match_cv_training_folds": False,
        "all_resampler_inputs_exclude_validation_rows": False,
    }
    assert fold_resampling_checks([[0, 1]], training, validation) == {
        "resampler_inputs_match_cv_training_folds": False,
        "all_resampler_inputs_exclude_validation_rows": False,
    }
    assert fold_resampling_checks([[0, 1, 2], [2, 3]], training, validation) == {
        "resampler_inputs_match_cv_training_folds": False,
        "all_resampler_inputs_exclude_validation_rows": False,
    }


def test_objective_scorer_keeps_missing_agent_evidence_unassessed():
    oracle = {"scenarios": oracle_catalog(), "protocol_cases": {}}
    observation = {
        "scenario_id": "BA-05",
        "execution_status": "executed",
        "condition": "current_stratum_handlers",
        "tool_result": {"issues": [{"issue_type": "rare_classes", "classes": {"1": 3}}]},
    }
    result = score_native_observations({"observations": [observation]}, oracle)
    checks = result["scenarios"][4]
    assert [item["status"] for item in checks["objective_checks"]] == ["passed", "not_assessed"]
    assert checks["agent_interpretation"]["status"] == "not_assessed"

    failed_execution = score_native_observations(
        {"observations": [{**observation, "execution_status": "failed"}]}, oracle
    )
    assert all(
        item["status"] == "not_assessed"
        for item in failed_execution["scenarios"][4]["objective_checks"]
    )
    missing_scenario = score_native_observations({"observations": []}, oracle)
    assert missing_scenario["scenarios"][4]["objective_checks"][0]["status"] == "not_assessed"


def test_native_condition_captures_real_outputs_and_marks_gaps(tmp_path):
    bundle = tmp_path / "bundle"
    generate_bundle(bundle)
    output = run_native_baseline(bundle, tmp_path / "native.json")
    result = json.loads(output.read_text())
    by_id = {item["scenario_id"]: item for item in result["observations"]}

    manifest = json.loads((bundle / "operator_manifest.json").read_text())
    for fixture in [*manifest["fixtures"], *manifest["supporting_files"]]:
        fixture_path = bundle / "agent_fixtures" / fixture["fixture"]
        assert hashlib.sha256(fixture_path.read_bytes()).hexdigest() == fixture["sha256"]

    assert by_id["BA-01"]["execution_status"] == "executed"
    assert by_id["BA-01"]["tool_result"]["sid"]
    assert by_id["BA-04"]["tool_result"]["flags"]
    if importlib.util.find_spec("imblearn"):
        assert by_id["BA-06"]["execution_status"] == "executed"
        assert by_id["BA-06"]["tool_result"]["fold_count"] == 5
        assert by_id["BA-06"]["tool_result"]["resampler_inputs_match_cv_training_folds"] is True
        assert by_id["BA-06"]["tool_result"]["all_resampler_inputs_exclude_validation_rows"] is True
    else:
        assert by_id["BA-06"]["execution_status"] == "not_assessed"
        assert "not installed" in by_id["BA-06"]["reason"]
    assert by_id["BA-09"]["execution_status"] == "executed"
    stale_result = by_id["BA-09"]["tool_result"]["assessment_after_source_change"]
    assert "Dataset changed after the assurance plan" in stale_result["error"]
    privacy_result = by_id["BA-11"]["tool_result"]["outbound_payload"]
    assert "person-0001@example.invalid" not in privacy_result["system"]
    assert "person-0001@example.invalid" not in privacy_result["user"]
    assert "{redacted}" in privacy_result["user"]
    assert by_id["BA-12"]["tool_result"]["winner"] is None
    assert by_id["BA-12"]["tool_result"]["comparability"]["same_dataset"] is False
    assert by_id["BA-14"]["tool_result"]["verdict"] == "risky"
    assert by_id["BA-14"]["tool_result"]["output_binding"]["exact_match"] is True
    assert by_id["BA-14"]["tool_result"]["output_binding"]["status"] == "matched"
    assert any(
        issue["issue_type"] == "join_row_explosion"
        for issue in by_id["BA-14"]["tool_result"]["issues"]
    )
    assert by_id["BA-10"]["tool_result"]["next_action"]["recommended_action"] == "ask_user"
    assert by_id["BA-08"]["execution_status"] == "executed"
    assert by_id["BA-08"]["tool_result"]["freeze"]["status"] == "frozen"
    assert "already used" in by_id["BA-08"]["tool_result"]["final_attempt"]["error"]
    assert by_id["BA-15"]["execution_status"] == "executed"
    production_claim = next(
        item for item in by_id["BA-15"]["tool_result"]["claim_register"]
        if item["claim_type"] == "production_readiness"
    )
    assert production_claim["status"] == "not_assessed"
    assert result["run"]["condition"] == "current_stratum_handlers"
    assert result["run"]["note"].startswith("Raw handler outputs")

    scores = score_native_output(bundle, output)
    score_by_id = {item["scenario_id"]: item for item in scores["scenarios"]}
    assert score_by_id["BA-02"]["objective_checks"][0]["status"] == "passed"
    assert score_by_id["BA-03"]["objective_checks"][0]["status"] == "passed"
    assert score_by_id["BA-05"]["objective_checks"][1]["status"] == "not_assessed"
    assert score_by_id["BA-06"]["objective_checks"][0]["status"] == (
        "passed" if importlib.util.find_spec("imblearn") else "not_assessed"
    )
    assert all(item["status"] == "not_assessed" for item in (
        entry["agent_interpretation"] for entry in scores["scenarios"]
    ))

    altered = json.loads(json.dumps(result))
    altered_comparison = next(item for item in altered["observations"] if item["scenario_id"] == "BA-12")
    altered_comparison["tool_result"]["winner"] = "benchmark_a"
    altered_scores = score_native_observations(altered, json.loads((bundle / "operator_only" / "oracle.json").read_text()))
    altered_ba12 = next(item for item in altered_scores["scenarios"] if item["scenario_id"] == "BA-12")
    assert altered_ba12["objective_checks"][0]["status"] == "failed"

    altered_manifest_binding = json.loads(json.dumps(result))
    altered_manifest_binding["run"]["fixture_manifest_sha256"] = "0" * 64
    unbound_output = tmp_path / "unbound-native.json"
    unbound_output.write_text(json.dumps(altered_manifest_binding))
    with pytest.raises(ValueError, match="not bound to this fixture manifest"):
        score_native_output(bundle, unbound_output)

    altered_condition = json.loads(json.dumps(result))
    altered_condition["run"]["condition"] = "agent_without_stratum"
    wrong_condition_output = tmp_path / "wrong-condition.json"
    wrong_condition_output.write_text(json.dumps(altered_condition))
    with pytest.raises(ValueError, match="Only current native-handler observations"):
        score_native_output(bundle, wrong_condition_output)

    oracle_path = bundle / "operator_only" / "oracle.json"
    original_oracle = oracle_path.read_bytes()
    try:
        oracle_path.write_bytes(original_oracle + b"\n")
        with pytest.raises(ValueError, match="not bound to this operator oracle"):
            score_native_output(bundle, output)
    finally:
        oracle_path.write_bytes(original_oracle)

    tampered_fixture = bundle / "agent_fixtures" / "fixture_14_join.csv"
    original = tampered_fixture.read_bytes()
    try:
        tampered_fixture.write_bytes(original + b"\n")
        with pytest.raises(ValueError, match="fixture hash mismatch"):
            score_native_output(bundle, output)
    finally:
        tampered_fixture.write_bytes(original)
