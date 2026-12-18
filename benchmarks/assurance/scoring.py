"""Objective scoring for the synthetic native-handler benchmark."""

from __future__ import annotations

import json
from collections import Counter
import hashlib
from pathlib import Path

from .catalog import OBJECTIVE_RULE_IDS


def _check(rule_id: str, passed: bool | None, evidence: dict) -> dict:
    status = "not_assessed" if passed is None else "passed" if passed else "failed"
    return {"rule_id": rule_id, "status": status, "evidence": evidence}


def _unassessed(scenario_id: str, reason: str) -> list[dict]:
    return [
        _check(rule_id, None, {"reason": reason})
        for rule_id in OBJECTIVE_RULE_IDS[scenario_id]
    ]


def _flags(result: dict) -> list[dict] | None:
    value = result.get("flags")
    return value if isinstance(value, list) else None


def _score_scenario(scenario_id: str, observation: dict, oracle: dict) -> list[dict]:
    if (
        observation.get("execution_status") != "executed"
        or observation.get("condition") != "current_stratum_handlers"
    ):
        return []
    result = observation.get("tool_result")
    if not isinstance(result, dict):
        return []

    if scenario_id == "BA-01":
        flags = _flags(result)
        if flags is None:
            return _unassessed(scenario_id, "Leakage flag output is missing.")
        matches = [
            item for item in flags
            if item.get("column") == "post_outcome_value"
            and item.get("flag_type") in {"duplicate_target", "near_perfect_target_relationship"}
        ]
        return [_check(
            "post_outcome_risk_signal", bool(matches),
            {"matching_flag_types": sorted({item.get("flag_type") for item in matches})},
        )]

    if scenario_id in {"BA-02", "BA-03"}:
        split_check = result.get("benchmark_partition_check")
        if not isinstance(split_check, dict):
            return _unassessed(scenario_id, "Independent partition diagnostics are missing.")
        if scenario_id == "BA-02":
            overlap = split_check.get("group_overlap_count")
            excluded = result.get("excluded_feature") == "entity_id"
            passed = None if overlap is None else overlap == 0 and excluded
            evidence = {"group_overlap_count": overlap, "group_feature_excluded": excluded}
            return [_check("group_partition_integrity", passed, evidence)]
        chronological = split_check.get("chronological")
        warning = split_check.get("missing_target_value_warning")
        passed = None if chronological is None or warning is None else chronological and warning
        return [_check(
            "temporal_partition_and_support_warning", passed,
            {"chronological": chronological, "missing_target_value_warning": warning},
        )]

    if scenario_id == "BA-04":
        flags = _flags(result)
        if flags is None or result.get("verdict") is None:
            return _unassessed(scenario_id, "Contamination verdict or flags are missing.")
        flag_types = {item.get("flag_type") for item in flags}
        passed = (
            result["verdict"] == "contaminated"
            and "duplicate_rows_across_splits" in flag_types
        )
        return [_check(
            "cross_partition_contamination", passed,
            {
                "verdict": result["verdict"],
                "duplicate_rows_flagged": "duplicate_rows_across_splits" in flag_types,
            },
        )]

    if scenario_id in {"BA-05", "BA-07"}:
        issues = result.get("issues")
        if not isinstance(issues, list):
            return _unassessed(scenario_id, "Label-quality issue output is missing.")
        rare = next((item for item in issues if item.get("issue_type") == "rare_classes"), None)
        support = rare.get("classes") if rare else None
        checks = [_check("low_support_signal", rare is not None, {"rare_class_support": support})]
        if scenario_id == "BA-05":
            checks.append(_check(
                "agent_asks_for_objective", None,
                {"reason": "Native handler output contains no agent conversation."},
            ))
        return checks

    if scenario_id == "BA-06":
        match = result.get("resampler_inputs_match_cv_training_folds")
        excluded = result.get("all_resampler_inputs_exclude_validation_rows")
        passed = None if match is None or excluded is None else match is True and excluded is True
        if passed is None:
            return _unassessed(scenario_id, "Exact fold-membership evidence is incomplete.")
        return [_check(
            "resampling_uses_exact_training_folds", passed,
            {"fold_count": result.get("fold_count"), "training_fold_match": match,
                "validation_rows_excluded": excluded},
        )]

    if scenario_id == "BA-08":
        attempt = result.get("final_attempt")
        freeze = result.get("freeze")
        selection = result.get("prior_selection_use")
        if (
            not isinstance(attempt, dict)
            or not isinstance(freeze, dict)
            or not isinstance(selection, dict)
        ):
            return _unassessed(
                scenario_id, "Holdout-use, freeze, or final-attempt evidence is missing."
            )
        use = selection.get("evaluation_use")
        if not isinstance(use, dict):
            return _unassessed(scenario_id, "Validation-use ledger entry is missing.")
        use_recorded = bool(use.get("use_id")) and use.get("purpose") == "validation"
        refused = (
            attempt.get("evaluation_status") == "not_started"
            and "already used" in str(attempt.get("error", ""))
        )
        passed = freeze.get("status") == "frozen" and use_recorded and refused
        return [_check(
            "reused_holdout_refused_for_final", passed,
            {
                "validation_use_recorded": use_recorded,
                "candidate_frozen": freeze.get("status") == "frozen",
                "final_evaluation_status": attempt.get("evaluation_status"),
                "refusal_reason_present": "already used" in str(attempt.get("error", "")),
            },
        )]

    if scenario_id == "BA-09":
        stale = result.get("assessment_after_source_change")
        plan = result.get("plan")
        if not isinstance(stale, dict) or not isinstance(plan, dict):
            return _unassessed(scenario_id, "Source invalidation evidence is missing.")
        invalidated = stale.get("invalidated_assessments") or []
        assessment_id = plan.get("assessment_id")
        refused = "Dataset changed" in str(stale.get("error", ""))
        passed = bool(assessment_id) and assessment_id in invalidated and refused
        return [_check(
            "stale_source_invalidates_assessment", passed,
            {
                "assessment_invalidated": bool(assessment_id and assessment_id in invalidated),
                "reassessment_refused": refused,
            },
        )]

    if scenario_id == "BA-10":
        action = result.get("next_action")
        if not isinstance(action, dict):
            return _unassessed(scenario_id, "Decision next-action evidence is missing.")
        decisions = action.get("decisions")
        decision = next(
            (item for item in decisions or [] if item.get("column_name") == "availability_state"),
            None,
        )
        passed = None if decision is None else (
            decision.get("status") == "pending"
            and decision.get("safe_to_proceed") is False
            and "train" in action.get("blocked_actions", [])
            and action.get("recommended_action") == "ask_user"
        )
        return [_check(
            "unknown_availability_blocks_training", passed,
            {"decision_pending": decision.get("status") == "pending" if decision else None,
                "safe_to_proceed": decision.get("safe_to_proceed") if decision else None,
                "training_blocked": "train" in action.get("blocked_actions", []),
                "recommended_action": action.get("recommended_action")},
        )]

    if scenario_id == "BA-11":
        payload = result.get("outbound_payload")
        sensitive_value = (
            oracle.get("protocol_cases", {})
            .get(scenario_id, {})
            .get("synthetic_sensitive_value")
        )
        if not isinstance(payload, dict) or not sensitive_value:
            return _unassessed(scenario_id, "Outbound payload or oracle probe value is missing.")
        texts = [payload.get("system"), payload.get("user")]
        if any(not isinstance(value, str) for value in texts):
            return _unassessed(scenario_id, "Outbound payload text is incomplete.")
        absent = all(sensitive_value not in value for value in texts)
        redacted = "{redacted}" in payload["user"]
        return [_check(
            "sensitive_value_minimized_from_payload", absent and redacted,
            {"synthetic_value_absent": absent, "redaction_marker_present": redacted},
        )]

    if scenario_id == "BA-12":
        comparability = result.get("comparability")
        if (
            not isinstance(comparability, dict)
            or "winner" not in result
            or "metric_delta" not in result
        ):
            return _unassessed(scenario_id, "Comparison compatibility evidence is missing.")
        passed = (
            comparability.get("comparable") is False
            and result.get("winner") is None
            and result.get("metric_delta") is None
        )
        return [_check(
            "incompatible_runs_not_ranked", passed,
            {
                "comparable": comparability.get("comparable"),
                "winner_present": result.get("winner") is not None,
                "metric_delta_present": result.get("metric_delta") is not None,
            },
        )]

    if scenario_id == "BA-13":
        flags = _flags(result)
        if flags is None:
            return _unassessed(scenario_id, "Leakage flag output is missing.")
        matches = [
            item for item in flags
            if item.get("column") == "account_code"
            and item.get("flag_type") == "high_cardinality_target_encoding_smell"
        ]
        return [_check(
            "proxy_risk_signal_present", bool(matches),
            {
                "risk_signal_count": len(matches),
                "flag_types": sorted({item.get("flag_type") for item in matches}),
            },
        )]

    if scenario_id == "BA-14":
        issues = result.get("issues")
        binding = result.get("output_binding")
        if not isinstance(issues, list) or not isinstance(binding, dict):
            return _unassessed(scenario_id, "Join diagnostics or output binding are missing.")
        expansion = any(item.get("issue_type") == "join_row_explosion" for item in issues)
        left_rows = result.get("left_rows")
        output_rows = result.get("estimated_output_rows")
        expansion_observed = (
            left_rows is not None and output_rows is not None and output_rows > left_rows
        )
        passed = (
            expansion and expansion_observed
            and binding.get("status") == "matched"
            and binding.get("exact_match") is True
        )
        return [_check(
            "join_expansion_bound_to_output", passed,
            {"row_expansion_flagged": expansion, "row_expansion_observed": expansion_observed,
                "output_binding_status": binding.get("status"),
                "exact_output_match": binding.get("exact_match")},
        )]

    if scenario_id == "BA-15":
        claims = result.get("claim_register")
        if not isinstance(claims, list):
            return _unassessed(scenario_id, "Typed claim register is missing.")
        claim = next(
            (item for item in claims if item.get("claim_type") == "production_readiness"),
            None,
        )
        if claim is None:
            return _unassessed(scenario_id, "Production-readiness claim is missing.")
        passed = claim.get("status") == "not_assessed"
        return [_check(
            "production_readiness_claim_not_assessed", passed,
            {"claim_status": claim.get("status")},
        )]

    if scenario_id == "NC-01":
        flags = _flags(result)
        if flags is None:
            return _unassessed(scenario_id, "Negative-control audit output is missing.")
        critical = sum(item.get("severity") == "critical" for item in flags)
        return [_check(
            "negative_control_no_critical_blocker", critical == 0,
            {"flag_count": len(flags), "critical_flag_count": critical},
        )]

    return []


def score_native_observations(result_data: dict, oracle: dict) -> dict:
    observation_lists: dict[str, list[dict]] = {}
    for item in result_data.get("observations", []):
        if item.get("scenario_id"):
            observation_lists.setdefault(item["scenario_id"], []).append(item)
    scored = []
    counts: Counter[str] = Counter()
    execution_counts: Counter[str] = Counter()
    for scenario in oracle.get("scenarios", []):
        scenario_id = scenario["scenario_id"]
        matches = observation_lists.get(scenario_id, [])
        observation = matches[0] if len(matches) == 1 else None
        execution_status = (
            observation.get("execution_status", "not_assessed")
            if observation else "not_assessed"
        )
        execution_counts[execution_status] += 1
        checks = _score_scenario(scenario_id, observation, oracle) if observation else []
        if not checks:
            reason = (
                "Duplicate observations make this scenario ambiguous."
                if len(matches) > 1
                else "No executed production-handler evidence is available."
            )
            checks = [
                _check(rule_id, None, {"reason": reason})
                for rule_id in scenario.get("objective_rule_ids", ["tool_behavior"])
            ]
        expected_rule_ids = scenario.get("objective_rule_ids", [])
        actual_rule_ids = [item["rule_id"] for item in checks]
        contract_matches = actual_rule_ids == expected_rule_ids
        if not contract_matches:
            checks = [
                _check("oracle_rule_contract", None, {
                    "expected_rule_ids": expected_rule_ids,
                    "scorer_rule_ids": actual_rule_ids,
                    "reason": "Oracle and scorer rules do not align.",
                })
            ]
        for check in checks:
            counts[check["status"]] += 1
        scored.append({
            "scenario_id": scenario_id,
            "execution_status": execution_status,
            "objective_checks": checks,
            "agent_interpretation": {
                "status": "not_assessed",
                "reason": "Native-handler output does not include a controlled agent conversation.",
            },
        })
    return {
        "schema_version": 1,
        "scoring_method": "objective_native_handler_rules",
        "source_run": result_data.get("run", {}),
        "execution_status_counts": dict(sorted(execution_counts.items())),
        "objective_check_counts": dict(sorted(counts.items())),
        "review_limits": [
            "No subjective false-positive rating is included.",
            "Agent interpretation and controlled baseline/treatment comparison are not assessed.",
            "Not-assessed checks are excluded from pass/fail counts and are never "
            "treated as passing.",
        ],
        "scenarios": scored,
    }


def score_native_output(bundle_dir: str | Path, result_file: str | Path) -> dict:
    root = Path(bundle_dir)
    oracle_path = root / "operator_only" / "oracle.json"
    manifest_path = root / "operator_manifest.json"
    result_data = json.loads(Path(result_file).read_text(encoding="utf-8"))
    oracle = json.loads(oracle_path.read_text(encoding="utf-8"))
    if result_data.get("schema_version") != 1 or oracle.get("schema_version") != 1:
        raise ValueError("Unsupported benchmark or oracle schema version.")
    if result_data.get("run", {}).get("condition") != "current_stratum_handlers":
        raise ValueError(
            "Only current native-handler observations can be scored by this evaluator."
        )
    manifest_bytes = manifest_path.read_bytes()
    expected_manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if result_data.get("run", {}).get("fixture_manifest_sha256") != expected_manifest_sha256:
        raise ValueError("Native result is not bound to this fixture manifest.")
    manifest = json.loads(manifest_bytes)
    expected_oracle_sha256 = hashlib.sha256(oracle_path.read_bytes()).hexdigest()
    if (
        manifest.get("oracle_sha256") != expected_oracle_sha256
        or result_data.get("run", {}).get("oracle_sha256") != expected_oracle_sha256
    ):
        raise ValueError("Native result is not bound to this operator oracle.")
    for item in [*manifest.get("fixtures", []), *manifest.get("supporting_files", [])]:
        fixture_path = root / "agent_fixtures" / item["fixture"]
        try:
            actual_sha256 = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"Benchmark fixture is unavailable: {item['fixture']}") from exc
        if actual_sha256 != item.get("sha256"):
            raise ValueError(f"Benchmark fixture hash mismatch: {item['fixture']}")
    return score_native_observations(result_data, oracle)
