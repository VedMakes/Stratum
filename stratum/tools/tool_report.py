from __future__ import annotations

from ..common import json_safe
from ..claims import build_claim_register
from ..session import (
    get_artifacts, get_decisions, get_experiment_specs, get_flags, get_journal, get_run,
)
from ..plain import training_summary
from .tool_status import session_status, shareable_metadata


def _latest_by_kind(artifacts: list[dict], kinds: set[str]) -> dict:
    latest = {}
    for artifact in artifacts:
        kind = artifact.get("kind")
        if kind in kinds:
            latest[kind] = artifact
    return latest


def run_report(sid: str | None = None, file: str | None = None) -> dict:
    status = session_status(sid=sid, file=file)
    if "error" in status:
        return status
    artifacts = get_artifacts(status["sid"])
    latest = _latest_by_kind(artifacts, {
        "data_contract", "split_manifest", "schema_check", "audit", "leakage_deep",
        "label_quality", "join_check", "repository_lineage", "statistical_analysis", "validation", "segment_analysis",
        "group_evaluation", "stability", "experiment_recommendations",
        "drift_monitoring", "predictions_csv",
        "export_script",
    })
    diagnostics = {
        kind: {
            "artifact_id": artifact["artifact_id"],
            "model_id": artifact["model_id"],
            "path": artifact["path"],
            "created_at": artifact["created_at"],
            "summary": shareable_metadata(artifact),
        }
        for kind, artifact in latest.items()
    }
    artifact_index = [
        {
            "artifact_id": artifact["artifact_id"],
            "kind": artifact["kind"],
            "model_id": artifact["model_id"],
            "path": artifact["path"],
            "created_at": artifact["created_at"],
        }
        for artifact in artifacts
    ]
    recommended_next_actions = []
    if "validation" not in latest and status.get("best_model"):
        recommended_next_actions.append("Check the best model on labeled rows it has not seen (stratum_validate).")
    if "segment_analysis" not in latest and status.get("best_model"):
        recommended_next_actions.append("Find the kinds of rows where it does worst (stratum_segments).")
    if "group_evaluation" not in latest and status.get("best_model"):
        recommended_next_actions.append("Compare its scores across groups that matter to you (stratum_group_evaluation).")
    if "stability" not in latest and status.get("best_model"):
        recommended_next_actions.append("See how much the score moves when the data is split differently (stratum_stability).")
    if "schema_check" not in latest and status.get("best_model"):
        recommended_next_actions.append("Check new files have the same columns before scoring them (stratum_schema_check).")
    if status.get("best_model") and "export_script" not in latest:
        recommended_next_actions.append("Export the best model when you are ready to operationalize it.")

    report = {
        "sid": status["sid"],
        "dataset": status["dataset"],
        "session_goal": status["session_goal"],
        "question_history": status["question_history"],
        "best_model": status["best_model"],
        "comparison_groups": status["comparison_groups"],
        "current_metric": status["current_metric"],
        "current_score": status["current_score"],
        "baseline_score": status["baseline_score"],
        "improvement": status["improvement"],
        "baseline_source": status["baseline_source"],
        "runs": status["runs"],
        "resolved_flags": status["resolved_flags"],
        "flags": get_flags(status["sid"]),
        "decisions": get_decisions(status["sid"], status=None),
        "pending_decisions": status.get("pending_decisions", []),
        "blocking_decisions": status.get("blocking_decisions", []),
        "recent_journal": status.get("recent_journal", []),
        "journal": get_journal(status["sid"], limit=100),
        "workflow_traces": list(reversed(get_journal(
            status["sid"], event_type="workflow_trace", limit=100,
        ))),
        "assumptions_and_caveats": get_journal(
            status["sid"], event_type="assumption_caveat", limit=100
        ),
        "changes_since_previous_run": [
            {"model_id": run["model_id"], **run["change_from_previous"]}
            for run in status["runs"] if run.get("change_from_previous")
        ],
        "engineered_features": status["engineered_features"],
        "artifacts": artifact_index,
        "diagnostics": diagnostics,
        "experiment_specs": get_experiment_specs(status["sid"]),
        "evaluation_uses": status.get("evaluation_uses", []),
        "candidate_freezes": status.get("candidate_freezes", []),
        "provider_health_checks": status.get("provider_health_checks", []),
        "assurance": status.get("assurance", {}),
        "source_freshness": status.get("source_freshness", {}),
        "recommended_next_actions": recommended_next_actions,
    }
    report["summary"] = training_summary(get_run(status["best_model"])) if status["best_model"] else None
    report["claim_register"] = build_claim_register(report)
    return json_safe(report)
