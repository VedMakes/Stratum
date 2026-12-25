from __future__ import annotations

from pathlib import Path

from ..assurance import ASSURANCE_POLICY_VERSION
from ..common import json_safe
from ..provenance import compact_provenance
from ..scoring import validated_metric_result
from ..data.splitter import file_sha256
from ..integrations import PROVIDER_CAPABILITIES
from ..assurance_runtime import assessment_runtime_mismatches
from ..session import (
    get_artifacts,
    get_assurance_records,
    get_decisions,
    get_candidate_freeze,
    get_evaluation_uses,
    get_journal,
    get_resolved_flags,
    list_sessions,
    get_flags,
    get_session,
    get_session_by_file,
    get_session_runs,
    get_provider_health,
    get_workflow_blockers,
    invalidate_assessments,
)


def _primary_metric(run: dict) -> tuple[str | None, float | None, str]:
    return validated_metric_result(*_recorded_primary_metric(run))


def _recorded_primary_metric(run: dict) -> tuple[str | None, float | None, str]:
    metrics = run.get("metrics") or {}
    if not metrics:
        return None, None, run.get("metric_direction") or "maximize"
    selection = (run.get("training_policy") or {}).get("selection") or {}
    selected = selection.get("metric")
    selected_key = {"f1": "f1_weighted"}.get(selected, selected)
    if selected_key in metrics:
        return (
            selected_key,
            metrics[selected_key],
            selection.get("direction") or run.get("metric_direction") or "maximize",
        )
    if selected:
        return selected_key, None, selection.get("direction") or "maximize"
    if run.get("task") == "regression":
        for name in ("rmse", "mae", "mse", "r2"):
            if name in metrics:
                direction = "maximize" if name == "r2" else "minimize"
                return name, float(metrics[name]), direction
    for name in ("f1_weighted", "f1", "roc_auc", "accuracy"):
        if name in metrics:
            return name, float(metrics[name]), "maximize"
    name = next(iter(metrics))
    return name, float(metrics[name]), run.get("metric_direction") or "maximize"


def _best_run(runs: list[dict]) -> dict | None:
    scored = []
    for run in runs:
        metric, value, direction = _primary_metric(run)
        if metric is not None and value is not None:
            scored.append((run, metric, value, direction))
    if not scored or len(scored) != len(runs):
        return None
    if len(runs) > 1:
        scope = _ranking_scope(runs[0])
        if scope is None or any(_ranking_scope(run) != scope for run in runs[1:]):
            return None
    return sorted(scored, key=lambda item: item[2], reverse=scored[0][3] == "maximize")[0][0]


def _ranking_scope(run: dict) -> tuple | None:
    provenance = run.get("provenance") or {}
    split = run.get("split_metadata") or {}
    metric, score, direction = _primary_metric(run)
    scope = (
        (provenance.get("dataset") or {}).get("sha256"),
        run.get("target_col"), run.get("task"),
        split.get("train_row_fingerprint"), split.get("test_row_fingerprint"),
        metric, direction,
    )
    return scope if all(scope) and score is not None else None


def _comparison_groups(runs: list[dict]) -> list[dict]:
    groups = {}
    for index, run in enumerate(runs):
        scope = _ranking_scope(run)
        groups.setdefault(scope or ("unverified", index), []).append(run)
    result = []
    for members in groups.values():
        scope = _ranking_scope(members[0])
        verified = scope is not None
        best = _best_run(members) if verified else None
        result.append({
            "model_ids": [run["model_id"] for run in members],
            "best_model": best["model_id"] if best else None,
            "scope_verified": verified,
            "scope": dict(zip((
                "dataset_sha256", "target", "task", "train_row_fingerprint",
                "test_row_fingerprint", "metric", "direction",
            ), scope)) if scope else None,
        })
    return result


def _engineered_features(artifacts: list[dict]) -> list[str]:
    names = []
    for artifact in artifacts:
        if artifact.get("kind") != "engineered_csv":
            continue
        for name in artifact.get("metadata", {}).get("features", []):
            if name not in names:
                names.append(str(name))
    return names


def _run_change(previous: dict | None, current: dict) -> dict | None:
    if previous is None:
        return None
    previous_provenance = previous.get("provenance") or {}
    current_provenance = current.get("provenance") or {}
    previous_dataset = (previous_provenance.get("dataset") or {}).get("sha256")
    current_dataset = (current_provenance.get("dataset") or {}).get("sha256")
    same_dataset = previous_dataset == current_dataset if previous_dataset and current_dataset else None
    same_target = (
        previous.get("target_col") == current.get("target_col")
        if previous.get("target_col") and current.get("target_col") else None
    )
    previous_split = previous.get("split_metadata") or {}
    current_split = current.get("split_metadata") or {}
    split_keys = ("train_row_fingerprint", "test_row_fingerprint")
    same_split = (
        all(previous_split.get(key) and current_split.get(key) for key in split_keys)
        and all(previous_split[key] == current_split[key] for key in split_keys)
    )
    previous_metric, previous_score, previous_direction = _primary_metric(previous)
    current_metric, current_score, current_direction = _primary_metric(current)
    previous_decisions = set((previous_provenance.get("lineage") or {}).get("decision_ids") or [])
    current_decisions = set((current_provenance.get("lineage") or {}).get("decision_ids") or [])
    comparable = bool(
        same_dataset is True and same_target is True and same_split
        and previous_metric == current_metric
        and previous_direction == current_direction
        and previous_score is not None and current_score is not None
    )
    delta = None
    if comparable:
        raw_delta = current_score - previous_score
        delta = raw_delta if current_direction == "maximize" else -raw_delta
    return {
        "previous_model_id": previous["model_id"],
        "same_dataset": same_dataset,
        "same_target": same_target,
        "same_split": bool(same_split),
        "added_features": sorted(set(current.get("feature_names") or []) - set(previous.get("feature_names") or [])),
        "removed_features": sorted(set(previous.get("feature_names") or []) - set(current.get("feature_names") or [])),
        "new_decision_ids": sorted(current_decisions - previous_decisions),
        "metric": current_metric if comparable else None,
        "metric_delta": delta,
        "metric_comparable": comparable,
        "note": (
            "Metric change is direction-adjusted and compares the same dataset, target, and exact saved partition."
            if comparable else
            "Scores are not compared because dataset, target, split fingerprint, or metric protocol differs or is unavailable."
        ),
    }


def _assurance_handoff(records: dict) -> dict:
    assessments = records.get("assessments", [])
    status_by_id = {item["assessment_id"]: item["status"] for item in assessments}
    for collection in ("findings", "provider_executions", "evidence"):
        for item in records.get(collection, []):
            scope = item.get("scope")
            assessment_id = item.get("assessment_id") or (
                scope.get("assessment_id") if isinstance(scope, dict) else None
            )
            parent_status = status_by_id.get(assessment_id)
            item["parent_assessment_status"] = parent_status or "missing"
            item["assessment_stale"] = parent_status == "stale"
    return records


def _refresh_assessment_freshness(sid: str, dataset_path: str, records: dict) -> dict:
    active = [
        item for item in records.get("assessments", [])
        if item.get("status") in {"planned", "blocked", "ready_for_training"}
    ]
    if not active:
        return {"status": "not_assessed", "assessments": []}

    source_path = Path(dataset_path).expanduser().resolve() if dataset_path else None
    try:
        source_sha256 = file_sha256(source_path) if source_path else None
    except OSError:
        source_sha256 = None

    checks = []
    for assessment in active:
        reasons = []
        if source_sha256 is None:
            reason = "The session source dataset is unavailable; rerun profiling and assessment."
            invalidated = invalidate_assessments(
                sid,
                trigger="source_unavailable",
                reason=reason,
                experiment_id=assessment["experiment_id"],
            )
            reasons.append(reason)
        elif assessment.get("data_fingerprint") != source_sha256:
            reason = "The source dataset fingerprint changed after assessment; reassess the experiment."
            invalidated = invalidate_assessments(
                sid,
                trigger="source_fingerprint_changed",
                reason=reason,
                experiment_id=assessment["experiment_id"],
                changed_data_fingerprint=source_sha256,
            )
            reasons.append(reason)
        elif assessment.get("split_id"):
            invalidated = []
            from .tool_assurance import _saved_split_integrity_error

            split_error = _saved_split_integrity_error(
                sid, assessment["split_id"], source_sha256
            )
            if split_error:
                invalidated = invalidate_assessments(
                    sid,
                    trigger="split_artifact_changed",
                    reason=split_error,
                    experiment_id=assessment["experiment_id"],
                    split_id=assessment["split_id"],
                )
                reasons.append(split_error)
        else:
            invalidated = []

        provider_mismatches = (
            assessment_runtime_mismatches(
                records.get("provider_executions", []), assessment["assessment_id"]
            )
            if assessment.get("status") == "ready_for_training" else []
        )
        if provider_mismatches:
            reason = (
                "The assessment runtime differs from the environment recorded during assessment; "
                "rerun the assessment."
            )
            provider_invalidations = invalidate_assessments(
                sid,
                trigger="assessment_runtime_changed",
                reason=reason,
                experiment_id=assessment["experiment_id"],
                split_id=assessment.get("split_id"),
            )
            invalidated.extend(provider_invalidations)
            reasons.append(reason)

        checks.append({
            "assessment_id": assessment["assessment_id"],
            "status": "stale" if reasons else "current",
            "reasons": reasons,
            "invalidated_assessment_ids": sorted({item["assessment_id"] for item in invalidated}),
        })

    return {
        "status": "stale" if any(item["status"] == "stale" for item in checks) else "current",
        "assessments": checks,
    }


def run_sessions(limit: int = 20) -> dict:
    if type(limit) is not int or not 1 <= limit <= 100:
        return {"error": "limit must be an integer from 1 to 100."}
    return json_safe({"sessions": list_sessions(limit)})


RECENT_LIMIT = 20
_DETAIL_ONLY_RUN_FIELDS = (
    "provenance", "preprocessing", "decision_tree_summary", "lineage", "feature_names",
    "operational",
)


def shareable_metadata(artifact: dict) -> dict:
    """Artifact metadata without the raw category values a data contract stores."""
    metadata = artifact.get("metadata") or {}
    contract = metadata.get("contract")
    if not isinstance(contract, dict):
        return metadata
    return {**metadata, "contract": {
        "rows": contract.get("rows"), "target": contract.get("target"),
        "features": contract.get("features"),
    }}


def run_status(sid: str | None = None, file: str | None = None, detail: bool = False) -> dict:
    status = session_status(sid=sid, file=file)
    if detail or "error" in status:
        return status
    runs, artifacts = status["runs"], status["artifacts"]
    recent = runs[-RECENT_LIMIT:]
    # The winner stays visible even when it is older than the recent window.
    if status["best_model"] and all(run["model_id"] != status["best_model"] for run in recent):
        recent = [run for run in runs if run["model_id"] == status["best_model"]] + recent
    status["runs"] = [
        {
            **{key: value for key, value in run.items() if key not in _DETAIL_ONLY_RUN_FIELDS},
            "feature_count": len(run["feature_names"]),
            "top_features": run["top_features"][:5],
        }
        for run in recent
    ]
    status["artifacts"] = [
        {key: value for key, value in artifact.items() if key != "metadata"}
        for artifact in artifacts[-RECENT_LIMIT:]
    ]
    status["totals"] = {"runs": len(runs), "artifacts": len(artifacts)}
    status["detail_hint"] = "Summaries only. Pass detail=true for provenance, preprocessing and artifact metadata."
    return status


def session_status(sid: str | None = None, file: str | None = None) -> dict:
    session = get_session(sid) if sid else None
    if session is None and file:
        session = get_session_by_file(file)
    if session is None:
        return {
            "error": "Session not found. Provide a sid or file from an existing session.",
            "next_step": (
                "For a new dataset, call stratum_profile with its file path and any known "
                "target and goal. Then call stratum_status with the returned sid. "
                "stratum_status does not create sessions."
            ),
        }

    sid = session["sid"]
    invalidate_assessments(
        sid, trigger="assurance_policy_updated",
        reason=f"Assurance policy version changed to {ASSURANCE_POLICY_VERSION}.",
        policy_version=ASSURANCE_POLICY_VERSION,
    )
    assurance_records = get_assurance_records(sid)
    source_freshness = _refresh_assessment_freshness(
        sid, session.get("dataset_path") or "", assurance_records
    )
    runs = get_session_runs(sid)
    artifacts = get_artifacts(sid)
    best = _best_run(runs)
    candidate_freezes = [
        freeze for run in runs
        if (freeze := get_candidate_freeze(run["model_id"])) is not None
    ]
    best_metric, best_value, best_direction = _primary_metric(best) if best else (None, None, "maximize")
    latest_provider_health = {}
    for check in get_provider_health():
        if check["provider"] not in PROVIDER_CAPABILITIES:
            continue
        latest_provider_health[check["provider"]] = check
    evaluation = (best or {}).get("evaluation") or {}
    baseline_metrics = (evaluation.get("baseline") or {}).get("metrics") or {}
    baseline_value = baseline_metrics.get(best_metric) if best_metric else None
    baseline_source = "evaluation_baseline" if baseline_value is not None else None

    comparable = best_metric is not None and best_value is not None and baseline_value is not None
    improvement = None
    if comparable:
        delta = best_value - baseline_value
        improvement = delta if best_direction == "maximize" else -delta

    compact_runs = []
    for index, run in enumerate(runs):
        metric, value, _ = _primary_metric(run)
        compact = {
            "model_id": run["model_id"],
            "model": run["model_name"],
            "metric": metric,
            "score": value,
            "date": run["created_at"],
            "split_id": (run.get("split_metadata") or {}).get("split_id"),
            "split_strategy": (run.get("split_metadata") or {}).get("strategy"),
            "baseline_comparison": (run.get("evaluation") or {}).get("comparison"),
            "evaluation_warnings": (run.get("evaluation") or {}).get("warnings", []),
            "selection": (run.get("training_policy") or {}).get("selection"),
            "operational": (run.get("evaluation") or {}).get("operational"),
            "provenance": compact_provenance(run.get("provenance") or {}),
            "metrics": run.get("metrics") or {},
            "tracking": run.get("tracking"),
            "top_features": run.get("top_features") or [],
            "decision_tree_summary": run.get("decision_tree_summary") or "",
            "preprocessing": run.get("preprocessing") or {},
            "dataset_path": run.get("dataset_path") or "",
            "dataset_rows": (run.get("provenance") or {}).get("dataset", {}).get("rows"),
            "dataset_sha256": (run.get("provenance") or {}).get("dataset", {}).get("sha256"),
            "split_strategy": (run.get("split_metadata") or {}).get("strategy"),
            "target": run.get("target_col"),
            "feature_names": run.get("feature_names") or [],
            "lineage": (run.get("provenance") or {}).get("lineage") or {},
            "change_from_previous": _run_change(runs[index - 1] if index else None, run),
        }
        if metric:
            compact[metric] = value
        compact_runs.append(compact)

    assurance = _assurance_handoff(get_assurance_records(sid))
    return json_safe({
        "sid": sid,
        "dataset": Path(session["dataset_path"]).name if session.get("dataset_path") else "",
        "session_goal": session.get("goal") or "",
        "question_history": list(reversed(get_journal(sid, event_type="analytical_question", limit=100))),
        "runs": compact_runs,
        "best_model": best["model_id"] if best else None,
        "comparison_groups": _comparison_groups(runs),
        "resolved_flags": get_resolved_flags(sid),
        "pending_flags": get_flags(sid, status="pending"),
        "pending_decisions": get_decisions(sid, status="pending"),
        "blocking_decisions": get_workflow_blockers(sid),
        "recent_journal": get_journal(sid, limit=10),
        "engineered_features": _engineered_features(artifacts),
        "current_metric": best_metric,
        "current_score": best_value,
        "baseline_score": baseline_value if comparable else None,
        "improvement": improvement,
        "baseline_source": baseline_source if comparable else None,
        "artifacts": [
            {**artifact, "metadata": shareable_metadata(artifact)} for artifact in artifacts
        ],
        "evaluation_uses": get_evaluation_uses(sid),
        "candidate_freezes": candidate_freezes,
        "assurance_policy_version": ASSURANCE_POLICY_VERSION,
        "provider_health_checks": [
            latest_provider_health[name] for name in sorted(latest_provider_health)
        ],
        "assurance": assurance,
        "source_freshness": source_freshness,
    })
