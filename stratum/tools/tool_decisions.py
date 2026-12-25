from __future__ import annotations

from pathlib import Path

from ..common import json_safe
from ..data.splitter import file_sha256
from ..session import (
    create_decision,
    get_artifacts,
    get_assurance_records,
    get_decisions,
    get_experiment_specs,
    get_flags,
    get_journal,
    get_session,
    get_session_by_file,
    get_session_runs,
    get_workflow_blockers,
    log_event,
    resolve_decision,
    resolve_flag,
)


def _resolve_sid(sid: str | None = None, file: str | None = None) -> tuple[str | None, dict | None]:
    if sid:
        return (sid, None) if get_session(sid) else (None, {"error": f"Session '{sid}' not found."})
    if file:
        session = get_session_by_file(file)
        if session:
            return session["sid"], None
    return None, {"error": "Provide sid or a file with an existing session."}


def run_create_decision(
    sid: str,
    decision_type: str,
    question: str,
    why_it_matters: str,
    column: str | None = None,
    options: list[str] | None = None,
    safe_answers: list[str] | None = None,
    recommended: str | None = None,
    blocking: bool = False,
    source: str = "agent",
) -> dict:
    if not get_session(sid):
        return {"error": f"Session '{sid}' not found."}
    try:
        decision_id = create_decision(
            sid,
            decision_type,
            question,
            why_it_matters,
            column=column,
            options=options,
            safe_answers=safe_answers,
            recommended=recommended,
            blocking=blocking,
            source=source,
        )
    except ValueError as exc:
        return {"error": str(exc)}
    return json_safe({"sid": sid, "decision_id": decision_id})


def run_decisions(
    sid: str | None = None,
    file: str | None = None,
    status: str | None = None,
) -> dict:
    resolved_sid, error = _resolve_sid(sid, file)
    if error:
        return error
    return json_safe({
        "sid": resolved_sid,
        "decisions": get_decisions(resolved_sid, status=status),
    })


def run_resolve_decision(decision_id: str, answer: str, comment: str = "") -> dict:
    try:
        decision = resolve_decision(decision_id, answer, comment)
    except ValueError as exc:
        return {"error": str(exc)}
    if decision is None:
        return {"error": f"Decision '{decision_id}' not found."}
    return json_safe({"sid": decision["sid"], "decision": decision})


def run_resolve_flag(sid: str, flag_id: str, status: str, comment: str) -> dict:
    if not isinstance(comment, str) or not comment.strip():
        return {"error": "A user explanation is required to resolve an audit flag."}
    flag = next((item for item in get_flags(sid) if item["flag_id"] == flag_id), None)
    if flag is None:
        return {"error": f"Flag '{flag_id}' was not found in session '{sid}'."}
    if flag["status"] != "pending":
        return {"error": f"Flag '{flag_id}' has already been resolved."}
    try:
        resolve_flag(flag_id, status, comment)
    except ValueError as exc:
        return {"error": str(exc)}
    resolved = next(item for item in get_flags(sid) if item["flag_id"] == flag_id)
    return json_safe({"sid": sid, "flag": resolved})


def run_log_event(
    sid: str,
    actor: str,
    event_type: str,
    summary: str,
    payload: dict | None = None,
) -> dict:
    if not get_session(sid):
        return {"error": f"Session '{sid}' not found."}
    try:
        event_id = log_event(sid, actor, event_type, summary, payload)
    except ValueError as exc:
        return {"error": str(exc)}
    return json_safe({"sid": sid, "event_id": event_id})


def run_journal(
    sid: str | None = None,
    file: str | None = None,
    event_type: str | None = None,
    limit: int = 30,
) -> dict:
    resolved_sid, error = _resolve_sid(sid, file)
    if error:
        return error
    return json_safe({
        "sid": resolved_sid,
        "journal": get_journal(resolved_sid, event_type=event_type, limit=limit),
    })


def _next_call(tool: str, arguments: dict, choose: list[str] | None = None) -> dict:
    return {"tool": f"stratum_{tool}", "arguments": arguments, "choose": choose or []}


def _workflow_step(session: dict, runs: list[dict]) -> tuple[str, str, dict | None, list[str]]:
    """Return (recommended_action, reason, next_call, blocked_actions) from saved session evidence."""
    sid, file, target = session["sid"], session.get("dataset_path") or "", session.get("target_col") or ""
    data = {"file": file, "sid": sid}
    if not Path(file).is_file():
        return "restore_dataset", f"The session dataset is not available at '{file}'.", None, ["train"]
    if not target:
        return (
            "continue", "No target is recorded; choose one with the user before any modelling step.",
            _next_call("audit", data, ["target"]), ["train"],
        )
    fingerprint = file_sha256(file)
    splits = [
        item["metadata"] for item in get_artifacts(sid, kind="split_manifest")
        if item["metadata"].get("source_sha256") == fingerprint
    ]
    split_id = splits[-1]["split_id"] if splits else None
    split_call = _next_call("split", {**data, "target": target}, ["mode"])

    specs = get_experiment_specs(sid)
    if specs:
        spec = specs[-1]
        experiment = {"experiment_id": spec["experiment_id"]}
        assessments = [
            item for item in get_assurance_records(sid)["assessments"]
            if item["experiment_id"] == spec["experiment_id"] and item["spec_version"] == spec["version"]
        ]
        status = assessments[-1]["status"] if assessments else "not_assessed"
        if spec["dataset_fingerprint"] != fingerprint:
            return (
                "replan_assurance", "The dataset changed after the assurance plan was created.",
                _next_call("assurance_plan", data, ["spec"]), ["train"],
            )
        if status != "ready_for_training":
            unknown = [
                name for name, item in spec["feature_availability"].items() if item["state"] == "unknown"
            ]
            if unknown:
                return (
                    "ask_user", f"Prediction-time availability is unknown for: {', '.join(unknown)}.",
                    _next_call("assurance_plan", data, ["spec"]), ["train"],
                )
            return (
                "complete_assurance_assessment",
                f"The assurance plan is '{status}'; training needs a ready_for_training assessment.",
                _next_call("assurance_assess", {**data, **experiment, "split_id": split_id})
                if split_id else split_call,
                ["train"],
            )
        if not any(
            ((run.get("training_policy") or {}).get("assurance") or {}).get("assessment_id")
            == assessments[-1]["assessment_id"] for run in runs
        ):
            return (
                "continue", "The assurance assessment authorizes training on its saved split.",
                _next_call("train", {
                    **data, **experiment, "target": target, "split_id": assessments[-1]["split_id"],
                }), [],
            )
    if runs:
        return (
            "continue", "A trained model is available; validate it on separate labelled data.",
            _next_call("validate", {"model_id": runs[-1]["model_id"], "sid": sid}, ["file"]), [],
        )
    if not any(
        (item["metadata"] or {}).get("source_sha256") == fingerprint for item in get_artifacts(sid, kind="audit")
    ):
        return "continue", "The dataset has not been audited.", _next_call("audit", {**data, "target": target}), []
    if not split_id:
        return "continue", "No saved split exists for the current dataset.", split_call, []
    return (
        "continue", "A saved split is ready if the user wants a model.",
        _next_call("train", {**data, "target": target, "split_id": split_id}), [],
    )


def run_next_action(sid: str | None = None, file: str | None = None) -> dict:
    resolved_sid, error = _resolve_sid(sid, file)
    if error:
        return error
    runs = get_session_runs(resolved_sid)
    model_actions = ["validate", "segments", "stability", "explain"] if runs else []
    release_actions = ["predict", "export"] if runs else []
    inspect_actions = ["profile", "schema_check", "label_quality", "report"]
    decisions = get_decisions(resolved_sid, status="pending")
    blocking = get_workflow_blockers(resolved_sid)
    if blocking:
        return json_safe({
            "sid": resolved_sid,
            "recommended_action": "ask_user",
            "reason": f"{len(blocking)} blocking decision(s) lack a safe resolution.",
            "decisions": blocking,
            "next_call": _next_call(
                "resolve_decision", {"decision_id": blocking[0]["decision_id"]}, ["answer"]
            ) if blocking[0].get("status") == "pending" else None,
            "safe_actions": inspect_actions,
            "blocked_actions": ["train", "export", "predict"],
        })
    audit_flags = [
        flag for flag in get_flags(resolved_sid, status="pending")
        if flag["flag_type"] in {"leakage", "id_col"}
        and float(flag["confidence"]) >= .85
    ]
    if audit_flags:
        return json_safe({
            "sid": resolved_sid,
            "recommended_action": "review_audit_flags",
            "reason": "High-confidence leakage or ID findings need review or feature exclusion before training on those columns.",
            "flags": audit_flags,
            "next_call": _next_call(
                "resolve_flag", {"sid": resolved_sid, "flag_id": audit_flags[0]["flag_id"]}, ["status", "comment"]
            ),
            "safe_actions": [*inspect_actions, "resolve_flag", *model_actions],
            "blocked_actions": ["train_with_flagged_features"],
        })
    action, reason, next_call, blocked = _workflow_step(get_session(resolved_sid), runs)
    if decisions and action == "continue":
        action = "continue_with_caution"
        reason = f"{len(decisions)} non-blocking decision(s) remain unresolved. {reason}"
    return json_safe({
        "sid": resolved_sid,
        "recommended_action": action,
        "reason": reason,
        "decisions": decisions,
        "next_call": next_call,
        "safe_actions": [
            *inspect_actions, "audit", "split", *([] if "train" in blocked else ["train"]),
            *model_actions, *release_actions,
        ],
        "blocked_actions": blocked,
    })
