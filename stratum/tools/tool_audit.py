from __future__ import annotations

from ..audit import inspect_dataframe
from ..columns import load_labeled
from ..session import ensure_session, get_artifacts, save_artifact, save_flag
from ..data.splitter import file_sha256


# Raise this when the audit can find something new, so files audited earlier are checked again.
AUDIT_RULES = 4


def saved_audits(sid: str, file: str, target: str) -> list[dict]:
    """This session's audits of this exact file and target under the current rules, oldest first."""
    wanted = {"source_sha256": file_sha256(file), "target": target, "rules": AUDIT_RULES}
    return [
        artifact for artifact in get_artifacts(sid, kind="audit")
        if wanted.items() <= (artifact["metadata"] or {}).items()
    ]


def run_audit(file: str, target: str, sid: str | None = None) -> dict:
    df, target_warnings, error = load_labeled(file, target)
    if error:
        return error
    sid, error = ensure_session(sid, file, target)
    if error:
        return error
    flags, stats = inspect_dataframe(df, target)
    for flag in flags:
        flag["flag_id"] = save_flag(sid, flag)
    audit_artifact_id = save_artifact(
        sid, "audit", file, metadata={
            "source_sha256": file_sha256(file), "target": target, "rules": AUDIT_RULES,
            "flag_ids": [flag["flag_id"] for flag in flags],
        },
    )
    high = sum(flag["confidence"] >= .85 for flag in flags)
    summary = (
        f"Found {len(flags)} potential data-quality issue(s), including {high} high-confidence item(s). "
        "Review leakage and temporal flags before training."
        if flags else "No configured audit findings detected. This does not establish experiment validity or data suitability."
    )
    summary = " ".join([*target_warnings, summary])
    return {"sid": sid, "flags": flags, "summary": summary, "dataset_stats": stats,
            "audit_artifact_id": audit_artifact_id}
