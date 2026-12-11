from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import uuid

from ..assurance import AssuranceAssessment, ExperimentSpec, Finding
from ..data.splitter import file_sha256
from ..session import (
    get_session, save_assessment, save_experiment_spec,
    save_finding, save_provider_health,
)
from ..common import load_csv


def _health(provider: str, package: str, capabilities: list[str], checked_at: str) -> dict:
    try:
        installed_version = version(package)
    except PackageNotFoundError:
        health = {
            "provider": provider, "installed": False, "version": None,
            "capabilities": [], "status": "not_installed", "checked_at": checked_at,
            "detail": f"Distribution '{package}' is not installed.",
        }
    else:
        health = {
            "provider": provider, "installed": True, "version": installed_version,
            "capabilities": capabilities, "status": "available", "checked_at": checked_at,
            "detail": None,
        }
    from ..assurance import ProviderHealth
    record = ProviderHealth(**health)
    record.validate()
    save_provider_health(record)
    return health


def run_assurance_plan(file: str, sid: str, spec: dict) -> dict:
    """Persist a user-defined experiment scope and plan without claiming checks ran."""
    resolved_file = Path(file).expanduser().resolve()
    df, error = load_csv(str(resolved_file))
    if error:
        return error
    session = get_session(sid)
    if not session:
        return {"error": f"Session '{sid}' not found."}
    if session.get("dataset_path") and Path(session["dataset_path"]).expanduser().resolve() != resolved_file:
        return {"error": "CSV path does not match this session. Profile the intended dataset in a new session first."}
    target = spec.get("target_column") if isinstance(spec, dict) else None
    if not target or target not in df.columns:
        return {"error": "ExperimentSpec target_column must name a column present in the CSV."}
    if session.get("target_col") and session["target_col"] != target:
        return {"error": "ExperimentSpec target_column does not match the session target."}
    missing_features = sorted(set(spec.get("feature_availability", {})) - set(df.columns))
    if missing_features:
        return {"error": f"ExperimentSpec features are absent from the CSV: {missing_features}"}
    try:
        normalized = dict(spec)
        normalized.update({"sid": sid, "dataset_fingerprint": file_sha256(resolved_file)})
        experiment = ExperimentSpec.from_dict(normalized)
        save_experiment_spec(experiment)
    except (TypeError, ValueError) as exc:
        return {"error": f"Invalid experiment specification: {exc}"}

    from datetime import datetime, timezone
    checked_at = datetime.now(timezone.utc).isoformat()
    assessment_id = f"assess_{uuid.uuid4().hex[:12]}"
    unknown = [name for name, item in experiment.feature_availability.items() if item["state"] == "unknown"]
    assessment = AssuranceAssessment(
        assessment_id=assessment_id, experiment_id=experiment.experiment_id,
        spec_version=experiment.version, sid=sid, mode="assurance",
        status="blocked" if unknown else "planned",
        data_fingerprint=experiment.dataset_fingerprint, policy_version="1.0.0",
        created_at=checked_at,
    )
    save_assessment(assessment)
    findings = []
    for feature in unknown:
        finding = Finding(
            finding_id=f"finding_{uuid.uuid4().hex[:12]}",
            rule_id="FEATURE_AVAILABILITY_UNKNOWN", rule_version="1.0.0",
            assessment_id=assessment_id, experiment_id=experiment.experiment_id,
            spec_version=experiment.version, stage="framing", status="blocked",
            severity="high", title=f"Availability of '{feature}' is unconfirmed",
            observation="The experiment specification marks this feature's prediction-time availability as unknown.",
            why_it_matters="A feature unavailable at scoring time can invalidate the intended evaluation.",
            required_action="Confirm availability with the data owner or remove the feature from the specification.",
            evidence_refs=[], scope={"feature": feature, "dataset_fingerprint": experiment.dataset_fingerprint},
        )
        save_finding(sid, finding)
        findings.append(finding.__dict__)

    providers = [
        _health("mlflow", "mlflow", ["tracking", "model_artifacts"], checked_at),
        _health("pandera", "pandera", ["data_contract"], checked_at),
        _health("evidently", "evidently", ["evaluation", "drift"], checked_at),
    ]
    return {
        "sid": sid, "experiment_id": experiment.experiment_id,
        "spec_version": experiment.version, "assessment_id": assessment_id,
        "assessment_status": assessment.status,
        "dataset_fingerprint": experiment.dataset_fingerprint,
        "provider_health": providers,
        "planned_capabilities": [
            {"capability": capability, "status": "not_assessed", "reason": "Plan creation does not execute checks."}
            for capability in ("data_contract", "leakage", "split_integrity", "evaluation", "provenance")
        ],
        "findings": findings,
        "note": "Planning is not an assessment result. Provider availability does not mean a provider check was executed.",
    }
