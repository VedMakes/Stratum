from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
import uuid

from ..assurance import (
    ASSURANCE_POLICY_VERSION, AssuranceAssessment, EvidenceRef, ExperimentSpec,
    Finding, ProviderExecution,
)
from ..assurance_runtime import assessment_runtime_identity, missing_required_distributions
from ..data.contracts import build_data_contract, compare_to_contract
from ..data.splitter import file_sha256
from ..integrations.pandera_data import PanderaDataContractProvider
from ..integrations import PROVIDER_CAPABILITIES
from ..schemas import TOOL_ASSURANCE_PLAN
from ..session import (
    finalize_assessment, get_experiment_specs, get_session, get_workflow_blockers,
    invalidate_assessments,
    save_artifact, save_assessment, save_evidence_ref, save_experiment_spec, save_finding,
    save_provider_execution, save_provider_health,
)
from ..common import json_safe, load_csv, stratum_home


def _health(
    provider: str, package: str, capabilities: list[str], checked_at: str,
    api_check: Callable[[], None],
) -> dict:
    try:
        installed_version = version(package)
    except PackageNotFoundError:
        health = {
            "provider": provider, "installed": False, "version": None,
            "capabilities": [], "status": "not_installed", "checked_at": checked_at,
            "detail": f"Distribution '{package}' is not installed.",
        }
    else:
        try:
            api_check()
        except (ImportError, AttributeError):
            health = {
                "provider": provider, "installed": True, "version": installed_version,
                "capabilities": [], "status": "unsupported", "checked_at": checked_at,
                "detail": "The installed package does not expose the API Stratum uses.",
            }
        except Exception as exc:
            health = {
                "provider": provider, "installed": True, "version": installed_version,
                "capabilities": [], "status": "unavailable", "checked_at": checked_at,
                "detail": f"Provider API check failed: {type(exc).__name__}.",
            }
        else:
            health = {
                "provider": provider, "installed": True, "version": installed_version,
                "capabilities": capabilities, "status": "available", "checked_at": checked_at,
                "detail": "Integration API is available; backend connectivity is not checked during planning.",
            }
    from ..assurance import ProviderHealth
    record = ProviderHealth(**health)
    record.validate()
    save_provider_health(record)
    return health


def _check_mlflow_api() -> None:
    import mlflow
    from mlflow.tracking import MlflowClient

    if not callable(MlflowClient):
        raise ImportError("MlflowClient is not callable")
    if not callable(getattr(mlflow, "start_span", None)):
        raise ImportError("MLflow tracing API is unavailable")


def _check_pandera_api() -> None:
    module = import_module("pandera.pandas")
    if not hasattr(module, "DataFrameSchema") or not hasattr(module, "Column"):
        raise ImportError("Pandera pandas schema API is incomplete")


def _check_dvc_api() -> None:
    if not shutil.which("dvc"):
        raise ImportError("DVC CLI is not on PATH")


_PROVIDER_API_CHECKS = {
    "mlflow": _check_mlflow_api,
    "pandera": _check_pandera_api,
    "dvc": _check_dvc_api,
}


def _saved_split_integrity_error(sid: str, split_id: str, source_sha256: str) -> str | None:
    from .tool_train import _find_split_manifest

    manifest = _find_split_manifest(sid, split_id)
    if manifest is None:
        return "The saved split manifest is unavailable."
    if manifest.get("source_sha256") != source_sha256:
        return "The saved split was created from a different source fingerprint."
    try:
        if file_sha256(manifest["train_path"]) != manifest.get("train_sha256"):
            return "The saved training partition changed after creation."
        if file_sha256(manifest["test_path"]) != manifest.get("test_sha256"):
            return "The saved test partition changed after creation."
    except (KeyError, OSError):
        return "One or more saved split files are unavailable."
    return None


def _save_check_evidence(
    sid: str, assessment_id: str, experiment_id: str, spec_version: int,
    split_id: str, kind: str, result: dict,
) -> EvidenceRef:
    scope = {
        "assessment_id": assessment_id, "experiment_id": experiment_id,
        "spec_version": spec_version, "split_id": split_id,
    }
    payload = json.dumps(json_safe(result), sort_keys=True, indent=2, default=str)
    digest = hashlib.sha256(payload.encode()).hexdigest()
    directory = stratum_home() / "assurance" / sid / assessment_id
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    if os.name == "posix":
        directory.chmod(0o700)
    path = directory / f"{kind}.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)
    if os.name == "posix":
        path.chmod(0o600)
    save_artifact(
        sid, "assurance_evidence", str(path),
        metadata={"assessment_id": assessment_id, "check": kind, "sha256": digest, "scope": scope},
    )
    return EvidenceRef(
        evidence_id=f"evidence_{uuid.uuid4().hex[:12]}", kind=kind,
        uri=path.as_uri(), sha256=digest, scope=scope,
    )


def _check_split_policy(policy: dict, columns) -> None:
    allowed = TOOL_ASSURANCE_PLAN["inputSchema"]["properties"]["spec"]["properties"]["split_policy"]["properties"]
    unknown = sorted(set(policy) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown split_policy fields: {unknown}")
    strategies = allowed["strategy"]["enum"]
    if policy.get("strategy", policy.get("mode")) not in strategies:
        raise ValueError(f"split_policy.strategy must be one of {strategies}")
    for key in ("time_column", "time_col", "group_column", "group_col", "split_col", "id_column"):
        if key in policy and policy[key] not in columns:
            raise ValueError(f"split_policy.{key} '{policy[key]}' is absent from the CSV")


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
    validation_plan = spec.get("validation_plan") if isinstance(spec, dict) else None
    if validation_plan is not None:
        if not isinstance(validation_plan, dict):
            return {"error": "Invalid experiment specification: validation_plan must be an object when supplied"}
        time_column = validation_plan.get("time_column")
        if not isinstance(time_column, str) or time_column not in df.columns:
            return {
                "error": (
                    "Invalid experiment specification: validation_plan.time_column "
                    f"'{time_column}' is absent from the CSV."
                )
            }
        if time_column == target:
            return {"error": "Invalid experiment specification: validation_plan.time_column cannot be the target."}
        split_policy = spec.get("split_policy", {})
        outer_strategy = (
            split_policy.get("strategy", split_policy.get("mode"))
            if isinstance(split_policy, dict) else None
        )
        if outer_strategy not in {"temporal", "predefined"}:
            return {
                "error": (
                    "Invalid experiment specification: time_series validation_plan requires "
                    "a temporal or predefined chronological outer split."
                )
            }
        if outer_strategy == "predefined" and time_column == split_policy.get("split_col"):
            return {
                "error": (
                    "Invalid experiment specification: validation_plan.time_column cannot "
                    "be the predefined split column because that column is removed before training."
                )
            }
    try:
        normalized = dict(spec)
        normalized.update({"sid": sid, "dataset_fingerprint": file_sha256(resolved_file)})
        normalized.setdefault("experiment_id", f"exp_{uuid.uuid4().hex[:12]}")
        normalized.setdefault("version", 1)
        experiment = ExperimentSpec.from_dict(normalized)
        _check_split_policy(experiment.split_policy, df.columns)
        save_experiment_spec(experiment)
    except (TypeError, ValueError) as exc:
        return {"error": f"Invalid experiment specification: {exc}"}

    policy_invalidations = invalidate_assessments(
        sid, trigger="assurance_policy_updated",
        reason=f"Assurance policy version changed to {ASSURANCE_POLICY_VERSION}.",
        policy_version=ASSURANCE_POLICY_VERSION,
    )

    from datetime import datetime, timezone
    checked_at = datetime.now(timezone.utc).isoformat()
    assessment_id = f"assess_{uuid.uuid4().hex[:12]}"
    unknown = [name for name, item in experiment.feature_availability.items() if item["state"] == "unknown"]
    assessment = AssuranceAssessment(
        assessment_id=assessment_id, experiment_id=experiment.experiment_id,
        spec_version=experiment.version, sid=sid, mode="assurance",
        status="blocked" if unknown else "planned",
        data_fingerprint=experiment.dataset_fingerprint, policy_version=ASSURANCE_POLICY_VERSION,
        created_at=checked_at,
    )
    save_assessment(assessment)
    findings = []
    for feature in unknown:
        finding = Finding(
            finding_id=f"finding_{uuid.uuid4().hex[:12]}",
            rule_id="FEATURE_AVAILABILITY_UNKNOWN", rule_version=ASSURANCE_POLICY_VERSION,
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
        _health(provider, provider, list(capabilities), checked_at, _PROVIDER_API_CHECKS[provider])
        for provider, capabilities in PROVIDER_CAPABILITIES.items()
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
        "invalidated_assessments": [item["assessment_id"] for item in policy_invalidations],
        "note": "Planning is not an assessment result. Provider availability does not mean a provider check was executed.",
    }


def run_assurance_assess(
    file: str, sid: str, split_id: str, experiment_id: str | None = None,
) -> dict:
    """Execute dataset/split preflight checks and authorize only a matching split."""
    from .tool_contamination import run_contamination
    from .tool_label_quality import run_label_quality
    from .tool_leakage_deep import run_leakage_deep
    from .tool_train import _load_saved_split, _ordered_time_values

    source = Path(file).expanduser().resolve()
    df, error = load_csv(str(source))
    if error:
        return error
    session = get_session(sid)
    if not session:
        return {"error": f"Session '{sid}' not found."}
    if session.get("dataset_path") and Path(session["dataset_path"]).expanduser().resolve() != source:
        return {"error": "CSV path does not match this session."}
    specs = get_experiment_specs(sid)
    if not specs:
        return {"error": "No assurance plan exists for this session."}
    experiment_ids = {item["experiment_id"] for item in specs}
    if experiment_id is None:
        if len(experiment_ids) != 1:
            return {"error": "Pass experiment_id because this session has multiple assurance experiments."}
        experiment_id = next(iter(experiment_ids))
    matching_specs = [item for item in specs if item["experiment_id"] == experiment_id]
    if not matching_specs:
        return {"error": f"Experiment '{experiment_id}' was not found in this session."}
    spec = max(matching_specs, key=lambda item: item["version"])
    target = spec["target_column"]
    actual_fingerprint = file_sha256(source)
    if actual_fingerprint != spec["dataset_fingerprint"]:
        invalidated = invalidate_assessments(
            sid, trigger="source_fingerprint_changed",
            reason="The source file no longer matches the fingerprint bound to the experiment specification.",
            changed_data_fingerprint=actual_fingerprint,
        )
        return {
            "error": "Dataset changed after the assurance plan was created; create a new plan.",
            "invalidated_assessments": [item["assessment_id"] for item in invalidated],
        }
    policy_invalidations = invalidate_assessments(
        sid, trigger="assurance_policy_updated",
        reason=f"Assurance policy version changed to {ASSURANCE_POLICY_VERSION}.",
        policy_version=ASSURANCE_POLICY_VERSION,
    )
    if target not in df.columns:
        return {"error": f"Target column '{target}' is absent from the dataset."}

    split_integrity_error = _saved_split_integrity_error(sid, split_id, actual_fingerprint)
    if split_integrity_error:
        invalidated = invalidate_assessments(
            sid, trigger="split_artifact_changed", reason=split_integrity_error,
            experiment_id=experiment_id, split_id=split_id,
        )
        return {
            "error": split_integrity_error,
            "invalidated_assessments": list(dict.fromkeys(
                [item["assessment_id"] for item in policy_invalidations]
                + [item["assessment_id"] for item in invalidated]
            )),
        }

    label_result = run_label_quality(str(source), target)
    if "error" in label_result:
        return label_result
    missing_labels = [item for item in label_result["issues"] if item["issue_type"] == "null_labels"]
    if missing_labels:
        assessment_id = f"assess_{uuid.uuid4().hex[:12]}"
        created_at = datetime.now(timezone.utc).isoformat()
        assessment = AssuranceAssessment(
            assessment_id=assessment_id, experiment_id=experiment_id,
            spec_version=spec["version"], sid=sid, mode="assurance", status="failed",
            data_fingerprint=actual_fingerprint,
            policy_version=ASSURANCE_POLICY_VERSION, created_at=created_at,
            split_id=split_id,
        )
        save_assessment(assessment)
        evidence = _save_check_evidence(
            sid, assessment_id, experiment_id, spec["version"], split_id,
            "label_quality", label_result,
        )
        save_evidence_ref(sid, evidence)
        item = missing_labels[0]
        finding = Finding(
            finding_id=f"finding_{uuid.uuid4().hex[:12]}", rule_id="DATASET_NULL_LABELS",
            rule_version=ASSURANCE_POLICY_VERSION,
            assessment_id=assessment_id, experiment_id=experiment_id,
            spec_version=spec["version"], stage="label_quality", status="blocked", severity="high",
            title="Target contains missing labels", observation=item.get("reasoning", "Some target labels are missing."),
            why_it_matters="Supervised training and evaluation require known outcomes for the rows being assessed.",
            required_action="Resolve or exclude unlabeled rows according to the data collection and labeling process; do not impute outcomes without domain justification.",
            evidence_refs=[evidence.evidence_id],
            scope={"dataset_fingerprint": actual_fingerprint, "missing_label_count": item["count"]},
        )
        save_finding(sid, finding)
        return {
            "sid": sid, "experiment_id": experiment_id, "spec_version": spec["version"],
            "assessment_id": assessment_id, "assessment_status": "failed",
            "failure_type": "dataset_fault", "dataset_fingerprint": actual_fingerprint,
            "split_id": split_id, "checks": {"label_quality": label_result},
            "checks_not_run": ["provenance", "data_contract", "leakage", "split_contamination", "domain_decisions"],
            "findings": [finding.__dict__], "evidence": [evidence.__dict__],
            "invalidated_assessments": [item["assessment_id"] for item in policy_invalidations],
        }

    train, test, manifest, error = _load_saved_split(str(source), target, sid, split_id)
    if error:
        return error
    policy = spec["split_policy"]
    expected_strategy = policy.get("strategy", policy.get("mode"))
    if not expected_strategy:
        return {"error": "The assurance specification must declare split_policy.strategy before assessment."}
    if manifest.get("strategy") != expected_strategy:
        return {
            "error": "Saved split strategy does not match the assurance specification.",
            "expected_strategy": expected_strategy,
            "actual_strategy": manifest.get("strategy"),
        }
    parameter_aliases = {
        "time_column": "time_col", "group_column": "group_col",
        "test_fraction": "test_size",
    }
    for key, expected_value in policy.items():
        # id_column drives the contamination check; split manifests never record it.
        if key in {"strategy", "mode", "id_column"}:
            continue
        manifest_key = parameter_aliases.get(key, key)
        actual_value = manifest.get("parameters", {}).get(manifest_key)
        if actual_value != expected_value:
            return {
                "error": f"Saved split parameter '{key}' does not match the assurance specification.",
                "expected": expected_value, "actual": actual_value,
            }
    intentional_gap = (
        int(manifest.get("parameters", {}).get("gap_rows", 0))
        if manifest.get("strategy") == "temporal" else 0
    )
    accounted_rows = int(manifest["train_rows"]) + int(manifest["test_rows"]) + intentional_gap
    provenance_result = {
        "status": "pass" if accounted_rows == len(df) else "failed",
        "source_sha256": manifest["source_sha256"],
        "train_sha256": manifest["train_sha256"],
        "test_sha256": manifest["test_sha256"],
        "source_rows": len(df), "train_rows": manifest["train_rows"],
        "test_rows": manifest["test_rows"], "intentional_gap_rows": intentional_gap,
    }

    confirmed = [name for name, state in spec["feature_availability"].items() if state["state"] == "confirmed"]
    unknown = [name for name, state in spec["feature_availability"].items() if state["state"] == "unknown"]
    rejected = [name for name, state in spec["feature_availability"].items() if state["state"] == "rejected"]
    issues: list[dict] = []
    if provenance_result["status"] != "pass":
        issues.append({
            "check": "provenance", "severity": "high", "type": "split_row_accounting_mismatch",
            "message": "Saved train/test rows and declared temporal gap do not account for the source rows.",
            "details": provenance_result,
        })
    if not confirmed:
        issues.append({
            "check": "feature_availability", "severity": "high", "type": "no_confirmed_features",
            "message": "The specification contains no features confirmed available at prediction time.",
        })
    if unknown:
        issues.append({
            "check": "feature_availability", "severity": "high", "type": "unknown_feature_availability",
            "message": "Prediction-time availability is unconfirmed for listed features.", "features": unknown,
        })
    absent_confirmed = [name for name in confirmed if name not in train.columns or name not in test.columns]
    if absent_confirmed:
        issues.append({
            "check": "feature_availability", "severity": "high", "type": "confirmed_feature_absent",
            "message": "Confirmed features are absent from the saved split.", "features": absent_confirmed,
        })
    selected_train = train[[name for name in confirmed if name in train.columns] + [target]]
    selected_test = test[[name for name in confirmed if name in test.columns] + [target]]

    contract = build_data_contract(selected_train, target=target)
    contract_result = compare_to_contract(contract, selected_test, target=target, prediction_data=False)
    pandera_started_at = datetime.now(timezone.utc).isoformat()
    pandera_result = PanderaDataContractProvider().validate(contract, selected_test)
    pandera_completed_at = datetime.now(timezone.utc).isoformat()
    checks = {
        "provenance": provenance_result,
        "data_contract": contract_result,
        "pandera_data_contract": pandera_result,
    }
    validation_plan = spec.get("validation_plan")
    if validation_plan is not None:
        time_column = validation_plan["time_column"]
        try:
            train_times = _ordered_time_values(train[time_column], time_column)
            test_times = _ordered_time_values(test[time_column], time_column)
            train_latest = train_times.max()
            test_earliest = test_times.min()
            chronological = train_latest < test_earliest
            protocol_result = {
                "status": "pass" if chronological else "failed",
                "time_column": time_column,
                "train_latest": str(train_latest),
                "test_earliest": str(test_earliest),
                "train_unique_periods": int(train_times.nunique()),
                "test_unique_periods": int(test_times.nunique()),
                "requires_strict_order": True,
            }
        except (KeyError, TypeError, ValueError) as exc:
            chronological = False
            protocol_result = {
                "status": "failed", "time_column": time_column,
                "reason": f"{type(exc).__name__}: {exc}",
                "requires_strict_order": True,
            }
        checks["temporal_validation_protocol"] = protocol_result
        if not chronological:
            issues.append({
                "check": "temporal_validation_protocol", "severity": "high",
                "type": "temporal_outer_split_invalid",
                "message": (
                    "The saved outer split is not a valid strict chronological evaluation "
                    "for the declared time_series validation plan."
                ),
                "details": protocol_result,
            })
    for item in contract_result["issues"]:
        issues.append({
            "check": "data_contract", "severity": "high" if item["severity"] == "blocker" else "medium",
            "type": item["issue_type"], "message": item["message"], "column": item.get("column"),
            "details": item,
        })
    for item in pandera_result.get("issues", []):
        issues.append({
            "check": "pandera_data_contract", "severity": "medium",
            "type": "pandera_schema_mismatch",
            "message": (
                f"Pandera found {item['failure_count']} structural mismatch(es) "
                f"for {item['column']} ({item['check']})."
            ),
            "column": item.get("column"), "details": item,
        })

    checks["label_quality"] = label_result
    for item in label_result["issues"]:
        issues.append({
            "check": "label_quality", "severity": item.get("severity", "medium"),
            "type": item["issue_type"], "message": item.get("reasoning", item["issue_type"]),
            "details": item,
        })

    split_policy = spec["split_policy"]
    time_col = split_policy.get("time_column", split_policy.get("time_col"))
    leakage_result = run_leakage_deep(
        str(source), target, time_col=time_col, sid=sid,
        features=confirmed, confirmed_features=confirmed,
    )
    if "error" in leakage_result:
        return leakage_result
    checks["leakage"] = leakage_result
    for item in leakage_result["flags"]:
        issues.append({
            "check": "leakage", "severity": item.get("severity", "medium"),
            "type": item["flag_type"], "message": item.get("reasoning", item["flag_type"]),
            "column": item.get("column"), "details": item,
        })

    contamination = run_contamination(
        manifest["train_path"], manifest["test_path"], target=target,
        id_col=split_policy.get("id_column"), time_col=time_col,
    )
    if "error" in contamination:
        return contamination
    checks["split_contamination"] = contamination
    for item in contamination["flags"]:
        issues.append({
            "check": "split_contamination", "severity": item["severity"],
            "type": item["flag_type"], "message": item.get("reasoning", item["flag_type"]),
            "column": item.get("column"), "details": item,
        })

    blockers = get_workflow_blockers(sid)
    if blockers:
        checks["domain_decisions"] = {"status": "blocked", "blocking_decisions": blockers}
        issues.append({
            "check": "domain_decisions", "severity": "high", "type": "unresolved_blocking_decisions",
            "message": "Blocking domain decisions remain unresolved or were answered unsafely.",
            "details": blockers,
        })
    else:
        checks["domain_decisions"] = {"status": "pass", "blocking_decisions": []}

    assessment_runtime = assessment_runtime_identity()
    missing_runtime_packages = missing_required_distributions(assessment_runtime)
    checks["assessment_runtime"] = {
        "status": "not_assessed" if missing_runtime_packages else "verified",
        "identity": assessment_runtime,
        "missing_required_distributions": missing_runtime_packages,
    }
    if missing_runtime_packages:
        issues.append({
            "check": "assessment_runtime", "severity": "high",
            "type": "assessment_runtime_unavailable",
            "message": "Could not record versions for all required assessment libraries.",
            "details": {"missing_distributions": missing_runtime_packages},
        })

    assessment_id = f"assess_{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(timezone.utc).isoformat()
    blocked = any(item["severity"] in {"critical", "high", "blocker"} for item in issues)
    assessment = AssuranceAssessment(
        assessment_id=assessment_id, experiment_id=experiment_id,
        spec_version=spec["version"], sid=sid, mode="assurance",
        status="running",
        data_fingerprint=actual_fingerprint, policy_version=ASSURANCE_POLICY_VERSION,
        created_at=created_at, split_id=split_id,
    )

    evidence_ids = {}
    evidence_by_name = {}
    evidence_records = []
    for name, result in checks.items():
        evidence = _save_check_evidence(
            sid, assessment_id, experiment_id, spec["version"], split_id, name, result,
        )
        save_evidence_ref(sid, evidence)
        evidence_ids[name] = evidence.evidence_id
        evidence_by_name[name] = evidence
        evidence_records.append(evidence.__dict__)
    save_assessment(assessment)

    config_digest = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    provider_execution = ProviderExecution(
        execution_id=f"provider_{uuid.uuid4().hex[:12]}",
        assessment_id=assessment_id, experiment_id=experiment_id,
        spec_version=spec["version"], provider="pandera",
        provider_version=pandera_result.get("provider_version"), capability="data_contract",
        status=pandera_result["status"], config_digest=config_digest,
        started_at=pandera_started_at, completed_at=pandera_completed_at,
        external_execution_id=None,
        artifact_uri=evidence_by_name["pandera_data_contract"].uri,
        error=(pandera_result.get("error") or pandera_result.get("detail"))
        if pandera_result["status"] in {"failed", "misconfigured"} else None,
        scope={
            "data_fingerprint": actual_fingerprint,
            "split_id": split_id,
            "assessment_runtime": assessment_runtime,
        },
    )
    save_provider_execution(sid, provider_execution)

    findings = []
    for item in issues:
        level = item["severity"]
        status = "blocked" if level in {"critical", "high", "blocker"} else "warning"
        finding = Finding(
            finding_id=f"finding_{uuid.uuid4().hex[:12]}",
            rule_id=item["type"].upper(), rule_version=ASSURANCE_POLICY_VERSION,
            assessment_id=assessment_id, experiment_id=experiment_id,
            spec_version=spec["version"], stage=item["check"], status=status,
            severity=level if level in {"critical", "high", "medium", "low", "info"} else "high",
            title=item["type"].replace("_", " ").capitalize(), observation=item["message"],
            why_it_matters="This finding may affect whether the specified evaluation answers the intended question.",
            required_action="Review the evidence and resolve the underlying data or experiment-scope issue.",
            evidence_refs=[evidence_ids[item["check"]]] if item["check"] in evidence_ids else [],
            scope={"split_id": split_id, "dataset_fingerprint": actual_fingerprint,
                   **({"column": item["column"]} if item.get("column") else {})},
        )
        save_finding(sid, finding)
        findings.append(finding.__dict__)
    if pandera_result["finding_status"] == "not_assessed":
        finding = Finding(
            finding_id=f"finding_{uuid.uuid4().hex[:12]}",
            rule_id="PANDERA_DATA_CONTRACT_NOT_ASSESSED",
            rule_version=ASSURANCE_POLICY_VERSION,
            assessment_id=assessment_id, experiment_id=experiment_id,
            spec_version=spec["version"], stage="data_contract", status="not_assessed",
            severity="info", title="Pandera structural validation was not assessed",
            observation=(pandera_result.get("detail") or pandera_result.get("error")
                         or f"Provider status: {pandera_result['status']}"),
            why_it_matters="The optional provider contributes structural-schema evidence only; its absence is not a passing check.",
            required_action="Review the provider status. Native Stratum contract checks were run separately.",
            evidence_refs=[evidence_ids["pandera_data_contract"]],
            scope={"split_id": split_id, "dataset_fingerprint": actual_fingerprint},
        )
        save_finding(sid, finding)
        findings.append(finding.__dict__)
    elif pandera_result["finding_status"] == "pass":
        finding = Finding(
            finding_id=f"finding_{uuid.uuid4().hex[:12]}",
            rule_id="PANDERA_DATA_CONTRACT_VALID", rule_version=ASSURANCE_POLICY_VERSION,
            assessment_id=assessment_id, experiment_id=experiment_id,
            spec_version=spec["version"], stage="data_contract", status="pass",
            severity="info", title="Pandera structural contract matched",
            observation="Required features and observed dtypes in the split were accepted by the Pandera schema.",
            why_it_matters="Structural compatibility reduces the risk of accidental schema mismatch between partitions.",
            required_action="No structural action is indicated by this check; domain meaning and validity remain separate.",
            evidence_refs=[evidence_ids["pandera_data_contract"]],
            scope={"split_id": split_id, "dataset_fingerprint": actual_fingerprint},
        )
        save_finding(sid, finding)
        findings.append(finding.__dict__)
    final_status = "blocked" if blocked else "ready_for_training"
    finalize_assessment(sid, assessment_id, final_status)

    return {
        "sid": sid, "experiment_id": experiment_id, "spec_version": spec["version"],
        "assessment_id": assessment_id, "assessment_status": final_status,
        "dataset_fingerprint": actual_fingerprint, "split_id": split_id,
        "checks": checks, "findings": findings,
        "evidence": evidence_records,
        "provider_executions": [provider_execution.__dict__],
        "invalidated_assessments": [item["assessment_id"] for item in policy_invalidations],
        "excluded_features": rejected,
        "training_features": [name for name in confirmed if name in train.columns],
        "note": "This is a pre-training assessment; model evaluation is produced by stratum_train after authorization.",
    }
