from __future__ import annotations

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
import uuid

import pandas as pd

from ..assurance import (
    ASSURANCE_POLICY_VERSION, AssuranceAssessment, EvidenceRef, ExperimentSpec,
    Finding, ProviderExecution, ProviderHealth,
)
from ..assurance_runtime import assessment_runtime_identity, missing_required_distributions
from ..data.contracts import build_data_contract, compare_to_contract
from ..data.splitter import file_sha256
from ..integrations.pandera_data import PanderaDataContractProvider
from ..integrations import PROVIDER_CAPABILITIES
from ..schemas import TOOL_ASSURANCE_PLAN
from ..session import (
    current_spec, finalize_assessment, get_workflow_blockers, invalidate_assessments, require_session,
    retire_old_policy,
    save_artifact, save_assessment, save_evidence_ref, save_experiment_spec, save_finding,
    save_provider_execution, save_provider_health,
)
from ..common import Stop, json_safe, load_csv, stratum_home, tool
from .split_common import _find_split_manifest, _load_saved_split, _ordered_time_values, split_problem
from .tool_contamination import run_contamination
from .tool_label_quality import run_label_quality
from .tool_leakage_deep import run_leakage_deep


def _health(provider: str, capabilities: list[str], checked_at: str) -> dict:
    installed_version = None
    try:
        installed_version = version(provider)
        _PROVIDER_API_CHECKS[provider]()
        status, detail = "available", "Integration API is available; backend connectivity is not checked during planning."
    except PackageNotFoundError:
        status, detail = "not_installed", f"Distribution '{provider}' is not installed."
    except (ImportError, AttributeError):
        status, detail = "unsupported", "The installed package does not expose the API Stratum uses."
    except Exception as exc:
        status, detail = "unavailable", f"Provider API check failed: {type(exc).__name__}."
    record = ProviderHealth(
        provider=provider, installed=installed_version is not None, version=installed_version,
        capabilities=capabilities if status == "available" else [], status=status,
        checked_at=checked_at, detail=detail,
    )
    record.validate()
    save_provider_health(record)
    return {name: value for name, value in record.__dict__.items() if name != "schema_version"}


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


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Assessment:
    """One assessment of one experiment version; everything saved through it carries the same identifiers."""

    def __init__(self, spec: ExperimentSpec, status: str, split_id: str | None = None):
        self.record = AssuranceAssessment(
            assessment_id=f"assess_{uuid.uuid4().hex[:12]}", experiment_id=spec.experiment_id,
            spec_version=spec.version, sid=spec.sid, mode="assurance", status=status,
            data_fingerprint=spec.dataset_fingerprint, policy_version=ASSURANCE_POLICY_VERSION,
            created_at=_now(), split_id=split_id,
        )
        self.sid = spec.sid
        self.ids = {
            "assessment_id": self.record.assessment_id, "experiment_id": spec.experiment_id,
            "spec_version": spec.version,
        }
        self.scope = {"dataset_fingerprint": spec.dataset_fingerprint, **({"split_id": split_id} if split_id else {})}
        self.evidence: dict[str, EvidenceRef] = {}
        self.findings: list[dict] = []

    def save(self) -> None:
        save_assessment(self.record)

    def add_evidence(self, kind: str, result: dict) -> None:
        scope = {**self.ids, "split_id": self.record.split_id}
        payload = json.dumps(json_safe(result), sort_keys=True, indent=2, default=str)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        directory = stratum_home() / "assurance" / self.sid / self.record.assessment_id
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
            self.sid, "assurance_evidence", str(path),
            metadata={"assessment_id": self.record.assessment_id, "check": kind, "sha256": digest, "scope": scope},
        )
        evidence = EvidenceRef(
            evidence_id=f"evidence_{uuid.uuid4().hex[:12]}", kind=kind, uri=path.as_uri(), sha256=digest, scope=scope,
        )
        save_evidence_ref(self.sid, evidence)
        self.evidence[kind] = evidence

    def add_finding(self, rule_id: str, *, evidence: str | None = None, scope: dict | None = None, **text) -> None:
        """Save a finding; `evidence` names the check behind it. Save the assessment first."""
        finding = Finding(
            finding_id=f"finding_{uuid.uuid4().hex[:12]}", rule_id=rule_id, rule_version=ASSURANCE_POLICY_VERSION,
            evidence_refs=[self.evidence[evidence].evidence_id] if evidence in self.evidence else [],
            scope={**self.scope, **(scope or {})}, **self.ids, **text,
        )
        save_finding(self.sid, finding)
        self.findings.append(finding.__dict__)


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


def _check_validation_plan(plan, split_policy, target: str, columns) -> None:
    if not isinstance(plan, dict):
        raise ValueError("validation_plan must be an object when supplied")
    time_column = plan.get("time_column")
    if not isinstance(time_column, str) or time_column not in columns:
        raise ValueError(f"validation_plan.time_column '{time_column}' is absent from the CSV.")
    if time_column == target:
        raise ValueError("validation_plan.time_column cannot be the target.")
    split_policy = split_policy if isinstance(split_policy, dict) else {}
    strategy = split_policy.get("strategy", split_policy.get("mode"))
    if strategy not in {"temporal", "predefined"}:
        raise ValueError(
            "time_series validation_plan requires a temporal or predefined chronological outer split."
        )
    if strategy == "predefined" and time_column == split_policy.get("split_col"):
        raise ValueError(
            "validation_plan.time_column cannot be the predefined split column because that column is "
            "removed before training."
        )


def _session_csv(file: str, sid: str) -> tuple[Path, pd.DataFrame, dict]:
    path = Path(file).expanduser().resolve()
    df = load_csv(str(path))
    session = require_session(sid)
    if session.get("dataset_path") and Path(session["dataset_path"]).expanduser().resolve() != path:
        raise Stop("CSV path does not match this session. Profile the intended dataset in a new session first.")
    return path, df, session


def _ids(assessments: list[dict]) -> list[str]:
    return [item["assessment_id"] for item in assessments]


@tool
def run_assurance_plan(file: str, sid: str, spec: dict) -> dict:
    """Persist a user-defined experiment scope and plan without claiming checks ran."""
    path, df, session = _session_csv(file, sid)
    target = spec.get("target_column") if isinstance(spec, dict) else None
    if not target or target not in df.columns:
        raise Stop("ExperimentSpec target_column must name a column present in the CSV.")
    if session.get("target_col") and session["target_col"] != target:
        raise Stop("ExperimentSpec target_column does not match the session target.")
    missing_features = sorted(set(spec.get("feature_availability", {})) - set(df.columns))
    if missing_features:
        raise Stop(f"ExperimentSpec features are absent from the CSV: {missing_features}")
    try:
        if spec.get("validation_plan") is not None:
            _check_validation_plan(spec["validation_plan"], spec.get("split_policy"), target, df.columns)
        experiment = ExperimentSpec.from_dict({
            "experiment_id": f"exp_{uuid.uuid4().hex[:12]}", "version": 1, **spec,
            "sid": sid, "dataset_fingerprint": file_sha256(path),
        })
        _check_split_policy(experiment.split_policy, df.columns)
        save_experiment_spec(experiment)
    except (TypeError, ValueError) as exc:
        raise Stop(f"Invalid experiment specification: {exc}") from exc

    retired = retire_old_policy(sid, ASSURANCE_POLICY_VERSION)
    unknown = [name for name, item in experiment.feature_availability.items() if item["state"] == "unknown"]
    assessment = _Assessment(experiment, "blocked" if unknown else "planned")
    assessment.save()
    for feature in unknown:
        assessment.add_finding(
            "FEATURE_AVAILABILITY_UNKNOWN", stage="framing", status="blocked", severity="high",
            title=f"Availability of '{feature}' is unconfirmed",
            observation="The experiment specification marks this feature's prediction-time availability as unknown.",
            why_it_matters="A feature unavailable at scoring time can invalidate the intended evaluation.",
            required_action="Confirm availability with the data owner or remove the feature from the specification.",
            scope={"feature": feature},
        )
    return {
        "sid": sid, **assessment.ids, "assessment_status": assessment.record.status,
        "dataset_fingerprint": experiment.dataset_fingerprint,
        "provider_health": [
            _health(provider, list(capabilities), assessment.record.created_at)
            for provider, capabilities in PROVIDER_CAPABILITIES.items()
        ],
        "planned_capabilities": [
            {"capability": capability, "status": "not_assessed", "reason": "Plan creation does not execute checks."}
            for capability in ("data_contract", "leakage", "split_integrity", "evaluation", "provenance")
        ],
        "findings": assessment.findings,
        "invalidated_assessments": _ids(retired),
        "note": "Planning is not an assessment result. Provider availability does not mean a provider check was executed.",
    }


SERIOUS = {"critical", "high", "blocker"}


def _issue(kind: str, message: str, severity: str = "high", column: str | None = None) -> dict:
    return {"type": kind, "message": message, "severity": severity, "column": column}


def _tool_issues(items: list[dict]) -> list[dict]:
    """Issues in the form the label, leakage and contamination tools report them."""
    issues = []
    for item in items:
        kind = item.get("issue_type") or item["flag_type"]
        issues.append(_issue(kind, item.get("reasoning", kind), item.get("severity", "medium"), item.get("column")))
    return issues


def _succeeded(result: dict) -> dict:
    if "error" in result:
        raise Stop(**result)
    return result


def _check_split_matches(policy: dict, manifest: dict) -> None:
    """The saved split must be the one the specification describes."""
    expected = policy.get("strategy", policy.get("mode"))
    if not expected:
        raise Stop("The assurance specification must declare split_policy.strategy before assessment.")
    if manifest.get("strategy") != expected:
        raise Stop(
            "Saved split strategy does not match the assurance specification.",
            expected_strategy=expected, actual_strategy=manifest.get("strategy"),
        )
    recorded_as = {"time_column": "time_col", "group_column": "group_col", "test_fraction": "test_size"}
    for key, value in policy.items():
        # id_column drives the contamination check; split manifests never record it.
        if key in {"strategy", "mode", "id_column"}:
            continue
        actual = manifest.get("parameters", {}).get(recorded_as.get(key, key))
        if actual != value:
            raise Stop(
                f"Saved split parameter '{key}' does not match the assurance specification.",
                expected=value, actual=actual,
            )


def _row_accounting(manifest: dict, source_rows: int) -> tuple[dict, list[dict]]:
    gap = int(manifest.get("parameters", {}).get("gap_rows", 0)) if manifest["strategy"] == "temporal" else 0
    complete = int(manifest["train_rows"]) + int(manifest["test_rows"]) + gap == source_rows
    result = {
        "status": "pass" if complete else "failed", "source_rows": source_rows, "intentional_gap_rows": gap,
        **{key: manifest[key] for key in ("source_sha256", "train_sha256", "test_sha256", "train_rows", "test_rows")},
    }
    return result, [] if complete else [_issue(
        "split_row_accounting_mismatch",
        "Saved train/test rows and declared temporal gap do not account for the source rows.",
    )]


def _availability_issues(confirmed: list[str], unknown: list[str], absent: list[str]) -> list[dict]:
    issues = []
    if not confirmed:
        issues.append(_issue(
            "no_confirmed_features", "The specification contains no features confirmed available at prediction time.",
        ))
    if unknown:
        issues.append(_issue(
            "unknown_feature_availability", f"Prediction-time availability is unconfirmed for: {', '.join(unknown)}.",
        ))
    if absent:
        issues.append(_issue(
            "confirmed_feature_absent", f"Confirmed features are absent from the saved split: {', '.join(absent)}.",
        ))
    return issues


def _time_order(time_column: str, train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, list[dict]]:
    """Whether every training time comes before every test time."""
    result = {"status": "failed", "time_column": time_column, "requires_strict_order": True}
    try:
        train_times = _ordered_time_values(train[time_column], time_column)
        test_times = _ordered_time_values(test[time_column], time_column)
        latest, earliest = train_times.max(), test_times.min()
        result.update(
            status="pass" if latest < earliest else "failed",
            train_latest=str(latest), test_earliest=str(earliest),
            train_unique_periods=int(train_times.nunique()), test_unique_periods=int(test_times.nunique()),
        )
    except (KeyError, TypeError, ValueError) as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result, [] if result["status"] == "pass" else [_issue(
        "temporal_outer_split_invalid",
        "The saved outer split is not a valid strict chronological evaluation "
        "for the declared time_series validation plan.",
    )]


def _decision_check(sid: str) -> tuple[dict, list[dict]]:
    blockers = get_workflow_blockers(sid)
    return {"status": "blocked" if blockers else "pass", "blocking_decisions": blockers}, [_issue(
        "unresolved_blocking_decisions", "Blocking domain decisions remain unresolved or were answered unsafely.",
    )] if blockers else []


def _runtime_check() -> tuple[dict, list[dict]]:
    identity = assessment_runtime_identity()
    missing = missing_required_distributions(identity)
    return {
        "status": "not_assessed" if missing else "verified", "identity": identity,
        "missing_required_distributions": missing,
    }, [_issue(
        "assessment_runtime_unavailable", "Could not record versions for all required assessment libraries.",
    )] if missing else []


def _add_pandera_finding(assessment: _Assessment, result: dict) -> None:
    """Say whether the optional provider ran; its mismatches are already reported as issues."""
    if result["finding_status"] == "not_assessed":
        rule_id, text = "PANDERA_DATA_CONTRACT_NOT_ASSESSED", {
            "title": "Pandera structural validation was not assessed",
            "observation": result.get("detail") or result.get("error") or f"Provider status: {result['status']}",
            "why_it_matters": "The optional provider contributes structural-schema evidence only; its absence is not a passing check.",
            "required_action": "Review the provider status. Native Stratum contract checks were run separately.",
        }
    elif result["finding_status"] == "pass":
        rule_id, text = "PANDERA_DATA_CONTRACT_VALID", {
            "title": "Pandera structural contract matched",
            "observation": "Required features and observed dtypes in the split were accepted by the Pandera schema.",
            "why_it_matters": "Structural compatibility reduces the risk of accidental schema mismatch between partitions.",
            "required_action": "No structural action is indicated by this check; domain meaning and validity remain separate.",
        }
    else:
        return
    assessment.add_finding(
        rule_id, stage="data_contract", status=result["finding_status"], severity="info",
        evidence="pandera_data_contract", **text,
    )


def _missing_labels_reply(experiment: ExperimentSpec, split_id: str, label_result: dict, count: int, reason: str) -> dict:
    """Unlabeled rows end the assessment early: no later check means anything."""
    assessment = _Assessment(experiment, "failed", split_id)
    assessment.add_evidence("label_quality", label_result)
    assessment.save()
    assessment.add_finding(
        "DATASET_NULL_LABELS", stage="label_quality", status="blocked", severity="high",
        title="Target contains missing labels", observation=reason,
        why_it_matters="Supervised training and evaluation require known outcomes for the rows being assessed.",
        required_action="Resolve or exclude unlabeled rows according to the data collection and labeling process; do not impute outcomes without domain justification.",
        evidence="label_quality", scope={"missing_label_count": count},
    )
    return {
        "sid": experiment.sid, **assessment.ids, "assessment_status": "failed",
        "failure_type": "dataset_fault", "dataset_fingerprint": experiment.dataset_fingerprint,
        "split_id": split_id, "checks": {"label_quality": label_result},
        "checks_not_run": ["provenance", "data_contract", "leakage", "split_contamination", "domain_decisions"],
        "findings": assessment.findings, "evidence": [item.__dict__ for item in assessment.evidence.values()],
    }


@tool
def run_assurance_assess(
    file: str, sid: str, split_id: str, experiment_id: str | None = None,
) -> dict:
    """Execute dataset/split preflight checks and authorize only a matching split."""
    source, df, _ = _session_csv(file, sid)
    experiment = ExperimentSpec.from_dict(current_spec(sid, experiment_id))
    target, policy = experiment.target_column, experiment.split_policy
    fingerprint = file_sha256(source)
    if fingerprint != experiment.dataset_fingerprint:
        raise Stop(
            "Dataset changed after the assurance plan was created; create a new plan.",
            invalidated_assessments=_ids(invalidate_assessments(
                sid, trigger="source_fingerprint_changed",
                reason="The source file no longer matches the fingerprint bound to the experiment specification.",
                changed_data_fingerprint=fingerprint,
            )),
        )
    retired = _ids(retire_old_policy(sid, ASSURANCE_POLICY_VERSION))
    problem = split_problem(_find_split_manifest(sid, split_id), fingerprint)
    if problem:
        invalidated = _ids(invalidate_assessments(
            sid, trigger="split_artifact_changed", reason=problem,
            experiment_id=experiment.experiment_id, split_id=split_id,
        ))
        raise Stop(problem, invalidated_assessments=list(dict.fromkeys(retired + invalidated)))

    label_result = _succeeded(run_label_quality(str(source), target))
    for item in label_result["issues"]:
        if item["issue_type"] == "null_labels":
            reply = _missing_labels_reply(experiment, split_id, label_result, item["count"], item["reasoning"])
            return {**reply, "invalidated_assessments": retired}

    train, test, manifest = _load_saved_split(str(source), target, sid, split_id)
    _check_split_matches(policy, manifest)
    features = {state: [] for state in ("confirmed", "unknown", "rejected")}
    for name, item in experiment.feature_availability.items():
        features[item["state"]].append(name)
    confirmed = features["confirmed"]
    # A split is only saved when both parts have the same features.
    present = [name for name in confirmed if name in train.columns]

    checks: dict[str, dict] = {}
    issues: list[dict] = []

    def report(check: str, result: dict | None, found: list[dict]) -> None:
        if result is not None:
            checks[check] = result
        issues.extend({"check": check, **item} for item in found)

    report("provenance", *_row_accounting(manifest, len(df)))
    report("feature_availability", None, _availability_issues(
        confirmed, features["unknown"], [name for name in confirmed if name not in present]
    ))
    if experiment.validation_plan is not None:
        report("temporal_validation_protocol", *_time_order(experiment.validation_plan["time_column"], train, test))

    contract = build_data_contract(train[[*present, target]], target=target)
    scored = test[[*present, target]]
    contract_result = compare_to_contract(contract, scored, target=target, prediction_data=False)
    report("data_contract", contract_result, [
        _issue(item["issue_type"], item["message"], "high" if item["severity"] == "blocker" else "medium", item.get("column"))
        for item in contract_result["issues"]
    ])
    pandera_started = _now()
    pandera_result = PanderaDataContractProvider().validate(contract, scored)
    pandera_completed = _now()
    report("pandera_data_contract", pandera_result, [
        _issue(
            "pandera_schema_mismatch",
            f"Pandera found {item['failure_count']} structural mismatch(es) for {item['column']} ({item['check']}).",
            "medium", item.get("column"),
        )
        for item in pandera_result.get("issues", [])
    ])
    report("label_quality", label_result, _tool_issues(label_result["issues"]))
    time_col = policy.get("time_column", policy.get("time_col"))
    leakage = _succeeded(run_leakage_deep(
        str(source), target, time_col=time_col, sid=sid, features=confirmed, confirmed_features=confirmed,
    ))
    report("leakage", leakage, _tool_issues(leakage["flags"]))
    contamination = _succeeded(run_contamination(
        manifest["train_path"], manifest["test_path"], target=target,
        id_col=policy.get("id_column"), time_col=time_col,
    ))
    report("split_contamination", contamination, _tool_issues(contamination["flags"]))
    report("domain_decisions", *_decision_check(sid))  # After the leakage check, which can raise new decisions.
    report("assessment_runtime", *_runtime_check())

    # Saved as "running" so an interrupted assessment can never approve training.
    assessment = _Assessment(experiment, "running", split_id)
    for name, result in checks.items():
        assessment.add_evidence(name, result)
    assessment.save()
    execution = ProviderExecution(
        execution_id=f"provider_{uuid.uuid4().hex[:12]}", **assessment.ids, provider="pandera",
        provider_version=pandera_result.get("provider_version"), capability="data_contract",
        status=pandera_result["status"],
        config_digest=hashlib.sha256(
            json.dumps(contract, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest(),
        started_at=pandera_started, completed_at=pandera_completed, external_execution_id=None,
        artifact_uri=assessment.evidence["pandera_data_contract"].uri,
        error=(pandera_result.get("error") or pandera_result.get("detail"))
        if pandera_result["status"] in {"failed", "misconfigured"} else None,
        scope={
            "data_fingerprint": fingerprint, "split_id": split_id,
            "assessment_runtime": checks["assessment_runtime"]["identity"],
        },
    )
    save_provider_execution(sid, execution)
    for item in issues:
        level = item["severity"]
        assessment.add_finding(
            item["type"].upper(), stage=item["check"], status="blocked" if level in SERIOUS else "warning",
            severity="high" if level == "blocker" else level,
            title=item["type"].replace("_", " ").capitalize(), observation=item["message"],
            why_it_matters="This finding may affect whether the specified evaluation answers the intended question.",
            required_action="Review the evidence and resolve the underlying data or experiment-scope issue.",
            evidence=item["check"], scope={"column": item["column"]} if item["column"] else None,
        )
    _add_pandera_finding(assessment, pandera_result)
    status = "blocked" if any(item["severity"] in SERIOUS for item in issues) else "ready_for_training"
    finalize_assessment(sid, assessment.record.assessment_id, status)

    return {
        "sid": sid, **assessment.ids, "assessment_status": status,
        "dataset_fingerprint": fingerprint, "split_id": split_id,
        "checks": checks, "findings": assessment.findings,
        "evidence": [item.__dict__ for item in assessment.evidence.values()],
        "provider_executions": [execution.__dict__],
        "invalidated_assessments": retired,
        "excluded_features": features["rejected"],
        "training_features": present,
        "note": "This is a pre-training assessment; model evaluation is produced by stratum_train after authorization.",
    }
