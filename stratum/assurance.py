"""Versioned assurance records and explicit state validation."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

ASSURANCE_POLICY_VERSION = "1.2.0"


def _required(value: Any, name: str) -> None:
    if value is None or value == "":
        raise ValueError(f"{name} is required")


def _positive_version(value: int, name: str = "schema_version") -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    sid: str
    version: int
    objective: str
    task: str
    target_column: str
    dataset_fingerprint: str
    row_unit: str
    prediction_time: str
    feature_availability: dict[str, dict[str, Any]]
    split_policy: dict[str, Any]
    primary_metric: str
    metric_direction: str
    schema_version: int = 1
    validation_plan: dict[str, Any] | None = None

    def validate(self) -> None:
        _positive_version(self.schema_version)
        _positive_version(self.version, "version")
        for name in ("experiment_id", "sid", "objective", "task", "target_column",
                     "dataset_fingerprint", "row_unit", "prediction_time", "primary_metric"):
            _required(getattr(self, name), name)
        if self.task not in {"classification", "regression"}:
            raise ValueError("task must be classification or regression")
        if self.metric_direction not in {"minimize", "maximize"}:
            raise ValueError("metric_direction must be minimize or maximize")
        metric_directions = (
            {
                "accuracy": "maximize", "balanced_accuracy": "maximize",
                "f1": "maximize", "roc_auc": "maximize",
            }
            if self.task == "classification" else
            {"mse": "minimize", "mae": "minimize", "rmse": "minimize", "r2": "maximize"}
        )
        expected_direction = metric_directions.get(self.primary_metric)
        if expected_direction is None:
            from sklearn.metrics import get_scorer

            try:
                scorer = get_scorer(self.primary_metric)
            except ValueError as exc:
                raise ValueError(
                    f"Unknown primary_metric '{self.primary_metric}'. Use a supported model metric "
                    "or an installed scikit-learn scorer name."
                ) from exc
            expected_direction = "maximize" if scorer._sign > 0 else "minimize"
        if self.metric_direction != expected_direction:
            raise ValueError(
                f"metric_direction for {self.primary_metric} must be {expected_direction}"
            )
        if not isinstance(self.feature_availability, dict) or not isinstance(self.split_policy, dict):
            raise ValueError("feature_availability and split_policy must be objects")
        if self.validation_plan is not None:
            if not isinstance(self.validation_plan, dict):
                raise ValueError("validation_plan must be an object when supplied")
            allowed_validation_fields = {
                "strategy", "time_column", "n_splits", "gap_periods", "rationale",
            }
            unknown_validation_fields = set(self.validation_plan) - allowed_validation_fields
            if unknown_validation_fields:
                raise ValueError(
                    f"Unknown validation_plan fields: {sorted(unknown_validation_fields)}"
                )
            if self.validation_plan.get("strategy") != "time_series":
                raise ValueError("validation_plan.strategy must be time_series")
            for field_name in ("time_column", "rationale"):
                value = self.validation_plan.get(field_name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"validation_plan.{field_name} must be a non-empty string")
            time_column = self.validation_plan["time_column"]
            if time_column == self.target_column:
                raise ValueError("validation_plan.time_column cannot be the target column")
            outer_strategy = self.split_policy.get("strategy", self.split_policy.get("mode"))
            if outer_strategy not in {"temporal", "predefined"}:
                raise ValueError(
                    "time_series validation_plan requires a temporal or predefined outer split"
                )
            if outer_strategy == "predefined" and time_column == self.split_policy.get("split_col"):
                raise ValueError(
                    "validation_plan.time_column cannot be the predefined split column"
                )
            n_splits = self.validation_plan.get("n_splits")
            if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
                raise ValueError("validation_plan.n_splits must be an integer of at least 2")
            gap_periods = self.validation_plan.get("gap_periods", 0)
            if not isinstance(gap_periods, int) or isinstance(gap_periods, bool) or gap_periods < 0:
                raise ValueError("validation_plan.gap_periods must be a non-negative integer")
        for feature, state in self.feature_availability.items():
            if not isinstance(feature, str) or not isinstance(state, dict) or state.get("state") not in {
                "confirmed", "rejected", "unknown",
            }:
                raise ValueError(f"feature_availability[{feature!r}] requires state confirmed, rejected, or unknown")

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ExperimentSpec":
        names = {item.name for item in fields(cls)}
        unknown = set(payload) - names
        if unknown:
            raise ValueError(f"Unknown ExperimentSpec fields: {sorted(unknown)}")
        required = names - {"schema_version", "validation_plan"}
        missing = required - set(payload)
        if missing:
            raise ValueError(f"Missing ExperimentSpec fields: {sorted(missing)}")
        result = cls(**payload)
        result.validate()
        return result


@dataclass(frozen=True)
class EvidenceRef:
    evidence_id: str
    kind: str
    uri: str
    sha256: str
    scope: dict[str, Any]
    schema_version: int = 1

    def validate(self) -> None:
        _positive_version(self.schema_version)
        for name in ("evidence_id", "kind", "uri", "sha256"):
            _required(getattr(self, name), name)
        if not isinstance(self.scope, dict) or not self.scope:
            raise ValueError("scope must identify the evidence scope")


@dataclass(frozen=True)
class Finding:
    finding_id: str
    rule_id: str
    rule_version: str
    assessment_id: str
    experiment_id: str
    spec_version: int
    stage: str
    status: str
    severity: str
    title: str
    observation: str
    why_it_matters: str
    required_action: str
    evidence_refs: list[str]
    scope: dict[str, Any]
    schema_version: int = 1

    def validate(self) -> None:
        _positive_version(self.schema_version)
        _positive_version(self.spec_version, "spec_version")
        for name in ("finding_id", "rule_id", "rule_version", "assessment_id", "experiment_id",
                     "stage", "title", "observation", "why_it_matters", "required_action"):
            _required(getattr(self, name), name)
        if self.status not in {"pass", "warning", "blocked", "not_assessed", "not_applicable"}:
            raise ValueError("invalid finding status")
        if self.severity not in {"critical", "high", "medium", "low", "info"}:
            raise ValueError("invalid finding severity")
        if not isinstance(self.evidence_refs, list) or not isinstance(self.scope, dict) or not self.scope:
            raise ValueError("findings require evidence_refs and a non-empty scope")


@dataclass(frozen=True)
class ProviderExecution:
    execution_id: str
    assessment_id: str
    experiment_id: str
    spec_version: int
    provider: str
    provider_version: str | None
    capability: str
    status: str
    config_digest: str | None
    started_at: str
    completed_at: str | None
    external_execution_id: str | None
    artifact_uri: str | None
    error: str | None
    schema_version: int = 1
    scope: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        _positive_version(self.schema_version)
        _positive_version(self.spec_version, "spec_version")
        for name in ("execution_id", "assessment_id", "experiment_id", "provider", "capability", "started_at"):
            _required(getattr(self, name), name)
        if self.status not in {"executed", "skipped_disabled", "not_installed", "unsupported",
                               "misconfigured", "failed", "unavailable"}:
            raise ValueError("invalid provider execution status")
        if self.status == "executed" and not self.completed_at:
            raise ValueError("executed provider work requires completed_at")
        if self.status in {"failed", "misconfigured"} and not self.error:
            raise ValueError(f"{self.status} provider work requires an error description")
        if not isinstance(self.scope, dict) or not self.scope:
            raise ValueError("provider execution requires a non-empty scope")
        for name in ("data_fingerprint", "split_id"):
            _required(self.scope.get(name), f"scope.{name}")


@dataclass(frozen=True)
class EvaluationUse:
    use_id: str
    sid: str
    model_id: str
    dataset_fingerprint: str
    evaluation_fingerprint: str
    target_column: str
    purpose: str
    status: str
    created_at: str
    split_id: str | None = None
    experiment_id: str | None = None
    spec_version: int | None = None
    candidate_fingerprint: str | None = None
    schema_version: int = 1

    def validate(self) -> None:
        _positive_version(self.schema_version)
        for name in ("use_id", "sid", "model_id", "dataset_fingerprint",
                     "evaluation_fingerprint", "target_column", "created_at"):
            _required(getattr(self, name), name)
        if self.purpose not in {"selection", "validation", "final"}:
            raise ValueError("purpose must be selection, validation, or final")
        if self.status not in {"started", "completed", "failed"}:
            raise ValueError("status must be started, completed, or failed")
        if self.spec_version is not None:
            _positive_version(self.spec_version, "spec_version")
        if self.purpose == "final" and not self.candidate_fingerprint:
            raise ValueError("final evaluation use requires a frozen candidate fingerprint")


@dataclass(frozen=True)
class CandidateFreeze:
    freeze_id: str
    sid: str
    model_id: str
    candidate_fingerprint: str
    artifact_sha256: str
    dataset_fingerprint: str
    target_column: str
    feature_names: list[str]
    metric: str
    metric_direction: str
    frozen_at: str
    experiment_id: str | None = None
    spec_version: int | None = None
    schema_version: int = 1
    operating_point: dict | None = None

    def validate(self) -> None:
        _positive_version(self.schema_version)
        for name in ("freeze_id", "sid", "model_id", "candidate_fingerprint", "artifact_sha256",
                     "dataset_fingerprint", "target_column", "metric", "frozen_at"):
            _required(getattr(self, name), name)
        if self.metric_direction not in {"minimize", "maximize"}:
            raise ValueError("metric_direction must be minimize or maximize")
        if not isinstance(self.feature_names, list) or not self.feature_names:
            raise ValueError("feature_names must be a non-empty list")
        if self.spec_version is not None:
            _positive_version(self.spec_version, "spec_version")


@dataclass(frozen=True)
class ProviderHealth:
    provider: str
    installed: bool
    version: str | None
    capabilities: list[str]
    status: str
    checked_at: str
    detail: str | None
    schema_version: int = 1

    def validate(self) -> None:
        _positive_version(self.schema_version)
        _required(self.provider, "provider")
        _required(self.checked_at, "checked_at")
        if self.status not in {"available", "not_installed", "unsupported", "misconfigured", "unavailable"}:
            raise ValueError("invalid provider health status")
        if self.installed and not self.version:
            raise ValueError("installed provider health requires its actual version")
        if not self.installed and self.status == "available":
            raise ValueError("uninstalled provider cannot be available")


@dataclass(frozen=True)
class AssuranceAssessment:
    assessment_id: str
    experiment_id: str
    spec_version: int
    sid: str
    mode: str
    status: str
    data_fingerprint: str
    policy_version: str
    created_at: str
    split_id: str | None = None
    schema_version: int = 1

    def validate(self) -> None:
        _positive_version(self.schema_version)
        _positive_version(self.spec_version, "spec_version")
        for name in ("assessment_id", "experiment_id", "sid", "data_fingerprint", "policy_version", "created_at"):
            _required(getattr(self, name), name)
        if self.mode not in {"exploratory", "assurance"}:
            raise ValueError("mode must be exploratory or assurance")
        if self.status not in {
            "planned", "running", "blocked", "ready_for_training", "complete", "failed", "stale",
        }:
            raise ValueError("invalid assessment status")


@dataclass(frozen=True)
class AssuranceInvalidation:
    invalidation_id: str
    sid: str
    assessment_id: str
    experiment_id: str
    spec_version: int
    trigger: str
    reason: str
    previous_status: str
    scope: dict[str, Any]
    created_at: str
    schema_version: int = 1

    def validate(self) -> None:
        _positive_version(self.schema_version)
        _positive_version(self.spec_version, "spec_version")
        for name in ("invalidation_id", "sid", "assessment_id", "experiment_id",
                     "trigger", "reason", "previous_status", "created_at"):
            _required(getattr(self, name), name)
        if not isinstance(self.scope, dict) or not self.scope:
            raise ValueError("invalidation requires a non-empty prior evidence scope")


@dataclass(frozen=True)
class ClaimRecord:
    claim_id: str
    sid: str
    claim_type: str
    status: str
    statement: str
    reason: str
    evidence_refs: list[str]
    scope: dict[str, Any]
    limitations: list[str]
    schema_version: int = 1

    def validate(self) -> None:
        _positive_version(self.schema_version)
        for name in ("claim_id", "sid", "claim_type", "statement", "reason"):
            _required(getattr(self, name), name)
        if self.claim_type not in {
            "baseline_improvement", "model_comparison", "generalization",
            "subgroup_performance", "temporal_validity", "causal_effect",
            "production_readiness",
        }:
            raise ValueError("invalid claim_type")
        if self.status not in {
            "supported_within_scope", "overstated", "unsupported",
            "not_assessed", "not_applicable",
        }:
            raise ValueError("invalid claim status")
        if not isinstance(self.evidence_refs, list) or not isinstance(self.scope, dict):
            raise ValueError("claims require evidence_refs and a scope object")
        if self.status == "supported_within_scope" and (not self.evidence_refs or not self.scope):
            raise ValueError("supported claims require evidence references and an explicit scope")
        if self.status == "supported_within_scope" and any(
            value is None or value == "" for value in self.scope.values()
        ):
            raise ValueError("supported claims require complete, non-empty scope values")
        if not isinstance(self.limitations, list):
            raise ValueError("claim limitations must be a list")
