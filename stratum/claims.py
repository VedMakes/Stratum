"""Deterministic, evidence-scoped claim records for session handoffs."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .assurance import ClaimRecord


def _claim(
    sid: str, claim_type: str, status: str, statement: str, reason: str,
    evidence_refs: list[str] | None = None, scope: dict[str, Any] | None = None,
    limitations: list[str] | None = None,
) -> dict:
    refs = evidence_refs or []
    scoped = scope or {}
    identity = json.dumps(
        [sid, claim_type, refs, scoped], sort_keys=True, separators=(",", ":"),
    ).encode()
    record = ClaimRecord(
        claim_id=f"claim_{hashlib.sha256(identity).hexdigest()[:16]}",
        sid=sid, claim_type=claim_type, status=status, statement=statement,
        reason=reason, evidence_refs=refs, scope=scoped,
        limitations=limitations or [],
    )
    record.validate()
    return record.__dict__


def _matching_selection_uses(report: dict, run: dict) -> list[dict]:
    dataset_fingerprint = run.get("dataset_sha256")
    split_id = run.get("split_id")
    if not dataset_fingerprint or not split_id or not run.get("target"):
        return []
    return [
        use for use in report.get("evaluation_uses", [])
        if use.get("model_id") == run.get("model_id")
        and use.get("purpose") == "selection"
        and use.get("status") == "completed"
        and use.get("dataset_fingerprint") == dataset_fingerprint
        and use.get("target_column") == run.get("target")
        and use.get("split_id") == split_id
        and bool(use.get("evaluation_fingerprint"))
    ]


def _baseline_claim(report: dict, run: dict | None) -> dict:
    sid = report["sid"]
    if run is None:
        return _claim(
            sid, "baseline_improvement", "not_assessed",
            "No model-versus-baseline result is recorded.",
            "A trained run and its evaluation evidence are unavailable.",
        )
    comparison = run.get("baseline_comparison") or {}
    uses = _matching_selection_uses(report, run)
    if not comparison or len(uses) != 1:
        return _claim(
            sid, "baseline_improvement", "not_assessed",
            "Whether the model improves on a baseline has not been established.",
            "A unique completed selection-evaluation record matching the run's dataset and split is required.",
            [run["model_id"]],
            {"dataset_fingerprint": run.get("dataset_sha256"), "split_id": run.get("split_id")},
        )
    metric = comparison.get("metric")
    model_score = comparison.get("model_score")
    baseline_score = comparison.get("baseline_score")
    improvement = comparison.get("improvement")
    if not metric or not all(isinstance(value, (int, float)) for value in (
        model_score, baseline_score, improvement,
    )):
        status = "not_assessed"
        statement = "The model-versus-baseline result is incomplete."
        reason = "The recorded comparison is missing a supported metric or numeric scores."
    elif improvement > 0:
        status = "supported_within_scope"
        statement = (
            f"On the recorded selection holdout, {run.get('model', 'the model')} scored "
            f"{model_score:g} on {metric}, versus {baseline_score:g} for the recorded "
            "featureless baseline."
        )
        reason = "The saved run comparison and its unique completed evaluation-use record agree in dataset and split scope."
    else:
        status = "unsupported"
        statement = f"The recorded run does not improve on its featureless baseline for {metric}."
        reason = "The direction-adjusted holdout comparison is zero or favors the baseline."
    use = uses[0]
    return _claim(
        sid, "baseline_improvement", status, statement, reason,
        [run["model_id"], use["use_id"]],
        {
            "dataset_fingerprint": run.get("dataset_sha256"),
            "evaluation_fingerprint": use.get("evaluation_fingerprint"),
            "split_id": run.get("split_id"), "target": run.get("target"),
            "metric": metric, "model_score": model_score,
            "baseline_score": baseline_score,
        },
        ["This is a comparison on the recorded selection holdout, not evidence of population generalization."],
    )


def _model_comparison_claim(report: dict, run: dict | None) -> dict:
    sid = report["sid"]
    change = (run or {}).get("change_from_previous") or {}
    previous_id = change.get("previous_model_id")
    previous = next(
        (item for item in report.get("runs", []) if item.get("model_id") == previous_id),
        None,
    )
    uses = _matching_selection_uses(report, run) if run else []
    prior_uses = _matching_selection_uses(report, previous) if previous else []
    same_evaluation_rows = (
        len(uses) == 1 and len(prior_uses) == 1
        and uses[0].get("evaluation_fingerprint") == prior_uses[0].get("evaluation_fingerprint")
    )
    if not change.get("metric_comparable") or not same_evaluation_rows:
        return _claim(
            sid, "model_comparison", "not_assessed",
            "A comparable improvement over the prior run has not been established.",
            "Both runs need completed evaluation-use evidence on the same dataset, target, split, and metric.",
            [item for item in (previous_id, (run or {}).get("model_id")) if item],
        )
    delta = change.get("metric_delta")
    if not isinstance(delta, (int, float)):
        return _claim(
            sid, "model_comparison", "not_assessed",
            "The comparable metric change is unavailable.",
            "The run comparison contains no numeric direction-adjusted delta.",
            [previous_id, run["model_id"], prior_uses[0]["use_id"], uses[0]["use_id"]],
        )
    improved = delta > 0
    return _claim(
        sid, "model_comparison",
        "supported_within_scope" if improved else "unsupported",
        ("The newer run improved on the prior run" if improved
         else "The newer run did not improve on the prior run"),
        "The runs have matching dataset, target, exact split, metric, and completed selection-use records.",
        [previous_id, run["model_id"], prior_uses[0]["use_id"], uses[0]["use_id"]],
        {
            "dataset_fingerprint": run.get("dataset_sha256"),
            "split_id": run.get("split_id"), "target": run.get("target"),
            "metric": change.get("metric"), "direction_adjusted_delta": delta,
        },
        ["This comparison is scoped to the shared selection holdout and does not establish generalization."],
    )


def build_claim_register(report: dict) -> list[dict]:
    """Create conservative claims from current report evidence, never free-form LLM judgment."""
    runs = report.get("runs") or []
    best = next(
        (run for run in runs if run.get("model_id") == report.get("best_model")),
        None,
    )
    claims = [_baseline_claim(report, best), _model_comparison_claim(report, best)]
    sid = report["sid"]
    claims.extend([
        _claim(
            sid, "generalization", "not_assessed",
            "Performance on future or broader populations has not been established.",
            "Offline holdout performance alone does not establish transport to the intended population.",
            [best["model_id"]] if best else [],
            {"dataset_fingerprint": best.get("dataset_sha256")} if best else {},
            ["Requires domain-appropriate external or prospective validation and an explicit target population."],
        ),
        _claim(
            sid, "subgroup_performance", "not_assessed",
            "Adequate performance across all relevant subgroups has not been established.",
            "No evidence establishes which subgroups are decision-relevant or that all were evaluated with adequate support.",
            [artifact["artifact_id"] for kind, artifact in report.get("diagnostics", {}).items()
             if kind == "group_evaluation"],
            limitations=["A selected group analysis does not establish coverage of every relevant subgroup."],
        ),
        _claim(
            sid, "temporal_validity", "not_assessed",
            "Validity for future prediction times has not been established.",
            "A split strategy or offline score alone cannot establish feature availability, horizon alignment, or future stability.",
            [best["model_id"]] if best else [],
            {"split_id": best.get("split_id")} if best else {},
            ["Requires confirmed prediction-time semantics and appropriate temporal validation."],
        ),
        _claim(
            sid, "causal_effect", "not_applicable",
            "No causal-effect claim is made by this predictive modeling workflow.",
            "Classification and regression scores do not identify causal effects.",
            [], {"task": "predictive_classification_or_regression"},
            ["Causal questions require a separate causal design and assumptions."],
        ),
        _claim(
            sid, "production_readiness", "not_assessed",
            "Production readiness has not been assessed.",
            "Local training, validation, prediction, and export do not establish deployment, operational monitoring, or live-system performance.",
            [best["model_id"]] if best else [],
            {"model_id": best["model_id"]} if best else {},
            ["Requires operational, security, monitoring, rollback, and live or deployment evidence."],
        ),
    ])
    return claims
