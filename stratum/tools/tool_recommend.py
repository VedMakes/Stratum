from __future__ import annotations

from ..common import json_safe
from ..session import log_event, save_artifact
from .tool_status import session_status


def _model_artifacts(status: dict, kind: str, model_id: str) -> list[dict]:
    return [
        artifact for artifact in status.get("artifacts", [])
        if artifact.get("kind") == kind and artifact.get("model_id") == model_id
    ]


def _recommendation(
    recommendation_id: str,
    title: str,
    next_tool: str,
    rationale: str,
    trade_off: str,
    would_change: str,
    evidence: list[dict],
    *,
    requires_user_choice: bool = False,
) -> dict:
    return {
        "recommendation_id": recommendation_id,
        "title": title,
        "next_tool": next_tool,
        "rationale": rationale,
        "trade_off": trade_off,
        "what_would_change_this_recommendation": would_change,
        "evidence": evidence,
        "requires_user_choice": requires_user_choice,
    }


def run_recommend(sid: str | None = None, file: str | None = None) -> dict:
    status = session_status(sid=sid, file=file)
    if "error" in status:
        return status

    model_id = status.get("best_model")
    recommendations = []
    if status.get("blocking_decisions"):
        blockers = status["blocking_decisions"]
        recommendations.append(_recommendation(
            "resolve_blocking_decisions",
            "Resolve the blocking domain questions before further modeling",
            "stratum_decisions",
            "The session contains unresolved or unsafe decisions that block protected operations.",
            "Waiting for domain input delays experiments but avoids silently assuming target or feature semantics.",
            "A user answer that exactly matches a declared safe answer clears the relevant gate; unknown or unsafe answers do not.",
            [{"source": "decision", "id": item["decision_id"], "type": item["decision_type"]} for item in blockers],
            requires_user_choice=True,
        ))
    elif not model_id and status.get("runs"):
        recommendations.append(_recommendation(
            "choose_evaluation_scope",
            "Choose an evaluation scope before selecting a model",
            "stratum_status",
            "Saved runs exist, but their evaluation scopes or selected scores do not support a session-wide winner.",
            "Scores from different datasets, targets, partitions, or objectives cannot establish a predictive winner.",
            "Choose a verified comparison group matching the intended use, or collect the missing evaluation evidence.",
            [{"source": "session", "id": status["sid"], "field": "comparison_groups",
              "value": status.get("comparison_groups", [])}],
            requires_user_choice=True,
        ))
    elif not model_id:
        return json_safe({
            "sid": status["sid"],
            "best_model": None,
            "recommendations": [],
            "reason": "No saved model run is available to ground an experiment recommendation.",
            "recommendations_are_not_decisions": True,
        })
    else:
        best = next(run for run in status["runs"] if run["model_id"] == model_id)
        comparison = best.get("baseline_comparison")
        run_evidence = [{
            "source": "run",
            "id": model_id,
            "field": "baseline_comparison",
            "value": comparison,
        }] if comparison else [{
            "source": "run", "id": model_id, "field": "metrics", "value": best["metrics"],
        }]
        warnings = best.get("evaluation_warnings") or []
        support_warnings = [
            warning for warning in warnings
            if any(term in warning.casefold() for term in ("class", "support", "target is constant"))
        ]
        validations = _model_artifacts(status, "validation", model_id)
        independent_validations = [
            item for item in validations
            if (item.get("metadata") or {}).get("source_sha256")
            and (item.get("metadata") or {}).get("source_sha256") != best.get("dataset_sha256")
        ]
        validation_limitations = [
            warning
            for artifact in independent_validations
            for warning in (artifact.get("metadata") or {}).get("warnings", [])
            if any(term in warning.casefold() for term in ("class", "support", "target is constant"))
        ]
        if not independent_validations or validation_limitations:
            if validation_limitations:
                rationale = (
                    "Independent validation exists, but its recorded diagnostics identify support or target limitations: "
                    + "; ".join(dict.fromkeys(validation_limitations))
                )
            elif support_warnings:
                rationale = (
                    "The saved evaluation reports support or target caveats. A separate labeled sample that represents "
                    "the intended use would provide additional evidence; adequacy depends on the task and decision context."
                )
            else:
                rationale = (
                    "No independent labeled validation artifact is saved for the current best model. "
                    "Choose data representative of the intended use; row count alone cannot establish adequacy."
                )
            recommendations.append(_recommendation(
                "independent_validation",
                "Validate on a representative, independently labeled dataset",
                "stratum_validate",
                rationale,
                "Requires access to labeled data that represents the intended use. Interpret metric precision and class support in context; a row threshold cannot establish representativeness or adequacy.",
                "Observed support, metric uncertainty, population coverage, and the decision's error costs determine whether more data or a different evaluation design is needed.",
                run_evidence + ([{
                    "source": "run", "id": model_id,
                    "field": "evaluation_warnings", "value": warnings,
                }] if warnings else []),
            ))

        stability = _model_artifacts(status, "stability", model_id)
        strategy = best.get("split_strategy")
        if not stability and strategy != "predefined":
            recommendations.append(_recommendation(
                "estimate_metric_stability",
                "Estimate fold-to-fold metric spread",
                "stratum_stability",
                "The session has no saved stability analysis for the best run.",
                "Repeated CV adds computation and measures sensitivity within this dataset; it is not an independent validation set or a confidence interval.",
                "Large fold spread would argue against fine-grained model ranking and favor more representative data or a simpler protocol; consistently narrow spread would make the selected metric more repeatable on this dataset.",
                [{"source": "run", "id": model_id, "field": "selection", "value": best.get("selection")},
                 {"source": "run", "id": model_id, "field": "split_strategy", "value": strategy}],
            ))

        if independent_validations and not _model_artifacts(status, "segment_analysis", model_id):
            validation = independent_validations[-1]
            validation_meta = validation.get("metadata") or {}
            recommendations.append(_recommendation(
                "inspect_validation_errors",
                "Find supported slices with elevated validation error",
                "stratum_segments",
                "A labeled independent validation artifact is available, but no error-segment analysis is saved for this model.",
                "Segment findings are descriptive and may be noisy across candidate slices. Choose a minimum support appropriate to the decision and confirm any pattern before changing features.",
                "A supported, actionable error pattern may justify a user-approved feature or data-collection experiment; sparse or unstable slices call for more evidence, not automatic model changes.",
                [{"source": "artifact", "id": validation["artifact_id"], "kind": "validation",
                  "rows_evaluated": validation_meta.get("rows_evaluated")},
                 {"source": "run", "id": model_id, "field": "metrics", "value": best["metrics"]}],
                requires_user_choice=True,
            ))

    dataset_path = ""
    if model_id:
        best = next(run for run in status["runs"] if run["model_id"] == model_id)
        dataset_path = best.get("dataset_path") or ""
    if not dataset_path:
        contracts = [a for a in status.get("artifacts", []) if a.get("kind") == "data_contract"]
        if contracts:
            dataset_path = contracts[-1].get("path") or ""
    result = {
        "sid": status["sid"],
        "best_model": model_id,
        "recommendations": recommendations[:3],
        "recommendations_are_not_decisions": True,
        "note": "Recommendations summarize saved evidence; they do not execute tools, change a protocol, or represent user approval.",
    }
    save_artifact(
        status["sid"], "experiment_recommendations", dataset_path,
        model_id=model_id,
        metadata={
            "recommendations": result["recommendations"],
            "recommendations_are_not_decisions": True,
        },
    )
    log_event(
        status["sid"], "tool", "recommendations_generated",
        "Generated evidence-linked experiment recommendations",
        {"model_id": model_id,
         "recommendation_ids": [item["recommendation_id"] for item in recommendations[:3]]},
    )
    return json_safe(result)
