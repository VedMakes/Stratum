from __future__ import annotations

from datetime import datetime, timezone
import uuid

import numpy as np

from ..assurance import EvaluationUse
from ..common import json_safe
from ..data.splitter import file_sha256, rowset_fingerprint
from ..session import (
    finalize_evaluation_use, get_candidate_freeze, save_artifact, save_evaluation_use,
)
from ..scoring import resolve_scorer, score_estimator
from .tool_freeze_candidate import _candidate_fingerprint
from .eval_common import (
    calibration_bins,
    confusion_summary,
    evaluate_predictions,
    evaluation_warnings,
    load_labeled_frame,
    load_run_model,
    operating_point_report,
    predict_scores,
    residual_summary,
    select_positive,
)
from .tool_operating_point import latest_operating_point


def run_validate(
    model_id: str, file: str, target: str | None = None, sid: str | None = None,
    purpose: str = "validation",
) -> dict:
    if purpose not in {"validation", "final"}:
        return {"error": "purpose must be validation or final."}
    run, estimator, error = load_run_model(model_id, sid)
    if error:
        return error
    frozen = None
    candidate_fingerprint = None
    if purpose == "final":
        frozen = get_candidate_freeze(model_id)
        if not frozen:
            return {"error": "Final evaluation needs a frozen candidate first (stratum_freeze_candidate)."}
        artifact_sha256 = (run.get("provenance") or {}).get("artifact", {}).get("sha256")
        candidate_fingerprint = _candidate_fingerprint(
            run, artifact_sha256 or "", frozen.get("operating_point")
        )
        if candidate_fingerprint != frozen["candidate_fingerprint"]:
            return {"error": "Frozen candidate no longer matches the saved run or artifact."}
    df, X, y, error = load_labeled_frame(file, run, target)
    if error:
        return error
    resolved_target = target or run["target_col"]
    if purpose == "final" and resolved_target != frozen["target_column"]:
        return {"error": "Final evaluation target must match the frozen candidate target."}
    dataset_fingerprint = file_sha256(file)
    evaluation_fingerprint = rowset_fingerprint(df[list(run.get("feature_names") or []) + [resolved_target]])
    if purpose == "final" and dataset_fingerprint == frozen["dataset_fingerprint"]:
        return {"error": "Final evaluation data must be independent of the candidate's training dataset."}
    selection = (run.get("training_policy") or {}).get("selection") or {}
    selection_metric = selection.get("metric")
    if selection_metric:
        try:
            resolve_scorer(selection_metric)
        except ValueError as exc:
            return {
                "error": f"Saved selection metric cannot be evaluated: {exc}",
                "evaluation_status": "not_started",
            }
    use = EvaluationUse(
        use_id=f"eval_{uuid.uuid4().hex[:12]}", sid=run["sid"], model_id=model_id,
        dataset_fingerprint=dataset_fingerprint, evaluation_fingerprint=evaluation_fingerprint,
        target_column=resolved_target, purpose=purpose, status="started",
        created_at=datetime.now(timezone.utc).isoformat(),
        experiment_id=frozen.get("experiment_id") if frozen else None,
        spec_version=frozen.get("spec_version") if frozen else None,
        candidate_fingerprint=candidate_fingerprint,
    )
    try:
        prior_uses = save_evaluation_use(use)
    except ValueError as exc:
        return {"error": str(exc), "evaluation_status": "not_started"}
    try:
        predictions, scores = predict_scores(estimator, X)
        metrics = evaluate_predictions(
            run["task"], y, predictions, scores,
            class_labels=getattr(estimator, "classes_", None),
        )
        if selection_metric:
            metric_name, metric_value, _ = score_estimator(
                estimator, X, y, selection_metric
            )
            metrics[metric_name] = metric_value
    except Exception as exc:
        finalize_evaluation_use(run["sid"], use.use_id, "failed")
        return {"error": f"Validation failed: {type(exc).__name__}: {exc}"}
    if prior_uses:
        result_warnings = evaluation_warnings(run["task"], y, metrics, scores)
        result_warnings.append(
            "This source dataset or exact evaluation rows were used before; treat results as validation/selection evidence, not an untouched final result."
        )
    else:
        result_warnings = evaluation_warnings(run["task"], y, metrics, scores)

    result = {
        "sid": run["sid"],
        "model_id": model_id,
        "rows_evaluated": len(df),
        "metrics": metrics,
        "selection_metric": selection_metric,
        "target": resolved_target,
        "warnings": result_warnings + list(run.get("integrity_warnings", [])),
        "evaluation_use": {"use_id": use.use_id, "purpose": purpose, "prior_uses": prior_uses},
    }
    if run["task"] == "regression":
        result["residuals"] = residual_summary(y, predictions)
        if result["residuals"]["abs_error_vs_prediction_spearman"] is not None and abs(
            result["residuals"]["abs_error_vs_prediction_spearman"]
        ) >= 0.5:
            result["warnings"].append(
                "Absolute error is strongly associated with prediction magnitude; inspect errors across the prediction range."
            )
    else:
        result["confusion_matrix"] = confusion_summary(y, predictions)
        result["calibration_bins"] = calibration_bins(y, scores)
        rule = frozen.get("operating_point") if frozen else latest_operating_point(run)
        if rule and scores is not None:
            column = np.asarray(estimator.classes_).tolist().index(rule["positive_label"])
            selected = select_positive(scores[:, column], rule["threshold"], rule["top_k"])
            result["operating_point"] = {
                "rule": rule,
                **operating_point_report((y == rule["positive_label"]).to_numpy(), selected),
            }

    save_artifact(
        run["sid"],
        "validation",
        file,
        model_id=model_id,
        metadata={
            "rows_evaluated": len(df),
            "metrics": metrics,
            "operating_point": result.get("operating_point"),
            "target": result["target"],
            "source_sha256": file_sha256(file),
            "evaluation_fingerprint": evaluation_fingerprint,
            "evaluation_use_id": use.use_id,
            "purpose": purpose,
            "warnings": result["warnings"],
        },
    )
    finalize_evaluation_use(run["sid"], use.use_id, "completed")
    return json_safe(result)
