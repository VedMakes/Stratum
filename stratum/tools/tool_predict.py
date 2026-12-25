from __future__ import annotations

import os
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..common import json_safe, load_csv
from ..data.contracts import compare_to_contract
from ..provenance import verify_run_artifact
from ..session import get_artifacts_by_kind, get_run, get_workflow_blockers, save_artifact
from .eval_common import match_positive_label, select_positive
from .tool_operating_point import latest_operating_point
from .tool_schema_check import latest_contract


def _confidence(estimator, X: pd.DataFrame, predictions: np.ndarray) -> list[float | None]:
    if not hasattr(estimator, "predict_proba"):
        return [None] * len(predictions)
    probabilities = np.asarray(estimator.predict_proba(X))
    if probabilities.ndim != 2 or probabilities.shape[0] != len(predictions):
        return [None] * len(predictions)
    return [float(value) for value in probabilities.max(axis=1)]


def _is_own_predictions_file(path: Path) -> bool:
    return any(
        Path(item["path"]).expanduser().resolve() == path.resolve()
        for item in get_artifacts_by_kind("predictions_csv")
    )


def run_predict(
    model_id: str, file: str, output_path: str | None = None, sid: str | None = None,
    positive_label=None, threshold: float | None = None,
    output_columns: list[str] | None = None, overwrite: bool = False,
    max_rows: int | None = None, top_k: int | None = None,
) -> dict:
    run = get_run(model_id)
    if not run:
        return {"error": f"Model '{model_id}' not found. Run stratum_train first."}
    if sid and sid != run["sid"]:
        return {"error": f"Model '{model_id}' does not belong to session '{sid}'."}
    blockers = get_workflow_blockers(run["sid"])
    if blockers:
        return {
            "error": "Prediction is blocked by unresolved domain decisions.",
            "sid": run["sid"],
            "recommended_action": "ask_user",
            "blocked_decisions": blockers,
        }
    if not run.get("artifact_path"):
        return {"error": f"Model '{model_id}' has no fitted artifact path."}
    integrity = verify_run_artifact(run)
    if "error" in integrity:
        return integrity

    if max_rows is None:
        max_rows = 10 if output_path else 100
    if type(max_rows) is not int or not 0 <= max_rows <= 1000:
        return {"error": "max_rows must be an integer from 0 to 1000."}
    if threshold is not None and (
        isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1
    ):
        return {"error": "threshold must be a number from 0 to 1."}
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        return {"error": "top_k must be a positive integer."}
    if threshold is not None and top_k is not None:
        return {"error": "Choose either threshold or top_k."}
    if (output_columns is not None or overwrite) and not output_path:
        return {"error": "output_columns and overwrite need an output_path."}
    saved_path = Path(output_path).expanduser() if output_path else None
    if saved_path and saved_path.exists():
        if not overwrite:
            return {"error": f"Refusing to overwrite existing file: {saved_path}"}
        if saved_path.resolve() == Path(file).expanduser().resolve() or not _is_own_predictions_file(saved_path):
            return {"error": f"overwrite only replaces predictions files Stratum wrote: {saved_path}"}

    df, error = load_csv(file)
    if error:
        return error
    features = list(run.get("feature_names") or [])
    if not features:
        return {"error": f"Model '{model_id}' does not record feature names."}
    missing = [name for name in features if name not in df.columns]
    if missing:
        return {"error": f"Input CSV is missing required feature columns: {missing}"}
    unknown = [name for name in output_columns or [] if name not in df.columns]
    if unknown:
        return {"error": f"output_columns not found in the input CSV: {unknown}"}
    contract = latest_contract(run["sid"], model_id)
    schema_warnings = [
        issue["message"] for issue in compare_to_contract(contract, df)["warnings"]
        if issue["column"] in features
    ] if contract else []

    try:
        estimator = joblib.load(integrity["artifact_path"])
        X = df[features].copy()
        predictions = np.asarray(estimator.predict(X))
        confidence = _confidence(estimator, X, predictions)
        classes = np.asarray(getattr(estimator, "classes_", [])).tolist()
        probabilities = (
            np.asarray(estimator.predict_proba(X), dtype=float)
            if classes and hasattr(estimator, "predict_proba") else None
        )
    except Exception as exc:
        return {"error": f"Prediction failed: {type(exc).__name__}: {exc}"}

    if run["task"] != "classification" and (
        positive_label is not None or threshold is not None or top_k is not None
    ):
        return {"error": "positive_label, threshold and top_k apply only to classification models."}
    try:
        positive = match_positive_label(classes, positive_label)
    except ValueError as exc:
        return {"error": str(exc)}
    positive_probability = None
    if positive is not None and probabilities is not None and probabilities.shape == (len(df), len(classes)):
        positive_probability = probabilities[:, classes.index(positive)]
    if threshold is not None or top_k is not None:
        if len(classes) != 2 or positive_probability is None:
            return {"error": (
                "threshold and top_k need a binary model with class probabilities and a positive_label. "
                f"Model classes: {classes}"
            )}
        negative = next(label for label in classes if label != positive)
        is_positive = select_positive(positive_probability, threshold, top_k)
        predictions = np.asarray([positive if flag else negative for flag in is_positive])
        # Confidence describes the returned label, which the rule may have changed.
        confidence = np.where(is_positive, positive_probability, 1 - positive_probability).tolist()

    warnings = integrity["warnings"] + schema_warnings
    saved_rule = latest_operating_point(run) if run["task"] == "classification" else None
    if saved_rule and saved_rule != {"positive_label": positive, "threshold": threshold, "top_k": top_k}:
        warnings.append(f"These predictions do not use the operating point saved for this model: {saved_rule}")

    rows = [
        {
            "row_index": int(index),
            "prediction": prediction,
            "confidence": confidence[index],
            **({"positive_probability": float(positive_probability[index])}
               if positive_probability is not None else {}),
        }
        for index, prediction in enumerate(predictions[:max_rows].tolist())
    ]
    distribution = {
        str(key): int(value)
        for key, value in pd.Series(predictions).value_counts(dropna=False).items()
    }

    if saved_path:
        saved_path.parent.mkdir(parents=True, exist_ok=True)
        output = df.copy() if output_columns is None else df[list(output_columns)].copy()
        output["prediction"] = predictions
        if any(value is not None for value in confidence):
            output["confidence"] = confidence
        if positive_probability is not None:
            output["positive_probability"] = positive_probability
        staged = saved_path.with_name(f".{saved_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            output.to_csv(staged, index=False)
            os.replace(staged, saved_path)
        finally:
            staged.unlink(missing_ok=True)
        save_artifact(run["sid"], "predictions_csv", str(saved_path), model_id=model_id, metadata={
            "positive_label": positive, "threshold": threshold, "top_k": top_k,
        })

    return json_safe({
        "sid": run["sid"],
        "model_id": model_id,
        "rows_scored": len(df),
        "predictions": rows,
        "predictions_truncated": len(rows) < len(df),
        "classes": classes or None,
        "positive_label": positive,
        "threshold": threshold,
        "top_k": top_k,
        "class_distribution": distribution if run["task"] == "classification" else None,
        "high_confidence_positives": (
            int((positive_probability >= .8).sum()) if positive_probability is not None else None
        ),
        "warnings": warnings,
        "output_path": str(saved_path) if saved_path else None,
    })
