from __future__ import annotations

import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from ..columns import labeled_rows
from ..common import Stop
from ..ml.metrics import classification_metrics, regression_metrics
from ..provenance import verify_run_artifact
from ..session import get_run, get_workflow_blockers


def find_run(model_id: str, sid: str | None = None) -> dict:
    run = get_run(model_id)
    if not run:
        raise Stop(f"Model '{model_id}' not found. Train a model first.")
    if sid and sid != run["sid"]:
        raise Stop(f"Model '{model_id}' does not belong to session '{sid}'.")
    return run


def stop_if_blocked(sid: str, action: str, **details) -> None:
    """Refuse `action` while the user still has a blocking decision to make."""
    blockers = get_workflow_blockers(sid)
    if blockers:
        raise Stop(
            f"{action} is blocked by unresolved domain decisions.",
            sid=sid, recommended_action="ask_user", blocked_decisions=blockers, **details,
        )


def load_run_model(model_id: str, sid: str | None = None) -> tuple[dict, Any]:
    """A run and its fitted model, once the saved file is proven to be the one that was trained."""
    run = find_run(model_id, sid)
    if not run.get("artifact_path"):
        raise Stop(f"Model '{model_id}' has no fitted artifact path.")
    integrity = verify_run_artifact(run)
    if "error" in integrity:
        raise Stop(integrity["error"])
    run["integrity_warnings"] = integrity["warnings"]
    try:
        return run, joblib.load(integrity["artifact_path"])
    except Exception as exc:
        raise Stop(f"Unable to load model artifact: {type(exc).__name__}: {exc}") from exc


def load_labeled_frame(file: str, run: dict, target: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    target = target or run.get("target_col")
    if not target:
        raise Stop("Target column is required because the run does not record one.")
    df, _ = labeled_rows(file, target, like=run.get("dataset_path"))
    features = list(run.get("feature_names") or [])
    missing = [name for name in features if name not in df.columns]
    if missing:
        raise Stop(f"Input CSV is missing required feature columns: {missing}")
    return df, df[features].copy(), df[target]


def match_positive_label(classes: list, requested):
    """Match a requested label to a model class; default to 1 only for 0/1 targets."""
    if requested is None:
        return 1 if len(classes) == 2 and set(classes) == {0, 1} else None
    matches = [label for label in classes if str(label) == str(requested)]
    if not matches and not isinstance(requested, bool):
        try:
            matches = [label for label in classes if float(label) == float(requested)]
        except (TypeError, ValueError):
            pass
    if not matches:
        raise ValueError(f"positive_label {requested!r} is not one of the model's classes: {classes}")
    return matches[0]


def trained_positive_label(run: dict):
    """The class the user named as positive when training, if any."""
    return ((run.get("training_policy") or {}).get("selection") or {}).get("positive_label")


def select_positive(probability: np.ndarray, threshold: float | None, top_k: int | None) -> np.ndarray:
    """Rows a rule calls positive. Equal scores at the top_k cutoff go to the earlier row."""
    if top_k is None:
        return probability >= threshold
    selected = np.zeros(len(probability), dtype=bool)
    selected[np.argsort(-probability, kind="stable")[:top_k]] = True
    return selected


def operating_point_report(actual: np.ndarray, selected: np.ndarray) -> dict:
    tp, fp = int((actual & selected).sum()), int((~actual & selected).sum())
    fn, tn = int((actual & ~selected).sum()), int((~actual & ~selected).sum())
    return {
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "selected_rows": tp + fp,
        "support": {"positive": tp + fn, "negative": fp + tn},
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        # Precision of picking the same number of rows at random.
        "baseline_precision": (tp + fn) / len(actual) if len(actual) else None,
    }


def predict_scores(estimator, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    predictions = np.asarray(estimator.predict(X))
    scores = None
    if hasattr(estimator, "predict_proba"):
        try:
            scores = np.asarray(estimator.predict_proba(X))
        except Exception:
            scores = None
    return predictions, scores


def inference_timing(predictor, X: pd.DataFrame, repeats: int = 5, max_rows: int = 100) -> dict:
    sample = X.iloc[:max_rows]
    if sample.empty:
        return {"rows_per_batch": 0, "repeats": 0, "median_ms_per_row": None}
    predictor(sample)
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        predictor(sample)
        durations.append(time.perf_counter() - started)
    median_seconds = float(np.median(durations))
    return {
        "rows_per_batch": len(sample),
        "repeats": repeats,
        "median_batch_seconds": median_seconds,
        "median_ms_per_row": median_seconds * 1000 / len(sample),
        "method": "warm local batch prediction; hardware and system load dependent",
    }


def evaluate_predictions(task: str, y_true, y_pred, y_score=None, class_labels=None, positive_label=None) -> dict:
    if task == "regression":
        return regression_metrics(y_true, y_pred)
    return classification_metrics(y_true, y_pred, y_score, class_labels, positive_label)


def confusion_summary(y_true, y_pred) -> dict:
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)])).tolist()
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "labels": [str(label) for label in labels],
        "matrix": matrix.astype(int).tolist(),
    }


def residual_summary(y_true, y_pred) -> dict:
    residuals = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    abs_residuals = np.abs(residuals)
    residual_median = float(np.median(residuals))
    residual_mad = float(np.median(np.abs(residuals - residual_median)))
    robust_scale = 1.4826 * residual_mad
    if robust_scale:
        outlier_fraction = float(np.mean(np.abs(residuals - residual_median) > 3 * robust_scale))
    else:
        outlier_fraction = float(np.mean(residuals != residual_median))
    abs_error_rank_correlation = None
    if len(residuals) > 1 and np.ptp(y_pred) > 0 and np.ptp(abs_residuals) > 0:
        correlation = pd.Series(abs_residuals).corr(pd.Series(y_pred), method="spearman")
        if pd.notna(correlation):
            abs_error_rank_correlation = float(correlation)
    return {
        "mean_residual": float(np.mean(residuals)),
        "median_residual": residual_median,
        "mean_abs_residual": float(np.mean(abs_residuals)),
        "median_abs_residual": float(np.median(abs_residuals)),
        "residual_mad": residual_mad,
        "p50_abs_residual": float(np.percentile(abs_residuals, 50)),
        "p90_abs_residual": float(np.percentile(abs_residuals, 90)),
        "p95_abs_residual": float(np.percentile(abs_residuals, 95)),
        "max_abs_residual": float(np.max(abs_residuals)),
        "robust_outlier_fraction": outlier_fraction,
        "abs_error_vs_prediction_spearman": abs_error_rank_correlation,
    }


def evaluation_warnings(task: str, y_true, metrics: dict, y_score=None) -> list[str]:
    y = np.asarray(y_true)
    warnings = []
    if task == "regression":
        if np.ptp(y.astype(float)) == 0:
            warnings.append("Target is constant in this evaluation data; R-squared is not informative.")
        elif metrics.get("r2", 0) < 0:
            warnings.append(
                "R-squared is negative; predictions perform worse than the evaluation-set target mean baseline."
            )
        return warnings

    counts = pd.Series(y).value_counts(dropna=True)
    if len(counts) < 2:
        warnings.append("Evaluation contains only one target class; class-separation metrics are unavailable.")
    elif int(counts.min()) < 5:
        warnings.append("At least one evaluation class has fewer than 5 rows; per-class metrics are unstable.")
    if len(counts) > 1 and float(counts.min() / counts.max()) < 0.1:
        warnings.append(
            "Target classes are highly imbalanced; accuracy can conceal minority-class errors. "
            "Inspect balanced accuracy, per-class recall, and PR-AUC."
        )
    if y_score is None:
        warnings.append("Probability-based calibration and Brier diagnostics are unavailable for this estimator.")
    return warnings


def calibration_bins(y_true, y_score, bins: int = 10) -> list[dict]:
    if y_score is None or getattr(y_score, "ndim", 1) != 2 or y_score.shape[1] != 2:
        return []
    y = np.asarray(y_true)
    labels = sorted(pd.Series(y).dropna().unique().tolist())
    if len(labels) != 2:
        return []
    positive = labels[1]
    proba = np.asarray(y_score[:, 1], dtype=float)
    actual = (y == positive).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for start, end in zip(edges[:-1], edges[1:]):
        mask = (proba >= start) & (proba < end if end < 1 else proba <= end)
        if not mask.any():
            continue
        rows.append({
            "bin_start": round(float(start), 4),
            "bin_end": round(float(end), 4),
            "count": int(mask.sum()),
            "avg_confidence": float(proba[mask].mean()),
            "positive_rate": float(actual[mask].mean()),
        })
    return rows
