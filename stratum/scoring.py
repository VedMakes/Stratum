"""Shared name resolution for persisted and post-training scoring."""

from __future__ import annotations

import math
import warnings
from inspect import signature

from sklearn.exceptions import UndefinedMetricWarning
from sklearn.metrics import get_scorer, make_scorer


_ALIASES = {
    "f1": ("f1_weighted", "f1_weighted"),
    "mse": ("mse", "neg_mean_squared_error"),
    "mae": ("mae", "neg_mean_absolute_error"),
    "rmse": ("rmse", "neg_root_mean_squared_error"),
}


def normalize_direction(value) -> str:
    key = str(getattr(value, "name", value)).strip().lower()
    aliases = {
        "maximize": "maximize", "max": "maximize", "higher": "maximize",
        "higher_is_better": "maximize", "2": "maximize",
        "minimize": "minimize", "min": "minimize", "lower": "minimize",
        "lower_is_better": "minimize", "1": "minimize",
    }
    if key not in aliases:
        raise ValueError(f"Invalid metric direction: {value!r}")
    return aliases[key]


def validated_metric_result(metric, value, direction):
    try:
        direction = normalize_direction(direction)
    except ValueError:
        return metric, None, "invalid"
    try:
        numeric = float(value) if not isinstance(value, bool) else float("nan")
    except (TypeError, ValueError):
        return metric, None, direction
    if not math.isfinite(numeric):
        return metric, None, direction
    return metric, numeric, direction


def resolve_scorer(metric: str, positive_label=None):
    """`positive_label` binds metrics about one class, such as precision; the others ignore it."""
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("metric must be a non-empty scorer name.")
    requested = metric.strip().lower()
    metric_name, scorer_name = _ALIASES.get(requested, (requested, requested))
    try:
        scorer = get_scorer(scorer_name)
    except ValueError as exc:
        raise ValueError(f"Unknown metric/scorer '{metric}'.") from exc
    options = scorer._kwargs
    if (positive_label is not None and "pos_label" in signature(scorer._score_func).parameters
            and options.get("average", "binary") == "binary"):
        scorer = make_scorer(
            scorer._score_func, response_method=scorer._response_method,
            greater_is_better=scorer._sign > 0, **{**options, "pos_label": positive_label},
        )
    direction = "maximize" if scorer._sign > 0 else "minimize"
    return metric_name, scorer_name, direction, scorer


def metric_key(metric: str | None) -> str | None:
    """The name a metric is saved under in a run's metrics."""
    return _ALIASES.get(metric, (metric,))[0]


def primary_metric(run: dict) -> tuple[str | None, float | None, str]:
    """The metric a run is judged by, its value (None if unusable) and its direction."""
    metrics = run.get("metrics") or {}
    recorded_direction = run.get("metric_direction") or "maximize"
    if not metrics:
        return validated_metric_result(None, None, recorded_direction)
    selection = (run.get("training_policy") or {}).get("selection") or {}
    selected = metric_key(selection.get("metric"))
    if selected:
        fallback = recorded_direction if selected in metrics else "maximize"
        return validated_metric_result(
            selected, metrics.get(selected), selection.get("direction") or fallback
        )
    # Runs saved before the selection was recorded.
    usual = ("rmse", "mae", "mse", "r2") if run.get("task") == "regression" else (
        "f1_weighted", "f1", "roc_auc", "accuracy"
    )
    name = next((item for item in usual if item in metrics), None)
    if name:
        return validated_metric_result(name, metrics[name], resolve_scorer(name)[2])
    name = next(iter(metrics))
    return validated_metric_result(name, metrics[name], recorded_direction)


def score_estimator(estimator, X, y, metric: str, positive_label=None) -> tuple[str, float, str]:
    metric_name, _, direction, scorer = resolve_scorer(metric, positive_label)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UndefinedMetricWarning)  # A class never predicted scores 0.
        signed_value = float(scorer(estimator, X, y))
    value = -signed_value if direction == "minimize" else signed_value
    return metric_name, value, direction
