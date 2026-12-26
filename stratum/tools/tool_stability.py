from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import (
    GroupKFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
)

from ..common import Stop, json_safe, tool
from ..data.splitter import file_sha256, frame_fingerprint
from ..session import save_artifact
from ..scoring import resolve_scorer
from .eval_common import load_labeled_frame, load_run_model, trained_positive_label
from .split_common import _load_saved_split, _ordered_time_values, walk_forward


def _scoring(task: str, metric: str | None, selection_metric: str | None = None) -> str:
    selected = metric or selection_metric or (
        "rmse" if task == "regression" else "f1_weighted"
    )
    return resolve_scorer(selected)[1]


@dataclass
class _Design:
    """How to repeat the run's own validation: the rows in order, the folds, and what to record about them."""

    method: str
    rows: pd.DataFrame
    folds: int
    make_cv: Callable[[int], object]  # seed -> splitter
    groups: np.ndarray | None = None
    ordered: bool = False  # One fixed schedule, so repeating it with another seed means nothing.
    details: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _planned_time_folds(run: dict, file: str, target: str, folds: int) -> _Design:
    plan = run["training_policy"]["validation_plan"]
    split_id = run["split_metadata"].get("split_id")
    if plan.get("strategy") != "time_series":
        raise Stop("Saved validation_plan has an unsupported strategy.")
    if not split_id:
        raise Stop("Temporal stability requires the saved split ID.")
    train_df, _, _ = _load_saved_split(file, target, run["sid"], split_id)
    time_col, gap = plan.get("time_column"), plan.get("gap_periods", 0)
    if not time_col or time_col not in train_df.columns:
        raise Stop("The saved temporal validation column is absent from the training split.")
    try:
        splitter, order = walk_forward(train_df, time_col, folds, gap)
    except (TypeError, ValueError) as exc:
        raise Stop(f"Unable to honor the saved temporal validation plan: {type(exc).__name__}: {exc}") from exc
    return _Design(
        "time_series_grouped_by_timestamp", train_df.iloc[order].reset_index(drop=True), folds,
        lambda seed: splitter, ordered=True,
        details={"time_col": time_col, "gap_periods": gap, "validation_plan": dict(plan)},
        notes=["Temporal stability uses only the saved training partition; the outer test partition is untouched."],
    )


def _group_folds(run: dict, df: pd.DataFrame, group_col: str | None, folds: int) -> _Design:
    if not group_col or group_col not in df:
        raise Stop("Group-aware stability requires the saved group column in the evaluation CSV.")
    if df[group_col].isna().any():
        raise Stop(f"Group column '{group_col}' contains null values.")
    count = int(df[group_col].nunique())
    if count < 2:
        raise Stop("Group-aware stability requires at least two distinct groups.")
    notes = []
    if folds > count:
        notes.append(f"Reduced folds from {folds} to {count} because only {count} groups are available.")
        folds = count
    if run["task"] == "classification":
        notes.append("Group folds are not stratified; inspect per-fold scores and class support.")
    return _Design(
        "repeated_group_kfold", df, folds,
        lambda seed: GroupKFold(n_splits=folds, shuffle=True, random_state=seed),
        groups=df[group_col].to_numpy(), details={"group_col": group_col}, notes=notes,
    )


def _time_folds(df: pd.DataFrame, time_col: str | None, gap: int, folds: int) -> _Design:
    if not time_col or time_col not in df:
        raise Stop("Time-aware stability requires the saved time column in the evaluation CSV.")
    try:
        order = _ordered_time_values(df[time_col], time_col).sort_values(kind="stable").index
    except (TypeError, ValueError) as exc:
        raise Stop(str(exc)) from exc
    return _Design(
        "time_series", df.loc[order].reset_index(drop=True), folds,
        lambda seed: TimeSeriesSplit(n_splits=folds, gap=gap), ordered=True,
        details={"time_col": time_col, "gap_rows": gap},
    )


def _shuffled_folds(run: dict, df: pd.DataFrame, target: str, folds: int) -> _Design:
    if run["task"] != "classification":
        return _Design(
            "repeated_kfold", df, folds, lambda seed: RepeatedKFold(n_splits=folds, n_repeats=1, random_state=seed)
        )
    counts, notes = df[target].value_counts(), []
    if len(counts) > 1 and folds <= len(df):
        smallest = int(counts.min())
        if smallest < 2:
            raise Stop("Each class needs at least 2 rows for stability analysis.")
        if folds > smallest:
            notes.append(f"Reduced folds from {folds} to {smallest} because of class support.")
            folds = smallest
    return _Design(
        "repeated_stratified_kfold", df, folds,
        lambda seed: RepeatedStratifiedKFold(n_splits=folds, n_repeats=1, random_state=seed), notes=notes,
    )


def _design(run: dict, file: str, df: pd.DataFrame, target: str, folds: int) -> _Design:
    split = run.get("split_metadata") or {}
    strategy, parameters = split.get("strategy", "stratified"), split.get("parameters") or {}
    if (run.get("training_policy") or {}).get("validation_plan") is not None:
        design = _planned_time_folds(run, file, target, folds)
    elif strategy == "predefined":
        raise Stop(
            "Repeated CV cannot preserve a predefined partition. Use stratum_validate on its designated test data."
        )
    elif strategy == "group":
        design = _group_folds(run, df, parameters.get("group_col"), folds)
    elif strategy == "temporal":
        design = _time_folds(df, parameters.get("time_col"), int(parameters.get("gap_rows", 0)), folds)
    elif strategy in {"random", "stratified"}:
        design = _shuffled_folds(run, df, target, folds)
    else:
        raise Stop(f"Unsupported saved split strategy '{strategy}'.")
    if design.folds > len(design.rows):
        raise Stop("folds cannot exceed the number of evaluation rows")
    gap = design.details.get("gap_rows") or design.details.get("gap_periods") or 0
    if design.ordered and design.folds > len(design.rows) - gap - 1:
        raise Stop("folds and temporal gap leave insufficient rows for ordered evaluation.")
    return design


@tool
def run_stability(
    model_id: str,
    file: str,
    target: str | None = None,
    sid: str | None = None,
    folds: int | None = None,
    metric: str | None = None,
    repeats: int = 5,
    seed: int = 42,
) -> dict:
    run, estimator = load_run_model(model_id, sid)
    df, _, _ = load_labeled_frame(file, run, target)
    target = target or run["target_col"]
    if not 1 <= repeats <= 20:
        raise Stop("repeats must be between 1 and 20")
    if not isinstance(seed, int):
        raise Stop("seed must be an integer")
    training = run.get("training_policy") or {}
    if folds is None:
        folds = int((training.get("validation_plan") or {}).get("n_splits", 5))
    if not isinstance(folds, int) or isinstance(folds, bool) or folds < 2:
        raise Stop("folds must be an integer of at least 2")

    design = _design(run, file, df, target, folds)
    df, folds = design.rows, design.folds
    warnings = list(run["integrity_warnings"])
    if design.ordered and repeats > 1:
        warnings.append("Temporal backtesting uses one ordered walk-forward schedule; repeats are not applicable.")
        repeats = 1
    warnings += design.notes

    saved_selection_metric = (training.get("selection") or {}).get("metric")
    try:
        scorer = _scoring(run["task"], metric, saved_selection_metric)
    except ValueError as exc:
        raise Stop(str(exc)) from exc
    features = list(run.get("feature_names") or [])
    split = run.get("split_metadata") or {}
    parameters = split.get("parameters") or {}
    fingerprint_columns = dict.fromkeys([
        *features, target, parameters.get("group_col"), parameters.get("time_col"), design.details.get("time_col"),
    ])
    fingerprint_columns.pop(None, None)
    protocol = {
        "method": design.method,
        "folds": folds,
        "repeats": repeats,
        "seed": seed,
        "metric": scorer,
        "metric_source": (
            "explicit_override" if metric else
            "training_selection" if saved_selection_metric else "task_default"
        ),
        "training_selection_metric": saved_selection_metric,
        "split_strategy": split.get("strategy", "stratified"),
        **dict.fromkeys(("time_col", "gap_rows", "gap_periods", "group_col")),
        "source_sha256": file_sha256(file),
        "data_fingerprint": frame_fingerprint(df[list(fingerprint_columns)]),
        **design.details,
    }

    scores_by_repeat = []
    try:
        for repeat in range(repeats):
            scores = cross_val_score(
                clone(estimator), df[features], df[target], cv=design.make_cv(seed + repeat), groups=design.groups,
                scoring=resolve_scorer(scorer, trained_positive_label(run))[3], n_jobs=None, error_score="raise",
            )
            signed = -scores if scorer.startswith("neg_") else scores
            scores_by_repeat.append([float(score) for score in signed])
    except Exception as exc:
        raise Stop(f"Stability analysis failed: {type(exc).__name__}: {exc}") from exc

    fold_scores = [score for repeat_scores in scores_by_repeat for score in repeat_scores]
    score_array = np.asarray(fold_scores, dtype=float)
    mean = float(np.mean(score_array))
    std = float(np.std(score_array, ddof=1)) if len(score_array) > 1 else 0.0
    relative_std = float(std / abs(mean)) if mean else None
    stability = "stable" if relative_std is not None and relative_std < .05 else (
        "moderate" if relative_std is not None and relative_std < .15 else "unstable"
    )
    result = {
        "sid": run["sid"],
        "model_id": model_id,
        "rows_evaluated": len(df),
        "folds": folds,
        "repeats": repeats,
        "metric": scorer.removeprefix("neg_"),
        "fold_scores": fold_scores,
        "repeat_scores": [float(np.mean(values)) for values in scores_by_repeat],
        "mean": mean,
        "std": std,
        "score_range_90pct": [float(value) for value in np.percentile(score_array, [5, 95])],
        "min": float(np.min(score_array)),
        "max": float(np.max(score_array)),
        "relative_std": relative_std,
        "stability": stability,
        "protocol": protocol,
        "warnings": warnings + [
            "Fold-score spread is descriptive; overlapping CV training sets are not independent confidence intervals."
        ],
    }
    save_artifact(
        run["sid"], "stability", file, model_id=model_id, metadata=result,
    )
    return json_safe(result)
