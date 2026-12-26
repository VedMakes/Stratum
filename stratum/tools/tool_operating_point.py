from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, StratifiedKFold, TimeSeriesSplit, train_test_split

from ..columns import load_labeled
from ..common import json_safe
from ..data.splitter import file_sha256, frame_fingerprint
from ..session import get_artifacts, get_candidate_freeze, save_artifact
from .eval_common import load_run_model, match_positive_label, operating_point_report, select_positive

METRICS = {"positive_f1", "balanced_accuracy"}
FOLDS = 5


def latest_operating_point(run: dict) -> dict | None:
    """The rule last chosen for this run, without its training-data report."""
    saved = [
        item for item in get_artifacts(run["sid"], kind="operating_point")
        if item["model_id"] == run["model_id"]
    ]
    return saved[-1]["metadata"]["rule"] if saved else None


def _training_rows(run: dict, file: str) -> tuple[pd.DataFrame | None, dict | None]:
    from .tool_train import _load_saved_split

    split = run.get("split_metadata") or {}
    target = run["target_col"]
    if split.get("split_id"):
        train_df, _, _, error = _load_saved_split(file, target, run["sid"], split["split_id"])
        return train_df, error
    if not split.get("train_row_fingerprint"):
        return None, {"error": "This run does not record its training rows; retrain it first."}
    df, _, error = load_labeled(file, target)
    if error:
        return None, error
    # Repeat stratum_train's implicit holdout, then prove it gives the same rows.
    parameters = split["parameters"]
    X_train, _, y_train, _ = train_test_split(
        df.drop(columns=[target]), df[target], test_size=parameters["test_size"],
        random_state=parameters["seed"], stratify=df[target] if parameters["stratify"] else None,
    )
    train_df = pd.concat([X_train, y_train], axis=1)
    if frame_fingerprint(train_df) != split["train_row_fingerprint"]:
        return None, {"error": "The file no longer gives this run's training rows; pass the CSV it was trained on."}
    return train_df, None


def _folds(run: dict, train_df: pd.DataFrame) -> tuple[pd.DataFrame, list, str]:
    """Split training rows the way the run's own design allows."""
    from .tool_train import _TimestampGroupedTimeSeriesSplit, _ordered_time_values

    split = run.get("split_metadata") or {}
    parameters = split.get("parameters") or {}
    plan = (run.get("training_policy") or {}).get("validation_plan")
    if plan:
        times = _ordered_time_values(train_df[plan["time_column"]], plan["time_column"])
        order = np.argsort(times.to_numpy(), kind="stable")
        train_df = train_df.iloc[order].reset_index(drop=True)
        cv = _TimestampGroupedTimeSeriesSplit(
            times.iloc[order], n_splits=plan["n_splits"], gap_periods=plan.get("gap_periods", 0),
        )
        return train_df, list(cv.split(train_df)), "time_series_grouped_by_timestamp"
    if split.get("strategy") == "group":
        groups = train_df[parameters["group_col"]]
        cv = GroupKFold(n_splits=min(FOLDS, int(groups.nunique())))
        return train_df, list(cv.split(train_df, groups=groups)), "group_kfold"
    if split.get("strategy") == "temporal":
        # Saved temporal partitions are already in time order.
        cv = TimeSeriesSplit(n_splits=FOLDS, gap=int(parameters.get("gap_rows", 0)))
        return train_df, list(cv.split(train_df)), "time_series"
    y = train_df[run["target_col"]]
    cv = StratifiedKFold(n_splits=min(FOLDS, int(y.value_counts().min())), shuffle=True, random_state=42)
    return train_df, list(cv.split(train_df, y)), "stratified_kfold"


def _best_threshold(actual, probability, metric: str, min_precision: float | None) -> float | None:
    order = np.argsort(-probability, kind="stable")
    ranked, hits = probability[order], np.cumsum(actual[order])
    # Rows with equal probability cannot be separated, so cut only after the last of each tie.
    ends = np.append(np.flatnonzero(np.diff(ranked)), len(ranked) - 1)
    tp, selected = hits[ends], ends + 1
    positives, negatives = actual.sum(), len(actual) - actual.sum()
    precision, recall = tp / selected, tp / positives
    if min_precision is not None:
        allowed = precision >= min_precision
        if not allowed.any():
            return None
        # Most recall first, then the fewest rows to act on.
        best = np.lexsort((selected, -np.where(allowed, recall, -1)))[0]
    elif metric == "positive_f1":
        best = np.argmax(2 * tp / (selected + positives))
    else:
        best = np.argmax((recall + 1 - (selected - tp) / negatives) / 2)
    return float(ranked[ends[best]])


def run_operating_point(
    model_id: str, file: str, positive_label=None, metric: str | None = None,
    min_precision: float | None = None, top_k: int | None = None, sid: str | None = None,
) -> dict:
    if sum(value is not None for value in (metric, min_precision, top_k)) > 1:
        return {"error": "Choose one of metric, min_precision or top_k."}
    if metric is not None and metric not in METRICS:
        return {"error": f"metric must be one of: {', '.join(sorted(METRICS))}"}
    if min_precision is not None and (
        isinstance(min_precision, bool) or not isinstance(min_precision, (int, float))
        or not 0 < min_precision <= 1
    ):
        return {"error": "min_precision must be a number above 0 and up to 1."}
    if top_k is not None and (type(top_k) is not int or top_k < 1):
        return {"error": "top_k must be a positive integer."}
    run, estimator, error = load_run_model(model_id, sid)
    if error:
        return error
    classes = np.asarray(getattr(estimator, "classes_", [])).tolist()
    if run["task"] != "classification" or len(classes) != 2 or not hasattr(estimator, "predict_proba"):
        return {"error": "An operating point needs a binary classifier with class probabilities."}
    try:
        positive = match_positive_label(classes, positive_label)
    except ValueError as exc:
        return {"error": str(exc)}
    if positive is None:
        return {"error": f"Pass positive_label: the class to catch, one of {classes}."}
    if get_candidate_freeze(model_id):
        return {"error": "This candidate is frozen, so its operating point can no longer change."}

    train_df, error = _training_rows(run, file)
    if error:
        return error
    features = list(run["feature_names"])
    try:
        train_df, folds, method = _folds(run, train_df)
        X, y = train_df[features], train_df[run["target_col"]]
        rows, scores = [], []
        for fit_rows, score_rows in folds:
            if y.iloc[fit_rows].nunique() < 2:
                return {"error": "A training fold contains only one class; there is too little data to choose a rule."}
            model = clone(estimator).fit(X.iloc[fit_rows], y.iloc[fit_rows])
            column = np.asarray(model.classes_).tolist().index(positive)
            rows.append(score_rows)
            scores.append(np.asarray(model.predict_proba(X.iloc[score_rows]), dtype=float)[:, column])
    except Exception as exc:
        return {"error": f"Out-of-fold scoring failed: {type(exc).__name__}: {exc}"}
    probability = np.concatenate(scores)
    actual = (y.iloc[np.concatenate(rows)] == positive).to_numpy()
    if actual.all() or not actual.any():
        return {"error": "The out-of-fold rows contain only one class; no rule can be chosen."}

    threshold = None
    if top_k is None:
        threshold = _best_threshold(actual, probability, metric or "positive_f1", min_precision)
        if threshold is None:
            return {"error": f"No threshold reaches precision {min_precision} on the out-of-fold training rows."}
    elif top_k >= len(actual):
        return {"error": f"top_k must be below the {len(actual)} out-of-fold rows it is checked on."}
    selected = select_positive(probability, threshold, top_k)
    report = operating_point_report(actual, selected)
    warnings = list(run.get("integrity_warnings", [])) + [
        "The rule was chosen and measured on the same out-of-fold rows, so these figures are optimistic. "
        "Confirm them with stratum_validate on other data."
    ]
    if report["selected_rows"] < 30 or report["support"]["positive"] < 30:
        warnings.append("Fewer than 30 selected or positive rows; the chosen rule is unstable.")
    if top_k is not None:
        warnings.append(
            f"top_k applies to each scored file. Precision here is for {top_k} of {len(actual)} rows "
            "and changes with file size."
        )
    rule = {"positive_label": positive, "threshold": threshold, "top_k": top_k}
    result = json_safe({
        "sid": run["sid"], "model_id": model_id, "rule": rule,
        "objective": (
            {"top_k": top_k} if top_k is not None else
            {"min_precision": min_precision, "maximize": "recall"} if min_precision is not None else
            {"maximize": metric or "positive_f1"}
        ),
        "out_of_fold": report,
        "default_rule": operating_point_report(actual, probability >= .5),
        "protocol": {"method": method, "folds": len(folds), "rows": "training partition only"},
        "warnings": warnings,
    })
    save_artifact(run["sid"], "operating_point", file, model_id=model_id, metadata={
        **result, "source_sha256": file_sha256(file),
    })
    return result
