from __future__ import annotations

import os
import uuid
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import GroupKFold, TimeSeriesSplit
from sklearn.tree import DecisionTreeClassifier, export_text

from ..columns import labeled_rows
from ..common import Stop, stratum_home, tool
from ..core import core_policy, core_train
from ..scoring import metric_key, normalize_direction, resolve_scorer, score_estimator
from ..data.contracts import build_data_contract
from ..data.splitter import file_sha256, frame_fingerprint, rowset_fingerprint
from ..integrations.mlflow_tracking import MLflowTrackingProvider
from ..assurance_runtime import assessment_runtime_mismatches
from .eval_common import (
    stop_if_blocked,
    calibration_bins,
    evaluation_warnings,
    evaluate_predictions,
    match_positive_label,
    inference_timing,
    residual_summary,
)
from .split_common import _load_saved_split, repeatable_split, walk_forward

from ..session import (
    current_spec, retire_old_policy,
    ensure_session,
    finalize_evaluation_use,
    get_artifacts,
    get_assurance_records,
    get_decisions,
    get_flags,
    get_experiment_specs,
    get_session_by_file,
    invalidate_assessments,
    save_evaluation_use,
    save_run,
)
from .tool_audit import run_audit, saved_audits
from ..plain import training_summary
from ..provenance import artifact_record, build_run_provenance, compact_provenance
from ..assurance import ASSURANCE_POLICY_VERSION, EvaluationUse

MAX_TUNING_TRIALS = 500
MAX_TUNING_TIMEOUT_SECONDS = 3600
SEVERE_IMBALANCE_RATIO = .1


def _error_summary(result, X_test: pd.DataFrame, y_test: pd.Series, task: str) -> str:
    predictions = np.asarray(result.predict(X_test))
    actual = np.asarray(y_test)
    if task == "classification":
        error = predictions != actual
    else:
        residual = np.abs(predictions.astype(float) - actual.astype(float))
        error = residual >= np.quantile(residual, .75)
    if not error.any():
        return "No concentrated holdout error pattern was detected."
    usable = X_test.drop(columns=[
        col for col in X_test.select_dtypes(exclude=np.number).columns
        if X_test[col].nunique(dropna=True) > 50
    ])
    encoded = pd.get_dummies(usable, drop_first=True).astype(float)
    if encoded.shape[1] == 0:
        return "Errors exist, but no usable feature split was available."
    tree = DecisionTreeClassifier(max_depth=3, random_state=42)
    tree.fit(encoded, error.astype(int))
    text = export_text(tree, feature_names=list(encoded.columns), max_depth=3, show_weights=True)
    return "Shallow error-segment tree (1 means high error):\n" + text


def _join_check_lineage(sid: str, dataset_sha256: str) -> list[dict]:
    checks = []
    for artifact in get_artifacts(sid, kind="join_check"):
        metadata = artifact.get("metadata") or {}
        binding = metadata.get("output_binding") or {}
        if binding.get("output_sha256") != dataset_sha256:
            continue

        source_states = []
        for side in ("left", "right"):
            path = metadata.get(f"{side}_file")
            expected_sha256 = metadata.get(f"{side}_sha256")
            if not path or not expected_sha256:
                state = "not_recorded"
            else:
                try:
                    state = "unchanged" if file_sha256(path) == expected_sha256 else "changed"
                except OSError:
                    state = "unavailable"
            source_states.append({"side": side, "path": path, "state": state})

        checks.append({
            "artifact_id": artifact["artifact_id"],
            "output_binding": binding,
            "verdict": metadata.get("verdict"),
            "issues": metadata.get("issues", []),
            "source_states": source_states,
        })
    return checks


def _repository_lineage(sid: str, dataset_sha256: str) -> list[dict]:
    snapshots = []
    for artifact in get_artifacts(sid, kind="repository_lineage"):
        metadata = artifact.get("metadata") or {}
        if metadata.get("dataset_sha256") != dataset_sha256:
            continue
        snapshots.append({
            "artifact_id": artifact["artifact_id"],
            "captured_at": artifact["created_at"],
            "git": metadata.get("git", {}),
            "dvc": metadata.get("dvc", {}),
        })
    return snapshots


def _baseline_evaluation(
    task: str,
    y_train,
    y_test,
    model_metrics: dict,
    selection_metric: str | None = None,
    selection_direction: str | None = None,
    positive_label=None,
) -> dict:
    dummy = DummyClassifier(strategy="prior") if task == "classification" else DummyRegressor(strategy="mean")
    dummy.fit(np.zeros((len(y_train), 1)), np.asarray(y_train))
    baseline_predictions = dummy.predict(np.zeros((len(y_test), 1)))
    baseline_scores = dummy.predict_proba(np.zeros((len(y_test), 1))) if task == "classification" else None
    baseline_metrics = evaluate_predictions(
        task, y_test, baseline_predictions, baseline_scores,
        class_labels=getattr(dummy, "classes_", None), positive_label=positive_label,
    )
    selected_metric = selection_metric or (
        "f1_weighted" if task == "classification" else "rmse"
    )
    metric = metric_key(selected_metric)
    direction = selection_direction or resolve_scorer(selected_metric)[2]
    if metric not in baseline_metrics:
        baseline_metrics[metric] = score_estimator(
            dummy, np.zeros((len(y_test), 1)), np.asarray(y_test), selected_metric, positive_label
        )[1]
    if metric not in model_metrics or metric not in baseline_metrics:
        comparison = {
            "metric": metric,
            "selection_metric": selected_metric,
            "direction": direction,
            "status": "not_assessed",
            "reason": "The selected metric is unavailable for the model or baseline on this evaluation set.",
        }
        comparison_warning = (
            f"Selected metric '{metric}' is unavailable for the model or baseline; "
            "the baseline comparison is not assessed."
        )
    else:
        model_score = float(model_metrics[metric])
        baseline_score = float(baseline_metrics[metric])
        raw_delta = model_score - baseline_score
        improvement = raw_delta if direction == "maximize" else -raw_delta
        comparison = {
            "metric": metric,
            "selection_metric": selected_metric,
            "direction": direction,
            "model_score": model_score,
            "baseline_score": baseline_score,
            "improvement": improvement,
            "model_beats_baseline": improvement > 0,
        }
        comparison_warning = None

    warnings = []
    if comparison_warning:
        warnings.append(comparison_warning)
    if len(y_test) < 30:
        warnings.append(
            f"Holdout has only {len(y_test)} rows; evaluation metrics may have high uncertainty."
        )
    if task == "classification":
        counts = pd.Series(y_test).value_counts()
        if len(counts) < 2:
            warnings.append("Holdout contains only one target class; class-separation metrics are unavailable.")
        elif int(counts.min()) < 5:
            warnings.append("At least one holdout class has fewer than 5 rows; per-class metrics are unstable.")
        train_classes = set(pd.Series(y_train).dropna().unique())
        test_classes = set(pd.Series(y_test).dropna().unique())
        if train_classes - test_classes:
            warnings.append("Holdout is missing target class(es) present in training.")
        if test_classes - train_classes:
            warnings.append("Holdout contains target class(es) absent from training; they cannot be learned.")
        train_counts = pd.Series(y_train).value_counts()
        if len(train_counts) > 1 and float(train_counts.min() / train_counts.max()) < SEVERE_IMBALANCE_RATIO:
            warnings.append("Training classes are highly imbalanced; inspect per-class recall and PR-AUC.")

    return {
        "baseline": {
            "name": "prior_dummy" if task == "classification" else "mean_dummy",
            "metrics": baseline_metrics,
        },
        "comparison": comparison,
        "warnings": warnings,
    }


def _check_arguments(audit_mode, exclude_features, n_trials, timeout, search_space, search_space_mode, params) -> None:
    if audit_mode not in {"required", "exploratory"}:
        raise Stop("audit_mode must be required or exploratory.")
    if exclude_features is not None and (
        not isinstance(exclude_features, list)
        or any(not isinstance(item, str) for item in exclude_features)
    ):
        raise Stop("exclude_features must be a list of column names.")
    if n_trials is not None and (
        type(n_trials) is not int or not 1 <= n_trials <= MAX_TUNING_TRIALS
    ):
        raise Stop(f"n_trials must be an integer from 1 to {MAX_TUNING_TRIALS}.")
    if timeout is not None and (
        type(timeout) is not int or not 1 <= timeout <= MAX_TUNING_TIMEOUT_SECONDS
    ):
        raise Stop(f"timeout must be an integer from 1 to {MAX_TUNING_TIMEOUT_SECONDS} seconds.")
    if search_space is not None and not isinstance(search_space, dict):
        raise Stop("search_space must be a JSON object keyed by model parameter name.")
    if search_space_mode not in {"replace", "extend"}:
        raise Stop("search_space_mode must be 'replace' or 'extend'.")
    if params is not None and not isinstance(params, dict):
        raise Stop("params must be a JSON object of model parameter values.")
    if not _is_tuned(params, search_space) and (n_trials is not None or timeout is not None):
        raise Stop("n_trials and timeout need tuning; add search_space or drop params.")


def _is_tuned(params: dict | None, search_space: dict | None) -> bool:
    # Fixed parameters alone mean a plain refit; with a search space they are held constant.
    return params is None or search_space is not None


def _approved_experiment(sid: str, file: str, split_id: str | None, experiment_id: str | None):
    """The experiment specification and assessment that allow this run, or (None, None) without one."""
    experiment_specs = get_experiment_specs(sid)
    current_fingerprint = file_sha256(file) if experiment_specs else None
    invalidated_assessments = []
    if experiment_specs and any(
        item["dataset_fingerprint"] != current_fingerprint for item in experiment_specs
    ):
        invalidated_assessments = invalidate_assessments(
            sid, trigger="source_fingerprint_changed",
            reason="The source file no longer matches the fingerprint bound to an experiment specification.",
            changed_data_fingerprint=current_fingerprint,
        )
    if experiment_specs:
        invalidated_assessments.extend(retire_old_policy(sid, ASSURANCE_POLICY_VERSION))
    invalidated_ids = [item["assessment_id"] for item in invalidated_assessments]
    stop_if_blocked(sid, "Training", invalidated_assessments=invalidated_ids)
    if not experiment_specs:
        return None, None
    latest_spec = current_spec(sid, experiment_id)
    records = get_assurance_records(sid)
    assessments = [
        item for item in records["assessments"]
        if item["experiment_id"] == latest_spec["experiment_id"]
        and item["spec_version"] == latest_spec["version"]
    ]
    current_assessment = assessments[-1] if assessments else None
    if current_fingerprint != latest_spec["dataset_fingerprint"]:
        raise Stop(
            "Training is blocked because the dataset differs from the active assurance specification.",
            sid=sid,
            recommended_action="reassess_dataset",
            invalidated_assessments=invalidated_ids,
        )
    if current_assessment and current_assessment.get("status") == "ready_for_training":
        provider_mismatches = assessment_runtime_mismatches(
            records.get("provider_executions", []), current_assessment["assessment_id"]
        )
        if provider_mismatches:
            invalidated = invalidate_assessments(
                sid,
                trigger="assessment_runtime_changed",
                reason=(
                    "The assessment runtime differs from the environment recorded during assessment; "
                    "rerun the assessment."
                ),
                experiment_id=latest_spec["experiment_id"],
                split_id=current_assessment.get("split_id"),
            )
            raise Stop(
                "Training is blocked because the assessment runtime changed.",
                sid=sid,
                assessment_status="stale",
                recommended_action="rerun_assurance_assessment",
                assessment_runtime_changes=provider_mismatches,
                invalidated_assessments=[item["assessment_id"] for item in invalidated],
            )
    if (
        current_assessment is None
        or current_assessment["status"] != "ready_for_training"
        or not current_assessment.get("split_id")
        or split_id != current_assessment["split_id"]
    ):
        raise Stop(
            "Training is blocked until a ready_for_training assurance assessment approves the exact split_id.",
            sid=sid,
            assessment_status=current_assessment["status"] if current_assessment else "not_assessed",
            required_split_id=current_assessment.get("split_id") if current_assessment else None,
            recommended_action="complete_assurance_assessment",
            invalidated_assessments=invalidated_ids,
        )
    return latest_spec, current_assessment


def _check_matches_spec(spec: dict, target: str, task: str, metric: str | None, metric_direction: str | None) -> None:
    try:
        direction = normalize_direction(metric_direction) if metric_direction is not None else None
    except ValueError:
        direction = "invalid"
    for label, requested, key, reply_key in (
        ("target", target, "target_column", "expected_target"),
        ("task", None if task == "auto" else task, "task", "expected_task"),
        ("metric", metric, "primary_metric", "expected_metric"),
        ("metric direction", direction, "metric_direction", "expected_metric_direction"),
    ):
        if requested is not None and requested != spec[key]:
            raise Stop(
                f"Requested {label} conflicts with the active assurance specification.",
                **{reply_key: spec[key]},
            )


def _default_split(df: pd.DataFrame, target: str, task: str, file: str):
    """An 80/20 split for runs that did not choose one, in the same form as a saved split."""
    counts = df[target].value_counts()
    stratified = task == "classification" and len(counts) > 1 and counts.min() >= 2
    parameters = {"test_size": 0.2, "seed": 42, "stratify": bool(stratified)}
    train_df, test_df = repeatable_split(df, target, parameters)
    return train_df, test_df, {
        "split_id": None,
        "strategy": "stratified" if stratified else "random",
        "parameters": parameters,
        "source_path": str(Path(file).expanduser().resolve()),
        "source_sha256": file_sha256(file),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_row_fingerprint": frame_fingerprint(train_df),
        "test_row_fingerprint": frame_fingerprint(test_df),
        "excluded_feature": None,
    }


def _select_features(columns: list[str], spec: dict | None, exclude_features: list[str] | None, sid: str) -> list[str]:
    if spec:
        columns = [
            name for name in columns
            if (spec["feature_availability"].get(name) or {}).get("state") == "confirmed"
        ]
        if not columns:
            raise Stop("Assurance specification has no confirmed model features.", sid=sid)
    missing_exclusions = sorted(set(exclude_features or []) - set(columns))
    if missing_exclusions:
        raise Stop(f"Excluded features are not in the selected feature set: {missing_exclusions}")
    columns = [name for name in columns if name not in (exclude_features or [])]
    if not columns:
        raise Stop("No model features remain after exclusions.")
    return columns


def _audit_features(
    sid: str, file: str, target: str, feature_columns: list[str], active_spec: dict | None, audit_mode: str
) -> list[dict]:
    """The audits behind this run; stops on a serious flag nobody has reviewed."""
    audit_artifacts = saved_audits(sid, file, target)
    if not active_spec and audit_mode == "required" and not audit_artifacts:
        audit_result = run_audit(file, target, sid=sid)
        if "error" in audit_result:
            raise Stop(f"Pre-training audit failed: {audit_result['error']}", sid=sid)
        audit_artifacts = [
            artifact for artifact in get_artifacts(sid, kind="audit")
            if artifact["artifact_id"] == audit_result["audit_artifact_id"]
        ]
    flagged = [
        flag for flag in get_flags(sid)
        if flag["flag_type"] in {"leakage", "id_col"}
        and flag["column_name"] in feature_columns
        and float(flag["confidence"]) >= .85
        and flag["status"] != "rejected"
    ]
    if flagged:
        raise Stop(
            "Training is blocked by high-confidence audit flags on selected features.",
            sid=sid,
            blocked_flags=flagged,
            recommended_action="review_flags_or_exclude_features",
        )
    return audit_artifacts


def _check_classes(y_train: pd.Series, metric: str | None, sid: str, positive_label=None) -> None:
    if y_train.nunique(dropna=True) < 2:
        raise Stop("Training split must contain at least two target classes.")
    if metric is None:
        shares = y_train.value_counts(normalize=True)
        if shares.min() / shares.max() < SEVERE_IMBALANCE_RATIO:
            raise Stop(
                "The target is severely imbalanced and no metric was chosen. Always predicting the "
                f"majority class would score {shares.max():.1%} accuracy. Ask the user which errors "
                "matter, then pass metric explicitly (accuracy is allowed if it is intended).",
                error_code="metric_required",
                sid=sid,
                recommended_action="ask_user",
                majority_class_accuracy=float(shares.max()),
                smallest_class_rows=int(y_train.value_counts().min()),
                metric_examples=["balanced_accuracy", "f1_macro", "accuracy"],
            )
        return
    # A model that ignores the features shows whether the metric accepts these labels.
    rows = np.zeros((len(y_train), 1))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score_estimator(DummyClassifier(strategy="prior").fit(rows, y_train), rows, y_train, metric, positive_label)
    except ValueError as exc:
        raise Stop(
            f"The metric '{metric}' cannot score this target's labels ({str(exc).rstrip('.')}). "
            "Metrics about one class, such as precision, need a target with two classes and the one to catch: "
            "pass positive_label (--positive-label).",
            error_code="metric_unsuitable",
            sid=sid,
            metric_examples=["balanced_accuracy", "f1_macro", "precision_macro", "roc_auc_ovr_weighted"],
        )


def _time_folds(train_df: pd.DataFrame, plan: dict, strategy: str):
    """Walk-forward folds for a validation plan, the row order they need, and how to record them."""
    if strategy == "group":
        raise Stop(
            "The configured time_series validation_plan cannot be combined with a "
            "group outer split. Define a group-aware validation plan instead.",
        )
    time_column = plan["time_column"]
    if time_column not in train_df.columns:
        raise Stop(f"Validation time column '{time_column}' is absent from the saved training split.")
    try:
        splitter, order = walk_forward(train_df, time_column, plan["n_splits"], plan.get("gap_periods", 0))
    except (TypeError, ValueError) as exc:
        raise Stop(f"Unable to honor the configured time_series validation_plan: {exc}")
    return splitter, order, {
        "cv_strategy": "time_series_grouped_by_timestamp",
        "cv_splits": plan["n_splits"],
        "cv_order_column": time_column,
        "cv_gap_periods": plan.get("gap_periods", 0),
        "cv_unique_periods": len(splitter._unique_times),
    }


def _split_folds(train_df: pd.DataFrame, split_metadata: dict):
    """Tuning folds that respect the outer split: splitter, groups, and how to record them."""
    if split_metadata["strategy"] == "group":
        groups = train_df[split_metadata["parameters"]["group_col"]]
        n_splits = min(5, int(groups.nunique()))
        if n_splits < 2:
            raise Stop("Group-aware tuning requires at least two training groups.")
        return GroupKFold(n_splits=n_splits), groups.to_numpy(), {"cv_strategy": "group_kfold", "cv_splits": n_splits}
    if split_metadata["strategy"] == "temporal":
        n_splits = min(5, len(train_df) - 1)
        if n_splits < 2:
            raise Stop("Time-aware tuning requires at least three training rows.")
        return TimeSeriesSplit(n_splits=n_splits), None, {"cv_strategy": "time_series", "cv_splits": n_splits}
    return None, None, {}


def _model_metric(metric: str, positive_label):
    """The metric as the model takes it: a scorer when it depends on the positive label, else its name."""
    scorer = resolve_scorer(metric, positive_label)[3]
    return scorer if "pos_label" in scorer._kwargs else metric


def _fit(*args, **kwargs):
    """Train, turning convergence warnings into notes for the user."""
    notes = []
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        result = core_train()(*args, **kwargs)
    for item in raised:
        if issubclass(item.category, ConvergenceWarning):
            notes.append(
                "The model stopped before it fully settled, so its score may change a little if you train again "
                "with a higher max_iter."
            )
        elif not issubclass(item.category, UndefinedMetricWarning):  # A class never predicted scores 0.
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    return result, notes


def _holdout_evaluation(
    result, task: str, y_train, X_test, y_test, metrics: dict, metric: str, direction: str, notes: list[str],
    positive_label=None,
) -> dict:
    """Everything the test rows say about the model; `notes` are warnings found before scoring."""
    evaluation = _baseline_evaluation(
        task, y_train, y_test, metrics, selection_metric=metric, selection_direction=direction,
        positive_label=positive_label,
    )
    found = evaluation["warnings"]
    found.extend(notes)
    predictions = np.asarray(result.predict(X_test))
    scores = None
    if task == "regression":
        evaluation["residuals"] = residual_summary(y_test, predictions)
        association = evaluation["residuals"]["abs_error_vs_prediction_spearman"]
        if association is not None and abs(association) >= 0.5:
            found.append(
                "Absolute error is strongly associated with prediction magnitude; inspect errors across the prediction range."
            )
    else:
        try:
            scores = np.asarray(result.predict_proba(X_test))
        except (AttributeError, NotImplementedError, RuntimeError, ValueError):
            pass
        evaluation["calibration_bins"] = calibration_bins(y_test, scores)
    found.extend(evaluation_warnings(task, y_test, metrics, scores))
    evaluation["warnings"] = list(dict.fromkeys(found))
    return evaluation


def _save_model(result, model_id: str) -> Path:
    model_dir = stratum_home() / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = model_dir / f"{model_id}.joblib"
    # shortcut: a crash before save_run leaves an unreferenced model file, add a sweep if they pile up.
    staged_path = artifact_path.with_suffix(".tmp")
    try:
        result.save(staged_path)
        os.replace(staged_path, artifact_path)
    finally:
        staged_path.unlink(missing_ok=True)
    return artifact_path


def _track(sid: str, model_id: str, metrics: dict, metadata: dict) -> dict:
    """Log the finished run to MLflow, when that is switched on."""
    policy, provenance = metadata["training_policy"], metadata["provenance"]
    split, selection = metadata["split_metadata"], policy["selection"]
    assurance = policy.get("assurance") or {}
    return MLflowTrackingProvider().log_run(
        model_id=model_id, model_path=metadata["artifact_path"], metrics=metrics,
        parameters={
            "model_name": metadata["model_name"], "task": metadata["task"],
            "selection_metric": selection["metric"],
            "metric_direction": selection["direction"],
            **(metadata["best_params"] or {}),
        },
        tags={
            "stratum_sid": sid,
            "stratum_experiment_id": assurance.get("experiment_id", ""),
            "stratum_spec_version": assurance.get("spec_version", ""),
            "stratum_assessment_id": assurance.get("assessment_id", ""),
        },
        manifest={
            "stratum_model_id": model_id,
            "sid": sid,
            "experiment_id": assurance.get("experiment_id"),
            "spec_version": assurance.get("spec_version"),
            "assessment_id": assurance.get("assessment_id"),
            "model_name": metadata["model_name"],
            "task": metadata["task"],
            "target_column": metadata["target_col"],
            "feature_names": metadata["feature_names"],
            "feature_dtypes": metadata["feature_dtypes"],
            "dataset_sha256": (provenance.get("dataset") or {}).get("sha256"),
            "artifact_sha256": (provenance.get("artifact") or {}).get("sha256"),
            "environment": provenance.get("environment"),
            "split": {
                "id": split.get("split_id"),
                "strategy": split.get("strategy"),
                "train_fingerprint": split.get("train_row_fingerprint"),
                "test_fingerprint": split.get("test_row_fingerprint"),
            },
            "selection": selection,
        },
    )


@tool
def run_train(
    file: str,
    target: str,
    model: str = "auto",
    task: str = "auto",
    sid: str | None = None,
    split_id: str | None = None,
    experiment_id: str | None = None,
    metric: str | None = None,
    metric_direction: str | None = None,
    positive_label=None,
    search_space: dict | None = None,
    search_space_mode: str = "replace",
    params: dict | None = None,
    n_trials: int | None = None,
    timeout: int | None = None,
    exclude_features: list[str] | None = None,
    audit_mode: str = "required",
) -> dict:
    _check_arguments(audit_mode, exclude_features, n_trials, timeout, search_space, search_space_mode, params)
    tune = _is_tuned(params, search_space)
    df, notes = labeled_rows(file, target)
    if split_id and not sid:
        existing_session = get_session_by_file(file)
        if not existing_session:
            return {"error": "Pass the sid returned by stratum_split when training with split_id."}
        sid = existing_session["sid"]
    sid = ensure_session(sid, file, target)
    active_spec, active_assessment = _approved_experiment(sid, file, split_id, experiment_id)
    if active_spec:
        _check_matches_spec(active_spec, target, task, metric, metric_direction)
        task, metric = active_spec["task"], active_spec["primary_metric"]
        metric_direction = active_spec["metric_direction"]

    if split_id:
        train_df, test_df, split_metadata = _load_saved_split(file, target, sid, split_id)
    try:
        # The whole target settles the task; the training rows alone set the model and budget.
        task = core_policy()(df[target], len(df), task=task, model=model).task
        if not split_id:
            train_df, test_df, split_metadata = _default_split(df, target, task, file)
        policy = core_policy()(train_df[target], len(train_df), task=task, model=model)
    except ValueError as exc:
        return {"error": str(exc)}
    n_trials = policy.n_trials if n_trials is None else n_trials
    timeout = policy.timeout if timeout is None else timeout

    feature_columns = _select_features(
        [col for col in train_df.columns if col not in (target, split_metadata.get("excluded_feature"))],
        active_spec, exclude_features, sid,
    )
    audit_artifacts = _audit_features(sid, file, target, feature_columns, active_spec, audit_mode)
    X_train, y_train = train_df[feature_columns], train_df[target]
    X_test, y_test = test_df[feature_columns], test_df[target]
    if task == "classification":
        if positive_label is not None:
            try:
                positive_label = match_positive_label(y_train.unique().tolist(), positive_label)
            except ValueError as exc:
                return {"error": str(exc), "sid": sid}
        _check_classes(y_train, metric, sid, positive_label)
    elif positive_label is not None:
        return {"error": "positive_label needs a classification target.", "sid": sid}

    validation_plan = (active_spec or {}).get("validation_plan")
    if validation_plan is not None:
        cv_splitter, order, folds = _time_folds(train_df, validation_plan, split_metadata["strategy"])
        cv_groups = None
        X_train = X_train.iloc[order].reset_index(drop=True)
        y_train = y_train.iloc[order].reset_index(drop=True)
    else:
        cv_splitter, cv_groups, folds = _split_folds(train_df, split_metadata)
    split_metadata.update(folds)
    crossval = policy.crossval or cv_splitter is not None

    selection_metric = metric or ("accuracy" if task == "classification" else "rmse")
    model_id = f"run_{uuid.uuid4().hex[:12]}"
    evaluation_use = None
    try:
        training_started = time.perf_counter()
        result, fit_notes = _fit(
            task, policy.model, X_train, y_train,
            tune=tune,
            params=params,
            preset=policy.preset,
            n_trials=n_trials,
            timeout=timeout,
            crossval=crossval,
            cv_splitter=cv_splitter if tune else None,
            cv_groups=cv_groups if tune else None,
            metric=metric if positive_label is None or metric is None else _model_metric(metric, positive_label),
            metric_direction=metric_direction,
            search_space=search_space,
            search_space_mode=search_space_mode,
        )
        training_wall_seconds = time.perf_counter() - training_started
        direction = normalize_direction(metric_direction) if metric_direction else resolve_scorer(selection_metric)[2]
        planned_use = EvaluationUse(
            use_id=f"eval_{uuid.uuid4().hex[:12]}", sid=sid, model_id=model_id,
            dataset_fingerprint=file_sha256(file),
            evaluation_fingerprint=rowset_fingerprint(pd.concat([X_test, y_test], axis=1)),
            target_column=target, purpose="selection", status="started",
            created_at=pd.Timestamp.now(tz="UTC").isoformat(),
            split_id=split_metadata.get("split_id"),
            experiment_id=active_spec["experiment_id"] if active_spec else None,
            spec_version=active_spec["version"] if active_spec else None,
        )
        prior_uses = save_evaluation_use(planned_use)
        evaluation_use = planned_use
        metrics = result.evaluate(X_test, y_test, positive_label=positive_label)
        if metric_key(selection_metric) not in metrics:
            metrics[metric_key(selection_metric)] = float(result.score(X_test, y_test))
        cautions = []
        if positive_label is not None and selection_metric.strip().lower() == "f1":
            cautions.append(
                f"f1 here averages over both classes. To judge only '{positive_label}', use precision, recall or "
                "average_precision."
            )
        if not split_id:
            cautions.append(
                f"No split was chosen, so the test rows are a {split_metadata['strategy']} 20% of the file. If rows follow "
                "time order, or one person has several, use --time-col or --group-col (agents: stratum_split)."
            )
        if not active_spec and not audit_artifacts:
            cautions.append(
                "Pre-training audit was not assessed. This exploratory run may include unreviewed leakage or ID features."
            )
        if prior_uses:
            cautions.append(
                "This source dataset or exact evaluation rows were used in an earlier evaluation; treat the score as selection evidence, not an untouched final result."
            )
        evaluation = _holdout_evaluation(
            result, task, y_train, X_test, y_test, metrics, selection_metric, direction,
            cautions + notes + fit_notes, positive_label,
        )
        evaluation["operational"] = {
            "training_wall_seconds": float(training_wall_seconds),
            "inference_timing": inference_timing(result.predict, X_test),
        }
        top_features = result.get_feature_importance(X_test, y_test)[:20]
        tree_summary = _error_summary(result, X_test, y_test, task)
    except Exception as exc:
        if evaluation_use:
            finalize_evaluation_use(sid, evaluation_use.use_id, "failed")
        return {"error": f"Training failed: {type(exc).__name__}: {exc}"}
    finalize_evaluation_use(sid, evaluation_use.use_id, "completed")

    artifact_path = _save_model(result, model_id)
    best_params = result.best_params
    top5 = result.summarize_trials()
    training_policy = policy.to_dict()
    training_policy["tuned"] = tune
    training_policy["fixed_params"] = params
    training_policy["n_trials"] = n_trials if tune else 0
    training_policy["timeout"] = timeout if tune else None
    result_metadata = getattr(result, "metadata", {}) or {}
    training_policy["search_space_source"] = result_metadata.get(
        "search_space_source", "custom" if search_space is not None else "model_default"
    ) if tune else "none"
    training_policy["search_space_mode"] = search_space_mode if search_space is not None else None
    training_policy["search_space"] = result_metadata.get("search_space", search_space)
    training_policy["audit"] = {
        "status": "executed" if audit_artifacts else (
            "assurance_assessed" if active_spec else "not_assessed"
        ),
        "mode": audit_mode,
        "artifact_id": audit_artifacts[-1]["artifact_id"] if audit_artifacts else None,
        "excluded_features": list(exclude_features or []),
        "reviewed_flag_ids": [
            flag["flag_id"] for flag in get_flags(sid)
            if flag["column_name"] in (set(feature_columns) | set(exclude_features or []))
            and flag["status"] != "pending"
        ],
    }
    training_policy["day_first"] = df.attrs["day_first"]
    training_policy["selection"] = {
        "metric": selection_metric,
        "direction": direction,
        "positive_label": positive_label,
        "cv_strategy": (
            split_metadata.get("cv_strategy", "configured_by_training_policy") if tune else "not_tuned"
        ),
        "cross_validation_enabled": tune and bool(crossval),
    }
    if active_spec:
        if validation_plan is not None:
            training_policy["validation_plan"] = dict(validation_plan)
        training_policy["assurance"] = {
            "experiment_id": active_spec["experiment_id"],
            "spec_version": active_spec["version"],
            "assessment_id": active_assessment["assessment_id"],
        }
    provenance = build_run_provenance(
        df=df,
        source_path=file,
        target=target,
        feature_names=feature_columns,
        split_metadata=split_metadata,
        training_policy=training_policy,
        model_name=policy.model,
        task=task,
        best_params=best_params,
        preprocessing=result.get_pipeline_spec(),
        metrics=metrics,
        artifact_path=artifact_path,
        decision_ids=[decision["decision_id"] for decision in get_decisions(sid, status=None)],
        drift_reference_df=X_train,
    )
    provenance["lineage"]["join_checks"] = _join_check_lineage(
        sid, provenance["dataset"]["sha256"]
    )
    provenance["lineage"]["repository_snapshots"] = _repository_lineage(
        sid, provenance["dataset"]["sha256"]
    )
    artifacts = [
        {"kind": "fitted_model", "path": str(artifact_path), "metadata": artifact_record(artifact_path)},
        {
            "kind": "data_contract", "path": str(Path(file).expanduser().resolve()),
            "metadata": {"contract": build_data_contract(df, target, features=feature_columns)},
        },
    ]
    metadata = {
        "model_name": policy.model, "task": task, "best_params": best_params,
        "top_features": top_features, "decision_tree_summary": tree_summary, "optuna_top5": top5,
        "dataset_path": str(Path(file).expanduser().resolve()), "target_col": target,
        "feature_names": feature_columns,
        "feature_dtypes": {c: str(t) for c, t in X_train.dtypes.items()},
        "preprocessing": result.get_pipeline_spec(), "metric_direction": direction,
        "artifact_path": str(artifact_path),
        "training_policy": training_policy,
        "split_metadata": split_metadata,
        "evaluation": evaluation,
        "evaluation_use": {
            "use_id": evaluation_use.use_id,
            "purpose": evaluation_use.purpose,
            "status": "completed",
            "prior_uses": prior_uses,
        },
        "provenance": provenance,
    }
    tracking = _track(sid, model_id, metrics, metadata)
    metadata["tracking"] = tracking
    save_run(sid, model_id, result, metrics, metadata=metadata, artifacts=artifacts)
    best = top5[0] if top5 else None
    optuna_summary = (
        f"Best trial #{best['number']} scored {best['value']:.5f} across {len(result.study.trials)} trials."
        if best else "No tuning trial history is available." if tune
        else "No tuning: the model was fitted once with the given params."
    )
    return {
        "model_id": model_id, "sid": sid, "model_name": policy.model, "task": task,
        "metrics": metrics, "top_features": top_features, "best_params": best_params,
        "decision_tree_summary": tree_summary, "optuna_summary": optuna_summary,
        "model_path": str(artifact_path), "training_policy": training_policy,
        "split_metadata": split_metadata,
        "evaluation": evaluation,
        "summary": training_summary({
            "evaluation": evaluation, "split_metadata": split_metadata, "top_features": top_features,
        }),
        "provenance": compact_provenance(provenance),
        "tracking": tracking,
    }
