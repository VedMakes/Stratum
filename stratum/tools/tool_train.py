from __future__ import annotations

import os
import uuid
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import get_scorer
from sklearn.model_selection import GroupKFold, TimeSeriesSplit, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

from ..columns import load_labeled, parse_times
from ..common import load_csv, stratum_home
from ..core import core_policy, core_train
from ..scoring import resolve_scorer
from ..data.contracts import build_data_contract
from ..data.splitter import file_sha256, frame_fingerprint, rowset_fingerprint
from ..integrations.mlflow_tracking import MLflowTrackingProvider
from ..assurance_runtime import assessment_runtime_mismatches
from .eval_common import (
    calibration_bins,
    evaluation_warnings,
    evaluate_predictions,
    inference_timing,
    residual_summary,
)


class _TimestampGroupedTimeSeriesSplit:
    """Walk-forward CV over unique ordered time values, keeping ties together."""

    def __init__(self, ordered_times: pd.Series, n_splits: int, gap_periods: int):
        self._ordered_times = ordered_times.reset_index(drop=True)
        self.n_splits = n_splits
        self.gap_periods = gap_periods
        self._unique_times = self._ordered_times.drop_duplicates().reset_index(drop=True)
        if len(self._unique_times) <= n_splits:
            raise ValueError(
                f"Time-series validation needs more than {n_splits} unique training periods; "
                f"found {len(self._unique_times)}."
            )
        self._splitter = TimeSeriesSplit(n_splits=n_splits, gap=gap_periods)
        self._folds = list(self._splitter.split(np.arange(len(self._unique_times))))
        self._period_codes = pd.factorize(self._ordered_times, sort=True)[0]

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        if len(X) != len(self._period_codes):
            raise ValueError("Time-series splitter row count does not match training data.")
        for train_periods, valid_periods in self._folds:
            train_rows = np.flatnonzero(np.isin(self._period_codes, train_periods))
            valid_rows = np.flatnonzero(np.isin(self._period_codes, valid_periods))
            if not len(train_rows) or not len(valid_rows):
                raise ValueError("Time-series validation produced an empty training or validation fold.")
            yield train_rows, valid_rows


def _ordered_time_values(values: pd.Series, column: str) -> pd.Series:
    if values.isna().any():
        raise ValueError(f"Validation time column '{column}' contains null values.")
    if pd.api.types.is_bool_dtype(values.dtype) or values.map(
        lambda value: isinstance(value, (bool, np.bool_))
    ).any():
        raise ValueError(f"Validation time column '{column}' cannot contain boolean values.")
    if pd.api.types.is_numeric_dtype(values.dtype):
        parsed = pd.to_numeric(values, errors="coerce")
        failures = ~np.isfinite(parsed.to_numpy(dtype=float))
    else:
        parsed = parse_times(values)
        failures = parsed.isna().to_numpy()
    if failures.any():
        raise ValueError(
            f"Validation time column '{column}' contains {int(failures.sum())} invalid values."
        )
    return parsed.reset_index(drop=True)
from ..session import (
    ensure_session,
    finalize_evaluation_use,
    get_artifacts,
    get_assurance_records,
    get_decisions,
    get_flags,
    get_experiment_specs,
    get_session_by_file,
    get_workflow_blockers,
    invalidate_assessments,
    save_artifact,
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


def _find_split_manifest(sid: str, split_id: str) -> dict | None:
    for artifact in get_artifacts(sid, kind="split_manifest"):
        manifest = artifact.get("metadata") or {}
        if manifest.get("split_id") == split_id:
            return manifest
    return None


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


def _load_saved_split(file: str, target: str, sid: str, split_id: str):
    manifest = _find_split_manifest(sid, split_id)
    if not manifest:
        return None, None, None, {"error": f"Split '{split_id}' was not found in session '{sid}'."}
    if manifest.get("target") != target:
        return None, None, None, {"error": f"Split '{split_id}' was created for a different target."}
    try:
        if file_sha256(file) != manifest.get("source_sha256"):
            return None, None, None, {"error": "Source CSV changed after the split was created; create a new split."}
        train_path = manifest["train_path"]
        test_path = manifest["test_path"]
        if file_sha256(train_path) != manifest.get("train_sha256"):
            return None, None, None, {"error": "Saved training split changed after creation; create a new split."}
        if file_sha256(test_path) != manifest.get("test_sha256"):
            return None, None, None, {"error": "Saved test split changed after creation; create a new split."}
    except (KeyError, OSError) as exc:
        return None, None, None, {"error": f"Saved split files are unavailable: {exc}"}

    train_df, error = load_csv(train_path, target)
    if error:
        return None, None, None, {"error": f"Unable to load saved training split: {error['error']}"}
    test_df, error = load_csv(test_path, target)
    if error:
        return None, None, None, {"error": f"Unable to load saved test split: {error['error']}"}
    excluded_feature = manifest.get("excluded_feature")
    train_features = [
        col for col in train_df.columns if col != target and col != excluded_feature
    ]
    test_features = [
        col for col in test_df.columns if col != target and col != excluded_feature
    ]
    if train_features != test_features:
        return None, None, None, {"error": "Saved train and test splits have different feature schemas."}
    if not train_features:
        return None, None, None, {"error": "Saved split has no usable model features."}
    if train_df[target].isna().any() or test_df[target].isna().any():
        return None, None, None, {"error": "Training and test splits must not contain null target values."}
    return train_df, test_df, manifest, None


def _baseline_evaluation(
    task: str,
    y_train,
    y_test,
    model_metrics: dict,
    selection_metric: str | None = None,
    selection_direction: str | None = None,
) -> dict:
    dummy = DummyClassifier(strategy="prior") if task == "classification" else DummyRegressor(strategy="mean")
    dummy.fit(np.zeros((len(y_train), 1)), np.asarray(y_train))
    baseline_predictions = dummy.predict(np.zeros((len(y_test), 1)))
    baseline_scores = dummy.predict_proba(np.zeros((len(y_test), 1))) if task == "classification" else None
    baseline_metrics = evaluate_predictions(
        task, y_test, baseline_predictions, baseline_scores,
        class_labels=getattr(dummy, "classes_", None),
    )
    selected_metric = selection_metric or (
        "f1_weighted" if task == "classification" else "rmse"
    )
    metric = {"f1": "f1_weighted"}.get(selected_metric, selected_metric)
    direction = selection_direction or (
        "maximize" if task == "classification" or metric == "r2" else "minimize"
    )
    if metric not in baseline_metrics and selected_metric != "f1":
        scorer = get_scorer(selected_metric)
        signed_baseline_score = float(scorer(dummy, np.zeros((len(y_test), 1)), np.asarray(y_test)))
        baseline_metrics[metric] = (
            -signed_baseline_score if scorer._sign < 0 else signed_baseline_score
        )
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
    search_space: dict | None = None,
    search_space_mode: str = "replace",
    params: dict | None = None,
    n_trials: int | None = None,
    timeout: int | None = None,
    exclude_features: list[str] | None = None,
    audit_mode: str = "required",
) -> dict:
    if audit_mode not in {"required", "exploratory"}:
        return {"error": "audit_mode must be required or exploratory."}
    if exclude_features is not None and (
        not isinstance(exclude_features, list)
        or any(not isinstance(item, str) for item in exclude_features)
    ):
        return {"error": "exclude_features must be a list of column names."}
    if n_trials is not None and (
        type(n_trials) is not int or not 1 <= n_trials <= MAX_TUNING_TRIALS
    ):
        return {"error": f"n_trials must be an integer from 1 to {MAX_TUNING_TRIALS}."}
    if timeout is not None and (
        type(timeout) is not int or not 1 <= timeout <= MAX_TUNING_TIMEOUT_SECONDS
    ):
        return {
            "error": (
                f"timeout must be an integer from 1 to {MAX_TUNING_TIMEOUT_SECONDS} seconds."
            )
        }
    if search_space is not None and not isinstance(search_space, dict):
        return {"error": "search_space must be a JSON object keyed by model parameter name."}
    if search_space_mode not in {"replace", "extend"}:
        return {"error": "search_space_mode must be 'replace' or 'extend'."}
    if params is not None and not isinstance(params, dict):
        return {"error": "params must be a JSON object of model parameter values."}
    # Fixed parameters alone mean a plain refit; with a search space they are held constant.
    tune = params is None or search_space is not None
    if not tune and (n_trials is not None or timeout is not None):
        return {"error": "n_trials and timeout need tuning; add search_space or drop params."}
    df, target_warnings, error = load_labeled(file, target)
    if error:
        return error
    if split_id and not sid:
        existing_session = get_session_by_file(file)
        if not existing_session:
            return {"error": "Pass the sid returned by stratum_split when training with split_id."}
        sid = existing_session["sid"]
    sid, error = ensure_session(sid, file, target)
    if error:
        return error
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
        policy_invalidations = invalidate_assessments(
            sid, trigger="assurance_policy_updated",
            reason=f"Assurance policy version changed to {ASSURANCE_POLICY_VERSION}.",
            policy_version=ASSURANCE_POLICY_VERSION,
        )
        invalidated_assessments.extend(policy_invalidations)
    blockers = get_workflow_blockers(sid)
    if blockers:
        return {
            "error": "Training is blocked by unresolved domain decisions.",
            "sid": sid,
            "recommended_action": "ask_user",
            "blocked_decisions": blockers,
            "invalidated_assessments": [item["assessment_id"] for item in invalidated_assessments],
        }
    active_spec = None
    active_assessment = None
    if experiment_specs:
        available_experiments = {item["experiment_id"] for item in experiment_specs}
        if experiment_id is None:
            if len(available_experiments) != 1:
                return {"error": "Pass experiment_id because this session has multiple assurance experiments."}
            experiment_id = next(iter(available_experiments))
        matching_specs = [item for item in experiment_specs if item["experiment_id"] == experiment_id]
        if not matching_specs:
            return {"error": f"Experiment '{experiment_id}' was not found in this session."}
        latest_spec = max(matching_specs, key=lambda item: item["version"])
        records = get_assurance_records(sid)
        assessments = [
            item for item in records["assessments"]
            if item["experiment_id"] == latest_spec["experiment_id"]
            and item["spec_version"] == latest_spec["version"]
        ]
        current_assessment = assessments[-1] if assessments else None
        if current_fingerprint != latest_spec["dataset_fingerprint"]:
            return {
                "error": "Training is blocked because the dataset differs from the active assurance specification.",
                "sid": sid,
                "recommended_action": "reassess_dataset",
                "invalidated_assessments": [item["assessment_id"] for item in invalidated_assessments],
            }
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
                return {
                    "error": "Training is blocked because the assessment runtime changed.",
                    "sid": sid,
                    "assessment_status": "stale",
                    "recommended_action": "rerun_assurance_assessment",
                    "assessment_runtime_changes": provider_mismatches,
                    "invalidated_assessments": [item["assessment_id"] for item in invalidated],
                }
        if (
            current_assessment is None
            or current_assessment["status"] != "ready_for_training"
            or not current_assessment.get("split_id")
            or split_id != current_assessment["split_id"]
        ):
            return {
                "error": "Training is blocked until a ready_for_training assurance assessment approves the exact split_id.",
                "sid": sid,
                "assessment_status": current_assessment["status"] if current_assessment else "not_assessed",
                "required_split_id": current_assessment.get("split_id") if current_assessment else None,
                "recommended_action": "complete_assurance_assessment",
                "invalidated_assessments": [item["assessment_id"] for item in invalidated_assessments],
            }
        active_spec = latest_spec
        active_assessment = current_assessment
        if target != active_spec["target_column"]:
            return {
                "error": "Requested target conflicts with the active assurance specification.",
                "expected_target": active_spec["target_column"],
            }
        if task != "auto" and task != active_spec["task"]:
            return {
                "error": "Requested task conflicts with the active assurance specification.",
                "expected_task": active_spec["task"],
            }
        task = active_spec["task"]
        if metric is not None and metric != active_spec["primary_metric"]:
            return {
                "error": "Requested metric conflicts with the active assurance specification.",
                "expected_metric": active_spec["primary_metric"],
            }
        direction_aliases = {
            "max": "maximize", "maximize": "maximize", "higher": "maximize",
            "higher_is_better": "maximize", "min": "minimize", "minimize": "minimize",
            "lower": "minimize", "lower_is_better": "minimize",
        }
        requested_direction = direction_aliases.get(
            metric_direction.strip().lower()
        ) if metric_direction is not None else None
        if metric_direction is not None and requested_direction != active_spec["metric_direction"]:
            return {
                "error": "Requested metric direction conflicts with the active assurance specification.",
                "expected_metric_direction": active_spec["metric_direction"],
            }
        metric = active_spec["primary_metric"]
        metric_direction = active_spec["metric_direction"]
    split_metadata = None
    train_df = test_df = None
    if split_id:
        train_df, test_df, split_metadata, error = _load_saved_split(
            file, target, sid, split_id
        )
        if error:
            return error
    try:
        initial_policy = core_policy()(df[target], len(df), task=task, model=model)
    except ValueError as exc:
        return {"error": str(exc)}
    selected_task = initial_policy.task
    selected_model = initial_policy.model

    if split_id:
        feature_columns = [
            col for col in train_df.columns
            if col != target and col != split_metadata.get("excluded_feature")
        ]
        X_train, X_test = train_df[feature_columns].copy(), test_df[feature_columns].copy()
        y_train, y_test = train_df[target], test_df[target]
        policy_target = y_train
        policy_rows = len(train_df)
        try:
            policy = core_policy()(
                policy_target, policy_rows, task=selected_task, model=selected_model
            )
        except ValueError as exc:
            return {"error": str(exc)}
    else:
        X = df.drop(columns=[target])
        y = df[target]
        counts = y.value_counts()
        stratify = (
            y if selected_task == "classification" and len(counts) > 1 and counts.min() >= 2
            else None
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=.2, random_state=42, stratify=stratify
        )
        policy_target = y_train
        policy_rows = len(X_train)
        split_metadata = {
            "split_id": None,
            "strategy": "stratified" if stratify is not None else "random",
            "parameters": {"test_size": 0.2, "seed": 42, "stratify": stratify is not None},
            "source_path": str(Path(file).expanduser().resolve()),
            "source_sha256": file_sha256(file),
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "train_row_fingerprint": frame_fingerprint(pd.concat([X_train, y_train], axis=1)),
            "test_row_fingerprint": frame_fingerprint(pd.concat([X_test, y_test], axis=1)),
            "excluded_feature": None,
        }
        try:
            policy = core_policy()(
                policy_target, policy_rows, task=selected_task, model=selected_model
            )
        except ValueError as exc:
            return {"error": str(exc)}
    selected_task = policy.task
    selected_model = policy.model
    resolved_n_trials = policy.n_trials if n_trials is None else n_trials
    resolved_timeout = policy.timeout if timeout is None else timeout
    feature_columns = list(X_train.columns)
    if active_spec:
        confirmed = {
            name for name, state in active_spec["feature_availability"].items()
            if state["state"] == "confirmed"
        }
        feature_columns = [name for name in feature_columns if name in confirmed]
        if not feature_columns:
            return {"error": "Assurance specification has no confirmed model features.", "sid": sid}
        X_train = X_train[feature_columns]
        X_test = X_test[feature_columns]
    if exclude_features:
        missing_exclusions = sorted(set(exclude_features) - set(feature_columns))
        if missing_exclusions:
            return {"error": f"Excluded features are not in the selected feature set: {missing_exclusions}"}
        feature_columns = [name for name in feature_columns if name not in exclude_features]
    if not feature_columns:
        return {"error": "No model features remain after exclusions."}
    audit_artifacts = saved_audits(sid, file, target)
    if not active_spec and audit_mode == "required" and not audit_artifacts:
        audit_result = run_audit(file, target, sid=sid)
        if "error" in audit_result:
            return {"error": f"Pre-training audit failed: {audit_result['error']}", "sid": sid}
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
        return {
            "error": "Training is blocked by high-confidence audit flags on selected features.",
            "sid": sid, "blocked_flags": flagged,
            "recommended_action": "review_flags_or_exclude_features",
        }
    X_train = X_train[feature_columns]
    X_test = X_test[feature_columns]
    if selected_task == "classification" and y_train.nunique(dropna=True) < 2:
        return {"error": "Training split must contain at least two target classes."}
    if selected_task == "classification" and metric is None:
        shares = y_train.value_counts(normalize=True)
        if shares.min() / shares.max() < SEVERE_IMBALANCE_RATIO:
            return {
                "error": (
                    "The target is severely imbalanced and no metric was chosen. Always predicting the "
                    f"majority class would score {shares.max():.1%} accuracy. Ask the user which errors "
                    "matter, then pass metric explicitly (accuracy is allowed if it is intended)."
                ),
                "error_code": "metric_required",
                "sid": sid,
                "recommended_action": "ask_user",
                "majority_class_accuracy": float(shares.max()),
                "smallest_class_rows": int(y_train.value_counts().min()),
                "metric_examples": ["balanced_accuracy", "f1_macro", "accuracy"],
            }
    cv_splitter = None
    cv_groups = None
    validation_plan = (active_spec or {}).get("validation_plan")
    if validation_plan is not None:
        if split_metadata["strategy"] == "group":
            return {
                "error": (
                    "The configured time_series validation_plan cannot be combined with a "
                    "group outer split. Define a group-aware validation plan instead."
                )
            }
        time_column = validation_plan["time_column"]
        if time_column not in train_df.columns:
            return {"error": f"Validation time column '{time_column}' is absent from the saved training split."}
        try:
            ordered_times = _ordered_time_values(train_df[time_column], time_column)
            order = np.argsort(ordered_times.to_numpy(), kind="stable")
            ordered_times = ordered_times.iloc[order].reset_index(drop=True)
            cv_splitter = _TimestampGroupedTimeSeriesSplit(
                ordered_times,
                n_splits=validation_plan["n_splits"],
                gap_periods=validation_plan.get("gap_periods", 0),
            )
        except (TypeError, ValueError) as exc:
            return {"error": f"Unable to honor the configured time_series validation_plan: {exc}"}
        X_train = X_train.iloc[order].reset_index(drop=True)
        y_train = y_train.iloc[order].reset_index(drop=True)
        split_metadata["cv_strategy"] = "time_series_grouped_by_timestamp"
        split_metadata["cv_splits"] = validation_plan["n_splits"]
        split_metadata["cv_order_column"] = time_column
        split_metadata["cv_gap_periods"] = validation_plan.get("gap_periods", 0)
        split_metadata["cv_unique_periods"] = int(ordered_times.nunique())
    elif split_metadata["strategy"] == "group":
        group_col = split_metadata.get("parameters", {}).get("group_col")
        groups = train_df[group_col]
        n_splits = min(5, int(groups.nunique()))
        if n_splits < 2:
            return {"error": "Group-aware tuning requires at least two training groups."}
        cv_splitter = GroupKFold(n_splits=n_splits)
        cv_groups = groups.to_numpy()
        split_metadata["cv_strategy"] = "group_kfold"
        split_metadata["cv_splits"] = n_splits
    elif split_metadata["strategy"] == "temporal":
        n_splits = min(5, len(X_train) - 1)
        if n_splits < 2:
            return {"error": "Time-aware tuning requires at least three training rows."}
        cv_splitter = TimeSeriesSplit(n_splits=n_splits)
        split_metadata["cv_strategy"] = "time_series"
        split_metadata["cv_splits"] = n_splits
    evaluation_use = None
    evaluation_use_recorded = False
    evaluation_reuse_count = 0
    model_id = None
    try:
        training_started = time.perf_counter()
        with warnings.catch_warnings(record=True) as raised:
            warnings.simplefilter("always")
            result = core_train()(
                selected_task, selected_model, X_train, y_train,
                tune=tune,
                params=params,
                preset=policy.preset,
                n_trials=resolved_n_trials,
                timeout=resolved_timeout,
                crossval=policy.crossval or cv_splitter is not None,
                cv_splitter=cv_splitter if tune else None,
                cv_groups=cv_groups if tune else None,
                metric=metric,
                metric_direction=metric_direction,
                search_space=search_space,
                search_space_mode=search_space_mode,
            )
        for item in raised:
            if issubclass(item.category, ConvergenceWarning):
                target_warnings.append(
                    "The model stopped before it fully settled, so its score may change a little if you train again "
                    "with a higher max_iter."
                )
            else:
                warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
        best_params = result.best_params
        training_wall_seconds = time.perf_counter() - training_started
        model_id = f"run_{uuid.uuid4().hex[:12]}"
        evaluation_frame = pd.concat([X_test, y_test.rename(target)], axis=1)
        evaluation_use = EvaluationUse(
            use_id=f"eval_{uuid.uuid4().hex[:12]}", sid=sid, model_id=model_id,
            dataset_fingerprint=file_sha256(file),
            evaluation_fingerprint=rowset_fingerprint(evaluation_frame),
            target_column=target, purpose="selection", status="started",
            created_at=pd.Timestamp.now(tz="UTC").isoformat(),
            split_id=split_metadata.get("split_id"),
            experiment_id=active_spec["experiment_id"] if active_spec else None,
            spec_version=active_spec["version"] if active_spec else None,
        )
        evaluation_reuse_count = save_evaluation_use(evaluation_use)
        evaluation_use_recorded = True
        metrics = result.evaluate(X_test, y_test)
        direction = (
            result.study.direction.name.lower()
            if result.study is not None
            else resolve_scorer(metric)[2] if metric is not None and not tune
            else ("minimize" if selected_task == "regression" else "maximize")
        )
        selection_metric = metric or ("accuracy" if selected_task == "classification" else "rmse")
        requested_direction = (metric_direction or "").strip().lower()
        direction_aliases = {
            "max": "maximize", "maximize": "maximize", "higher": "maximize",
            "higher_is_better": "maximize", "min": "minimize", "minimize": "minimize",
            "lower": "minimize", "lower_is_better": "minimize",
        }
        selection_direction = direction_aliases.get(requested_direction) or {
            "accuracy": "maximize", "balanced_accuracy": "maximize",
            "f1": "maximize", "roc_auc": "maximize",
            "rmse": "minimize", "mse": "minimize", "mae": "minimize", "r2": "maximize",
        }.get(selection_metric, direction)
        metric_key = {"f1": "f1_weighted"}.get(selection_metric, selection_metric)
        if metric_key not in metrics:
            metrics[metric_key] = float(result.score(X_test, y_test))
        evaluation = _baseline_evaluation(
            selected_task, y_train, y_test, metrics,
            selection_metric=selection_metric,
            selection_direction=selection_direction,
        )
        if not split_id:
            evaluation["warnings"].append(
                f"No split was chosen, so the test rows are a {split_metadata['strategy']} 20% of the file. If several "
                "rows belong to one person or thing, or rows follow time order, split by that column instead: "
                "--group-col or --time-col on the command line, stratum_split for agents."
            )
        if not active_spec and not audit_artifacts:
            evaluation["warnings"].append(
                "Pre-training audit was not assessed. This exploratory run may include unreviewed leakage or ID features."
            )
        if evaluation_reuse_count:
            evaluation["warnings"].append(
                "This source dataset or exact evaluation rows were used in an earlier evaluation; treat the score as selection evidence, not an untouched final result."
            )
        predictions = np.asarray(result.predict(X_test))
        if selected_task == "regression":
            evaluation["residuals"] = residual_summary(y_test, predictions)
            if evaluation["residuals"]["abs_error_vs_prediction_spearman"] is not None and abs(
                evaluation["residuals"]["abs_error_vs_prediction_spearman"]
            ) >= 0.5:
                evaluation["warnings"].append(
                    "Absolute error is strongly associated with prediction magnitude; inspect errors across the prediction range."
                )
        else:
            scores = None
            try:
                scores = np.asarray(result.predict_proba(X_test))
            except (AttributeError, NotImplementedError, RuntimeError, ValueError):
                pass
            evaluation["calibration_bins"] = calibration_bins(y_test, scores)
        evaluation["warnings"].extend(dict.fromkeys(target_warnings))
        evaluation["warnings"].extend(
            warning for warning in evaluation_warnings(
                selected_task, y_test, metrics, scores if selected_task == "classification" else None
            ) if warning not in evaluation["warnings"]
        )
        evaluation["operational"] = {
            "training_wall_seconds": float(training_wall_seconds),
            "inference_timing": inference_timing(result.predict, X_test),
        }
        top_features = result.get_feature_importance(X_test, y_test)[:20]
        tree_summary = _error_summary(result, X_test, y_test, selected_task)
    except Exception as exc:
        if evaluation_use_recorded:
            finalize_evaluation_use(sid, evaluation_use.use_id, "failed")
        return {"error": f"Training failed: {type(exc).__name__}: {exc}"}
    if evaluation_use_recorded:
        finalize_evaluation_use(sid, evaluation_use.use_id, "completed")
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
    top5 = result.summarize_trials()
    training_policy = policy.to_dict()
    training_policy["tuned"] = tune
    training_policy["fixed_params"] = params
    training_policy["n_trials"] = resolved_n_trials if tune else 0
    training_policy["timeout"] = resolved_timeout if tune else None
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
    training_policy["selection"] = {
        "metric": selection_metric,
        "direction": selection_direction,
        "cv_strategy": (
            split_metadata.get("cv_strategy", "configured_by_training_policy") if tune else "not_tuned"
        ),
        "cross_validation_enabled": tune and bool(policy.crossval or cv_splitter is not None),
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
        model_name=selected_model,
        task=selected_task,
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
        "model_name": selected_model, "task": selected_task, "best_params": best_params,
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
            "use_id": evaluation_use.use_id if evaluation_use else None,
            "purpose": evaluation_use.purpose if evaluation_use else None,
            "status": "completed" if evaluation_use else "not_recorded",
            "prior_uses": evaluation_reuse_count,
        },
        "provenance": provenance,
    }
    assurance_tags = (training_policy.get("assurance") or {})
    tracking = MLflowTrackingProvider().log_run(
        model_id=model_id, model_path=str(artifact_path), metrics=metrics,
        parameters={
            "model_name": selected_model, "task": selected_task,
            "selection_metric": selection_metric,
            "metric_direction": selection_direction,
            **(best_params or {}),
        },
        tags={
            "stratum_sid": sid,
            "stratum_experiment_id": assurance_tags.get("experiment_id", ""),
            "stratum_spec_version": assurance_tags.get("spec_version", ""),
            "stratum_assessment_id": assurance_tags.get("assessment_id", ""),
        },
        manifest={
            "stratum_model_id": model_id,
            "sid": sid,
            "experiment_id": assurance_tags.get("experiment_id"),
            "spec_version": assurance_tags.get("spec_version"),
            "assessment_id": assurance_tags.get("assessment_id"),
            "model_name": selected_model,
            "task": selected_task,
            "target_column": target,
            "feature_names": feature_columns,
            "feature_dtypes": metadata["feature_dtypes"],
            "dataset_sha256": (provenance.get("dataset") or {}).get("sha256"),
            "artifact_sha256": (provenance.get("artifact") or {}).get("sha256"),
            "environment": provenance.get("environment"),
            "split": {
                "id": split_metadata.get("split_id"),
                "strategy": split_metadata.get("strategy"),
                "train_fingerprint": split_metadata.get("train_row_fingerprint"),
                "test_fingerprint": split_metadata.get("test_row_fingerprint"),
            },
            "selection": training_policy.get("selection"),
        },
    )
    metadata["tracking"] = tracking
    save_run(sid, model_id, result, metrics, metadata=metadata, artifacts=artifacts)
    best = top5[0] if top5 else None
    optuna_summary = (
        f"Best trial #{best['number']} scored {best['value']:.5f} across {len(result.study.trials)} trials."
        if best else "No tuning trial history is available." if tune
        else "No tuning: the model was fitted once with the given params."
    )
    return {
        "model_id": model_id, "sid": sid, "model_name": selected_model, "task": selected_task,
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
