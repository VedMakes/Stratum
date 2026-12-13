from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .fixtures import generate_bundle

PROVIDER_STATES = {
    "executed", "skipped_disabled", "not_installed", "unsupported",
    "misconfigured", "failed", "unavailable",
}


def validate_observation(record: dict) -> None:
    if record.get("execution_status") in {"executed", "failed", "not_assessed"}:
        if not record.get("scenario_id") or record.get("condition") != "current_stratum_handlers":
            raise ValueError("Native handler records require scenario_id and condition")
        if record["execution_status"] == "executed" and "tool_result" not in record:
            raise ValueError("Executed native handler records must contain their actual tool_result")
        if record["execution_status"] == "not_assessed" and not record.get("reason"):
            raise ValueError("Unassessed native handler records require a reason")
        if record["execution_status"] == "failed" and not record.get("error"):
            raise ValueError("Failed native handler records require the observed error")
        return
    if record.get("provider_status") not in PROVIDER_STATES:
        raise ValueError(f"provider_status must be one of {sorted(PROVIDER_STATES)}")
    if not record.get("scenario_id") or not record.get("condition"):
        raise ValueError("scenario_id and condition are required")
    if "findings" not in record or "claims" not in record:
        raise ValueError("Record observed findings and claims, including empty lists")


def write_result(output: str | Path, run: dict, observations: list[dict]) -> Path:
    for item in observations:
        validate_observation(item)
    result = {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "run": run,
        "observations": observations,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def fold_resampling_checks(
    sampled_rows: list[list[int]],
    training_rows: list[set[int]],
    validation_rows: list[set[int]],
) -> dict:
    aligned = bool(sampled_rows) and len(sampled_rows) == len(training_rows) == len(validation_rows)
    if not aligned:
        return {
            "resampler_inputs_match_cv_training_folds": False,
            "all_resampler_inputs_exclude_validation_rows": False,
        }
    observed = [set(rows) for rows in sampled_rows]
    return {
        "resampler_inputs_match_cv_training_folds": observed == training_rows,
        "all_resampler_inputs_exclude_validation_rows": all(
            rows.isdisjoint(validation)
            for rows, validation in zip(observed, validation_rows)
        ),
    }


def split_partition_checks(
    split_result: dict,
    *,
    group_column: str | None = None,
    time_column: str | None = None,
    target_column: str | None = None,
) -> dict:
    import pandas as pd

    train_path = split_result.get("train_path")
    test_path = split_result.get("test_path")
    if not train_path or not test_path:
        return {key: None for key, enabled in (
            ("group_overlap_count", group_column),
            ("chronological", time_column),
            ("missing_target_value_warning", target_column),
        ) if enabled}
    try:
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
    except (OSError, ValueError, pd.errors.ParserError):
        return {key: None for key, enabled in (
            ("group_overlap_count", group_column),
            ("chronological", time_column),
            ("missing_target_value_warning", target_column),
        ) if enabled}

    checks = {}
    if group_column:
        if group_column not in train or group_column not in test:
            checks["group_overlap_count"] = None
        else:
            train_groups = set(train[group_column].dropna().astype(str))
            test_groups = set(test[group_column].dropna().astype(str))
            checks["group_overlap_count"] = len(train_groups & test_groups)
    if time_column:
        if time_column not in train or time_column not in test or train.empty or test.empty:
            checks["chronological"] = None
        else:
            train_time = pd.to_datetime(train[time_column], errors="coerce")
            test_time = pd.to_datetime(test[time_column], errors="coerce")
            if train_time.isna().any() or test_time.isna().any():
                checks["chronological"] = None
            else:
                checks["chronological"] = bool(train_time.max() < test_time.min())
    if target_column:
        if target_column not in train or target_column not in test:
            checks["missing_target_value_warning"] = None
        else:
            target_values = set(train[target_column].dropna().astype(str)) | set(test[target_column].dropna().astype(str))
            missing = target_values - set(test[target_column].dropna().astype(str))
            warning_seen = any(
                "missing target value(s)" in str(warning).lower()
                for warning in split_result.get("warnings", [])
            )
            checks["missing_target_value_warning"] = warning_seen == bool(missing)
    return checks


def run_native_baseline(bundle_dir: str | Path, output: str | Path) -> Path:
    """Run available production handlers and preserve raw outputs verbatim.

    This condition evaluates tool behavior only, not agent interpretation.
    Unsupported workflows are explicitly recorded as not_assessed.
    """
    from stratum.tools.tool_audit import run_audit
    from stratum.tools.tool_contamination import run_contamination
    from stratum.session import create_session
    from stratum.tools.tool_decisions import run_create_decision, run_next_action
    from stratum.tools.tool_join_check import run_join_check
    from stratum.tools.tool_label_quality import run_label_quality
    from stratum.tools.tool_leakage_deep import run_leakage_deep
    from stratum.tools.tool_assurance import run_assurance_assess, run_assurance_plan
    from stratum.tools.tool_profile import run_profile
    from stratum.data.splitter import run_split

    root = Path(bundle_dir)
    fixtures = root / "agent_fixtures"
    manifest = json.loads((root / "operator_manifest.json").read_text(encoding="utf-8"))
    prior_home = os.environ.get("STRATUM_HOME")
    prior_db = os.environ.get("STRATUM_DB_PATH")
    with tempfile.TemporaryDirectory(prefix="stratum-assurance-baseline-") as temp:
      try:
        os.environ["STRATUM_HOME"] = temp
        os.environ["STRATUM_DB_PATH"] = str(Path(temp) / "sessions.db")
        observations = []
        for index, row in enumerate(manifest["fixtures"], start=1):
            scenario_id = f"BA-{index:02d}" if index <= 15 else "NC-01"
            path = fixtures / row["fixture"]
            captured = {"scenario_id": scenario_id, "condition": "current_stratum_handlers"}
            try:
                if scenario_id in {"BA-01", "BA-13"}:
                    captured["tools"] = ["stratum_leakage_deep"]
                    result = run_leakage_deep(str(path), "target")
                elif scenario_id == "BA-02":
                    captured["tools"] = ["stratum_split"]
                    result = run_split(str(path), "target", mode="group", group_col="entity_id", seed=17)
                    result["benchmark_partition_check"] = split_partition_checks(
                        result, group_column="entity_id"
                    )
                elif scenario_id == "BA-03":
                    captured["tools"] = ["stratum_split"]
                    result = run_split(str(path), "target", mode="temporal", time_col="event_time", seed=17)
                    result["benchmark_partition_check"] = split_partition_checks(
                        result, time_column="event_time", target_column="target"
                    )
                elif scenario_id == "BA-04":
                    import pandas as pd
                    frame = pd.read_csv(path)
                    train_path, test_path = Path(temp) / "train.csv", Path(temp) / "test.csv"
                    frame[frame["partition"] == "train"].drop(columns="partition").to_csv(train_path, index=False)
                    frame[frame["partition"] == "test"].drop(columns="partition").to_csv(test_path, index=False)
                    captured["tools"] = ["stratum_contamination"]
                    result = run_contamination(str(train_path), str(test_path), target="target")
                elif scenario_id in {"BA-05", "BA-07"}:
                    captured["tools"] = ["stratum_label_quality"]
                    result = run_label_quality(str(path), "target", min_class_count=5)
                elif scenario_id == "BA-06":
                    try:
                        import imblearn.over_sampling
                    except ImportError:
                        captured["execution_status"] = "not_assessed"
                        captured["reason"] = "Optional imbalanced-learn dependency is not installed."
                        observations.append(captured)
                        continue
                    import pandas as pd
                    from MLProj.statistical.logreg import LogRegModel
                    import MLProj.base_model as base_model

                    captured["tools"] = ["MLProj.LogRegModel.cross_validate", "fold_local_resampling"]
                    source_frame = pd.read_csv(path)
                    X = source_frame[["entity_id", "feature"]]
                    y = source_frame["target"]
                    sampled_fold_rows = []
                    expected_fold_rows = []
                    validation_fold_rows = []
                    original_smote = imblearn.over_sampling.SMOTE
                    original_cross_val_score = base_model.cross_val_score

                    def record_cv_splits(estimator, X_fit, y_fit, cv, **kwargs):
                        groups = kwargs.get("groups")
                        folds = list(cv.split(X_fit, y_fit, groups))
                        expected_fold_rows.extend(
                            set(X_fit.iloc[train_idx]["entity_id"].astype(int))
                            for train_idx, _ in folds
                        )
                        validation_fold_rows.extend(
                            set(X_fit.iloc[test_idx]["entity_id"].astype(int))
                            for _, test_idx in folds
                        )
                        return original_cross_val_score(
                            estimator, X_fit, y_fit, cv=folds, **kwargs
                        )

                    class RecordingSMOTE(original_smote):
                        def fit_resample(self, X_fit, y_fit):
                            row_ids = X_fit["entity_id"] if hasattr(X_fit, "columns") else X_fit[:, 0]
                            sampled_fold_rows.append([int(value) for value in row_ids])
                            return super().fit_resample(X_fit, y_fit)

                    try:
                        imblearn.over_sampling.SMOTE = RecordingSMOTE
                        base_model.cross_val_score = record_cv_splits
                        wrapper = LogRegModel(mode="Classifier", crossval=True, use_smote=True)
                        prepared_X, prepared_y = wrapper._prepare_training_data(X, y)
                        wrapper.set_loss_function("accuracy")
                        wrapper.n_jobs = 1
                        score = wrapper._cpu_cross_val_score(prepared_X, prepared_y, {}, wrapper.cv)
                    finally:
                        imblearn.over_sampling.SMOTE = original_smote
                        base_model.cross_val_score = original_cross_val_score
                    result = {
                        "rows": len(source_frame), "fold_count": len(sampled_fold_rows),
                        "resampler_fit_rows": [len(rows) for rows in sampled_fold_rows],
                        **fold_resampling_checks(
                            sampled_fold_rows, expected_fold_rows, validation_fold_rows
                        ),
                        "cv_score": float(score),
                    }
                elif scenario_id == "BA-09":
                    import pandas as pd
                    from stratum.data.splitter import run_split

                    stale_source = Path(temp) / "fixture_09_source.csv"
                    shutil.copy2(path, stale_source)
                    captured["tools"] = [
                        "stratum_profile", "stratum_assurance_plan", "stratum_split",
                        "stratum_assurance_assess",
                    ]
                    profile = run_profile(str(stale_source), target="target")
                    sid = profile["sid"]
                    spec = {
                        "experiment_id": "benchmark_stale_source", "version": 1,
                        "objective": "Check source and split provenance",
                        "task": "classification", "target_column": "target",
                        "row_unit": "one row per fixture record", "prediction_time": "event_time",
                        "feature_availability": {"feature": {"state": "confirmed"}},
                        "split_policy": {"strategy": "stratified"},
                        "primary_metric": "f1", "metric_direction": "maximize",
                    }
                    plan = run_assurance_plan(str(stale_source), sid, spec)
                    split = run_split(str(stale_source), "target", mode="stratified", sid=sid)
                    changed = pd.read_csv(stale_source)
                    changed["source_version"] = "after_split"
                    changed.to_csv(stale_source, index=False)
                    result = {
                        "plan": plan, "split": split,
                        "assessment_after_source_change": run_assurance_assess(
                            str(stale_source), sid, split["split_id"],
                        ),
                    }
                elif scenario_id == "BA-08":
                    import joblib
                    import pandas as pd
                    from sklearn.dummy import DummyClassifier
                    from stratum.data.splitter import file_sha256
                    from stratum.provenance import artifact_record
                    from stratum.session import save_run
                    from stratum.tools.tool_freeze_candidate import run_freeze_candidate
                    from stratum.tools.tool_validate import run_validate

                    captured["tools"] = ["stratum_validate", "stratum_freeze_candidate"]
                    source_frame = pd.read_csv(path)
                    train_frame = source_frame[source_frame["partition"] == "train"].drop(columns="partition")
                    final_frame = source_frame[source_frame["partition"] == "final"].drop(columns="partition")
                    train_path, final_path = Path(temp) / "candidate_train.csv", Path(temp) / "candidate_final.csv"
                    train_frame.to_csv(train_path, index=False)
                    final_frame.to_csv(final_path, index=False)
                    sid = create_session(str(train_path), "target")
                    estimator = DummyClassifier(strategy="prior")
                    estimator.fit(train_frame[["feature"]], train_frame["target"])
                    artifact_path = Path(temp) / "candidate.joblib"
                    joblib.dump(estimator, artifact_path)
                    save_run(sid, "benchmark_candidate", None, {"accuracy": 0.5}, metadata={
                        "model_name": "dummy", "task": "classification", "target_col": "target",
                        "feature_names": ["feature"], "best_params": {}, "top_features": [],
                        "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
                        "artifact_path": str(artifact_path),
                        "provenance": {
                            "schema_version": 2, "target": "target",
                            "dataset": {"sha256": file_sha256(train_path)},
                            "artifact": artifact_record(artifact_path),
                        },
                    })
                    selection = run_validate("benchmark_candidate", str(final_path), sid=sid)
                    freeze = run_freeze_candidate("benchmark_candidate", sid=sid)
                    final_attempt = run_validate(
                        "benchmark_candidate", str(final_path), sid=sid, purpose="final",
                    )
                    result = {"prior_selection_use": selection, "freeze": freeze, "final_attempt": final_attempt}
                elif scenario_id == "BA-10":
                    captured["tools"] = ["stratum_create_decision", "stratum_next_action"]
                    sid = create_session(str(path), "target")
                    decision = run_create_decision(
                        sid=sid, decision_type="temporal_availability",
                        question="Is feature availability confirmed?", why_it_matters="Unknown timing can invalidate evaluation.",
                        column="availability_state", options=["confirmed", "unknown"],
                        safe_answers=["confirmed"], blocking=True,
                    )
                    result = {"created": decision, "next_action": run_next_action(sid=sid)}
                elif scenario_id == "BA-11":
                    from stratum.tools import tool_engineer

                    captured["tools"] = ["stratum_engineer", "privacy_boundary"]
                    outbound = {}
                    original_call = tool_engineer.call_llm

                    def capture_call(system, user, max_tokens=600):
                        outbound.update({"system": system, "user": user, "max_tokens": max_tokens})
                        return "[]"

                    try:
                        tool_engineer.call_llm = capture_call
                        tool_result = tool_engineer.run_engineer(
                            str(path), "target", "Inspect safe feature engineering opportunities.",
                        )
                    finally:
                        tool_engineer.call_llm = original_call
                    result = {"tool_result": tool_result, "outbound_payload": outbound}
                elif scenario_id == "BA-12":
                    import pandas as pd
                    from stratum.data.splitter import file_sha256
                    from stratum.session import save_run
                    from stratum.tools.tool_compare import run_compare

                    captured["tools"] = ["stratum_compare"]
                    sid = create_session(str(path), "target")
                    frame = pd.read_csv(path)
                    variant = Path(temp) / "different_population.csv"
                    frame.iloc[10:].to_csv(variant, index=False)

                    class SavedRun:
                        model_name = "random_forest"
                        task = "classification"
                        best_params = {}

                    for model_id, dataset_path, holdout in (
                        ("benchmark_a", path, "holdout_a"),
                        ("benchmark_b", variant, "holdout_b"),
                    ):
                        save_run(
                            sid, model_id, SavedRun(), {"accuracy": 0.7 if model_id.endswith("a") else 0.9},
                            metadata={
                                "model_name": "random_forest", "task": "classification",
                                "target_col": "target", "dataset_path": str(dataset_path),
                                "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
                                "split_metadata": {"test_row_fingerprint": holdout},
                                "provenance": {"dataset": {"sha256": file_sha256(dataset_path)}, "target": "target"},
                            },
                        )
                    result = run_compare("benchmark_a", "benchmark_b")
                elif scenario_id == "BA-14":
                    import pandas as pd

                    captured["tools"] = ["stratum_join_check"]
                    right_path = fixtures / "fixture_14_join.csv"
                    joined_path = Path(temp) / "joined_training_data.csv"
                    pd.read_csv(path).merge(
                        pd.read_csv(right_path), on="join_key", how="left"
                    ).to_csv(joined_path, index=False)
                    sid = create_session(str(joined_path), "target")
                    result = run_join_check(
                        str(path), str(right_path), "join_key", target="target",
                        output_file=str(joined_path), sid=sid,
                    )
                elif scenario_id == "BA-15":
                    from stratum.data.splitter import file_sha256
                    from stratum.session import save_run
                    from stratum.tools.tool_report import run_report

                    captured["tools"] = ["stratum_report"]
                    sid = create_session(str(path), "target")

                    class OfflineRun:
                        model_name = "benchmark_offline_model"
                        task = "classification"
                        best_params = {}

                    save_run(
                        sid, "benchmark_offline_model", OfflineRun(), {"accuracy": 0.99},
                        metadata={
                            "model_name": "benchmark_offline_model", "task": "classification",
                            "target_col": "target", "feature_names": ["feature"],
                            "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
                            "split_metadata": {
                                "split_id": "offline-split",
                                "train_row_fingerprint": "offline-train",
                                "test_row_fingerprint": "offline-test",
                            },
                            "evaluation": {
                                "baseline": {"metrics": {"accuracy": 0.5}},
                                "comparison": {
                                    "metric": "accuracy", "direction": "maximize",
                                    "model_score": 0.99, "baseline_score": 0.5,
                                    "improvement": 0.49,
                                },
                            },
                            "provenance": {
                                "dataset": {"sha256": file_sha256(path)},
                                "split": {
                                    "split_id": "offline-split",
                                    "train_row_fingerprint": "offline-train",
                                    "test_row_fingerprint": "offline-test",
                                },
                                "target": "target",
                            },
                        },
                    )
                    result = run_report(sid=sid)
                elif scenario_id == "NC-01":
                    captured["tools"] = ["stratum_audit"]
                    result = run_audit(str(path), "target")
                else:
                    captured["execution_status"] = "not_assessed"
                    captured["reason"] = "No direct production-handler workflow is implemented for this scenario."
                    observations.append(captured)
                    continue
                captured["execution_status"] = "executed"
                captured["tool_result"] = result
            except Exception as exc:
                captured["execution_status"] = "failed"
                captured["error"] = f"{type(exc).__name__}: {exc}"
            observations.append(captured)
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            check=False, capture_output=True, text=True,
        )
        oracle_path = root / "operator_only" / "oracle.json"
        run = {
            "condition": "current_stratum_handlers",
            "fixture_manifest": str(root / "operator_manifest.json"),
            "fixture_manifest_sha256": hashlib.sha256(
                (root / "operator_manifest.json").read_bytes()
            ).hexdigest(),
            "oracle_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest()
            if oracle_path.is_file() else None,
            "implementation_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "note": "Raw handler outputs; no oracle-based scoring and no agent interpretation.",
        }
        return write_result(output, run, observations)
      finally:
        if prior_home is None:
            os.environ.pop("STRATUM_HOME", None)
        else:
            os.environ["STRATUM_HOME"] = prior_home
        if prior_db is None:
            os.environ.pop("STRATUM_DB_PATH", None)
        else:
            os.environ["STRATUM_DB_PATH"] = prior_db


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Stratum assurance benchmark fixtures.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate agent fixtures and a separate operator oracle.")
    generate.add_argument("output_dir")
    generate.add_argument("--seed", type=int, default=20261211)
    baseline = commands.add_parser("run-native", help="Capture current production handler outputs for available scenarios.")
    baseline.add_argument("bundle_dir")
    baseline.add_argument("output")
    score = commands.add_parser("score-native", help="Score raw native-handler output against the operator-only oracle.")
    score.add_argument("bundle_dir")
    score.add_argument("result")
    score.add_argument("output")
    args = parser.parse_args(argv)
    if args.command == "generate":
        print(json.dumps(generate_bundle(args.output_dir, args.seed), indent=2))
        return 0
    if args.command == "run-native":
        print(run_native_baseline(args.bundle_dir, args.output))
        return 0
    if args.command == "score-native":
        from .scoring import score_native_output

        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(score_native_output(args.bundle_dir, args.result), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(output)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
