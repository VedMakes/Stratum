import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from stratum.session import create_session, get_run
from stratum.data.splitter import run_split
from stratum.tools import tool_train
from stratum.tools.tool_join_check import run_join_check
from stratum.tools.tool_train import _baseline_evaluation


class FakeModel:
    def final_estimator(self, estimator):
        return estimator


class FakeEstimator:
    feature_importances_ = np.array([.6, .2, .2, 0, 0])

    def predict(self, X):
        return (np.asarray(X.iloc[:, 0]) > np.median(X.iloc[:, 0])).astype(int)


class FakeResult:
    task = "classification"
    model_name = "random_forest"
    best_params = {"n_estimators": 10}
    study = None
    model = FakeModel()
    estimator = FakeEstimator()
    feature_names = ["age", "spend", "segment", "customer_id", "leak"]

    def predict(self, X):
        return self.estimator.predict(X)

    def evaluate(self, X, y, positive_label=None):
        predictions = self.predict(X)
        return {
            "accuracy": float(accuracy_score(y, predictions)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
            "f1_weighted": float(f1_score(y, predictions, average="weighted")),
        }

    def get_feature_importance(self, X, y):
        return [
            {"name": name, "importance": float(value)}
            for name, value in zip(self.feature_names, self.estimator.feature_importances_)
        ]

    def save(self, path):
        path.write_bytes(b"model")
        return path

    def summarize_trials(self):
        return []

    def get_pipeline_spec(self):
        return {"steps": [{"name": "model", "class": "FakeEstimator"}]}


def test_train_uses_holdout_and_persists(binary_csv, monkeypatch, tmp_path):
    seen = {}

    def fake_train(task, model, X, y, **kwargs):
        seen.update(task=task, model=model, rows=len(X), kwargs=kwargs)
        return FakeResult()

    policy = type("Policy", (), {
        "task": "classification",
        "model": "random_forest",
        "preset": "fast",
        "n_trials": 10,
        "timeout": 180,
        "crossval": False,
        "to_dict": lambda self: {
            "task": self.task, "model": self.model, "preset": self.preset,
            "n_trials": self.n_trials, "timeout": self.timeout, "crossval": self.crossval,
        },
    })()
    monkeypatch.setattr(tool_train, "core_train", lambda: fake_train)
    monkeypatch.setattr(tool_train, "core_policy", lambda: lambda *args, **kwargs: policy)

    def capture_tracking(self, **kwargs):
        seen["tracking_manifest"] = kwargs["manifest"]
        return {"provider": "mlflow", "status": "skipped_disabled"}

    monkeypatch.setattr(tool_train.MLflowTrackingProvider, "log_run", capture_tracking)
    split = run_split(str(binary_csv), "target", mode="stratified")
    data = pd.read_csv(binary_csv)
    left_path, right_path = tmp_path / "join-left.csv", tmp_path / "join-right.csv"
    data.drop(columns="target").to_csv(left_path, index=False)
    data[["customer_id", "target"]].to_csv(right_path, index=False)
    join_check = run_join_check(
        str(left_path), str(right_path), "customer_id", target="target",
        output_file=str(binary_csv), sid=split["sid"],
    )
    assert join_check["output_binding"]["exact_match"] is True
    result = tool_train.run_train(
        str(binary_csv), "target", model="rf", task="auto",
        sid=split["sid"], split_id=split["split_id"], metric="f1", metric_direction="max",
        audit_mode="exploratory",
    )
    assert "error" not in result
    assert seen["rows"] == split["train_rows"] == 48
    assert seen["kwargs"]["n_trials"] == 10
    assert result["decision_tree_summary"]
    saved_run = get_run(result["model_id"])
    assert saved_run["metrics"] == result["metrics"]
    assert saved_run["split_metadata"]["split_id"] == split["split_id"]
    assert saved_run["split_metadata"]["strategy"] == "stratified"
    assert saved_run["evaluation"]["baseline"]["name"] == "prior_dummy"
    assert saved_run["evaluation"]["comparison"]["metric"] == "f1_weighted"
    assert saved_run["evaluation"]["comparison"]["selection_metric"] == "f1"
    assert seen["kwargs"]["metric"] == "f1"
    assert saved_run["training_policy"]["selection"]["metric"] == "f1"
    assert saved_run["training_policy"]["selection"]["direction"] == "maximize"
    assert saved_run["evaluation"]["operational"]["training_wall_seconds"] >= 0
    assert saved_run["evaluation"]["operational"]["inference_timing"]["median_ms_per_row"] >= 0
    provenance = saved_run["provenance"]
    assert provenance["schema_version"] == 3
    assert provenance["dataset"]["sha256"]
    assert provenance["dataset"]["frame_fingerprint"]
    assert provenance["dataset"]["columns"]["target"]["dtype"]
    assert provenance["feature_names"] == ["age", "spend", "segment", "customer_id", "leak"]
    assert provenance["artifact"]["sha256"]
    assert provenance["artifact"]["size_bytes"] > 0
    assert provenance["environment"]["python"]
    assert provenance["environment"]["selected_estimator"]["distribution"] == "scikit-learn"
    assert provenance["environment"]["selected_estimator"]["version"]
    assert seen["tracking_manifest"]["environment"] == provenance["environment"]
    assert "f1" in provenance["metric_definitions"]
    assert provenance["lineage"] == {
        "source_run_id": None,
        "parent_model_id": None,
        "parent_artifact_sha256": None,
        "decision_ids": [],
        "repository_snapshots": [],
        "join_checks": [{
            "artifact_id": provenance["lineage"]["join_checks"][0]["artifact_id"],
            "output_binding": join_check["output_binding"],
            "verdict": "risky",
            "issues": join_check["issues"],
            "source_states": [
                {"side": "left", "path": str(left_path.resolve()), "state": "unchanged"},
                {"side": "right", "path": str(right_path.resolve()), "state": "unchanged"},
            ],
        }],
    }
    assert "Holdout has only" in saved_run["evaluation"]["warnings"][0]

    internal = tool_train.run_train(
        str(binary_csv), "target", model="rf", task="auto", sid=split["sid"],
        audit_mode="exploratory",
    )
    assert "error" not in internal
    assert internal["split_metadata"]["split_id"] is None
    assert internal["split_metadata"]["strategy"] == "stratified"


def test_group_split_training_excludes_group_feature(tmp_path, monkeypatch):
    df = pd.DataFrame({
        "entity": [f"g{i}" for i in range(20) for _ in range(5)],
        "signal": [0, 1, 0, 1, 0] * 20,
        "target": [0, 1, 0, 1, 0] * 20,
    })
    path = tmp_path / "group_training.csv"
    df.to_csv(path, index=False)
    split = run_split(str(path), "target", mode="group", group_col="entity")
    observed = {}

    def fake_train(task, model, X, y, **kwargs):
        observed["columns"] = list(X.columns)
        observed["kwargs"] = kwargs
        return FakeResult()

    policy = type("Policy", (), {
        "task": "classification", "model": "random_forest", "preset": "fast",
        "n_trials": 10, "timeout": 180, "crossval": False,
        "to_dict": lambda self: {"task": self.task, "model": self.model},
    })()
    monkeypatch.setattr(tool_train, "core_train", lambda: fake_train)
    monkeypatch.setattr(tool_train, "core_policy", lambda: lambda *args, **kwargs: policy)

    result = tool_train.run_train(
        str(path), "target", sid=split["sid"], split_id=split["split_id"],
        audit_mode="exploratory",
    )

    assert "error" not in result
    assert observed["columns"] == ["signal"]
    assert observed["kwargs"]["crossval"] is True
    assert observed["kwargs"]["cv_splitter"].n_splits == 5
    assert len(observed["kwargs"]["cv_groups"]) == split["train_rows"]
    assert result["split_metadata"]["cv_strategy"] == "group_kfold"
    assert result["split_metadata"]["strategy"] == "group"


def test_temporal_training_uses_time_series_cv(tmp_path, monkeypatch):
    df = pd.DataFrame({
        "signal": [value * value % 17 for value in range(60)],
        "when": pd.date_range("2025-01-01", periods=60).astype(str),
        "target": [0, 1] * 30,
    })
    path = tmp_path / "temporal_training.csv"
    df.to_csv(path, index=False)
    split = run_split(str(path), "target", mode="temporal", time_col="when")
    observed = {}

    def fake_train(task, model, X, y, **kwargs):
        observed.update(kwargs)
        return FakeResult()

    policy = type("Policy", (), {
        "task": "classification", "model": "random_forest", "preset": "fast",
        "n_trials": 10, "timeout": 180, "crossval": False,
        "to_dict": lambda self: {"task": self.task, "model": self.model},
    })()
    monkeypatch.setattr(tool_train, "core_train", lambda: fake_train)
    monkeypatch.setattr(tool_train, "core_policy", lambda: lambda *args, **kwargs: policy)

    result = tool_train.run_train(
        str(path), "target", sid=split["sid"], split_id=split["split_id"]
    )

    assert "error" not in result
    assert observed["cv_splitter"].n_splits == 5
    assert observed["cv_groups"] is None
    assert result["split_metadata"]["cv_strategy"] == "time_series"


def test_timestamp_grouped_time_series_split_respects_order_ties_and_gap():
    from stratum.tools import split_common
    from stratum.tools.split_common import _TimestampGroupedTimeSeriesSplit
    import pytest

    times = pd.Series(pd.date_range("2025-01-01", periods=20).repeat(2))
    splitter = _TimestampGroupedTimeSeriesSplit(times, n_splits=3, gap_periods=1)
    folds = list(splitter.split(np.zeros((len(times), 1))))

    assert len(folds) == 3
    for train_idx, valid_idx in folds:
        train_times = times.iloc[train_idx]
        valid_times = times.iloc[valid_idx]
        assert train_times.max() < valid_times.min()
        assert not set(train_times).intersection(valid_times)
        assert len(train_idx) == len(set(train_idx))
    first_train, first_valid = folds[0]
    assert times.iloc[first_valid].min() - times.iloc[first_train].max() == pd.Timedelta(days=2)

    with pytest.raises(ValueError, match="invalid values"):
        split_common._ordered_time_values(pd.Series(["2025-01-01", "not-a-time"]), "when")
    with pytest.raises(ValueError, match="null values"):
        split_common._ordered_time_values(pd.Series(["2025-01-01", None]), "when")
    with pytest.raises(ValueError, match="boolean values"):
        split_common._ordered_time_values(pd.Series([True, False]), "when")
    with pytest.raises(ValueError, match="invalid values"):
        split_common._ordered_time_values(pd.Series([1.0, np.inf]), "when")
    with pytest.raises(ValueError, match="needs more than 2 unique training periods"):
        _TimestampGroupedTimeSeriesSplit(pd.Series(pd.date_range("2025-01-01", periods=2)), 2, 0)


def test_assurance_validation_plan_is_honored_for_predefined_split(tmp_path, monkeypatch):
    import asyncio

    from stratum.mcp_server import dispatch_tool
    from stratum.tools.tool_profile import run_profile

    period = np.repeat(np.arange(50), 2)
    rng = np.random.default_rng(8)
    df = pd.DataFrame({
        "signal": period,
        "snapshot_time": pd.to_datetime("2025-01-01") + pd.to_timedelta(period, unit="D"),
        "partition": np.where(period < 40, "train", "test"),
        "target": rng.integers(0, 2, size=len(period)),
    }).sample(frac=1, random_state=12).reset_index(drop=True)
    path = tmp_path / "predefined_temporal_cv.csv"
    df.to_csv(path, index=False)
    profile = run_profile(str(path), target="target")
    spec = {
        "experiment_id": "exp_temporal_cv", "version": 1,
        "objective": "Estimate the supplied outcome", "task": "classification",
        "target_column": "target", "row_unit": "one observed row",
        "prediction_time": "snapshot_time",
        "feature_availability": {"signal": {"state": "confirmed"}},
        "split_policy": {
            "strategy": "predefined", "split_col": "partition",
            "train_value": "train", "test_value": "test",
        },
        "primary_metric": "balanced_accuracy", "metric_direction": "maximize",
        "validation_plan": {
            "strategy": "time_series", "time_column": "snapshot_time",
            "n_splits": 3, "gap_periods": 1,
            "rationale": "Evaluate forward in time within the training period",
        },
    }
    planned = asyncio.run(dispatch_tool("stratum_assurance_plan", {
        "file": str(path), "sid": profile["sid"], "spec": spec,
    }))
    split = asyncio.run(dispatch_tool("stratum_split", {
        "file": str(path), "target": "target", "mode": "predefined",
        "split_col": "partition", "sid": profile["sid"],
    }))
    assessed = asyncio.run(dispatch_tool("stratum_assurance_assess", {
        "file": str(path), "sid": profile["sid"], "split_id": split["split_id"],
    }))
    assert planned["assessment_status"] == "planned"
    assert assessed["assessment_status"] == "ready_for_training", assessed
    assert assessed["checks"]["temporal_validation_protocol"]["status"] == "pass"

    observed = {}

    def fake_train(task, model, X, y, **kwargs):
        observed.update(X=X.copy(), kwargs=kwargs)
        return FakeResult()

    policy = type("Policy", (), {
        "task": "classification", "model": "random_forest", "preset": "fast",
        "n_trials": 3, "timeout": 30, "crossval": False,
        "to_dict": lambda self: {
            "task": self.task, "model": self.model, "preset": self.preset,
            "n_trials": self.n_trials, "timeout": self.timeout, "crossval": self.crossval,
        },
    })()
    monkeypatch.setattr(tool_train, "core_train", lambda: fake_train)
    monkeypatch.setattr(tool_train, "core_policy", lambda: lambda *args, **kwargs: policy)
    monkeypatch.setattr(
        tool_train.MLflowTrackingProvider, "log_run",
        lambda self, **kwargs: {"provider": "mlflow", "status": "skipped_disabled"},
    )

    result = tool_train.run_train(
        str(path), "target", sid=profile["sid"], split_id=split["split_id"],
    )

    assert "error" not in result, result
    assert observed["X"]["signal"].tolist() == np.repeat(np.arange(40), 2).tolist()
    cv = observed["kwargs"]["cv_splitter"]
    assert cv.get_n_splits() == 3
    assert observed["kwargs"]["crossval"] is True
    for train_idx, valid_idx in cv.split(observed["X"]):
        train_times = cv._ordered_times.iloc[train_idx]
        valid_times = cv._ordered_times.iloc[valid_idx]
        assert train_times.max() < valid_times.min()
        assert not set(train_times).intersection(valid_times)
    assert result["split_metadata"]["cv_strategy"] == "time_series_grouped_by_timestamp"
    assert result["split_metadata"]["cv_order_column"] == "snapshot_time"
    assert result["split_metadata"]["cv_gap_periods"] == 1
    saved = get_run(result["model_id"])
    assert saved["training_policy"]["validation_plan"] == spec["validation_plan"]
    assert saved["training_policy"]["selection"]["cross_validation_enabled"] is True


def test_core_policy_defaults():
    import pandas as pd
    from stratum.ml.policy import resolve_training_policy

    classification = resolve_training_policy(pd.Series([0, 1, 0]), 100)
    regression = resolve_training_policy(pd.Series(np.linspace(0, 1, 30)), 100)
    assert classification.model == "logistic_regression"
    assert regression.model == "random_forest"


def test_large_auto_policy_prefers_available_boosters_then_core_model(monkeypatch):
    from stratum.ml import policy

    installed = {"random_forest"}
    monkeypatch.setattr(policy, "_model_is_installed", lambda name: name in installed)
    assert policy.select_auto_model("classification", 10_000) == "random_forest"

    installed.add("xgboost")
    assert policy.select_auto_model("classification", 10_000) == "xgboost"

    installed.add("lightgbm")
    assert policy.select_auto_model("classification", 10_000) == "lightgbm"


def test_regression_baseline_uses_mean_and_reports_directional_improvement():
    evaluation = _baseline_evaluation(
        "regression",
        pd.Series([0.0, 2.0, 4.0, 6.0]),
        pd.Series([1.0, 1.0, 5.0]),
        {"rmse": .5, "mae": .4},
    )

    assert evaluation["baseline"]["name"] == "mean_dummy"
    assert evaluation["baseline"]["metrics"]["rmse"] == 2.0
    assert evaluation["comparison"]["direction"] == "minimize"
    assert evaluation["comparison"]["improvement"] == 1.5
    assert evaluation["comparison"]["model_beats_baseline"] is True


def test_classification_baseline_warns_for_missing_or_rare_holdout_classes():
    evaluation = _baseline_evaluation(
        "classification", pd.Series([0] * 20 + [1] * 5), pd.Series([0] * 10 + [1]),
        {"accuracy": .9, "f1_weighted": .9},
    )

    assert any("fewer than 5 rows" in warning for warning in evaluation["warnings"])


def test_baseline_comparison_uses_selected_metric_without_substitution():
    evaluation = _baseline_evaluation(
        "classification",
        pd.Series([0] * 80 + [1] * 20),
        pd.Series([0] * 40 + [1] * 10),
        {"accuracy": .9, "f1_weighted": .88, "balanced_accuracy": .78},
        selection_metric="balanced_accuracy",
        selection_direction="maximize",
    )

    assert evaluation["comparison"]["metric"] == "balanced_accuracy"
    assert evaluation["comparison"]["model_score"] == .78
    assert evaluation["comparison"]["baseline_score"] == .5

    unavailable = _baseline_evaluation(
        "classification",
        pd.Series([0] * 80 + [1] * 20),
        pd.Series([0] * 40 + [1] * 10),
        {"accuracy": .9, "f1_weighted": .88},
        selection_metric="roc_auc",
        selection_direction="maximize",
    )
    assert unavailable["comparison"]["status"] == "not_assessed"
    assert "improvement" not in unavailable["comparison"]


def test_baseline_comparison_computes_dynamic_scorer_on_both_models():
    from sklearn.metrics import f1_score

    y_train = pd.Series([0] * 60 + [1] * 20)
    y_test = pd.Series([0, 0, 0, 1, 1, 1])
    predictions = np.array([0, 0, 1, 0, 1, 1])
    model_macro_f1 = f1_score(y_test, predictions, average="macro")
    evaluation = _baseline_evaluation(
        "classification", y_train, y_test,
        {"f1_macro": model_macro_f1},
        selection_metric="f1_macro", selection_direction="maximize",
    )

    expected_baseline = f1_score(y_test, np.zeros(len(y_test), dtype=int), average="macro")
    assert evaluation["comparison"]["metric"] == "f1_macro"
    assert evaluation["comparison"]["model_score"] == model_macro_f1
    assert evaluation["comparison"]["baseline_score"] == expected_baseline


def test_dynamic_metric_persists_optuna_direction(binary_csv):
    from stratum.session import get_run

    result = tool_train.run_train(
        str(binary_csv), "target", model="logistic_regression",
        task="classification", metric="f1_macro", n_trials=1, timeout=30,
        search_space={"C": {"type": "float", "low": 0.1, "high": 1.0}},
        audit_mode="exploratory",
    )
    assert "error" not in result, result
    saved = get_run(result["model_id"])
    assert saved["training_policy"]["selection"]["direction"] == "maximize"
    assert saved["evaluation"]["comparison"]["direction"] == "maximize"
    comparison = saved["evaluation"]["comparison"]
    assert comparison["improvement"] == comparison["model_score"] - comparison["baseline_score"]


def test_high_confidence_audit_flag_requires_review_or_feature_exclusion(binary_csv):
    from stratum.session import save_flag
    from stratum.tools.tool_decisions import run_resolve_flag
    from stratum.tools.tool_decisions import run_next_action
    from stratum.tools.tool_status import run_status

    split = run_split(str(binary_csv), "target", mode="stratified")
    sid = split["sid"]
    flag_id = save_flag(sid, {
        "flag_type": "id_col", "column": "customer_id", "confidence": .99,
        "reasoning": "ID-like feature needs review.",
    })
    blocked = tool_train.run_train(
        str(binary_csv), "target", sid=sid, split_id=split["split_id"],
        audit_mode="exploratory",
    )
    assert blocked["blocked_flags"][0]["flag_id"] == flag_id
    assert run_status(sid=sid)["pending_flags"][0]["flag_id"] == flag_id
    assert run_next_action(sid=sid)["recommended_action"] == "review_audit_flags"
    assert "error" in run_resolve_flag(sid, flag_id, "approved", "")
    reviewed = run_resolve_flag(sid, flag_id, "approved", "Exclude this ID from model inputs.")
    assert reviewed["flag"]["status"] == "approved"
    still_blocked = tool_train.run_train(
        str(binary_csv), "target", sid=sid, split_id=split["split_id"],
        audit_mode="exploratory",
    )
    assert still_blocked["blocked_flags"][0]["flag_id"] == flag_id
    trained = tool_train.run_train(
        str(binary_csv), "target", sid=sid, split_id=split["split_id"],
        model="logistic_regression", n_trials=1, timeout=30,
        exclude_features=["customer_id"], audit_mode="exploratory",
    )
    assert "error" not in trained, trained
    assert "customer_id" not in trained["provenance"]["feature_names"]
    assert trained["training_policy"]["audit"]["status"] == "not_assessed"
    assert trained["training_policy"]["audit"]["excluded_features"] == ["customer_id"]
    assert flag_id in trained["training_policy"]["audit"]["reviewed_flag_ids"]
    assert any("audit was not assessed" in warning for warning in trained["evaluation"]["warnings"])


def test_default_training_audits_and_blocks_strong_leakage(binary_csv):
    from stratum.session import get_artifacts, get_session_runs

    result = tool_train.run_train(
        str(binary_csv), "target", model="logistic_regression", n_trials=1,
    )

    assert result["recommended_action"] == "review_flags_or_exclude_features"
    assert any(flag["flag_type"] == "leakage" for flag in result["blocked_flags"])
    assert get_artifacts(result["sid"], kind="audit")
    assert get_session_runs(result["sid"]) == []


def test_inference_timing_reports_method_and_batch_context():
    from stratum.tools.eval_common import inference_timing

    X = pd.DataFrame({"x": range(4)})
    result = inference_timing(lambda frame: frame["x"].to_numpy(), X, repeats=2)

    assert result["rows_per_batch"] == 4
    assert result["repeats"] == 2
    assert result["median_batch_seconds"] >= 0
    assert "hardware" in result["method"]


def test_direct_training_call_is_blocked_by_pending_domain_decision(binary_csv, monkeypatch):
    from stratum.session import create_decision, resolve_decision

    sid = create_session(str(binary_csv), "target")
    decision_id = create_decision(
        sid,
        "temporal_availability",
        "Was the date available before prediction?",
        "Post-outcome values can leak the target.",
        options=["available_before_prediction", "post_outcome", "unknown"],
        safe_answers=["available_before_prediction"],
        blocking=True,
    )
    monkeypatch.setattr(
        tool_train,
        "core_policy",
        lambda: (_ for _ in ()).throw(AssertionError("training policy must not run")),
    )

    result = tool_train.run_train(str(binary_csv), "target", sid=sid)

    assert result["recommended_action"] == "ask_user"
    assert result["blocked_decisions"][0]["status"] == "pending"

    resolve_decision(decision_id, "unknown")
    result = tool_train.run_train(str(binary_csv), "target", sid=sid)

    assert result["recommended_action"] == "ask_user"
    assert result["blocked_decisions"][0]["answer"] == "unknown"


def test_training_rejects_modified_saved_split(binary_csv):
    split = run_split(str(binary_csv), "target", mode="stratified")
    with open(split["train_path"], "a", encoding="utf-8") as output:
        output.write("0,0,changed,changed,0,0\n")
    result = tool_train.run_train(
        str(binary_csv), "target", sid=split["sid"], split_id=split["split_id"]
    )

    assert "Saved training split changed" in result["error"]
