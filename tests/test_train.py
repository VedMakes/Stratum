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

    def evaluate(self, X, y):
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
        str(binary_csv), "target", model="rf", task="auto", sid=split["sid"]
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
        str(path), "target", sid=split["sid"], split_id=split["split_id"]
    )

    assert "error" not in result
    assert observed["columns"] == ["signal"]
    assert observed["kwargs"]["crossval"] is False
    assert observed["kwargs"]["cv_splitter"].n_splits == 5
    assert len(observed["kwargs"]["cv_groups"]) == split["train_rows"]
    assert result["split_metadata"]["cv_strategy"] == "group_kfold"
    assert result["split_metadata"]["strategy"] == "group"


def test_temporal_training_uses_time_series_cv(tmp_path, monkeypatch):
    df = pd.DataFrame({
        "signal": range(60),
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


def test_core_policy_defaults():
    import pandas as pd
    from MLProj.policy import resolve_training_policy

    classification = resolve_training_policy(pd.Series([0, 1, 0]), 100)
    regression = resolve_training_policy(pd.Series(np.linspace(0, 1, 30)), 100)
    assert classification.model == "logistic_regression"
    assert regression.model == "random_forest"


def test_large_auto_policy_prefers_available_boosters_then_core_model(monkeypatch):
    from MLProj import policy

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
