import joblib
import numpy as np
import pandas as pd

from stratum.session import (
    create_session,
    create_decision,
    resolve_flag,
    save_artifact,
    save_flag,
    save_run,
)
from stratum.provenance import artifact_record, environment_snapshot
from stratum.tools.tool_predict import run_predict
from stratum.tools.tool_report import run_report
from stratum.tools.tool_status import _best_run, _primary_metric, run_status


class TinyClassifier:
    classes_ = np.array([0, 1])

    def predict(self, X):
        return (np.asarray(X["score"]) > .5).astype(int)

    def predict_proba(self, X):
        positive = np.asarray(X["score"], dtype=float)
        return np.column_stack([1 - positive, positive])


class Result:
    model_name = "tiny"
    task = "classification"
    best_params = {}


def test_status_ranks_runs_by_latest_saved_selection_objective():
    accuracy_run = {
        "metrics": {"accuracy": .95, "f1_weighted": .4},
        "task": "classification",
        "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
    }
    f1_run = {
        "metrics": {"accuracy": .7, "f1_weighted": .8},
        "task": "classification",
        "training_policy": {"selection": {"metric": "f1", "direction": "maximize"}},
    }
    balanced_accuracy_run = {
        "metrics": {"accuracy": .9, "balanced_accuracy": .71},
        "task": "classification",
        "training_policy": {
            "selection": {"metric": "balanced_accuracy", "direction": "maximize"}
        },
    }

    assert _primary_metric(f1_run) == ("f1_weighted", .8, "maximize")
    assert _primary_metric(balanced_accuracy_run) == ("balanced_accuracy", .71, "maximize")
    assert _best_run([accuracy_run, f1_run]) is None


def _save_model_run(tmp_path, sid, model_id, accuracy, evaluation=None):
    artifact_path = tmp_path / f"{model_id}.joblib"
    joblib.dump(TinyClassifier(), artifact_path)
    save_run(sid, model_id, Result(), {"accuracy": accuracy}, metadata={
        "model_name": "tiny",
        "task": "classification",
        "evaluation": evaluation or {},
        "feature_names": ["score"],
        "feature_dtypes": {"score": "float64"},
        "artifact_path": str(artifact_path),
        "provenance": {
            "schema_version": 1,
            "artifact": artifact_record(artifact_path),
            "environment": environment_snapshot(),
        },
        "split_metadata": {"split_id": "split_saved", "strategy": "group"},
    })
    return artifact_path


def test_best_run_requires_same_evaluation_scope():
    from copy import deepcopy

    first = {
        "model_id": "first", "metrics": {"accuracy": .9},
        "task": "classification", "target_col": "target",
        "provenance": {"dataset": {"sha256": "dataset"}},
        "split_metadata": {"train_row_fingerprint": "train", "test_row_fingerprint": "test"},
        "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
    }
    second = deepcopy(first)
    second["model_id"] = "second"
    second["metrics"]["accuracy"] = .7
    assert _best_run([first, second]) is first
    second["split_metadata"]["test_row_fingerprint"] = "future-test"
    assert _best_run([first, second]) is None


def test_ranking_normalizes_old_directions_and_withholds_invalid_scores():
    from stratum.tools.tool_compare import _primary

    for resolve in (_primary, _primary_metric):
        run = {
            "metrics": {"f1_macro": .7}, "task": "classification",
            "training_policy": {"selection": {"metric": "f1_macro", "direction": "2"}},
        }
        assert resolve(run) == ("f1_macro", .7, "maximize")
        run["training_policy"]["selection"]["direction"] = "unknown"
        assert resolve(run)[1] is None
        run["training_policy"]["selection"]["direction"] = "maximize"
        for value in (None, "invalid", True, float("nan"), float("inf"), -float("inf")):
            run["metrics"]["f1_macro"] = value
            assert resolve(run)[1] is None
            assert _best_run([run]) is None


def test_predict_scores_rows_and_writes_output(tmp_path):
    sid = create_session(str(tmp_path / "train.csv"), "target")
    _save_model_run(tmp_path, sid, "run_predict", .8)
    data = tmp_path / "new.csv"
    pd.DataFrame({"score": [.2, .91, .73]}).to_csv(data, index=False)
    output = tmp_path / "predictions.csv"

    result = run_predict("run_predict", str(data), output_path=str(output), sid=sid)

    assert result["rows_scored"] == 3
    assert result["class_distribution"] == {"1": 2, "0": 1}
    assert result["high_confidence_positives"] == 1
    assert result["predictions"][1] == {
        "row_index": 1, "prediction": 1, "confidence": .91, "positive_probability": .91
    }
    assert output.exists()
    written = pd.read_csv(output)
    assert list(written["prediction"]) == [0, 1, 1]


def test_predict_requires_trained_features(tmp_path):
    sid = create_session(str(tmp_path / "train.csv"), "target")
    _save_model_run(tmp_path, sid, "run_missing", .8)
    data = tmp_path / "bad.csv"
    pd.DataFrame({"other": [1]}).to_csv(data, index=False)

    result = run_predict("run_missing", str(data))

    assert "missing required feature columns" in result["error"]


def test_predict_refuses_artifact_checksum_mismatch_before_deserialization(tmp_path, monkeypatch):
    sid = create_session(str(tmp_path / "train.csv"), "target")
    artifact = _save_model_run(tmp_path, sid, "run_tampered", .8)
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    data = tmp_path / "new.csv"
    pd.DataFrame({"score": [.2]}).to_csv(data, index=False)
    monkeypatch.setattr(
        "stratum.tools.tool_predict.joblib.load",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not deserialize")),
    )

    result = run_predict("run_tampered", str(data), sid=sid)

    assert "checksum mismatch" in result["error"]


def test_predict_is_blocked_by_unresolved_domain_decision(tmp_path):
    sid = create_session(str(tmp_path / "train.csv"), "target")
    _save_model_run(tmp_path, sid, "run_blocked", .8)
    create_decision(
        sid,
        "temporal_availability",
        "Was the date available before prediction?",
        "Post-outcome values can leak the target.",
        options=["available_before_prediction", "post_outcome", "unknown"],
        safe_answers=["available_before_prediction"],
        blocking=True,
    )
    data = tmp_path / "new.csv"
    pd.DataFrame({"score": [.2]}).to_csv(data, index=False)

    result = run_predict("run_blocked", str(data), sid=sid)

    assert result["recommended_action"] == "ask_user"
    assert result["blocked_decisions"]


def test_status_summarises_session_by_sid_or_file(tmp_path):
    dataset = tmp_path / "train.csv"
    dataset.write_text("score,target\n.1,0\n.9,1\n", encoding="utf-8")
    sid = create_session(str(dataset.resolve()), "target")
    flag_id = save_flag(sid, {
        "flag_type": "leakage", "column": "paid_date",
        "confidence": .9, "reasoning": "Looks post-outcome.",
    })
    assert resolve_flag(flag_id, "rejected", "recorded at signup")
    _save_model_run(tmp_path, sid, "baseline", .71)
    _save_model_run(tmp_path, sid, "best", .84)
    save_artifact(
        sid,
        "engineered_csv",
        str(tmp_path / "engineered.csv"),
        metadata={"features": ["support_tickets_per_month", "days_since_last_login"]},
    )

    by_sid = run_status(sid=sid)
    by_file = run_status(file=str(dataset))

    assert by_file["sid"] == sid
    assert by_sid["best_model"] is None
    assert by_sid["current_metric"] is None
    assert by_sid["runs"][-1]["split_strategy"] == "group"
    assert by_sid["current_score"] is None
    assert by_sid["improvement"] is None
    assert len(by_sid["comparison_groups"]) == 2
    assert by_sid["engineered_features"] == [
        "support_tickets_per_month", "days_since_last_login"
    ]
    assert by_sid["resolved_flags"][0]["user_comment"] == "recorded at signup"


def test_status_missing_session_explains_how_to_start(tmp_path):
    result = run_status(file=str(tmp_path / "new.csv"))

    assert "Session not found" in result["error"]
    assert "stratum_profile" in result["next_step"]
    assert "does not create sessions" in result["next_step"]


def test_status_uses_training_evaluation_baseline_for_single_run(tmp_path):
    sid = create_session(str(tmp_path / "train.csv"), "target")
    evaluation = {
        "baseline": {"name": "prior_dummy", "metrics": {"accuracy": .57}},
    }
    _save_model_run(tmp_path, sid, "run_with_baseline", .86, evaluation=evaluation)

    status = run_status(sid=sid)

    assert status["best_model"] == "run_with_baseline"
    assert status["current_score"] == .86
    assert status["baseline_score"] == .57
    assert round(status["improvement"], 2) == .29
    assert status["baseline_source"] == "evaluation_baseline"
    report = run_report(sid=sid)
    assert report["baseline_score"] == .57
    assert report["baseline_source"] == "evaluation_baseline"


def test_primary_metric_of_an_old_regression_run_keeps_its_own_direction():
    from stratum.scoring import primary_metric

    assert primary_metric({"task": "regression", "metrics": {"r2": .8}}) == ("r2", .8, "maximize")
    assert primary_metric({"task": "regression", "metrics": {"r2": .8, "mae": 2}}) == ("mae", 2.0, "minimize")
