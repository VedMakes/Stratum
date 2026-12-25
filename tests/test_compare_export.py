import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from stratum.session import create_decision, create_session, save_run
from stratum.tools.tool_compare import run_compare
from stratum.tools.tool_export import run_export


class Result:
    model_name = "random_forest"
    task = "classification"
    best_params = {"n_estimators": 10}


def _save(sid, model_id, accuracy, dataset_sha="sha256:dataset", test_fingerprint="holdout:1"):
    save_run(sid, model_id, Result(), {
        "accuracy": accuracy, "per_class": {"1": {"f1": accuracy}},
    }, metadata={
        "model_name": "random_forest", "task": "classification",
        "best_params": {"n_estimators": 10}, "top_features": [{"name": "x", "importance": 1}],
        "feature_names": ["x"], "feature_dtypes": {"x": "float64"},
        "preprocessing": {"steps": [{"name": "model", "class": "RandomForestClassifier"}]},
        "target_col": "target", "artifact_path": f"/tmp/{model_id}.joblib",
        "split_metadata": {"train_row_fingerprint": "train:1", "test_row_fingerprint": test_fingerprint},
        "provenance": {"dataset": {"sha256": dataset_sha}, "target": "target"},
    })


def test_compare_and_export(tmp_path):
    sid = create_session("/tmp/data.csv", "target")
    _save(sid, "a", .7)
    _save(sid, "b", .8)
    comparison = run_compare("a", "b")
    assert comparison["winner"] == "b"
    assert comparison["metric_delta"]["accuracy"] == pytest.approx(.1)
    assert "per_class" not in comparison["metric_delta"]
    assert comparison["tradeoffs"]["a"]["feature_count"] == 1
    assert "not a combined score" in comparison["tradeoffs"]["note"]
    output = tmp_path / "export.py"
    exported = run_export("b", str(output))
    assert Path(exported["script_path"]).exists()
    assert exported["script"].lower().count("stratum") == 1  # only the import below
    assert "sep=None, engine=\"python\"" in exported["script"]
    assert "from stratum.ml import train" in exported["script"]

    data = tmp_path / "data.csv"
    pd.DataFrame({
        "x": list(range(20)),
        "target": [0] * 10 + [1] * 10,
    }).to_csv(data, index=False, sep=";")
    spec = importlib.util.spec_from_file_location("generated_export", output)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model_path = tmp_path / "retrained.joblib"
    module.main(str(data), str(model_path))
    assert model_path.exists()


def test_compare_honors_persisted_selection_metric():
    sid = create_session("/tmp/selected-metric.csv", "target")
    save_run(sid, "accuracy_choice", Result(), {"accuracy": .9, "f1_weighted": .4}, metadata={
        "model_name": "random_forest", "task": "classification",
        "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
        "top_features": [], "best_params": {}, "target_col": "target",
        "split_metadata": {"train_row_fingerprint": "same_train", "test_row_fingerprint": "same_holdout"},
        "provenance": {"dataset": {"sha256": "same_dataset"}, "target": "target"},
    })
    save_run(sid, "f1_choice", Result(), {"accuracy": .7, "f1_weighted": .8}, metadata={
        "model_name": "random_forest", "task": "classification",
        "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
        "top_features": [], "best_params": {}, "target_col": "target",
        "split_metadata": {"train_row_fingerprint": "same_train", "test_row_fingerprint": "same_holdout"},
        "provenance": {"dataset": {"sha256": "same_dataset"}, "target": "target"},
    })

    comparison = run_compare("accuracy_choice", "f1_choice")

    assert comparison["winner"] == "a"
    assert "accuracy" in comparison["narrative"]


def test_compare_refuses_winner_for_different_dataset_or_holdout():
    sid = create_session("/tmp/incompatible.csv", "target")
    _save(sid, "same_scope", .7)
    _save(sid, "different_data", .9, dataset_sha="sha256:other")
    _save(sid, "different_holdout", .95, test_fingerprint="holdout:other")

    different_data = run_compare("same_scope", "different_data")
    different_holdout = run_compare("same_scope", "different_holdout")

    assert different_data["winner"] is None
    assert different_data["metric_delta"] is None
    assert different_data["comparability"]["same_dataset"] is False
    assert different_holdout["winner"] is None
    assert different_holdout["comparability"]["same_holdout"] is False


def test_compare_does_not_substitute_missing_selected_metric():
    from stratum.tools.tool_status import _primary_metric

    sid = create_session("/tmp/missing-metric.csv", "target")
    for model_id in ("missing_a", "missing_b"):
        save_run(sid, model_id, Result(), {"accuracy": .9}, metadata={
            "task": "classification", "target_col": "target",
            "training_policy": {"selection": {"metric": "f1_macro", "direction": "maximize"}},
            "split_metadata": {"test_row_fingerprint": "same"},
            "provenance": {"dataset": {"sha256": "same"}},
        })
    result = run_compare("missing_a", "missing_b")
    assert result["winner"] is None
    assert "selected_metric_unavailable" in result["comparability"]["reasons"]
    assert _primary_metric({
        "metrics": {"accuracy": .9},
        "training_policy": {"selection": {"metric": "f1_macro", "direction": "maximize"}},
    }) == ("f1_macro", None, "maximize")


def test_compare_requires_training_partition_identity():
    sid = create_session("/tmp/partition-identity.csv", "target")
    _save(sid, "partition_a", .7)
    _save(sid, "partition_b", .8)
    comparison = run_compare("partition_a", "partition_b")
    assert comparison["comparability"]["same_training_partition"] is True

    from stratum.session import get_run
    from stratum.tools.tool_compare import _comparability, _primary

    a, b = get_run("partition_a"), get_run("partition_b")
    b["split_metadata"].pop("train_row_fingerprint")
    metric_a, _, direction_a = _primary(a)
    metric_b, _, direction_b = _primary(b)
    result = _comparability(a, b, metric_a, metric_b, direction_a, direction_b)
    assert result["comparable"] is False
    assert result["same_training_partition"] is False


def test_export_is_blocked_by_unresolved_domain_decision(tmp_path):
    sid = create_session("/tmp/data.csv", "target")
    _save(sid, "blocked_export", .8)
    create_decision(
        sid,
        "temporal_availability",
        "Was the date available before prediction?",
        "Post-outcome values can leak the target.",
        options=["available_before_prediction", "post_outcome", "unknown"],
        safe_answers=["available_before_prediction"],
        blocking=True,
    )

    result = run_export("blocked_export")

    assert result["recommended_action"] == "ask_user"
    assert result["blocked_decisions"]
