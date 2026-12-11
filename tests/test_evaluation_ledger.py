import asyncio

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier

from stratum.data.splitter import file_sha256, rowset_fingerprint
from stratum.mcp_server import dispatch_tool
from stratum.provenance import artifact_record
from stratum.session import create_session, get_evaluation_uses, save_run


def test_evaluation_fingerprint_is_order_and_index_independent():
    first = pd.DataFrame({"feature": [2, 1], "target": [1, 0]}, index=[8, 4])
    reordered = first.iloc[::-1].reset_index(drop=True)
    assert rowset_fingerprint(first) == rowset_fingerprint(reordered)
    assert rowset_fingerprint(first) != rowset_fingerprint(first.assign(target=[0, 1]))


def _save_model(sid, model_id, artifact_path, dataset_path):
    model = DummyClassifier(strategy="most_frequent")
    train = pd.read_csv(dataset_path)
    model.fit(train[["feature"]], train["target"])
    joblib.dump(model, artifact_path)
    save_run(sid, model_id, None, {"accuracy": .5}, metadata={
        "model_name": "dummy", "task": "classification", "target_col": "target",
        "feature_names": ["feature"], "best_params": {}, "top_features": [],
        "training_policy": {"selection": {"metric": "accuracy", "direction": "maximize"}},
        "artifact_path": str(artifact_path),
        "provenance": {
            "schema_version": 2, "target": "target",
            "dataset": {"sha256": file_sha256(dataset_path)},
            "artifact": artifact_record(artifact_path),
        },
    })


def test_final_evaluation_requires_frozen_unused_data_and_is_single_use(tmp_path):
    training = tmp_path / "training.csv"
    validation_used = tmp_path / "validation_used.csv"
    final = tmp_path / "final.csv"
    pd.DataFrame({"feature": [-2.0, -1.0, 1.0, 2.0], "target": [0, 0, 1, 1]}).to_csv(training, index=False)
    pd.DataFrame({"feature": [-5.0, 5.0], "target": [0, 1]}).to_csv(validation_used, index=False)
    pd.DataFrame({"feature": [-7.0, 7.0], "target": [0, 1]}).to_csv(final, index=False)
    sid = create_session(str(training), "target")
    _save_model(sid, "candidate_a", tmp_path / "candidate_a.joblib", training)
    _save_model(sid, "candidate_b", tmp_path / "candidate_b.joblib", training)

    frozen = asyncio.run(dispatch_tool("stratum_freeze_candidate", {
        "model_id": "candidate_a", "sid": sid,
    }))
    assert frozen["status"] == "frozen"
    selected = asyncio.run(dispatch_tool("stratum_validate", {
        "model_id": "candidate_a", "file": str(validation_used), "purpose": "validation",
    }))
    assert selected["evaluation_use"]["purpose"] == "validation"
    relabeled_final = asyncio.run(dispatch_tool("stratum_validate", {
        "model_id": "candidate_a", "file": str(validation_used), "purpose": "final",
    }))
    assert "already used" in relabeled_final["error"]

    second_freeze = asyncio.run(dispatch_tool("stratum_freeze_candidate", {
        "model_id": "candidate_b", "sid": sid,
    }))
    assert second_freeze["status"] == "frozen"
    final_result = asyncio.run(dispatch_tool("stratum_validate", {
        "model_id": "candidate_b", "file": str(final), "purpose": "final",
    }))
    assert "error" not in final_result
    assert final_result["evaluation_use"]["purpose"] == "final"
    reused_final = asyncio.run(dispatch_tool("stratum_validate", {
        "model_id": "candidate_b", "file": str(final), "purpose": "final",
    }))
    assert "already used" in reused_final["error"]
    uses = get_evaluation_uses(sid)
    assert [item["purpose"] for item in uses] == ["validation", "final"]
    assert all(item["status"] == "completed" for item in uses)
    status = asyncio.run(dispatch_tool("stratum_status", {"sid": sid}))
    report = asyncio.run(dispatch_tool("stratum_report", {"sid": sid}))
    assert len(status["evaluation_uses"]) == 2
    assert len(status["candidate_freezes"]) == 2
    assert len(report["evaluation_uses"]) == 2
    from stratum.html_report import render_report_html

    rendered = render_report_html(report)
    assert "Evaluation and candidate usage" in rendered
    assert all(use["use_id"] in rendered for use in report["evaluation_uses"])
    assert all(freeze["freeze_id"] in rendered for freeze in report["candidate_freezes"])
    assert "Artifact index" in rendered
    assert all(artifact["artifact_id"] in rendered for artifact in report["artifacts"])
