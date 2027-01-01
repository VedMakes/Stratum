import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from stratum.data.contracts import detect_datetime_columns
from stratum.data.profiler import run_profile
from stratum.provenance import artifact_record, environment_snapshot
from stratum.session import create_session, get_artifacts, save_artifact, save_run
from stratum.tools.tool_predict import run_predict
from stratum.tools.tool_report import run_report
from stratum.tools.tool_schema_check import run_schema_check
from stratum.tools.tool_status import RECENT_LIMIT, run_status

SENTINELS = ("Zelda", "zelda1@example.com", "5550001", "free-text")


@pytest.fixture
def people_csv(tmp_path):
    path = tmp_path / "people.csv"
    pd.DataFrame({
        "full_name": [f"Zelda{i % 3}" for i in range(40)],
        "contact": ["zelda1@example.com", "none"] * 20,
        "phone": [5550001 + i for i in range(40)],
        "note": [f"free-text {i}" for i in range(40)],
        "plan": ["basic", "pro"] * 20,
        "target": [0, 1] * 20,
    }).to_csv(path, index=False)
    return str(path)


def test_default_responses_withhold_personal_values(people_csv):
    profile = run_profile(people_csv, target="target")
    sid = profile["sid"]
    responses = [
        profile, run_status(sid=sid), run_status(sid=sid, detail=True), run_report(sid=sid),
        run_schema_check(people_csv, sid=sid),
    ]
    for response in responses:
        text = json.dumps(response, default=str)
        assert not [value for value in SENTINELS if value in text]

    columns = {item["name"]: item for item in profile["columns"]}
    assert {item["value"] for item in columns["plan"]["top_values"]} == {"basic", "pro"}
    assert columns["phone"]["values_withheld"] and columns["phone"]["n_unique"] == 40
    # The stored contract keeps the categories that schema checks compare against.
    stored = get_artifacts(sid, "data_contract")[-1]["metadata"]["contract"]
    assert stored["columns"]["plan"]["categories"] == ["basic", "pro"]

    shared = run_profile(people_csv, target="target", include_values=True)
    assert "Zelda" in json.dumps(shared)


def test_month_names_are_not_dates():
    frame = pd.DataFrame({
        "month": ["jan", "may", "aug"], "day": ["Monday", "Friday", "Sunday"],
        "when": ["2025-01-02", "2025-02-03", "2025-03-04"],
    })
    assert detect_datetime_columns(frame) == ["when"]


class Result:
    best_params = {}


def _save_model(tmp_path, labels, model_id="run_labels"):
    X = pd.DataFrame({"score": np.linspace(0, 1, 40)})
    y = np.where(X["score"] > .5, labels[1], labels[0])
    model = LogisticRegression(C=100).fit(X, y)
    path = tmp_path / f"{model_id}.joblib"
    joblib.dump(model, path)
    sid = create_session(str(tmp_path / "train.csv"), "target")
    save_run(sid, model_id, Result(), {"accuracy": .9}, metadata={
        "model_name": "logreg", "task": "classification", "feature_names": ["score"],
        "artifact_path": str(path),
        "provenance": {"schema_version": 1, "artifact": artifact_record(path),
                       "environment": environment_snapshot()},
    })
    data = tmp_path / "new.csv"
    pd.DataFrame({"id": range(50), "score": np.linspace(0, 1, 50)}).to_csv(data, index=False)
    return sid, model, str(data)


def test_status_stays_small_with_many_runs(tmp_path):
    sid, _, _ = _save_model(tmp_path, ["no", "yes"])
    for index in range(60):
        save_run(sid, f"run_{index}", Result(), {"accuracy": .5}, metadata={
            "feature_names": [f"column_{i}" for i in range(300)],
            "provenance": {"dataset": {"columns": {f"column_{i}": {} for i in range(300)}}},
        })
        save_artifact(sid, "audit", "x.csv", metadata={"blob": "x" * 5000})

    status = run_status(sid=sid)

    assert len(status["runs"]) == len(status["artifacts"]) == RECENT_LIMIT
    assert status["totals"] == {"runs": 61, "artifacts": 60}
    assert len(json.dumps(status)) < 60_000
    assert len(run_status(sid=sid, detail=True)["runs"]) == 61


def test_predict_reports_the_named_class_and_applies_a_threshold(tmp_path):
    _, model, data = _save_model(tmp_path, ["no", "yes"])
    expected = model.predict_proba(pd.read_csv(data)[["score"]])[:, 1]

    unnamed = run_predict("run_labels", data)
    assert unnamed["positive_label"] is None and unnamed["classes"] == ["no", "yes"]
    assert "positive_probability" not in unnamed["predictions"][0]

    output = tmp_path / "scored.csv"
    result = run_predict(
        "run_labels", data, output_path=str(output), positive_label="yes",
        threshold=.9, output_columns=["id"],
    )
    written = pd.read_csv(output)
    assert list(written.columns) == ["id", "prediction", "confidence", "positive_probability"]
    np.testing.assert_allclose(written["positive_probability"], expected)
    assert (written["prediction"] == np.where(expected >= .9, "yes", "no")).all()
    np.testing.assert_allclose(written["confidence"], np.where(expected >= .9, expected, 1 - expected))
    assert result["high_confidence_positives"] == int((expected >= .8).sum())
    assert len(result["predictions"]) == 10 and result["predictions_truncated"]

    assert "not one of" in run_predict("run_labels", data, positive_label="maybe")["error"]
    assert "positive_label" in run_predict("run_labels", data, threshold=.4)["error"]
    assert "error" in run_predict("run_labels", data, positive_label="yes", threshold=1.5)


def test_predict_overwrite_only_replaces_its_own_files(tmp_path):
    _, _, data = _save_model(tmp_path, [0, 1])
    output = tmp_path / "scored.csv"
    assert "error" not in run_predict("run_labels", data, output_path=str(output))
    assert "Refusing" in run_predict("run_labels", data, output_path=str(output))["error"]
    again = run_predict("run_labels", data, output_path=str(output), overwrite=True, output_columns=[])
    assert "error" not in again
    assert "id" not in pd.read_csv(output).columns

    precious = tmp_path / "precious.csv"
    precious.write_text("keep me")
    for path in (precious, data):
        before = open(path).read()
        assert "only replaces" in run_predict("run_labels", data, output_path=str(path), overwrite=True)["error"]
        assert open(path).read() == before
    assert not list(tmp_path.glob(".*.tmp"))
