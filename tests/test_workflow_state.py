import numpy as np
import pandas as pd
import pytest

from stratum.data.splitter import run_split
from stratum.session import get_session
from stratum.tools.tool_audit import run_audit
from stratum.tools.tool_assurance import run_assurance_assess, run_assurance_plan
from stratum.tools.tool_decisions import run_next_action
from stratum.tools.tool_profile import run_profile
from stratum.tools.tool_status import run_sessions
from stratum.tools.tool_train import run_train


@pytest.fixture
def clean_csv(tmp_path):
    rng = np.random.default_rng(3)
    path = tmp_path / "clean.csv"
    pd.DataFrame({
        "a": rng.normal(size=100), "b": rng.normal(size=100), "target": np.tile([0, 1], 50),
    }).to_csv(path, index=False)
    return str(path)


def test_profile_reuses_only_a_compatible_session(clean_csv):
    first = run_profile(clean_csv)
    again = run_profile(clean_csv, target="target")
    other_target = run_profile(clean_csv, target="a")
    separate = run_profile(clean_csv, target="target", new_session=True)

    assert again["sid"] == first["sid"] and again["session_reused"]
    assert get_session(first["sid"])["target_col"] == "target"
    assert other_target["sid"] != first["sid"] and not other_target["session_reused"]
    assert separate["sid"] not in {first["sid"], other_target["sid"]}
    assert "error" in run_profile(clean_csv, sid=first["sid"], new_session=True)

    listed = run_sessions(limit=2)["sessions"]
    assert [item["sid"] for item in listed] == [separate["sid"], other_target["sid"]]
    assert listed[0]["run_count"] == 0
    assert "error" in run_sessions(limit=0)


def test_next_action_follows_the_exploratory_workflow(clean_csv):
    sid = run_profile(clean_csv)["sid"]
    step = run_next_action(sid=sid)
    assert step["next_call"]["choose"] == ["target"]
    assert not {"train", "validate", "predict", "export"} & set(step["safe_actions"])

    run_profile(clean_csv, target="target")
    assert run_next_action(sid=sid)["next_call"]["tool"] == "stratum_audit"
    run_audit(clean_csv, "target", sid=sid)
    assert run_next_action(sid=sid)["next_call"]["tool"] == "stratum_split"
    split_id = run_split(clean_csv, "target", sid=sid)["split_id"]
    call = run_next_action(sid=sid)["next_call"]
    assert call["tool"] == "stratum_train" and call["arguments"]["split_id"] == split_id

    run = run_train(**call["arguments"], model="logistic_regression", n_trials=1)
    after = run_next_action(sid=sid)
    assert after["next_call"]["arguments"]["model_id"] == run["model_id"]
    assert {"validate", "predict", "export"} <= set(after["safe_actions"])


def test_next_action_follows_the_assurance_workflow(clean_csv):
    sid = run_profile(clean_csv, target="target")["sid"]
    spec = {
        "objective": "o", "task": "classification", "target_column": "target", "row_unit": "row",
        "prediction_time": "now", "feature_availability": {"a": {"state": "unknown"}},
        "split_policy": {"strategy": "stratified"}, "primary_metric": "accuracy", "metric_direction": "maximize",
    }
    run_assurance_plan(clean_csv, sid, spec)
    unknown = run_next_action(sid=sid)
    assert unknown["recommended_action"] == "ask_user" and "train" in unknown["blocked_actions"]

    spec["feature_availability"] = {"a": {"state": "confirmed"}, "b": {"state": "confirmed"}}
    run_assurance_plan(clean_csv, sid, spec)
    assert run_next_action(sid=sid)["next_call"]["tool"] == "stratum_split"
    run_split(clean_csv, "target", sid=sid)
    planned = run_next_action(sid=sid)
    assert planned["next_call"]["tool"] == "stratum_assurance_assess"
    assert "train" not in planned["safe_actions"]
    assert run_assurance_assess(**planned["next_call"]["arguments"])["assessment_status"] == "ready_for_training"
    ready = run_next_action(sid=sid)["next_call"]
    assert ready["tool"] == "stratum_train"
    assert "error" not in run_train(**ready["arguments"], model="logistic_regression", n_trials=1)
    assert run_next_action(sid=sid)["next_call"]["tool"] == "stratum_validate"


def test_severe_imbalance_needs_an_explicit_metric_and_implicit_split_is_reported(tmp_path):
    path = tmp_path / "rare.csv"
    rng = np.random.default_rng(5)
    pd.DataFrame({"a": rng.normal(size=300), "target": [1] * 15 + [0] * 285}).to_csv(path, index=False)

    refused = run_train(str(path), "target", model="logistic_regression", n_trials=1)
    assert refused["error_code"] == "metric_required"
    assert refused["majority_class_accuracy"] == pytest.approx(.95)

    accepted = run_train(
        str(path), "target", sid=refused["sid"], model="logistic_regression", n_trials=1, metric="accuracy",
    )
    assert any("No split_id was given" in item for item in accepted["evaluation"]["warnings"])
