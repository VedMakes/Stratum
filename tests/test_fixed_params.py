import sqlite3

import numpy as np
import pandas as pd
import pytest

from stratum.ml.api import train
from stratum.session import get_artifacts, get_run, get_session_runs
from stratum.tools import tool_train


@pytest.fixture
def signal_csv(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.normal(size=120)
    path = tmp_path / "signal.csv"
    pd.DataFrame({
        "x": x, "z": rng.normal(size=120), "y": (x + rng.normal(size=120) > 0).astype(int),
    }).to_csv(path, index=False)
    return str(path)


def _train(path, **kwargs):
    return tool_train.run_train(path, "y", model="logreg", audit_mode="exploratory", **kwargs)


def test_params_alone_fit_once_and_are_recorded(signal_csv):
    result = _train(signal_csv, params={"C": 0.5}, metric="f1_macro")

    assert "error" not in result, result
    run = get_run(result["model_id"])
    assert run["best_params"] == {"C": 0.5}
    assert run["metric_direction"] == "maximize"
    assert run["training_policy"]["tuned"] is False
    assert run["training_policy"]["selection"]["cross_validation_enabled"] is False
    assert {item["kind"] for item in get_artifacts(result["sid"]) if item["model_id"] == result["model_id"]} >= {
        "fitted_model", "data_contract",
    }


def test_params_are_held_fixed_while_the_rest_is_tuned(signal_csv):
    result = _train(
        signal_csv, params={"max_iter": 321}, n_trials=2,
        search_space={"C": {"type": "float", "low": 0.1, "high": 1.0}},
    )
    assert result["best_params"]["max_iter"] == 321
    assert 0.1 <= result["best_params"]["C"] <= 1.0


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"params": {"nope": 1}}, "Unsupported fixed"),
    ({"params": {"C": 1}, "search_space": {"C": {"type": "float", "low": 0.1, "high": 1.0}}}, "both fixed and searched"),
    ({"params": {"C": 1}, "n_trials": 5}, "need tuning"),
])
def test_invalid_fixed_params_are_rejected(signal_csv, kwargs, message):
    assert message in _train(signal_csv, **kwargs)["error"]


def test_extend_keeps_the_default_search_space():
    X = pd.DataFrame({"x": np.arange(60.), "z": np.tile([0., 1.], 30)})
    y = pd.Series(np.tile([0, 1], 30))
    result = train(
        "classification", "random_forest", X, y, tune=True, n_trials=1, search_space_mode="extend",
        search_space={"n_estimators": {"type": "int", "low": 5, "high": 6}},
    )
    assert result.best_params["n_estimators"] in {5, 6}
    assert "max_depth" in result.best_params


def test_catboost_applies_requested_params():
    pytest.importorskip("catboost")
    X = pd.DataFrame({"x": np.arange(60.), "z": np.tile([0., 1.], 30)})
    y = pd.Series(np.tile([0, 1], 30))
    result = train("classification", "catboost", X, y, params={"iterations": 7, "depth": 2})
    model = result.model.get_best_model()
    model = getattr(model, "steps", [(None, model)])[-1][1]
    assert model.tree_count_ == 7


@pytest.mark.parametrize("model", ["catboost", "lightgbm"])
def test_boosting_models_tune_native_params_for_binary_and_multiclass(model):
    pytest.importorskip(model)
    X = pd.DataFrame({"x": np.arange(90.), "z": np.tile([0., 1., 2.], 30)})
    for classes in (2, 3):
        y = pd.Series(np.arange(90) % classes)
        result = train("classification", model, X, y, tune=True, n_trials=1, metric="accuracy")
        assert ("scale_pos_weight" in result.best_params) is (classes == 2)
        fitted = result.model.get_best_model()
        fitted = getattr(fitted, "steps", [(None, fitted)])[-1][1]
        applied = fitted.get_params()
        assert all(applied[name] == value for name, value in result.best_params.items())


def test_failed_save_records_neither_run_nor_artifacts(signal_csv, monkeypatch):
    first = _train(signal_csv, params={})
    sid = first["sid"]
    before = len(get_artifacts(sid))

    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr("stratum.session._insert_artifact", fail)
    with pytest.raises(sqlite3.OperationalError):
        _train(signal_csv, params={}, sid=sid)

    assert len(get_session_runs(sid)) == 1
    assert len(get_artifacts(sid)) == before


def test_newer_database_is_refused(tmp_path):
    from stratum.session import SCHEMA_VERSION, _connect

    path = tmp_path / "newer.db"
    _connect(path).close()
    conn = sqlite3.connect(path)
    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    conn.close()
    with pytest.raises(RuntimeError, match="newer than this release"):
        _connect(path)


@pytest.mark.parametrize("metric, classes", [("f1", ["no", "yes"]), ("roc_auc", ["a", "b", "c"])])
def test_folds_score_with_the_holdout_metric(metric, classes):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=90), "b": rng.normal(size=90)})
    y = pd.Series(np.array(classes)[np.arange(90) % len(classes)])
    result = train("classification", "logreg", X, y, n_trials=1, crossval=True, metric=metric, metric_direction="maximize")
    assert 0 <= result.score(X, y) <= 1


def test_metric_that_cannot_score_the_labels_stops_before_training(tmp_path, monkeypatch):
    path = tmp_path / "labels.csv"
    pd.DataFrame({"a": np.arange(90) % 7, "y": np.array(["no", "yes"])[np.arange(90) % 2]}).to_csv(path, index=False)
    monkeypatch.setattr(tool_train, "core_train", lambda: pytest.fail("training started"))
    result = tool_train.run_train(str(path), "y", model="logreg", metric="precision", audit_mode="exploratory")
    assert result["error_code"] == "metric_unsuitable"
