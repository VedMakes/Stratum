import numpy as np
import pandas as pd
import pytest

from stratum.session import get_artifacts, get_run
from stratum.tools.tool_capabilities import run_capabilities
from stratum.tools.tool_freeze_candidate import run_freeze_candidate
from stratum.tools.tool_operating_point import _best_threshold, _training_rows, run_operating_point
from stratum.tools.tool_predict import run_predict
from stratum.tools.tool_split import run_split
from stratum.tools.tool_train import run_train
from stratum.tools.tool_validate import run_validate


def _frame(seed, rows=300):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=rows)
    return pd.DataFrame({
        "x": x, "g": np.arange(rows) % 30, "when": pd.date_range("2025-01-01", periods=rows).astype(str),
        "y": np.where(x + rng.normal(size=rows) > .8, "yes", "no"),
    })


@pytest.fixture
def trained(tmp_path):
    path = tmp_path / "train.csv"
    _frame(0).to_csv(path, index=False)

    def train(**split):
        ids = {}
        if split:
            saved = run_split(str(path), "y", **split)
            assert "error" not in saved, saved
            ids = {"sid": saved["sid"], "split_id": saved["split_id"]}
        result = run_train(
            str(path), "y", model="logreg", audit_mode="exploratory", params={"C": 1.0}, metric="accuracy",
            exclude_features=["when", "g"] if not split or split["mode"] != "group" else ["when"], **ids,
        )
        assert "error" not in result, result
        return result["model_id"], str(path)
    return train


def test_best_threshold_matches_a_brute_force_search():
    rng = np.random.default_rng(1)
    probability = rng.integers(0, 20, 200) / 20  # Many ties.
    actual = rng.random(200) < probability

    def stats(cut):
        chosen = probability >= cut
        tp = (chosen & actual).sum()
        recall, specificity = tp / actual.sum(), (~chosen & ~actual).sum() / (~actual).sum()
        return tp / chosen.sum(), recall, 2 * tp / (chosen.sum() + actual.sum()), (recall + specificity) / 2

    cuts = np.unique(probability)
    f1 = _best_threshold(actual, probability, "positive_f1", None)
    assert stats(f1)[2] == max(stats(cut)[2] for cut in cuts)
    balanced = _best_threshold(actual, probability, "balanced_accuracy", None)
    assert stats(balanced)[3] == pytest.approx(max(stats(cut)[3] for cut in cuts))
    precise = _best_threshold(actual, probability, "positive_f1", .8)
    assert stats(precise)[0] >= .8
    assert stats(precise)[1] == max(stats(cut)[1] for cut in cuts if stats(cut)[0] >= .8)
    assert _best_threshold(np.array([False, True]), np.array([.9, .1]), "positive_f1", .9) is None


def test_rule_is_chosen_on_training_rows_then_frozen_and_validated(trained, tmp_path):
    model_id, path = trained()
    assert "positive_label" in run_operating_point(model_id, path)["error"]
    assert "Choose one" in run_operating_point(model_id, path, "yes", metric="positive_f1", top_k=5)["error"]

    train_df, _ = _training_rows(get_run(model_id), path)
    chosen = run_operating_point(model_id, path, "yes", min_precision=.7)

    assert "error" not in chosen, chosen
    assert sum(chosen["out_of_fold"]["support"].values()) == len(train_df) == 240
    assert chosen["out_of_fold"]["precision"] >= .7
    rule = chosen["rule"]

    new = tmp_path / "new.csv"
    _frame(5, 100).to_csv(new, index=False)
    assert "do not use the operating point" in run_predict(model_id, str(new))["warnings"][-1]
    predicted = run_predict(model_id, str(new), positive_label="yes", threshold=rule["threshold"])
    assert not any("operating point" in item for item in predicted["warnings"])

    frozen = run_freeze_candidate(model_id)
    assert frozen["operating_point"] == rule
    assert run_freeze_candidate(model_id)["idempotent"] is True
    assert "frozen" in run_operating_point(model_id, path, "yes")["error"]
    final = run_validate(model_id, str(new), purpose="final")
    assert final["operating_point"]["rule"] == rule
    assert final["operating_point"]["selected_rows"] == predicted["class_distribution"].get("yes", 0)


@pytest.mark.parametrize(("split", "method"), [
    ({"mode": "group", "group_col": "g"}, "group_kfold"),
    ({"mode": "temporal", "time_col": "when"}, "time_series"),
])
def test_folds_follow_the_saved_split(trained, split, method):
    model_id, path = trained(**split)
    result = run_operating_point(model_id, path, "yes")
    assert "error" not in result, result
    assert result["protocol"]["method"] == method


def test_changed_training_file_is_refused(trained):
    model_id, path = trained()
    _frame(9).to_csv(path, index=False)
    assert "no longer gives" in run_operating_point(model_id, path, "yes")["error"]
    assert not get_artifacts(get_run(model_id)["sid"], kind="operating_point")


def test_top_k_selects_the_most_probable_rows(trained, tmp_path):
    model_id, path = trained()
    output = tmp_path / "scored.csv"
    result = run_predict(model_id, path, output_path=str(output), positive_label="yes", top_k=12)
    written = pd.read_csv(output)
    assert result["class_distribution"]["yes"] == 12
    assert written.nlargest(12, "positive_probability")["prediction"].eq("yes").all()
    assert "either" in run_predict(model_id, path, positive_label="yes", top_k=1, threshold=.5)["error"]
    assert run_operating_point(model_id, path, "yes", top_k=20)["out_of_fold"]["selected_rows"] == 20


def test_capabilities_check_a_request_without_training():
    overview = run_capabilities()
    assert overview["models"]["logistic_regression"]["installed_version"]
    assert "request" not in overview
    accepted = run_capabilities(
        model="logreg", task="classification", metric="f1_macro",
        search_space={"C": {"type": "float", "low": .1, "high": 1}}, params={"max_iter": 200},
    )["request"]
    assert accepted["supported"] and accepted["metric_direction"] == "maximize"
    assert accepted["tuned_parameters"] == ["C"]
    for bad in (
        {"metric": "nope"}, {"model": "nope"}, {"model": "logreg", "params": {"nope": 1}},
        {"metric": "f1_macro", "metric_direction": "minimize"},
    ):
        refused = run_capabilities(task="classification", **bad)["request"]
        assert refused["supported"] is False and refused["reason"]
