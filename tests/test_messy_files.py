"""Real files disagree with each other: blank cells, missing columns, keys typed two ways."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, precision_score, recall_score

from stratum.cli import main
from stratum.columns import parse_times, state_day_first
from stratum.common import json_safe, load_csv
from stratum.data.drift import run_drift
from stratum.data.splitter import run_split
from stratum.first_look import render_train, run_inspect
from stratum.learn import run_learn
from stratum.ml.registry import available_models
from stratum.tools.eval_common import confusion_summary, find_run, load_run_model
from stratum.tools.tool_contamination import run_contamination
from stratum.tools.tool_engineer import run_engineer
from stratum.tools.tool_export import run_export
from stratum.tools.tool_join_check import run_join_check
from stratum.tools.tool_label_quality import run_label_quality
from stratum.tools.tool_predict import run_predict
from stratum.tools.tool_schema_check import run_schema_check
from stratum.tools.tool_stability import run_stability
from stratum.tools.tool_train import run_train
from stratum.tools.tool_validate import run_validate


@pytest.fixture
def csv(tmp_path):
    def write(name, **columns):
        path = tmp_path / f"{name}.csv"
        pd.DataFrame(columns).to_csv(path, index=False)
        return str(path)
    return write


def kinds(result, key="issue_type"):
    return {item[key] for item in result.get("issues", result.get("flags", []))}


def test_replies_never_contain_nan_or_infinity():
    reply = json_safe({"a": np.float64("nan"), "b": np.array([1.0, np.nan]), "c": float("inf"), "d": np.int64(3)})
    assert json.loads(json.dumps(reply, allow_nan=False)) == {"a": None, "b": [1.0, None], "c": None, "d": 3}


def test_shared_rows_are_found_when_one_file_has_a_blank_cell(csv):
    train = csv("train", id=range(1, 41), x=range(40))
    test = csv("test", id=[*range(1, 41), None], x=range(41))
    result = run_contamination(train, test, id_col="id")
    assert {"duplicate_rows_across_splits", "id_overlap"} <= kinds(result, "flag_type")


def test_label_shift_over_time_is_reported(csv):
    file = csv("labels", day=pd.date_range("2024-01-01", periods=40).astype(str), x=range(40),
               y=["no"] * 20 + ["yes"] * 20)
    assert "label_distribution_shift_over_time" in kinds(run_label_quality(file, "y", time_col="day"))


def test_confusion_matrix_counts_every_row():
    summary = confusion_summary(["a", "a", "b"], ["a", "c", "b"])
    assert summary["labels"] == ["a", "b", "c"]
    assert np.sum(summary["matrix"]) == 3


def test_drift_reports_a_column_missing_from_the_current_file(csv):
    reference = csv("reference", a=range(50), b=range(50), y=[0, 1] * 25)
    result = run_drift(reference, csv("current", a=range(50)), target="y")
    assert [item["column"] for item in result["actionable_findings"]] == ["b"]
    assert result["overall_verdict"] == "significant_drift"


def test_join_check_explains_mixed_keys_and_dropped_rows(csv):
    left = csv("left", k=[1, 2, 3], a=[1, 2, 3])
    assert "text in the other" in run_join_check(left, csv("text", k=["1", "2", "x"], b=[1, 2, 3]), "k")["error"]
    result = run_join_check(left, csv("right", k=[1, 2], postcode=[5, 6]), "k", how="inner", target="code")
    assert kinds(result) == {"unmatched_left_rows"}


def test_predictions_file_never_replaces_an_input_column(binary_csv, tmp_path):
    run = run_train(str(binary_csv), "target", model="logreg", audit_mode="exploratory", params={"C": 1.0}, metric="accuracy", exclude_features=["leak"])
    frame = pd.read_csv(binary_csv).assign(confidence=1)
    file = tmp_path / "scored.csv"
    frame.to_csv(file, index=False)
    output = tmp_path / "out.csv"
    refused = run_predict(run["model_id"], str(file), str(output))
    assert "confidence" in refused["error"] and not output.exists()
    kept = run_predict(run["model_id"], str(file), str(output), output_columns=["target"])
    assert "error" not in kept


@pytest.mark.parametrize(("rows", "rare"), [(300, 2), (50_000, 3)])
def test_rare_lesson_is_not_given_on_too_few_rare_rows(csv, rows, rare):
    target = np.array(["no"] * rows)
    target[:rare] = "yes"
    rng = np.random.default_rng(0)
    path = csv("rare", a=rng.normal(size=rows), b=rng.normal(size=rows), y=target)
    result = run_learn(path, "y")
    assert "rare" not in {lesson["topic"] for lesson in result["lessons"]}
    assert any("Too few rows" in note for note in result["notes"])


def test_report_output_is_written_in_the_format_its_name_asks_for(binary_csv, tmp_path, capsys):
    assert main(["profile", str(binary_csv), "--target", "target"]) == 0
    page, data = tmp_path / "r.html", tmp_path / "r.json"
    for output in (page, data):
        assert main(["report", "--file", str(binary_csv), "--output", str(output)]) == 0
    assert "<html" in page.read_text().lower()
    assert "sid" in json.loads(data.read_text())
    assert main(["report", "--file", str(binary_csv), "--output", str(page)]) == 1


def test_bad_json_names_the_option_it_came_from(binary_csv, capsys):
    main(["train", str(binary_csv), "--target", "target", "--params", "{oops"])
    assert "--params" in json.loads(capsys.readouterr().out)["error"]


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("model", ["random_forest", "knn"])
def test_the_model_suggested_after_a_poor_result_exists(task, model):
    summary = {"verdict": "", "why": [], "warnings": [], "next": [], "beats_guessing": False}
    result = {"model_name": model, "task": task, "sid": "s", "model_id": "m", "summary": summary}
    text = render_train(result, SimpleNamespace(target="y", argv=["train", "d.csv", "--target", "y"]))
    suggested = text.split("--model ")[1].split()[0]
    assert suggested in available_models(task) and suggested != model


def test_engineering_never_replaces_an_existing_file(csv, monkeypatch):
    path = csv("sales", a=[1, 2, 3, 4], b=[2, 3, 4, 5], y=[0, 1, 0, 1])
    mine = Path(csv("sales_engineered", note=["my own work"]))
    reply = [{"name": "total", "formula": "a + b"}, {"name": "bad", "formula": "__import__('os')"}, "junk"]
    monkeypatch.setattr("stratum.tools.tool_engineer.call_llm", lambda *args, **kwargs: json.dumps(reply))
    result = run_engineer(path, "y", "predict y", apply=True)
    assert [item["name"] for item in result["features"]] == ["total"]
    assert "my own work" in mine.read_text()
    assert pd.read_csv(result["engineered_path"])["total"].tolist() == [3, 5, 7, 9]


def test_number_targets_with_text_or_extreme_values_are_reported(csv):
    values = np.random.default_rng(0).normal(size=300)
    values[0] = 1e6
    assert "extreme_target_outliers" in kinds(run_label_quality(csv("n", a=values, y=values), "y"))


def test_schema_check_compares_with_a_reference_file(csv):
    old = csv("old", a=[1.5, 2.5, 3.5], b=["x", "y", "x"], y=[0, 1, 0])
    same = run_schema_check(csv("same", a=[2.5, 1.5], b=["y", "x"]), reference_file=old, target="y")
    lost = run_schema_check(csv("lost", a=[2.5, 1.5]), reference_file=old, target="y")
    assert not same["blocking_issues"] and "b" in json.dumps(lost["blocking_issues"])
    assert "error" in run_schema_check(old)


def test_numbers_written_as_text_are_read_as_numbers(csv):
    path = csv(
        "money", price=["$1,200", "$5.50", "N.A", "-$3"], rate=["5%", "7 %", "-", "1%"], count=["1,200", "7", "8", "9"],
        mixed=["$5", "€5", "$6", "$7"], some_percent=["5%", "7", "8", "9"], size=["1,2", "3", "4", "5"],
        answer=["yes", "no", "N.A", "yes"], day=["2024-01-02"] * 4,
    )
    df = load_csv(path)
    assert df["price"].tolist()[:2] == [1200, 5.5] and df["price"][3] == -3 and np.isnan(df["price"][2])
    assert df["rate"].dropna().tolist() == [5, 7, 1] and df["count"].tolist() == [1200, 7, 8, 9]
    raw = pd.read_csv(path)
    for name in ("mixed", "some_percent", "size", "answer", "day"):
        assert df[name].equals(raw[name]), name
    notes = " ".join(run_inspect(path)["notes"])
    assert "`price`" in notes and "`rate`" in notes and "`count`" in notes and "`mixed`" not in notes


def test_day_first_is_said_once_and_used_everywhere(csv, tmp_path, capsys):
    days = pd.date_range("2024-01-01", periods=120)
    written = days.strftime("%d/%m/%Y").tolist()
    written[63] = "2024-03-04"  # An ISO date among them must not be swapped.
    columns = {"a": np.arange(120) % 7, "b": np.arange(120) % 5, "y": np.arange(120) * 1.5}
    path = csv("days", day=written, **columns)
    assert main(["inspect", path, "--target", "y", "--day-first", "nope"]) != 0
    assert main(["inspect", path, "--target", "y", "--day-first", "day"]) == 0
    assert "day first or month first" not in capsys.readouterr().out
    assert parse_times(load_csv(path)["day"]).dt.tz_localize(None).tolist() == days.tolist()

    split = run_split(path, "y", mode="temporal", time_col="day")
    assert "error" not in split, split
    trained = run_train(path, "y", model="random_forest", n_trials=2, sid=split["sid"], split_id=split["split_id"],
                        exclude_features=["day"], audit_mode="exploratory")
    assert "error" not in trained, trained
    script = tmp_path / "retrain.py"
    assert "error" not in run_export(trained["model_id"], output_path=str(script))
    assert "DAY_FIRST = ['day']" in script.read_text()
    other = csv("later", day=["05/06/2024"], a=[1], b=[1], y=[1.0])
    assert load_csv(other, like=path)["day"].tolist() == ["2024-06-05"]

    state_day_first(path, [])
    assert load_csv(path)["day"][0] == "01/01/2024"


@pytest.mark.parametrize("metric", ["precision", "recall", "average_precision"])
def test_metrics_about_one_class_use_the_label_the_user_names(csv, metric):
    rng = np.random.default_rng(0)
    x = rng.normal(size=300)
    # "bad" sorts before "good", so taking the second class as positive would be wrong.
    path = csv("loans", x=x, z=rng.normal(size=300), y=np.where(x + rng.normal(size=300) > .3, "bad", "good"))
    options = {"model": "logistic_regression", "metric": metric, "n_trials": 2, "audit_mode": "exploratory"}
    assert run_train(path, "y", **options)["error_code"] == "metric_unsuitable"
    assert "error" in run_train(path, "y", positive_label="ugly", **options)
    trained = run_train(path, "y", positive_label="bad", **options)
    assert "error" not in trained, trained
    model_id = trained["model_id"]
    assert trained["metrics"]["positive_class"] == "bad"

    checked = run_validate(model_id, path)
    assert "error" not in checked, checked
    predicted = run_predict(model_id, path)
    assert "error" not in predicted, predicted
    run = find_run(model_id)
    y = load_csv(path)["y"]
    estimator = load_run_model(model_id)[1]
    X = load_csv(path)[run["feature_names"]]
    expected = {
        "precision": lambda: precision_score(y, estimator.predict(X), pos_label="bad"),
        "recall": lambda: recall_score(y, estimator.predict(X), pos_label="bad"),
        "average_precision": lambda: average_precision_score(
            y, estimator.predict_proba(X)[:, list(estimator.classes_).index("bad")], pos_label="bad"),
    }[metric]()
    assert checked["metrics"][metric] == pytest.approx(expected)
    stable = run_stability(model_id, path)
    assert "error" not in stable, stable


def test_a_class_never_predicted_does_not_flood_the_terminal(csv, recwarn):
    rng = np.random.default_rng(0)
    path = csv("noise", x=rng.normal(size=200), y=["bad"] * 40 + ["ok"] * 160)
    trained = run_train(path, "y", model="logistic_regression", metric="precision", positive_label="bad",
                        n_trials=2, audit_mode="exploratory")
    assert "error" not in trained, trained
    assert not [item for item in recwarn if "ill-defined" in str(item.message)]
