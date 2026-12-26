"""What a first-time user does, on the files they really have. Every command Stratum suggests must work."""
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stratum.cli import main
from stratum.columns import id_evidence, parse_times
from stratum.common import load_csv
from stratum.ml import train
from stratum.session import get_run

FAST = ["--n-trials", "2", "--timeout", "20"]
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "churn.csv"


@pytest.fixture
def run(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def call(*args):
        monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
        code = main([str(item) for item in args])
        return code, capsys.readouterr().out
    return call


def suggested(text: str, command: str) -> list[str]:
    line = next(line for line in text.splitlines() if line.strip().startswith(f"stratum {command}"))
    return shlex.split(line)[1:]


@pytest.fixture
def passengers(tmp_path):
    """Titanic-like: a row counter, names, ticket text, day-first dates and empty target cells."""
    rng = np.random.default_rng(3)
    age = rng.normal(40, 12, 260).round()
    survived = (age + rng.normal(0, 8, 260) < 40).astype(float)
    survived[[5, 50]] = np.nan
    path = tmp_path / "passengers.csv"
    pd.DataFrame({
        "PassengerId": range(1, 261), "Name": [f"Person {i}, Mx" for i in rng.permutation(260)],
        "Ticket": [f"PC {i}" for i in rng.permutation(260)], "Age": age, "Fare": rng.gamma(2, 15, 260).round(2),
        "Boarded": pd.date_range("2024-01-01", periods=260).strftime("%d/%m/%Y"), "Survived": survived,
    }).to_csv(path, index=False)
    return path


def test_first_session_from_inspect_to_retraining(run, passengers, tmp_path):
    code, text = run("inspect", passengers, "--target", "Survived")
    assert code == 0 and "2 row(s) with an empty 'Survived'" in text
    command = suggested(text, "train")
    left_out = {command[i + 1] for i, item in enumerate(command) if item == "--exclude-feature"}
    assert {"PassengerId", "Name", "Ticket"} <= left_out and not {"Age", "Fare"} & left_out

    code, text = run(*command, *FAST)
    assert code == 0, text
    assert "Result: Better than guessing." in text and "split_id" not in text

    report, predict, export = (suggested(text, name) for name in ("report", "predict", "export"))
    assert run(*report)[0] == 0
    page = Path("report.html").read_text()
    assert page.index("Better than guessing.") < page.index("<pre")
    predict[predict.index("NEW_ROWS.csv")] = str(passengers)
    code, text = run(*predict)
    assert code == 0 and "Saved every row" in text and Path("predictions.csv").exists()
    code, text = run(*export)
    assert code == 0 and "Next:" in text
    done = subprocess.run([sys.executable, "retrain.py", str(passengers)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    run("inspect", EXAMPLE, "--target", "churn")  # Looking at another file must not change the report.
    code, text = run("report")
    assert code == 0 and "Best model for passengers.csv" in text


def test_readme_example_shows_a_useful_model(run):
    code, text = run("inspect", EXAMPLE, "--target", "churn")
    assert code == 0 and "Main risk: `support_calls`" in text
    code, text = run(*suggested(text, "train"), *FAST)
    assert code == 0 and "Result: Better than guessing." in text


def test_useless_model_gets_a_way_forward(run, tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "noise.csv"
    pd.DataFrame({"a": rng.normal(size=200), "b": rng.normal(size=200), "y": rng.permutation([0, 1] * 100)}).to_csv(
        path, index=False)
    code, text = run("train", path, "--target", "y", "--model", "svm", "--params", "{}")
    assert code == 0, text
    assert ("NOT better than guessing" in text or "could be luck" in text) and "stratum predict" not in text and "stratum export" not in text
    assert run(*suggested(text, "train"), *FAST)[0] == 0


def test_common_mistakes_say_what_to_do(run, passengers, tmp_path):
    assert "stratum inspect YOUR_DATA.csv" in run()[1]
    assert "stratum inspect" in run("report")[1]
    code, text = run("inspect", passengers, "--target", "Survive")
    assert code == 1 and "Did you mean 'Survived'?" in text
    code, text = run("train", passengers, "--target", "Name")
    assert code == 1 and "Name" in text
    book = tmp_path / "book.xlsx"
    book.write_bytes(b"PK\x03\x04")
    code, text = run("inspect", book, "--target", "x")
    assert code == 1 and "CSV" in text
    code, text = run(
        "train", passengers, "--target", "Survived", "--exclude-feature", "Name,Ticket,PassengerId,Boarded",
        "--model", "logistic_regression", "--params", "{}",
    )
    assert code == 0, text


def test_columns_are_read_by_content():
    days = parse_times(pd.Series(["24/02/2024", "03/04/2024"]))
    assert list(days.dt.month) == [2, 4]
    assert id_evidence("row", pd.Series(range(1, 60)))
    assert not id_evidence("fare", pd.Series(np.random.default_rng(0).normal(size=60)))


def test_windows_encoded_file_loads(tmp_path):
    path = tmp_path / "latin.csv"
    path.write_bytes("name,y\nJosé,1\nZoë,0\n".encode("cp1252"))
    df, error = load_csv(str(path))
    assert error is None and df["name"][0] == "José"


def test_saved_settings_are_the_ones_the_model_used():
    rng = np.random.default_rng(0)
    X, y = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)}), pd.Series([0, 1] * 40)
    for model in ("logistic_regression", "svm", "random_forest"):
        result = train("classification", model, X, y, n_trials=3, timeout=20, verbose=0)
        fitted = result.estimator.named_steps["model"].get_params()
        assert {k: fitted[k] for k in result.best_params} == result.best_params
    with pytest.raises(ValueError, match="Unsupported"):
        train("classification", "logistic_regression", X, y, params={"depth": 3}, verbose=0)
