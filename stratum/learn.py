"""`stratum learn`: measure what a common trap does to the score, on made-up data or the user's own file."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit, StratifiedShuffleSplit

from .columns import labeled_rows, parse_times
from .ml.policy import infer_task
from .common import tool

MIN_RARE_ROWS = 10  # Fewer than this and one lucky row decides the score.
MAX_ROWS = 2000  # Enough to show the effect in seconds on a small laptop.
REPEATS = 5
TOPICS = {
    "leakage": "a column that gives away the answer",
    "time": "testing on the past instead of the future",
    "groups": "the same person in both training and test rows",
    "rare": "high accuracy that never finds the rare case",
    "peeking": "trying many models and keeping the best test score",
}


def _splits(df: pd.DataFrame, target: str, group_col: str | None = None):
    y = df[target]
    if group_col:
        return list(GroupShuffleSplit(REPEATS, test_size=.2, random_state=0).split(df, groups=df[group_col]))
    if infer_task(y) == "classification" and y.value_counts().min() >= 2:
        try:
            return list(StratifiedShuffleSplit(REPEATS, test_size=.2, random_state=0).split(df, y))
        except ValueError:  # More classes than test rows.
            pass
    return list(ShuffleSplit(REPEATS, test_size=.2, random_state=0).split(df))


def _predict(df: pd.DataFrame, target: str, columns: list[str], fold) -> tuple[pd.Series, np.ndarray]:
    from .ml import train

    fit, test = df.iloc[fold[0]], df.iloc[fold[1]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = train(
            infer_task(df[target]), "random_forest", fit[columns], fit[target],
            params={"n_estimators": 60, "min_samples_leaf": 2}, verbose=0,
        )
        return test[target], np.asarray(model.predict(test[columns]))


def _scores(df: pd.DataFrame, target: str, columns: list[str], folds) -> list[float]:
    metric = accuracy_score if infer_task(df[target]) == "classification" else r2_score
    return [float(metric(*_predict(df, target, columns, fold))) for fold in folds]


def _lesson(topic, title, trap, honest, meaning, fix, task) -> dict:
    """`trap` and `honest` are (label, scores); the gap counts only when it exceeds the spread between repeats."""
    high, low = float(np.mean(trap[1])), float(np.mean(honest[1]))
    noticeable = high - low > max(.01, float(np.std(trap[1])), float(np.std(honest[1])))
    return {
        "topic": topic, "title": title,
        "measure": "accuracy, the share of rows it gets right" if task == "classification"
        else "R2, where 1 is perfect and 0 is no better than always guessing the average",
        "scores": [{"label": trap[0], "score": round(high, 3)}, {"label": honest[0], "score": round(low, 3)}],
        "misleading": noticeable,
        "meaning": meaning if noticeable else
        "Here the two scores are too close to call, so this trap is not visibly inflating the result. "
        "That does not prove the choice is safe.",
        "fix": fix,
    }


def leakage_lesson(df, target, leaks: list[str], columns: list[str]) -> dict:
    names, folds = ", ".join(f"`{name}`" for name in leaks), _splits(df, target)
    return _lesson(
        "leakage", f"Does {names} give away the answer?",
        (f"With {names}", _scores(df, target, [*columns, *leaks], folds)),
        (f"Without {names}", _scores(df, target, columns, folds)),
        f"If you only learn {names} after the outcome, the first score is one you can never get in real use. "
        "If you do know it beforehand, it is simply a good column. The score cannot tell you which; you have to know.",
        "Ask of every column: would I have this value at the moment I need the prediction?", infer_task(df[target]),
    )


def id_lesson(df, target, ids: list[str], columns: list[str]) -> dict:
    names, folds = ", ".join(f"`{name}`" for name in ids), _splits(df, target)
    return _lesson(
        "ids", f"Do ID-like columns help? ({names})",
        ("With them", _scores(df, target, [*columns, *ids], folds)),
        ("Without them", _scores(df, target, columns, folds)),
        "They raise the score, but an ID describes nothing about a new row. Often it stands in for something else, "
        "such as the order rows were collected in. Find out what before you trust it.",
        "Leave IDs, names and row numbers out, or pull the useful part into its own column.", infer_task(df[target]),
    )


def time_lesson(df, target, time_col: str, columns: list[str]) -> dict:
    ordered = df.assign(__time=parse_times(df[time_col])).sort_values("__time", kind="stable").drop(columns="__time")
    cut = int(len(ordered) * .8)
    future = [(np.arange(cut), np.arange(cut, len(ordered)))]
    return _lesson(
        "time", "Can it predict the future, or only fill in the past?",
        ("Tested on random rows", _scores(ordered, target, columns, _splits(ordered, target))),
        (f"Tested on the latest rows by `{time_col}`", _scores(ordered, target, columns, future)),
        "With random rows, the model sees days on both sides of each test day and only fills the gap. "
        "In real use it has nothing from the future, so the second score is the one to expect.",
        f"Train on older rows and test on newer ones: --time-col {time_col}", infer_task(df[target]),
    )


def group_lesson(df, target, group_col: str, columns: list[str]) -> dict:
    return _lesson(
        "groups", f"Does it work for a new `{group_col}`?",
        (f"Same `{group_col}` can be in training and test", _scores(df, target, columns, _splits(df, target))),
        (f"Every tested `{group_col}` is new", _scores(df, target, columns, _splits(df, target, group_col))),
        f"In the first test the model could recognise a `{group_col}` it had already seen. "
        "For ones it has never met, expect the second score.",
        f"Keep all rows of one `{group_col}` on the same side: --group-col {group_col}", infer_task(df[target]),
    )


def rare_lesson(df, target, columns: list[str]) -> dict:
    counts = df[target].value_counts()
    common, rare = counts.index[0], counts.index[-1]
    folds, found = _splits(df, target), []
    accuracy = []
    for fold in folds:
        actual, predicted = _predict(df, target, columns, fold)
        accuracy.append(float(accuracy_score(actual, predicted)))
        found.append(float((predicted[(actual == rare).to_numpy()] == rare).mean()))
    return {
        "topic": "rare", "title": f"Does high accuracy mean it finds `{target}` = {rare}?",
        "measure": "accuracy, the share of rows it gets right",
        "scores": [
            {"label": f"Always answering {common}, with no model", "score": round(float(counts.iloc[0] / len(df)), 3)},
            {"label": "The model", "score": round(float(np.mean(accuracy)), 3)},
            {"label": f"Share of {rare} rows the model finds", "score": round(float(np.nanmean(found)), 3)},
        ],
        "misleading": True,
        "meaning": f"Only {counts.iloc[-1] / len(df):.1%} of rows are {rare}, so ignoring them all still looks accurate. "
        "Accuracy hides the rows you care about.",
        "fix": "Use a score that counts each class equally: --metric balanced_accuracy",
    }


def peeking_lesson() -> dict:
    rng = np.random.default_rng(0)
    actual, tries = rng.integers(0, 2, 60), rng.integers(0, 2, (200, 60))
    best = float((tries == actual).mean(axis=1).max())
    fresh = float((rng.integers(0, 2, 20000) == rng.integers(0, 2, 20000)).mean())
    return {
        "topic": "peeking", "title": "What happens if you try 200 models and keep the best?",
        "measure": "accuracy, the share of rows it gets right",
        "scores": [
            {"label": "Best of 200 on the same 60 test rows", "score": round(best, 3)},
            {"label": "That winner on new rows", "score": round(fresh, 3)},
        ],
        "misleading": True,
        "meaning": "All 200 were coin flips. One got lucky on those 60 rows, and picking it kept the luck, not any skill.",
        "fix": "Choose between models inside the training rows. Use the test rows once, at the end.",
    }


def _demo(topic: str) -> dict:
    rng = np.random.default_rng(0)
    if topic == "leakage":
        months, fee = rng.integers(1, 60, 600), rng.normal(50, 15, 600)
        left = (rng.normal(0, 25, 600) + 30 > months).astype(int)
        df = pd.DataFrame({"months": months, "fee": fee, "exit_survey_sent": left ^ (rng.random(600) < .03), "left": left})
        story = "Predict which customers will leave. `exit_survey_sent` is filled in after they have left."
        lesson = leakage_lesson(df, "left", ["exit_survey_sent"], ["months", "fee"])
    elif topic == "time":
        members = np.cumsum(rng.integers(1, 9, 600))
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=600).strftime("%Y-%m-%d"), "members": members,
            "temperature": rng.normal(20, 6, 600), "sales": 500 + np.cumsum(rng.normal(0, 12, 600)) + rng.normal(0, 8, 600),
        })
        story = "Predict a shop's daily sales over 600 days, from its member count and the temperature."
        lesson = time_lesson(df, "sales", "date", ["members", "temperature"])
    elif topic == "groups":
        ill, height, weight = rng.permutation([0, 1] * 30), rng.normal(170, 10, 60), rng.normal(70, 12, 60)
        who = np.repeat(np.arange(60), 10)
        df = pd.DataFrame({"patient": who, "height": height[who], "weight": weight[who],
                           "pulse": rng.normal(75, 8, 600), "ill": ill[who]})
        story = "Predict illness for 60 patients with 10 visits each. Nothing measured here is related to the illness."
        lesson = group_lesson(df, "ill", "patient", ["height", "weight", "pulse"])
    elif topic == "rare":
        amount, hour = rng.gamma(2, 40, 1500), rng.integers(0, 24, 1500)
        risk = amount / 60 + (hour < 6) + rng.normal(0, 1.5, 1500)
        df = pd.DataFrame({"amount": amount, "hour": hour,
                           "fraud": np.where(risk > np.quantile(risk, .97), "yes", "no")})
        story = "Predict which of 1,500 card payments are fraud. Only 3% are."
        lesson = rare_lesson(df, "fraud", ["amount", "hour"])
    else:
        story, lesson = "Predict coin flips.", peeking_lesson()
    return {"story": story, **lesson}


@tool
def run_learn(what: str | None = None, target: str | None = None) -> dict:
    if what is None:
        return {"topics": TOPICS}
    if what in TOPICS and target is None:
        topics = list(TOPICS)
        following = topics[topics.index(what) + 1:]
        return {"file": None, "notes": [], "lessons": [_demo(what)], "next_topic": following[0] if following else None}
    if target is None:
        return {"error": f"'{what}' is not a topic ({', '.join(TOPICS)}). For your own file, add --target COLUMN."}

    from .first_look import run_inspect

    found = run_inspect(what, target)
    if "error" in found:
        return found
    df, notes = labeled_rows(what, target)
    if len(df) > MAX_ROWS:
        notes = [*notes, f"Measured on {MAX_ROWS:,} random rows to keep it quick."]
        df = df.sample(MAX_ROWS, random_state=0).reset_index(drop=True)
    flagged = {kind: [item["column"] for item in found["risks"] if item["type"] == kind]
               for kind in ("leakage", "id_col", "temporal", "imbalance")}
    time_col, group_col = found["time_col"], found["group_col"]
    leaks = [name for name in flagged["leakage"] if name != group_col]
    ids = [name for name in flagged["id_col"] if name not in {group_col, *leaks}]
    aside = {target, group_col, *leaks, *ids, *flagged["temporal"]}
    columns = [str(name) for name in df.columns if name not in aside]
    lessons = []
    if columns:
        if leaks:
            lessons.append(leakage_lesson(df, target, leaks, columns))
        if time_col:
            lessons.append(time_lesson(df, target, time_col, columns))
        if group_col:
            lessons.append(group_lesson(df, target, group_col, columns))
        if ids:
            lessons.append(id_lesson(df, target, ids, columns))
        if flagged["imbalance"]:
            counts = df[target].value_counts()
            if len(counts) > 1 and counts.min() >= MIN_RARE_ROWS:
                lessons.append(rare_lesson(df, target, columns))
            else:
                notes = [*notes, f"Too few rows of the rarest `{target}` value to measure how often a model finds it."]
    elif found["risks"]:
        notes = [*notes, "Nothing to compare with: every column was flagged. Add columns that are known beforehand."]
    return {"file": what, "target": target, "notes": notes, "lessons": lessons, "next_command": found["next_command"]}


def render_learn(result: dict) -> str:
    if "topics" in result:
        width = max(map(len, TOPICS))
        return "\n".join([
            "Five traps that make a model look better than it is. Each takes a few seconds on made-up data:", "",
            *(f"  stratum learn {name:<{width}}  {text}" for name, text in TOPICS.items()), "",
            "On your own file:", "  stratum learn YOUR_DATA.csv --target COLUMN",
        ])
    lines = list(result["notes"])
    for lesson in result["lessons"]:
        if lesson.get("story"):
            lines += [lesson["story"], ""]
        width = max(len(item["label"]) for item in lesson["scores"])
        lines += [
            lesson["title"], *(f"  {item['label']:<{width}}  {item['score']:.3f}" for item in lesson["scores"]),
            f"  (Scores are {lesson['measure']}.)", "", f"  What it means: {lesson['meaning']}",
            f"  What to do: {lesson['fix']}", "",
        ]
    if result["file"] is None:
        following = result["next_topic"]
        return "\n".join([*lines, "Next:", f"  stratum learn {following}" if following
                          else "  stratum learn YOUR_DATA.csv --target COLUMN"])
    if not result["lessons"]:
        lines += ["No trap to measure in this file. See the common ones with: stratum learn", ""]
    else:
        lines += ["These are quick demonstrations, not models to use.", ""]
    return "\n".join([*lines, "Next:", f"  {result['next_command']}"])
