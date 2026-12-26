from __future__ import annotations

from pathlib import Path

from ..session import get_run, get_workflow_blockers, save_artifact
from .tool_operating_point import latest_operating_point


def _split_lines(run: dict) -> list[str]:
    """Code that repeats the run's own split; it must mirror stratum.data.splitter.run_split."""
    split = run.get("split_metadata") or {}
    strategy, p = split.get("strategy"), split.get("parameters") or {}
    if strategy == "temporal":
        return [
            f"times = parse_times(df[{p['time_col']!r}])",
            "ordered = df.assign(_time=times).sort_values('_time').drop(columns='_time')",
            f"cut = int(len(ordered) * (1 - {p['test_size']!r}))",
            f"return ordered.iloc[:cut - {p.get('gap_rows', 0)!r}], ordered.iloc[cut:]",
        ]
    if strategy == "group":
        return [
            "from sklearn.model_selection import GroupShuffleSplit",
            f"splitter = GroupShuffleSplit(n_splits=1, test_size={p['test_size']!r}, random_state={p['seed']!r})",
            f"train_rows, test_rows = next(splitter.split(df, groups=df[{p['group_col']!r}]))",
            "return df.iloc[train_rows], df.iloc[test_rows]",
        ]
    if strategy == "predefined":
        return [
            f"labels = df[{p['split_col']!r}].astype('string')",
            f"return df[labels == {p['train_value']!r}], df[labels == {p['test_value']!r}]",
        ]
    # Runs saved before splits were recorded fall back to the old fixed holdout.
    stratify = p.get("stratify", run["task"] == "classification")
    return [
        "from sklearn.model_selection import train_test_split",
        f"stratify = df[TARGET] if {stratify!r} else None",
        f"return train_test_split(df, test_size={p.get('test_size', .2)!r}, "
        f"random_state={p.get('seed', 42)!r}, stratify=stratify)",
    ]


def _script(run: dict) -> str:
    split = run.get("split_metadata") or {}
    plan = (run.get("training_policy") or {}).get("validation_plan")
    order_lines = []
    if plan:
        column = plan["time_column"]
        order_lines = [
            "# The run fitted its training rows in time order.",
            f"times = train_rows[{column!r}]",
            "if not pd.api.types.is_numeric_dtype(times):",
            "    times = parse_times(times)",
            "train_rows = train_rows.iloc[times.argsort(kind='stable')]",
        ]
    split_code = "\n".join("    " + line for line in _split_lines(run))
    order_code = "".join(f"    {line}\n" for line in order_lines)
    return f'''"""Standalone retraining script generated from a saved ML run.

It repeats the run's split ({split.get("strategy") or "default holdout"}), parameters and decision rule.
"""
import argparse
import hashlib

import joblib
import numpy as np
import pandas as pd
from stratum.columns import load_labeled, parse_times
from stratum.ml import train

TARGET = {run["target_col"]!r}
FEATURES = {run["feature_names"]!r}
PARAMS = {run["best_params"]!r}
SOURCE_SHA256 = {split.get("source_sha256")!r}
# None, or the rule chosen for this run: a positive label with a threshold or a top_k.
RULE = {latest_operating_point(run)!r}


def split_rows(df):
{split_code}


def apply_rule(model, X):
    """Boolean array: the rows RULE calls positive."""
    scores = model.predict_proba(X)[:, list(model.classes_).index(RULE["positive_label"])]
    if RULE["top_k"] is None:
        return scores >= RULE["threshold"]
    selected = np.zeros(len(scores), dtype=bool)
    selected[np.argsort(-scores, kind="stable")[:RULE["top_k"]]] = True
    return selected


def main(csv_path, output_path):
    with open(csv_path, "rb") as source:
        same_data = hashlib.sha256(source.read()).hexdigest() == SOURCE_SHA256
    if not same_data:
        print("Note: this is not the CSV the run used, so its scores and rule may not carry over.")
    df, warnings, error = load_labeled(csv_path, TARGET)
    if error:
        raise SystemExit(error["error"])
    print(*warnings, sep="\\n", end="\\n" if warnings else "")
    train_rows, test_rows = split_rows(df)
{order_code}    result = train(
        {run["task"]!r}, {run["model_name"]!r}, train_rows[FEATURES], train_rows[TARGET],
        tune=False, params=PARAMS,
    )
    print(result.evaluate(test_rows[FEATURES], test_rows[TARGET]))
    if RULE:
        selected = apply_rule(result.estimator, test_rows[FEATURES])
        hits = int((selected & (test_rows[TARGET] == RULE["positive_label"]).to_numpy()).sum())
        print(f"Rule {{RULE}}: {{hits}} correct of {{int(selected.sum())}} test rows selected")
    joblib.dump(result.estimator, output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path")
    parser.add_argument("--output", default="trained_model.joblib")
    args = parser.parse_args()
    main(args.csv_path, args.output)
'''


def run_export(model_id: str, output_path: str | None = None, sid: str | None = None) -> dict:
    run = get_run(model_id)
    if not run:
        return {"error": f"Model '{model_id}' not found. Train a model first."}
    if sid and sid != run["sid"]:
        return {"error": f"Model '{model_id}' does not belong to session '{sid}'."}
    blockers = get_workflow_blockers(run["sid"])
    if blockers:
        return {
            "error": "Export is blocked by unresolved domain decisions.",
            "sid": run["sid"],
            "recommended_action": "ask_user",
            "blocked_decisions": blockers,
        }
    try:
        code = _script(run)
    except Exception as exc:
        return {"error": f"Unable to generate export: {exc}"}
    script_path = None
    if output_path:
        script_path = Path(output_path).expanduser()
        if script_path.suffix != ".py":
            return {"error": "output_path must end in .py"}
        if script_path.exists():
            return {"error": f"Refusing to overwrite existing file: {script_path}"}
        script_path.parent.mkdir(parents=True, exist_ok=True)
        script_path.write_text(code, encoding="utf-8")
        save_artifact(run["sid"], "export_script", str(script_path), model_id=model_id)
    return {
        "sid": run["sid"], "model_id": model_id, "script": code,
        "script_path": str(script_path) if script_path else None,
        "model_path": run["artifact_path"],
        "operating_point": latest_operating_point(run),
        "warning": "Only load fitted joblib artifacts from trusted sources and compatible library versions.",
    }
