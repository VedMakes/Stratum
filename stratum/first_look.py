"""Plain-language first run for the command line: `stratum inspect` and readable `stratum train` output."""
from __future__ import annotations

import shlex

from .columns import has_id_name, labeled_rows, unclear_date_order
from .common import load_csv, tool
from .data.profiler import run_profile
from .learn import render_learn
from .plain import METRIC_WORDS
from .session import find_reusable_session, get_flags, get_run, resolve_flag
from .tools.tool_audit import run_audit, saved_audits

BLOCKING_CONFIDENCE = .85  # stratum_train refuses unreviewed leakage/ID columns from here up.
RISK_ORDER = ("leakage", "id_col", "temporal", "imbalance", "null_pattern")


def _explain(flag: dict, target: str) -> dict:
    kind, column = flag["flag_type"], flag["column_name"]
    title, why, question = {
        "leakage": (
            f"`{column}` tracks `{target}` suspiciously closely.",
            "If it is only known after the outcome, the model scores well here and fails in real use.",
            f"Do you know `{column}` at the moment you need the prediction?",
        ),
        "id_col": (
            f"`{column}` looks like an ID.",
            "A model can memorise IDs, which says nothing about new rows.",
            f"Can the same `{column}` appear on more than one row?",
        ),
        "temporal": (
            f"`{column}` is a date.",
            "Testing on randomly chosen rows lets the model learn from the future, so the score is too good.",
            f"Will you use the model on rows later than the ones in this file, going by `{column}`?",
        ),
        "imbalance": (
            f"One `{target}` value is rare.",
            "A model that never predicts it can still have high accuracy.",
            "Which mistake is worse: missing a rare case, or raising a false alarm?",
        ),
        "null_pattern": (
            f"`{column}` has missing values that need a look.",
            "Values can be missing for a reason connected to the outcome.",
            f"Why is `{column}` sometimes empty?",
        ),
    }[kind]
    return {
        "type": kind, "column": column, "title": title, "why_it_matters": why,
        "question": question, "evidence": flag["reasoning"], "confidence": flag["confidence"],
    }


def _command(*parts: str) -> str:
    return shlex.join(["stratum", *parts])


@tool
def run_inspect(file: str, target: str | None = None) -> dict:
    notes = []
    if target is None:
        df = load_csv(file)
        notes = df.attrs["notes"]
    else:
        df, notes = labeled_rows(file, target)
    profile = run_profile(file, target=target)
    if "error" in profile:
        return profile
    result = {
        "sid": profile["sid"], "file": file, "target": target,
        "rows": len(df), "columns": [str(name) for name in df.columns], "notes": notes,
    }
    if target is None:
        return {
            **result, "risks": [], "question": "Which column do you want to predict?",
            "next_command": f"{_command('inspect', file)} --target COLUMN",
        }

    # Audit once per file version, so answers already given to its flags are kept.
    audits = saved_audits(profile["sid"], file, target)
    if audits:
        flag_ids = set(audits[-1]["metadata"]["flag_ids"])
    else:
        audit = run_audit(file, target, sid=profile["sid"])
        if "error" in audit:
            return audit
        flag_ids = {flag["flag_id"] for flag in audit["flags"]}
    flags = [
        flag for flag in get_flags(profile["sid"])
        if flag["flag_id"] in flag_ids and flag["status"] != "rejected"
    ]
    flags.sort(key=lambda flag: (
        flag["flag_type"] in {"leakage", "id_col"} and flag["confidence"] < BLOCKING_CONFIDENCE,
        RISK_ORDER.index(flag["flag_type"]), -flag["confidence"],
    ))
    risks = [_explain(flag, target) for flag in flags]
    notes += [
        f"Check: dates in `{name}` could be day first or month first. Stratum reads them month first; if that is "
        f"wrong, run this again with --day-first {shlex.quote(str(name))}."
        for name in (flag["column_name"] for flag in flags if flag["flag_type"] == "temporal")
        if unclear_date_order(df[name])
    ]

    time_col = next((flag["column_name"] for flag in flags if flag["flag_type"] == "temporal"), None)
    # An ID that repeats marks rows that belong together, so they must not straddle the split.
    repeating = next((
        str(name) for name in df.columns
        if name not in {target, time_col} and has_id_name(name) and not df[name].isna().any()
        and 2 <= df[name].nunique() < len(df)
    ), None)
    group_col = None if time_col else repeating  # train splits by one or the other
    excluded = dict.fromkeys(
        flag["column_name"] for flag in flags
        if flag["flag_type"] in {"leakage", "id_col"} and flag["confidence"] >= BLOCKING_CONFIDENCE
        and flag["column_name"] != group_col
    )
    command = ["train", file, "--target", target]
    if time_col:
        command += ["--time-col", time_col]
        # A raw date is a different value on nearly every row, so models cannot learn from it.
        excluded.update(dict.fromkeys(flag["column_name"] for flag in flags if flag["flag_type"] == "temporal"))
    elif group_col:
        command += ["--group-col", group_col]
    for column in excluded:
        command += ["--exclude-feature", column]
    if any(flag["flag_type"] == "imbalance" for flag in flags):
        command += ["--metric", "balanced_accuracy"]
    return {
        **result, "risks": risks,
        "question": risks[0]["question"] if risks else None,
        "excluded_features": list(excluded), "time_col": time_col, "group_col": repeating,
        "learn_command": _command("learn", file, "--target", target)
        if repeating or any(item["type"] != "null_pattern" for item in risks) else None,
        "next_command": _command(*command),
    }


def session_for(file: str, target: str) -> str | None:
    session = find_reusable_session(file, target)
    return session["sid"] if session else None


def keep_features(sid: str | None, columns: list[str]) -> dict | None:
    """Record that the user reviewed these columns' leakage/ID flags and wants them used."""
    if not sid:
        return {"error": "Run 'stratum inspect' on this file and target before using --keep-feature."}
    flags = [flag for flag in get_flags(sid) if flag["flag_type"] in {"leakage", "id_col"}]
    unknown = sorted(set(columns) - {flag["column_name"] for flag in flags})
    if unknown:
        return {"error": f"No leakage or ID finding to dismiss for: {', '.join(unknown)}"}
    for flag in flags:
        if flag["column_name"] in columns:
            resolve_flag(flag["flag_id"], "rejected", "Kept by the user with --keep-feature.")
    return None


def render_inspect(result: dict) -> str:
    lines = [f"{result['file']}: {result['rows']:,} rows, {len(result['columns'])} columns"]
    lines += result["notes"]
    if result["target"] is None:
        lines += ["Columns: " + ", ".join(result["columns"]), "", result["question"]]
    elif not result["risks"]:
        lines += ["", "No common problems found. That does not prove the data is sound."]
    else:
        main, *others = result["risks"]
        lines += [
            "", f"Main risk: {main['title']}", f"  Why it matters: {main['why_it_matters']}",
            f"  Evidence: {main['evidence']}", "", f"Question for you: {main['question']}",
        ]
        if others:
            lines += ["", "Also check:", *(f"  - {item['title']} {item['why_it_matters']}" for item in others[:4])]
            if len(others) > 4:
                lines.append(f"  - and {len(others) - 4} more (use --json to see all)")
    lines += ["", "Next:", f"  {result['next_command']}"]
    if result.get("excluded_features"):
        lines.append(
            "This leaves out: " + ", ".join(result["excluded_features"])
            + ". To use a flagged column anyway, swap its --exclude-feature for --keep-feature."
        )
    if result.get("learn_command"):
        lines += ["", "See what this does to your score:", f"  {result['learn_command']}"]
    return "\n".join(lines)


def _without_model(argv: list[str]) -> list[str]:
    """The same command without the flags that only suit the model it named."""
    tied = ("--model", "--params", "--search-space", "--search-space-mode")
    kept, skip = [], False
    for item in argv:
        if not skip and item.split("=", 1)[0] not in tied:
            kept.append(item)
        skip = item in tied
    return kept


def render_train(result: dict, args) -> str:
    summary = result["summary"]
    lines = [
        f"Trained {result['model_name']} to predict `{args.target}`.", "",
        f"Result: {summary['verdict']}", *(f"  {item}" for item in summary["why"]),
    ]
    if summary["warnings"]:
        lines += ["", "Before you trust this:", *(f"  - {item}" for item in summary["warnings"])]
    lines += ["", "Next:", *(f"  - {item}" for item in summary["next"])]
    report = _command("report", "--sid", result["sid"], "--format", "html", "--output", "report.html")
    if summary["beats_guessing"]:
        lines += [
            f"  {_command('validate', result['model_id'])} LABELED_ROWS.csv",
            f"  {report}",
            f"  {_command('predict', result['model_id'])} NEW_ROWS.csv --output predictions.csv",
            f"  {_command('export', result['model_id'], '--output', 'retrain.py')}",
        ]
    else:
        simple = "logistic_regression" if result["task"] == "classification" else "polynomial_regression"
        other = "random_forest" if result["model_name"] != "random_forest" else simple
        lines += [f"  {_command(*_without_model(args.argv), '--model', other)}", f"  {report}"]
    return "\n".join(lines)


def render_predict(result: dict, args) -> str:
    lines = [f"Scored {result['rows_scored']:,} rows with {result['model_id']}."]
    if result["class_distribution"]:
        lines.append("Predicted: " + ", ".join(f"{k} on {v:,}" for k, v in result["class_distribution"].items()))
    lines += [f"  Warning: {item}" for item in result["warnings"]]
    if result["output_path"]:
        return "\n".join([*lines, f"Saved every row to {result['output_path']}"])
    lines += [f"  row {row['row_index'] + 1}: {row['prediction']}" for row in result["predictions"][:10]]
    return "\n".join([*lines, "Add --output predictions.csv to save every row."])


def render_validate(result: dict, args) -> str:
    lines = [f"Checked {result['model_id']} on {result['rows_evaluated']:,} rows."]
    comparison = ((get_run(result["model_id"]) or {}).get("evaluation") or {}).get("comparison") or {}
    metric = comparison.get("metric")
    now, before = result["metrics"].get(metric), comparison.get("model_score")
    if now is None or before is None:
        shown = {name: value for name, value in result["metrics"].items() if isinstance(value, float)}
        return "\n".join([*lines, *(f"  {name}: {value:.3f}" for name, value in shown.items())])
    words = METRIC_WORDS.get(metric)
    worse = (before - now if comparison.get("direction") != "minimize" else now - before) > .1 * abs(before)
    lines.append(f"  {metric}{f' ({words})' if words else ''}: {now:.3f} here, {before:.3f} when it was trained.")
    lines.append(
        "  Clearly worse than in training: these rows differ from the ones it learned from, or the first score was too good."
        if worse else "  In line with training. This only counts if the model has never seen these rows."
    )
    return "\n".join(lines)


def render_export(result: dict, args) -> str:
    if not result["script_path"]:
        return result["script"]
    return (
        f"Wrote {result['script_path']}. It repeats this run's split and training.\n\nNext:\n"
        f"  python {shlex.quote(result['script_path'])} YOUR_DATA.csv"
    )


def render_report(result: dict, args) -> str:
    summary = result["summary"]
    command = _command("report", "--sid", result["sid"], "--format", "html", "--output", "report.html")
    if not summary:
        return f"No model has been trained on {result['dataset']} yet. Start with: stratum inspect"
    return "\n".join([
        f"Best model for {result['dataset']}: {summary['verdict']}", *(f"  {item}" for item in summary["why"]),
        "", "Full report:", f"  {command}",
    ])


RENDERERS = {
    "inspect": lambda result, args: render_inspect(result), "train": render_train, "predict": render_predict,
    "export": render_export, "report": render_report, "validate": render_validate,
    "learn": lambda result, args: render_learn(result),
}


def render_error(result: dict) -> str:
    lines = [f"Stopped: {result['error']}"]
    for column in dict.fromkeys(flag["column_name"] for flag in result.get("blocked_flags", [])):
        lines.append(
            f"  {column}: add --exclude-feature {shlex.quote(column)}, or --keep-feature "
            f"{shlex.quote(column)} if you have checked it is known before the outcome."
        )
    if result.get("metric_examples"):
        lines.append("  Add --metric with one of: " + ", ".join(result["metric_examples"]))
    lines += [f"  Needs an answer: {item['question']}" for item in result.get("blocked_decisions", [])]
    return "\n".join(lines)
