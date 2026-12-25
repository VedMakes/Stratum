"""Plain-language first run for the command line: `stratum inspect` and readable `stratum train` output."""
from __future__ import annotations

import shlex

from .audit import ID_PATTERN
from .common import load_csv
from .data.profiler import run_profile
from .data.splitter import file_sha256
from .session import find_reusable_session, get_artifacts, get_flags, resolve_flag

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


def run_inspect(file: str, target: str | None = None) -> dict:
    df, error = load_csv(file, target)
    if error:
        return error
    profile = run_profile(file, target=target)
    if "error" in profile:
        return profile
    result = {
        "sid": profile["sid"], "file": file, "target": target,
        "rows": len(df), "columns": [str(name) for name in df.columns],
    }
    if target is None:
        return {
            **result, "risks": [], "question": "Which column do you want to predict?",
            "next_command": f"{_command('inspect', file)} --target COLUMN",
        }

    # Audit once per file version, so answers already given to its flags are kept.
    fingerprint = file_sha256(file)
    audits = [
        item["metadata"] for item in get_artifacts(profile["sid"], kind="audit")
        if item["metadata"].get("source_sha256") == fingerprint and item["metadata"].get("target") == target
    ]
    if audits:
        flag_ids = set(audits[-1]["flag_ids"])
    else:
        from .tools.tool_audit import run_audit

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

    time_col = next((flag["column_name"] for flag in flags if flag["flag_type"] == "temporal"), None)
    # An ID that repeats marks rows that belong together, so they must not straddle the split.
    group_col = None if time_col else next((
        str(name) for name in df.columns
        if name != target and ID_PATTERN.search(str(name)) and not df[name].isna().any()
        and 2 <= df[name].nunique() < len(df)
    ), None)
    excluded = dict.fromkeys(
        flag["column_name"] for flag in flags
        if flag["flag_type"] in {"leakage", "id_col"} and flag["confidence"] >= BLOCKING_CONFIDENCE
        and flag["column_name"] != group_col
    )
    command = ["train", file, "--target", target]
    if time_col:
        command += ["--time-col", time_col]
        excluded[time_col] = None
    elif group_col:
        command += ["--group-col", group_col]
    for column in excluded:
        command += ["--exclude-feature", column]
    if any(flag["flag_type"] == "imbalance" for flag in flags):
        command += ["--metric", "balanced_accuracy"]
    return {
        **result, "risks": risks,
        "question": risks[0]["question"] if risks else None,
        "excluded_features": list(excluded),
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
    return "\n".join(lines)


def render_train(result: dict, target: str) -> str:
    comparison = result["evaluation"]["comparison"]
    lines = [f"Trained {result['model_name']} to predict `{target}`."]
    if "model_score" in comparison:
        verdict = "better than guessing" if comparison["model_beats_baseline"] else "NOT better than guessing"
        if comparison["model_beats_baseline"] and result["split_metadata"]["test_rows"] < 30:
            verdict = "looks better than guessing, but there are too few test rows to be sure"
        better = "higher" if comparison["direction"] == "maximize" else "lower"
        lines += [
            "", f"Result: {verdict}.",
            f"  Tested on {result['split_metadata']['test_rows']:,} rows the model did not train on.",
            f"  {comparison['metric']} ({better} is better): model {comparison['model_score']:.3f}, "
            f"simple guess {comparison['baseline_score']:.3f}",
        ]
    else:
        lines += ["", f"Result: not assessed. {comparison['reason']}"]
    top = [str(item["name"]) for item in result["top_features"][:3]]
    if top:
        lines.append("  Relies most on: " + ", ".join(top))
    warnings = result["evaluation"]["warnings"]
    if warnings:
        lines += ["", "Before you trust this:", *(f"  - {item}" for item in warnings)]
    return "\n".join([
        *lines, "", "Next:",
        f"  {_command('report', '--sid', result['sid'], '--format', 'html', '--output', 'report.html')}",
        f"  {_command('predict', result['model_id'])} NEW_ROWS.csv --output predictions.csv",
        f"  {_command('export', result['model_id'], '--output', 'retrain.py')}",
    ])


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
