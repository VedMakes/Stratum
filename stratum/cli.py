from __future__ import annotations

import argparse
import json
import sys
import sysconfig
from pathlib import Path

from .integrations.mlflow_tracing import trace_operation


START = """Catch the mistakes that make a model look better than it is, and see why.

  stratum inspect YOUR_DATA.csv   check your data; it gives you the next command to run
  stratum learn                   see the common traps on made-up data

All commands: stratum --help"""


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratum",
        description="Catch the mistakes that make a model look better than it is, and see why.",
    )
    commands = parser.add_subparsers(dest="command")

    inspect = commands.add_parser("inspect", help="Start here: the main risk in a CSV and the next command to run.")
    inspect.add_argument("file")
    inspect.add_argument("--target", help="Column to predict.")

    _add_day_first(inspect)

    learn = commands.add_parser("learn", help="See what each common trap does to a score, in seconds.")
    learn.add_argument("what", nargs="?", metavar="TOPIC_OR_FILE", help="Leave empty to list the topics.")
    learn.add_argument("--target", help="Column to predict, when you give your own file.")

    profile = commands.add_parser("profile", help="Profile a local CSV and save its data contract.")
    profile.add_argument("file")
    profile.add_argument("--target")
    profile.add_argument("--sid")
    profile.add_argument("--new-session", action="store_true", help="Do not reuse this file's latest session.")
    profile.add_argument("--include-values", action="store_true", help="Show values for withheld columns.")
    profile.add_argument("--goal", help="Optional concise analytical question to save in the local session.")

    _add_day_first(profile)

    audit = commands.add_parser("audit", help="Inspect a dataset for modelling risks.")
    audit.add_argument("file")
    audit.add_argument("--target", required=True)
    audit.add_argument("--sid")

    association = commands.add_parser("association", help="Analyze selected features against a binary outcome.")
    association.add_argument("file")
    association.add_argument("--outcome", required=True)
    association.add_argument("--positive-label", required=True)
    association.add_argument("--feature", action="append", dest="features", required=True)
    association.add_argument("--sid")
    association.add_argument("--bootstrap-samples", type=int, default=1000)
    association.add_argument("--seed", type=int, default=42)

    split = commands.add_parser("split", help="Create a persisted train/test split.")
    split.add_argument("file")
    split.add_argument("--target", required=True)
    split.add_argument("--mode", choices=["random", "stratified", "group", "temporal", "predefined"], default="stratified")
    split.add_argument("--time-col")
    split.add_argument("--group-col")
    split.add_argument("--split-col")
    split.add_argument("--test-size", type=float, default=.2)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--gap-rows", type=int, default=0)
    split.add_argument("--sid")

    train = commands.add_parser("train", help="Train a model and persist its run/provenance.")
    train.add_argument("file")
    train.add_argument("--target", required=True, help="Column to predict.")
    train.add_argument("--model", default="auto", help="For example random_forest; auto picks one that fits the data.")
    train.add_argument("--task", default="auto", choices=["auto", "classification", "regression"],
                       help="Predict a category or a number; auto decides from the target.")
    train.add_argument("--sid")
    design = train.add_mutually_exclusive_group()
    design.add_argument("--split-id")
    design.add_argument("--time-col", help="Test on the latest rows by this column.")
    design.add_argument("--group-col", help="Keep rows sharing this value on one side of the split.")
    train.add_argument("--metric", help="Score to optimise, for example balanced_accuracy or r2.")
    train.add_argument("--positive-label", help="The class to catch, for metrics such as precision and recall.")
    _add_day_first(train)
    train.add_argument("--metric-direction", help="Only for custom metrics: maximize or minimize.")
    train.add_argument(
        "--exclude-feature", action="append", dest="exclude_features",
        help="Leave out a column. Repeat it, or separate names with commas.",
    )
    train.add_argument(
        "--keep-feature", action="append", dest="keep_features",
        help="Use a flagged column after checking it is known before the outcome.",
    )
    train.add_argument("--audit-mode", choices=["required", "exploratory"], default="required")
    train.add_argument("--n-trials", type=int, help="How many settings to try.")
    train.add_argument("--timeout", type=int, help="Most seconds to spend trying settings.")
    train.add_argument("--search-space", help="JSON object of model parameter ranges")
    train.add_argument("--search-space-mode", choices=["replace", "extend"], default="replace")
    train.add_argument("--params", help="JSON object of fixed model parameters; alone, fits without tuning")

    validate = commands.add_parser("validate", help="Evaluate a saved model on labeled CSV data.")
    validate.add_argument("model_id", help="The run_... name printed by train.")
    validate.add_argument("file", help="CSV with the same columns, including the true answers.")
    validate.add_argument("--target")
    validate.add_argument("--sid")

    predict = commands.add_parser("predict", help="Score new rows with a saved model.")
    predict.add_argument("model_id", help="The run_... name printed by train.")
    predict.add_argument("file", help="CSV with the same columns; the answers can be missing.")
    predict.add_argument("--output", help="CSV file for all scored rows.")
    predict.add_argument("--positive-label")
    predict.add_argument("--threshold", type=float)
    predict.add_argument("--top-k", type=int)

    export = commands.add_parser("export", help="Write a script that repeats a run's split and training.")
    export.add_argument("model_id")
    export.add_argument("--output", help="New .py file; without it the script is only printed in the JSON.")

    drift = commands.add_parser("drift", help="Compare reference/current CSV feature distributions.")
    drift.add_argument("reference")
    drift.add_argument("current")
    drift.add_argument("--target")
    drift.add_argument("--sid")
    _add_drift_thresholds(drift)

    drift_current = commands.add_parser("drift-current", help="Monitor against a model's training-time feature profile.")
    drift_current.add_argument("model_id")
    drift_current.add_argument("file")
    drift_current.add_argument("--sid")
    _add_drift_thresholds(drift_current)

    recommend = commands.add_parser("recommend", help="Recommend next steps from saved session evidence.")
    recommend.add_argument("--sid")
    recommend.add_argument("--file")

    report = commands.add_parser("report", help="Generate a JSON or HTML session report.")
    report.add_argument("--sid")
    report.add_argument("--file")
    report.add_argument("--format", choices=["json", "html"], help="Default: html if --output ends in .html, else json.")
    report.add_argument("--output", help="Optional output file; without it the report is printed.")

    artifacts = commands.add_parser("artifacts", help="List artifacts recorded for a session.")
    artifacts.add_argument("--sid")
    artifacts.add_argument("--file")

    sessions = commands.add_parser("sessions", help="List recent local sessions.")
    sessions.add_argument("--limit", type=int, default=20)

    commands.add_parser(
        "skill", help="Print the path to Stratum's bundled agent workflow skill."
    )
    for command in commands.choices.values():
        command.add_argument("--json", action="store_true", help="Print JSON; the default when output is piped.")
    return parser


def _column_names(file: str, names: list[str] | None) -> list[str] | None:
    """Allow `--exclude-feature a,b` as well as repeating the flag."""
    if not names or not any("," in name for name in names):
        return names
    from .common import Stop, load_csv

    try:
        columns = set(load_csv(file).columns)
    except Stop:  # The command itself reports a file it cannot read.
        columns = set()
    return [
        part for name in names
        for part in ([name] if name in columns else [item.strip() for item in name.split(",") if item.strip()])
    ]


def _add_day_first(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--day-first", action="append", metavar="COLUMN",
        help="This date column is written day first (31/12/2024). Stratum remembers it for this file.",
    )


def _add_drift_thresholds(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--psi-mild-threshold", type=float, default=.1)
    parser.add_argument("--psi-significant-threshold", type=float, default=.2)
    parser.add_argument("--psi-high-threshold", type=float, default=.5)
    parser.add_argument("--p-value-threshold", type=float, default=.05)


def _execute(args: argparse.Namespace) -> dict:
    if args.command == "skill":
        relative_path = Path("share/stratum/skills/stratum-ml-workflow/SKILL.md")
        candidates = (
            Path(__file__).resolve().parents[1] / "skills/stratum-ml-workflow/SKILL.md",
            Path(sysconfig.get_path("data")) / relative_path,
        )
        for path in candidates:
            if path.is_file():
                return {"skill_path": str(path)}
        return {
            "error": "Stratum's bundled agent workflow skill is missing from this installation."
        }
    if getattr(args, "day_first", None):
        from .columns import state_day_first
        from .common import Stop

        try:
            state_day_first(args.file, _column_names(args.file, args.day_first))
        except Stop as stop:
            return stop.reply
    if args.command == "inspect":
        from .first_look import run_inspect

        return run_inspect(args.file, target=args.target)
    if args.command == "learn":
        from .learn import run_learn

        return run_learn(args.what, target=args.target)
    if args.command == "profile":
        from .data.profiler import run_profile

        return run_profile(args.file, target=args.target, sid=args.sid, goal=args.goal,
                           new_session=args.new_session, include_values=args.include_values)
    if args.command == "audit":
        from .tools.tool_audit import run_audit

        return run_audit(args.file, args.target, sid=args.sid)
    if args.command == "association":
        from .tools.tool_association import run_association

        return run_association(
            args.file, args.outcome, args.positive_label, args.features,
            sid=args.sid, bootstrap_samples=args.bootstrap_samples, seed=args.seed,
        )
    if args.command == "split":
        from .data.splitter import run_split

        return run_split(
            args.file, args.target, mode=args.mode, time_col=args.time_col,
            group_col=args.group_col, split_col=args.split_col,
            test_size=args.test_size, seed=args.seed, gap_rows=args.gap_rows, sid=args.sid,
        )
    if args.command == "train":
        from .tools.tool_train import run_train

        try:
            option = "--search-space"
            search_space = json.loads(args.search_space) if args.search_space else None
            option = "--params"
            params = json.loads(args.params) if args.params else None
        except json.JSONDecodeError as exc:
            return {"error": f"Invalid {option} JSON: {exc}"}

        from .first_look import keep_features, session_for

        args.exclude_features = _column_names(args.file, args.exclude_features)
        args.keep_features = _column_names(args.file, args.keep_features)
        sid, split_id = args.sid or session_for(args.file, args.target), args.split_id
        if args.keep_features:
            error = keep_features(sid, args.keep_features)
            if error:
                return error
        if args.time_col or args.group_col:
            from .data.splitter import run_split

            split = run_split(
                args.file, args.target, mode="temporal" if args.time_col else "group",
                time_col=args.time_col, group_col=args.group_col, sid=sid,
            )
            if "error" in split:
                return split
            sid, split_id = split["sid"], split["split_id"]
        return run_train(
            args.file, args.target, model=args.model, task=args.task, sid=sid,
            split_id=split_id, metric=args.metric, metric_direction=args.metric_direction,
            positive_label=args.positive_label,
            exclude_features=args.exclude_features, audit_mode=args.audit_mode,
            n_trials=args.n_trials, timeout=args.timeout, search_space=search_space,
            search_space_mode=args.search_space_mode, params=params,
        )
    if args.command == "validate":
        from .tools.tool_validate import run_validate

        return run_validate(args.model_id, args.file, target=args.target, sid=args.sid)
    if args.command == "predict":
        from .tools.tool_predict import run_predict

        return run_predict(
            args.model_id, args.file, output_path=args.output,
            positive_label=args.positive_label, threshold=args.threshold, top_k=args.top_k,
        )
    if args.command == "export":
        from .tools.tool_export import run_export

        return run_export(args.model_id, output_path=args.output)
    if args.command == "drift":
        from .data.drift import run_drift

        return run_drift(
            args.reference, args.current, target=args.target, sid=args.sid,
            psi_mild_threshold=args.psi_mild_threshold,
            psi_significant_threshold=args.psi_significant_threshold,
            psi_high_threshold=args.psi_high_threshold,
            p_value_threshold=args.p_value_threshold,
        )
    if args.command == "drift-current":
        from .tools.tool_drift_current import run_drift_current

        return run_drift_current(
            args.model_id, args.file, sid=args.sid,
            psi_mild_threshold=args.psi_mild_threshold,
            psi_significant_threshold=args.psi_significant_threshold,
            psi_high_threshold=args.psi_high_threshold,
            p_value_threshold=args.p_value_threshold,
        )
    if args.command == "recommend":
        from .tools.tool_recommend import run_recommend

        return run_recommend(sid=args.sid, file=args.file)
    if args.command == "report":
        from .tools.tool_report import run_report

        if not args.sid and not args.file:
            from .session import latest_session_id

            args.sid = latest_session_id()
            if not args.sid:
                return {"error": "Nothing to report yet. Start with: stratum inspect YOUR_DATA.csv"}
        return run_report(sid=args.sid, file=args.file)
    if args.command == "sessions":
        from .tools.tool_status import run_sessions

        return run_sessions(limit=args.limit)
    if args.command == "artifacts":
        from .session import get_artifacts
        from .tools.tool_status import run_status

        status = run_status(sid=args.sid, file=args.file)
        if "error" in status:
            return status
        return {"sid": status["sid"], "artifacts": get_artifacts(status["sid"])}
    return {"error": f"Unknown command: {args.command}"}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        print(START)
        return 0
    args.argv = argv
    readable = not args.json and sys.stdout.isatty()
    if args.command == "train" and readable:
        print("Training... this can take a few minutes.", file=sys.stderr)
    if args.command == "learn" and args.what and readable:
        print("Measuring...", file=sys.stderr)
    try:
        with trace_operation(f"cli.{args.command}", vars(args)) as trace:
            result = _execute(args)
            trace.capture_result(result)
        result = trace.attach(result)
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    if args.command == "report" and args.format is None:
        args.format = "html" if (args.output or "").lower().endswith((".html", ".htm")) else "json"
    if args.command == "report" and (args.output or args.format == "html") and "error" not in result:
        from .html_report import render_report_html

        output = (render_report_html(result) if args.format == "html"
                  else json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n")
        if args.output:
            path = Path(args.output).expanduser()
            if path.exists():
                message = f"{path} already exists. Choose another --output name."
                print(f"Stopped: {message}" if readable else json.dumps({"error": message}))
                return 1
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(output, encoding="utf-8")
            opening = " Open it in a browser." if args.format == "html" else ""
            print(f"Wrote {path}.{opening}" if readable else json.dumps({"output_path": str(path)}))
        else:
            sys.stdout.write(output)
        return 0
    if readable:
        from .first_look import RENDERERS, render_error

        if "error" in result:
            print(render_error(result))
            return 1
        if args.command in RENDERERS:
            print(RENDERERS[args.command](result, args))
            return 0
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
