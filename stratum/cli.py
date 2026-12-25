from __future__ import annotations

import argparse
import json
import sys
import sysconfig
from pathlib import Path

from .integrations.mlflow_tracing import trace_operation


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stratum",
        description="Profile, audit, split, train, validate, report, and inspect local ML workflows.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    profile = commands.add_parser("profile", help="Profile a local CSV and save its data contract.")
    profile.add_argument("file")
    profile.add_argument("--target")
    profile.add_argument("--sid")
    profile.add_argument("--new-session", action="store_true", help="Do not reuse this file's latest session.")
    profile.add_argument("--include-values", action="store_true", help="Show values for withheld columns.")
    profile.add_argument("--goal", help="Optional concise analytical question to save in the local session.")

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
    train.add_argument("--target", required=True)
    train.add_argument("--model", default="auto")
    train.add_argument("--task", default="auto", choices=["auto", "classification", "regression"])
    train.add_argument("--sid")
    train.add_argument("--split-id")
    train.add_argument("--metric")
    train.add_argument("--metric-direction")
    train.add_argument("--exclude-feature", action="append", dest="exclude_features")
    train.add_argument("--audit-mode", choices=["required", "exploratory"], default="required")
    train.add_argument("--n-trials", type=int)
    train.add_argument("--timeout", type=int)
    train.add_argument("--search-space", help="JSON object of model parameter ranges")
    train.add_argument("--search-space-mode", choices=["replace", "extend"], default="replace")
    train.add_argument("--params", help="JSON object of fixed model parameters; alone, fits without tuning")

    validate = commands.add_parser("validate", help="Evaluate a saved model on labeled CSV data.")
    validate.add_argument("model_id")
    validate.add_argument("file")
    validate.add_argument("--target")
    validate.add_argument("--sid")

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
    report.add_argument("--format", choices=["json", "html"], default="json")
    report.add_argument("--output", help="Optional output file; HTML defaults to stdout.")

    artifacts = commands.add_parser("artifacts", help="List artifacts recorded for a session.")
    artifacts.add_argument("--sid")
    artifacts.add_argument("--file")

    sessions = commands.add_parser("sessions", help="List recent local sessions.")
    sessions.add_argument("--limit", type=int, default=20)

    commands.add_parser(
        "skill", help="Print the path to Stratum's bundled agent workflow skill."
    )
    return parser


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
            search_space = json.loads(args.search_space) if args.search_space else None
            params = json.loads(args.params) if args.params else None
        except json.JSONDecodeError as exc:
            return {"error": f"Invalid --search-space JSON: {exc}"}

        return run_train(
            args.file, args.target, model=args.model, task=args.task, sid=args.sid,
            split_id=args.split_id, metric=args.metric, metric_direction=args.metric_direction,
            exclude_features=args.exclude_features, audit_mode=args.audit_mode,
            n_trials=args.n_trials, timeout=args.timeout, search_space=search_space,
            search_space_mode=args.search_space_mode, params=params,
        )
    if args.command == "validate":
        from .tools.tool_validate import run_validate

        return run_validate(args.model_id, args.file, target=args.target, sid=args.sid)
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
    args = _parser().parse_args(argv)
    try:
        with trace_operation(f"cli.{args.command}", vars(args)) as trace:
            result = _execute(args)
            trace.capture_result(result)
        result = trace.attach(result)
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    if args.command == "report" and args.format == "html" and "error" not in result:
        from .html_report import render_report_html

        output = render_report_html(result)
        if args.output:
            path = Path(args.output).expanduser()
            if path.exists():
                print(json.dumps({"error": f"Refusing to overwrite existing file: {path}"}))
                return 1
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(output, encoding="utf-8")
            print(json.dumps({"output_path": str(path)}))
        else:
            sys.stdout.write(output)
        return 0
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 1 if "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
