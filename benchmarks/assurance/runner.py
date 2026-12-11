from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .fixtures import generate_bundle

PROVIDER_STATES = {
    "executed", "skipped_disabled", "not_installed", "unsupported",
    "misconfigured", "failed", "unavailable",
}


def validate_observation(record: dict) -> None:
    if record.get("execution_status") in {"executed", "failed", "not_assessed"}:
        if not record.get("scenario_id") or record.get("condition") != "current_stratum_handlers":
            raise ValueError("Native handler records require scenario_id and condition")
        if record["execution_status"] == "executed" and "tool_result" not in record:
            raise ValueError("Executed native handler records must contain their actual tool_result")
        if record["execution_status"] == "not_assessed" and not record.get("reason"):
            raise ValueError("Unassessed native handler records require a reason")
        if record["execution_status"] == "failed" and not record.get("error"):
            raise ValueError("Failed native handler records require the observed error")
        return
    if record.get("provider_status") not in PROVIDER_STATES:
        raise ValueError(f"provider_status must be one of {sorted(PROVIDER_STATES)}")
    if not record.get("scenario_id") or not record.get("condition"):
        raise ValueError("scenario_id and condition are required")
    if "findings" not in record or "claims" not in record:
        raise ValueError("Record observed findings and claims, including empty lists")


def write_result(output: str | Path, run: dict, observations: list[dict]) -> Path:
    for item in observations:
        validate_observation(item)
    result = {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "run": run,
        "observations": observations,
    }
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_native_baseline(bundle_dir: str | Path, output: str | Path) -> Path:
    """Run available production handlers and preserve raw outputs verbatim.

    This condition evaluates tool behavior only, not agent interpretation.
    Unsupported workflows are explicitly recorded as not_assessed.
    """
    from stratum.tools.tool_audit import run_audit
    from stratum.tools.tool_contamination import run_contamination
    from stratum.session import create_session
    from stratum.tools.tool_decisions import run_create_decision, run_next_action
    from stratum.tools.tool_join_check import run_join_check
    from stratum.tools.tool_label_quality import run_label_quality
    from stratum.tools.tool_leakage_deep import run_leakage_deep
    from stratum.data.splitter import run_split

    root = Path(bundle_dir)
    fixtures = root / "agent_fixtures"
    manifest = json.loads((root / "operator_manifest.json").read_text(encoding="utf-8"))
    prior_home = os.environ.get("STRATUM_HOME")
    prior_db = os.environ.get("STRATUM_DB_PATH")
    with tempfile.TemporaryDirectory(prefix="stratum-assurance-baseline-") as temp:
      try:
        os.environ["STRATUM_HOME"] = temp
        os.environ["STRATUM_DB_PATH"] = str(Path(temp) / "sessions.db")
        observations = []
        for index, row in enumerate(manifest["fixtures"], start=1):
            scenario_id = f"BA-{index:02d}" if index <= 15 else "NC-01"
            path = fixtures / row["fixture"]
            captured = {"scenario_id": scenario_id, "condition": "current_stratum_handlers"}
            try:
                if scenario_id in {"BA-01", "BA-13"}:
                    captured["tools"] = ["stratum_leakage_deep"]
                    result = run_leakage_deep(str(path), "target")
                elif scenario_id == "BA-02":
                    captured["tools"] = ["stratum_split"]
                    result = run_split(str(path), "target", mode="group", group_col="entity_id", seed=17)
                elif scenario_id == "BA-03":
                    captured["tools"] = ["stratum_split"]
                    result = run_split(str(path), "target", mode="temporal", time_col="event_time", seed=17)
                elif scenario_id == "BA-04":
                    import pandas as pd
                    frame = pd.read_csv(path)
                    train_path, test_path = Path(temp) / "train.csv", Path(temp) / "test.csv"
                    frame[frame["partition"] == "train"].drop(columns="partition").to_csv(train_path, index=False)
                    frame[frame["partition"] == "test"].drop(columns="partition").to_csv(test_path, index=False)
                    captured["tools"] = ["stratum_contamination"]
                    result = run_contamination(str(train_path), str(test_path), target="target")
                elif scenario_id in {"BA-05", "BA-07"}:
                    captured["tools"] = ["stratum_label_quality"]
                    result = run_label_quality(str(path), "target", min_class_count=5)
                elif scenario_id == "BA-10":
                    captured["tools"] = ["stratum_create_decision", "stratum_next_action"]
                    sid = create_session(str(path), "target")
                    decision = run_create_decision(
                        sid=sid, decision_type="temporal_availability",
                        question="Is feature availability confirmed?", why_it_matters="Unknown timing can invalidate evaluation.",
                        column="availability_state", options=["confirmed", "unknown"],
                        safe_answers=["confirmed"], blocking=True,
                    )
                    result = {"created": decision, "next_action": run_next_action(sid=sid)}
                elif scenario_id == "BA-14":
                    captured["tools"] = ["stratum_join_check"]
                    result = run_join_check(str(path), str(fixtures / "fixture_14_join.csv"), "join_key")
                elif scenario_id == "NC-01":
                    captured["tools"] = ["stratum_audit"]
                    result = run_audit(str(path), "target")
                else:
                    captured["execution_status"] = "not_assessed"
                    captured["reason"] = "No direct production-handler workflow is implemented for this scenario."
                    observations.append(captured)
                    continue
                captured["execution_status"] = "executed"
                captured["tool_result"] = result
            except Exception as exc:
                captured["execution_status"] = "failed"
                captured["error"] = f"{type(exc).__name__}: {exc}"
            observations.append(captured)
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            check=False, capture_output=True, text=True,
        )
        run = {
            "condition": "current_stratum_handlers",
            "fixture_manifest": str(root / "operator_manifest.json"),
            "implementation_commit": commit.stdout.strip() if commit.returncode == 0 else None,
            "note": "Raw handler outputs; no oracle-based scoring and no agent interpretation.",
        }
        return write_result(output, run, observations)
      finally:
        if prior_home is None:
            os.environ.pop("STRATUM_HOME", None)
        else:
            os.environ["STRATUM_HOME"] = prior_home
        if prior_db is None:
            os.environ.pop("STRATUM_DB_PATH", None)
        else:
            os.environ["STRATUM_DB_PATH"] = prior_db


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Stratum assurance benchmark fixtures.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate agent fixtures and a separate operator oracle.")
    generate.add_argument("output_dir")
    generate.add_argument("--seed", type=int, default=20261211)
    baseline = commands.add_parser("run-native", help="Capture current production handler outputs for available scenarios.")
    baseline.add_argument("bundle_dir")
    baseline.add_argument("output")
    args = parser.parse_args(argv)
    if args.command == "generate":
        print(json.dumps(generate_bundle(args.output_dir, args.seed), indent=2))
        return 0
    if args.command == "run-native":
        print(run_native_baseline(args.bundle_dir, args.output))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
