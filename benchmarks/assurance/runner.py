from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from .fixtures import generate_bundle

PROVIDER_STATES = {
    "executed", "skipped_disabled", "not_installed", "unsupported",
    "misconfigured", "failed", "unavailable",
}


def validate_observation(record: dict) -> None:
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Stratum assurance benchmark fixtures.")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="Generate agent fixtures and a separate operator oracle.")
    generate.add_argument("output_dir")
    generate.add_argument("--seed", type=int, default=20261211)
    args = parser.parse_args(argv)
    if args.command == "generate":
        print(json.dumps(generate_bundle(args.output_dir, args.seed), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
