from __future__ import annotations

import platform
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version


ASSESSMENT_DISTRIBUTIONS = ("numpy", "pandas", "scipy", "pandera")
REQUIRED_ASSESSMENT_DISTRIBUTIONS = ("numpy", "pandas", "scipy")


def assessment_runtime_identity() -> dict:
    packages = {}
    for name in ASSESSMENT_DISTRIBUTIONS:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    if packages["pandera"] is None:
        pandera_api_status = "not_installed"
    else:
        try:
            module = import_module("pandera.pandas")
            pandera_api_status = (
                "available"
                if hasattr(module, "DataFrameSchema") and hasattr(module, "Column")
                else "unsupported"
            )
        except (ImportError, AttributeError):
            pandera_api_status = "unsupported"
        except Exception:
            pandera_api_status = "unavailable"

    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "packages": packages,
        "pandera_api_status": pandera_api_status,
    }


def missing_required_distributions(runtime: dict) -> list[str]:
    packages = runtime.get("packages") or {}
    return [name for name in REQUIRED_ASSESSMENT_DISTRIBUTIONS if not packages.get(name)]


def assessment_runtime_mismatches(executions: list[dict], assessment_id: str) -> list[dict]:
    current_runtime = assessment_runtime_identity()
    matching = [
        execution for execution in executions
        if execution.get("assessment_id") == assessment_id and execution.get("provider") == "pandera"
    ]
    if not matching:
        return [{
            "provider": "pandera",
            "reason": "assessment_runtime_snapshot_missing",
            "recorded_runtime": None,
            "current_runtime": current_runtime,
        }]

    mismatches = []
    for execution in matching:
        recorded_runtime = (execution.get("scope") or {}).get("assessment_runtime")
        if (
            recorded_runtime != current_runtime
            or missing_required_distributions(recorded_runtime or {})
            or missing_required_distributions(current_runtime)
        ):
            mismatches.append({
                "provider": "pandera",
                "recorded_runtime": recorded_runtime,
                "current_runtime": current_runtime,
            })
    return mismatches
