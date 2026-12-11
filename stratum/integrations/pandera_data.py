from __future__ import annotations

from collections import Counter
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

import pandas as pd


def pandera_runtime_identity() -> dict:
    try:
        provider_version = version("pandera")
    except PackageNotFoundError:
        provider_version = None

    if provider_version is None:
        api_status = "not_installed"
    else:
        try:
            module = import_module("pandera.pandas")
            if not hasattr(module, "DataFrameSchema") or not hasattr(module, "Column"):
                api_status = "unsupported"
            else:
                api_status = "available"
        except (ImportError, AttributeError):
            api_status = "unsupported"
        except Exception:
            api_status = "unavailable"

    try:
        pandas_version = version("pandas")
    except PackageNotFoundError:
        pandas_version = None
    return {
        "pandera_version": provider_version,
        "pandera_api_status": api_status,
        "pandas_version": pandas_version,
    }


def pandera_runtime_mismatches(executions: list[dict], assessment_id: str) -> list[dict]:
    current_runtime = pandera_runtime_identity()
    mismatches = []
    for execution in executions:
        if execution.get("assessment_id") != assessment_id or execution.get("provider") != "pandera":
            continue
        recorded_runtime = (execution.get("scope") or {}).get("provider_runtime")
        if recorded_runtime and recorded_runtime != current_runtime:
            mismatches.append({
                "provider": "pandera",
                "recorded_runtime": recorded_runtime,
                "current_runtime": current_runtime,
            })
    return mismatches


class PanderaDataContractProvider:
    name = "pandera"
    capability = "data_contract"

    def validate(self, contract: dict, frame: pd.DataFrame) -> dict:
        try:
            provider_version = version("pandera")
        except PackageNotFoundError:
            return {
                "provider": self.name,
                "provider_version": None,
                "capability": self.capability,
                "status": "not_installed",
                "finding_status": "not_assessed",
                "issues": [],
            }

        try:
            pa = import_module("pandera.pandas")
        except (ImportError, AttributeError):
            return {
                "provider": self.name,
                "provider_version": provider_version,
                "capability": self.capability,
                "status": "unsupported",
                "finding_status": "not_assessed",
                "issues": [],
                "detail": "Installed Pandera does not expose its pandas validation API.",
            }

        contract_columns = contract.get("columns") or {}
        features = list(contract.get("features") or [])
        missing_specs = [name for name in features if name not in contract_columns]
        if missing_specs:
            return {
                "provider": self.name,
                "provider_version": provider_version,
                "capability": self.capability,
                "status": "misconfigured",
                "finding_status": "not_assessed",
                "issues": [],
                "detail": "The saved contract has no dtype for one or more required features.",
                "missing_contract_columns": missing_specs,
            }

        try:
            schema = pa.DataFrameSchema(
                {
                    name: pa.Column(
                        dtype=contract_columns[name]["dtype"],
                        nullable=True,
                        required=True,
                    )
                    for name in features
                },
                strict=False,
                coerce=False,
            )
        except Exception as exc:
            return {
                "provider": self.name,
                "provider_version": provider_version,
                "capability": self.capability,
                "status": "misconfigured",
                "finding_status": "not_assessed",
                "issues": [],
                "detail": type(exc).__name__,
            }

        try:
            schema.validate(frame, lazy=True)
        except pa.errors.SchemaErrors as exc:
            failures = exc.failure_cases
            counts = Counter(
                (str(row.get("column") or "<dataframe>"), str(row.get("check") or "schema"))
                for row in failures.to_dict(orient="records")
            )
            issues = [
                {"column": column, "check": check, "failure_count": count}
                for (column, check), count in sorted(counts.items())
            ]
            return {
                "provider": self.name,
                "provider_version": provider_version,
                "capability": self.capability,
                "status": "executed",
                "finding_status": "warning",
                "issues": issues,
                "rows_checked": int(len(frame)),
                "schema_features_checked": features,
                "note": "Observed type mismatches are warnings; this profile-derived contract does not define domain-valid ranges.",
            }
        except pa.errors.SchemaError:
            return {
                "provider": self.name,
                "provider_version": provider_version,
                "capability": self.capability,
                "status": "executed",
                "finding_status": "warning",
                "issues": [{"column": None, "check": "schema_validation", "failure_count": 1}],
                "rows_checked": int(len(frame)),
                "schema_features_checked": features,
                "note": "Observed type mismatches are warnings; this profile-derived contract does not define domain-valid ranges.",
            }
        except Exception as exc:
            return {
                "provider": self.name,
                "provider_version": provider_version,
                "capability": self.capability,
                "status": "failed",
                "finding_status": "not_assessed",
                "issues": [],
                "error": type(exc).__name__,
            }

        return {
            "provider": self.name,
            "provider_version": provider_version,
            "capability": self.capability,
            "status": "executed",
            "finding_status": "pass",
            "issues": [],
            "rows_checked": int(len(frame)),
            "schema_features_checked": features,
            "note": "Only required feature columns and observed dtypes were checked; value ranges and domain meaning are not inferred.",
        }

