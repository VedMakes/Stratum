from __future__ import annotations

import importlib.metadata
import hmac
import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .columns import as_text
from .data.splitter import file_sha256, frame_fingerprint


PROVENANCE_SCHEMA_VERSION = 3
ARTIFACT_SCHEMA_VERSION = 1

METRIC_DEFINITIONS = {
    "accuracy": "Fraction of evaluated rows whose predicted class matches the true class.",
    "balanced_accuracy": "Mean per-class recall; less dominated by the majority class than accuracy.",
    "f1_weighted": "Support-weighted mean of per-class F1 scores.",
    "f1": "Support-weighted mean of per-class F1 scores used by the optimizer.",
    "precision_weighted": "Support-weighted mean of per-class precision.",
    "recall_weighted": "Support-weighted mean of per-class recall.",
    "pr_auc": "Average precision over the precision-recall curve for the recorded positive class.",
    "roc_auc": "Area under the binary receiver operating characteristic curve.",
    "brier_score": "Mean squared probability error; lower is better.",
    "mae": "Mean absolute prediction error; lower is better.",
    "mse": "Mean squared prediction error; lower is better.",
    "rmse": "Square root of mean squared prediction error; lower is better.",
    "r2": "Proportion of target variance explained relative to the evaluation-set mean baseline.",
}


def environment_snapshot(model_name: str | None = None) -> dict:
    distributions = {
        "stratum_ml": "stratum-ml",
        "numpy": "numpy",
        "pandas": "pandas",
        "scipy": "scipy",
        "scikit_learn": "scikit-learn",
        "joblib": "joblib",
        "optuna": "optuna",
    }
    versions = {}
    for key, distribution in distributions.items():
        try:
            versions[key] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None

    selected_estimator = None
    if model_name:
        from .ml.registry import get_model_spec

        try:
            spec = get_model_spec(model_name)
        except ValueError:
            selected_estimator = {
                "name": model_name,
                "distribution": None,
                "version": None,
                "status": "distribution_unregistered",
            }
        else:
            try:
                estimator_version = importlib.metadata.version(spec.distribution)
            except importlib.metadata.PackageNotFoundError:
                estimator_version = None
            selected_estimator = {
                "name": spec.name,
                "distribution": spec.distribution,
                "version": estimator_version,
                "status": "version_recorded" if estimator_version else "version_unavailable",
            }

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
        "selected_estimator": selected_estimator,
    }


def artifact_record(path: str | Path) -> dict:
    artifact = Path(path).expanduser().resolve()
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "path": str(artifact),
        "format": "joblib",
        "sha256": file_sha256(artifact),
        "size_bytes": int(artifact.stat().st_size),
    }


def category_fingerprint(value: object) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


def build_drift_reference(df: pd.DataFrame, feature_names: list[str]) -> dict:
    reference = {}
    for name in feature_names:
        series = df[name]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            clean = values.dropna().to_numpy(dtype=float)
            boundaries = (
                np.unique(np.quantile(clean, np.linspace(.1, .9, 9))).tolist()
                if len(clean) else []
            )
            counts = np.bincount(
                np.searchsorted(boundaries, clean, side="right"),
                minlength=len(boundaries) + 1,
            )
            reference[str(name)] = {
                "type": "numeric",
                "boundaries": [float(value) for value in boundaries],
                "bin_counts": counts.astype(int).tolist(),
                "missing_count": int(values.isna().sum()),
                "count": int(len(series)),
            }
        else:
            values = as_text(series.dropna())
            counts = values.value_counts()
            top = counts.head(49)
            reference[str(name)] = {
                "type": "categorical",
                "category_counts": {category_fingerprint(value): int(count) for value, count in top.items()},
                "other_count": int(counts.iloc[49:].sum()),
                "missing_count": int(series.isna().sum()),
                "count": int(len(series)),
                "other_key": "__stratum_other__",
            }
    return reference


def compact_provenance(provenance: dict) -> dict:
    """Provenance for tool responses, without the per-column detail kept in the run record."""
    dataset = provenance.get("dataset")
    if not isinstance(dataset, dict):
        return provenance
    return {**provenance, "dataset": {
        key: value for key, value in dataset.items() if key not in {"columns", "drift_reference"}
    }}


def verify_run_artifact(run: dict) -> dict:
    provenance = run.get("provenance") or {}
    record = provenance.get("artifact") or {}
    path = Path(run.get("artifact_path") or "").expanduser()
    if (
        provenance.get("schema_version") not in {1, 2, PROVENANCE_SCHEMA_VERSION}
        or record.get("schema_version") != ARTIFACT_SCHEMA_VERSION
        or not record.get("sha256")
    ):
        return {"error": "Model artifact has no verifiable provenance. Retrain it before loading."}
    local_error = None
    resolved = None
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_file():
            local_error = "Recorded model artifact is not a regular file."
        elif str(resolved) != record.get("path"):
            local_error = "Model artifact path differs from its provenance record."
        elif not hmac.compare_digest(file_sha256(resolved), str(record["sha256"]).lower()):
            local_error = "Model artifact checksum mismatch; refusing to deserialize it."
    except OSError:
        local_error = "Recorded model artifact is unavailable locally."

    recovered = False
    if local_error:
        tracking = run.get("tracking") or {}
        if tracking.get("status") != "executed":
            return {"error": local_error}
        from .integrations.mlflow_tracking import MLflowTrackingProvider

        external = MLflowTrackingProvider().download_model_artifact(tracking)
        if external.get("status") != "executed":
            return {"error": local_error}
        resolved = Path(external["path"]).resolve()
        if not resolved.is_file() or not hmac.compare_digest(
            file_sha256(resolved), str(record["sha256"]).lower()
        ):
            return {"error": "Recovered MLflow model artifact failed its provenance checksum."}
        recovered = True

    saved = provenance.get("environment") or {}
    saved_model = provenance.get("model") or {}
    model_name = saved_model.get("name") or run.get("model_name")
    current = environment_snapshot(model_name=model_name)
    package_warnings = [
        f"{name} version differs from the training environment ({saved_version} vs {current['packages'].get(name)})."
        for name, saved_version in (saved.get("packages") or {}).items()
        if saved_version and current["packages"].get(name) and saved_version != current["packages"].get(name)
    ]
    warnings = list(package_warnings)
    if model_name:
        saved_estimator = saved.get("selected_estimator")
        current_estimator = current.get("selected_estimator")
        if not saved_estimator:
            warnings.append(
                "Selected estimator version was not recorded by this provenance schema; "
                "runtime compatibility is not assessed."
            )
        elif not current_estimator or current_estimator.get("status") != "version_recorded":
            warnings.append(
                "Selected estimator version is unavailable in the current environment; "
                "runtime compatibility is not assessed."
            )
        elif saved_estimator.get("version") is None:
            warnings.append(
                "Selected estimator version was unavailable when the model was trained; "
                "runtime compatibility is not assessed."
            )
        elif (
            saved_estimator.get("distribution") != current_estimator.get("distribution")
            or saved_estimator.get("version") != current_estimator.get("version")
        ):
            warnings.append(
                "Selected estimator distribution/version differs from the training environment "
                f"({saved_estimator.get('distribution')} {saved_estimator.get('version')} vs "
                f"{current_estimator.get('distribution')} {current_estimator.get('version')})."
            )
    if recovered:
        warnings.append("Verified model artifact was recovered from its recorded MLflow run.")
    if saved.get("python") and saved["python"].split(".")[:2] != current["python"].split(".")[:2]:
        warnings.append(
            "Python version differs from the training environment "
            f"({saved['python']} vs {current['python']})."
        )
    return {"warnings": warnings, "artifact_path": str(resolved)}


def build_run_provenance(
    *,
    df: pd.DataFrame,
    source_path: str | Path,
    target: str,
    feature_names: list[str],
    split_metadata: dict,
    training_policy: dict,
    model_name: str,
    task: str,
    best_params: dict,
    preprocessing: dict,
    metrics: dict,
    artifact_path: str | Path,
    decision_ids: list[str],
    drift_reference_df: pd.DataFrame | None = None,
) -> dict:
    source = Path(source_path).expanduser().resolve()
    artifact = Path(artifact_path)
    schema = {
        str(column): {
            "dtype": str(df[column].dtype),
            "nullable": bool(df[column].isna().any()),
            "null_count": int(df[column].isna().sum()),
            "n_unique": int(df[column].nunique(dropna=True)),
        }
        for column in df.columns
    }
    selection = training_policy.get("selection", {})
    drift_frame = drift_reference_df if drift_reference_df is not None else df[feature_names]
    return {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "dataset": {
            "path": str(source),
            "sha256": file_sha256(source),
            "frame_fingerprint": frame_fingerprint(df),
            "rows": int(len(df)),
            "columns": schema,
            "drift_reference": {
                "rows": int(len(drift_frame)),
                "features": build_drift_reference(drift_frame, feature_names),
            },
        },
        "target": target,
        "feature_names": list(feature_names),
        "split": split_metadata,
        "selection": selection,
        "metric_definitions": {
            name: METRIC_DEFINITIONS.get(name, f"Optimization/evaluation metric '{name}'.")
            for name in set(metrics) | {selection.get("metric", "")}
            if name
        },
        "model": {
            "name": model_name,
            "task": task,
            "best_params": best_params,
            "preprocessing_pipeline": preprocessing,
        },
        "environment": environment_snapshot(model_name=model_name),
        "artifact": artifact_record(artifact),
        "lineage": {
            "source_run_id": None,
            "parent_model_id": None,
            "parent_artifact_sha256": None,
            "decision_ids": sorted(set(decision_ids)),
        },
    }
