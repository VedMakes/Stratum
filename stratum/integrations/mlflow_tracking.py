from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ..common import stratum_home
from ..data.splitter import file_sha256


class MLflowTrackingProvider:
    name = "mlflow"
    capability = "tracking"

    @staticmethod
    def _configuration_digest(
        model_id: str, artifact_sha256: str, tracking_uri: str,
        uri_type: str, artifact_root: str,
    ) -> str:
        parsed = urlsplit(tracking_uri)
        safe_netloc = parsed.hostname or ""
        if parsed.port is not None:
            safe_netloc += f":{parsed.port}"
        credential_markers = (
            "token", "secret", "password", "passwd", "credential", "api_key",
            "apikey", "authorization", "auth",
        )
        safe_query = urlencode([
            (key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
            if not any(marker in key.lower() for marker in credential_markers)
        ])
        safe_uri = urlunsplit((parsed.scheme, safe_netloc, parsed.path, safe_query, ""))
        identity = {
            "model_id": model_id,
            "artifact_sha256": artifact_sha256,
            "tracking_uri": safe_uri,
            "tracking_uri_type": uri_type,
            "artifact_root": artifact_root,
        }
        return hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def _configuration(self) -> tuple[str, str, str]:
        configured_uri = os.environ.get("STRATUM_MLFLOW_TRACKING_URI")
        if configured_uri:
            configured_artifacts = os.environ.get("STRATUM_MLFLOW_ARTIFACT_ROOT")
            if configured_artifacts:
                artifact_root = Path(configured_artifacts).expanduser().resolve()
                artifact_root.mkdir(parents=True, exist_ok=True, mode=0o700)
                return configured_uri, "configured", artifact_root.as_uri()
            return configured_uri, "configured", ""

        home = stratum_home()
        home.mkdir(parents=True, exist_ok=True, mode=0o700)
        artifact_root = home / "mlflow-artifacts"
        artifact_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        database = (home / "mlflow.db").resolve()
        return f"sqlite:///{database}", "local_sqlite", artifact_root.resolve().as_uri()

    def log_run(
        self, *, model_id: str, model_path: str, metrics: dict,
        parameters: dict, tags: dict, manifest: dict,
    ) -> dict:
        started_at = datetime.now(timezone.utc).isoformat()
        try:
            provider_version = version("mlflow")
        except PackageNotFoundError:
            return {
                "provider": self.name, "provider_version": None,
                "capability": self.capability, "status": "not_installed",
                "started_at": started_at, "completed_at": None,
                "external_execution_id": None, "experiment_id": None,
                "run_id": None, "model_uri": None, "artifact_uri": None,
                "tracking_uri_type": None, "configuration_digest": None,
                "error": None,
            }

        configuration_digest = None
        try:
            model_file = Path(model_path).expanduser().resolve()
            if not model_file.is_file():
                return self._failure(
                    provider_version, started_at,
                    "Model artifact is unavailable.", "misconfigured",
                )
            artifact_sha256 = file_sha256(str(model_file))
            from mlflow.tracking import MlflowClient

            tracking_uri, uri_type, artifact_root = self._configuration()
            configuration_digest = self._configuration_digest(
                model_id, artifact_sha256, tracking_uri, uri_type, artifact_root,
            )
            client = MlflowClient(tracking_uri=tracking_uri)
            experiment = client.get_experiment_by_name("Stratum")
            experiment_id = (
                experiment.experiment_id if experiment else client.create_experiment(
                    "Stratum", artifact_location=artifact_root or None,
                )
            )
            existing = client.search_runs(
                [experiment_id],
                filter_string=f"tags.stratum_model_id = '{model_id}'",
                max_results=2,
                order_by=["attributes.start_time ASC"],
            )
            if len(existing) > 1:
                return self._failure(
                    provider_version, started_at,
                    "Multiple MLflow runs use this Stratum model ID.", "misconfigured",
                    experiment_id=experiment_id, tracking_uri_type=uri_type,
                    configuration_digest=configuration_digest,
                )
            if existing:
                run = existing[0]
                existing_sha = run.data.tags.get("stratum_artifact_sha256")
                if existing_sha != artifact_sha256:
                    return self._failure(
                        provider_version, started_at,
                        "An MLflow run already exists for this model ID with a different artifact.",
                        "misconfigured", experiment_id=experiment_id,
                        external_execution_id=run.info.run_id,
                        tracking_uri_type=uri_type,
                        configuration_digest=configuration_digest,
                    )
                if run.info.status != "FINISHED":
                    return self._failure(
                        provider_version, started_at,
                        "An existing MLflow run for this model ID is not finished.", "unavailable",
                        experiment_id=experiment_id,
                        external_execution_id=run.info.run_id,
                        tracking_uri_type=uri_type,
                        configuration_digest=configuration_digest,
                    )
                return self._success(
                    provider_version, started_at, experiment_id, run.info.run_id,
                    run.info.artifact_uri, uri_type, configuration_digest,
                    model_file.name, idempotent=True,
                )

            mlflow_tags = {
                "stratum_model_id": model_id,
                "stratum_artifact_sha256": artifact_sha256,
                **{str(key): str(value) for key, value in tags.items()},
            }
            run = client.create_run(experiment_id, tags=mlflow_tags)
            run_id = run.info.run_id
            try:
                scalar_params = {key: value for key, value in parameters.items() if value is not None}
                for key, value in scalar_params.items():
                    client.log_param(run_id, str(key), str(value))
                scalar_metrics = {
                    str(key): float(value) for key, value in metrics.items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                for key, value in scalar_metrics.items():
                    client.log_metric(run_id, key, value)
                client.log_artifact(run_id, str(model_file), artifact_path="model")
                client.log_text(
                    run_id,
                    json.dumps(manifest, sort_keys=True, indent=2, default=str),
                    artifact_file="stratum/run_manifest.json",
                )
                client.set_terminated(run_id, status="FINISHED")
            except Exception:
                client.set_terminated(run_id, status="FAILED")
                raise
            saved = client.get_run(run_id)
            return self._success(
                provider_version, started_at, experiment_id, run_id,
                saved.info.artifact_uri, uri_type, configuration_digest,
                model_file.name, idempotent=False,
            )
        except Exception as exc:
            return self._failure(
                provider_version, started_at, type(exc).__name__, "unavailable",
                tracking_uri_type=locals().get("uri_type"),
                configuration_digest=configuration_digest,
                experiment_id=locals().get("experiment_id"),
                external_execution_id=locals().get("run_id"),
            )

    def download_model_artifact(self, tracking: dict) -> dict:
        run_id = tracking.get("run_id")
        model_uri = tracking.get("model_uri")
        if tracking.get("provider") != self.name or not run_id or not model_uri:
            return {"status": "unsupported", "error": "No recoverable MLflow model reference is recorded."}
        try:
            version(self.name)
        except PackageNotFoundError:
            return {"status": "not_installed", "error": "MLflow is not installed."}
        try:
            from mlflow.tracking import MlflowClient

            tracking_uri, _, _ = self._configuration()
            artifact_path = f"model/{Path(model_uri).name}"
            path = MlflowClient(tracking_uri=tracking_uri).download_artifacts(run_id, artifact_path)
            return {"status": "executed", "path": path}
        except Exception as exc:
            return {"status": "unavailable", "error": type(exc).__name__}

    @staticmethod
    def _success(
        provider_version, started_at, experiment_id, run_id, artifact_uri,
        uri_type, configuration_digest, model_filename, *, idempotent,
    ) -> dict:
        return {
            "provider": "mlflow", "provider_version": provider_version,
            "capability": "tracking", "status": "executed",
            "started_at": started_at, "completed_at": datetime.now(timezone.utc).isoformat(),
            "external_execution_id": run_id, "experiment_id": experiment_id,
            "run_id": run_id,
            "model_uri": f"runs:/{run_id}/model/{model_filename}",
            "artifact_uri": artifact_uri, "tracking_uri_type": uri_type,
            "configuration_digest": configuration_digest, "idempotent": idempotent,
            "error": None,
        }

    @staticmethod
    def _failure(
        provider_version, started_at, error, status, *, experiment_id=None,
        external_execution_id=None, tracking_uri_type=None, configuration_digest=None,
    ) -> dict:
        return {
            "provider": "mlflow", "provider_version": provider_version,
            "capability": "tracking", "status": status,
            "started_at": started_at, "completed_at": datetime.now(timezone.utc).isoformat(),
            "external_execution_id": external_execution_id,
            "experiment_id": experiment_id, "run_id": external_execution_id,
            "model_uri": None, "artifact_uri": None,
            "tracking_uri_type": tracking_uri_type,
            "configuration_digest": configuration_digest,
            "error": error,
        }
