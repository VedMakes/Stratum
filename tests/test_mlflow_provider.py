import hashlib
import json
from pathlib import Path

import joblib
import pytest

from stratum.integrations.mlflow_tracking import MLflowTrackingProvider


def test_mlflow_logs_run_and_model_artifact_idempotently(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient
    from sklearn.dummy import DummyClassifier

    tracking_db = tmp_path / "tracking.db"
    artifact_root = tmp_path / "artifacts"
    uri = f"sqlite:///{tracking_db.resolve()}"
    monkeypatch.setenv("STRATUM_MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("STRATUM_MLFLOW_ARTIFACT_ROOT", str(artifact_root))
    model_path = tmp_path / "model.joblib"
    joblib.dump(DummyClassifier(strategy="most_frequent"), model_path)
    provider = MLflowTrackingProvider()
    values = {
        "model_id": "run_tracking_test",
        "model_path": str(model_path),
        "metrics": {"accuracy": .75},
        "parameters": {"model_name": "dummy", "n_estimators": 4},
        "tags": {"stratum_sid": "sid_test"},
        "manifest": {"dataset_sha256": "abc", "feature_names": ["x"]},
    }

    first = provider.log_run(**values)
    repeated = provider.log_run(**values)

    assert first["status"] == "executed"
    assert repeated["status"] == "executed"
    assert repeated["idempotent"] is True
    assert first["run_id"] == repeated["run_id"]
    assert first["configuration_digest"] == repeated["configuration_digest"]
    assert first["model_uri"].endswith("/model/model.joblib")
    client = MlflowClient(tracking_uri=uri)
    saved = client.get_run(first["run_id"])
    assert saved.data.metrics["accuracy"] == .75
    assert saved.data.params["n_estimators"] == "4"
    downloaded = client.download_artifacts(first["run_id"], "model/model.joblib")
    assert hashlib.sha256(Path(downloaded).read_bytes()).hexdigest() == hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()
    manifest_path = client.download_artifacts(first["run_id"], "stratum/run_manifest.json")
    assert json.loads(Path(manifest_path).read_text(encoding="utf-8"))["dataset_sha256"] == "abc"


def test_mlflow_configuration_digest_distinguishes_tracking_destinations(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    import joblib
    from sklearn.dummy import DummyClassifier

    model_path = tmp_path / "model.joblib"
    joblib.dump(DummyClassifier(strategy="most_frequent"), model_path)
    provider = MLflowTrackingProvider()
    digests = []
    for name in ("first", "second"):
        monkeypatch.setenv(
            "STRATUM_MLFLOW_TRACKING_URI",
            f"sqlite:///{(tmp_path / f'{name}.db').resolve()}",
        )
        monkeypatch.setenv("STRATUM_MLFLOW_ARTIFACT_ROOT", str(tmp_path / f"{name}-artifacts"))
        result = provider.log_run(
            model_id="same_model_id", model_path=str(model_path), metrics={"accuracy": .7},
            parameters={}, tags={}, manifest={"dataset_sha256": "data"},
        )
        assert result["status"] == "executed"
        digests.append(result["configuration_digest"])

    assert digests[0] != digests[1]


def test_mlflow_missing_artifact_is_typed_as_misconfigured(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    result = MLflowTrackingProvider().log_run(
        model_id="missing_artifact", model_path=str(tmp_path / "missing.joblib"),
        metrics={}, parameters={}, tags={}, manifest={},
    )

    assert result["status"] == "misconfigured"
    assert result["error"] == "Model artifact is unavailable."


def test_mlflow_configuration_digest_excludes_uri_credentials_and_query_secrets():
    digest = MLflowTrackingProvider._configuration_digest
    first = digest(
        "model", "artifact", "https://alice:secret-a@example.test/tracking?token=secret-a",
        "configured", "s3://bucket/artifacts",
    )
    second = digest(
        "model", "artifact", "https://bob:secret-b@example.test/tracking?token=secret-b",
        "configured", "s3://bucket/artifacts",
    )

    assert first == second


def test_missing_mlflow_is_reported_as_not_installed(monkeypatch, tmp_path):
    from importlib.metadata import PackageNotFoundError
    import stratum.integrations.mlflow_tracking as module

    monkeypatch.setattr(
        module, "version", lambda package: (_ for _ in ()).throw(PackageNotFoundError(package))
    )
    result = MLflowTrackingProvider().log_run(
        model_id="missing", model_path=str(tmp_path / "not_created.joblib"),
        metrics={}, parameters={}, tags={}, manifest={},
    )

    assert result["status"] == "not_installed"
    assert result["run_id"] is None
