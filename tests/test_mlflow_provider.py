import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

    different_workspace = digest(
        "model", "artifact", "https://example.test/tracking?workspace=other&token=secret-c",
        "configured", "s3://bucket/artifacts",
    )
    assert different_workspace != first


def test_mlflow_remote_timeout_is_reported_as_unavailable(tmp_path, monkeypatch):
    pytest.importorskip("mlflow")

    class SlowTrackingEndpoint(BaseHTTPRequestHandler):
        def do_GET(self):
            self._delay_response()

        def do_POST(self):
            self._delay_response()

        def _delay_response(self):
            time.sleep(2.5)
            self.send_response(200)
            self.send_header("Content-Length", "2")
            self.end_headers()
            try:
                self.wfile.write(b"{}")
            except BrokenPipeError:
                pass

        def log_message(self, format, *args):
            pass

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), SlowTrackingEndpoint)
    except PermissionError as exc:
        pytest.skip(f"loopback sockets are unavailable in this environment: {exc}")
    server.daemon_threads = True
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    monkeypatch.setenv("STRATUM_MLFLOW_TRACKING_URI", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.delenv("STRATUM_MLFLOW_ARTIFACT_ROOT", raising=False)
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "1")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"model artifact")

    started = time.monotonic()
    try:
        result = MLflowTrackingProvider().log_run(
            model_id="slow_backend", model_path=str(model_path), metrics={},
            parameters={}, tags={}, manifest={},
        )
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=2)

    elapsed = time.monotonic() - started
    assert result["status"] == "unavailable"
    assert result["error"]
    assert elapsed < 2.25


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
