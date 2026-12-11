import asyncio
import importlib
import json

from stratum.integrations import mlflow_tracing


def _dataset(path):
    path.write_text(
        "email,feature,target\nprivate@example.invalid,1,0\nother@example.invalid,2,1\n",
        encoding="utf-8",
    )
    return path


def test_tracing_is_disabled_by_default(tmp_path, monkeypatch):
    from stratum.mcp_server import dispatch_tool

    monkeypatch.delenv("STRATUM_TRACING_ENABLED", raising=False)
    monkeypatch.setenv("STRATUM_HOME", str(tmp_path / "stratum"))
    result = asyncio.run(dispatch_tool(
        "stratum_profile", {"file": str(_dataset(tmp_path / "input.csv")), "target": "target"},
    ))

    assert result["sid"]
    assert "_stratum_trace" not in result
    from stratum.session import get_journal
    assert get_journal(result["sid"], event_type="workflow_trace") == []


def test_mlflow_trace_is_stored_with_safe_attributes_and_report_link(tmp_path, monkeypatch):
    from stratum.mcp_server import dispatch_tool
    import mlflow

    prior_tracking_uri = mlflow.get_tracking_uri()
    home = tmp_path / "stratum"
    mlflow_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("STRATUM_HOME", str(home))
    monkeypatch.setenv("STRATUM_MLFLOW_TRACKING_URI", mlflow_uri)
    monkeypatch.setenv("STRATUM_TRACING_ENABLED", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    dataset = _dataset(tmp_path / "customer private data.csv")

    try:
        result = asyncio.run(dispatch_tool(
            "stratum_profile", {"file": str(dataset), "target": "target"},
        ))
        link = result["_stratum_trace"]
        trace = mlflow.get_trace(link["trace_id"], flush=True)
        trace_json = json.dumps(trace.to_dict(), default=str)
        try:
            with mlflow_tracing.trace_operation("failure_probe", {"sid": result["sid"]}) as failed:
                failed.capture_result({"sid": result["sid"]})
                raise ValueError("private exception detail")
        except ValueError:
            pass
        failure_trace = mlflow.get_trace(failed.trace_id, flush=True)
        failure_json = json.dumps(failure_trace.to_dict(), default=str)
        report = asyncio.run(dispatch_tool("stratum_report", {"sid": result["sid"]}))
        rendered = importlib.import_module("stratum.html_report").render_report_html(report)
    finally:
        mlflow.set_tracking_uri(prior_tracking_uri)

    assert link["status"] == "submitted"
    assert link["provider"] == "mlflow"
    assert link["trace_id"] and link["span_id"]
    assert trace is not None
    assert result["sid"] in trace_json
    assert str(dataset) not in trace_json
    assert "private@example.invalid" not in trace_json
    assert failed.status == "failed"
    assert "ValueError" in failure_json
    assert "private exception detail" not in failure_json
    assert report["workflow_traces"][0]["payload"]["trace_id"] == link["trace_id"]
    assert any(
        item["payload"]["trace_id"] == report["_stratum_trace"]["trace_id"]
        for item in report["workflow_traces"]
    )
    assert link["trace_id"] in rendered
    assert report["_stratum_trace"]["trace_id"] in rendered


def test_tracing_result_correlation_allowlists_identifiers_only():
    attributes = mlflow_tracing._safe_identifiers({
        "sid": "sid_abc123", "experiment_id": "exp_demo", "assessment_id": "assess_1",
        "model_id": "run_123", "file": "/private/customer.csv",
        "target": "sensitive_label", "tracking": {
            "run_id": "mlflow-run-1", "experiment_id": "4",
        },
    })

    assert attributes == {
        "stratum.sid": "sid_abc123",
        "stratum.experiment_id": "exp_demo",
        "stratum.assessment_id": "assess_1",
        "stratum.model_id": "run_123",
        "mlflow.run_id": "mlflow-run-1",
        "mlflow.experiment_id": "4",
    }


def test_cli_dispatch_includes_trace_reference(tmp_path, monkeypatch, capsys):
    from stratum.cli import main

    class Span:
        trace_id = "trace-cli"
        span_id = "span-cli"

        def set_attribute(self, *_args):
            pass

        def set_status(self, *_args):
            pass

    class SpanContext:
        def __enter__(self):
            return Span()

        def __exit__(self, *_args):
            return False

    monkeypatch.setenv("STRATUM_HOME", str(tmp_path / "stratum"))
    monkeypatch.setenv("STRATUM_TRACING_ENABLED", "1")
    monkeypatch.setattr(mlflow_tracing, "version", lambda _name: "3.18.1")
    monkeypatch.setattr(
        mlflow_tracing.MLflowTraceProvider, "start_span",
        lambda *_args, **_kwargs: (SpanContext(), "4"),
    )

    code = main(["profile", str(_dataset(tmp_path / "cli.csv")), "--target", "target"])
    result = json.loads(capsys.readouterr().out)

    assert code == 0
    assert result["_stratum_trace"]["trace_id"] == "trace-cli"
    assert result["_stratum_trace"]["span_id"] == "span-cli"


def test_missing_or_failed_trace_provider_does_not_fail_tool(tmp_path, monkeypatch):
    from stratum.mcp_server import dispatch_tool

    monkeypatch.setenv("STRATUM_HOME", str(tmp_path / "stratum"))
    monkeypatch.setenv("STRATUM_TRACING_ENABLED", "true")
    monkeypatch.setattr(
        mlflow_tracing, "version",
        lambda name: (_ for _ in ()).throw(mlflow_tracing.PackageNotFoundError(name)),
    )
    missing = asyncio.run(dispatch_tool(
        "stratum_profile", {"file": str(_dataset(tmp_path / "missing.csv")), "target": "target"},
    ))
    assert missing["sid"]
    assert missing["_stratum_trace"]["status"] == "not_installed"

    monkeypatch.setattr(mlflow_tracing, "version", lambda name: "3.18.1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "https://collector.invalid/v1/traces")
    monkeypatch.setattr(mlflow_tracing, "_otlp_exporter_available", lambda: False)
    external = asyncio.run(dispatch_tool(
        "stratum_profile", {"file": str(_dataset(tmp_path / "external.csv")), "target": "target"},
    ))
    assert external["sid"]
    assert external["_stratum_trace"]["status"] == "not_installed"
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")

    class Span:
        trace_id = "trace-test"
        span_id = "span-test"

        def set_attribute(self, *_args):
            pass

        def set_status(self, *_args):
            pass

    class BrokenExport:
        def __enter__(self):
            return Span()

        def __exit__(self, *_args):
            raise RuntimeError("backend details must not escape")

    monkeypatch.setattr(
        mlflow_tracing.MLflowTraceProvider, "start_span",
        lambda *_args, **_kwargs: (BrokenExport(), "4"),
    )
    failed_export = asyncio.run(dispatch_tool(
        "stratum_profile", {"file": str(_dataset(tmp_path / "failed.csv")), "target": "target"},
    ))

    assert failed_export["sid"]
    assert failed_export["_stratum_trace"]["status"] == "failed"
    assert "backend details" not in json.dumps(failed_export)
