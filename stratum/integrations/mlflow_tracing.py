from __future__ import annotations

import importlib.util
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Iterator

from ..session import get_session, log_event


_TRACING_ENABLED = "STRATUM_TRACING_ENABLED"
_IDENTIFIER_FIELDS = (
    "sid", "experiment_id", "assessment_id", "split_id", "model_id",
    "artifact_id", "decision_id", "spec_version",
)
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


def _enabled() -> bool:
    return os.environ.get(_TRACING_ENABLED, "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _otlp_exporter_available() -> bool:
    protocol = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "grpc").lower()
    if protocol == "grpc":
        module = "opentelemetry.exporter.otlp.proto.grpc.trace_exporter"
    elif protocol in {"http/protobuf", "http/proto"}:
        module = "opentelemetry.exporter.otlp.proto.http.trace_exporter"
    else:
        return False
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def _safe_identifiers(*values: Any) -> dict[str, str | int]:
    result = {}
    for value in values:
        if not isinstance(value, dict):
            continue
        for name in _IDENTIFIER_FIELDS:
            item = value.get(name)
            if name == "spec_version" and isinstance(item, int) and not isinstance(item, bool):
                result[f"stratum.{name}"] = item
            elif isinstance(item, str) and _SAFE_ID.fullmatch(item):
                result[f"stratum.{name}"] = item
        tracking = value.get("tracking")
        if isinstance(tracking, dict):
            for name in ("run_id", "experiment_id"):
                item = tracking.get(name)
                if isinstance(item, str) and _SAFE_ID.fullmatch(item):
                    result[f"mlflow.{name}"] = item
    return result


class MLflowTraceProvider:
    name = "mlflow"
    capability = "tracing"

    def start_span(self, name: str, attributes: dict[str, str | int]):
        import mlflow
        from mlflow.entities.trace_location import MlflowExperimentLocation
        from mlflow.tracking import MlflowClient

        from .mlflow_tracking import MLflowTrackingProvider

        tracking_uri, _, _ = MLflowTrackingProvider()._configuration()
        mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri)
        experiment = client.get_experiment_by_name("Stratum")
        experiment_id = experiment.experiment_id if experiment else client.create_experiment("Stratum")
        span = mlflow.start_span(
            name=name,
            span_type="CHAIN",
            trace_destination=MlflowExperimentLocation(experiment_id),
            attributes=attributes,
        )
        return span, experiment_id


@dataclass
class TraceReceipt:
    status: str = "disabled"
    provider: str | None = None
    trace_id: str | None = None
    span_id: str | None = None
    mlflow_experiment_id: str | None = None
    identifiers: dict[str, str | int] = field(default_factory=dict)
    _span: Any = field(default=None, repr=False)
    _result: Any = field(default=None, repr=False)
    _error_type: str | None = field(default=None, repr=False)

    def capture_result(self, result: Any) -> None:
        self._result = result
        identifiers = _safe_identifiers(result)
        self.identifiers.update(identifiers)
        if self._span is not None:
            for key, value in identifiers.items():
                try:
                    self._span.set_attribute(key, value)
                except Exception:
                    pass

    def metadata(self) -> dict | None:
        if self.status == "disabled":
            return None
        return {
            "status": self.status,
            "provider": self.provider,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "mlflow_experiment_id": self.mlflow_experiment_id,
            "identifiers": self.identifiers,
            "error_type": self._error_type,
        }

    def attach(self, result: Any) -> Any:
        metadata = self.metadata()
        if metadata is None or not isinstance(result, dict):
            return result
        attached = {**result, "_stratum_trace": metadata}
        traces = result.get("workflow_traces")
        if isinstance(traces, list) and self.trace_id and not any(
            (item.get("payload") or {}).get("trace_id") == self.trace_id
            for item in traces if isinstance(item, dict)
        ):
            attached["workflow_traces"] = [
                *traces,
                {"event_type": "workflow_trace", "payload": metadata},
            ]
        return attached


def _persist_trace(name: str, arguments: dict, receipt: TraceReceipt) -> None:
    metadata = receipt.metadata()
    if metadata is None:
        return
    sid = arguments.get("sid") if isinstance(arguments, dict) else None
    result = receipt._result
    if not isinstance(sid, str) and isinstance(result, dict):
        sid = result.get("sid")
    try:
        if not isinstance(sid, str) or get_session(sid) is None:
            return
        log_event(
            sid, "system", "workflow_trace", f"Trace for {name}", metadata,
        )
    except Exception:
        pass


@contextmanager
def trace_operation(name: str, arguments: dict | None = None) -> Iterator[TraceReceipt]:
    args = arguments if isinstance(arguments, dict) else {}
    receipt = TraceReceipt()
    span_context = None
    if _enabled():
        receipt.provider = "mlflow"
        try:
            version("mlflow")
            endpoint = os.environ.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            if endpoint and not _otlp_exporter_available():
                receipt.status = "not_installed"
            else:
                receipt.identifiers.update(_safe_identifiers(args))
                span_context, receipt.mlflow_experiment_id = MLflowTraceProvider().start_span(
                    f"stratum.{name}", receipt.identifiers,
                )
                receipt._span = span_context.__enter__()
                receipt.trace_id = str(receipt._span.trace_id)
                receipt.span_id = str(receipt._span.span_id)
                receipt.identifiers["mlflow.experiment_id"] = receipt.mlflow_experiment_id
                receipt._span.set_attribute(
                    "mlflow.experiment_id", receipt.mlflow_experiment_id,
                )
                receipt.status = "submitted"
        except PackageNotFoundError:
            receipt.status = "not_installed"
            span_context = None
        except Exception:
            receipt.status = "unavailable"
            span_context = None

    failure = None
    try:
        yield receipt
    except BaseException as exc:
        failure = (exc, exc.__traceback__)
        receipt._error_type = type(exc).__name__
        receipt.status = "failed"
        if receipt._span is not None:
            try:
                receipt._span.set_attribute("stratum.error_type", receipt._error_type)
                receipt._span.set_status("ERROR")
            except Exception:
                pass
    finally:
        if span_context is not None:
            try:
                span_context.__exit__(None, None, None)
            except Exception:
                receipt.status = "failed"
        _persist_trace(name, args, receipt)

    if failure is not None:
        raise failure[0].with_traceback(failure[1])
