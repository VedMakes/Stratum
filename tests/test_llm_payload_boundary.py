"""Verify minimized prompts at the local HTTP boundary used by provider SDKs."""

from __future__ import annotations

import asyncio
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pandas as pd
import pytest

from stratum import explainer
from stratum.tools import tool_engineer, tool_explain


def _provider_server(provider: str, response_text: str):
    captured = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            captured.append({
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "body": self.rfile.read(length),
            })
            if provider == "openai":
                payload = {
                    "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
                    "model": "test-model", "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": response_text},
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2,
                    },
                }
            else:
                payload = {
                    "id": "msg_test", "type": "message", "role": "assistant",
                    "model": "test-model",
                    "content": [{"type": "text", "text": response_text}],
                    "stop_reason": "end_turn", "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, captured


@pytest.mark.parametrize(
    ("provider", "operation"),
    [(provider, operation) for provider in ("openai", "anthropic")
     for operation in ("engineer", "explain")],
)
def test_provider_sdk_wire_body_excludes_sensitive_dataset_values(
    tmp_path, monkeypatch, provider, operation
):
    pytest.importorskip(provider)
    response_text = "[]" if operation == "engineer" else "ok"
    server, thread, captured = _provider_server(provider, response_text)
    base_url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv(explainer.PROVIDER_ENV, provider)
    monkeypatch.setenv(explainer.MODEL_ENV, "test-model")
    monkeypatch.setenv(explainer.API_KEY_ENV, "test-provider-key")
    if provider == "openai":
        monkeypatch.setenv("OPENAI_BASE_URL", f"{base_url}/v1")
    else:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", base_url)

    path = tmp_path / "private.csv"
    pd.DataFrame({
        "customer_id": ["cust-938271", "cust-654321", "cust-123456", "cust-345678"],
        "email": [
            "one@example.com", "two@example.com", "three@example.com", "four@example.com",
        ],
        "api_key": ["sk-live-SECRET-987654"] * 4,
        "support_note": ["row-secret-value-0001"] * 4,
        "outcome": ["churned-secret-label", "retained-secret-label"] * 2,
    }).to_csv(path, index=False)

    try:
        if operation == "engineer":
            result = tool_engineer.run_engineer(
                str(path), "outcome", "Review customer cust-938271 at one@example.com"
            )
            assert result["features"] == []
        else:
            monkeypatch.setattr(tool_explain, "find_run", lambda model_id, sid=None: {
                "sid": "sid-test", "model_name": "random_forest", "task": "classification",
                "metrics": {"accuracy": 0.8}, "best_params": {},
                "top_features": [{"name": "email", "importance": 0.5}],
                "optuna_top5": [], "decision_tree_summary": "email=one@example.com",
                "feature_names": ["email", "customer_id", "api_key", "support_note"],
            })
            monkeypatch.setattr(tool_explain, "get_resolved_flags", lambda sid: [{
                "flag_type": "domain_note", "column_name": "customer_id",
                "status": "modified", "confidence": 1,
                "reasoning": "row-secret-value-0001", "user_comment": "sk-live-SECRET-987654",
            }])
            result = asyncio.run(tool_explain.run_explain(
                "run-test", "Explain customer cust-938271 at one@example.com"
            ))
            assert result["answer"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert len(captured) == 1
    request = captured[0]
    body = request["body"].decode("utf-8")
    for secret in (
        "cust-938271", "one@example.com", "sk-live-SECRET-987654",
        "row-secret-value-0001", "churned-secret-label", "retained-secret-label",
    ):
        assert secret not in body
    assert request["path"].endswith(
        "/chat/completions" if provider == "openai" else "/messages"
    )
    if provider == "openai":
        assert request["headers"]["authorization"] == "Bearer test-provider-key"
    else:
        # Anthropic SDK 2 sends the key as a bearer token; earlier versions use x-api-key.
        headers = request["headers"]
        assert "test-provider-key" in (headers.get("x-api-key"), headers.get("authorization", "").removeprefix("Bearer "))
    if operation == "engineer":
        assert "class_0" in body and "class_1" in body
