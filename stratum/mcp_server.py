from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import queue
import sys
import threading
import traceback
from typing import Any

from .integrations.mlflow_tracing import trace_operation
from .schemas import ALL_TOOLS
from .tools.tool_audit import run_audit
from .tools.tool_assurance import run_assurance_assess, run_assurance_plan
from .tools.tool_association import run_association
from .tools.tool_compare import run_compare
from .tools.tool_contamination import run_contamination
from .tools.tool_decisions import (
    run_create_decision,
    run_decisions,
    run_journal,
    run_log_event,
    run_next_action,
    run_resolve_decision,
    run_resolve_flag,
)
from .tools.tool_drift import run_drift
from .tools.tool_drift_current import run_drift_current
from .tools.tool_engineer import run_engineer
from .tools.tool_explain import run_explain
from .tools.tool_export import run_export
from .tools.tool_freeze_candidate import run_freeze_candidate
from .tools.tool_join_check import run_join_check
from .tools.tool_label_quality import run_label_quality
from .tools.tool_leakage_deep import run_leakage_deep
from .tools.tool_lineage import run_lineage
from .tools.tool_predict import run_predict
from .tools.tool_profile import run_profile
from .tools.tool_recommend import run_recommend
from .tools.tool_report import run_report
from .tools.tool_schema_check import run_schema_check
from .tools.tool_segments import run_segments
from .tools.tool_group_evaluation import run_group_evaluation
from .tools.tool_split import run_split
from .tools.tool_stability import run_stability
from .tools.tool_status import run_sessions, run_status
from .tools.tool_train import run_train
from .tools.tool_validate import run_validate


HANDLERS = {
    "stratum_profile": run_profile,
    "stratum_schema_check": run_schema_check,
    "stratum_split": run_split,
    "stratum_drift": run_drift,
    "stratum_drift_current": run_drift_current,
    "stratum_audit": run_audit,
    "stratum_assurance_plan": run_assurance_plan,
    "stratum_assurance_assess": run_assurance_assess,
    "stratum_association": run_association,
    "stratum_recommend": run_recommend,
    "stratum_leakage_deep": run_leakage_deep,
    "stratum_label_quality": run_label_quality,
    "stratum_contamination": run_contamination,
    "stratum_join_check": run_join_check,
    "stratum_lineage": run_lineage,
    "stratum_create_decision": run_create_decision,
    "stratum_decisions": run_decisions,
    "stratum_resolve_decision": run_resolve_decision,
    "stratum_resolve_flag": run_resolve_flag,
    "stratum_log_event": run_log_event,
    "stratum_journal": run_journal,
    "stratum_next_action": run_next_action,
    "stratum_engineer": run_engineer,
    "stratum_train": run_train,
    "stratum_validate": run_validate,
    "stratum_freeze_candidate": run_freeze_candidate,
    "stratum_segments": run_segments,
    "stratum_group_evaluation": run_group_evaluation,
    "stratum_stability": run_stability,
    "stratum_predict": run_predict,
    "stratum_explain": run_explain,
    "stratum_compare": run_compare,
    "stratum_export": run_export,
    "stratum_status": run_status,
    "stratum_sessions": run_sessions,
    "stratum_report": run_report,
}

MAX_CONCURRENT_SYNC_TOOLS = 1
_SYNC_TOOL_CAPACITY = threading.BoundedSemaphore(MAX_CONCURRENT_SYNC_TOOLS)


async def _run_sync_handler(name: str, handler, arguments: dict[str, Any]) -> Any:
    acquired = False
    while not acquired:
        acquired = _SYNC_TOOL_CAPACITY.acquire(blocking=False)
        if not acquired:
            await asyncio.sleep(0.02)

    response: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=1)

    def execute() -> None:
        try:
            with trace_operation(name, arguments) as trace:
                result = handler(**arguments)
                trace.capture_result(result)
            response.put((True, trace.attach(result)))
        except BaseException as exc:
            response.put((False, exc))

    try:
        threading.Thread(target=execute, name="stratum-tool", daemon=False).start()
        cancelled = False
        # Polling this queue avoids coupling worker completion to loop wakeups.
        while True:
            try:
                succeeded, value = response.get_nowait()
            except queue.Empty:
                try:
                    await asyncio.sleep(0.02)
                except asyncio.CancelledError:
                    cancelled = True
                continue
            if cancelled:
                raise asyncio.CancelledError
            if succeeded:
                return value
            raise value
    finally:
        _SYNC_TOOL_CAPACITY.release()


def _error(code: str, message: str, hint: str) -> dict:
    return {"error": message, "error_code": code, "hint": hint}


async def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict:
    handler = HANDLERS.get(name)
    if handler is None:
        return _error("unknown_tool", f"Unknown tool: {name}", "List the server's tools for valid names.")
    try:
        inspect.signature(handler).bind(**(arguments or {}))
    except TypeError as exc:
        return _error("invalid_input", f"Invalid input: {exc}", f"Check the arguments against the {name} input schema.")
    try:
        if inspect.iscoroutinefunction(handler):
            with trace_operation(name, arguments or {}) as trace:
                result = await handler(**(arguments or {}))
                trace.capture_result(result)
            result = trace.attach(result)
        else:
            result = await _run_sync_handler(name, handler, arguments or {})
            if inspect.isawaitable(result):
                result = await result
        if isinstance(result, dict) and "error" in result:
            # Gates name the action that clears them; other handler errors are plain rejections.
            code = "workflow_blocked" if "recommended_action" in result else "request_failed"
            result.setdefault("error_code", code)
        return result
    except FileNotFoundError as exc:
        return _error("file_not_found", f"File not found: {exc}", "Pass the absolute path of an existing local file.")
    except ValueError as exc:
        traceback.print_exc(file=sys.stderr)
        return _error("invalid_input", f"Invalid input: {exc}", f"Check the arguments against the {name} input schema.")
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        return _error(
            "internal_error", f"Internal error: {type(exc).__name__}: {exc}",
            "This is a Stratum bug, not a problem with the arguments; the traceback is in the server's stderr.",
        )


def create_server():
    from mcp.server import Server
    from mcp.types import CallToolResult, TextContent, Tool

    server = Server("stratum-mcp")

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [Tool(**schema) for schema in ALL_TOOLS]

    @server.call_tool()
    async def call_tool(name: str, arguments: dict):
        result = await dispatch_tool(name, arguments)
        serialized = json.dumps(result, default=str)
        return CallToolResult(
            content=[TextContent(type="text", text=serialized)],
            structuredContent=json.loads(serialized),
            isError="error" in result,
        )

    return server


async def _run() -> None:
    from mcp.server.stdio import stdio_server

    server = create_server()
    async with stdio_server(stdin=_StdinLineStream()) as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


class _StdinLineStream:
    """Bridge blocking stdin reads without tying them to AnyIO's worker pool."""

    def __aiter__(self):
        return self._read_lines()

    async def _read_lines(self):
        lines: queue.Queue[str | None] = queue.Queue()

        def read_stdin() -> None:
            pending = bytearray()
            try:
                while chunk := os.read(sys.stdin.fileno(), 4096):
                    pending.extend(chunk)
                    while (newline := pending.find(b"\n")) >= 0:
                        raw_line = bytes(pending[:newline + 1])
                        del pending[:newline + 1]
                        lines.put(raw_line.decode("utf-8", errors="replace"))
                if pending:
                    lines.put(bytes(pending).decode("utf-8", errors="replace"))
            finally:
                lines.put(None)

        threading.Thread(target=read_stdin, name="stratum-stdio-reader", daemon=True).start()
        while True:
            try:
                line = lines.get_nowait()
            except queue.Empty:
                await asyncio.sleep(0.02)
                continue
            if line is None:
                return
            yield line


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="stratum-mcp",
        description="Run the Stratum MCP server over stdio.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the Stratum package version and exit.",
    )
    args = parser.parse_args(argv)
    if args.version:
        from . import __version__

        print(__version__)
        return
    asyncio.run(_run())


if __name__ == "__main__":
    main(sys.argv[1:])
