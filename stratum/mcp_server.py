from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import queue
import re
import sys
import threading
import traceback
from pathlib import Path
from typing import Any

from . import __version__
from .integrations.mlflow_tracing import trace_operation
from .schemas import ALL_TOOLS
from .tools.tool_audit import run_audit
from .tools.tool_assurance import run_assurance_assess, run_assurance_plan
from .tools.tool_association import run_association
from .tools.tool_capabilities import run_capabilities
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
from .tools.tool_operating_point import run_operating_point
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
    "stratum_capabilities": run_capabilities,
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
    "stratum_operating_point": run_operating_point,
    "stratum_predict": run_predict,
    "stratum_explain": run_explain,
    "stratum_compare": run_compare,
    "stratum_export": run_export,
    "stratum_status": run_status,
    "stratum_sessions": run_sessions,
    "stratum_report": run_report,
}

MAX_CONCURRENT_SYNC_TOOLS = 1
MAX_WAITING_CALLS = 16
# Tool arguments are paths and short settings; data travels by file.
MAX_REQUEST_BYTES = 10_000_000
_OVERSIZED = "stratum.request_too_large"
# JSON-RPC puts the id next to the outer braces, so these cannot match one nested in the arguments.
_ID = rb'"id"\s*:\s*(\d+|"[^"\\]*")'
_LEADING_ID = re.compile(rb'\s*\{\s*(?:"jsonrpc"\s*:\s*"2\.0"\s*,\s*)?(?:"method"\s*:\s*"[^"\\]*"\s*,\s*)?' + _ID + rb'\s*[,}]')
_TRAILING_ID = re.compile(_ID + rb'\s*(?:,\s*"jsonrpc"\s*:\s*"2\.0"\s*)?\}\s*$')

# Short session reads and writes get their own slot so they answer while a model trains.
SESSION_TOOLS = {
    "stratum_capabilities", "stratum_status", "stratum_sessions", "stratum_next_action", "stratum_decisions",
    "stratum_journal", "stratum_create_decision", "stratum_resolve_decision",
    "stratum_resolve_flag", "stratum_log_event", "stratum_report",
}
# Tools that leave no session record, flag, artifact or file behind.
READ_ONLY_TOOLS = {
    "stratum_capabilities", "stratum_sessions", "stratum_decisions", "stratum_journal", "stratum_compare",
    "stratum_label_quality", "stratum_contamination",
}
PATH_ARGUMENTS = {
    "file", "reference_file", "reference", "current", "train_file", "test_file",
    "left_file", "right_file", "output_file", "output_path",
}

INSTRUCTIONS = (
    "Stratum runs local tabular ML workflows and saves them in sessions. Start with stratum_profile on an "
    "absolute CSV path, or stratum_sessions / stratum_status to resume, and pass the returned sid to later "
    "calls. Usual order: profile, audit, split, train, validate, then predict or export. Call "
    "stratum_next_action when unsure; it lists safe and blocked steps. Ask the user, rather than guessing, "
    "about the target, metric, leakage flags and blocking decisions. Results with an error field also "
    "carry error_code. Training can take minutes; status and other session tools still answer meanwhile."
)


class ServerBusy(Exception):
    pass


class _Lane:
    def __init__(self) -> None:
        self.capacity = threading.BoundedSemaphore(MAX_CONCURRENT_SYNC_TOOLS)
        self.waiting = 0  # Only touched on the event loop thread.


_WORK_LANE, _SESSION_LANE = _Lane(), _Lane()


async def _run_sync_handler(name: str, handler, arguments: dict[str, Any]) -> Any:
    lane = _SESSION_LANE if name in SESSION_TOOLS else _WORK_LANE
    if lane.waiting >= MAX_WAITING_CALLS:
        raise ServerBusy
    lane.waiting += 1
    try:
        while not lane.capacity.acquire(blocking=False):
            await asyncio.sleep(0.02)
    finally:
        lane.waiting -= 1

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
        lane.capacity.release()


def _error(code: str, message: str, hint: str) -> dict:
    return {"error": message, "error_code": code, "hint": hint}


def _path_error(arguments: dict[str, Any]) -> dict | None:
    """Apply the optional workspace and input-size limits to every path argument."""
    workspace = os.environ.get("STRATUM_WORKSPACE")
    max_mb = os.environ.get("STRATUM_MAX_INPUT_MB")
    if not workspace and not max_mb:
        return None
    for name in PATH_ARGUMENTS & arguments.keys():
        if not isinstance(arguments[name], str):
            continue
        path = Path(arguments[name]).expanduser().resolve()
        if workspace and not path.is_relative_to(Path(workspace).expanduser().resolve()):
            return _error(
                "path_not_allowed", f"{name} is outside the configured workspace: {path}",
                "Use a path inside STRATUM_WORKSPACE.",
            )
        if max_mb and path.is_file() and path.stat().st_size > float(max_mb) * 1_000_000:
            return _error(
                "input_too_large", f"{name} is larger than {max_mb} MB: {path}",
                "Use a smaller file or raise STRATUM_MAX_INPUT_MB.",
            )
    return None


async def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict:
    if name == _OVERSIZED:
        return _error(
            "request_too_large", f"The request was larger than {MAX_REQUEST_BYTES // 1_000_000} MB and was dropped.",
            "Save the data to a CSV and pass its path.",
        )
    handler = HANDLERS.get(name)
    if handler is None:
        return _error("unknown_tool", f"Unknown tool: {name}", "List the server's tools for valid names.")
    try:
        inspect.signature(handler).bind(**(arguments or {}))
    except TypeError as exc:
        return _error("invalid_input", f"Invalid input: {exc}", f"Check the arguments against the {name} input schema.")
    try:
        if path_error := _path_error(arguments or {}):
            return path_error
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
    except ServerBusy:
        return _error("server_busy", "Too many tool calls are waiting.", "Retry after the running calls finish.")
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
    from mcp.types import CallToolResult, TextContent, Tool, ToolAnnotations

    server = Server("stratum-mcp", version=__version__, instructions=INSTRUCTIONS)

    @server.list_tools()
    async def list_tools() -> list[Tool]:
        return [
            Tool(**schema, annotations=ToolAnnotations(
                readOnlyHint=schema["name"] in READ_ONLY_TOOLS,
                # Only predict can replace a file, and only one Stratum wrote.
                destructiveHint=schema["name"] == "stratum_predict",
                # These may call a configured LLM or tracking server.
                openWorldHint=schema["name"] in {"stratum_explain", "stratum_engineer", "stratum_train"},
            ))
            for schema in ALL_TOOLS
        ]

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


def _oversized_reply(head: bytes, tail: bytes) -> str | None:
    """Stand in for a dropped request with a call that reports the limit, so the caller is not left waiting."""
    found = _LEADING_ID.match(head) or _TRAILING_ID.search(tail)
    print(f"Dropped a request larger than {MAX_REQUEST_BYTES} bytes.", file=sys.stderr)
    if not found:
        return None
    return (
        f'{{"jsonrpc":"2.0","id":{found[1].decode("utf-8", "replace")},"method":"tools/call",'
        f'"params":{{"name":"{_OVERSIZED}","arguments":{{}}}}}}\n'
    )


def _request_lines(read):
    """Split a byte source into lines, holding at most MAX_REQUEST_BYTES plus one chunk."""
    pending, head = bytearray(), None
    while chunk := read():
        searched = len(pending)
        pending.extend(chunk)
        while (newline := pending.find(b"\n", searched)) >= 0:
            line = bytes(pending[:newline + 1])
            del pending[:newline + 1]
            searched = 0
            if head is None and len(line) > MAX_REQUEST_BYTES:
                head = line[:4096]
            if head is None:
                yield line.decode("utf-8", errors="replace")
            elif reply := _oversized_reply(head, line[-4096:]):
                yield reply
            head = None
        if head is None and len(pending) > MAX_REQUEST_BYTES:
            head = bytes(pending[:4096])
        if head is not None:
            del pending[:-4096]
    if pending and head is None:
        yield pending.decode("utf-8", errors="replace")


class _StdinLineStream:
    """Bridge blocking stdin reads without tying them to AnyIO's worker pool."""

    def __aiter__(self):
        return self._read_lines()

    async def _read_lines(self):
        lines: queue.Queue[str | None] = queue.Queue()

        def read_stdin() -> None:
            try:
                for line in _request_lines(lambda: os.read(sys.stdin.fileno(), 4096)):
                    lines.put(line)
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
        print(__version__)
        return
    asyncio.run(_run())


if __name__ == "__main__":
    main(sys.argv[1:])
