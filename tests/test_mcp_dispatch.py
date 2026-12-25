import asyncio
import importlib.util
import json
import os
import sys
import threading
from datetime import timedelta
from pathlib import Path

import pytest

from stratum.mcp_server import dispatch_tool
from stratum.schemas import ALL_TOOLS


def test_unknown_tool_is_structured_error():
    result = asyncio.run(dispatch_tool("missing", {}))
    assert result["error"] == "Unknown tool: missing"
    assert result["error_code"] == "unknown_tool"


def test_all_tools_have_handlers():
    from stratum.mcp_server import HANDLERS

    assert {tool["name"] for tool in ALL_TOOLS} == set(HANDLERS)


def test_sync_handlers_run_off_loop_with_bounded_serial_execution(monkeypatch):
    from stratum.mcp_server import HANDLERS, MAX_CONCURRENT_SYNC_TOOLS

    state_lock = threading.Lock()
    active = 0
    max_active = 0
    started = threading.Event()
    release = threading.Event()
    worker_threads = []

    def blocking_handler(value):
        nonlocal active, max_active
        with state_lock:
            active += 1
            max_active = max(max_active, active)
        worker_threads.append(threading.get_ident())
        started.set()
        release.wait(timeout=2)
        with state_lock:
            active -= 1
        return {"value": value}

    monkeypatch.setitem(HANDLERS, "test_blocking_handler", blocking_handler)

    async def exercise():
        event_loop_thread = threading.get_ident()
        tasks = [
            asyncio.create_task(dispatch_tool("test_blocking_handler", {"value": n}))
            for n in range(3)
        ]
        await asyncio.sleep(.05)
        assert started.is_set()
        assert all(not task.done() for task in tasks)
        assert worker_threads[0] != event_loop_thread
        release.set()
        return await asyncio.gather(*tasks)

    results = asyncio.run(exercise())

    assert results == [{"value": 0}, {"value": 1}, {"value": 2}]
    assert max_active == 1
    assert max_active <= MAX_CONCURRENT_SYNC_TOOLS


def test_sync_handler_exceptions_keep_structured_error_mapping(monkeypatch):
    from stratum.mcp_server import HANDLERS

    def invalid_handler():
        raise ValueError("bad request")

    monkeypatch.setitem(HANDLERS, "test_invalid_handler", invalid_handler)

    result = asyncio.run(dispatch_tool("test_invalid_handler"))

    assert result["error"] == "Invalid input: bad request"
    assert result["error_code"] == "invalid_input"


def test_handler_bugs_are_not_reported_as_bad_arguments(monkeypatch, capsys):
    from stratum.mcp_server import HANDLERS

    def buggy_handler():
        return len(None)

    monkeypatch.setitem(HANDLERS, "test_buggy_handler", buggy_handler)

    bug = asyncio.run(dispatch_tool("test_buggy_handler"))
    bad_argument = asyncio.run(dispatch_tool("test_buggy_handler", {"nope": 1}))

    assert bug["error_code"] == "internal_error"
    assert "Traceback" in capsys.readouterr().err
    assert bad_argument["error_code"] == "invalid_input"


def test_every_handler_error_has_a_code():
    missing = asyncio.run(dispatch_tool("stratum_status", {"sid": "nope"}))
    assert missing["error_code"] == "request_failed"


def test_cancelling_request_waits_for_running_handler_before_next_tool(monkeypatch):
    from stratum.mcp_server import HANDLERS

    first_started = threading.Event()
    release_first = threading.Event()
    second_started = threading.Event()

    def handler(value):
        if value == "first":
            first_started.set()
            release_first.wait(timeout=3)
        else:
            second_started.set()
        return {"value": value}

    monkeypatch.setitem(HANDLERS, "test_cancellable_handler", handler)

    async def exercise():
        first = asyncio.create_task(
            dispatch_tool("test_cancellable_handler", {"value": "first"})
        )
        for _ in range(100):
            if first_started.is_set():
                break
            await asyncio.sleep(.01)
        assert first_started.is_set()
        first.cancel()
        second = asyncio.create_task(
            dispatch_tool("test_cancellable_handler", {"value": "second"})
        )
        await asyncio.sleep(.05)
        assert not second_started.is_set()
        release_first.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert await second == {"value": "second"}

    asyncio.run(exercise())


def test_cli_help_and_version_exit_without_server(capsys):
    from stratum.mcp_server import main

    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "Run the Stratum MCP server" in capsys.readouterr().out

    main(["--version"])
    assert capsys.readouterr().out.strip()


@pytest.mark.skipif(importlib.util.find_spec("mcp") is None, reason="MCP extra is not installed")
def test_stdio_subprocess_calls_tools_and_persists_session(tmp_path):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    dataset = tmp_path / "observations.csv"
    dataset.write_text("measure,group\n1.5,a\n2.0,b\n3.5,a\n", encoding="utf-8")
    isolated_home = tmp_path / "stratum-home"

    def structured_content(result):
        assert not result.isError
        assert result.content and result.content[0].type == "text"
        payload = json.loads(result.content[0].text)
        assert result.structuredContent == payload
        return payload

    async def exercise():
        command = Path(sys.executable).with_name("stratum-mcp")
        if os.name == "nt":
            command = command.with_suffix(".exe")
        assert command.is_file(), f"Installed MCP entrypoint not found: {command}"
        params = StdioServerParameters(
            command=str(command),
            env={**os.environ, "STRATUM_HOME": str(isolated_home)},
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await asyncio.wait_for(session.initialize(), timeout=30)
                tools = await asyncio.wait_for(session.list_tools(), timeout=30)
                assert {tool.name for tool in tools.tools} == {
                    tool["name"] for tool in ALL_TOOLS
                }
                assurance_plan = next(
                    tool for tool in tools.tools if tool.name == "stratum_assurance_plan"
                )
                assert "majority-class baseline" in assurance_plan.description
                assert "ask about error costs" in assurance_plan.description
                profiled = structured_content(await asyncio.wait_for(
                    session.call_tool(
                        "stratum_profile", {"file": str(dataset.resolve())},
                        read_timeout_seconds=timedelta(seconds=30),
                    ),
                    timeout=30,
                ))
                assert profiled.get("shape") == [3, 2], profiled

                status = structured_content(await asyncio.wait_for(
                    session.call_tool(
                        "stratum_status", {"sid": profiled["sid"]},
                        read_timeout_seconds=timedelta(seconds=30),
                    ),
                    timeout=30,
                ))
                assert status["sid"] == profiled["sid"]
                assert status["dataset"] == dataset.name

                for tool_name, arguments in (
                    ("stratum_status", {"sid": "missing-session"}),
                    ("stratum_profile", {"file": str(tmp_path / "absent.csv")}),
                ):
                    failed = await asyncio.wait_for(
                        session.call_tool(tool_name, arguments), timeout=30,
                    )
                    assert failed.isError
                    assert failed.structuredContent["error"]
                    assert json.loads(failed.content[0].text) == failed.structuredContent

    asyncio.run(exercise())
