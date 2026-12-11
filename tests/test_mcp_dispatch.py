import asyncio
import importlib.util
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from stratum.mcp_server import dispatch_tool
from stratum.schemas import ALL_TOOLS


def test_unknown_tool_is_structured_error():
    result = asyncio.run(dispatch_tool("missing", {}))
    assert result == {"error": "Unknown tool: missing"}


def test_all_tools_have_handlers():
    from stratum.mcp_server import HANDLERS

    assert {tool["name"] for tool in ALL_TOOLS} == set(HANDLERS)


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
        return json.loads(result.content[0].text)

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

    asyncio.run(exercise())
