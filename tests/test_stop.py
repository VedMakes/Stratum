import asyncio
import inspect

from stratum.common import Stop, tool


def _fail():
    raise Stop("Cannot go on.", sid="s1")


def test_stop_from_any_depth_becomes_the_reply():
    @tool
    def run(file: str) -> dict:
        _fail()

    @tool
    async def run_async(file: str) -> dict:
        _fail()

    reply = {"error": "Cannot go on.", "sid": "s1"}
    assert run("a.csv") == reply
    assert inspect.iscoroutinefunction(run_async) and asyncio.run(run_async("a.csv")) == reply
    assert list(inspect.signature(run).parameters) == ["file"]  # The server checks arguments against it.
