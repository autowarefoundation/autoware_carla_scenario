"""The bridge between a coding agent and the web Scenario Editor (#3635):
``agent/editor_bridge.py`` and ``scenario-agent --editor``.

The page is played by a ``websockets`` client; the agent by JSON-RPC
messages handed to :class:`McpServer`, and once by a real stdio session.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import socket
import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

# tomllib landed in 3.11, and 3.10 is still the floor of the supported range.
if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - only taken on 3.10
    import tomli as tomllib

from autoware_carla_scenario.agent import cli, editor_bridge
from autoware_carla_scenario.agent.editor_bridge import (
    DEFAULT_ORIGINS,
    TOOLS,
    EditorLink,
    McpServer,
    origin_allowed,
    parse_editor_url,
)
from autoware_carla_scenario.agent.launch import AGENTS, EDITOR_SERVER, launch_command

TOKEN = "t0k3n-abcdefghijklmnop"
SITE = "https://autowarefoundation.github.io"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


# ---------------------------------------------------------------------------
# The URL and the origins
# ---------------------------------------------------------------------------


def test_the_editor_url_names_a_local_port_and_a_token() -> None:
    url = parse_editor_url(f"ws://127.0.0.1:41234/#{TOKEN}")
    assert (url.host, url.port, url.token) == ("127.0.0.1", 41234, TOKEN)
    assert parse_editor_url(f"ws://localhost:41234/#{TOKEN}").host == "127.0.0.1"


@pytest.mark.parametrize(
    "url",
    [
        f"wss://127.0.0.1:41234/#{TOKEN}",
        f"ws://example.org:41234/#{TOKEN}",
        f"ws://0.0.0.0:41234/#{TOKEN}",
        f"ws://127.0.0.1/#{TOKEN}",
        "ws://127.0.0.1:41234/",
        "ws://127.0.0.1:41234/#short",
    ],
)
def test_other_urls_are_refused(url: str) -> None:
    with pytest.raises(ValueError):
        parse_editor_url(url)


@pytest.mark.parametrize(
    ("port", "message"),
    [
        ("0", " must be within 1-65535, got 0"),
        ("00", " must be within 1-65535, got 0"),
        ("65536", " must be within 1-65535, got 65536"),
        ("99999999999", " must be within 1-65535, got 99999999999"),
        ("abc", ": expected an integer, got 'abc'"),
        ("-1", ": expected an integer, got '-1'"),
    ],
)
def test_a_port_outside_1_to_65535_is_refused(port: str, message: str) -> None:
    """0 would have the system pick a port the editor does not know (#3734)."""
    with pytest.raises(ValueError, match=f"port{message}"):
        parse_editor_url(f"ws://127.0.0.1:{port}/#{TOKEN}")


def test_the_ports_ends_are_accepted() -> None:
    assert parse_editor_url(f"ws://127.0.0.1:1/#{TOKEN}").port == 1
    assert parse_editor_url(f"ws://127.0.0.1:65535/#{TOKEN}").port == 65535


@pytest.mark.parametrize(
    ("origin", "allowed"),
    [
        (SITE, True),
        (SITE + ".evil.example", False),
        ("http://localhost:5173", True),
        ("http://127.0.0.1:8000", True),
        ("http://localhost.evil.example", False),
        ("https://example.org", False),
        (None, False),
    ],
)
def test_the_page_must_come_from_the_site_or_this_machine(
    origin: str | None, allowed: bool
) -> None:
    assert origin_allowed(origin, DEFAULT_ORIGINS) is allowed


# ---------------------------------------------------------------------------
# The agent's side
# ---------------------------------------------------------------------------


def test_initialize_lists_the_tools_and_answers_ping() -> None:
    server = McpServer(EditorLink(TOKEN))

    async def go() -> list[Any]:
        return [
            await server.handle(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26", "capabilities": {}},
                }
            ),
            await server.handle(
                {"jsonrpc": "2.0", "method": "notifications/initialized"}
            ),
            await server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            await server.handle({"jsonrpc": "2.0", "id": 3, "method": "ping"}),
            await server.handle({"jsonrpc": "2.0", "id": 4, "method": "nope"}),
        ]

    init, note, tools, ping, unknown = asyncio.run(go())
    assert init["result"]["protocolVersion"] == "2025-03-26"
    assert init["result"]["capabilities"] == {"tools": {}}
    assert note is None
    assert [t["name"] for t in tools["result"]["tools"]] == [t["name"] for t in TOOLS]
    assert ping == {"jsonrpc": "2.0", "id": 3, "result": {}}
    assert unknown["error"]["code"] == -32601


def test_every_tool_has_an_object_schema() -> None:
    for tool in TOOLS:
        assert tool["inputSchema"]["type"] == "object"
        assert tool["description"]


def test_a_call_without_an_editor_says_how_to_connect() -> None:
    server = McpServer(EditorLink(TOKEN))
    response = asyncio.run(
        server.handle(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "get_scenario", "arguments": {}},
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert result["isError"] is True
    assert "not connected" in result["content"][0]["text"]


class _ClosingSocket:
    """A page that went away just before the call was sent (#3842)."""

    async def send(self, _message: str) -> None:
        raise ConnectionClosed(None, None)


def test_a_page_that_closes_as_the_call_is_sent_fails_the_call() -> None:
    link = EditorLink(TOKEN)
    link._socket = _ClosingSocket()
    server = McpServer(link)
    response = asyncio.run(
        server.handle(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {"name": "validate", "arguments": {}},
            }
        )
    )
    assert response is not None
    assert response["id"] == 7
    result = response["result"]
    assert result["isError"] is True
    assert "not connected" in result["content"][0]["text"]
    assert link._pending == {}


def test_an_unexpected_failure_still_answers_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    link = EditorLink(TOKEN)

    async def broken(*_args: Any) -> Any:
        raise ValueError("boom")

    monkeypatch.setattr(link, "call", broken)
    response = asyncio.run(
        McpServer(link).handle(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "validate", "arguments": {}},
            }
        )
    )
    assert response == {
        "jsonrpc": "2.0",
        "id": 8,
        "error": {"code": -32603, "message": "internal error: boom"},
    }


# ---------------------------------------------------------------------------
# The page's side
# ---------------------------------------------------------------------------

Page = Callable[[dict[str, Any]], Awaitable[Any]]


@asynccontextmanager
async def _bridge() -> AsyncIterator[tuple[EditorLink, McpServer, int]]:
    link = EditorLink(TOKEN)
    port = _free_port()
    async with serve(link.serve, "127.0.0.1", port):
        yield link, McpServer(link), port


async def _call(server: McpServer, name: str, arguments: dict[str, Any]) -> Any:
    response = await server.handle(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert response is not None
    return response["result"]


async def _until(condition: Callable[[], bool]) -> None:
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("timed out")


class _FakePage:
    """A page for :meth:`EditorLink.serve`, without a listener (#4016).

    It says hello with the token at once; :meth:`say` hands the link a
    message, and :meth:`close` (the link's, or the page's own) ends it.
    """

    def __init__(self) -> None:
        self.request = type("Request", (), {"headers": {"Origin": SITE}})()
        self.sent: list[dict[str, Any]] = []
        self.closed: tuple[int, str] | None = None
        self._inbox: asyncio.Queue[str | None] = asyncio.Queue()
        self._inbox.put_nowait(json.dumps({"type": "hello", "token": TOKEN}))

    async def recv(self) -> str:
        message = await self._inbox.get()
        assert message is not None
        return message

    async def send(self, message: str) -> None:
        if self.closed is not None:
            raise ConnectionClosed(None, None)
        self.sent.append(json.loads(message))

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed is None:
            self.closed = (code, reason)
            self._inbox.put_nowait(None)

    def say(self, message: Any) -> None:
        self._inbox.put_nowait(json.dumps(message))

    def __aiter__(self) -> _FakePage:
        return self

    async def __anext__(self) -> str:
        message = await self._inbox.get()
        if message is None:
            raise StopAsyncIteration
        return message


async def _paired(link: EditorLink, page: _FakePage) -> asyncio.Task[None]:
    task = asyncio.create_task(link.serve(page))
    await _until(lambda: link._socket is page)
    return task


async def _sent(page: _FakePage, count: int) -> dict[str, Any]:
    await _until(lambda: len(page.sent) >= count)
    return page.sent[count - 1]


def test_a_page_that_is_replaced_fails_its_calls_at_once() -> None:
    """Tab B takes the link over: tab A's call fails now, not at its timeout."""

    async def go() -> tuple[BaseException | None, Any, _FakePage]:
        link = EditorLink(TOKEN)
        first = _FakePage()
        first_task = await _paired(link, first)
        old_call = asyncio.create_task(link.call("run_preview", {}, timeout=900))
        await _sent(first, 2)  # the welcome, then the call
        second = _FakePage()
        second_task = await _paired(link, second)
        # Without a time limit of its own, a hanging call fails the test's.
        done, _ = await asyncio.wait({old_call}, timeout=5)
        assert done, "the replaced page's call is still waiting"
        error = old_call.exception()
        # A call after the takeover goes to the new page and is answered.
        new_call = asyncio.create_task(link.call("validate", {}, timeout=5))
        request = await _sent(second, 2)
        second.say({"id": request["id"], "result": "ok"})
        result = await new_call
        await second.close()
        await asyncio.gather(first_task, second_task)
        return error, result, first

    error, result, first = asyncio.run(go())
    assert isinstance(error, editor_bridge.EditorNotConnectedError)
    assert "not connected" in str(error)
    assert result == "ok"
    assert first.closed == (4409, "replaced by another page")


class _LingeringPage(_FakePage):
    """A page whose connection ends only on :meth:`end`, after the link closed it."""

    async def close(self, code: int = 1000, reason: str = "") -> None:
        if self.closed is None:
            self.closed = (code, reason)

    def end(self) -> None:
        self._inbox.put_nowait(None)


def test_a_replaced_page_leaves_the_new_pages_calls_alone() -> None:
    """The old page's handler ends after a call was sent to the new page."""

    async def go() -> tuple[bool, Any]:
        link = EditorLink(TOKEN)
        first = _LingeringPage()
        first_task = await _paired(link, first)
        second = _FakePage()
        second_task = await _paired(link, second)
        new_call = asyncio.create_task(link.call("validate", {}, timeout=5))
        request = await _sent(second, 2)
        first.end()
        await first_task
        still_waiting = not new_call.done()
        second.say({"id": request["id"], "result": "ok"})
        result = await new_call
        await second.close()
        await second_task
        return still_waiting, result

    still_waiting, result = asyncio.run(go())
    assert still_waiting
    assert result == "ok"


def test_a_lingering_replaced_page_cannot_answer_the_new_pages_call() -> None:
    """A reply counts only from the page its call was sent to."""

    async def go() -> tuple[bool, Any]:
        link = EditorLink(TOKEN)
        first = _LingeringPage()
        first_task = await _paired(link, first)
        second = _FakePage()
        second_task = await _paired(link, second)
        new_call = asyncio.create_task(link.call("validate", {}, timeout=5))
        request = await _sent(second, 2)
        first.say({"id": request["id"], "result": "from the old page"})
        await asyncio.sleep(0.05)
        still_waiting = not new_call.done()
        second.say({"id": request["id"], "result": "ok"})
        result = await new_call
        first.end()
        await second.close()
        await asyncio.gather(first_task, second_task)
        return still_waiting, result

    still_waiting, result = asyncio.run(go())
    assert still_waiting
    assert result == "ok"


class _GatedPage(_FakePage):
    """A page whose sends wait for :attr:`gate`, once it is set."""

    gate: asyncio.Event | None = None
    sending = False

    async def send(self, message: str) -> None:
        if self.gate is not None:
            self.sending = True
            await self.gate.wait()
        await super().send(message)


def test_a_call_whose_send_fails_after_its_page_was_replaced_logs_nothing() -> None:
    """The handler failed the future before the send did: nothing left unread."""
    unhandled: list[dict[str, Any]] = []

    async def go() -> str:
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: unhandled.append(context)
        )
        link = EditorLink(TOKEN)
        first = _GatedPage()
        first_task = await _paired(link, first)
        first.gate = asyncio.Event()
        call = asyncio.create_task(link.call("validate", {}, timeout=5))
        await _until(lambda: first.sending)
        second = _FakePage()
        second_task = await _paired(link, second)
        await first_task  # its handler has failed the call's future
        first.gate.set()  # the send to the closed page now fails
        await asyncio.wait({call})
        error = call.exception()
        name = type(error).__name__
        del call, error
        gc.collect()
        await asyncio.sleep(0)
        await second.close()
        await second_task
        return name

    assert asyncio.run(go()) == "EditorNotConnectedError"
    assert [c.get("message") for c in unhandled] == []


@pytest.mark.parametrize(
    "stray_id",
    [{"x": 1}, [1], True, "1", 1.0, None],
    ids=["object", "array", "bool", "string", "float", "null"],
)
def test_a_message_with_a_stray_id_is_ignored(stray_id: Any) -> None:
    """Not an id the link gave out: the link and the waiting call survive."""

    async def go() -> tuple[bool, Any]:
        link = EditorLink(TOKEN)
        page = _FakePage()
        task = await _paired(link, page)
        call = asyncio.create_task(link.call("validate", {}, timeout=5))
        request = await _sent(page, 2)
        assert request["id"] == 1  # True and 1.0 would equal it
        page.say({"id": stray_id, "result": "stray"})
        page.say({"id": request["id"], "result": "ok"})
        result = await call
        connected = link.connected
        await page.close()
        await task
        return connected, result

    connected, result = asyncio.run(go())
    assert connected
    assert result == "ok"


#: A line nested too deep for ``json.loads``: a RecursionError, not a
#: ValueError (#4588).
_TOO_DEEP = "[" * 100_000 + "]" * 100_000


def test_a_hello_nested_too_deep_is_refused_as_no_hello() -> None:
    """Read as a hello that is not JSON: the page is closed, the link lives."""

    async def go() -> tuple[tuple[int, str] | None, bool]:
        link = EditorLink(TOKEN)
        page = _FakePage()
        page._inbox = asyncio.Queue()
        page._inbox.put_nowait(_TOO_DEEP)
        await asyncio.wait_for(link.serve(page), timeout=30)
        return page.closed, link.connected

    closed, connected = asyncio.run(go())
    assert closed == (4400, "expected a hello message")
    assert not connected


def test_a_message_nested_too_deep_is_ignored() -> None:
    """Skipped as invalid JSON is: the page stays connected and its answer to
    the waiting call still settles it."""

    async def go() -> tuple[bool, Any]:
        link = EditorLink(TOKEN)
        page = _FakePage()
        task = await _paired(link, page)
        call = asyncio.create_task(link.call("validate", {}, timeout=30))
        request = await _sent(page, 2)
        page._inbox.put_nowait(_TOO_DEEP)
        page.say({"id": request["id"], "result": "ok"})
        result = await call
        connected = link.connected
        await page.close()
        await task
        return connected, result

    connected, result = asyncio.run(go())
    assert connected
    assert result == "ok"


def test_a_stdio_line_nested_too_deep_is_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bridge does not exit on it: the ping after it is answered."""
    import io  # noqa: PLC0415

    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)

    async def go() -> None:
        lines: asyncio.Queue[Any] = asyncio.Queue()
        lines.put_nowait(_TOO_DEEP)
        lines.put_nowait(json.dumps({"jsonrpc": "2.0", "id": 7, "method": "ping"}))
        lines.put_nowait(None)  # EOF
        await asyncio.wait_for(
            editor_bridge._serve_lines(McpServer(EditorLink(TOKEN)), lines),
            timeout=30,
        )
        await asyncio.gather(
            *(t for t in asyncio.all_tasks() if t is not asyncio.current_task())
        )

    asyncio.run(go())
    answers = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert answers == [{"jsonrpc": "2.0", "id": 7, "result": {}}]


def test_a_tool_call_runs_in_the_page() -> None:
    async def go() -> tuple[Any, Any, list[Any]]:
        seen: list[Any] = []
        async with _bridge() as (link, server, port):
            async with connect(f"ws://127.0.0.1:{port}/", origin=SITE) as page:  # type: ignore[arg-type]
                await page.send(json.dumps({"type": "hello", "token": TOKEN}))
                assert json.loads(await page.recv()) == {"type": "welcome"}

                async def answer() -> None:
                    for _ in range(2):
                        call = json.loads(await page.recv())
                        seen.append(call)
                        if call["tool"] == "validate":
                            await page.send(
                                json.dumps({"id": call["id"], "error": "boom"})
                            )
                        else:
                            await page.send(
                                json.dumps({"id": call["id"], "result": {"issues": []}})
                            )

                task = asyncio.create_task(answer())
                ok = await _call(server, "set_scenario", {"yaml": "id: x\n"})
                failed = await _call(server, "validate", {})
                await task
                return ok, failed, seen

    ok, failed, seen = asyncio.run(go())
    assert ok == {
        "content": [{"type": "text", "text": json.dumps({"issues": []}, indent=1)}],
        "isError": False,
    }
    assert failed["isError"] is True
    assert failed["content"][0]["text"] == "boom"
    assert [(c["type"], c["tool"], c["args"]) for c in seen] == [
        ("call", "set_scenario", {"yaml": "id: x\n"}),
        ("call", "validate", {}),
    ]


@pytest.mark.parametrize(
    ("origin", "hello", "code"),
    [
        ("https://example.org", {"token": TOKEN}, 4403),
        (SITE, {"token": "wrong-token-0000000000"}, 4401),
        (SITE, "not json", 4400),
    ],
)
def test_a_page_without_the_token_or_from_elsewhere_is_closed(
    origin: str, hello: Any, code: int
) -> None:
    async def go() -> tuple[int | None, bool]:
        async with _bridge() as (link, _server, port):
            async with connect(f"ws://127.0.0.1:{port}/", origin=origin) as page:  # type: ignore[arg-type]
                with pytest.raises(ConnectionClosed):
                    # Refused by origin, the page is closed before it can say hello.
                    await page.send(
                        hello if isinstance(hello, str) else json.dumps(hello)
                    )
                    await page.recv()
                return page.close_code, link.connected

    close_code, connected = asyncio.run(go())
    assert close_code == code
    assert connected is False


def test_a_page_that_goes_away_fails_the_waiting_call() -> None:
    async def go() -> Any:
        async with _bridge() as (link, server, port):
            page = await connect(f"ws://127.0.0.1:{port}/", origin=SITE)  # type: ignore[arg-type]
            await page.send(json.dumps({"type": "hello", "token": TOKEN}))
            await page.recv()
            pending = asyncio.create_task(_call(server, "run_preview", {}))
            await page.recv()  # the call arrived; the page closes without answering
            await page.close()
            result = await pending
            await _until(lambda: not link.connected)
            return result

    result = asyncio.run(go())
    assert result["isError"] is True
    assert "not connected" in result["content"][0]["text"]


def test_the_bridge_speaks_mcp_on_stdio() -> None:
    """The process the agent starts: stdin/stdout JSON-RPC, logs on stderr."""
    port = _free_port()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.agent.editor_bridge",
            f"ws://127.0.0.1:{port}/#{TOKEN}",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        assert process.stdin is not None and process.stdout is not None
        for message in (
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ):
            process.stdin.write(json.dumps(message) + "\n")
            process.stdin.flush()
        first = json.loads(process.stdout.readline())
        second = json.loads(process.stdout.readline())
        process.stdin.close()
        assert process.wait(timeout=20) == 0
    finally:
        if process.poll() is None:
            process.kill()
    assert first["result"]["serverInfo"]["name"] == "scenario-editor"
    assert len(second["result"]["tools"]) == len(TOOLS)


#: The bridge's process without its listener: ``run`` serves stdio alone, so
#: nothing binds a port, and ``main`` turns Ctrl-C into its exit code.
_STDIO_ONLY = """
import sys
from autoware_carla_scenario.agent import editor_bridge as bridge

async def run(url, origins):
    await bridge._serve_stdio(bridge.McpServer(bridge.EditorLink(url.token, origins)))

bridge.run = run
sys.exit(bridge.main(sys.argv[1:]))
"""


@pytest.mark.skipif(os.name != "posix", reason="sends SIGINT to the process")
def test_ctrl_c_ends_the_bridge_while_stdin_is_open() -> None:
    """Ctrl-C exits with 130 at once, not when stdin next gets a line (#4144)."""
    import select  # noqa: PLC0415
    import signal  # noqa: PLC0415

    process = subprocess.Popen(
        [sys.executable, "-c", _STDIO_ONLY, f"ws://127.0.0.1:9/#{TOKEN}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    try:
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}))
        process.stdin.write("\n")
        process.stdin.flush()
        # The answer shows the loop is serving, with the reader waiting on stdin.
        ready, _, _ = select.select([process.stdout], [], [], 60)
        assert ready, "the bridge did not answer the ping"
        assert json.loads(process.stdout.readline()) == {
            "jsonrpc": "2.0",
            "id": 1,
            "result": {},
        }
        process.send_signal(signal.SIGINT)
        try:
            code = process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pytest.fail("the bridge was still running 15 s after Ctrl-C")
        assert not process.stdin.closed
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if process.stdin is not None:
            process.stdin.close()
    stderr = process.stderr.read() if process.stderr is not None else ""
    assert code == 130, stderr


class _QueuedStdin:
    """A ``sys.stdin`` whose ``readline`` hands out one line at a time (``""``
    is EOF), recording which thread asked, and after which :attr:`mark`."""

    def __init__(self) -> None:
        import queue  # noqa: PLC0415

        self.lines: queue.Queue[str] = queue.Queue()
        self.calls: list[tuple[int | None, int]] = []
        self.mark = 0

    def readline(self) -> str:
        import threading  # noqa: PLC0415

        self.calls.append((threading.current_thread().ident, self.mark))
        return self.lines.get()


def test_a_cancelled_stdio_serve_leaves_stdin_to_the_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A serve cancelled and started again in one loop: the first one's reader
    stops at the next line it reads, and the second serve gets the rest."""
    import io  # noqa: PLC0415

    stdin = _QueuedStdin()
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    count = 20

    async def go() -> int | None:
        server = McpServer(EditorLink(TOKEN))
        first = asyncio.create_task(editor_bridge._serve_stdio(server))
        await _until(lambda: len(stdin.calls) == 1)  # its reader waits
        first_reader = stdin.calls[0][0]
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        stdin.mark = 1
        second = asyncio.create_task(editor_bridge._serve_stdio(server))
        await _until(lambda: len(stdin.calls) == 2)
        for i in range(count):
            stdin.lines.put(json.dumps({"jsonrpc": "2.0", "id": i, "method": "ping"}))
        # EOF twice: a first reader that kept reading must not take the
        # second serve's EOF too.
        stdin.lines.put("")
        stdin.lines.put("")
        await asyncio.wait_for(second, timeout=60)
        # The answers' tasks: let each one finish.
        await asyncio.gather(
            *(t for t in asyncio.all_tasks() if t is not asyncio.current_task())
        )
        return first_reader

    try:
        first_reader = asyncio.run(go())
    finally:
        for _ in range(count + 2):  # whatever happened, no reader waits on
            stdin.lines.put("")
    answered = [json.loads(line)["id"] for line in stdout.getvalue().splitlines()]
    assert len(answered) >= count - 1, answered
    after_cancel = [call for call in stdin.calls if call == (first_reader, 1)]
    assert len(after_cancel) <= 1, after_cancel


def test_an_answer_over_a_mebibyte_reaches_the_agent() -> None:
    """describe_lanelets on every lanelet of a city map answers with some
    2 MB: more than websockets' default limit, which dropped the page."""
    answer = "x" * (3 * 2**20)

    async def go() -> dict[str, Any]:
        port = _free_port()
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "autoware_carla_scenario.agent.editor_bridge",
            f"ws://127.0.0.1:{port}/#{TOKEN}",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            limit=2 * len(answer),
        )
        try:
            assert process.stdin is not None and process.stdout is not None
            # Answered once the bridge listens.
            process.stdin.write(b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n')
            await asyncio.wait_for(process.stdout.readline(), 30)
            async with connect(f"ws://127.0.0.1:{port}/", origin=SITE) as page:  # type: ignore[arg-type]
                await page.send(json.dumps({"type": "hello", "token": TOKEN}))
                await page.recv()
                call = {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "describe_lanelets", "arguments": {"ids": []}},
                }
                process.stdin.write(json.dumps(call).encode() + b"\n")
                sent = json.loads(await page.recv())
                await page.send(json.dumps({"id": sent["id"], "result": answer}))
                reply = await asyncio.wait_for(process.stdout.readline(), 30)
            return json.loads(reply)["result"]
        finally:
            process.kill()
            await process.wait()

    result = asyncio.run(go())
    assert result["isError"] is False
    assert result["content"][0]["text"] == answer


# ---------------------------------------------------------------------------
# scenario-agent --editor
# ---------------------------------------------------------------------------


def test_claude_gets_the_bridge_through_mcp_config() -> None:
    command = launch_command(
        AGENTS["claude"], "make it rain", ["/py", "-m", "bridge", "ws://x"]
    )
    # The prompt last, after the ``--`` that ends --mcp-config's variadic list.
    assert command[:2] == ["claude", "--mcp-config"]
    assert json.loads(command[2]) == {
        "mcpServers": {
            EDITOR_SERVER: {"command": "/py", "args": ["-m", "bridge", "ws://x"]}
        }
    }
    assert command[3:] == ["--", "make it rain"]


def test_codex_gets_the_bridge_through_config_overrides() -> None:
    command = launch_command(AGENTS["codex"], None, ["/py", "-m", "bridge", "ws://x"])
    assert command == [
        "codex",
        "-c",
        f'mcp_servers.{EDITOR_SERVER}.command="/py"',
        "-c",
        f'mcp_servers.{EDITOR_SERVER}.args=["-m", "bridge", "ws://x"]',
    ]


@pytest.mark.parametrize(
    "program",
    [
        "/home/u/proj-\U0001f697/.venv/bin/python",
        '/home/u/a "quoted" \\ dir/python',
        "/home/u/\u00e9t\u00e9/python",
        "/opt/\x7f\x1b/python",
    ],
)
def test_codex_overrides_are_toml_that_reads_back(program: str) -> None:
    """Each -c value is TOML that decodes to the command, even for a path
    outside the BMP, which json.dumps wrote as a surrogate pair (#4071)."""
    args = ["-m", "bridge", "ws://127.0.0.1:1/#\U0001f697", 'a"b\\c']
    command = launch_command(AGENTS["codex"], None, [program, *args])
    overrides = [c for c in command if c.startswith("mcp_servers.")]
    assert len(overrides) == 2
    read = {}
    for override in overrides:
        key, _, value = override.partition("=")
        read[key] = tomllib.loads(f"v = {value}")["v"]
    assert read == {
        f"mcp_servers.{EDITOR_SERVER}.command": program,
        f"mcp_servers.{EDITOR_SERVER}.args": args,
    }


def test_codex_gets_no_arguments_as_an_empty_array() -> None:
    command = launch_command(AGENTS["codex"], None, ["/py"])
    assert command[-1] == f"mcp_servers.{EDITOR_SERVER}.args=[]"


def _fake_agent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[list[str]]:
    executed: list[list[str]] = []
    agent = tmp_path / "claude"
    agent.write_text("#!/bin/sh\n", encoding="utf-8")
    agent.chmod(0o755)
    monkeypatch.setattr(cli.shutil, "which", lambda _: str(agent))
    monkeypatch.setattr(
        cli.os, "execv", lambda _path, argv: executed.append(list(argv))
    )
    return executed


def test_editor_outside_a_repository_starts_the_agent_without_skills(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    executed = _fake_agent(monkeypatch, tmp_path)
    monkeypatch.setattr(cli, "find_repository_root", lambda _: None)

    def no_install(*args: object) -> None:
        raise AssertionError("installed skills outside a repository")

    monkeypatch.setattr(cli, "install", no_install)
    url = f"ws://127.0.0.1:41234/#{TOKEN}"
    cli.main(["claude", "--editor", url, "add", "a", "pedestrian"])
    assert len(executed) == 1
    argv = executed[0]
    config = json.loads(argv[argv.index("--mcp-config") + 1])
    server = config["mcpServers"][EDITOR_SERVER]
    assert server["command"] == sys.executable
    assert server["args"] == ["-m", "autoware_carla_scenario.agent.editor_bridge", url]
    # The request goes to the agent as it is, not to the write-scenario skill.
    assert argv[-2:] == ["--", "add a pedestrian"]


def test_editor_in_a_repository_installs_the_skills_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    executed = _fake_agent(monkeypatch, tmp_path)
    installed: list[Path] = []
    monkeypatch.setattr(cli, "find_repository_root", lambda _: tmp_path)

    def fake_install(_agents: object, root: Path) -> list[str]:
        installed.append(root)
        return []

    monkeypatch.setattr(cli, "install", fake_install)
    monkeypatch.chdir(tmp_path)
    cli.main(["claude", "--editor", f"ws://127.0.0.1:41234/#{TOKEN}"])
    assert installed == [tmp_path]
    assert "--mcp-config" in executed[0]


def _refuse_to_start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Fail a test that installs skills or starts the agent, and keep a
    regression from installing skills into the checkout."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "install", lambda *_: pytest.fail("installed skills"))
    monkeypatch.setattr(cli.os, "execv", lambda *_: pytest.fail("started the agent"))


def test_a_bad_editor_url_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _refuse_to_start(monkeypatch, tmp_path)
    assert cli.main(["claude", "--editor", "http://example.org"]) == 2
    assert "--editor" in capsys.readouterr().err


@pytest.mark.parametrize("port", ["0", "70000", "abc"])
def test_an_editor_url_with_a_bad_port_is_a_usage_error(
    port: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _refuse_to_start(monkeypatch, tmp_path)
    url = f"ws://127.0.0.1:{port}/#{TOKEN}"
    assert cli.main(["claude", "--editor", url]) == 2
    assert "--editor" in capsys.readouterr().err


@pytest.mark.parametrize("port", ["0", "70000", "abc"])
def test_the_bridge_refuses_a_bad_port_before_listening(
    port: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert editor_bridge.main([f"ws://127.0.0.1:{port}/#{TOKEN}"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("scenario-editor-mcp: ")
    assert "1-65535" in err or "expected an integer" in err
