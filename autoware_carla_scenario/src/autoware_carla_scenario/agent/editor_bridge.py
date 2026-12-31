"""The bridge between a coding agent and the web Scenario Editor (#3635).

A coding agent starts MCP servers as processes and speaks to them over stdio;
the Scenario Editor is a page in a browser, where the document, the map and
the Pyodide preview live.  This process is the MCP server the agent starts
(``scenario-agent <agent> --editor <url>`` configures it): it answers the
agent's ``tools/list`` itself and forwards each ``tools/call`` to the page,
which connects to it over a WebSocket on 127.0.0.1 and runs the tool.

Pairing: the page makes the URL, ``ws://127.0.0.1:<port>/#<token>``, and
shows the command that carries it.  The page's first message must carry the
token, and its ``Origin`` must be the published site or a local one
(:data:`DEFAULT_ORIGINS`), so another page cannot speak for the editor.

The MCP side is the stdio transport's newline-delimited JSON-RPC: the
``initialize`` handshake, ``ping``, ``tools/list`` and ``tools/call``; it
needs nothing beyond ``websockets`` (the ``agent`` extra).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from ..nesting import loads_json
from ..serve_bind import check_port

__all__ = [
    "DEFAULT_ORIGINS",
    "TOOLS",
    "EditorLink",
    "EditorNotConnectedError",
    "EditorUrl",
    "McpServer",
    "main",
    "parse_editor_url",
]

logger = logging.getLogger(__name__)

#: The MCP protocol version this server speaks when the client names none
#: it knows; a client's own version is echoed back (the tools are plain).
PROTOCOL_VERSION = "2025-06-18"

#: Where the editor may connect from: the published site, and a page served
#: from this machine (``npm run dev``, a local copy of the site).
DEFAULT_ORIGINS: tuple[str, ...] = (
    "https://autowarefoundation.github.io",
    r"re:http://(localhost|127\.0\.0\.1)(:\d+)?",
)

#: How long a tool may take in the page, s: a preview run is the longest.
CALL_TIMEOUT_S = {"run_preview": 900.0}
DEFAULT_CALL_TIMEOUT_S = 60.0

#: The largest message the page may send, bytes. websockets' default, 1 MiB,
#: is less than describe_lanelets' answer for every lanelet of a city map
#: (about 2.3 MB for 6800), and a message over the limit drops the page.
MAX_MESSAGE_BYTES = 64 * 2**20

_NOT_CONNECTED = (
    "The Scenario Editor is not connected. In the editor (the page that showed "
    "the command this agent was started with), open Edit with coding agent and keep the "
    "page open: it connects by itself."
)

#: The tools, as ``tools/list`` gives them; the page implements each.
TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_scenario",
        "description": (
            "Read the scenario open in the web Scenario Editor: the document as "
            "YAML (the Scenario IR the editor saves; its schema: `scenario-document "
            "schema`), its validation issues, the map it is on (`opendrive`: whether "
            "its .xodr is loaded, which run_preview needs), and what the user has "
            "selected in the editor."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "set_scenario",
        "description": (
            "Replace the scenario open in the editor with this YAML document (the "
            "whole document, as get_scenario returns it). The user sees the change "
            "at once and can undo it in one step. Returns the new document's "
            "validation issues; a document that does not parse is refused."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "yaml": {"type": "string", "description": "The whole document, YAML."}
            },
            "required": ["yaml"],
        },
    },
    {
        "name": "validate",
        "description": "Validate the scenario open in the editor; returns its issues.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "run_preview",
        "description": (
            "Run the scenario in the editor's preview: the framework itself in the "
            "browser (Pyodide), on mini-carla, with the STL driver as the ego. "
            "Takes up to a few minutes the first time (the bundle downloads). "
            "Returns the verdict (passed, the message, the simulated time) and "
            "every pass/fail condition's final status; a run that could not run "
            "has passed null and the end of its log. The user sees the run in "
            "the editor's Rerun viewer."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "describe_lanelets",
        "description": (
            "Describe lanelets of the scenario's map: length, speed limit, "
            "turn direction, successors and predecessors, left and right "
            "neighbours, and the centerline's first and last points (CARLA "
            "world coordinates, m, as the document's positions)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Lanelet ids.",
                }
            },
            "required": ["ids"],
        },
    },
    {
        "name": "find_lanelets",
        "description": (
            "Find the lanelets of the scenario's map at a point, or within a "
            "radius of it (CARLA world coordinates, m), nearest first."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "radius_m": {
                    "type": "number",
                    "description": "Search radius, m (default 0: the lanelets at the point).",
                },
            },
            "required": ["x", "y"],
        },
    },
]

_TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


class EditorNotConnectedError(RuntimeError):
    """A tool was called while no editor page is connected."""


@dataclass(frozen=True)
class EditorUrl:
    """Where the bridge listens, and the token the page must present."""

    host: str
    port: int
    token: str


_TOKEN = re.compile(r"[A-Za-z0-9_-]{16,128}")


def parse_editor_url(url: str) -> EditorUrl:
    """Read ``ws://127.0.0.1:<port>/#<token>`` (the URL the editor shows).

    Raises:
        ValueError: Not such a URL: another scheme or host (the bridge
            listens on this machine only), no port or one outside 1-65535,
            or no token.  A port of 0 would have the system pick one, which
            the editor would not know (#3734).
    """
    parts = urlsplit(url.strip())
    if parts.scheme != "ws":
        raise ValueError(f"{url!r}: expected ws://127.0.0.1:<port>/#<token>")
    if parts.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError(f"{url!r}: the editor bridge listens on 127.0.0.1 only")
    try:
        port = parts.port
    except ValueError:
        # urlsplit refuses a port above 65535 or one that is not digits.
        text = parts.netloc.rpartition(":")[2]
        if text.isascii() and text.isdigit():
            raise ValueError(
                f"{url!r}: port must be within 1-65535, got {text}"
            ) from None
        raise ValueError(f"{url!r}: port: expected an integer, got {text!r}") from None
    if port is None:
        raise ValueError(f"{url!r}: no port")
    try:
        check_port(port)
    except ValueError as error:
        raise ValueError(f"{url!r}: port {error}") from None
    if not _TOKEN.fullmatch(parts.fragment):
        raise ValueError(f"{url!r}: no token after '#' (16 to 128 of [A-Za-z0-9_-])")
    return EditorUrl("127.0.0.1", port, parts.fragment)


def origin_allowed(origin: str | None, allowed: Sequence[str]) -> bool:
    """Whether a page at *origin* may connect: an exact origin of *allowed*,
    or one its ``re:``-prefixed patterns match whole."""
    if not origin:
        return False
    for entry in allowed:
        if entry.startswith("re:"):
            if re.fullmatch(entry[3:], origin):
                return True
        elif entry.rstrip("/") == origin:
            return True
    return False


class EditorLink:
    """The page's side: who is connected, and the calls waiting for it."""

    def __init__(self, token: str, origins: Sequence[str] = DEFAULT_ORIGINS) -> None:
        self._token = token
        self._origins = tuple(origins)
        self._socket: Any = None
        #: The calls waiting for an answer, by id: the page (socket) each was
        #: sent to, and the future its answer settles.
        self._pending: dict[int, tuple[Any, asyncio.Future[Any]]] = {}
        self._next_id = 0

    @property
    def connected(self) -> bool:
        return self._socket is not None

    async def serve(self, socket: Any) -> None:
        """Handle one page's WebSocket (``websockets``' connection handler)."""
        origin = socket.request.headers.get("Origin") if socket.request else None
        if not origin_allowed(origin, self._origins):
            logger.warning("refused a page from origin %r", origin)
            await socket.close(4403, "origin not allowed")
            return
        try:
            hello = _loads(await asyncio.wait_for(socket.recv(), timeout=10))
        except (asyncio.TimeoutError, ValueError):
            await socket.close(4400, "expected a hello message")
            return
        if not isinstance(hello, dict) or hello.get("token") != self._token:
            logger.warning("refused a page with a wrong token (origin %r)", origin)
            await socket.close(4401, "wrong token")
            return
        if self._socket is not None:
            # A page that connects again (a reload, a second tab) replaces the old one.
            await self._socket.close(4409, "replaced by another page")
        self._socket = socket
        logger.info("editor connected from %s", origin)
        await socket.send(json.dumps({"type": "welcome"}))
        try:
            async for raw in socket:
                self._receive(socket, raw)
        except Exception as error:  # noqa: BLE001 - a dropped page is not an error here
            logger.info("editor connection ended: %s", error)
        finally:
            # Fail the calls sent to this page, whether it went away or another
            # page replaced it; the calls sent to a newer page are not its own.
            for call_id, (sent_to, future) in list(self._pending.items()):
                if sent_to is socket:
                    del self._pending[call_id]
                    if not future.done():
                        future.set_exception(EditorNotConnectedError(_NOT_CONNECTED))
            if self._socket is socket:
                self._socket = None
                logger.info("editor disconnected")

    def _receive(self, socket: Any, raw: str | bytes) -> None:
        """Settle the call *raw* answers, if *socket*'s page was sent it."""
        try:
            message = _loads(raw)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        call_id = message.get("id")
        # Not an id this link gave out (bool is an int, an object unhashable).
        if not isinstance(call_id, int) or isinstance(call_id, bool):
            return
        entry = self._pending.get(call_id)
        # A page answers only its own calls: a replaced page that lingers
        # does not settle one sent to the page that took over.
        if entry is None or entry[0] is not socket:
            return
        del self._pending[call_id]
        future = entry[1]
        if future.done():
            return
        if "error" in message:
            future.set_exception(RuntimeError(str(message["error"])))
        else:
            future.set_result(message.get("result"))

    async def call(self, tool: str, arguments: dict[str, Any], timeout: float) -> Any:
        """Run *tool* in the page and return its result.

        Raises:
            EditorNotConnectedError: No page is connected, or it went away.
            RuntimeError: The page's tool failed (its message).
            asyncio.TimeoutError: The page took longer than *timeout*.
        """
        socket = self._socket
        if socket is None:
            raise EditorNotConnectedError(_NOT_CONNECTED)
        self._next_id += 1
        call_id = self._next_id
        payload = json.dumps(
            {"type": "call", "id": call_id, "tool": tool, "args": arguments}
        )
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[call_id] = (socket, future)
        try:
            try:
                await socket.send(payload)
            except Exception as error:
                # The page closed between the check above and the send
                # (websockets' ConnectionClosed is no RuntimeError).  The
                # page's handler may have failed the future already: retrieve
                # that, or asyncio logs it as never retrieved.
                if not future.done():
                    future.cancel()
                elif not future.cancelled():
                    future.exception()
                raise EditorNotConnectedError(_NOT_CONNECTED) from error
            return await asyncio.wait_for(future, timeout)
        finally:
            self._pending.pop(call_id, None)


def _loads(text: str | bytes) -> Any:
    """The JSON *text*, from the page or the agent.

    Raises:
        ValueError: It is not JSON, or it nests too deep to read: a
            ``RecursionError`` from the parser too, so one deeply nested
            message is skipped as invalid JSON is, and does not end the
            page's connection or the process (#4588).
    """
    try:
        return loads_json(text)
    except RecursionError as error:
        raise ValueError(f"nested too deep to read: {error}") from None


class McpServer:
    """The agent's side: MCP's JSON-RPC requests, answered or forwarded."""

    def __init__(self, link: EditorLink) -> None:
        self._link = link

    async def handle(self, message: Any) -> dict[str, Any] | None:
        """Answer one JSON-RPC message; ``None`` for a notification.

        A request is always answered: an unexpected failure is a JSON-RPC
        internal error, so the agent's call does not wait forever.
        """
        try:
            return await self._handle(message)
        except Exception as error:
            logger.exception("a request failed")
            if not isinstance(message, dict) or "id" not in message:
                return None
            return {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32603, "message": f"internal error: {error}"},
            }

    async def _handle(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict) or "method" not in message:
            return None
        method = message["method"]
        if "id" not in message:
            return None  # notifications/initialized, notifications/cancelled, ...
        request_id = message["id"]
        params = message.get("params") or {}
        if method == "initialize":
            requested = params.get("protocolVersion")
            result: dict[str, Any] = {
                "protocolVersion": requested
                if isinstance(requested, str)
                else PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "scenario-editor", "version": _version()},
                "instructions": (
                    "These tools act on the scenario open in the user's web Scenario "
                    "Editor. Read it with get_scenario before changing it; write the "
                    "whole document with set_scenario; check it with validate and "
                    "run_preview. The user sees every change."
                ),
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            result = await self._call(params)
        else:
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": f"method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": request_id, "result": result}

    async def _call(self, params: dict[str, Any]) -> dict[str, Any]:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if name not in _TOOL_NAMES:
            return _tool_error(f"unknown tool {name!r}")
        timeout = CALL_TIMEOUT_S.get(str(name), DEFAULT_CALL_TIMEOUT_S)
        try:
            value = await self._link.call(str(name), arguments, timeout)
        except asyncio.TimeoutError:
            return _tool_error(
                f"the editor did not answer {name} within {timeout:.0f} s"
            )
        except (EditorNotConnectedError, RuntimeError) as error:
            return _tool_error(str(error))
        text = value if isinstance(value, str) else json.dumps(value, indent=1)
        return {"content": [{"type": "text", "text": text}], "isError": False}


def _tool_error(text: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text}], "isError": True}


def _version() -> str:
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    try:
        return version("autoware-carla-scenario")
    except PackageNotFoundError:
        return "0"


def _read_stdin(
    loop: asyncio.AbstractEventLoop, lines: asyncio.Queue[Any], stop: threading.Event
) -> None:
    """Hand *loop* stdin's lines, then ``None`` at EOF or the error that ended it.

    It runs in a daemon thread rather than the loop's default executor, which
    ``asyncio.run`` waits for on the way out: a ``readline`` that waits for a
    line would hold up Ctrl-C until stdin got one or closed (#4144).  Once
    *stop* is set (the serve ended), it stops at the next line it reads, which
    is lost: a later serve's reader gets the lines after it.
    """

    def put(item: Any) -> bool:
        try:
            loop.call_soon_threadsafe(lines.put_nowait, item)
        except RuntimeError:  # the loop is closed: nobody reads any more
            return False
        return True

    while True:
        try:
            line = sys.stdin.readline()
        except Exception as error:  # noqa: BLE001 - raised in the serve, as before
            if not stop.is_set():
                put(error)
            return
        if stop.is_set():
            return
        if not put(line or None) or not line:
            return


async def _serve_stdio(server: McpServer) -> None:
    loop = asyncio.get_running_loop()
    lines: asyncio.Queue[Any] = asyncio.Queue()
    stop = threading.Event()
    threading.Thread(
        target=_read_stdin, args=(loop, lines, stop), name="stdin", daemon=True
    ).start()
    try:
        await _serve_lines(server, lines)
    finally:
        stop.set()


async def _serve_lines(server: McpServer, lines: asyncio.Queue[Any]) -> None:
    lock = asyncio.Lock()
    tasks: set[asyncio.Task[None]] = set()

    async def answer(message: Any) -> None:
        response = await server.handle(message)
        if response is None:
            return
        async with lock:
            sys.stdout.write(json.dumps(response) + "\n")
            sys.stdout.flush()

    while True:
        line = await lines.get()
        if line is None:
            break
        if isinstance(line, Exception):
            raise line
        line = line.strip()
        if not line:
            continue
        try:
            message = _loads(line)
        except ValueError:
            continue
        # Each request in its own task: a preview run must not hold up a ping.
        task = asyncio.create_task(answer(message))
        tasks.add(task)
        task.add_done_callback(tasks.discard)


async def run(url: EditorUrl, origins: Sequence[str]) -> None:
    """Listen for the page and serve the agent on stdio until stdin closes."""
    try:
        from websockets.asyncio.server import serve  # noqa: PLC0415
    except ImportError as error:  # pragma: no cover - the agent extra has it
        raise SystemExit(
            "scenario-editor-mcp needs websockets: install the `agent` extra "
            "(`uv pip install 'autoware-carla-scenario[agent]'`)"
        ) from error
    link = EditorLink(url.token, origins)
    async with serve(link.serve, url.host, url.port, max_size=MAX_MESSAGE_BYTES):
        logger.info("waiting for the editor on ws://%s:%d", url.host, url.port)
        await _serve_stdio(McpServer(link))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scenario-editor-mcp",
        description=(
            "The MCP server (stdio) that connects a coding agent to the web Scenario "
            "Editor open in a browser; scenario-agent --editor starts it."
        ),
    )
    parser.add_argument("url", help="The editor's URL: ws://127.0.0.1:<port>/#<token>.")
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="ORIGIN",
        help=(
            "Also accept a page from this origin (e.g. https://example.org); "
            "repeatable. The published site and localhost are accepted already."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        url = parse_editor_url(args.url)
    except ValueError as error:
        print(f"scenario-editor-mcp: {error}", file=sys.stderr)
        return 2
    # stdout is the MCP channel: log to stderr only.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(message)s")
    try:
        asyncio.run(run(url, (*DEFAULT_ORIGINS, *args.allow_origin)))
    except KeyboardInterrupt:
        return 130
    except OSError as error:
        print(
            f"scenario-editor-mcp: cannot listen on {url.port}: {error}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
