"""The bridge's end of the link with scenario runs (:mod:`.protocol`).

:class:`RunnerLink` listens for runs and serves one at a time: what a run asks
(``start``, ``end``, ``disconnect``, ``reconnect``) and its going away become
events on a queue the bridge's loop takes them from, so lifecycle steps run on
the bridge's own thread, in order with its ticks; :meth:`RunnerLink.send`
answers (from any thread: the ECUs' commands are forwarded from the threads
receiving them).

Each connection gets a number, and every event carries its connection's: the
bridge may still be serving one run's ``start`` when that run gives up and the
next connects, so it answers with the number of the request it answers
(:meth:`RunnerLink.send`'s *conn*), and a reply whose connection is no longer
the current one is dropped instead of reaching the next run (#2742).

Threads and the connection: the serving thread alone reads it (a
:class:`~.protocol.LineReader`, which waits with a select and leaves the
socket's timeout alone) and alone closes it; senders write it one at a time,
under the link's lock, bounded by the socket's own timeout
(:data:`SEND_TIMEOUT_S`).  A send that fails may have written part of its line,
so the link shuts the connection down rather than send after it: the serving
thread then sees the run gone (#1792).
"""

from __future__ import annotations

import logging
import queue
import socket
import threading
from typing import Any, Dict, Mapping, Optional, Tuple

from ..serve_bind import warn_if_exposed
from .protocol import (
    BRIDGE_FEATURES,
    PROTOCOL_VERSION,
    RUNNER_MESSAGES,
    LineReader,
    encode,
    format_address,
    parse_address,
)

__all__ = ["SEND_TIMEOUT_S", "RunnerLink"]

logger = logging.getLogger(__name__)

#: An event for the bridge: ``("connect" | "start" | "end" | "disconnect" |
#: "reconnect" | "gone", message, connection)``, *connection* numbering the
#: run's connection (from 1, one per connection the link accepts).
Event = Tuple[str, Dict[str, Any], int]

#: How often the threads look at whether the link is closing, seconds.
_POLL_S = 0.2

#: How long a send may wait for a run that does not read, seconds; past it the
#: run counts as gone.  The connection's own timeout: the reader does not set
#: one.
SEND_TIMEOUT_S = 10.0

#: How the exposure warning tells the bridge to serve fewer hosts (docs/hils.md,
#: "Exposure"): the default, ``0.0.0.0``, is every interface.
_EXPOSURE_HINT = (
    "Set runner.listen (or --listen) to the runner-facing interface's address "
    "or 127.0.0.1, or firewall the port."
)


class RunnerLink:
    """Listens for scenario runs at *address* (``host:port``; port 0 picks one).

    An IPv6 address is written in brackets to give a port (``[::1]:7700``);
    :func:`~.wire.parse_address` lists the forms. ``[::]`` also takes IPv4
    connections where the OS supports dual-stack sockets
    (:func:`socket.has_dualstack_ipv6`); elsewhere it is IPv6 only, and
    ``0.0.0.0`` listens on IPv4.

    The link has no authentication: listening on an address that is not a
    loopback one, it warns so on stderr
    (:func:`~autoware_carla_scenario.serve_bind.warn_if_exposed`).

    Args:
        address: Where to listen.
        events: Where the runs' requests go.
    """

    def __init__(self, address: str, events: "queue.Queue[Event]") -> None:
        host, port = parse_address(address)
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        # ``[::]`` is every address: IPv4 too, where the OS can serve both on
        # one socket (else it is IPv6 only, and ``0.0.0.0`` is for IPv4).
        dualstack = host == "::" and socket.has_dualstack_ipv6()
        self._server = socket.create_server(
            (host, port), family=family, dualstack_ipv6=dualstack, reuse_port=False
        )
        self._server.settimeout(_POLL_S)
        warn_if_exposed(
            "scenario-hils",
            host,
            port or self.address[1],  # the one port 0 picked
            "start and end runs on the ECUs and read the commands they send",
            hint=_EXPOSURE_HINT,
        )
        self._events = events
        self._conn: Optional[socket.socket] = None
        #: The number of the connection being served (0 before the first),
        #: under :attr:`_lock`; it stays when the connection goes, and the
        #: next connection's is one more.
        self._conn_number = 0
        self._lock = threading.Lock()
        self._closing = threading.Event()
        self._thread = threading.Thread(
            target=self._serve, name="hils-runner", daemon=True
        )

    @property
    def address(self) -> Tuple[str, int]:
        """Where the link listens."""
        host, port = self._server.getsockname()[:2]
        return str(host), int(port)

    @property
    def connected(self) -> bool:
        """Whether a run is connected."""
        return self._conn is not None

    def start(self) -> None:
        """Start serving runs."""
        self._thread.start()
        logger.info("waiting for scenario runs on %s", format_address(*self.address))

    def current(self, conn: int) -> bool:
        """Whether *conn* numbers the connected run's connection."""
        with self._lock:
            return self._conn is not None and self._conn_number == conn

    def send(self, message: Mapping[str, Any], conn: Optional[int] = None) -> bool:
        """Send *message* to the connected run; whether it went.

        With *conn*, the number of the connection *message* answers (an
        event's), it goes only if that connection is still the current one:
        a reply to a run that has gone is dropped, not sent to the next.

        A send that fails (the run gone, or not reading for
        :data:`SEND_TIMEOUT_S`) may have left part of its line on the
        connection, so it ends the connection: nothing more is sent on it, and
        the serving thread reports the run gone.
        """
        data = encode(message)
        with self._lock:
            sock = self._conn
            if sock is None:
                return False
            if conn is not None and conn != self._conn_number:
                logger.debug(
                    "dropped a %r for connection %d: connection %d is current",
                    message.get("type"),
                    conn,
                    self._conn_number,
                )
                return False
            try:
                sock.sendall(data)
            except OSError as exc:
                logger.warning("the link with the scenario run failed: %s", exc)
                # Not closed here: the serving thread may be reading it, and
                # closes it itself once the shutdown wakes it.
                self._conn = None
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                return False
        return True

    def close(self) -> None:
        """Stop serving; a connected run sees the link close."""
        self._closing.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._server.close()

    def _serve(self) -> None:
        while not self._closing.is_set():
            try:
                conn, peer = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            try:
                self._serve_one(conn, peer)
            except Exception:
                # Whatever one run does, the next is still served.
                logger.exception("the link with a scenario run failed")

    def _serve_one(self, conn: socket.socket, peer: Any) -> None:
        with self._lock:
            self._conn_number += 1
            number = self._conn_number
        try:
            logger.info(
                "scenario run connected from %s",
                format_address(str(peer[0]), int(peer[1])),
            )
            # Blocking, but no send waits past SEND_TIMEOUT_S; the reader
            # waits with a select and leaves this alone.
            conn.settimeout(SEND_TIMEOUT_S)
            with self._lock:
                self._conn = conn
            self.send(
                {
                    "type": "hello",
                    "protocol": PROTOCOL_VERSION,
                    "features": BRIDGE_FEATURES,
                },
                number,
            )
            self._events.put(("connect", {}, number))
            self._read(conn, number)
        finally:
            with self._lock:
                self._conn = None
            conn.close()
            logger.info("scenario run disconnected")
            self._events.put(("gone", {}, number))

    def _read(self, conn: socket.socket, number: int) -> None:
        reader = LineReader(conn)
        while not self._closing.is_set() and not reader.closed:
            try:
                messages = reader.read(timeout=_POLL_S)
            except ValueError as exc:
                logger.warning("a run sent what is not a message: %s", exc)
                return
            for message in messages:
                kind = str(message.get("type"))
                if kind in RUNNER_MESSAGES:
                    self._events.put((kind, message, number))
                else:
                    logger.warning("a run sent an unknown message %r", kind)
