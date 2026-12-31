"""The socket-free half of :mod:`.protocol`: its constants and message lines.

:mod:`.protocol` describes the messages between a run and the HILS bridge and
re-exports everything here; this module holds what needs no socket, so a
module such as :mod:`~autoware_carla_scenario.actions.communication_loss` can
import it.
"""

from __future__ import annotations

import json
import math
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    "BRIDGE_FEATURES",
    "COMMAND_FIELDS",
    "COMMAND_MODES",
    "COMMAND_VALUE_LIMIT",
    "DEFAULT_PORT",
    "LINK_DIRECTIONS",
    "PROTOCOL_VERSION",
    "RUNNER_MESSAGES",
    "command_value",
    "encode",
    "format_address",
    "parse_address",
]

#: Bumped on an incompatible change.  The bridge announces it (``hello``) and
#: the run checks it: a run of another version ends rather than misread the
#: bridge.
PROTOCOL_VERSION = 1

#: The port the bridge listens on unless told otherwise.
DEFAULT_PORT = 7700

#: How an ECU's command drives the ego:
#:
#: * ``"control"`` -- CARLA's ``VehicleControl``: pedals, steering wheel, gear.
#: * ``"ackermann"`` -- CARLA's ``VehicleAckermannControl``: a steering angle
#:   and a target speed / acceleration, which CARLA's controller tracks.
COMMAND_MODES: Tuple[str, ...] = ("control", "ackermann")

#: Each mode's fields and what they mean (CARLA's conventions).
COMMAND_FIELDS: Dict[str, Dict[str, str]] = {
    "control": {
        "throttle": "[0, 1]",
        "brake": "[0, 1]",
        "steer": "[-1, 1], positive to the right",
        "hand_brake": "0 or 1",
        "reverse": "0 or 1",
        "manual_gear_shift": "0 or 1",
        "gear": "the gear, with manual_gear_shift",
    },
    "ackermann": {
        "steer": "rad, the front wheels' angle, positive to the right",
        "steer_speed": "rad/s; 0 steers at once",
        "speed": "m/s, the target speed; negative reverses",
        "acceleration": "m/s^2",
        "jerk": "m/s^3",
    },
}

#: The largest magnitude a command field may have: CARLA's controls are 32-bit
#: floats, which turn a larger (finite) double into an infinity.
COMMAND_VALUE_LIMIT = 3.4028234663852886e38


def command_value(value: float) -> Optional[float]:
    """A command field's *value* as a float, or ``None`` when it is not a
    number CARLA can take: not finite (NaN, an infinity), or beyond
    :data:`COMMAND_VALUE_LIMIT` -- an integer too large for a float (whose
    ``float()`` raises ``OverflowError``) included."""
    try:
        number = float(value)
    except OverflowError:
        return None
    if not math.isfinite(number) or abs(number) > COMMAND_VALUE_LIMIT:
        return None
    return number


#: The messages a run sends the bridge (the table of :mod:`.protocol`).
RUNNER_MESSAGES: Tuple[str, ...] = (
    "start",
    "end",
    "disconnect",
    "reconnect",
    "send",
    "watch",
)

#: What a bridge says in its ``hello`` that it serves beyond protocol 1's
#: first messages (``features``): a run asks an older bridge for none of them.
BRIDGE_FEATURES: Tuple[str, ...] = ("send", "watch")

#: Which way of a device's link a ``disconnect`` stops: what the simulation
#: sends the ECU, what the ECU sends back, or both.
LINK_DIRECTIONS: Tuple[str, ...] = ("to_ecu", "from_ecu", "both")


def encode(message: Mapping[str, Any]) -> bytes:
    """One message, as the line that carries it."""
    return (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")


#: How much of a refused line an error of :mod:`.protocol`'s ``LineReader``
#: quotes, bytes.
_PREVIEW_BYTES = 200


def _preview(line: bytes) -> str:
    """The start of *line*, for an error message."""
    if len(line) > _PREVIEW_BYTES:
        return f"{line[:_PREVIEW_BYTES]!r}... ({len(line)} bytes)"
    return repr(line)


def _parse_port(text: str, address: str) -> int:
    """The port *text* of *address*: a whole number in 0..65535 (0 picks one)."""
    if not text:
        raise ValueError(f"address {address!r}: the port after ':' is empty")
    for c in text:
        if c < "0" or c > "9":
            raise ValueError(
                f"address {address!r}: the port {text!r} is not a whole number"
            )
    port = int(text)
    if port > 65535:
        raise ValueError(f"address {address!r}: the port {port} is not within 0-65535")
    return port


def parse_address(address: str, default_port: int = DEFAULT_PORT) -> Tuple[str, int]:
    """*address* as ``(host, port)``.

    The forms taken:

    * ``host:port`` and ``host`` (*default_port*); an empty host
      (``:7700``) is ``0.0.0.0``.
    * ``[host]:port`` and ``[host]``, for an IPv6 address: ``[::1]:7700``.
    * An IPv6 address without brackets (more than one ``:``), such as ``::1``,
      is a host alone, on *default_port*: ``fe80::1:7700`` is that whole
      address, not port 7700 of ``fe80::1``. Give a port with brackets.

    The host comes back without brackets, as :func:`socket.create_server` and
    :func:`socket.create_connection` take it.

    Raises:
        ValueError: The port is not a whole number in 0..65535, or the
            brackets are unbalanced or empty.
    """
    if address.startswith("["):
        end = address.find("]")
        if end < 0:
            raise ValueError(f"address {address!r}: '[' is never closed by ']'")
        host = address[1:end]
        if not host:
            raise ValueError(f"address {address!r}: no host between '[' and ']'")
        if "[" in host:
            raise ValueError(f"address {address!r}: a '[' inside the brackets")
        rest = address[end + 1 :]
        if not rest:
            return host, default_port
        if not rest.startswith(":"):
            raise ValueError(
                f"address {address!r}: expected ':port' after ']', got {rest!r}"
            )
        return host, _parse_port(rest[1:], address)
    if "[" in address or "]" in address:
        raise ValueError(
            f"address {address!r}: brackets go around the host only: [host]:port"
        )
    colons = address.count(":")
    if colons == 0:
        return address, default_port
    if colons > 1:
        # An IPv6 address without brackets: all of it is the host.
        return address, default_port
    host, _, port = address.partition(":")
    return host or "0.0.0.0", _parse_port(port, address)


def format_address(host: str, port: int) -> str:
    """``host:port``, with an IPv6 *host* in brackets (``[::1]:7700``).

    The inverse of :func:`parse_address`.
    """
    if ":" in host:
        return f"[{host}]:{port}"
    return f"{host}:{port}"
