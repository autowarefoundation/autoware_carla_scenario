"""Where the web applications (``viewer``, ``scenario-editor``) listen: the
default host, the TCP port range, which hosts are loopback ones, and the
warning when they listen beyond this machine, which the HILS bridge's run link
(``hils.link``) gives too.

Both serve an HTTP API with no authentication, so both bind
:data:`DEFAULT_HOST`, the loopback interface, unless told otherwise, and
both say so on stderr (:func:`warn_if_exposed`) when they are told to listen
on a host :func:`is_loopback` does not take.  :func:`check_port` is the
range check of the TCP ports the web applications read, from the command
line (``serve_cli.port``) or not (the editor's "fetch OpenDRIVE" form,
#1781): :func:`~autoware_carla_scenario.number_settings.is_port`, the test of
:func:`~autoware_carla_scenario.number_settings.check_port`, the one check of
a port setting, worded to follow the option or field's name (#2620).

:mod:`.serve_cli`, which adds the options to an ``argparse`` parser,
re-exports these.
"""

from __future__ import annotations

import ipaddress
import sys

from .number_settings import is_port
from .value_text import shown

__all__ = [
    "DEFAULT_HOST",
    "check_port",
    "ipv4_number",
    "is_loopback",
    "warn_if_exposed",
]

#: The address both applications bind unless ``--host`` or the environment
#: names another: reachable from this machine only.
DEFAULT_HOST = "127.0.0.1"


def check_port(number: int) -> int:
    """Return *number* if it is a TCP port number, within 1-65535: an
    integer :func:`~autoware_carla_scenario.number_settings.is_port` takes,
    so not a bool, which is an int to Python.

    Raises:
        ValueError: If it is not, worded to follow the option or field's
            name ("must be within 1-65535, got 70000").
    """
    if not is_port(number):
        raise ValueError(f"must be within 1-65535, got {shown(number)}")
    return number


#: The digits of an IPv4 literal's part, in the order of their value: a
#: hex part's ``a``-``f`` too, either case (:func:`_ipv4_part`).
_DIGITS = "0123456789abcdef"
_UPPER_HEX_DIGITS = "ABCDEF"

#: The largest value an IPv4 address's 32 bits hold.
_MAX_IPV4 = 0xFFFFFFFF


def _ipv4_part(part: str) -> int:
    """The number one dot-separated part of an IPv4 literal reads as; -1 if
    it is none.

    Decimal, octal with a leading ``0`` (``0177``), or hex with ``0x`` or
    ``0X`` and at least one hex digit (``0x7f``); nothing else, not a sign
    or a space.  Above 32 bits it is none, as to ``inet_aton``.
    """
    if not part:
        return -1
    base = 10
    digits = part
    if len(part) > 1 and part[0] == "0":
        if part[1] == "x" or part[1] == "X":
            base = 16
            digits = part[2:]
            if not digits:
                return -1
        else:
            base = 8
            digits = part[1:]
    value = 0
    for c in digits:
        digit = _DIGITS.find(c)
        if digit < 0 and _UPPER_HEX_DIGITS.find(c) >= 0:
            digit = 10 + _UPPER_HEX_DIGITS.find(c)
        if digit < 0 or digit >= base:
            return -1
        value = value * base + digit
        if value > _MAX_IPV4:
            return -1
    return value


def ipv4_number(host: str) -> int | None:
    """The 32-bit address *host* names if it is an IPv4 literal as
    ``inet_aton`` reads one, which binding it does; ``None`` if it is not.

    One to four dot-separated parts, each decimal, octal with a leading
    ``0`` or hex with ``0x`` (:func:`_ipv4_part`): of *n* parts, the first
    *n* - 1 are a byte each (at most 255) and the last fills the remaining
    32 - 8(*n* - 1) bits, so ``127.1``, ``0177.0.0.1`` and ``0x7f000001`` are
    all ``127.0.0.1``.  An empty part, so a trailing dot (``127.0.0.1.``),
    and any other character are no literal: the resolver looks the name up.
    """
    parts = host.split(".")
    if len(parts) > 4:
        return None
    number = 0
    for part in parts[:-1]:
        value = _ipv4_part(part)
        if value < 0 or value > 255:
            return None
        number = number * 256 + value
    last = _ipv4_part(parts[-1])
    bits = 32 - 8 * (len(parts) - 1)
    if last < 0 or last >= 1 << bits:
        return None
    return (number << bits) | last


def is_loopback(host: str) -> bool:
    """Whether *host* is reachable from this machine only.

    An IPv4 or IPv6 loopback address (``127.0.0.0/8``, ``::1``, bracketed or
    not, or IPv4-mapped ``::ffff:127.0.0.1``) or ``localhost``.  An IPv4
    address in any spelling the bind reads (:func:`ipv4_number`: ``127.1``,
    ``0177.0.0.1``, ``0x7f.1``) counts.  Any other host name may resolve to
    anything, so it is not; nor is ``::``, every IPv6 interface.
    """
    if host.lower().rstrip(".") == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        # A short, octal or hex IPv4 literal, which ipaddress refuses but the
        # bind reads (#2656); anything else is a host name, which may
        # resolve to anything.
        number = ipv4_number(host.strip("[]"))
        return number is not None and number >> 24 == 127
    if isinstance(address, ipaddress.IPv6Address):
        # The member, for Codon, which reads no attribute of one member off
        # the union ip_address() gives (docs/typecheck.md).
        v6: ipaddress.IPv6Address = address
        if v6.ipv4_mapped:
            return v6.ipv4_mapped.is_loopback
    return address.is_loopback


#: How :func:`warn_if_exposed` tells the web applications to serve this
#: machine only.
_HOST_HINT = "Pass --host 127.0.0.1 to serve this machine only."


#: What :func:`warn_if_exposed` adds for a web application that checks no
#: ``Host`` header (bound to every interface, ``web_origin.is_wildcard``).
_REBINDING_NOTE = (
    "Bound to every interface, it checks no Host header, so any web page "
    "opened in a browser that can reach it can do so too, through DNS "
    "rebinding; pass --host with one of this machine's addresses to keep "
    "the check."
)


def warn_if_exposed(
    prog: str,
    host: str,
    port: int,
    what: str,
    *,
    hint: str = _HOST_HINT,
    rebinding: bool = False,
) -> None:
    """Warn on stderr that *prog* is about to serve beyond this machine;
    *hint* says how not to (by default, :data:`_HOST_HINT`).

    *rebinding* says that it checks no ``Host`` header -- a web application
    bound to every interface (``web_origin.is_wildcard``) -- so that any web
    page the user opens can drive it through DNS rebinding, not only who
    can reach the port; the warning then says so (#2620)."""
    if is_loopback(host):
        return
    # An IPv6 address is bracketed, so its port reads apart from it.
    bound = f"[{host}]" if ":" in host and not host.startswith("[") else host
    note = f" {_REBINDING_NOTE}" if rebinding else ""
    print(  # noqa: T201
        f"{prog}: WARNING: listening on {bound}:{port} with no authentication; "
        f"anyone who can reach this port can {what}.{note} {hint}",
        file=sys.stderr,
    )
