"""The ``--port`` option type of the package's commands.

``port`` is the ``type=`` of every TCP port option in the package
(``scenario-hils`` and ``detect-no-3d-model``): a port outside 1-65535, or one
that is not an integer, is a usage error (exit 2) rather than a traceback from
whatever opens the socket (#1774).  ``check_port`` is the range check on its
own.

What does not need ``argparse`` -- the range check, which hosts are loopback
ones and the warning -- is the checked :mod:`.serve_bind`'s, re-exported here
as the same functions.
"""

from __future__ import annotations

import argparse

from .serve_bind import check_port, is_loopback, warn_if_exposed

__all__ = [
    "check_port",
    "is_loopback",
    "port",
    "warn_if_exposed",
]


def port(text: str) -> int:
    """A ``--port`` value: a TCP port number, within 1-65535.

    For ``argparse``'s ``type=``, so a bad value is a usage error (exit 2).
    0 is refused too: it would have the system pick a port, which the command
    would not report, and which no CARLA server listens on.
    """
    try:
        number = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    try:
        return check_port(number)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None
