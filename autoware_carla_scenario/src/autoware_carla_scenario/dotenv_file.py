"""The run's ``.env`` file, loaded by every command that reads its variables.

``docs/installation.md`` ("Environment Configuration") lets a ``.env`` file set
the package's variables. :mod:`~autoware_carla_scenario.server` loads it on
import, which covers the scenario runner, but ``scenario-setup`` never
imports it, so ``AUTOWARE_CARLA_SCENARIO_HOME`` set there was ignored
(#2851). ``scenario-setup`` calls :func:`load_run_dotenv` before it builds its
parser, the same call the server makes, so the two cannot drift apart.

A ``.env`` that cannot be loaded -- not UTF-8, unreadable, or setting a
variable the environment cannot hold (a NUL byte, a name with ``=``) -- is
skipped whole, with a one-line warning naming it, not raised (#3921): the file
is an optional convenience, may be an unrelated one in a parent directory, and
is loaded on import of the server, where an exception would break every
``scenario`` command, those that need none of its variables included.  A
directory named ``.env`` is passed over silently, as python-dotenv's search
passes over it, and so is a working directory that was removed.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

from dotenv import find_dotenv
from dotenv.main import DotEnv

from .value_text import printable_text

#: The values python-dotenv takes as "set" for ``PYTHON_DOTENV_DISABLED``,
#: which load_dotenv() honours and so does :func:`load_run_dotenv`.
_DISABLED = frozenset({"1", "true", "t", "yes", "y"})


def run_dotenv_path() -> str:
    """The run's ``.env``: the nearest one from the working directory up
    (``""`` when there is none).

    Not the one nearest this file (find_dotenv()'s default), which is no file
    in a global, Docker or ``uv tool`` install and the framework checkout's in
    an editable one.

    A working directory that was removed (or cannot be read) has no ``.env``:
    find_dotenv() calls os.getcwd(), whose error would break every command.
    """
    try:
        return find_dotenv(usecwd=True)
    except OSError:
        return ""


def load_run_dotenv() -> str:
    """Load the run's ``.env`` into ``os.environ``; return its path (``""``
    when there is none).

    The file is :func:`run_dotenv_path`'s.  The environment wins over it: an
    exported variable is left as it is, and a ``${VAR}`` in the file expands
    to the exported value first -- load_dotenv(override=False)'s behaviour.

    All or nothing: a file that cannot be read, is not UTF-8, or would set a
    variable the environment cannot hold is skipped, nothing of it set, with a
    warning on stderr naming it; its path is still returned.
    """
    path = run_dotenv_path()
    if not path or _disabled():
        return path
    try:
        values = _dotenv_values(path)
    except (UnicodeDecodeError, OSError) as exc:
        _warn(path, _reason(exc))
        return path
    to_set = {k: v for k, v in values.items() if v is not None and k not in os.environ}
    for key, value in to_set.items():
        problem = _unsettable(key, value)
        if problem:
            _warn(path, problem)
            return path
    for key, value in to_set.items():
        os.environ[key] = value
    return path


def _disabled() -> bool:
    """``PYTHON_DOTENV_DISABLED`` is set to a truthy value, as python-dotenv
    reads it: load_dotenv() then loads nothing."""
    return os.environ.get("PYTHON_DOTENV_DISABLED", "").casefold() in _DISABLED


def _dotenv_values(path: str) -> Dict[str, Optional[str]]:
    """The values load_dotenv(path, override=False) would set, read and
    interpolated the same way but not set.  Not dotenv_values(), which
    interpolates as override=True does: the file's own values over the
    environment's."""
    return dict(DotEnv(path, encoding="utf-8", interpolate=True, override=False).dict())


def _unsettable(key: str, value: str) -> str:
    """Why ``os.environ[key] = value`` would raise (``""`` when it would
    not): putenv() refuses a NUL byte and a name that is empty or holds
    ``=``, and os.environ first encodes both in the file system encoding,
    which need not be UTF-8 (a Latin-1 or a C locale without UTF-8 mode)."""
    if not key or "=" in key or "\0" in key:
        return f"{key!r} is not a variable name"
    if "\0" in value:
        return f"the value of {key} holds a NUL byte"
    try:
        os.fsencode(key)
        os.fsencode(value)
    except UnicodeEncodeError:
        return (
            f"{key} cannot be encoded for the environment "
            f"({sys.getfilesystemencoding()})"
        )
    return ""


def _warn(path: str, reason: str) -> None:
    """The one-line warning that *path* is skipped, as stderr can write it
    (a path that is not UTF-8 on a strict stderr)."""
    print(  # noqa: T201
        printable_text(f"Warning: ignoring {path}: {reason}", sys.stderr),
        file=sys.stderr,
    )


def _reason(exc: BaseException) -> str:
    """Why the ``.env`` could not be read, in a few words."""
    if isinstance(exc, UnicodeDecodeError):
        return f"not UTF-8 ({exc.reason} at byte {exc.start})"
    if isinstance(exc, OSError) and exc.strerror:
        return f"cannot read it ({exc.strerror})"
    return str(exc)
