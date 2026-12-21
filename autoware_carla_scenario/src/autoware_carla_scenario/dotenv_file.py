"""The run's ``.env`` file, loaded by every command that reads its variables.

``docs/installation.md`` ("Environment Configuration") lets a ``.env`` file set
the package's variables. :mod:`~autoware_carla_scenario.server` loads it on
import, which covers the scenario runner, but ``scenario-setup`` never
imports it, so ``AUTOWARE_CARLA_SCENARIO_HOME`` set there was ignored
(#2851). ``scenario-setup`` calls :func:`load_run_dotenv` before it builds its
parser, the same call the server makes, so the two cannot drift apart.

A ``.env`` that cannot be read -- not UTF-8, unreadable, not a file -- is
skipped with a one-line warning naming it, not raised (#3921): the file is an
optional convenience, may be an unrelated one in a parent directory, and is
loaded on import of the server, where an exception would break every
``scenario`` command, those that need none of its variables included.
"""

from __future__ import annotations

import sys

from dotenv import find_dotenv, load_dotenv


def run_dotenv_path() -> str:
    """The run's ``.env``: the nearest one from the working directory up
    (``""`` when there is none).

    Not the one nearest this file (find_dotenv()'s default), which is no file
    in a global, Docker or ``uv tool`` install and the framework checkout's in
    an editable one.
    """
    return find_dotenv(usecwd=True)


def load_run_dotenv() -> str:
    """Load the run's ``.env`` into ``os.environ``; return its path (``""``
    when there is none).

    The file is :func:`run_dotenv_path`'s.  The environment wins over it: an
    exported variable is left as it is.

    A file that cannot be read or decoded as UTF-8 is skipped, nothing of it
    loaded, with a warning on stderr naming it; its path is still returned.
    """
    path = run_dotenv_path()
    if not path:
        return path
    try:
        # python-dotenv reads the whole file before it sets a variable, so a
        # file that fails to decode half-way sets none.
        load_dotenv(path, override=False)
    except (UnicodeDecodeError, OSError) as exc:
        print(  # noqa: T201
            f"Warning: ignoring {path}: {_reason(exc)}", file=sys.stderr
        )
    return path


def _reason(exc: BaseException) -> str:
    """Why the ``.env`` could not be loaded, in a few words."""
    if isinstance(exc, UnicodeDecodeError):
        return f"not UTF-8 ({exc.reason} at byte {exc.start})"
    if isinstance(exc, OSError) and exc.strerror:
        return f"cannot read it ({exc.strerror})"
    return str(exc)
