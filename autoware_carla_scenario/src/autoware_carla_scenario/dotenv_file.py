"""The run's ``.env`` file, loaded by every command that reads its variables.

``docs/installation.md`` ("Environment Configuration") lets a ``.env`` file set
the package's variables. :mod:`~autoware_carla_scenario.server` loads it on
import, which covers the scenario runner, but ``scenario-setup`` and the
``viewer`` never import it, so ``AUTOWARE_CARLA_SCENARIO_HOME`` or
``VIEWER_PORT`` set there were ignored (#2851). They call
:func:`load_run_dotenv` before they build their parsers, the same call the
server makes, so the commands cannot drift apart.
"""

from __future__ import annotations

from dotenv import find_dotenv, load_dotenv


def load_run_dotenv() -> str:
    """Load the run's ``.env`` into ``os.environ``; return its path (``""``
    when there is none).

    The run's own ``.env`` is the nearest one from the working directory up,
    not the one nearest this file (find_dotenv()'s default), which is no file
    in a global, Docker or ``uv tool`` install and the framework checkout's in
    an editable one.  The environment wins over it: an exported variable is
    left as it is.
    """
    path = find_dotenv(usecwd=True)
    load_dotenv(path, override=False)
    return path
