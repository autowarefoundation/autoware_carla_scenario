"""The run's ``.env`` file, loaded by every command that reads its variables.

``docs/installation.md`` ("Environment Configuration") lets a ``.env`` file set
the package's variables. :mod:`~autoware_carla_scenario.server` loads it on
import, which covers the scenario runner, but ``scenario-setup`` and the
``viewer`` never import it, so ``AUTOWARE_CARLA_SCENARIO_HOME`` or
``VIEWER_PORT`` set there were ignored (#2851). ``scenario-setup`` calls
:func:`load_run_dotenv` before it builds its parser, the same call the server
makes, so the two cannot drift apart. The viewer takes only its own
``VIEWER_*`` variables from the file found at :func:`run_dotenv_path`: the
scenario runs it starts load their own directory's ``.env``, which variables
it exported would override.
"""

from __future__ import annotations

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
    """
    path = run_dotenv_path()
    load_dotenv(path, override=False)
    return path
