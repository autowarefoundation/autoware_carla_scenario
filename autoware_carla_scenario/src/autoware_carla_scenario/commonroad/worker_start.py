"""The command that starts the CommonRoad worker, and the worker's error.

The command is, in order:

1. ``$AUTOWARE_CARLA_SCENARIO_COMMONROAD_WORKER``, split as a shell would;
2. ``commonroad-metrics-worker`` on the ``PATH``;
3. in a checkout of the repository, ``uv run --project <checkout>/commonroad_metrics
   commonroad-metrics-worker``, which builds the environment the first time.

Whichever it is, it starts in :func:`worker_environment`: without the
variables that would point a ``uv`` at the framework's own environment, which
``uv run --project`` would otherwise sync to the worker's lock (protobuf 3,
#3351), nor the caller's ``UV_PYTHON``, which would ask the worker's project
(Python 3.10 and 3.11 only) for the framework's Python (#3920).

It needs neither ``select`` nor the worker's JSON: :mod:`.worker`, which
starts the worker and speaks to it, re-exports it.  So are the checks of what
a started worker answers (:func:`unknown_measures_problem`,
:func:`answer_problem`, #2386), which :mod:`.session` raises with.
"""

from __future__ import annotations

import os
import shlex
import shutil
from pathlib import Path
from typing import Optional

from ..uv_env import UV_PYTHON_REQUEST_VARS, uv_child_environment

__all__ = [
    "WORKER_ENV",
    "WORKER_SCRIPT",
    "CommonRoadWorkerError",
    "answer_problem",
    "unknown_measures_problem",
    "worker_command",
    "worker_environment",
]

#: The environment variable that names the command starting the worker.
WORKER_ENV = "AUTOWARE_CARLA_SCENARIO_COMMONROAD_WORKER"
#: The worker's console script.
WORKER_SCRIPT = "commonroad-metrics-worker"


class CommonRoadWorkerError(RuntimeError):
    """The worker could not be started, or failed to answer."""

    # A constructor of its own that hands on what it is given, so Python
    # builds it as RuntimeError's would: the same args,
    # message and repr for any arguments, and the same TypeError for a
    # keyword.
    def __init__(self, *args: str, **kwargs: str) -> None:
        super().__init__(*args, **kwargs)


#: How much of an answer out of protocol an error quotes.
_EXCERPT_CHARS = 200


def _excerpt(line: str) -> str:
    """*line*, stripped and cut to :data:`_EXCERPT_CHARS`, quoted."""
    text = line.strip()
    if len(text) > _EXCERPT_CHARS:
        text = text[:_EXCERPT_CHARS] + "..."
    return repr(text)


def _checkout_project() -> Optional[Path]:
    """``commonroad_metrics/`` of the repository this package was installed
    from in place (``uv sync`` installs the workspace editable), if any."""
    # src/autoware_carla_scenario/commonroad/worker_start.py -> the repository root.
    root = Path(__file__).resolve().parents[4]
    project = root / "commonroad_metrics"
    return project if (project / "pyproject.toml").is_file() else None


def worker_command() -> list[str]:
    """The command that starts the worker (the module's docstring says how it
    is chosen).

    Raises:
        CommonRoadWorkerError: No way to start it was found.
    """
    configured = os.environ.get(WORKER_ENV, "").strip()
    if configured:
        return shlex.split(configured)
    script = shutil.which(WORKER_SCRIPT)
    if script:
        found: str = script
        return [found]
    project = _checkout_project()
    uv = shutil.which("uv")
    if project is not None and uv:
        runner: str = uv
        return [runner, "run", "--quiet", "--project", str(project), WORKER_SCRIPT]
    raise CommonRoadWorkerError(
        f"the CommonRoad metrics need their worker ({WORKER_SCRIPT}): install the "
        f"commonroad_metrics project (Python 3.10 or 3.11) and put it on the PATH, "
        f"or name the command in ${WORKER_ENV}"
    )


def worker_environment() -> dict[str, str]:
    """The environment the worker starts in: this process's, without the
    variables (:data:`~autoware_carla_scenario.uv_env.UV_PROJECT_ENV_VARS`)
    that would have a ``uv`` in its command -- the checkout's ``uv run
    --project``, or one a configured command runs -- act on the framework's
    environment instead of ``commonroad_metrics``'s own, nor the caller's
    Python request (:data:`~autoware_carla_scenario.uv_env.UV_PYTHON_REQUEST_VARS`,
    ``UV_PYTHON``), which would have that ``uv`` refuse
    ``commonroad_metrics`` (Python 3.10 and 3.11 only) when it names the
    framework's 3.12 or later, even with the project's ``.venv`` on 3.10
    (#3920): the project's ``requires-python`` picks its interpreter.  The
    worker never runs in the framework's environment nor on its Python, so
    they are dropped whatever the command."""
    environment = uv_child_environment()
    for name in UV_PYTHON_REQUEST_VARS:
        environment.pop(name, None)
    return environment


#: The error the worker gives a measure it does not know.
_UNKNOWN_MEASURE = "unknown measure"


def unknown_measures_problem(
    command_text: str, keys: list[str], known: list[str]
) -> Optional[str]:
    """Why the worker started by *command_text* cannot evaluate *keys*,
    knowing only *known* (its ``init`` answer): an older worker than the
    framework, found on the ``PATH``, would read nothing in every frame;
    ``None`` when it knows each."""
    unknown = [key for key in keys if key not in known]
    if not unknown:
        return None
    return (
        f"the CommonRoad worker {command_text} does not know the metrics "
        f"{', '.join(unknown)} (it knows {', '.join(known) or 'none'}): "
        "update the commonroad_metrics project it runs, or name another "
        f"command in ${WORKER_ENV}"
    )


def answer_problem(
    command_text: str,
    keys: list[str],
    got: dict[str, Optional[float]],
    errors: dict[str, str],
) -> Optional[str]:
    """Why the answer of the worker started by *command_text* to a frame
    asked *keys* is out of protocol: it leaves one out (neither a value in
    *got* nor an error in *errors*) or calls it unknown; ``None`` when it
    is not."""
    missing = [key for key in keys if key not in got and key not in errors]
    unknown = [key for key in keys if errors.get(key) == _UNKNOWN_MEASURE]
    if not missing and not unknown:
        return None
    parts: list[str] = []
    if missing:
        parts.append(f"no value nor error for {', '.join(missing)}")
    if unknown:
        parts.append(f"{', '.join(unknown)} unknown")
    return (
        f"the CommonRoad worker {command_text} answered 'evaluate' out "
        "of protocol: " + "; ".join(parts)
    )
