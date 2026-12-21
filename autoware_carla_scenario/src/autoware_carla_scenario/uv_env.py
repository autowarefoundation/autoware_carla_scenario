"""The environment a ``uv`` command on another project runs in.

uv reads variables that say *which* project and *which* environment it acts
on, and how it may treat the lock.  Set for this process -- ``uv run``
exports ``VIRTUAL_ENV``, and Docker images and CI jobs commonly set
``UV_PROJECT_ENVIRONMENT`` -- they describe the framework's own environment.
A ``uv`` started on a different project (a scenario package being exported,
the CommonRoad worker's ``commonroad_metrics``) would follow them all the
same: ``uv sync --locked`` in an export synced the caller's environment to
the package's lock and uninstalled everything else in it (#3351).  Every
``uv`` the package starts on another project takes
:func:`uv_child_environment`.

``UV_PYTHON`` (:data:`UV_PYTHON_REQUEST_VARS`) is kept there: an export's
package is built for, and tested on, the Python the user asks for.  The
CommonRoad worker's ``commonroad_metrics`` is not: it is a project of its own
on Python 3.10 and 3.11 only, so
:func:`~autoware_carla_scenario.commonroad.worker_start.worker_environment`
drops it too, or a ``UV_PYTHON=3.12`` set for the framework would have
``uv run --project`` refuse the worker's project (#3920).

Free of imports of the package, as :mod:`~autoware_carla_scenario.git_env`
is, so that any module can use it
(:mod:`~autoware_carla_scenario.authoring.uv_tool`,
:mod:`~autoware_carla_scenario.commonroad.worker`).
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

__all__ = ["UV_PROJECT_ENV_VARS", "UV_PYTHON_REQUEST_VARS", "uv_child_environment"]

#: Variables that redirect uv to another project or environment, change what
#: it does with the lock, strip groups from the project's sync, or load the
#: caller's ``.env``, and so must not reach a ``uv`` started on a different
#: project.  (Names checked against uv 0.11's ``uv sync --help`` and
#: ``uv run --help``.)  Everything else -- the index URLs and credentials, the
#: cache, offline mode, the Python uv may use or download, TLS, proxies, the
#: user's uv config file -- is the user's choice for every project and is kept
#: (but see :data:`UV_PYTHON_REQUEST_VARS`).
UV_PROJECT_ENV_VARS = frozenset(
    {
        # The active virtual environment: `uv pip` installs into it, and
        # `uv run`/`uv sync` warn about it or, with `--active`, use it instead
        # of the project's own `.venv` (`--active` has no variable).
        "VIRTUAL_ENV",
        # Where the project's environment lives: uv syncs *that* directory
        # (here, the caller's environment) to the child project's lock and
        # uninstalls everything the lock does not name (#3351).
        "UV_PROJECT_ENVIRONMENT",
        # `--project`: the caller's project, not the one the child is run in.
        "UV_PROJECT",
        # `--directory`: uv changes into the caller's directory before it
        # looks for a project at all.
        "UV_WORKING_DIR",
        # `--no-project`: `uv run` ignores the child's project and runs in
        # whatever environment it finds.
        "UV_NO_PROJECT",
        # `--isolated`: `uv run` runs in a throwaway environment instead of
        # the child project's synced one.
        "UV_ISOLATED",
        # `--no-sync`: `uv run` skips the sync, so it runs against an
        # environment the lock was never applied to (an export's tests).
        "UV_NO_SYNC",
        # `--frozen`: uses the lock without checking it against
        # `pyproject.toml`, so an export's `uv sync --locked` would vouch for
        # a lock it never checked.
        "UV_FROZEN",
        # `--locked`: turns an export's `uv lock` into a check that fails
        # because there is no lock yet.
        "UV_LOCKED",
        # `--no-sources`: locks without `[tool.uv.sources]`, so the lock an
        # export writes resolves differently from the package it ships with.
        "UV_NO_SOURCES",
        "UV_NO_SOURCES_PACKAGE",
        # `--no-dev`: the sync leaves out the `dev` group, where an exported
        # package keeps pytest, so its `uv run --locked pytest` fails.
        "UV_NO_DEV",
        # `--no-default-groups`: likewise leaves out the default groups (`dev`).
        "UV_NO_DEFAULT_GROUPS",
        # `--no-group`: likewise leaves out the groups the caller named.
        "UV_NO_GROUP",
        # `--env-file`: `uv run` loads the caller's `.env` into the child.
        "UV_ENV_FILE",
    }
)

#: The caller's request for one Python version (``--python``), which
#: :func:`uv_child_environment` keeps -- an export builds and tests its package
#: on the Python the user asked for -- but which a project with a Python range
#: of its own must not get: ``uv run --project`` on it fails when the request
#: falls outside its ``requires-python``, even when the project's ``.venv``
#: already exists on a Python inside it (#3920).  The variables that say only
#: *how* uv finds or fetches an interpreter (``UV_PYTHON_PREFERENCE``,
#: ``UV_PYTHON_DOWNLOADS``, ``UV_PYTHON_INSTALL_DIR``, ...) pick no version, so
#: they stay the user's choice for every project.
UV_PYTHON_REQUEST_VARS = frozenset({"UV_PYTHON"})


def uv_child_environment(
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """*environ* (this process's environment by default) without
    :data:`UV_PROJECT_ENV_VARS`."""
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items() if k not in UV_PROJECT_ENV_VARS}
