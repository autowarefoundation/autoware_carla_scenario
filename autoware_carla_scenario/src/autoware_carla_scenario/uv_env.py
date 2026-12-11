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

Free of imports of the package, as :mod:`~autoware_carla_scenario.git_env`
is, so that any module can use it
(:mod:`~autoware_carla_scenario.authoring.uv_tool`,
:mod:`~autoware_carla_scenario.commonroad.worker`).
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

__all__ = ["UV_PROJECT_ENV_VARS", "uv_child_environment"]

#: Variables that redirect uv to another project or environment, or change
#: what it does with the lock, and so must not reach a ``uv`` started on a
#: different project.  Everything else -- the index URLs and credentials, the
#: cache, offline mode, the Python uv may use or download, TLS, proxies, the
#: user's uv config file -- is the user's choice for every project and is kept.
UV_PROJECT_ENV_VARS = frozenset(
    {
        # The active virtual environment: `uv pip` installs into it, and
        # `uv run`/`uv sync` warn about it or, with `--active`, use it instead
        # of the project's own `.venv`.
        "VIRTUAL_ENV",
        # Where the project's environment lives: uv syncs *that* directory
        # (here, the caller's environment) to the child project's lock and
        # uninstalls everything the lock does not name (#3351).
        "UV_PROJECT_ENVIRONMENT",
        # `--active`: prefer the active environment over the project's own.
        "UV_ACTIVE",
        # `--project`: the caller's project, not the one the child is run in.
        "UV_PROJECT",
        # `--directory`: uv changes into the caller's directory before it
        # looks for a project at all.
        "UV_WORKING_DIR",
        # `--no-project`: `uv run` ignores the child's project and runs in
        # whatever environment it finds.
        "UV_NO_PROJECT",
        # `--isolated`: likewise ignores the project (or the environment).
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
    }
)


def uv_child_environment(
    environ: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    """*environ* (this process's environment by default) without
    :data:`UV_PROJECT_ENV_VARS`."""
    source = os.environ if environ is None else environ
    return {k: v for k, v in source.items() if k not in UV_PROJECT_ENV_VARS}
