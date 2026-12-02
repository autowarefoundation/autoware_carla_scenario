"""The environment a git command runs in: none of a hook's repository.

git exports the variables that point it at a repository (``GIT_DIR``,
``GIT_INDEX_FILE``, ``GIT_WORK_TREE``, ...) to its hooks, so a scenario run
started from one would otherwise have every ``git -C <checkout>`` answer for
the hook's repository instead: the map cache's clone, fetch and checkout act
on it, and the environment file records its commit as an editable checkout's
(#2729).  Every git command the package runs takes :func:`git_environment`.

Free of imports of the package, so that any module can use it
(:mod:`~autoware_carla_scenario.maps.cache`,
:mod:`~autoware_carla_scenario.environment`,
:mod:`~autoware_carla_scenario.authoring.framework_pin`).
"""

from __future__ import annotations

import os

__all__ = ["GIT_REPO_ENV_VARS", "git_environment"]

#: Variables that point git at a repository (``git rev-parse --local-env-vars``).
GIT_REPO_ENV_VARS = frozenset(
    {
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_COMMON_DIR",
        "GIT_CONFIG",
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DIR",
        "GIT_GRAFT_FILE",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_INTERNAL_SUPER_PREFIX",
        "GIT_NO_REPLACE_OBJECTS",
        "GIT_OBJECT_DIRECTORY",
        "GIT_PREFIX",
        "GIT_REPLACE_REF_BASE",
        "GIT_SHALLOW_FILE",
        "GIT_WORK_TREE",
    }
)


def git_environment() -> dict[str, str]:
    """This process's environment without :data:`GIT_REPO_ENV_VARS`."""
    return {k: v for k, v in os.environ.items() if k not in GIT_REPO_ENV_VARS}
