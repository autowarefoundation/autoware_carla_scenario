"""Dependencies that are not installed everywhere (#3570).

A few dependencies have no build for every platform the framework runs on --
Pyodide (``sys_platform == 'emscripten'``) has no grpcio, OpenCV, Z3, ty or
mypy wheel the package can depend on, so ``pyproject.toml`` marks them out
there.  Nothing imports them when the package is imported: the code that
needs one imports it on first use, and a missing one is a
:class:`MissingPlatformDependency` naming what needed it, not a bare
``ModuleNotFoundError`` from deep in the import graph.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType

__all__ = ["MissingPlatformDependency", "import_dependency", "missing_dependency"]


class MissingPlatformDependency(ImportError):
    """A feature needs a distribution that is not installed."""


def missing_dependency(
    distribution: str, feature: str, module: str | None = None
) -> MissingPlatformDependency:
    """The error for *feature*, which needs *distribution*, not being installed.

    Raise it ``from`` the ``ImportError`` that told.
    """
    where = (
        f" (there is no build of it for {sys.platform})"
        if sys.platform == "emscripten"
        else ""
    )
    return MissingPlatformDependency(
        f"{feature} needs {distribution}, which is not installed{where}",
        name=module,
    )


def import_dependency(module: str, distribution: str, feature: str) -> ModuleType:
    """Import *module* of *distribution*, which *feature* needs.

    Raises:
        MissingPlatformDependency: It is not installed.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        if exc.name is not None and exc.name.split(".")[0] != module.split(".")[0]:
            raise  # the module is there, but something it imports is broken
        raise missing_dependency(distribution, feature, module) from exc
