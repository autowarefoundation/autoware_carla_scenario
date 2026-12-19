# SPDX-License-Identifier: Apache-2.0
"""An ego policy that drives by maximising the robustness of an STL specification.

The behaviour this package implements is not spread across the planner -- it is
written down, as temporal logic, in :mod:`stl_driver.rules` (in the language
of :mod:`stl_driver.stl`).  Everything else exists to serve that
specification: the Rust core, ``stl_driver._core``, rolls plans out into the
signal the formulas read and searches for the plan that satisfies them best,
and :mod:`stl_driver.policy` wires the result into ``carla_driver_interface``.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    # The distribution's version (pyproject.toml), released with the framework.
    __version__ = version("stl-driver")
except PackageNotFoundError:  # pragma: no cover - run from a source tree
    __version__ = "0+unknown"

__all__ = ["EgoPolicy", "STLDriverConfig", "__version__"]


def __getattr__(name: str) -> object:
    # Imported lazily so that `import stl_driver` stays cheap: pulling in the
    # policy drags in the gRPC stack, which the CLI's --help has no use for.
    if name in ("EgoPolicy", "STLDriverConfig"):
        from stl_driver.config import STLDriverConfig
        from stl_driver.policy import EgoPolicy

        return {"EgoPolicy": EgoPolicy, "STLDriverConfig": STLDriverConfig}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
