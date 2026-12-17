"""The in-process simulator behind ``server.backend=in_process`` (#3570).

Under Pyodide there are no processes to launch and no sockets to serve on:
the simulator (mini-carla, built into typesafe_carla's Pyodide build) runs
in the interpreter itself, and ``carla.Client`` reaches it on the usual
connection path.  The framework only tells it which map to serve and when
it is done; a package provides it through the entry point group
:data:`ENTRY_POINT_GROUP`, naming either an object that is an
:class:`InProcessSimulator` or a zero-argument factory returning one.
"""

from __future__ import annotations

import importlib.metadata
from typing import Protocol, runtime_checkable

__all__ = [
    "ENTRY_POINT_GROUP",
    "InProcessSimulator",
    "InProcessSimulatorError",
    "load_in_process_simulator",
]

#: The entry point group an in-process simulator is registered in.
ENTRY_POINT_GROUP = "autoware_carla_scenario.in_process_simulator"


@runtime_checkable
class InProcessSimulator(Protocol):
    """A simulator running in this interpreter, which ``carla.Client``
    reaches on its usual connection path."""

    def serve_map(self, name: str, xodr_path: str) -> None:
        """Load (or replace) the map *name* from the OpenDRIVE file
        *xodr_path*, a path on the interpreter's file system (Pyodide's
        virtual one): ``load_world(name)`` loads it."""
        ...

    def close(self) -> None:
        """Stop serving; calling it again does nothing."""
        ...


class InProcessSimulatorError(RuntimeError):
    """No in-process simulator, or more than one, is registered, or the one
    registered is not one."""


def _entry_points() -> list[importlib.metadata.EntryPoint]:
    """The entry points of :data:`ENTRY_POINT_GROUP`, one per name."""
    seen: dict[str, importlib.metadata.EntryPoint] = {}
    for entry in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
        # A distribution found twice on the path lists its entry points twice.
        seen.setdefault(f"{entry.name}={entry.value}", entry)
    return list(seen.values())


def load_in_process_simulator() -> InProcessSimulator:
    """The in-process simulator registered in :data:`ENTRY_POINT_GROUP`.

    The entry point names an :class:`InProcessSimulator` or a zero-argument
    callable (a class, a factory) returning one; a callable that is already
    a simulator (it has ``serve_map``) is taken as it is.

    typesafe_carla (1.0 and later) registers its own in every build, but
    only its Pyodide build has one to make: natively its constructor
    raises, which is reported as :class:`InProcessSimulatorError` too.

    Raises:
        InProcessSimulatorError: None is registered, more than one is, the
            one registered cannot be made here, or what is registered is
            not an :class:`InProcessSimulator`.
    """
    entries = _entry_points()
    if not entries:
        raise InProcessSimulatorError(
            "server.backend=in_process needs an in-process simulator, and none "
            f"is registered in the entry point group {ENTRY_POINT_GROUP!r}: it "
            "needs a typesafe_carla build with the in-process simulator "
            "(typesafe_carla's Pyodide build). Elsewhere, run "
            "server.backend=mini_carla or carla."
        )
    if len(entries) > 1:
        listed = ", ".join(f"{e.name} = {e.value}" for e in entries)
        raise InProcessSimulatorError(
            f"server.backend=in_process found {len(entries)} in-process "
            f"simulators in the entry point group {ENTRY_POINT_GROUP!r} "
            f"({listed}); install only one."
        )
    entry = entries[0]
    loaded = entry.load()
    simulator = loaded
    if callable(loaded) and (
        isinstance(loaded, type) or not hasattr(loaded, "serve_map")
    ):
        try:
            simulator = loaded()
        except Exception as exc:
            raise InProcessSimulatorError(
                f"the in-process simulator {entry.name} = {entry.value} "
                f"({ENTRY_POINT_GROUP!r}) cannot be made here: {exc}. It needs "
                "typesafe_carla's Pyodide build; elsewhere, run "
                "server.backend=mini_carla or carla."
            ) from exc
    if not isinstance(simulator, InProcessSimulator):
        raise InProcessSimulatorError(
            f"the in-process simulator {entry.name} = {entry.value} "
            f"({ENTRY_POINT_GROUP!r}) gave {type(simulator).__name__}, which "
            "has no serve_map(name, xodr_path) and close()"
        )
    return simulator
