"""The Lanelet2 maps a process has read, each read once and shared.

Parsing a city map and building its routing graph takes seconds, and a
``scenario --multirun`` expands its documents one after another, most of them
on the same map.  So the map a resolved ``map`` config names
(:func:`~autoware_carla_scenario.sweeper.map_loader.load_map`) is kept here,
with what is derived from it -- its routing graphs
(:func:`~.map_manager.build_routing_graph`) and its route features
(:func:`~autoware_carla_scenario.route.geometry.map_features`) -- for the next
document on that map.

* One entry per map, keyed by what decides the parsed result
  (:func:`map_key`), so an edited file or another projection is another entry.
* At most :func:`map_cache_size` maps
  (``AUTOWARE_CARLA_SCENARIO_LOADED_MAPS``), the least recently used let go
  first, and with it all that was derived from it.
* A map held here is shared, so it is read-only.  Code that moves a map's
  points reads its own copy
  (:func:`~autoware_carla_scenario.sweeper.map_loader.load_lanelet2_map`
  without ``cached``).
* A load that fails is not kept: the next one asking tries again.
"""

from __future__ import annotations

import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Hashable, Optional, TypeVar

from .projection import PROJECTOR_INFO_FILENAME

if TYPE_CHECKING:
    import lanelet2.core

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_LOADED_MAPS",
    "LOADED_MAPS_ENV",
    "MapCache",
    "derived_from_map",
    "loaded_maps",
    "map_cache_size",
    "map_key",
]

_T = TypeVar("_T")

#: How many maps a process keeps loaded; ``0`` keeps none.
LOADED_MAPS_ENV = "AUTOWARE_CARLA_SCENARIO_LOADED_MAPS"

#: :data:`LOADED_MAPS_ENV` when it is unset.  Small: a city map with its
#: routing graph is of the order of a gigabyte.
DEFAULT_LOADED_MAPS = 2


def map_cache_size() -> int:
    """How many maps are kept (:data:`LOADED_MAPS_ENV`).

    Raises:
        ValueError: Naming the variable, when it is not a whole number >= 0.
    """
    text = os.environ.get(LOADED_MAPS_ENV, "").strip()
    if not text:
        return DEFAULT_LOADED_MAPS
    try:
        size = int(text)
    except ValueError:
        size = -1
    if size < 0:
        raise ValueError(f"{LOADED_MAPS_ENV} must be a whole number >= 0, got {text!r}")
    return size


def _file_identity(path: Path) -> tuple[str, int, int]:
    """*path*'s real path, modification time and size."""
    real = path.resolve()
    stat = real.stat()
    return str(real), stat.st_mtime_ns, stat.st_size


def map_key(
    lanelet2_path: Path,
    xodr_path: Optional[Path],
    projector_type: Optional[str],
    pack_sha256: Optional[str] = None,
) -> Hashable:
    """What decides the map read from these files: each file's identity, the
    ``map_projector_info.yaml`` beside the Lanelet2 file included (it names
    the projection and the origin), the projection asked for and the content
    pack the files came from.

    Raises:
        OSError: If a named file is missing.
    """
    descriptor = Path(lanelet2_path).parent / PROJECTOR_INFO_FILENAME
    try:
        described: Optional[tuple[str, int, int]] = _file_identity(descriptor)
    except (OSError, RuntimeError):  # none, or a link going round in a circle
        described = None
    return (
        _file_identity(Path(lanelet2_path)),
        None if xodr_path is None else _file_identity(Path(xodr_path)),
        described,
        projector_type,
        pack_sha256,
    )


class _Entry:
    """A map and what was derived from it, by name."""

    def __init__(self, lanelet_map: lanelet2.core.LaneletMap) -> None:
        self.map = lanelet_map
        self.derived: dict[Hashable, Any] = {}


class MapCache:
    """Maps by key, the most recently used last; see the module docstring.

    One lock is held while a map is read or something is derived from it, so
    threads asking for the same one wait for a single read.  Those asking for
    different maps wait for each other too, which costs little: Lanelet2
    holds the GIL while it works.
    """

    def __init__(self) -> None:
        self._entries: OrderedDict[Hashable, _Entry] = OrderedDict()
        self._lock = threading.RLock()
        if hasattr(os, "register_at_fork"):
            # The lanelet sweeper forks a process per case: a lock another
            # thread held at that moment would never be released in it.
            os.register_at_fork(after_in_child=self._renew_lock)

    def _renew_lock(self) -> None:
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._entries)

    def get(
        self, key: Hashable, load: Callable[[], lanelet2.core.LaneletMap]
    ) -> lanelet2.core.LaneletMap:
        """The map of *key*, read with *load* when it is not held.

        The least recently used map is let go before another is read, not
        after, so that no more than :func:`map_cache_size` are ever held.
        """
        size = map_cache_size()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                logger.debug("Reusing the Lanelet2 map already loaded: %s", key)
                return entry.map
            while self._entries and len(self._entries) >= size:
                self._entries.popitem(last=False)
            lanelet_map = load()
            if size:
                self._entries[key] = _Entry(lanelet_map)
            return lanelet_map

    def derived(
        self,
        lanelet_map: lanelet2.core.LaneletMap,
        name: Hashable,
        build: Callable[[], _T],
    ) -> Optional[_T]:
        """What *build* makes of *lanelet_map*, made once under *name* and let
        go with the map; ``None``, *build* not called, for a map not held."""
        with self._lock:
            for entry in self._entries.values():
                if entry.map is lanelet_map:
                    if name not in entry.derived:
                        entry.derived[name] = build()
                    made: _T = entry.derived[name]
                    return made
        return None

    def clear(self) -> None:
        """Let every map go."""
        with self._lock:
            self._entries.clear()


#: The process's maps.
loaded_maps = MapCache()


def derived_from_map(
    lanelet_map: lanelet2.core.LaneletMap, name: Hashable, build: Callable[[], _T]
) -> _T:
    """What *build* makes of *lanelet_map*: kept with the map under *name*
    when :data:`loaded_maps` holds it, else made anew each time."""
    held = loaded_maps.derived(lanelet_map, name, build)
    return build() if held is None else held
