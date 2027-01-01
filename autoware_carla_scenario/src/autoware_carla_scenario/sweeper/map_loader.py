"""Lightweight Lanelet2 map loader for pre-simulation use.

The sweeper runs *before* CARLA is started, so we cannot rely on
:class:`~autoware_carla_scenario.coordinate.map_manager.MapManager`
(which needs a CARLA world for z-offset computation).  This module
provides a minimal loader that needs the Lanelet2 ``.osm`` and, at most, an
OpenDRIVE ``.xodr`` to read the map's origin out of.

The OpenDRIVE is optional, because a scenario is written against Lanelet2:
lanelets are what a spawn, a goal and a constraint search all name, and reading
them needs a projection and an origin rather than a road network.  An Autoware
map states both beside itself -- ``map_projector_info.yaml`` -- and a map
recorded on a CARLA town is anchored at (0, 0), which is what its town's own
``geoReference`` says as well.  So the OpenDRIVE is asked for when it is there
and inferred from when it is not; a *run* still needs one, and gets it from
CARLA (see :mod:`autoware_carla_scenario.maps.opendrive`).

It is lighter, not different: the projection comes from the same
:mod:`~autoware_carla_scenario.coordinate.projection` module ``MapManager``
uses.  These two loaders decide one thing between them -- the sweeper picks the
lanelet a vehicle spawns on, the run poses the vehicle on it -- so reading the
same map two ways would place a vehicle somewhere the sweep never looked.  On a
CARLA town, whose geoReference sits on the lon 0 UTM zone boundary, that gap is
tens of kilometres.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Optional

import lanelet2.core
import lanelet2.io

from ..coordinate.map_cache import loaded_maps, map_key
from ..coordinate.projection import load_lanelet2, map_origin, missing_map_file

if TYPE_CHECKING:
    from ..maps import MapPaths

logger = logging.getLogger(__name__)


def load_lanelet2_map(
    lanelet2_path: str | Path,
    xodr_path: str | Path | None = None,
    projector_type: str | None = None,
    *,
    cached: bool = False,
    pack_sha256: str | None = None,
) -> lanelet2.core.LaneletMap:
    """Load a Lanelet2 map, anchored at the origin its map states.

    This is a lightweight alternative to :meth:`MapManager.initialize` that
    does *not* require a CARLA connection or RoadNetwork loading.

    Args:
        lanelet2_path: Path to the Lanelet2 ``.osm`` file.
        xodr_path: Path to the OpenDRIVE ``.xodr`` file, read only for its
            ``geoReference``.  Optional: see
            :func:`~autoware_carla_scenario.coordinate.projection.map_origin`
            for what is used instead, and the module docstring for why a
            scenario can be written without one.
        projector_type: Which projection to read the map with.  Leave it unset
            to take it from the map's own ``map_projector_info.yaml``, exactly
            as ``MapManager`` does.
        cached: Share the map with whatever else in this process reads the
            same files (:mod:`~autoware_carla_scenario.coordinate.map_cache`),
            and with it its routing graph.  A shared map must not be changed.
            Off, the map is read anew and is the caller's own.
        pack_sha256: The content pack the files came from, part of what tells
            one shared map from another.

    Returns:
        A ``lanelet2.core.LaneletMap`` instance.

    Raises:
        FileNotFoundError: If a named file does not exist.
        ValueError: If a given XODR file lacks a valid ``geoReference``, or
            its map_projector_info.yaml names an invalid ``map_origin``
            (#3311).
    """
    osm_path = Path(lanelet2_path)
    xodr: Optional[Path] = None
    if xodr_path is not None:
        xodr = Path(xodr_path)

    if not osm_path.exists():
        raise FileNotFoundError(missing_map_file("Lanelet2", osm_path, "lanelet2_path"))
    if xodr is not None and not xodr.exists():
        raise FileNotFoundError(missing_map_file("OpenDRIVE", xodr, "xodr_path"))

    if not cached:
        return _read_map(osm_path, xodr, projector_type)
    return loaded_maps.get(
        map_key(osm_path, xodr, projector_type, pack_sha256),
        lambda: _read_map(osm_path, xodr, projector_type),
    )


def _read_map(
    osm_path: Path, xodr: Optional[Path], projector_type: Optional[str]
) -> lanelet2.core.LaneletMap:
    """Parse the map of these files (:func:`load_lanelet2_map`)."""
    (lat, lon, alt), anchored_by = map_origin(osm_path, xodr)
    logger.info(
        "Anchoring %s at (%s, %s, %s) from %s",
        osm_path.name,
        lat,
        lon,
        alt,
        anchored_by,
    )

    # With the altitude, as MapManager and Autoware anchor it: a
    # LocalCartesian map's z is measured from it.
    origin = lanelet2.io.Origin(lat, lon, alt)
    lanelet_map, _projector, projector_name = load_lanelet2(
        osm_path, origin, projector_type
    )

    logger.info(
        "Loaded Lanelet2 map from %s with the %s projection (%d lanelets)",
        osm_path,
        projector_name,
        len(list(lanelet_map.laneletLayer)),
    )
    return lanelet_map


def load_map(paths: "MapPaths") -> lanelet2.core.LaneletMap:
    """Load the Lanelet2 map a resolved ``map`` config names.

    The one way this framework turns a resolved map config into a parsed map.
    The sweeper, the sweep resolver and the editor's preview all load a map for
    the same purpose -- deciding which lanelet a scenario means -- so they ask
    the same way, with the same three inputs.  (The editor's preview asks only
    for a map that names a Lanelet2 file: it does not preview an OpenDRIVE-only
    one.)

    A map with only an OpenDRIVE file (``map.xodr_path`` set,
    ``map.lanelet2_path`` null) is read as a run reads it: as the Lanelet2 map
    roadgen converts it to, from the same cache
    (:func:`~autoware_carla_scenario.maps.derived_lanelet2.lanelet2_side`), so
    a sweep picks its lanelets on the map the run places vehicles on (#3531).

    The map is shared by every scenario of this process that names the same
    one, so it is read once (:mod:`~autoware_carla_scenario.coordinate.map_cache`):
    it must not be changed.

    Raises:
        FileNotFoundError: If *paths* names no Lanelet2 map -- nor an
            OpenDRIVE file roadgen can convert to one, roadgen not installed
            -- or it is missing.
    """
    from ..maps.derived_lanelet2 import lanelet2_side  # noqa: PLC0415

    no_map = (
        "This scenario names no Lanelet2 map. Set map.source, or "
        "map.lanelet2_path, in the config."
    )
    try:
        lanelet2_path, projector_type = lanelet2_side(
            paths.lanelet2_path, paths.xodr_path, paths.projector_type
        )
    except ImportError as error:  # only an OpenDRIVE file, and no roadgen
        # As a FileNotFoundError, the error a map naming no Lanelet2 file has
        # always raised: every caller already reports it (load_sweep_map as an
        # invalid sweep), so it still refuses the map, now saying why.
        raise FileNotFoundError(f"{no_map} ({error})") from error
    if lanelet2_path is None:
        raise FileNotFoundError(no_map)
    return load_lanelet2_map(
        lanelet2_path,
        paths.xodr_path,
        projector_type,
        cached=True,
        pack_sha256=paths.pack_sha256,
    )
