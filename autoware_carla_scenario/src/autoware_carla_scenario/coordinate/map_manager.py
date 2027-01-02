"""Singleton MapManager for holding map data used by coordinate transforms.

Only one LaneletMap and one OpenDRIVE road network exist at any time.
Use MapManager.get_instance() to access the singleton.

Coordinate note
---------------
MGRSProjector returns *absolute* MGRS coordinates, while the OpenDRIVE reference
line stores coordinates *relative* to the geoReference origin (lat_0, lon_0).
The MGRS offset corrects for this:

    xodr_xy = mgrs_xy - mgrs_offset
    mgrs_xy = xodr_xy + mgrs_offset

where ``mgrs_offset = MGRSProjector.forward(lat_0, lon_0)``.  Whatever the
projection, it is the geoReference's (lat_0, lon_0) that is forwarded, through
the projector anchored where the map's descriptor says: the two origins are
warned about when they disagree (#2835).

That correction is a single translation, so it only holds while the whole map
projects into one continuous MGRS square.  A map whose geoReference sits on a
100 km grid line -- or on the lon 0 UTM zone boundary, as the CARLA towns do --
has half of its geometry land in the neighbouring square, tens of kilometres
away from the rest.

Which projection a map wants is not a guess: Autoware ships it next to the map,
in ``map_projector_info.yaml``, and :mod:`.projection` -- which every loader in
this package shares -- is what reads it.  A ``Local``
map -- the CARLA towns again -- is read at the ``local_x``/``local_y`` (and
``local_z``) the file stores (:data:`.projection.LOCAL_XY`), as Autoware's own
loader reads it; only a node without them, and the origin, go through
``UtmProjector`` at the map origin, which makes the offset above zero.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Optional

import lanelet2.core
import lanelet2.io

from ..file_identity import FileIdentity, file_identity

if TYPE_CHECKING:
    import lanelet2.projection
    import lanelet2.routing
    import typesafe_carla.carla as carla

    from ..maps.road_network import OpenDriveNetwork
    from ..route.geometry import MapFeatures

# ``_parse_geo_reference`` moved to `projection`, beside `map_origin`, which is
# the only thing that consults it now.  Re-exported because it is the
# geoReference parser this package has always offered under this name.
from .map_cache import loaded_maps, map_cache_size, map_key
from .projection import (
    LOCAL_XY,
    PROJECTOR_INFO_FILENAME,
    _parse_geo_reference,
    load_lanelet2,
    map_origin,
    missing_map_file,
    resolve_projector,
)

__all__ = ["MapManager", "_parse_geo_reference"]

logger = logging.getLogger(__name__)

#: How far (m) a spawn point's offset may be from the median of them all and
#: still be counted in the z offset (#1874).  A spawn point is matched to the
#: lanelet nearest it in plan, which where roads are stacked can be the deck
#: over it or the road under it, 4.5 m or more away: its offset is off by that
#: much, and on a map whose stacking is one-sided those would bias every
#: Lanelet2 <-> CARLA height.  Matches on the spawn point's own level agree to
#: well within this.
_Z_OFFSET_SAME_LEVEL_M = 2.0

#: How far apart (m), projected, the origin a map's ``map_projector_info.yaml``
#: states and its OpenDRIVE geoReference may be before they are warned about
#: (#2835), under a projection in :data:`_TANGENT_PROJECTORS`.  The Lanelet2
#: <-> CARLA offset is taken from the geoReference either way.
_ORIGIN_AGREEMENT_M = 0.5

#: The projections whose plane turns with their origin: anchored at the
#: descriptor's origin rather than the geoReference, the map is read in a plane
#: rotated (and scaled) against the one anchored there, which the offset -- a
#: translation -- cannot take up.  ``utm`` (LocalCartesianUTM) and ``mgrs`` read
#: every origin on one grid -- UTM's is only translated to its origin, MGRS
#: ignores it -- so the geoReference's offset is exact under them.
_TANGENT_PROJECTORS = ("local_cartesian", "transverse_mercator")


def _road_z(carla_world: carla.World, location: carla.Location) -> float:
    """The height of the road under *location*, or its own where there is none.

    The simulator's own surface under the road CARLA projects *location* onto
    (:func:`~..trajectory.resolve.road_height`), whatever height the location
    itself was put at: not the waypoint's, a road's reference line where the
    road is banked (LibCarla reads no OpenDRIVE superelevation, #4317).
    """
    from ..trajectory.resolve import road_height  # noqa: PLC0415

    try:
        surface = road_height(carla_world)(
            float(location.x), float(location.y), float(location.z)
        )
    except (AttributeError, RuntimeError, TypeError):
        surface = None
    return float(location.z) if surface is None else float(surface)


class MapManager:
    """Singleton that holds one LaneletMap and one OpenDRIVE road network.

    Usage::

        mm = MapManager.get_instance()
        mm.initialize(xodr_path=Path("map.xodr"), lanelet2_path=Path("map.osm"))

        # Access loaded maps
        lmap = mm.lanelet_map
        rnet = mm.road_network

        # MGRS ↔ XODR coordinate offset
        ox, oy = mm.mgrs_offset
    """

    _instance: ClassVar[Optional["MapManager"]] = None
    _lanelet_map: Optional[lanelet2.core.LaneletMap]
    _routing_graph: Optional[lanelet2.routing.RoutingGraph]
    _features: Optional[MapFeatures]
    _road_network: Optional[OpenDriveNetwork]
    _geo_origin: Optional[tuple[float, float, float]]
    _mgrs_offset: Optional[tuple[float, float]]
    _z_offset: Optional[float]
    _carla_map: Optional[carla.Map]
    _xodr_path: Optional[Path]
    _lanelet2_path: Optional[Path]

    def __new__(cls) -> "MapManager":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._lanelet_map = None
            cls._instance._routing_graph = None
            cls._instance._features = None
            cls._instance._road_network = None
            cls._instance._geo_origin = None
            cls._instance._mgrs_offset = None
            cls._instance._z_offset = None
            cls._instance._carla_map = None
            cls._instance._xodr_path = None
            cls._instance._lanelet2_path = None
        return cls._instance

    def __init__(self) -> None:
        """Nothing: ``__new__`` sets up the one instance, once."""

    @classmethod
    def get_instance(cls) -> "MapManager":
        """Return the singleton MapManager instance."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Reset the singleton (for testing only), and with it the map's
        :attr:`features`."""
        if cls._instance is not None:
            cls._instance._features = None
        cls._instance = None

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def initialize(
        self,
        xodr_path: Path,
        lanelet2_path: Path,
        carla_world: Optional[carla.World] = None,
        projector_type: Optional[str] = None,
    ) -> None:
        """Load both map files.

        Parameters
        ----------
        xodr_path:
            Path to the OpenDRIVE (.xodr) file.
        lanelet2_path:
            Path to the Lanelet2 map file (.osm or .xml).
        carla_world:
            Optional CARLA ``carla.World`` instance.  When provided, the
            vertical offset (z_offset) is the mean difference between the
            Lanelet2 elevation and the CARLA road's elevation at the map's
            spawn points, over those whose difference is within
            :data:`_Z_OFFSET_SAME_LEVEL_M` of the median (a spawn point
            matched to a lanelet on another level is left out, #1874;
            :meth:`_z_offset_from_spawn_points`).  When ``None``, a
            single-point fallback using the XODR reference line is used.
        projector_type:
            Which projection to read the Lanelet2 map with -- ``"mgrs"``,
            ``"utm"``, ``"local_xy"``, ``"local_cartesian"`` or
            ``"transverse_mercator"``.
            Leave it unset (the default) to take it from the map's own
            ``map_projector_info.yaml``, the file Autoware reads for the same
            purpose; ``mgrs`` is used when there is no such file.

        Raises
        ------
        RuntimeError
            If already initialized.
        FileNotFoundError
            If either map file does not exist.
        ValueError
            If the XODR file lacks a valid ``geoReference`` (except for the
            Lanelet2 map roadgen converted from it, #3533), or its
            map_projector_info.yaml names an invalid ``map_origin`` (#3311),
            or a road of the XODR file holds a geometry or elevation that is
            not finite or reaches beyond
            :data:`~..maps.opendrive_reader.ROAD_LENGTH_LIMIT_M`
            (:func:`~..maps.road_network.open_road_network`, #4093).
        """
        if self._lanelet_map is not None or self._road_network is not None:
            raise RuntimeError(
                "MapManager is already initialized. "
                "Call MapManager.reset() before re-initializing (testing only)."
            )

        if not xodr_path.exists():
            raise FileNotFoundError(
                missing_map_file("OpenDRIVE", xodr_path, "xodr_path")
            )
        if not lanelet2_path.exists():
            raise FileNotFoundError(
                missing_map_file("Lanelet2", lanelet2_path, "lanelet2_path")
            )

        # Where the map is anchored, decided the way the sweeper decides it:
        # the map's own descriptor first, the OpenDRIVE geoReference second.
        # Reading it one way here and another there is how a vehicle ends up
        # somewhere the sweep never looked.
        (lat, lon, alt), anchored_by = map_origin(lanelet2_path, xodr_path)
        self._geo_origin = (lat, lon, alt)
        logger.info(
            "Anchoring %s at (%s, %s, %s) from %s",
            lanelet2_path.name,
            lat,
            lon,
            alt,
            anchored_by,
        )

        # With the altitude, as Autoware's get_lanelet2_projector() builds it:
        # LocalCartesianProjector measures z from the origin's altitude (the
        # other projections ignore it), so dropping it shifts every z.
        origin = lanelet2.io.Origin(lat, lon, alt)
        # The map this process shares (:mod:`.map_cache`), read once a process
        # as the sweeper reads it -- with its routing graph and route features,
        # which a queue's runs would otherwise build again for each queue: a
        # multirun starts one a case.  Keyed as the sweeper keys it, so a run
        # and the expansion before it read one map.
        projector, resolved_type = resolve_projector(
            lanelet2_path, origin, projector_type
        )
        self._lanelet_map = loaded_maps.get(
            map_key(lanelet2_path, xodr_path, projector_type),
            lambda: load_lanelet2(lanelet2_path, origin, projector_type)[0],
        )
        projector_type = resolved_type
        # The features of a map read before (:attr:`features`) are not this one's.
        self._features = None
        logger.info(
            "Loaded %s with the %s projection", lanelet2_path.name, projector_type
        )

        # Compute MGRS offset: forward-project the geoReference origin.
        # MGRSProjector returns absolute MGRS coords, while XODR stores coords
        # relative to the geoReference origin, so we need this correction.
        # A Local map read from its local tags has its frame's origin there,
        # which is where UtmProjector puts it too: (0, 0).
        self._mgrs_offset, anchored_offset = _xodr_offset(
            projector,
            projector_type,
            (lat, lon, alt),
            anchored_by == PROJECTOR_INFO_FILENAME,
            xodr_path,
            lanelet2_path,
        )

        # Parse the OpenDRIVE road network; its roads are sampled on first use
        # (maps.road_network).
        self._road_network = shared_road_network(xodr_path)
        self._xodr_path = xodr_path
        self._lanelet2_path = lanelet2_path

        # Build carla.Map for waypoint-based road/lane lookups (optional).
        # First, so the z offset below reads its spawn points off this map
        # rather than building a second one.
        self._build_carla_map(carla_world)

        # Compute vertical offset: Lanelet2 z (MGRS absolute elevation) minus
        # XODR z (elevation relative to geoReference origin).  This is constant
        # across the map and lets us convert z between the two systems.
        # Read off every spawn point with a CARLA world, some 40 s on a large
        # map: remembered per map content (maps.z_offset_cache).
        held = self._carla_map
        if carla_world is None or held is None:
            self._z_offset = self._compute_z_offset(carla_world)
        else:
            from ..maps.z_offset_cache import cached_z_offset  # noqa: PLC0415

            self._z_offset = cached_z_offset(
                lanelet2_path,
                xodr_path,
                str(held.name),
                lambda: self._compute_z_offset(carla_world),
                projection=_z_offset_projection(
                    projector_type, (lat, lon, alt), self._mgrs_offset, anchored_offset
                ),
            )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def lanelet_map(self) -> lanelet2.core.LaneletMap:
        """The loaded lanelet2.LaneletMap instance."""
        if self._lanelet_map is None:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )
        return self._lanelet_map

    @property
    def routing_graph(self) -> lanelet2.routing.RoutingGraph:
        """A Lanelet2 routing graph of the loaded map, built on first use.

        What a condition addressed by lanelet walks to reach the lanelets
        before and after one; built once, since building it reads the whole map
        (some 40 s for the 6,460 lanelets of a city map).  How long it took is
        logged.  It is built on the calling thread: Lanelet2 holds the GIL
        while it builds, so a thread of its own would overlap nothing.
        """
        if self._routing_graph is None:
            import time

            import lanelet2.routing
            import lanelet2.traffic_rules

            started = time.monotonic()
            self._routing_graph = build_routing_graph(
                self.lanelet_map, lanelet2.traffic_rules.Participants.Vehicle
            )
            logger.info(
                "Built the Lanelet2 routing graph in %.1f s",
                time.monotonic() - started,
            )
        return self._routing_graph

    @property
    def features(self) -> MapFeatures:
        """The loaded map's :class:`~autoware_carla_scenario.route.geometry.MapFeatures`,
        made on first use and shared by whatever reads the loaded map -- the
        adversities' scene, the scenario's route frame, a construction zone,
        a turn indicator named by the traffic -- so its per-lanelet caches and
        its traffic side are read once a map (the map's shared features,
        :func:`~autoware_carla_scenario.route.geometry.map_features`).  Made again should the map be
        another (the routing graph is asked for only then); :meth:`reset`
        lets it go with the map.
        """
        lanelet_map = self.lanelet_map
        held = self._features
        if held is None or held.map is not lanelet_map:
            from ..route.geometry import map_features  # noqa: PLC0415

            held = map_features(lanelet_map, self.routing_graph)
            self._features = held
        return held

    @property
    def road_network(self) -> OpenDriveNetwork:
        """The loaded OpenDRIVE road network
        (:class:`~..maps.road_network.OpenDriveNetwork`), its roads' reference
        lines sampled on first use of its ``roads``.
        """
        if self._road_network is None:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )
        return self._road_network

    @property
    def geo_origin(self) -> tuple[float, float, float]:
        """The (lat, lon, alt) origin the map is anchored at: the Lanelet2
        map's ``map_projector_info.yaml`` origin where it gives one, else the
        XODR geoReference's (:func:`~.projection.map_origin`)."""
        if self._geo_origin is None:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )
        return self._geo_origin

    @property
    def xodr_path(self) -> Path:
        """The OpenDRIVE file the map was initialised with: what the files a
        road refers to beside it (OpenCRG surfaces) are relative to."""
        if self._xodr_path is None:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )
        return self._xodr_path

    @property
    def lanelet2_path(self) -> Path:
        """The Lanelet2 file the map was initialised with: what a driver
        policy that loads the map itself (Autoware's map loader, run in the
        scenario's process) reads, whichever run or batch case loaded it."""
        if self._lanelet2_path is None:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )
        return self._lanelet2_path

    @property
    def mgrs_offset(self) -> tuple[float, float]:
        """(offset_x, offset_y) to convert between MGRS and XODR coordinates.

        xodr_xy = mgrs_xy - mgrs_offset
        mgrs_xy = xodr_xy + mgrs_offset
        """
        if self._mgrs_offset is None:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )
        return self._mgrs_offset

    @property
    def carla_map(self) -> Optional[carla.Map]:
        """The ``carla.Map`` instance, or ``None`` if unavailable.

        Used by :func:`~.transform._carla_to_opendrive_via_waypoint` to look
        up the exact road/lane for a given world location.
        """
        return self._carla_map

    @property
    def z_offset(self) -> float:
        """Vertical offset: ``lanelet2_z - xodr_z``.

        Use this to convert between Lanelet2 absolute elevation and XODR/CARLA
        relative elevation::

            carla_z = lanelet2_z - z_offset
            lanelet2_z = carla_z + z_offset
        """
        if self._z_offset is None:
            raise RuntimeError(
                "MapManager is not initialized. Call initialize() first."
            )
        return self._z_offset

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_carla_map(self, carla_world: Optional[carla.World] = None) -> None:
        """Build and store a ``carla.Map`` for waypoint lookups.

        When *carla_world* is provided its map is used directly (matches the
        running simulation).  When no world is available (e.g. unit tests),
        ``_carla_map`` stays ``None`` and the brute-force fallback is used
        instead.

        Failures are silently caught so that the rest of MapManager
        initialisation is unaffected.
        """
        if carla_world is None:
            return

        try:
            self._carla_map = carla_world.get_map()
        except Exception:
            logger.debug(
                "Could not build carla.Map; waypoint-based lookup disabled",
                exc_info=True,
            )
            self._carla_map = None

    def _compute_z_offset(self, carla_world: Optional[carla.World] = None) -> float:
        """Compute ``lanelet2_z − carla_z``.

        When *carla_world* is provided, every CARLA spawn point is projected
        onto the nearest Lanelet2 centerline and the per-point offsets
        ``(lanelet2_z − carla_road_z)`` are averaged, those of a spawn point
        matched to a lanelet on another level left out
        (:meth:`_z_offset_from_spawn_points`).  This yields a more accurate
        result than single-point sampling because it smooths out local
        interpolation noise.

        When *carla_world* is ``None`` (e.g. in unit tests without a CARLA
        connection) the legacy single-point fallback is used.
        """
        if carla_world is not None:
            result = self._z_offset_from_spawn_points(carla_world)
            if result is not None:
                return result
        return self._z_offset_from_reference_line()

    # -- spawn-point based (preferred) ------------------------------------

    def _z_offset_from_spawn_points(self, carla_world: carla.World) -> Optional[float]:
        """Average ``lanelet2_z − carla_z`` over the CARLA spawn points.

        A spawn point is where a vehicle is dropped from, not the road under
        it: CARLA's own maps put them half a metre up, a map cooked from
        roadgen four metres.  The road's height there is what the Lanelet2
        centerline is compared with, so it is read off the road the point
        stands on.

        Each spawn point is matched to the lanelet nearest it in plan, which
        where roads are stacked may be on the level over or under it.  So the
        mean is taken over the offsets within :data:`_Z_OFFSET_SAME_LEVEL_M`
        of their median, which those matches do not move (#1874); the mean of
        them all let a map stacked on one side bias every height.

        Returns ``None`` when no usable spawn points are found so the caller
        can fall back to the reference-line method.
        """
        import lanelet2.core
        import lanelet2.geometry
        import numpy as np

        assert self._lanelet_map is not None
        assert self._mgrs_offset is not None

        # The map _build_carla_map() just built for this world, when it could:
        # CARLA builds a whole new one on every get_map().
        held = self._carla_map
        carla_map: carla.Map = held if held is not None else carla_world.get_map()
        spawn_points = carla_map.get_spawn_points()
        if not spawn_points:
            return None

        offset_x, offset_y = self._mgrs_offset
        offsets: list[float] = []

        for sp in spawn_points:
            # CARLA world → Lanelet2 MGRS (x, y)
            mgrs_x = sp.location.x + offset_x
            mgrs_y = -sp.location.y + offset_y

            query = lanelet2.core.BasicPoint2d(mgrs_x, mgrs_y)
            results = lanelet2.geometry.findNearest(
                self._lanelet_map.laneletLayer, query, 1
            )
            if not results:
                continue

            dist_to_lanelet = results[0][0]
            # Skip spawn points too far from any lanelet (off-road areas)
            if dist_to_lanelet > 10.0:
                continue

            lanelet = results[0][1]

            # Nearest centerline point → its z
            best_d2 = float("inf")
            ll2_z = 0.0
            for pt in lanelet.centerline:
                d2 = (pt.x - mgrs_x) ** 2 + (pt.y - mgrs_y) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    ll2_z = pt.z

            offsets.append(ll2_z - _road_z(carla_world, sp.location))

        if not offsets:
            return None

        # The lower median: an offset of the list itself, so at least that one
        # is within reach of it -- a mean of two levels' values could fall
        # between them, leaving none to average.
        ordered = sorted(offsets)
        median = ordered[(len(ordered) - 1) // 2]
        same_level = [
            offset
            for offset in offsets
            if abs(offset - median) <= _Z_OFFSET_SAME_LEVEL_M
        ]
        return float(np.mean(same_level))

    # -- single-point fallback (for tests without CARLA) ------------------

    def _z_offset_from_reference_line(self) -> float:
        """Compute ``lanelet2_z − xodr_z`` by sampling one reference point.

        Takes the first lanelet centerline point, finds the nearest XODR road
        reference-line point at the same (x, y), and returns the difference
        in their z coordinates.
        """
        import numpy as np

        assert self._lanelet_map is not None
        for lanelet in self._lanelet_map.laneletLayer:
            ref_pt = lanelet.centerline[0]
            break
        else:
            return 0.0

        ll2_z = ref_pt.z
        assert self._mgrs_offset is not None
        xodr_x = ref_pt.x - self._mgrs_offset[0]
        xodr_y = ref_pt.y - self._mgrs_offset[1]

        road_network = self.road_network

        best_z = 0.0
        best_dist = float("inf")
        query = np.array([xodr_x, xodr_y])

        for road in road_network.roads.values():
            line = road.reference_line
            dists = np.linalg.norm(line.xy - query, axis=1)
            min_idx = int(np.argmin(dists))
            dist = float(dists[min_idx])
            if dist < best_dist:
                best_dist = dist
                # The elevation at that vertex: interpolating it at the
                # vertex's own arc length gave the same (#2296).
                best_z = float(line.z[min_idx])

        return ll2_z - best_z


def _z_offset_projection(
    projector_type: str,
    anchor: tuple[float, float, float],
    offset: tuple[float, float],
    anchored_offset: tuple[float, float],
) -> str:
    """How the map was projected, for the z offset's cache key
    (:func:`~..maps.z_offset_cache.z_offset_key`).

    The projector and its origin; and the Lanelet2 <-> CARLA offset the spawn
    points are matched through, where it is not the anchor's own -- a
    descriptor origin off the geoReference (#2835), which the offset used to
    ignore.  So a map whose origins agree keeps the key it always had, and a
    value cached under the old offset is not read for one whose origins do not.
    """
    lat, lon, alt = anchor
    key = f"{projector_type} {lat!r} {lon!r} {alt!r}"
    if offset != anchored_offset:
        key += f" offset {offset[0]!r} {offset[1]!r}"
    return key


def _xodr_offset(
    projector: lanelet2.projection.Projector,
    projector_type: str,
    anchor: tuple[float, float, float],
    anchored_by_descriptor: bool,
    xodr_path: Path,
    lanelet2_path: Path,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Where the OpenDRIVE frame's origin lies in the Lanelet2 map's frame,
    and where *anchor* does: ``(offset, anchored offset)``.

    The OpenDRIVE frame's origin is its geoReference's, so that is what is
    forwarded through *projector* -- anchored at *anchor*, the origin the
    map's descriptor states where it states one (:func:`.projection.map_origin`).
    Forwarding *anchor* instead put every projection anchored at it (UTM,
    LocalCartesian, TransverseMercator) at an offset of (0, 0) whatever the
    geoReference said, so a descriptor origin 100 m off the geoReference moved
    the whole Lanelet2 map 100 m against CARLA (#2835).  Under ``utm`` and
    ``mgrs`` that offset is exact: every origin is read on one grid.  Under a
    projection whose plane turns with its origin (:data:`_TANGENT_PROJECTORS`)
    it is not -- a translation cannot take up the rotation between the plane
    anchored at *anchor* and the one anchored at the geoReference -- and the
    two are warned about when they part by more than
    :data:`_ORIGIN_AGREEMENT_M`.

    Where *anchor* is the geoReference's -- no descriptor origin, or one at
    the same latitude and longitude -- the offset is what it always was,
    bit for bit.  A ``local_xy`` map is read from its local tags, which no
    projector placed: its frame is taken as the OpenDRIVE's, as it always was.
    The geoReference's altitude is not used: only x and y are, and the
    anchor's altitude keeps LocalCartesian's plane the one the map is read in.
    """
    lat, lon, alt = anchor
    at_anchor = projector.forward(lanelet2.core.GPSPoint(lat, lon, alt))
    anchored = (float(at_anchor.x), float(at_anchor.y))
    if not anchored_by_descriptor or projector_type == LOCAL_XY:
        return anchored, anchored
    try:
        geo_lat, geo_lon, _geo_alt = _parse_geo_reference(
            xodr_path.read_text(encoding="utf-8")
        )
    except ValueError:
        logger.warning(
            "%s has no usable geoReference: its frame is taken to start at "
            "the origin %s states (%s, %s)",
            xodr_path.name,
            PROJECTOR_INFO_FILENAME,
            lat,
            lon,
        )
        return anchored, anchored
    at_geo = projector.forward(lanelet2.core.GPSPoint(geo_lat, geo_lon, alt))
    offset = (float(at_geo.x), float(at_geo.y))
    apart = math.hypot(offset[0] - anchored[0], offset[1] - anchored[1])
    if apart > _ORIGIN_AGREEMENT_M and projector_type in _TANGENT_PROJECTORS:
        logger.warning(
            "%s beside %s anchors the map at (%s, %s), but the geoReference "
            "of %s, where the OpenDRIVE frame starts, is (%s, %s): %.2f m "
            "apart through the %s projection.  The Lanelet2 map is placed "
            "against CARLA by the geoReference (an offset of (%.3f, %.3f) m), "
            "but it is read in the %s plane tangent at the descriptor's "
            "origin, which is turned against the one at the geoReference: a "
            "translation cannot take that up, so the two maps part more the "
            "farther a pose is from the origin.  Give both files the same "
            "origin.",
            PROJECTOR_INFO_FILENAME,
            lanelet2_path.name,
            lat,
            lon,
            xodr_path.name,
            geo_lat,
            geo_lon,
            apart,
            projector_type,
            offset[0],
            offset[1],
            projector_type,
        )
    elif apart > _ORIGIN_AGREEMENT_M:
        # One grid whatever the origin: the geoReference's offset is exact.
        logger.debug(
            "%s anchors %s %.2f m from the geoReference of %s; the %s grid "
            "does not turn with its origin, so the offset (%.3f, %.3f) m is "
            "exact",
            PROJECTOR_INFO_FILENAME,
            lanelet2_path.name,
            apart,
            xodr_path.name,
            projector_type,
            offset[0],
            offset[1],
        )
    return offset, anchored


#: The OpenDRIVE road networks this process has read
#: (:func:`shared_road_network`), by their file's identity, the most recently
#: used last.
_ROAD_NETWORKS: OrderedDict[FileIdentity, OpenDriveNetwork] = OrderedDict()
_ROAD_NETWORKS_LOCK = threading.Lock()


def shared_road_network(xodr_path: Path) -> OpenDriveNetwork:
    """The OpenDRIVE road network of *xodr_path*
    (:func:`~..maps.road_network.open_road_network`), read once a process
    while the file is the same one (:func:`~..file_identity.file_identity`),
    as the Lanelet2 maps are (:mod:`.map_cache`): parsing a city map's
    OpenDRIVE and sampling its roads takes seconds, and a multirun starts a
    queue -- and a :class:`MapManager` -- a case.

    Shared, so read-only; its roads sampled once, on first use.  At most
    :func:`~.map_cache.map_cache_size` are kept (``0`` keeps none), the
    least recently used let go first.  A read that fails is not kept.

    Raises:
        ValueError: As :func:`~..maps.road_network.open_road_network`.
        OSError: If there is no such file.
    """
    from ..maps.road_network import open_road_network  # noqa: PLC0415

    size = map_cache_size()
    key = file_identity(xodr_path)
    with _ROAD_NETWORKS_LOCK:
        held = _ROAD_NETWORKS.get(key)
        if held is not None:
            _ROAD_NETWORKS.move_to_end(key)
            logger.debug("Reusing the OpenDRIVE road network already read: %s", key)
            return held
        while _ROAD_NETWORKS and len(_ROAD_NETWORKS) >= size:
            _ROAD_NETWORKS.popitem(last=False)
        network = open_road_network(xodr_path)
        if size:
            _ROAD_NETWORKS[key] = network
        return network


def build_routing_graph(
    lanelet_map: lanelet2.core.LaneletMap, participant: str
) -> lanelet2.routing.RoutingGraph:
    """A routing graph of *lanelet_map* for *participant*
    (``lanelet2.traffic_rules.Participants``), by German traffic rules.

    Built once per participant for a map this process shares
    (:mod:`.map_cache`), and then shared as the map is; built anew for any
    other."""
    import lanelet2.routing
    import lanelet2.traffic_rules

    def build() -> lanelet2.routing.RoutingGraph:
        rules = lanelet2.traffic_rules.create(
            lanelet2.traffic_rules.Locations.Germany, participant
        )
        return lanelet2.routing.RoutingGraph(lanelet_map, rules)

    shared = loaded_maps.derived(
        lanelet_map, ("routing_graph", str(participant)), build
    )
    return build() if shared is None else shared


def create_routing_graph(
    lanelet_map: lanelet2.core.LaneletMap,
) -> lanelet2.routing.RoutingGraph:
    """Build a routing graph for *lanelet_map* using default traffic rules:
    German, for a vehicle (:func:`build_routing_graph`).

    Here, beside the map it is read off, so route search and the lanelet
    sweeper both reach it without one importing the other (#3776);
    :mod:`~..sweeper.constraints` re-exports it."""
    import lanelet2.traffic_rules

    return build_routing_graph(lanelet_map, lanelet2.traffic_rules.Participants.Vehicle)


def run_carla_map(world: carla.World) -> carla.Map:
    """The run's CARLA map: the one :class:`MapManager` holds, else the world's.

    Not a fresh ``world.get_map()`` where one is held: CARLA builds a new map,
    road graph and all (hundreds of MB on a large map), on every call, and one
    kept by something a finished run leaves behind (its scenario, kept by the
    queue) stays with it.
    """
    shared = MapManager.get_instance().carla_map
    if shared is not None:
        return shared
    return world.get_map()
