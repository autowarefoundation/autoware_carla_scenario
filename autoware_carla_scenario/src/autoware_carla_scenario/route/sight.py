"""Sight distances at junctions, against a content pack's point cloud map.

A CARLA content pack built for Autoware carries its map's Autoware map
directory -- the Lanelet2 map, ``map_projector_info.yaml`` and the point cloud
map -- and lists it in ``Content/Config/roadgen_asset.json`` (the map's
``autoware`` format): a ``map.pack`` run reads its Lanelet2 map from there
(docs/content_packs.md).  The point cloud is the map's static background --
buildings, walls, hedges, trees -- in the frame the Lanelet2 map is read in.
mini-carla reads it as the static background its ``sensor.other.obstacle``
does not see through, and this module reads it through the same model
(``mini_carla.occlusion``: occupied voxels, docs in mini-carla's README) to
measure how far a driver waiting at a junction sees down each road that
crosses it: what a route search's ``sight_left`` / ``sight_right`` /
``sight_opposite`` keys (``route.segments``, a junction segment;
docs/logical_scenarios.md) select on.  A blind corner is a short sight
distance.  A map that is not a content pack's Autoware map has no static
background, and a search asking for a sight distance on it is refused.

The measure, per side (:func:`junction_sight`): the driver's eye is
:data:`EYE_HEIGHT_M` above the ego's lane, :data:`VIEWPOINT_M` before the
junction (its entry, the first junction lanelet's start).  Each lane
approaching the junction from that side (:meth:`MapFeatures.junction_members`)
is walked back from where it enters the junction, :data:`SIGHT_STEP_M` at a
time, up to :data:`SIGHT_MAX_M`; an approaching car there is seen when the
straight line from the eye to one of its points (:data:`TARGET_SPAN_M` along
the lane, :data:`TARGET_HEIGHT_M` above it) crosses no occupied voxel.  The
lane's sight distance is how far back it is seen without a break; the side's,
the shortest of its lanes'.  A side no lane approaches from has none.
"""

from __future__ import annotations

import bisect
import importlib
import logging
import math
import weakref
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Protocol

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, LaneletMap

    from .geometry import MapFeatures

logger = logging.getLogger(__name__)

__all__ = [
    "EYE_HEIGHT_M",
    "Occlusion",
    "SIGHT_MAX_M",
    "SIGHT_SIDES",
    "SIGHT_STEP_M",
    "TARGET_HEIGHT_M",
    "TARGET_SPAN_M",
    "VIEWPOINT_M",
    "junction_sight",
    "lane_sight",
    "occlusion_for",
    "pack_occlusion",
    "pack_pointcloud_of",
    "register_map_source",
]

#: The driver's eye above the lane (m).
EYE_HEIGHT_M = 1.2
#: The height above its lane of the points of an approaching car looked at
#: (m): about its roof line.
TARGET_HEIGHT_M = 1.3
#: Where along its lane the points of an approaching car looked at are, from
#: its middle (m): its front, middle and back.  The car is seen when any of
#: them is, so what is left of a thin occluder does not hide it.
TARGET_SPAN_M = (-1.5, 0.0, 1.5)
#: How far before the junction entry the driver looks from (m): a car waiting
#: at its stop line.
VIEWPOINT_M = 2.0
#: How far down an approach a sight distance is measured (m): the most one
#: can be.
SIGHT_MAX_M = 100.0
#: The spacing of the points looked at along an approach (m).
SIGHT_STEP_M = 1.0
#: The sides a sight distance is measured on (``approach`` of
#: :class:`~autoware_carla_scenario.route.geometry.JunctionMember`).
SIGHT_SIDES = ("left", "right", "opposite")


_Point = tuple[float, float, float]


class Occlusion(Protocol):
    """A map's static background, as ``mini_carla.occlusion.Occlusion`` is
    one (a test may give another)."""

    def ground_at(self, x: float, y: float) -> Optional[float]:
        """The ground under ``(x, y)``, or ``None`` where there is none."""
        ...

    def visible(self, eye: _Point, targets: Sequence[_Point]) -> list[bool]:
        """Whether each of *targets* is seen from *eye*."""
        ...

    def __len__(self) -> int:
        """How many voxels are occupied."""
        ...


def _occlusion_module() -> Any:
    """``mini_carla.occlusion``, or a ValueError saying it is missing."""
    try:
        # By name: a mini-carla older than its static background lacks it, so
        # the check must not resolve it against the one installed.
        occlusion = importlib.import_module("mini_carla.occlusion")
    except ImportError as exc:
        raise ValueError(
            "a sight distance needs mini-carla's static background "
            "(mini_carla.occlusion: a mini-carla that has it, on Linux x86_64 "
            f"or aarch64), which is not installed: {exc}"
        ) from exc
    return occlusion


# -- which map came from where --------------------------------------------------

_SOURCES: weakref.WeakKeyDictionary[LaneletMap, Path] = weakref.WeakKeyDictionary()
_OCCLUSIONS: dict[Path, Occlusion] = {}


def register_map_source(lanelet_map: LaneletMap, lanelet2_path: str | Path) -> None:
    """Record that *lanelet_map* was read from *lanelet2_path*, so that
    :func:`occlusion_for` finds its point cloud map.
    (:func:`~autoware_carla_scenario.coordinate.projection.load_lanelet2`
    records every map it reads.)"""
    try:
        _SOURCES[lanelet_map] = Path(lanelet2_path).absolute()
    except TypeError:  # a map type that takes no weak reference
        logger.debug("Cannot record where %r was read from", lanelet_map)


def pack_pointcloud_of(lanelet2_path: str | Path) -> Optional[Path]:
    """The point cloud map of the content pack's Autoware map directory
    *lanelet2_path* lies in, or ``None`` when it is not one (or mini-carla's
    static background is not installed)."""
    try:
        occlusion = _occlusion_module()
    except ValueError:
        return None
    found: Optional[Path] = occlusion.autoware_pointcloud(Path(lanelet2_path))
    return found


def occlusion_for(lanelet_map: LaneletMap) -> Occlusion:
    """The static background of *lanelet_map*: its content pack's point cloud
    map, read once per process.

    Raises:
        ValueError: If mini-carla's static background is not installed, where
            the map was read from is not known, or it is not a content pack's
            Autoware map with a point cloud map.
    """
    occlusion = _occlusion_module()
    source = _SOURCES.get(lanelet_map)
    if source is None:
        raise ValueError(
            "a sight distance needs the map's point cloud map, but where this "
            "Lanelet2 map was read from is not known"
        )
    pcd: Optional[Path] = occlusion.autoware_pointcloud(source)
    if pcd is None:
        raise ValueError(
            f"a sight distance needs the point cloud map of a content pack's "
            f"Autoware map (map.pack; its Content/Config/roadgen_asset.json "
            f"lists it), and {source} is not one"
        )
    return _read(occlusion, Path(pcd))


def pack_occlusion(lanelet2_path: str | Path) -> Optional[Occlusion]:
    """The static background of the Lanelet2 map *lanelet2_path*: its content
    pack's point cloud map, read once per process; ``None`` when it is not a
    content pack's Autoware map with one, or mini-carla's static background is
    not installed.  What ``driver.actor_occlusion`` hides road users behind
    (:mod:`~autoware_carla_scenario.driver.actor_visibility`)."""
    try:
        occlusion = _occlusion_module()
    except ValueError:
        return None
    pcd: Optional[Path] = occlusion.autoware_pointcloud(Path(lanelet2_path))
    if pcd is None:
        return None
    return _read(occlusion, Path(pcd))


def _read(occlusion: Any, pcd: Path) -> Occlusion:
    """The point cloud map *pcd*, read through *occlusion*, once per process."""
    pcd = pcd.resolve()
    known = _OCCLUSIONS.get(pcd)
    if known is None:
        known = occlusion.Occlusion.from_files([pcd])
        logger.info("Read the point cloud map %s: %d occupied voxels", pcd, len(known))
        _OCCLUSIONS[pcd] = known
    return known


# -- sight distances -----------------------------------------------------------


class _Polyline:
    """A lane's centreline, walked by arc length."""

    points: list[tuple[float, float, float]]
    _cumulative: list[float]

    def __init__(self, points: list[tuple[float, float, float]]) -> None:
        self.points = points
        self._cumulative = [0.0]
        for a, b in zip(points, points[1:]):
            self._cumulative.append(
                self._cumulative[-1] + math.hypot(b[0] - a[0], b[1] - a[1])
            )

    @property
    def length(self) -> float:
        return self._cumulative[-1]

    def at(self, s: float) -> tuple[float, float, float]:
        """The point *s* metres along (clamped)."""
        pts = self.points
        i = bisect.bisect_right(self._cumulative, s) - 1
        if i >= len(pts) - 1:
            return pts[-1]
        i = max(i, 0)
        span = self._cumulative[i + 1] - self._cumulative[i]
        f = 0.0 if span <= 0.0 else max(0.0, (s - self._cumulative[i]) / span)
        (x0, y0, z0), (x1, y1, z1) = pts[i], pts[i + 1]
        return x0 + f * (x1 - x0), y0 + f * (y1 - y0), z0 + f * (z1 - z0)


def _centreline3(lanelet: ConstLanelet) -> list[tuple[float, float, float]]:
    return [(float(p.x), float(p.y), float(p.z)) for p in lanelet.centerline]


def _behind(
    features: MapFeatures,
    entry: ConstLanelet,
    reach: float,
    before: Optional[ConstLanelet] = None,
) -> _Polyline:
    """The lane leading into the junction lanelet *entry*, from *entry*'s
    start backwards (reversed: s=0 at the junction), up to *reach* metres:
    back through *before*, else the straightest predecessor, and on through
    the straightest predecessors."""
    points: list[tuple[float, float, float]] = [_centreline3(entry)[0]]
    travelled = 0.0
    current = before if before is not None else features.straightest_previous(entry)
    seen: set[int] = {int(entry.id)}
    while current is not None and travelled < reach and int(current.id) not in seen:
        seen.add(int(current.id))
        line = _centreline3(current)[::-1]
        for a, b in zip(line, line[1:]):
            travelled += math.hypot(b[0] - a[0], b[1] - a[1])
            points.append(b)
        current = features.straightest_previous(current)
    return _Polyline(points)


def _height(occlusion: Occlusion, point: tuple[float, float, float]) -> float:
    """The ground under a lane point: the point cloud's, else the lane's."""
    ground = occlusion.ground_at(point[0], point[1])
    return point[2] if ground is None else ground


def lane_sight(
    occlusion: Occlusion,
    eye: tuple[float, float, float],
    lane: _Polyline,
    reach: float = SIGHT_MAX_M,
) -> float:
    """How far along *lane* (s=0 at the junction) a car is seen from *eye*
    without a break, up to *reach* or the lane's end."""
    end = min(reach, lane.length)
    steps = [i * SIGHT_STEP_M for i in range(int(end / SIGHT_STEP_M + 1e-9) + 1)]
    targets = []
    for s in steps:
        for offset in TARGET_SPAN_M:
            x, y, z = lane.at(max(0.0, s + offset))
            targets.append((x, y, _height(occlusion, (x, y, z)) + TARGET_HEIGHT_M))
    seen = occlusion.visible(eye, targets)
    span = len(TARGET_SPAN_M)
    for i, s in enumerate(steps):
        if not any(seen[i * span : (i + 1) * span]):
            return s
    return float(end)


def junction_sight(
    features: MapFeatures,
    occlusion: Occlusion,
    way: Sequence[ConstLanelet],
    entry: Optional[ConstLanelet] = None,
) -> dict[str, float]:
    """The sight distance (m) on each side of the junction *way* (the ego's
    junction lanelets, in order) drives through, from *entry* (the lanelet
    it comes in on; the straightest predecessor when not given), by
    ``left`` / ``right`` / ``opposite``; a side no lane approaches from is
    absent.  The module docstring says how it is measured."""
    first = way[0]
    before = _behind(features, first, VIEWPOINT_M, entry)
    x, y, z = before.at(VIEWPOINT_M)
    eye = (x, y, _height(occlusion, (x, y, z)) + EYE_HEIGHT_M)
    entries: dict[str, dict[int, ConstLanelet]] = {}
    for member in features.junction_members(way):
        if member.approach in SIGHT_SIDES:
            entries.setdefault(member.approach, {})[int(member.lanelet.id)] = (
                member.lanelet
            )
    sight: dict[str, float] = {}
    for side, lanes in entries.items():
        sight[side] = min(
            lane_sight(occlusion, eye, _behind(features, lane, SIGHT_MAX_M))
            for lane in lanes.values()
        )
    return sight
