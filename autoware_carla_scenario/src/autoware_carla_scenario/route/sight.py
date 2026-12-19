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
import hashlib
import importlib
import json
import logging
import math
import os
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
    "Point3",
    "SIGHT_MAX_M",
    "SIGHT_SIDES",
    "SIGHT_CACHE_ENV",
    "SIGHT_STEP_M",
    "SightCache",
    "TARGET_HEIGHT_M",
    "TARGET_SPAN_M",
    "VIEWPOINT_M",
    "junction_sight",
    "lane_sight",
    "occlusion_for",
    "pack_occlusion",
    "sight_cache_for",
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
#: How many steps along an approach are tested at a time.
_SIGHT_CHUNK = 10
#: The sides a sight distance is measured on (``approach`` of
#: :class:`~autoware_carla_scenario.route.geometry.JunctionMember`).
SIGHT_SIDES = ("left", "right", "opposite")


#: A point in three dimensions.
Point3 = tuple[float, float, float]
_Point = Point3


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


# -- which map's point cloud -----------------------------------------------------

#: The static background of each Lanelet2 map file asked for (``None``: it
#: has none), and of each point cloud map read.
_BY_SOURCE: dict[Path, Optional[Occlusion]] = {}
_BY_POINTCLOUD: dict[Path, Occlusion] = {}


def pack_occlusion(lanelet2_path: str | Path) -> Optional[Occlusion]:
    """The static background of the Lanelet2 map *lanelet2_path*: its content
    pack's point cloud map, read once per process; ``None`` when it is not a
    content pack's Autoware map with one, or mini-carla's static background is
    not installed.  What ``driver.actor_occlusion`` hides road users behind
    (:mod:`~autoware_carla_scenario.driver.actor_visibility`)."""
    source = Path(lanelet2_path).absolute()
    if source in _BY_SOURCE:
        return _BY_SOURCE[source]
    try:
        occlusion = _occlusion_module()
    except ValueError:
        return None
    found: Optional[Occlusion] = None
    _fetch_pack_files(source)
    pcd: Optional[Path] = occlusion.autoware_pointcloud(source)
    if pcd is not None:
        pcd = Path(pcd).resolve()
        _fetch_pointcloud(pcd)
        found = _BY_POINTCLOUD.get(pcd)
        if found is None:
            found = occlusion.Occlusion.from_files([pcd])
            logger.info(
                "Read the point cloud map %s: %d occupied voxels", pcd, len(found)
            )
            _BY_POINTCLOUD[pcd] = found
        _POINTCLOUD_OF[source] = pcd
    _BY_SOURCE[source] = found
    return found


#: The files at a content pack's root that say it is one and list its maps'
#: Autoware map directories, relative to the pack.
_PACK_FILES = ("carla-pack.json", "Content/Config/roadgen_asset.json")


def _fetch_pack_files(lanelet2_path: Path) -> None:
    """Check the pack around *lanelet2_path* out, when its map came from a
    ``map.source`` repository (:func:`~...maps.cache.checkout_files`).

    Such a resolve checks out the map's directory only
    (``<pack>/Content/HDMaps/<Map>/autoware``), not the pack's own files that
    say where its point cloud map is; and its point cloud stays a git-lfs
    pointer.  Both are fetched only here, for a use that reads them.  A map
    read from a local directory is left as it is.

    Raises:
        ValueError: If git or git-lfs cannot fetch them.
    """
    parts = lanelet2_path.parent.parts
    for index in range(len(parts) - 1, 0, -1):
        if parts[index - 1 : index + 1] == ("Content", "HDMaps"):
            pack = Path(*parts[: index - 1])
            break
    else:
        return
    _checkout([pack / name for name in _PACK_FILES])


def _fetch_pointcloud(pcd: Path) -> None:
    """Pull the point cloud map *pcd* out of git-lfs, if it is a pointer in a
    ``map.source`` checkout (:func:`_fetch_pack_files`)."""
    from ..maps.cache import is_lfs_pointer  # noqa: PLC0415

    if is_lfs_pointer(pcd):
        _checkout([pcd])


def _checkout(paths: list[Path]) -> None:
    """:func:`~...maps.cache.checkout_files`, its failure a ValueError."""
    from ..maps.cache import MapCacheError, checkout_files  # noqa: PLC0415

    try:
        checkout_files(paths)
    except MapCacheError as exc:
        raise ValueError(f"cannot fetch the content pack's files: {exc}") from exc


# -- the sight distances measured, kept on disk -----------------------------------

#: Environment variable naming the directory sight distances are kept in
#: (:class:`SightCache`); ``0`` (or ``off``, ``false``, ``no``) keeps none.
#: Default: ``.derived/sight`` under the map cache root
#: (:func:`~autoware_carla_scenario.maps.cache.map_root`).
SIGHT_CACHE_ENV = "AUTOWARE_CARLA_SCENARIO_SIGHT_CACHE"

#: Bumped when how a sight distance is measured changes in a way the
#: constants below do not show: a file of another version is never read.
_SIGHT_CACHE_VERSION = 1

#: The point cloud map each Lanelet2 map file asked for was read from.
_POINTCLOUD_OF: dict[Path, Path] = {}
#: The SHA-256 of each file hashed, by (path, size, mtime).
_DIGESTS: dict[tuple[Path, int, int], str] = {}
#: The cache of each Lanelet2 map file (``None``: it keeps none).
_CACHES: dict[Path, Optional[SightCache]] = {}


class SightCache:
    """The sight distances measured on one map against one static
    background, kept on disk so that another process -- the next search, a
    sweep's other workers, the next run -- does not measure them again.

    One file per (Lanelet2 map, point cloud map, measure): its name is a
    digest of both files' contents, the constants of the measure
    (:data:`EYE_HEIGHT_M`, ...), mini-carla's version (its occupancy model)
    and :data:`_SIGHT_CACHE_VERSION`, so a changed map, point cloud or
    measure starts a new file.  Each measure is one JSON line appended to
    it: lines appended by several processes at once stay whole, and a line
    that does not read (a process killed while writing) is skipped.  Measures
    of one key by two processes at once are the same: either is read.
    """

    path: Path
    _known: dict[str, dict[str, float]]
    _broken: bool

    def __init__(self, path: Path) -> None:
        self.path = path
        self._known = {}
        self._broken = False
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
                key = str(entry["key"])
                sight = {str(k): float(v) for k, v in entry["sight"].items()}
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            self._known[key] = sight

    @staticmethod
    def _key(key: Sequence[int]) -> str:
        return ",".join(str(int(part)) for part in key)

    def get(self, key: Sequence[int]) -> Optional[dict[str, float]]:
        """The sight distances measured for *key*, if any (a copy)."""
        known = self._known.get(self._key(key))
        return None if known is None else dict(known)

    def put(self, key: Sequence[int], sight: dict[str, float]) -> None:
        """Keep *sight* for *key*.  A cache that cannot be written is said
        once, and the measure is kept in memory only."""
        text = self._key(key)
        self._known[text] = dict(sight)
        if self._broken:
            return
        # Led by its newline: after a line a killed process left unfinished
        # it still starts a line of its own.
        line = "\n" + json.dumps({"key": text, "sight": sight}, sort_keys=True)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # One write of one line, appended: whole, whoever else appends.
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)
        except OSError as exc:
            self._broken = True
            logger.warning(
                "Cannot keep sight distances in %s (%s): measuring them again "
                "in every process",
                self.path,
                exc,
            )


def _digest(path: Path) -> str:
    """The SHA-256 of the file *path*, hashed once per process per version
    of the file."""
    status = path.stat()
    key = (path, status.st_size, status.st_mtime_ns)
    known = _DIGESTS.get(key)
    if known is None:
        hasher = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(block)
        known = hasher.hexdigest()
        _DIGESTS[key] = known
    return known


def _sight_cache_dir() -> Optional[Path]:
    """Where sight distances are kept (:data:`SIGHT_CACHE_ENV`), or ``None``."""
    configured = os.environ.get(SIGHT_CACHE_ENV, "").strip()
    if configured.lower() in ("0", "off", "false", "no"):
        return None
    if configured:
        return Path(configured).expanduser()
    from ..maps.cache import DERIVED_SUBDIR, map_root  # noqa: PLC0415

    return map_root() / DERIVED_SUBDIR / "sight"


def sight_cache_for(lanelet_map: LaneletMap) -> Optional[SightCache]:
    """The :class:`SightCache` of *lanelet_map* against its static background
    (:func:`occlusion_for`, called first), or ``None`` when sight distances
    are not kept (:data:`SIGHT_CACHE_ENV`) or where the map or its point
    cloud was read from is not known."""
    from ..coordinate.projection import lanelet2_source  # noqa: PLC0415

    source = lanelet2_source(lanelet_map)
    if source is None:
        return None
    source = Path(source).absolute()
    if source in _CACHES:
        return _CACHES[source]
    found: Optional[SightCache] = None
    directory = _sight_cache_dir()
    pcd = _POINTCLOUD_OF.get(source)
    if directory is not None and pcd is not None:
        try:
            occlusion_version = str(
                getattr(importlib.import_module("mini_carla"), "__version__", "")
            )
        except ImportError:
            occlusion_version = ""
        measure = {
            "version": _SIGHT_CACHE_VERSION,
            "occlusion": occlusion_version,
            "lanelet2": _digest(source),
            "pointcloud": _digest(pcd),
            "eye_height_m": EYE_HEIGHT_M,
            "target_height_m": TARGET_HEIGHT_M,
            "target_span_m": list(TARGET_SPAN_M),
            "viewpoint_m": VIEWPOINT_M,
            "sight_max_m": SIGHT_MAX_M,
            "sight_step_m": SIGHT_STEP_M,
        }
        name = hashlib.sha256(
            json.dumps(measure, sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        found = SightCache(directory / f"{name}.jsonl")
    _CACHES[source] = found
    return found


def occlusion_for(lanelet_map: LaneletMap) -> Occlusion:
    """The static background of *lanelet_map* (:func:`pack_occlusion` of the
    file it was read from).

    Raises:
        ValueError: If mini-carla's static background is not installed, where
            the map was read from is not known, or it is not a content pack's
            Autoware map with a point cloud map.
    """
    from ..coordinate.projection import lanelet2_source  # noqa: PLC0415

    _occlusion_module()  # its own refusal first
    source = lanelet2_source(lanelet_map)
    if source is None:
        raise ValueError(
            "a sight distance needs the map's point cloud map, but where this "
            "Lanelet2 map was read from is not known"
        )
    found = pack_occlusion(source)
    if found is None:
        raise ValueError(
            f"a sight distance needs the point cloud map of a content pack's "
            f"Autoware map (map.pack; its Content/Config/roadgen_asset.json "
            f"lists it), and {source} is not one"
        )
    return found


# -- sight distances -----------------------------------------------------------


class _Polyline:
    """A lane's centreline, walked by arc length."""

    points: list[_Point]
    _cumulative: list[float]

    def __init__(self, points: list[_Point]) -> None:
        self.points = points
        self._cumulative = [0.0]
        for a, b in zip(points, points[1:]):
            self._cumulative.append(
                self._cumulative[-1] + math.hypot(b[0] - a[0], b[1] - a[1])
            )

    @property
    def length(self) -> float:
        return self._cumulative[-1]

    def at(self, s: float) -> _Point:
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


def _centreline3(lanelet: ConstLanelet) -> list[_Point]:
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
    start = entry.centerline[0]
    points: list[_Point] = [(float(start.x), float(start.y), float(start.z))]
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


def _height(occlusion: Occlusion, point: _Point) -> float:
    """The ground under a lane point: the point cloud's, else the lane's."""
    ground = occlusion.ground_at(point[0], point[1])
    return point[2] if ground is None else ground


def lane_sight(
    occlusion: Occlusion,
    eye: _Point,
    lane: _Polyline,
    reach: float = SIGHT_MAX_M,
) -> float:
    """How far along *lane* (s=0 at the junction) a car is seen from *eye*
    without a break, up to *reach* or the lane's end."""
    end = min(reach, lane.length)
    steps = [i * SIGHT_STEP_M for i in range(int(end / SIGHT_STEP_M + 1e-9) + 1)]
    span = len(TARGET_SPAN_M)
    # A chunk of steps at a time: most lanes break long before the end.
    for first in range(0, len(steps), _SIGHT_CHUNK):
        chunk = steps[first : first + _SIGHT_CHUNK]
        targets = []
        for s in chunk:
            for offset in TARGET_SPAN_M:
                x, y, z = lane.at(max(0.0, s + offset))
                targets.append((x, y, _height(occlusion, (x, y, z)) + TARGET_HEIGHT_M))
        seen = occlusion.visible(eye, targets)
        for i, s in enumerate(chunk):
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
