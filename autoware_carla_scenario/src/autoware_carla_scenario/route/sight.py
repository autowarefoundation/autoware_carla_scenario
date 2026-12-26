"""Sight distances at junctions, against a content pack's point cloud map.

How far a driver waiting at a junction sees down each road that crosses it:
what a route search's ``sight_*`` keys (``sight_left``, ``sight_kerb``, ...)
select on (``route.segments``, a junction segment).  Which maps have a
static background, and the measure, are in docs/logical_scenarios.md
("Sight distances"); its constants are :data:`EYE_HEIGHT_M`,
:data:`VIEWPOINT_M`, :data:`TARGET_HEIGHT_M`, :data:`TARGET_SPAN_M`,
:data:`SIGHT_STEP_M` and :data:`SIGHT_MAX_M`.  The background is read through
mini-carla's model (``mini_carla.occlusion``, docs/mini_carla.md "Static
background"): :func:`pack_background`, :func:`require_background`.
"""

from __future__ import annotations

import bisect
import hashlib
import importlib
import importlib.metadata
import json
import logging
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Protocol

from ..config_flags import FALSE_TEXT

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet

    from .geometry import MapFeatures

logger = logging.getLogger(__name__)

__all__ = [
    "Background",
    "EYE_HEIGHT_M",
    "Occlusion",
    "Point3",
    "SIGHT_MAX_M",
    "SIGHT_SIDES",
    "SIGHT_CACHE_ENV",
    "SIGHT_STEP_M",
    "SightCache",
    "StaticBackground",
    "TARGET_HEIGHT_M",
    "TARGET_SPAN_M",
    "VIEWPOINT_M",
    "junction_sight",
    "lane_sight",
    "pack_background",
    "require_background",
    "static_background",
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


class Occlusion(Protocol):
    """A map's static background, as ``mini_carla.occlusion.Occlusion`` is
    one (a test may give another)."""

    def ground_at(self, x: float, y: float) -> Optional[float]:
        """The ground under ``(x, y)``, or ``None`` where there is none."""
        ...

    def visible(self, eye: Point3, targets: Sequence[Point3]) -> list[bool]:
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


# -- the sight distances measured, kept on disk -----------------------------------

#: Environment variable naming the directory sight distances are kept in
#: (:class:`SightCache`); ``0`` (or ``off``, ``false``, ``no``) keeps none.
#: Default: ``.derived/sight`` under the map cache root
#: (:func:`~autoware_carla_scenario.maps.cache.map_root`).
SIGHT_CACHE_ENV = "AUTOWARE_CARLA_SCENARIO_SIGHT_CACHE"

#: Bumped when how a sight distance is measured changes in a way the
#: constants below do not show: a file of another version is never read.
_SIGHT_CACHE_VERSION = 2


class SightCache:
    """The sight distances measured on one map against one static
    background: in memory, and, with a *path*, kept on disk so that another
    process -- the next search, a sweep's other workers, the next run --
    does not measure them again.

    One file per (Lanelet2 map, point cloud map, measure)
    (:meth:`Background.sight_cache` names it).  Each measure is one JSON line
    appended to it: lines appended by several processes at once stay whole,
    and a line that does not read (a process killed while writing) is
    skipped.  A key not known yet is looked for in what other processes
    appended since, before it is measured.  Measures of one key by two
    processes at once are the same: either is read.

    The first measure read from the file refreshes its mtime: the editor's
    preview prunes the derived-data directory by mtime, least recently used
    first (#4246).

    It also keeps, in memory only, the sight distance of each approaching
    lane from each eye (:func:`junction_sight`): the ways through a junction
    from one entry share them.
    """

    path: Optional[Path]
    lanes: dict[tuple[Point3, int], float]
    _known: dict[str, dict[str, float]]
    _offset: int
    _broken: bool
    _touched: bool

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self.lanes = {}
        self._known = {}
        self._offset = 0
        self._broken = False
        self._touched = False
        self._read_tail()

    def _read_tail(self) -> None:
        """Read the lines appended since the last read."""
        if self.path is None:
            return
        try:
            with self.path.open("rb") as handle:
                handle.seek(self._offset)
                data = handle.read()
        except OSError:
            return
        start = 0
        while start < len(data):
            end = data.find(b"\n", start)
            last = end < 0
            line = data[start:] if last else data[start:end]
            try:
                entry = json.loads(line) if line.strip() else None
                if entry is not None:
                    key = str(entry["key"])
                    sight = {str(k): float(v) for k, v in entry["sight"].items()}
                    self._known[key] = sight
            except (ValueError, KeyError, TypeError, AttributeError):
                if last:
                    # Maybe still being written: read it again next time.
                    break
            start = len(data) if last else end + 1
        self._offset += start

    @staticmethod
    def _key(key: Sequence[int]) -> str:
        return ",".join(str(int(part)) for part in key)

    def get(self, key: Sequence[int]) -> Optional[dict[str, float]]:
        """The sight distances measured for *key*, if any (a copy)."""
        text = self._key(key)
        if text not in self._known:
            self._read_tail()
        known = self._known.get(text)
        if known is None:
            return None
        self._touch()
        return dict(known)

    def _touch(self) -> None:
        """Refresh the file's mtime, once: a hit is a use.  A file that
        cannot be touched (a read-only file system) is still read."""
        if self.path is None or self._touched:
            return
        self._touched = True
        try:
            os.utime(self.path)
        except OSError:
            pass

    def put(self, key: Sequence[int], sight: dict[str, float]) -> None:
        """Keep *sight* for *key*.  A cache that cannot be written is said
        once, and the measure is kept in memory only."""
        text = self._key(key)
        self._known[text] = dict(sight)
        if self.path is None or self._broken:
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


def _sight_cache_dir() -> Optional[Path]:
    """Where sight distances are kept (:data:`SIGHT_CACHE_ENV`), or ``None``."""
    configured = os.environ.get(SIGHT_CACHE_ENV, "").strip()
    if configured.lower() in FALSE_TEXT:
        return None
    if configured:
        return Path(configured).expanduser()
    from ..maps.cache import DERIVED_SUBDIR, map_root  # noqa: PLC0415

    return map_root() / DERIVED_SUBDIR / "sight"


# -- which map's point cloud -----------------------------------------------------


@dataclass(frozen=True)
class Background:
    """A map's static background: what hides an approaching car from a
    driver at a junction (:func:`junction_sight`) and, with
    ``driver.actor_occlusion``, a road user from the ego's sensors
    (:mod:`~autoware_carla_scenario.driver.actor_visibility`).

    *lanelet2* and *pointcloud* are the files it was read for and from
    (:func:`pack_background`); without them the sight distances measured
    are kept in memory only.
    """

    occlusion: Occlusion
    lanelet2: Optional[Path] = None
    pointcloud: Optional[Path] = None

    @cached_property
    def sight_cache(self) -> SightCache:
        """Where the sight distances measured against it are kept: a file
        named by a digest of both map files' contents, the constants of the
        measure (:data:`EYE_HEIGHT_M`, ...), mini-carla's version (its
        occupancy model) and :data:`_SIGHT_CACHE_VERSION`, so a changed map,
        point cloud or measure starts a new file; in memory only when sight
        distances are not kept (:data:`SIGHT_CACHE_ENV`) or the files are
        not known."""
        directory = _sight_cache_dir()
        if directory is None or self.lanelet2 is None or self.pointcloud is None:
            return SightCache()
        from ..maps.z_offset_cache import file_sha256  # noqa: PLC0415

        try:
            occlusion_version = importlib.metadata.version("mini-carla")
        except importlib.metadata.PackageNotFoundError:
            occlusion_version = ""
        measure = {
            "version": _SIGHT_CACHE_VERSION,
            "occlusion": occlusion_version,
            "lanelet2": file_sha256(self.lanelet2),
            "pointcloud": file_sha256(self.pointcloud),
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
        return SightCache(directory / f"{name}.jsonl")


#: The static background of each Lanelet2 map file read (``None``: it has
#: none).
_BY_SOURCE: dict[Path, Optional[Background]] = {}


def _read_background(source: Path, occlusion: Any) -> Optional[Background]:
    """The static background of the Lanelet2 map *source*, read once per
    process with *occlusion* (``mini_carla.occlusion``).

    Raises:
        ValueError: If the pack's files cannot be fetched.
    """
    if source in _BY_SOURCE:
        return _BY_SOURCE[source]
    found: Optional[Background] = None
    _fetch_pack_files(source)
    pcd: Optional[Path] = occlusion.autoware_pointcloud(source)
    if pcd is not None:
        pcd = Path(pcd).resolve()
        _fetch_pointcloud(pcd)
        read = occlusion.Occlusion.from_files([pcd])
        logger.info("Read the point cloud map %s: %d occupied voxels", pcd, len(read))
        found = Background(read, source, pcd)
    _BY_SOURCE[source] = found
    return found


def pack_background(lanelet2_path: str | Path) -> Optional[Background]:
    """The static background of the Lanelet2 map *lanelet2_path*: its content
    pack's point cloud map, read once per process; ``None`` when it is not a
    content pack's Autoware map with one, or mini-carla's static background is
    not installed.

    Raises:
        ValueError: If the pack's files cannot be fetched.
    """
    try:
        occlusion = _occlusion_module()
    except ValueError:
        return None
    return _read_background(Path(lanelet2_path).absolute(), occlusion)


@dataclass(frozen=True)
class StaticBackground:
    """A map's static background (a content pack's point cloud map), placed
    relative to the local frame."""

    occlusion: Occlusion
    offset: Point3 = (0.0, 0.0, 0.0)
    """The local frame's origin in the background's (the map frame): CARLA's
    world is the map's with y flipped, shifted by the projector's offset and
    the elevation's (:attr:`~autoware_carla_scenario.coordinate.MapManager.mgrs_offset`,
    :attr:`~autoware_carla_scenario.coordinate.MapManager.z_offset`)."""

    def visible(self, eye: Point3, targets: Sequence[Point3]) -> list[bool]:
        """Whether each of *targets* is seen from *eye*, both in the local
        frame."""
        dx, dy, dz = self.offset
        return self.occlusion.visible(
            (eye[0] + dx, eye[1] + dy, eye[2] + dz),
            [(x + dx, y + dy, z + dz) for x, y, z in targets],
        )


def static_background() -> Optional[StaticBackground]:
    """The run's static background: that of the Lanelet2 map
    :class:`~autoware_carla_scenario.coordinate.MapManager` read
    (:func:`pack_background`), placed in the local frame; ``None`` on a map
    without one (or none loaded).  Either is said in the log.

    Raises:
        ValueError: If the pack's files cannot be fetched.
    """
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415

    manager = MapManager.get_instance()
    try:
        source = manager.lanelet2_path
        offset = (*manager.mgrs_offset, manager.z_offset)
    except RuntimeError:
        return None
    background = pack_background(source)
    if background is None:
        logger.info(
            "No static background hides road users: %s is not a content pack's "
            "Autoware map with a point cloud map",
            source,
        )
        return None
    logger.info(
        "The static background of %s hides road users (%d occupied voxels)",
        source,
        len(background.occlusion),
    )
    return StaticBackground(background.occlusion, offset)


def require_background(lanelet2_path: Optional[str | Path]) -> Background:
    """The static background a sight distance is measured against
    (:func:`pack_background`), or a ValueError saying why there is none.

    Raises:
        ValueError: If mini-carla's static background is not installed, the
            Lanelet2 map's file is not known, or it is not a content pack's
            Autoware map with a point cloud map.
    """
    occlusion = _occlusion_module()  # its own refusal first
    if lanelet2_path is None:
        raise ValueError(
            "a sight distance needs the map's point cloud map, but where this "
            "Lanelet2 map was read from is not known"
        )
    source = Path(lanelet2_path).absolute()
    found = _read_background(source, occlusion)
    if found is None:
        raise ValueError(
            "a sight distance needs the point cloud map of a content pack's "
            "Autoware map (docs/logical_scenarios.md, Sight distances), and "
            f"{source} is not one"
        )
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
        raise ValueError(
            f"could not fetch the content pack's files for its point cloud map: {exc}"
        ) from exc


# -- sight distances -----------------------------------------------------------


class _Polyline:
    """A lane's centreline, walked by arc length."""

    points: list[Point3]
    _cumulative: list[float]

    def __init__(self, points: list[Point3]) -> None:
        self.points = points
        self._cumulative = [0.0]
        for a, b in zip(points, points[1:]):
            self._cumulative.append(
                self._cumulative[-1] + math.hypot(b[0] - a[0], b[1] - a[1])
            )

    @property
    def length(self) -> float:
        return self._cumulative[-1]

    def at(self, s: float) -> Point3:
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


def _centreline3(lanelet: ConstLanelet) -> list[Point3]:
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
    points: list[Point3] = [(float(start.x), float(start.y), float(start.z))]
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


def _height(occlusion: Occlusion, point: Point3) -> float:
    """The ground under a lane point: the point cloud's, else the lane's."""
    ground = occlusion.ground_at(point[0], point[1])
    return point[2] if ground is None else ground


def lane_sight(
    occlusion: Occlusion,
    eye: Point3,
    lane: _Polyline,
    reach: float = SIGHT_MAX_M,
) -> float:
    """How far along *lane* (s=0 at the junction) a car is seen from *eye*
    without a break, up to *reach* or the lane's end.

    That is the last step at which it is seen: the lesser of *reach* and the
    lane's length when it is seen at every step, else the step before the
    first at which it is not (0 when it is not seen even at the junction).
    So a lane cut at its last step measures one step short of one seen to
    the end."""
    end = min(reach, lane.length)
    steps = [i * SIGHT_STEP_M for i in range(int(end / SIGHT_STEP_M + 1e-9) + 1)]
    # Whether a car's point at each position along the lane is seen: the
    # spans of neighbouring steps overlap, so each position is tested once.
    seen: dict[float, bool] = {}
    # A chunk of steps at a time: most lanes break long before the end.
    for first in range(0, len(steps), _SIGHT_CHUNK):
        chunk = steps[first : first + _SIGHT_CHUNK]
        wanted = sorted(
            {max(0.0, s + offset) for s in chunk for offset in TARGET_SPAN_M}
            - seen.keys()
        )
        targets = []
        for position in wanted:
            x, y, z = lane.at(position)
            targets.append((x, y, _height(occlusion, (x, y, z)) + TARGET_HEIGHT_M))
        seen.update(zip(wanted, occlusion.visible(eye, targets)))
        for s in chunk:
            if not any(seen[max(0.0, s + offset)] for offset in TARGET_SPAN_M):
                return max(0.0, s - SIGHT_STEP_M)
    return float(end)


def junction_sight(
    features: MapFeatures,
    occlusion: Occlusion,
    way: Sequence[ConstLanelet],
    entry: Optional[ConstLanelet] = None,
    lanes: Optional[dict[tuple[Point3, int], float]] = None,
) -> dict[str, float]:
    """The sight distance (m) on each side of the junction *way* (the ego's
    junction lanelets, in order) drives through, from *entry* (the lanelet
    it comes in on; the straightest predecessor when not given), by
    ``left`` / ``right`` / ``opposite``; a side no lane approaches from is
    absent.  The module docstring says how it is measured.

    *lanes* keeps each approaching lane's sight distance by the eye it was
    seen from (:attr:`SightCache.lanes`): the ways through the junction from
    one entry look from the same eye.
    """
    first = way[0]
    before = _behind(features, first, VIEWPOINT_M, entry)
    x, y, z = before.at(VIEWPOINT_M)
    eye = (x, y, _height(occlusion, (x, y, z)) + EYE_HEIGHT_M)
    if lanes is None:
        lanes = {}
    entries: dict[str, dict[int, ConstLanelet]] = {}
    for member in features.junction_members(way):
        if member.approach in SIGHT_SIDES:
            entries.setdefault(member.approach, {})[int(member.lanelet.id)] = (
                member.lanelet
            )
    sight: dict[str, float] = {}
    for side, members in entries.items():
        distances = []
        for lane_id, lane in members.items():
            known = lanes.get((eye, lane_id))
            if known is None:
                known = lane_sight(occlusion, eye, _behind(features, lane, SIGHT_MAX_M))
                lanes[(eye, lane_id)] = known
            distances.append(known)
        sight[side] = min(distances)
    return sight
