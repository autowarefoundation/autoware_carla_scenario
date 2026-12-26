# SPDX-License-Identifier: Apache-2.0
"""The policy: an STL specification, wired into the driver interface.

Everything interesting happens elsewhere -- the specification is in
:mod:`stl_driver.rules`, the rollout and the search in the Rust core
(``stl_driver._core``, ``core/``). This module's job is to turn one
``DriveContext`` into the core's step input, and the core's step output back
into a ``DriveResult`` the runtime can drive.

The per-rule robustness values it reports in ``debug_scalars`` are, in
practice, the most useful thing here.  When the car does something surprising,
the answer is in ``stl_rule_collision_free`` going negative three steps
earlier -- the behaviour is explained in the same language it was specified
in, which is the point of writing the specification down in the first place.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from carla_driver_interface import polyline
from carla_driver_interface.driver import (
    BaseDriver,
    DriveContext,
    DriveResult,
    SessionState,
    TurnIndicator,
)
from carla_driver_interface.geometry import Pose, Trajectory
from carla_driver_interface.protocol import CarlaRendererData, TrafficLightState

from stl_driver import _core
from stl_driver.config import STLDriverConfig, config_from_mapping, config_to_json
from stl_driver.rules import build_passing_rules, build_rules, build_signalling_rules
from stl_driver.stl import RuleSet

__all__ = ["EgoPolicy", "warmed_up_policy"]

logger = logging.getLogger(__name__)

#: Seconds between two warnings of actors with a non-finite reading. A
#: runtime that sends one such actor usually sends it every step (10 Hz), so
#: a warning counts those since the previous warning instead.
ACTOR_READING_WARNING_INTERVAL_S = 10.0

#: ``(length, width)`` in metres read for an actor's size component that is
#: not finite: a large car, longer and wider than the ego the core models
#: (4.7 x 2.0 m), so an actor of unknown size is kept clear of rather than
#: driven into. A finite component is kept as reported. Being fixed, it
#: can still undersize a truck or a bus whose size reading is broken.
FALLBACK_ACTOR_SIZE_M = (5.0, 2.2)


class _RoadQuery:
    """``ctx.map`` as the core asks it where the road is
    (``MapFiles.drivable_extent``, in the map's ``local`` frame).

    A ``ValueError`` from the map is the map saying it cannot tell; it is kept
    so the policy can report it, and passed on so the core drives offsets as
    asked for the rest of the session.
    """

    def __init__(self, road: Any) -> None:
        self.road = road
        self.error: ValueError | None = None
        self.barriers = _barriers_of_map(road)

    @property
    def can_bridge(self) -> bool:
        """Whether the map says where its barrier lines are: only then does
        the core carry the road across an unmapped painted area."""
        return self.barriers is not None

    def __call__(
        self, points: list[list[float]], headings: list[float], reach_m: float
    ) -> tuple[list[float], list[float]]:
        try:
            left, right = self.road.drivable_extent(
                np.asarray(points, dtype=np.float64),
                np.asarray(headings, dtype=np.float64),
                reach_m,
            )
        except ValueError as error:
            self.error = error
            raise
        return (
            np.asarray(left, dtype=np.float64).tolist(),
            np.asarray(right, dtype=np.float64).tolist(),
        )

    def barriers_across(self, starts: list[list[float]], ends: list[list[float]]) -> list[bool]:
        """Whether a barrier line of the map (:data:`_BARRIER_TYPES`) crosses
        each segment from ``starts[k]`` to ``ends[k]``: the core carries the
        road across an unmapped painted area only where none does. A map
        whose lines cannot be read (not Lanelet2, or unreadable) has one
        across every segment."""
        if self.barriers is None:
            return [True] * len(starts)
        return self.barriers.across(
            np.asarray(starts, dtype=np.float64).reshape(-1, 2),
            np.asarray(ends, dtype=np.float64).reshape(-1, 2),
        ).tolist()


#: The Lanelet2 linestring types that part a road from what is beyond it:
#: the road is not carried across an unmapped area one of these crosses.
#: The same as the framework's route geometry (``_BARRIER_TYPES``), which
#: depends on this package rather than the other way round.
_BARRIER_TYPES = frozenset({"road_border", "curbstone", "fence", "guard_rail", "wall"})


class _Barriers:
    """A Lanelet2 map's barrier lines (:data:`_BARRIER_TYPES`) as segments,
    in the map's ``local`` frame (``local_x``/``local_y``)."""

    def __init__(self, path: Path) -> None:
        xy: dict[str, tuple[float, float]] = {}
        lines: list[list[str]] = []
        for _, element in ET.iterparse(path, events=("end",)):
            if element.tag == "node":
                tags = _osm_tags(element)
                if "local_x" in tags and "local_y" in tags:
                    xy[element.get("id", "")] = (float(tags["local_x"]), float(tags["local_y"]))
                element.clear()
            elif element.tag == "way":
                if _osm_tags(element).get("type") in _BARRIER_TYPES:
                    lines.append([nd.get("ref", "") for nd in element.iter("nd")])
                element.clear()
            elif element.tag == "relation":
                element.clear()
        segments = [
            (*xy[a], *xy[b])
            for refs in lines
            for a, b in zip(refs, refs[1:], strict=False)
            if a in xy and b in xy
        ]
        #: ``(M, 4)``: each segment's ``x0, y0, x1, y1``.
        self.segments = np.array(segments, dtype=np.float64).reshape(-1, 4)

    def across(self, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
        """Whether a barrier segment crosses or touches each segment from
        ``starts[k]`` to ``ends[k]`` (``(N, 2)`` each)."""
        out = np.zeros(len(starts), dtype=bool)
        q = self.segments
        if not len(q):
            return out
        p0, p1, r0, r1 = q[:, 0:2], q[:, 2:4], starts, ends
        lo_q, hi_q = np.minimum(p0, p1), np.maximum(p0, p1)
        for k in range(len(starts)):
            a, b = r0[k], r1[k]
            lo, hi = np.minimum(a, b), np.maximum(a, b)
            near = np.flatnonzero(np.all((lo_q <= hi) & (hi_q >= lo), axis=1))
            if not len(near):
                continue
            c, d = p0[near], p1[near]
            # Each segment's ends on either side of the other's line, or on it.
            d1 = _cross(b - a, c - a)
            d2 = _cross(b - a, d - a)
            d3 = _cross(d - c, a - c)
            d4 = _cross(d - c, b - c)
            out[k] = bool(np.any((d1 * d2 <= 0.0) & (d3 * d4 <= 0.0)))
        return out


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The z of ``u x v``, row by row (either may be one row)."""
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


@lru_cache(maxsize=4)
def _barriers_of(path: str) -> _Barriers:
    """The barrier lines of the Lanelet2 map at ``path``, read once."""
    return _Barriers(Path(path))


def _barriers_of_map(road: Any) -> _Barriers | None:
    """The barrier lines of ``road`` (``ctx.map``), when it is a Lanelet2
    map that can be read; ``None`` otherwise (warned about once)."""
    path = getattr(road, "path", None)
    if path is None or getattr(road, "format", "lanelet2") != "lanelet2":
        return None
    try:
        return _barriers_of(str(path))
    except (OSError, ET.ParseError, ValueError):
        if str(path) not in _UNREADABLE_BARRIERS:
            _UNREADABLE_BARRIERS.add(str(path))
            logger.warning("cannot read the barrier lines of %s", path, exc_info=True)
        return None


#: Maps whose barrier lines could not be read, warned about once.
_UNREADABLE_BARRIERS: set[str] = set()


class _Junctions:
    """A Lanelet2 map's junctions: the outlines of its lanelets with a
    ``turn_direction`` tag (the Autoware convention for the lanes through an
    intersection), in the map's ``local`` frame (``local_x``/``local_y``).

    The signalling rules light a turn's indicator from `Signalling.turn_lead_m`
    before the junction it is made in; the route alone does not say where that
    starts, the map does.
    """

    def __init__(self, path: Path) -> None:
        xy: dict[str, tuple[float, float]] = {}
        ways: dict[str, list[str]] = {}
        outlines: list[np.ndarray] = []
        relations: list[ET.Element] = []
        for _, element in ET.iterparse(path, events=("end",)):
            if element.tag == "node":
                tags = _osm_tags(element)
                if "local_x" in tags and "local_y" in tags:
                    xy[element.get("id", "")] = (float(tags["local_x"]), float(tags["local_y"]))
                element.clear()
            elif element.tag == "way":
                ways[element.get("id", "")] = [nd.get("ref", "") for nd in element.iter("nd")]
                element.clear()
            elif element.tag == "relation":
                tags = _osm_tags(element)
                if tags.get("type") == "lanelet" and "turn_direction" in tags:
                    relations.append(element)
                else:
                    element.clear()
        for relation in relations:
            members = {m.get("role"): m.get("ref", "") for m in relation.iter("member")}
            try:
                left = [xy[n] for n in ways[members["left"]]]
                right = [xy[n] for n in ways[members["right"]]]
            except KeyError:
                continue  # a lanelet without both bounds, or off the local frame
            # Either bound may be written against the other: the outline that
            # does not cross itself joins the left's end to the nearer end of
            # the right.
            if math.dist(left[-1], right[-1]) > math.dist(left[-1], right[0]):
                right = right[::-1]
            outlines.append(np.array(left + right[::-1], dtype=np.float64))
        self.outlines = outlines
        self.boxes = np.array(
            [[*o.min(axis=0), *o.max(axis=0)] for o in outlines], dtype=np.float64
        ).reshape(-1, 4)

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Whether each ``(N, 2)`` point lies in a junction."""
        inside = np.zeros(len(points), dtype=bool)
        b = self.boxes
        for i, (x, y) in enumerate(points):
            near = np.flatnonzero((b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3]))
            inside[i] = any(_in_polygon(x, y, self.outlines[k]) for k in near)
        return inside

    def span_ahead(self, route_local: np.ndarray) -> _JunctionSpan | None:
        """Where along ``route_local`` (``(N, 2)``, from the ego) the first
        junction starts and ends; ``None`` when it meets none."""
        if len(route_local) < 2:
            return None
        inside = self.inside(route_local)
        hits = np.flatnonzero(inside)
        if not len(hits):
            return None
        first = int(hits[0])
        outside = np.flatnonzero(~inside[first:])
        # The first point out again, or the route's last when it ends inside.
        last = first + int(outside[0]) if len(outside) else len(route_local) - 1
        stations = polyline.arc_lengths(route_local)
        # The entry lies between the last point outside and the first inside:
        # the earlier one, as the indicator should be on by then.
        return _JunctionSpan(float(stations[max(first - 1, 0)]), float(stations[last]))


class _JunctionSpan(NamedTuple):
    """A junction ahead along the route: where it starts and ends, m from
    the ego (``entry_m`` 0 inside it)."""

    entry_m: float
    exit_m: float


def _osm_tags(element: ET.Element) -> dict[str, str]:
    return {t.get("k", ""): t.get("v", "") for t in element.iter("tag")}


def _in_polygon(
    x: float, y: float, outline: np.ndarray, previous: np.ndarray | None = None
) -> bool:
    """Even-odd rule; ``previous`` is each vertex's previous one (the
    outline rolled by one), when it is held already."""
    xs, ys = outline[:, 0], outline[:, 1]
    if previous is None:
        previous = np.roll(outline, 1, axis=0)
    xj, yj = previous[:, 0], previous[:, 1]
    crosses = (ys > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = (xj - xs) * (y - ys) / (yj - ys) + xs
    return bool(np.count_nonzero(crosses & (x < at)) % 2)


@lru_cache(maxsize=4)
def _junctions_of(path: str) -> _Junctions:
    """The junctions of the Lanelet2 map at ``path``, read once."""
    return _Junctions(Path(path))


def _junction_ahead(
    ctx: DriveContext, route: np.ndarray, anchor: Pose | None
) -> _JunctionSpan | None:
    """The next junction along the route (:meth:`_Junctions.span_ahead`),
    when ``ctx.map`` is a Lanelet2 map that can say; ``None`` otherwise.

    A map that cannot be read is logged once and then left alone: the
    signalling rules fall back to where the route starts to swing.
    """
    road = ctx.map
    path = getattr(road, "path", None)
    if road is None or anchor is None or path is None or route.size == 0:
        return None
    if getattr(road, "format", "lanelet2") != "lanelet2":
        return None
    try:
        junctions = _junctions_of(str(path))
    except (OSError, ET.ParseError, ValueError):
        if str(path) not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(str(path))
            logger.warning("cannot read the junctions of %s", path, exc_info=True)
        return None
    return junctions.span_ahead(_route_local(route, anchor))


#: Maps whose junctions could not be read, warned about once.
_UNREADABLE_MAPS: set[str] = set()

#: The manifest of a map set (``carla_driver_interface.hdmap``'s), whose
#: ``stop_lines`` entry names the set's stop-line file.
MANIFEST_FILE = "manifest.json"
#: The stop-line file's version this policy reads (the file's own
#: ``version``): a set holding another is read as having none, with a
#: warning.
STOP_LINES_VERSION = 3
#: The kinds of line the file lists and the core reads (``StopLineKind``):
#: the lines a vehicle stops at that no traffic light governs. The runtime
#: lists no other; a line of another kind is dropped as it is read.
_STOP_LINE_KINDS = frozenset({"stop_sign", "road_marking"})

#: How far, in degrees, the route may run off the way a lanelet a stop line
#: lies across runs and still be on it: junction lanelets overlap, and a
#: route crossing the junction through one runs across the others.
_ALONG_LANELET_DEG = 45.0
#: How far, m, a crossing may lie outside a lanelet's outline and still be on
#: it: a line drawn at a lanelet's end touches the next.
_ON_LANELET_M = 0.1


class _Outline(NamedTuple):
    """A lanelet's outline (``(N, 2)``, ``local`` frame) with what the
    polygon tests ask of it worked out once: the vector from each vertex to
    the next (its edge) and that edge's squared length, and the even-odd
    rule's previous vertex of each."""

    points: np.ndarray
    edges: np.ndarray
    length2: np.ndarray
    previous: np.ndarray

    @classmethod
    def of(cls, points: np.ndarray) -> _Outline:
        edges = np.roll(points, -1, axis=0) - points
        return cls(
            points,
            edges,
            np.einsum("ij,ij->i", edges, edges),
            np.roll(points, 1, axis=0),
        )


class _StopLines:
    """A map set's stop lines no traffic light governs, as autoware_carla_scenario
    lists them (``driver/stop_signs.py`` there): each with its kind, and the
    lanelets it lies across, their outlines and the way each runs, in the
    ``local`` frame. Which lines count and which lanes each stops is the
    runtime's to say -- it lists only the lines a vehicle stops at; the
    policy only finds where its route crosses one on a lanelet it lies
    across."""

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != STOP_LINES_VERSION:
            raise ValueError(
                f"{path} is version {data.get('version')!r}; "
                f"this policy reads version {STOP_LINES_VERSION}"
            )
        lines: list[np.ndarray] = []
        kinds: list[str] = []
        lanes: list[list[tuple[_Outline, float]]] = []
        for entry in data["stop_lines"]:
            if str(entry["kind"]) not in _STOP_LINE_KINDS:
                continue
            points = np.asarray(entry["points"], dtype=np.float64).reshape(-1, 2)
            on = [
                (
                    np.asarray(lanelet["outline"], dtype=np.float64).reshape(-1, 2),
                    float(lanelet["heading_rad"]),
                )
                for lanelet in entry["lanelets"]
            ]
            usable = [
                (_Outline.of(o), h)
                for o, h in on
                if len(o) >= 3 and np.isfinite(o).all() and math.isfinite(h)
            ]
            if len(points) >= 2 and np.isfinite(points).all() and usable:
                lines.append(points)
                kinds.append(str(entry["kind"]))
                lanes.append(usable)
        self.lines = lines
        self.kinds = kinds
        self.lanes = lanes
        self.boxes = np.array(
            [[*line.min(axis=0), *line.max(axis=0)] for line in lines], dtype=np.float64
        ).reshape(-1, 4)

    def crossings(self, route_local: np.ndarray) -> list[dict[str, Any]]:
        """Where ``route_local`` (``(N, 2)``) crosses a stop line on a lanelet
        the line lies across, running along that lanelet, in order along the
        route: ``{"route_m", "position", "kind"}`` each, ``route_m`` from its
        first point, as the core's ``stop_lines`` reads them."""
        if len(route_local) < 2 or not len(self.lines):
            return []
        lo, hi = route_local.min(axis=0), route_local.max(axis=0)
        b = self.boxes
        near = np.flatnonzero(
            (b[:, 0] <= hi[0]) & (lo[0] <= b[:, 2]) & (b[:, 1] <= hi[1]) & (lo[1] <= b[:, 3])
        )
        stations = polyline.arc_lengths(route_local)
        a, d = route_local[:-1], np.diff(route_local, axis=0)
        found: list[dict[str, Any]] = []
        for k in near:
            line = self.lines[k]
            q, e = line[:-1], np.diff(line, axis=0)
            # Route segment i at t, line segment j at u: a + t d = q + u e.
            cross = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
            w = q[None, :, :] - a[:, None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / cross
                u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / cross
            # A crossing at a point of either counts on the segment it starts.
            once = ((t < 1.0) | (np.arange(len(d)) == len(d) - 1)[:, None]) & (
                (u < 1.0) | (np.arange(len(e)) == len(e) - 1)[None, :]
            )
            hit = (cross != 0.0) & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0) & once
            for i, j in zip(*np.nonzero(hit), strict=True):
                ti = float(t[i, j])
                point = a[i] + ti * d[i]
                heading = polyline.segment_heading(a[i], a[i] + d[i])
                if not any(
                    _near_polygon(point, outline, _ON_LANELET_M)
                    and math.degrees(abs(math.remainder(heading - along, math.tau)))
                    <= _ALONG_LANELET_DEG
                    for outline, along in self.lanes[k]
                ):
                    continue
                found.append(
                    {
                        "route_m": float(stations[i] + ti * (stations[i + 1] - stations[i])),
                        "position": [float(point[0]), float(point[1])],
                        "kind": self.kinds[k],
                    }
                )
        found.sort(key=lambda crossing: crossing["route_m"])
        return found


def _near_polygon(point: np.ndarray, outline: _Outline, within_m: float) -> bool:
    """Whether ``point`` lies in ``outline`` or within ``within_m`` of its edge."""
    if _in_polygon(float(point[0]), float(point[1]), outline.points, outline.previous):
        return True
    p, d, length2 = outline.points, outline.edges, outline.length2
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.clip(np.einsum("ij,ij->i", point - p, d) / length2, 0.0, 1.0)
    s = np.where(length2 > 0.0, s, 0.0)
    return bool(np.min(np.linalg.norm(p + s[:, None] * d - point, axis=1)) <= within_m)


@lru_cache(maxsize=4)
def _stop_lines_of(path: str, _mtime_ns: int) -> _StopLines:
    """The stop lines of the map set file at ``path``, read once a version."""
    return _StopLines(Path(path))


@lru_cache(maxsize=16)
def _listed_stop_lines(directory: str, _manifest_mtime_ns: int) -> Path | None:
    """The stop-line file the manifest of the set at ``directory`` lists,
    ``None`` when it lists none: read once a version of the manifest. The
    file says its own version (:class:`_StopLines`)."""
    path = Path(directory)
    manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    entry = manifest.get("stop_lines")
    if entry is None:
        return None
    return path / str(entry["path"])


def _stop_lines_file(directory: Path) -> Path | None:
    """:func:`_listed_stop_lines` of the set at ``directory``, its manifest
    parsed again only when it changes, not every step."""
    manifest = directory / MANIFEST_FILE
    return _listed_stop_lines(str(directory), manifest.stat().st_mtime_ns)


def _route_local(route: np.ndarray, anchor: Pose) -> np.ndarray:
    """The route (``(N, 3)``, rig frame) in the map's ``local`` frame, ``(N, 2)``."""
    return anchor.transform_points(route.reshape(-1, 3))[:, :2]


def _stop_lines_ahead(
    ctx: DriveContext, route: np.ndarray, anchor: Pose | None
) -> list[dict[str, Any]]:
    """The stop lines no light governs that the route crosses, in order
    along it, as the core's ``stop_lines`` reads them (the core picks the one
    ahead of the ego), when ``ctx.map``'s set lists its stop lines; empty
    otherwise.

    A list that cannot be read is logged once and then left alone.
    """
    directory = getattr(ctx.map, "directory", None)
    if directory is None or anchor is None or route.size == 0:
        return []
    try:
        path = _stop_lines_file(Path(directory))
        if path is None:
            return []
        lines = _stop_lines_of(str(path), path.stat().st_mtime_ns)
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError) as error:
        key = str(Path(directory) / MANIFEST_FILE)
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning("cannot read the stop lines of %s: %s", directory, error)
        return []
    # Every step: the runtime sends a rolling window of the route in the rig
    # frame, which moves with the vehicle, so a crossing found on one step's
    # route is seldom asked of the same route again.
    return lines.crossings(_route_local(route, anchor))


#: The crosswalk file's version this policy reads (the file's own
#: ``version``): a set holding another is read as having none, with a
#: warning.
CROSSWALKS_VERSION = 1


class _Crosswalks:
    """A map set's crosswalks, as autoware_carla_scenario lists them
    (``driver/crosswalks.py`` there): each Lanelet2 ``subtype=crosswalk``
    lanelet with its id and its two bounds, in the ``local`` frame. The
    bounds run the way a pedestrian walks across, so the crosswalk's ends --
    where one steps onto it from the kerb -- join their first points and
    their last. Each may say too which stretch of it lies over the road
    (``road_m``: from and to, along it from the middle of its first end),
    over any road lanelet of the map; where the file does not, the map set's
    ``drivable_extent`` is asked (:meth:`road_ends`)."""

    def __init__(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != CROSSWALKS_VERSION:
            raise ValueError(
                f"{path} is version {data.get('version')!r}; "
                f"this policy reads version {CROSSWALKS_VERSION}"
            )
        self.ids: list[int] = []
        self.outlines: list[np.ndarray] = []
        self.ends: list[list[list[list[float]]]] = []
        stretches: list[Any] = []
        for entry in data["crosswalks"]:
            left = np.asarray(entry["left"], dtype=np.float64).reshape(-1, 2)
            right = np.asarray(entry["right"], dtype=np.float64).reshape(-1, 2)
            if len(left) < 2 or len(right) < 2:
                continue
            if not (np.isfinite(left).all() and np.isfinite(right).all()):
                continue
            self.ids.append(int(entry["id"]))
            stretches.append(entry.get("road_m"))
            self.outlines.append(np.concatenate([left, right[::-1]]))
            self.ends.append(
                [
                    [left[0].tolist(), right[0].tolist()],
                    [left[-1].tolist(), right[-1].tolist()],
                ]
            )
        self.boxes = np.array(
            [[*o.min(axis=0), *o.max(axis=0)] for o in self.outlines], dtype=np.float64
        ).reshape(-1, 4)
        #: Where the road's edges cross each crosswalk, by index: from the
        #: file's ``road_m``, else once asked of the map (``None``: it cannot
        #: tell).
        self._on_road: dict[int, list[list[list[float]]] | None] = {}
        for k, stretch in enumerate(stretches):
            if stretch is None:
                continue
            s0, s1 = (float(v) for v in stretch)
            if math.isfinite(s0) and math.isfinite(s1) and s0 <= s1:
                self._on_road[k] = self._shifted(k, s0, s1)

    def _shifted(self, k: int, s0: float, s1: float) -> list[list[list[float]]]:
        """Crosswalk ``k``'s ends moved along it to ``s0`` and ``s1`` from the
        middle of its first end, no further than the ends themselves."""
        (a0, b0), (a1, b1) = (np.asarray(end, dtype=np.float64) for end in self.ends[k])
        m0, m1 = 0.5 * (a0 + b0), 0.5 * (a1 + b1)
        length = float(np.linalg.norm(m1 - m0))
        u = (m1 - m0) / length if length > 0.0 else np.zeros(2)
        s0 = min(max(s0, 0.0), length)
        back = length - min(max(s1, s0), length)
        return [
            [(a0 + s0 * u).tolist(), (b0 + s0 * u).tolist()],
            [(a1 - back * u).tolist(), (b1 - back * u).tolist()],
        ]

    def road_ends(self, k: int, point: np.ndarray, road: Any) -> list[list[list[float]]] | None:
        """Where the road's edges cross crosswalk ``k``, as segments across
        it like its ends: a crosswalk is often drawn onto the pavement past
        the kerb, and only its stretch over the road is the crosswalk a
        pedestrian is on; the rest is where one waits. The file's
        ``road_m`` where it says, which covers every road lanelet of the map
        under the crosswalk; else found from ``road.drivable_extent`` (the
        map set's: the stretch of road the route is on), measured along the
        crosswalk from where the route crosses it (``point``), the outline's
        ends moved along it to the road's edges -- no further than the ends.
        ``None`` where the map cannot tell."""
        if k in self._on_road:
            return self._on_road[k]
        extent = getattr(road, "drivable_extent", None)
        if extent is None:
            return None
        (a0, b0), (a1, b1) = (np.asarray(end, dtype=np.float64) for end in self.ends[k])
        m0, m1 = 0.5 * (a0 + b0), 0.5 * (a1 + b1)
        length = float(np.linalg.norm(m1 - m0))
        if not length > 0.0:
            return None
        u = (m1 - m0) / length
        t = float(np.clip(np.dot(np.asarray(point, dtype=np.float64) - m0, u), 0.0, length))
        # Square to this heading is along the crosswalk, from end 0 to end 1.
        heading = math.atan2(float(u[1]), float(u[0])) - math.pi / 2.0
        on_road: list[list[list[float]]] | None = None
        try:
            left, right = extent(
                (m0 + t * u)[None, :], np.array([heading], dtype=np.float64), length + 1.0
            )
            towards_1, towards_0 = float(np.asarray(left)[0]), float(np.asarray(right)[0])
        except Exception as error:  # noqa: BLE001 -- the outline's ends will do
            logger.debug("cannot say where the road crosses crosswalk %s: %s", self.ids[k], error)
        else:
            if (
                math.isfinite(towards_0)
                and math.isfinite(towards_1)
                and (towards_0 > 0.0 or towards_1 > 0.0)
            ):
                on_road = self._shifted(k, t - towards_0, t + towards_1)
        self._on_road[k] = on_road
        return on_road

    def crossings(self, route_local: np.ndarray, road: Any = None) -> list[dict[str, Any]]:
        """Where ``route_local`` (``(N, 2)``) enters each crosswalk it
        crosses, in order along the route: ``{"id", "route_m", "position",
        "outline", "ends"}`` each, ``route_m`` from its first point, as the
        core's ``crosswalks`` reads them. A route that starts on one enters
        it at its first point. With ``road`` (the map set), each says too
        where the road's edges cross it (``"road_ends"``, :meth:`road_ends`)."""
        if len(route_local) < 2 or not len(self.outlines):
            return []
        lo, hi = route_local.min(axis=0), route_local.max(axis=0)
        b = self.boxes
        near = np.flatnonzero(
            (b[:, 0] <= hi[0]) & (lo[0] <= b[:, 2]) & (b[:, 1] <= hi[1]) & (lo[1] <= b[:, 3])
        )
        stations = polyline.arc_lengths(route_local)
        a, d = route_local[:-1], np.diff(route_local, axis=0)
        found: list[dict[str, Any]] = []
        for k in near:
            outline = self.outlines[k]
            if _in_polygon(float(route_local[0, 0]), float(route_local[0, 1]), outline):
                entry_m, point = 0.0, route_local[0]
            else:
                q = outline
                e = np.roll(outline, -1, axis=0) - outline
                # Route segment i at t, outline edge j at u: a + t d = q + u e.
                cross = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
                w = q[None, :, :] - a[:, None, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    t = (w[..., 0] * e[None, :, 1] - w[..., 1] * e[None, :, 0]) / cross
                    u = (w[..., 0] * d[:, None, 1] - w[..., 1] * d[:, None, 0]) / cross
                hit = (cross != 0.0) & (t >= 0.0) & (t <= 1.0) & (u >= 0.0) & (u <= 1.0)
                if not hit.any():
                    continue
                i, j = np.nonzero(hit)
                along = stations[i] + t[i, j] * (stations[i + 1] - stations[i])
                first = int(np.argmin(along))
                entry_m = float(along[first])
                point = a[i[first]] + t[i[first], j[first]] * d[i[first]]
            found.append(
                {
                    "id": self.ids[k],
                    "route_m": entry_m,
                    "position": [float(point[0]), float(point[1])],
                    "outline": outline.tolist(),
                    "ends": self.ends[k],
                }
            )
            on_road = None if road is None else self.road_ends(k, point, road)
            if on_road is not None:
                found[-1]["road_ends"] = on_road
        found.sort(key=lambda crossing: crossing["route_m"])
        return found


@lru_cache(maxsize=4)
def _crosswalks_of(path: str, _mtime_ns: int) -> _Crosswalks:
    """The crosswalks of the map set file at ``path``, read once a version."""
    return _Crosswalks(Path(path))


@lru_cache(maxsize=16)
def _listed_crosswalks(directory: str, _manifest_mtime_ns: int) -> Path | None:
    """The crosswalk file the manifest of the set at ``directory`` lists
    (``"crosswalks"``), ``None`` when it lists none: read once a version of
    the manifest. The file says its own version (:class:`_Crosswalks`)."""
    path = Path(directory)
    manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    entry = manifest.get("crosswalks")
    if entry is None:
        return None
    return path / str(entry["path"])


def _crosswalks_ahead(
    ctx: DriveContext, route: np.ndarray, anchor: Pose | None
) -> list[dict[str, Any]]:
    """The crosswalks the route crosses, in order along it, as the core's
    ``crosswalks`` reads them (the core picks the one to yield at), when
    ``ctx.map``'s set lists its crosswalks; empty otherwise.

    A list that cannot be read is logged once and then left alone.
    """
    directory = getattr(ctx.map, "directory", None)
    if directory is None or anchor is None or route.size == 0:
        return []
    try:
        manifest = Path(directory) / MANIFEST_FILE
        path = _listed_crosswalks(str(directory), manifest.stat().st_mtime_ns)
        if path is None:
            return []
        crosswalks = _crosswalks_of(str(path), path.stat().st_mtime_ns)
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError) as error:
        key = f"{Path(directory) / MANIFEST_FILE} crosswalks"
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning("cannot read the crosswalks of %s: %s", directory, error)
        return []
    return crosswalks.crossings(_route_local(route, anchor), ctx.map)


class EgoPolicy(BaseDriver):
    """Drive by maximising the robustness of an STL specification.

    Every step: read the world, search plan space for the trajectory that
    satisfies the specification with the most room to spare, and drive it.  If
    no plan satisfies the rules marked ``hard``, brake instead.
    """

    name = "stl_ego"
    #: No camera is used -- the specification is written over kinematics and
    #: the runtime's ground truth, not over pixels. Keeping this at 1 stops
    #: the service retaining frames nothing will read.
    frame_history_length = 1
    #: How many sessions' step-to-step memory is kept. Each is one core
    #: driver, dropped when its session closes; the cap only bounds sessions
    #: that never close (a runtime that died mid-rollout, or a ``drive`` that
    #: raced its own ``close_session``). The least recently driven goes first,
    #: so a live session loses its memory -- and plans its next step as a
    #: session's first -- only after this many others have stepped since it
    #: last did.
    max_remembered_rollouts = 256

    def __init__(
        self,
        cruise_speed_mps: float | None = None,
        config: STLDriverConfig | Mapping[str, Any] | None = None,
        rules: RuleSet | None = None,
        signalling_rules: RuleSet | None = None,
        passing_rules: RuleSet | None = None,
    ) -> None:
        # Every argument has a default, so `load_policy` can build the policy
        # from its spec alone (`driver.policy=stl_driver.policy:warmed_up_policy`).
        # `cruise_speed_mps` defaults to None rather than a speed because a
        # loader passes it only when asked to, and its absence has to mean
        # "whatever the config says" rather than "8 m/s".
        # A mapping is a settings file's (`config_from_mapping`): the fields it
        # names changed from the defaults, so a runtime can pass it as is.
        if isinstance(config, Mapping):
            base = config_from_mapping(config)
        else:
            base = config or STLDriverConfig()
        if cruise_speed_mps is None:
            self.config = base
        elif isinstance(cruise_speed_mps, str | bool):
            # `float` would read "5" or "nan" from a settings file as a
            # number, and a bool as 0 or 1: a speed is a number.
            raise ValueError(f"cruise_speed_mps must be a number, got {cruise_speed_mps!r}")
        else:
            self.config = replace(base, cruise_speed_mps=float(cruise_speed_mps))

        # The specification is `stl_driver.rules`' unless the caller supplies
        # another; the core validates either against this config's horizons.
        self.rules = rules or RuleSet(build_rules(self.config))
        # When to signal a turn (STL over the route ahead) and when to go round
        # a stopped vehicle (STL over the recent past): replaceable the same way.
        self.signalling_rules = signalling_rules or RuleSet(build_signalling_rules(self.config))
        self.passing_rules = passing_rules or RuleSet(build_passing_rules(self.config))
        self._driver_args = (
            config_to_json(self.config),
            self.rules.to_json(),
            self.signalling_rules.to_json(),
            self.passing_rules.to_json(),
        )
        # Built once here so that a rule that does not fit the horizon is
        # refused at construction, not at the first session.
        self._new_driver()

        # Step-to-step memory by session uuid: one core driver each, least
        # recently driven first. The lock guards the map only; a driver
        # guards its own state, and a step releases the GIL, so sessions on
        # concurrent gRPC handler threads plan in parallel.
        self._rollouts: OrderedDict[str, _core.Driver] = OrderedDict()
        self._rollouts_lock = threading.Lock()
        self._actor_readings = _ActorReadingLog()

    def _new_driver(self) -> _core.Driver:
        """A core driver for one session, with this policy's config and rules."""
        return _core.Driver(*self._driver_args)

    # -- session hooks -----------------------------------------------------

    def on_session_start(self, session: SessionState) -> None:
        """Reset this rollout's state, and only this session's: others the
        service is driving keep theirs."""
        driver = self._new_driver()
        with self._rollouts_lock:
            self._rollouts.pop(session.uuid, None)
            self._remember(session.uuid, driver)

    def on_session_close(self, session: SessionState) -> None:
        """Forget this rollout's state, and only this one's."""
        with self._rollouts_lock:
            self._rollouts.pop(session.uuid, None)

    def _memory(self, uuid: str) -> _core.Driver:
        """The core driver -- the step-to-step memory -- of session ``uuid``,
        made on first use.

        A session the policy was never told about -- driven without
        `on_session_start`, or after a cap eviction -- starts with an empty
        memory, as at the start of a session.
        """
        with self._rollouts_lock:
            driver = self._rollouts.get(uuid)
            if driver is not None:
                self._rollouts.move_to_end(uuid)
                return driver
        fresh = self._new_driver()
        with self._rollouts_lock:
            # Another thread may have made one meanwhile; the first one wins.
            driver = self._rollouts.get(uuid)
            if driver is None:
                return self._remember(uuid, fresh)
            self._rollouts.move_to_end(uuid)
            return driver

    def _remember(self, uuid: str, driver: _core.Driver) -> _core.Driver:
        """Store ``driver`` as the most recent, dropping the oldest over the cap.

        Called under `_rollouts_lock`.
        """
        self._rollouts[uuid] = driver
        while len(self._rollouts) > max(1, self.max_remembered_rollouts):
            self._rollouts.popitem(last=False)
        return driver

    def warm_up(self) -> None:
        """Plan one step on a straight road, on a driver of its own.

        There is nothing to compile any more -- the search is native code --
        so this costs a few milliseconds. It is kept because loaders call it
        (:func:`warmed_up_policy`, the CLI), and because a step that fails
        here is logged with its traceback before the first real one fails the
        same way.
        """
        straight = [[x, 0.0, 0.0] for x in np.arange(0.0, 260.0, 2.0).tolist()]
        try:
            self._new_driver().step(
                json.dumps(
                    {
                        "time_now_us": 0,
                        "route": straight,
                        "anchor": {"position": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
                        "speed_mps": 5.0,
                        "accel_mps2": 0.0,
                    },
                    allow_nan=False,
                )
            )
        except Exception:  # noqa: BLE001
            # A failed warm-up must never stop a session from starting, but it
            # is logged: whatever broke it is likely to break the first step
            # too, and the traceback is worth having before that.
            logger.warning("warm-up failed; the first step pays for it", exc_info=True)

    # -- the step ----------------------------------------------------------

    def drive(self, ctx: DriveContext) -> DriveResult:
        session = ctx.session
        # This rollout's driver, held for the whole step: should the session
        # close meanwhile, the step finishes on it and it is dropped with it.
        driver = self._memory(session.uuid)
        # Hold the lock only for the snapshot: gRPC handler threads write to
        # the session concurrently, but the search must not block them.
        with session.lock:
            route = np.asarray(session.route_waypoints_in_rig, dtype=np.float64)
            anchor = session.latest_pose()
            speed_mps = float(session.speed_mps())
            state = session.latest_dynamic_state()
            accel_mps2 = float(state.linear_acceleration.x) if state is not None else None

        notes: list[str] = []
        step_input = _step_input(ctx, route, anchor, speed_mps, accel_mps2, notes)
        if notes:
            self._actor_readings.record(notes)
        junction = _junction_ahead(ctx, route, anchor)
        if junction is not None:
            step_input["junction_ahead_m"] = junction.entry_m
            step_input["junction_exit_m"] = junction.exit_m
        stop_lines = _stop_lines_ahead(ctx, route, anchor)
        if stop_lines:
            step_input["stop_lines"] = stop_lines
        crosswalks = _crosswalks_ahead(ctx, route, anchor)
        if crosswalks:
            step_input["crosswalks"] = crosswalks
        road = None if ctx.map is None else _RoadQuery(ctx.map)
        unreadable_before = road is not None and driver.road_unreadable
        # `allow_nan=False`: a non-finite number would be written as a bare
        # `NaN`/`Infinity` token, which the core refuses with only a column
        # number to go on (#3626). Every reading is checked above; should one
        # slip through, this fails naming the cause instead.
        output = json.loads(driver.step(json.dumps(step_input, allow_nan=False), road))
        if road is not None and road.error is not None and not unreadable_before:
            logger.warning(
                "the map cannot say where the road is; lateral offsets are driven as asked",
                exc_info=road.error,
            )
        return _drive_result(output)


def _number(value: Any) -> float:
    """A debug scalar as the core writes it: a number, or ``"inf"``/``"nan"``."""
    return float(value)


class _ActorReadingLog:
    """Warns of actors with a non-finite reading -- dropped, or read with a
    substitute -- at most once every :data:`ACTOR_READING_WARNING_INTERVAL_S`,
    counting those in between."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._last_warning_s: float | None = None
        self._unreported = 0

    def record(self, notes: list[str]) -> None:
        now_s = time.monotonic()
        with self._lock:
            self._unreported += len(notes)
            if (
                self._last_warning_s is not None
                and now_s - self._last_warning_s < ACTOR_READING_WARNING_INTERVAL_S
            ):
                return
            count, self._unreported = self._unreported, 0
            self._last_warning_s = now_s
        logger.warning(
            "%d non-finite actor reading(s), counted over the steps since the "
            "previous such warning (at most one every %.0f s); this step: %s",
            count,
            ACTOR_READING_WARNING_INTERVAL_S,
            "; ".join(notes),
        )


def _step_input(
    ctx: DriveContext,
    route: np.ndarray,
    anchor: Pose | None,
    speed_mps: float,
    accel_mps2: float | None,
    actor_notes: list[str] | None = None,
) -> dict[str, Any]:
    """What the core's step reads (``StepInput``, ``core/README.md``), from a
    ``DriveContext`` and the session snapshot.

    A route waypoint or an anchor that is not finite is refused with a
    ``ValueError`` naming it: there is no plan to make without them, and
    dropping or moving a waypoint would silently change the route. An actor
    with a non-finite reading is dropped or read with a substitute
    (:func:`_actor`), described in ``actor_notes``.
    """
    data = ctx.renderer_data
    route = route.reshape(-1, 3) if route.size else route.reshape(0, 3)
    bad_rows = np.flatnonzero(~np.isfinite(route).all(axis=1))
    if bad_rows.size:
        index = int(bad_rows[0])
        raise ValueError(
            f"step input: route waypoint {index} of {len(route)} is not finite: "
            f"{route[index].tolist()} ({bad_rows.size} such waypoint(s))"
        )
    if anchor is not None:
        for field, values in (
            ("position", anchor.position),
            ("quat_xyzw", anchor.quat_xyzw),
        ):
            if not np.isfinite(values).all():
                raise ValueError(
                    f"step input: the anchor (the ego's latest pose) {field} is not finite: "
                    f"{np.asarray(values).tolist()}"
                )
    step: dict[str, Any] = {
        "time_now_us": int(ctx.time_now_us),
        "route": route.tolist(),
        "anchor": None
        if anchor is None
        else {
            "position": anchor.position.tolist(),
            "quat_xyzw": anchor.quat_xyzw.tolist(),
        },
        "speed_mps": _finite_or(speed_mps, 0.0),
        "accel_mps2": None if accel_mps2 is None else _text_if_not_finite(accel_mps2),
    }
    if data is not None:
        converted = (_actor(actor, actor_notes) for actor in data.actors)
        step["actors"] = [actor for actor in converted if actor is not None]
        step["traffic_light"] = {
            "state": TrafficLightState.Name(data.ego_traffic_light).removeprefix(
                "TRAFFIC_LIGHT_STATE_"
            ),
            "distance_m": _finite_or(float(data.ego_traffic_light_distance_m), -1.0),
        }
        step["speed_limit_mps"] = _finite_or(float(data.speed_limit_mps), 0.0)
        step["velocity_limit_mps"] = _velocity_limit_mps(data)
        step["lateral_offset_m"] = _finite_or(float(getattr(data, "lateral_offset_m", 0.0)), 0.0)
    return step


def _finite_or(value: float, fallback: float) -> float:
    return value if math.isfinite(value) else fallback


def _text_if_not_finite(value: float) -> float | str:
    if math.isfinite(value):
        return value
    return "nan" if math.isnan(value) else ("inf" if value > 0.0 else "-inf")


def _velocity_limit_mps(data: CarlaRendererData) -> float | None:
    """The velocity limit the runtime set for the ego, or ``None`` for none.

    ``CarlaRendererData.velocity_limit_mps``, read by presence: 0 is a limit
    (stand still), unset is none -- as it is from a runtime too old to send it.
    """
    if "velocity_limit_mps" not in type(data).DESCRIPTOR.fields_by_name:
        return None
    if not data.HasField("velocity_limit_mps"):
        return None
    value = float(data.velocity_limit_mps)
    return value if math.isfinite(value) else None


def _actor(actor: Any, notes: list[str] | None = None) -> dict[str, Any] | None:
    """An actor as the core reads it, or ``None`` when it cannot be placed.

    Only a non-finite position drops the actor: without it there is nowhere
    to put it. Anything else is substituted, so a parked car with a broken
    reading is still an obstacle:

    - a non-finite velocity is read as zero -- the whole vector, since one
      bad component leaves its direction unknown;
    - a non-finite size component as :data:`FALLBACK_ACTOR_SIZE_M`'s;
    - a non-finite quaternion as the identity, with a footprint that covers
      the actor at any heading: a square whose side is the diagonal of its
      size (after any size fallback). ``heading_unknown`` tells the core the
      identity is a stand-in, so the passing rules never read the actor as
      lying along the lane, and so never as parked and passable.

    Each drop or substitution is described in ``notes``, one per reading.

    The readings are the protocol's ``float`` (float32) fields, so a value
    the runtime set beyond float32's range already reads back infinite here.
    """
    pose = actor.pose_local_to_aabb
    velocity = actor.dynamic_state.linear_velocity
    position = [pose.vec.x, pose.vec.y, pose.vec.z]
    quat_xyzw = [pose.quat.x, pose.quat.y, pose.quat.z, pose.quat.w]
    velocity_mps = [velocity.x, velocity.y, velocity.z]
    size_m = [actor.aabb.size_x, actor.aabb.size_y]
    name = f"actor {actor.track_id!r} ({actor.type_id})"

    def finite(values: list[float]) -> bool:
        return all(math.isfinite(value) for value in values)

    if not finite(position):
        if notes is not None:
            notes.append(f"{name} dropped: position {position}")
        return None
    if not finite(velocity_mps):
        if notes is not None:
            notes.append(f"{name} velocity_mps {velocity_mps} read as zero")
        velocity_mps = [0.0, 0.0, 0.0]
    if not finite(size_m):
        substitute = [
            value if math.isfinite(value) else fallback
            for value, fallback in zip(size_m, FALLBACK_ACTOR_SIZE_M, strict=True)
        ]
        if notes is not None:
            notes.append(f"{name} size_m {size_m} read as {substitute}")
        size_m = substitute
    heading_unknown = not finite(quat_xyzw)
    if heading_unknown:
        side = math.hypot(size_m[0], size_m[1])
        if notes is not None:
            notes.append(
                f"{name} quat_xyzw {quat_xyzw} read as the identity, "
                f"size_m {size_m} as a {side:.2f} m square covering any heading"
            )
        quat_xyzw = [0.0, 0.0, 0.0, 1.0]
        size_m = [side, side]
    read = {
        "pose": {"position": position, "quat_xyzw": quat_xyzw},
        "velocity_mps": velocity_mps,
        "size_m": size_m,
        "heading_unknown": heading_unknown,
    }
    # A pedestrian, which `yield_at_crosswalk` gives way to: the runtime
    # tells road users apart by their `type_id`'s prefix.
    if str(actor.type_id).startswith("walker."):
        read["pedestrian"] = True
    return read


def _trajectory(points: list[dict[str, Any]]) -> Trajectory:
    """A plan as the core writes it, as a rig-frame trajectory."""
    if not points:
        return Trajectory.empty()
    yaws = np.array([point["yaw"] for point in points], dtype=np.float64)
    quats = np.zeros((len(points), 4))
    quats[:, 2] = np.sin(yaws / 2.0)
    quats[:, 3] = np.cos(yaws / 2.0)
    return Trajectory(
        [int(point["timestamp_us"]) for point in points],
        [
            Pose(np.array([point["x"], point["y"], 0.0]), quat)
            for point, quat in zip(points, quats, strict=True)
        ],
    )


def _drive_result(output: Mapping[str, Any]) -> DriveResult:
    return DriveResult(
        trajectory_in_rig=_trajectory(output["trajectory"]),
        debug_scalars={name: _number(value) for name, value in output["debug_scalars"].items()},
        sampled_trajectories_in_rig=[
            _trajectory(points) for points in output.get("sampled_trajectories", [])
        ],
        turn_indicator=TurnIndicator[output["turn_indicator"]],
    )


def warmed_up_policy(**kwargs: Any) -> EgoPolicy:
    """An :class:`EgoPolicy` built from ``kwargs``, warmed up before it is returned.

    The spec to load it by in a runtime's own process
    (``driver.policy=stl_driver.policy:warmed_up_policy`` in
    autoware_carla_scenario). With the native core the warm-up is one step of
    a few milliseconds; ``stl_driver.policy:EgoPolicy`` loads as quickly.
    """
    policy = EgoPolicy(**kwargs)
    policy.warm_up()
    return policy
