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
from carla_driver_interface.protocol import (
    CarlaRendererData,
    TrafficLightArrow,
    TrafficLightState,
)

from stl_driver import _core
from stl_driver.config import (
    ACCEL_TRACKING_ERROR_MPS2,
    ACTUATION_LAG_S,
    EGO_TRACKING_ERROR_M,
    Steering,
    STLDriverConfig,
    config_from_mapping,
    config_to_json,
)
from stl_driver.lane_paths import LanePaths, RouteLanes
from stl_driver.lanelet2_osm import Osm, read_osm
from stl_driver.profile import NO_TIMER, profiler_from_env
from stl_driver.rules import build_passing_rules, build_rules, build_signalling_rules
from stl_driver.stl import RuleSet
from stl_driver.stop_lines import (
    UNSIGNALISED_KINDS,
    _BoxGrid,
    _Graph,
    _Map,
    unsignalled_stop_lines,
)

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

#: CARLA's bicycles: the vehicle blueprints whose ``base_type`` is
#: ``bicycle`` (autoware_carla_scenario's ``CARLA_BICYCLE_BLUEPRINTS``). The
#: runtime reports an actor's blueprint, not its ``base_type``, so a cyclist
#: is told by these. `yield_at_crosswalk` gives way to them as to a pedestrian.
CARLA_BICYCLE_BLUEPRINTS = frozenset(
    {"vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets"}
)

#: CARLA's motorcycles: the vehicle blueprints whose ``base_type`` is
#: ``motorcycle``, the CARLA 1.0 library's and the 0.9.x names it keeps
#: (mini-carla's ``--legacy-blueprints``). With the bicycles they are the
#: two-wheelers a hook gives way to: one going straight on along the kerb
#: side of a turn (Road Traffic Act arts. 34 and 37), #4325.
CARLA_MOTORCYCLE_BLUEPRINTS = frozenset(
    {
        "vehicle.harley-davidson.low_rider",
        "vehicle.yamaha.yzf",
        "vehicle.kawasaki.ninja",
        "vehicle.vespa.zx125",
    }
)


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

    def __init__(self, osm: Osm) -> None:
        xy = osm.xy
        lines = [refs for refs, tags in osm.ways.values() if tags.get("type") in _BARRIER_TYPES]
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
    return _Barriers(read_osm(path))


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
    """A Lanelet2 map's junctions: the outlines of its junction lanelets, in
    the map's ``local`` frame (``local_x``/``local_y``) -- those with a
    ``turn_direction`` tag (the Autoware convention for the lanes through an
    intersection), but for the approach lanes before one that carry it for the
    blinker: a turn pocket and the flare leading into it
    (:meth:`~stl_driver.stop_lines._Graph.is_junction`, #3083).

    The signalling rules light a turn's indicator from `Signalling.turn_lead_m`
    before the junction it is made in; the route alone does not say where that
    starts, the map does.
    """

    def __init__(self, osm: Osm) -> None:
        xy, ways = osm.xy, osm.ways
        outlines: list[np.ndarray] = []
        turns: list[str] = []
        ends: list[np.ndarray] = []
        approach = _approach_lanes(osm)
        for relation in osm.relations:
            tags = relation.tags
            if tags.get("type") != "lanelet" or "turn_direction" not in tags:
                continue
            if int(relation.id) in approach:
                continue
            members = {role: ref for _, ref, role in relation.members}
            try:
                left = [xy[n] for n in ways[members["left"]][0]]
                right = [xy[n] for n in ways[members["right"]][0]]
            except KeyError:
                continue  # a lanelet without both bounds, or off the local frame
            # Either bound may be written against the other: the outline that
            # does not cross itself joins the left's end to the nearer end of
            # the right.
            if math.dist(left[-1], right[-1]) > math.dist(left[-1], right[0]):
                right = right[::-1]
            outlines.append(np.array(left + right[::-1], dtype=np.float64))
            turns.append(tags["turn_direction"])
            # The edges a vehicle crosses into it and out of it: the left
            # bound runs the way traffic does.
            ends.append(np.array([[left[0], right[0]], [left[-1], right[-1]]], dtype=np.float64))
        self.outlines = outlines
        self.turns = turns
        self.ends = ends
        self.boxes = np.array(
            [[*o.min(axis=0), *o.max(axis=0)] for o in outlines], dtype=np.float64
        ).reshape(-1, 4)
        self._grid = _BoxGrid(self.boxes)
        self._even_odd = [_EvenOdd(o) for o in outlines]
        # `inside`, in the core: `_even_odd`'s arithmetic, without a numpy
        # call per junction lanelet per point.
        self._index = _core.EvenOddIndex(
            [o.tolist() for o in outlines],
            [np.roll(o, 1, axis=0).tolist() for o in outlines],
            self.boxes.tolist(),
        )

    def inside(self, points: np.ndarray) -> np.ndarray:
        """Whether each ``(N, 2)`` point lies in a junction."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return np.array(self._index.inside_each(points.tolist()), dtype=bool)

    def inside_numpy(self, points: np.ndarray) -> np.ndarray:
        """:meth:`inside`, in numpy: what the core's lookup is checked against."""
        inside = np.zeros(len(points), dtype=bool)
        for i, (x, y) in enumerate(points):
            inside[i] = any(self._even_odd[k](x, y) for k in self._grid.holding(x, y))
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
        turn = self._turn_through(route_local, first, last) if len(outside) else None
        return _JunctionSpan(float(stations[max(first - 1, 0)]), float(stations[last]), turn)

    def _turn_through(self, route_local: np.ndarray, first: int, last: int) -> str | None:
        """The turn the map tags the route's way through the junction it
        crosses from point ``first`` to ``last``: ``straight`` when every
        junction lanelet it runs along is tagged straight, else the one other
        tag they carry; ``None`` when they turn both ways or it runs along
        none whole.

        A lanelet the route runs along is one it crosses into, over the edge
        between its bounds' first points (or starts in), and out of, over
        the edge between their last: a lanelet it only cuts across, or that
        branches off the same edge another way, is not.
        """
        part = route_local[max(first - 1, 0) : last + 1]
        lo, hi = part.min(axis=0), part.max(axis=0)
        b = self.boxes
        near = np.flatnonzero(
            (b[:, 0] <= hi[0]) & (lo[0] <= b[:, 2]) & (b[:, 1] <= hi[1]) & (lo[1] <= b[:, 3])
        )
        along: set[str] = set()
        for k in near:
            entry, exit_ = self.ends[k]
            if not _crosses(part, exit_):
                continue
            if _crosses(part, entry) or (
                first == 0 and _in_polygon(*route_local[0], self.outlines[k])
            ):
                along.add(self.turns[k])
        if not along:
            return None
        turns = along - {"straight"}
        if not turns:
            return "straight"
        return turns.pop() if len(turns) == 1 else None


class _JunctionSpan(NamedTuple):
    """A junction ahead along the route: where it starts and ends, m from
    the ego (``entry_m`` 0 inside it)."""

    entry_m: float
    exit_m: float
    #: The turn the map tags the route's way through it (``left``,
    #: ``right``, ``straight``), when it says one.
    turn: str | None = None


def _crosses(path: np.ndarray, edge: np.ndarray) -> bool:
    """Whether the polyline ``path`` (``(N, 2)``) meets the segment ``edge``
    (``(2, 2)``), its ends included."""
    a, b = path[:-1], path[1:]
    c, d = edge

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    d1, d2 = side(c, d, a), side(c, d, b)
    d3, d4 = side(a, b, c), side(a, b, d)
    return bool(np.any((d1 * d2 <= 0.0) & (d3 * d4 <= 0.0) & ~((d1 == 0) & (d2 == 0))))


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


class _EvenOdd:
    """:func:`_in_polygon` of one outline (``(N, 2)``), with what it asks of
    the outline worked out once, for the many points a route asks it of: the
    same arithmetic on the same numbers, so the same answer."""

    __slots__ = ("_dx", "_dy", "_xs", "_yj", "_ys")

    def __init__(self, outline: np.ndarray, previous: np.ndarray | None = None) -> None:
        if previous is None:
            previous = np.roll(outline, 1, axis=0)
        self._xs, self._ys = outline[:, 0].copy(), outline[:, 1].copy()
        self._yj = previous[:, 1].copy()
        self._dx = previous[:, 0] - outline[:, 0]
        self._dy = previous[:, 1] - outline[:, 1]

    def __call__(self, x: float, y: float) -> bool:
        ys = self._ys
        crosses = (ys > y) != (self._yj > y)
        if not crosses.any():
            return False
        with np.errstate(divide="ignore", invalid="ignore"):
            at = self._dx * (y - ys) / self._dy + self._xs
        return bool(np.count_nonzero(crosses & (x < at)) % 2)


def _in_polygon_each(points: np.ndarray, outline: np.ndarray) -> np.ndarray:
    """:func:`_in_polygon` of each ``(N, 2)`` point, at once."""
    xs, ys = outline[None, :, 0], outline[None, :, 1]
    previous = np.roll(outline, 1, axis=0)
    xj, yj = previous[None, :, 0], previous[None, :, 1]
    x, y = points[:, 0:1], points[:, 1:2]
    crosses = (ys > y) != (yj > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = (xj - xs) * (y - ys) / (yj - ys) + xs
    return np.count_nonzero(crosses & (x < at), axis=1) % 2 == 1


def _approach_lanes(osm: Osm) -> set[int]:
    """The ids of the ``turn_direction``-tagged lanelets that are approach
    lanes before a junction, every way a vehicle drives them."""
    graph = _Graph(_Map(osm).lanelets)
    tagged: dict[int, bool] = {}
    for view in graph.vertices:
        if "turn_direction" in view.tags:
            approach = not graph.is_junction(view)
            tagged[view.id] = tagged.get(view.id, True) and approach
    return {key for key, approach in tagged.items() if approach}


@lru_cache(maxsize=4)
def _junctions_of(path: str) -> _Junctions:
    """The junctions of the Lanelet2 map at ``path``, read once."""
    return _Junctions(read_osm(path))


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

#: The kinds of line the core reads (``StopLineKind``): the lines a vehicle
#: stops at that no traffic light governs (:mod:`stl_driver.stop_lines`).
_STOP_LINE_KINDS = UNSIGNALISED_KINDS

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
    """A Lanelet2 map's stop lines no traffic light governs
    (:func:`stl_driver.stop_lines.unsignalled_stop_lines`): each with its
    kind, and the lanelets it lies across, their outlines and the way each
    runs, in the map's ``local`` frame. Which lines count and which lanes
    each stops is said there -- only the lines a vehicle stops at; the policy
    only finds where its route crosses one on a lanelet it lies across."""

    def __init__(self, path: Path) -> None:
        lines: list[np.ndarray] = []
        kinds: list[str] = []
        lanes: list[list[tuple[_Outline, float]]] = []
        for line in unsignalled_stop_lines(path):
            if line.kind not in _STOP_LINE_KINDS:
                continue
            points = np.asarray(line.points, dtype=np.float64).reshape(-1, 2)
            on = [
                (np.asarray(lanelet.outline, dtype=np.float64).reshape(-1, 2), lanelet.heading_rad)
                for lanelet in line.lanelets
            ]
            usable = [
                (_Outline.of(o), h)
                for o, h in on
                if len(o) >= 3 and np.isfinite(o).all() and math.isfinite(h)
            ]
            if len(points) >= 2 and np.isfinite(points).all() and usable:
                lines.append(points)
                kinds.append(line.kind)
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
def _stop_lines_of(path: str) -> _StopLines:
    """The stop lines no traffic light governs of the Lanelet2 map at
    ``path``, read once."""
    return _StopLines(Path(path))


def _route_local(route: np.ndarray, anchor: Pose) -> np.ndarray:
    """The route (``(N, 3)``, rig frame) in the map's ``local`` frame, ``(N, 2)``."""
    return anchor.transform_points(route.reshape(-1, 3))[:, :2]


def _stop_lines_ahead(
    ctx: DriveContext, route: np.ndarray, anchor: Pose | None
) -> list[dict[str, Any]]:
    """The stop lines no light governs that the route crosses, in order
    along it, as the core's ``stop_lines`` reads them (the core picks the one
    ahead of the ego), when ``ctx.map`` is a Lanelet2 map that can say; empty
    otherwise.

    A map that cannot be read is logged once and then left alone: no stop
    line is stopped at.
    """
    road = ctx.map
    path = getattr(road, "path", None)
    if road is None or anchor is None or path is None or route.size == 0:
        return []
    if getattr(road, "format", "lanelet2") != "lanelet2":
        return []
    try:
        lines = _stop_lines_of(str(path))
    except (OSError, ET.ParseError, ValueError):
        key = f"{path} stop lines"
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning("cannot read the stop lines of %s", path, exc_info=True)
        return []
    # Every step: the runtime sends a rolling window of the route in the rig
    # frame, which moves with the vehicle, so a crossing found on one step's
    # route is seldom asked of the same route again.
    return lines.crossings(_route_local(route, anchor))


#: The Lanelet2 subtypes that are no road a vehicle drives on: what is under
#: a crosswalk but beside the road. The same as the framework's route
#: geometry (``MapFeatures.is_road``'s ``_NOT_ROADS``), which depends on
#: this package rather than the other way round.
_NOT_ROADS = frozenset(
    {"crosswalk", "walkway", "stairs", "bicycle_lane", "road_shoulder", "parking"}
)

#: How finely, m, a crosswalk's centreline is walked for where it is over the
#: road.
_CROSSWALK_SAMPLE_M = 0.2


class _Crosswalks:
    """A Lanelet2 map's crosswalks (its ``subtype=crosswalk`` lanelets), in
    the map's ``local`` frame (``local_x``/``local_y``): each with its id,
    its outline, its two ends -- where a pedestrian steps onto it from the
    kerb, joining its bounds' first points and their last, as the bounds run
    the way one walks across -- and the stretch of it over the road.

    A map often draws a crosswalk past the kerb, onto the pavement. Only its
    stretch over the road is where a pedestrian is crossing: from the first
    to the last point of its centreline over any road lanelet of the map
    (:data:`_NOT_ROADS` aside), a junction's and those off the route
    included, and a median between them. The core reads it as ``road_ends``.
    """

    def __init__(self, osm: Osm) -> None:
        xy, ways = osm.xy, osm.ways
        crosswalks: list[tuple[int, str, str]] = []
        roads: list[tuple[str, str]] = []
        for relation in osm.relations:
            tags = relation.tags
            if tags.get("type") != "lanelet":
                continue
            members = {role: ref for _, ref, role in relation.members}
            bounds = (members.get("left", ""), members.get("right", ""))
            subtype = tags.get("subtype")
            if subtype == "crosswalk":
                crosswalks.append((relation.id, *bounds))
            elif subtype not in _NOT_ROADS:
                roads.append(bounds)

        def bounds_of(left_id: str, right_id: str) -> tuple[np.ndarray, np.ndarray] | None:
            try:
                left = [xy[n] for n in ways[left_id][0]]
                right = [xy[n] for n in ways[right_id][0]]
            except KeyError:
                return None  # a lanelet without both bounds, or off the local frame
            if len(left) < 2 or len(right) < 2:
                return None
            # Either bound may be written against the other: the right one
            # starts at the end nearer the left's start.
            if math.dist(left[0], right[0]) > math.dist(left[0], right[-1]):
                right = right[::-1]
            return np.array(left, dtype=np.float64), np.array(right, dtype=np.float64)

        road_outlines = []
        for left_id, right_id in roads:
            got = bounds_of(left_id, right_id)
            if got is not None:
                road_outlines.append(np.concatenate([got[0], got[1][::-1]]))
        road_boxes = np.array(
            [[*o.min(axis=0), *o.max(axis=0)] for o in road_outlines], dtype=np.float64
        ).reshape(-1, 4)
        self.ids: list[int] = []
        self.outlines: list[np.ndarray] = []
        self.ends: list[list[list[list[float]]]] = []
        #: Where the road's edges cross each crosswalk, as segments across it
        #: like its ends; ``None`` for one over no road.
        self.road_ends: list[list[list[list[float]]] | None] = []
        for lanelet_id, left_id, right_id in sorted(crosswalks):
            got = bounds_of(left_id, right_id)
            if got is None:
                continue
            left, right = got
            self.ids.append(lanelet_id)
            self.outlines.append(np.concatenate([left, right[::-1]]))
            self.ends.append(
                [[left[0].tolist(), right[0].tolist()], [left[-1].tolist(), right[-1].tolist()]]
            )
            self.road_ends.append(_road_ends(left, right, road_outlines, road_boxes))
        self.boxes = np.array(
            [[*o.min(axis=0), *o.max(axis=0)] for o in self.outlines], dtype=np.float64
        ).reshape(-1, 4)

    def crossings(self, route_local: np.ndarray, half_width_m: float = 0.0) -> list[dict[str, Any]]:
        """Where a vehicle ``2 * half_width_m`` wide driving ``route_local``
        (``(N, 2)``) reaches each crosswalk it crosses, in order along the
        route: ``{"id", "route_m", "position", "outline", "ends"}`` each, and
        ``"road_ends"`` for one over the road, ``route_m`` from its first
        point, as the core's ``crosswalks`` reads them. A route that starts on
        one enters it at its first point.

        ``position`` is where the route itself enters the crosswalk;
        ``route_m`` is where the vehicle's front, across its width, first
        touches it (:func:`_front_reach`): a crosswalk the route crosses
        askew is reached by a front corner before the route's own point, by
        ``half_width_m`` times the tangent of the skew."""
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
                reach = _front_reach(outline, point, d[i[first]], half_width_m)
                entry_m = max(0.0, entry_m - reach)
            found.append(
                {
                    "id": self.ids[k],
                    "route_m": entry_m,
                    "position": [float(point[0]), float(point[1])],
                    "outline": outline.tolist(),
                    "ends": self.ends[k],
                }
            )
            if self.road_ends[k] is not None:
                found[-1]["road_ends"] = self.road_ends[k]
        found.sort(key=lambda crossing: crossing["route_m"])
        return found


def _front_reach(
    outline: np.ndarray, point: np.ndarray, direction: np.ndarray, half_width_m: float
) -> float:
    """How far short of ``point``, where the route enters ``outline`` heading
    along ``direction``, a front ``2 * half_width_m`` wide across the route
    there first touches the outline: the furthest back the outline comes
    within ``half_width_m`` of the route's line, 0 when nowhere behind
    ``point``. The route is taken straight over that stretch."""
    length = float(np.hypot(direction[0], direction[1]))
    if not half_width_m > 0.0 or not length > 0.0:
        return 0.0
    u = direction / length
    rel = outline - point
    x = rel @ u
    y = rel @ np.array([-u[1], u[0]])
    behind = [float(v) for v, w in zip(x, y, strict=True) if abs(w) <= half_width_m]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    for bound in (-half_width_m, half_width_m):
        for x0_, y0_, x1_, y1_ in zip(x, y, x1, y1, strict=True):
            if (y0_ - bound) * (y1_ - bound) < 0.0:
                f = (bound - y0_) / (y1_ - y0_)
                behind.append(float(x0_ + f * (x1_ - x0_)))
    return max(0.0, -min(behind, default=0.0))


def _road_ends(
    left: np.ndarray, right: np.ndarray, roads: list[np.ndarray], boxes: np.ndarray
) -> list[list[list[float]]] | None:
    """Where the road's edges cross the crosswalk between ``left`` and
    ``right``: its ends moved along it to the first and the last point of its
    centreline (walked every :data:`_CROSSWALK_SAMPLE_M`) in any of ``roads``
    (outlines, with their ``boxes``); ``None`` when no point is."""
    m0, m1 = 0.5 * (left[0] + right[0]), 0.5 * (left[-1] + right[-1])
    length = float(np.linalg.norm(m1 - m0))
    if not length > 0.0 or not len(roads):
        return None
    u = (m1 - m0) / length
    n = max(2, int(math.ceil(length / _CROSSWALK_SAMPLE_M)) + 1)

    def resampled(points: np.ndarray) -> np.ndarray:
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        at = np.linspace(0.0, float(arc[-1]), n)
        return np.column_stack([np.interp(at, arc, points[:, 0]), np.interp(at, arc, points[:, 1])])

    centre = 0.5 * (resampled(left) + resampled(right))
    lo, hi = centre.min(axis=0), centre.max(axis=0)
    b = boxes
    near = np.flatnonzero(
        (b[:, 0] <= hi[0]) & (lo[0] <= b[:, 2]) & (b[:, 1] <= hi[1]) & (lo[1] <= b[:, 3])
    )
    covered = np.zeros(len(centre), dtype=bool)
    for k in near:
        covered |= _in_polygon_each(centre, roads[k])
    if not covered.any():
        return None
    over = ((centre[covered] - m0) @ u).tolist()
    s0 = min(max(min(over), 0.0), length)
    back = length - min(max(max(over), s0), length)
    (a0, b0), (a1, b1) = (left[0], right[0]), (left[-1], right[-1])
    return [
        [(a0 + s0 * u).tolist(), (b0 + s0 * u).tolist()],
        [(a1 - back * u).tolist(), (b1 - back * u).tolist()],
    ]


@lru_cache(maxsize=4)
def _crosswalks_of(path: str) -> _Crosswalks:
    """The crosswalks of the Lanelet2 map at ``path``, read once."""
    return _Crosswalks(read_osm(path))


def _crosswalks_ahead(
    ctx: DriveContext, route: np.ndarray, anchor: Pose | None, half_width_m: float = 0.0
) -> list[dict[str, Any]]:
    """The crosswalks the route crosses, in order along it, as the core's
    ``crosswalks`` reads them (the core picks the one to yield at), when
    ``ctx.map`` is a Lanelet2 map that can say; empty otherwise. Each is
    reached where an ego ``2 * half_width_m`` wide first touches it
    (:meth:`_Crosswalks.crossings`).

    A map that cannot be read is logged once and then left alone: no
    crosswalk is yielded at.
    """
    road = ctx.map
    path = getattr(road, "path", None)
    if road is None or anchor is None or path is None or route.size == 0:
        return []
    if getattr(road, "format", "lanelet2") != "lanelet2":
        return []
    try:
        crosswalks = _crosswalks_of(str(path))
    except (OSError, ET.ParseError, ValueError):
        key = f"{path} crosswalks"
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning("cannot read the crosswalks of %s", path, exc_info=True)
        return []
    return crosswalks.crossings(_route_local(route, anchor), half_width_m)


#: How far, in degrees, the route may run off the way a lanelet runs and
#: still be on it, for its speed limit: as for a stop line's lanelets.
_SPEED_LIMIT_ALONG_DEG = _ALONG_LANELET_DEG


def _speed_limit_mps(text: str) -> float | None:
    """A Lanelet2 ``speed_limit`` tag in m/s: km/h, the convention, with or
    without its unit (``40``, ``40km/h``, ``40 kmh``) or in mph (``25mph``);
    ``None`` when it says no positive, finite speed."""
    value = text.strip().lower().replace(" ", "")
    scale = 1.0 / 3.6
    for unit, factor in (
        ("km/h", 1.0 / 3.6),
        ("kmh", 1.0 / 3.6),
        ("kph", 1.0 / 3.6),
        ("mph", 0.44704),
    ):
        if value.endswith(unit):
            value, scale = value[: -len(unit)], factor
            break
    try:
        speed = float(value) * scale
    except ValueError:
        return None
    return speed if math.isfinite(speed) and speed > 0.0 else None


class _SpeedLimits:
    """A Lanelet2 map's posted speeds: each lanelet with a ``speed_limit``
    tag, its outline and its centreline (the way it runs), in the map's
    ``local`` frame.

    The limit a vehicle keeps to is the lanelet it drives along: where
    lanelets overlap -- through a junction, each with its own limit -- the
    one the route runs along (within :data:`_SPEED_LIMIT_ALONG_DEG` of its
    centreline's way), the nearest centreline of those.
    """

    def __init__(self, osm: Osm) -> None:
        xy, ways = osm.xy, osm.ways
        outlines: list[_Outline] = []
        centres: list[np.ndarray] = []
        speeds: list[float] = []
        for relation in osm.relations:
            tags = relation.tags
            if tags.get("type") != "lanelet" or "speed_limit" not in tags:
                continue
            speed = _speed_limit_mps(tags["speed_limit"])
            if speed is None:
                continue
            members = {role: ref for _, ref, role in relation.members}
            try:
                left = [xy[n] for n in ways[members["left"]][0]]
                right = [xy[n] for n in ways[members["right"]][0]]
            except KeyError:
                continue  # a lanelet without both bounds, or off the local frame
            if len(left) < 2 or len(right) < 2:
                continue
            if math.dist(left[-1], right[-1]) > math.dist(left[-1], right[0]):
                right = right[::-1]
            outlines.append(_Outline.of(np.array(left + right[::-1], dtype=np.float64)))
            centres.append(_centreline(np.array(left), np.array(right)))
            speeds.append(speed)
        self.outlines = outlines
        self.centres = centres
        self.speeds = speeds
        self.boxes = np.array(
            [[*o.points.min(axis=0), *o.points.max(axis=0)] for o in outlines], dtype=np.float64
        ).reshape(-1, 4)
        self._grid = _BoxGrid(self.boxes)
        self._even_odd = [_EvenOdd(o.points, o.previous) for o in outlines]
        self._nearest = [_NearestOn(c) for c in centres]
        # Which lanelets hold a point and how far it is from each one's
        # centreline, in the core: `_even_odd` and `_nearest`'s arithmetic,
        # without a numpy call per lanelet per point.
        self._geometry = _core.SpeedLimitGeometry(
            [o.points.tolist() for o in outlines],
            [o.previous.tolist() for o in outlines],
            [c.tolist() for c in centres],
            [n._ways for n in self._nearest],
            self.boxes.tolist(),
        )

    def limit_at(self, point: np.ndarray, heading: float) -> float | None:
        """The posted speed (m/s) at ``point`` driving at ``heading`` (rad):
        the lanelet's it lies in and runs along; ``None`` where none says."""
        holding = self._geometry.holding_each([[float(point[0]), float(point[1])]])[0]
        return self._limit_of(holding, heading)

    def _limit_of(self, holding: list[tuple[int, float, float]], heading: float) -> float | None:
        """The posted speed of the lanelet, of those ``holding`` a point
        (each with its distance from the point and the way it runs there),
        that the point runs along and is nearest the centreline of."""
        best: tuple[float, float] | None = None
        for k, distance, along in holding:
            if (
                math.degrees(abs(math.remainder(heading - along, math.tau)))
                > _SPEED_LIMIT_ALONG_DEG
            ):
                continue
            if best is None or distance < best[0]:
                best = (distance, self.speeds[k])
        return None if best is None else best[1]

    def limit_at_numpy(self, point: np.ndarray, heading: float) -> float | None:
        """:meth:`limit_at`, in numpy: what the core's lookup is checked against."""
        x, y = float(point[0]), float(point[1])
        best: tuple[float, float] | None = None
        for k in self._grid.holding(x, y):
            if not self._even_odd[k](x, y):
                continue
            distance, along = self._nearest[k](point)
            if (
                math.degrees(abs(math.remainder(heading - along, math.tau)))
                > _SPEED_LIMIT_ALONG_DEG
            ):
                continue
            if best is None or distance < best[0]:
                best = (distance, self.speeds[k])
        return None if best is None else best[1]

    def spans(self, route_local: np.ndarray) -> list[dict[str, float]]:
        """The posted speeds along ``route_local`` (``(N, 2)``): one span per
        stretch under one limit, ``{"from_m", "to_m", "speed_mps"}`` m from
        its first point, as the core's ``speed_limits`` reads them. A point
        on no lanelet that says leaves its stretch out; a change of limit
        between two points falls halfway."""
        if len(route_local) < 2 or not self.speeds:
            return []
        stations = polyline.arc_lengths(route_local)
        d = np.diff(route_local, axis=0)
        headings = np.arctan2(d[:, 1], d[:, 0])
        headings = np.append(headings, headings[-1])
        holding = self._geometry.holding_each(np.asarray(route_local, dtype=np.float64).tolist())
        limits = [
            self._limit_of(found, float(h)) for found, h in zip(holding, headings, strict=True)
        ]
        found: list[dict[str, float]] = []
        for i, speed in enumerate(limits):
            if speed is None:
                continue
            start = 0.0 if i == 0 else 0.5 * (stations[i - 1] + stations[i])
            end = (
                float(stations[-1])
                if i == len(limits) - 1
                else 0.5 * (stations[i] + stations[i + 1])
            )
            if found and found[-1]["speed_mps"] == speed and found[-1]["to_m"] == start:
                found[-1]["to_m"] = float(end)
            else:
                found.append({"from_m": float(start), "to_m": float(end), "speed_mps": speed})
        return found


def _centreline(left: np.ndarray, right: np.ndarray, n: int = 16) -> np.ndarray:
    """The midline of a lanelet's bounds, each resampled to ``n`` points
    evenly along it, running the way traffic does: with the left bound on
    its left. A map may draw both bounds against the traffic (Lanelet2
    reads the lanelet the way that puts its left bound on the left)."""

    def resample(line: np.ndarray) -> np.ndarray:
        s = polyline.arc_lengths(line)
        if s[-1] <= 0.0:
            return np.repeat(line[:1], n, axis=0)
        at = np.linspace(0.0, s[-1], n)
        return np.column_stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])])

    left_n, right_n = resample(left), resample(right)
    centre = 0.5 * (left_n + right_n)
    way = centre[-1] - centre[0]
    across = (left_n - right_n).mean(axis=0)
    if way[0] * across[1] - way[1] * across[0] < 0.0:
        return centre[::-1].copy()
    return centre


def _nearest_on(line: np.ndarray, point: np.ndarray) -> tuple[float, float]:
    """How far ``point`` is from the polyline ``line``, and the way (rad) the
    line runs where it is nearest."""
    p, e = line[:-1], np.diff(line, axis=0)
    length2 = np.einsum("ij,ij->i", e, e)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.clip(np.einsum("ij,ij->i", point - p, e) / length2, 0.0, 1.0)
    s = np.where(length2 > 0.0, s, 0.0)
    distances = np.linalg.norm(p + s[:, None] * e - point, axis=1)
    k = int(np.argmin(distances))
    return float(distances[k]), math.atan2(float(e[k, 1]), float(e[k, 0]))


class _NearestOn:
    """:func:`_nearest_on` of one polyline (``(K, 2)``, ``K >= 2``), its
    segments and the way each runs worked out once: the same arithmetic on
    the same numbers, so the same answer."""

    __slots__ = ("_e", "_length2", "_p", "_ways")

    def __init__(self, line: np.ndarray) -> None:
        self._p, self._e = line[:-1], np.diff(line, axis=0)
        self._length2 = np.einsum("ij,ij->i", self._e, self._e)
        self._ways = [math.atan2(float(e[1]), float(e[0])) for e in self._e]

    def __call__(self, point: np.ndarray) -> tuple[float, float]:
        p, e, length2 = self._p, self._e, self._length2
        with np.errstate(divide="ignore", invalid="ignore"):
            s = np.clip(np.einsum("ij,ij->i", point - p, e) / length2, 0.0, 1.0)
        s = np.where(length2 > 0.0, s, 0.0)
        distances = np.linalg.norm(p + s[:, None] * e - point, axis=1)
        k = int(np.argmin(distances))
        return float(distances[k]), self._ways[k]


@lru_cache(maxsize=4)
def _speed_limits_of(path: str) -> _SpeedLimits:
    """The posted speeds of the Lanelet2 map at ``path``, read once."""
    return _SpeedLimits(read_osm(path))


def _speed_limits_ahead(
    ctx: DriveContext, route: np.ndarray, anchor: Pose | None
) -> list[dict[str, float]]:
    """The posted speeds along the route (:meth:`_SpeedLimits.spans`), when
    ``ctx.map`` is a Lanelet2 map that can say; empty otherwise.

    A map that cannot be read is logged once and then left alone: the ego
    keeps to the runtime's speed limit alone.
    """
    road = ctx.map
    path = getattr(road, "path", None)
    if road is None or anchor is None or path is None or route.size == 0:
        return []
    if getattr(road, "format", "lanelet2") != "lanelet2":
        return []
    try:
        limits = _speed_limits_of(str(path))
    except (OSError, ET.ParseError, ValueError):
        key = f"{path} speed limits"
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning("cannot read the speed limits of %s", path, exc_info=True)
        return []
    return limits.spans(_route_local(route, anchor))


@lru_cache(maxsize=4)
def _lane_paths_of(path: str) -> LanePaths:
    """The lanes of the Lanelet2 map at ``path``, read once."""
    return LanePaths(read_osm(path))


def _actor_lanes(
    ctx: DriveContext, route: np.ndarray, anchor: Pose | None, actors: list[dict[str, Any]]
) -> list[list[list[list[float]]]]:
    """Each of ``actors``' ways along the map's lanes (:meth:`LanePaths.ways`),
    in their order, as the core's ``actor_lanes`` reads them, when ``ctx.map``
    is a Lanelet2 map that can say; empty otherwise. A pedestrian (one that is
    not also a two-wheeler) or one whose heading is unknown has none.

    A way is read out to as far as the route reaches from the road user: its
    distance from the ego and the route's length. Beyond that it cannot meet
    the ego's way.

    A map that cannot be read is logged once and then left alone.
    """
    road = ctx.map
    path = getattr(road, "path", None)
    if road is None or anchor is None or path is None or route.size == 0 or not actors:
        return []
    if getattr(road, "format", "lanelet2") != "lanelet2":
        return []
    try:
        lanes = _lane_paths_of(str(path))
    except (OSError, ET.ParseError, ValueError):
        key = f"{path} lanes"
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning("cannot read the lanes of %s", path, exc_info=True)
        return []
    route_xy = route.reshape(-1, 3)[:, :2]
    route_m = float(np.hypot(*np.diff(route_xy, axis=0).T).sum()) if len(route_xy) > 1 else 0.0
    ego = anchor.position[:2]
    found: list[list[list[list[float]]]] = []
    for actor in actors:
        walker = actor.get("pedestrian", False) and not actor.get("two_wheeler", False)
        if walker or actor.get("heading_unknown", False):
            found.append([])
            continue
        x, y = actor["pose"]["position"][:2]
        qx, qy, qz, qw = actor["pose"]["quat_xyzw"]
        heading = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        reach = math.hypot(x - ego[0], y - ego[1]) + route_m
        found.append(lanes.ways((x, y), heading, reach))
    return found if any(found) else []


def _route_lanes(ctx: DriveContext, route: np.ndarray, anchor: Pose | None) -> RouteLanes | None:
    """How the route runs along the map's lanes, as the core's
    ``lane_change_offsets_m`` and ``lane_changes_at`` read it
    (:meth:`LanePaths.route_lanes`): how far off the lane it sets out on it
    is at each waypoint, and where it moves onto the lane beside, when
    ``ctx.map`` is a Lanelet2 map that places it on its lanes; ``None``
    otherwise.

    An ego that tracks its route never finds itself off it, so the route's
    own lane change -- drawn moving across from one lanelet onto the one
    beside it -- would be driven as a bend, unsignalled; with this the core
    signals it and waits as for a lane change it measures. The offsets are
    sent with no lane change ahead too: the core reads on them how much of a
    lane change under way is left once the route starts past it (the route
    starts level with the ego).

    A map that cannot be read is logged once and then left alone.
    """
    road = ctx.map
    path = getattr(road, "path", None)
    if road is None or anchor is None or path is None or route.size == 0:
        return None
    if getattr(road, "format", "lanelet2") != "lanelet2":
        return None
    try:
        lanes = _lane_paths_of(str(path))
    except (OSError, ET.ParseError, ValueError):
        key = f"{path} lanes"
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning("cannot read the lanes of %s", path, exc_info=True)
        return None
    return lanes.route_lanes(_route_local(route, anchor))


#: The side traffic keeps to on an OpenDRIVE road, by its ``rule``.
_RULE_SIDES = {"RHT": "right", "LHT": "left"}


@lru_cache(maxsize=4)
def _driving_side_of(path: str) -> str | None:
    """The side traffic keeps to on the OpenDRIVE map at ``path``: the side
    most of its roads keep to by their ``rule`` (``RHT``, which a road
    without one keeps, or ``LHT``); ``None`` when no road says, or as many
    keep each side. Read once.

    Raises:
        OSError, xml.etree.ElementTree.ParseError: The file cannot be read.
    """
    votes = {"left": 0, "right": 0}
    for _, element in ET.iterparse(path):
        if element.tag.rsplit("}", 1)[-1] == "road":
            side = _RULE_SIDES.get(element.get("rule", "RHT"))
            if side is not None:
                votes[side] += 1
        element.clear()
    if votes["left"] == votes["right"]:
        return None
    return max(votes, key=lambda side: votes[side])


def _map_driving_side(road: Any) -> str | None:
    """The side traffic keeps to on ``road`` (``ctx.map``), as the OpenDRIVE
    its map set was converted from says (``MapFiles.opendrive_path``,
    :func:`_driving_side_of`); ``None`` when there is no map, it names no
    OpenDRIVE, or that does not say.

    A map that cannot be read is logged once and then left alone: the core
    keeps right unless the config says otherwise.
    """
    path = getattr(road, "opendrive_path", None)
    if path is None:
        return None
    try:
        return _driving_side_of(str(path))
    except (OSError, ET.ParseError):
        key = f"{path} driving side"
        if key not in _UNREADABLE_MAPS:
            _UNREADABLE_MAPS.add(key)
            logger.warning(
                "cannot read the driving side of %s; traffic keeps right", path, exc_info=True
            )
        return None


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
        # Checked once here so that a rule that does not fit the horizon is
        # refused at construction, not at the first session. No driver is
        # made: the config has no vehicle yet, and a driver drives one (a
        # session lends it, `lend_vehicle_steering`).
        _core.Driver.check(*self._driver_args)

        # Step-to-step memory by session uuid: one core driver each, least
        # recently driven first. The lock guards the map only; a driver
        # guards its own state, and a step releases the GIL, so sessions on
        # concurrent gRPC handler threads plan in parallel.
        self._rollouts: OrderedDict[str, _core.Driver] = OrderedDict()
        self._rollouts_lock = threading.Lock()
        self._actor_readings = _ActorReadingLog()
        # The ego's steering by session uuid, lent by the runtime before it
        # starts the session (`lend_vehicle_steering`); guarded by
        # `_rollouts_lock`.
        self._lent_steering: dict[str, Steering] = {}
        # The ego's CARLA blueprint by session uuid, lent the same way
        # (`lend_vehicle_type`); guarded by `_rollouts_lock`.
        self._lent_vehicle_type: dict[str, str] = {}
        # The session's timing by session uuid, ``(replan_period_s, tick_s)``
        # (`lend_session_timing`); guarded by `_rollouts_lock`.
        self._lent_timing: dict[str, tuple[float, float]] = {}
        # How far the runtime reports road users, m, by session uuid
        # (`lend_actor_range`); guarded by `_rollouts_lock`.
        self._lent_actor_range: dict[str, float] = {}
        # Each step's phases timed, when `STL_DRIVER_PROFILE` asks
        # (`stl_driver.profile`); `None` otherwise.
        self._profiler = profiler_from_env()

    def _new_driver(self, config: STLDriverConfig | None = None) -> _core.Driver:
        """A core driver for one session, with this policy's rules and its
        config (`config`, by default this policy's)."""
        if config is None:
            driver = _core.Driver(*self._driver_args)
        else:
            driver = _core.Driver(config_to_json(config), *self._driver_args[1:])
        if self._profiler is not None:
            driver.set_profiling(True)
        return driver

    def lend_vehicle_steering(self, session_uuid: str, steering: Mapping[str, Any]) -> None:
        """Take the ego's steering for session *session_uuid*, which the
        runtime is about to start: its vehicle's, read off its physics
        control (`Steering`'s fields, by name). The egodriver contract
        carries no steering, so a runtime serving this policy in its own
        process lends it here first (``autoware_carla_scenario``'s
        ``EgodriverClient.start_session``); the session drives by it
        (`session_config`), and without it is refused
        (`STLDriverConfig.check_ego`).

        A known limit: served in a process of its own (``carla-driver-interface
        serve``), this policy is lent nothing and refuses every session. That
        needs the steering in the contract, a carla-driver-interface session
        addition that stays a superset of alpasim's ``VehicleDefinition``
        (``autoware_carla_scenario/docs/driver_interface.md``, "Known limit").

        Raises:
            ValueError: If *steering* is not one (`Steering`'s checks).
            TypeError: If it names a setting `Steering` has not.
        """
        lent = Steering(**dict(steering))
        with self._rollouts_lock:
            self._lent_steering[session_uuid] = lent

    def lend_vehicle_type(self, session_uuid: str, vehicle_type: str) -> None:
        """Take the ego's CARLA blueprint for session *session_uuid*, which
        the runtime is about to start (``autoware_carla_scenario``'s
        ``EgodriverClient.start_session``), as `lend_vehicle_steering` takes
        its steering. The session's tracking errors and lag not given in this
        policy's limits (`Limits.ego_tracking_error_m`,
        `Limits.accel_tracking_error_mps2`, `Limits.actuation_lag_s`) are the
        vehicle's measured ones (`EGO_TRACKING_ERROR_M`,
        `ACCEL_TRACKING_ERROR_MPS2`, `ACTUATION_LAG_S`, `session_config`); a
        vehicle not measured, with the value not given, is refused
        (`STLDriverConfig.check_ego`).
        """
        with self._rollouts_lock:
            self._lent_vehicle_type[session_uuid] = str(vehicle_type)

    def lend_session_timing(self, session_uuid: str, replan_period_s: float, tick_s: float) -> None:
        """Take session *session_uuid*'s timing, which the runtime is about
        to start, as `lend_vehicle_type` takes its vehicle: the period it asks
        for plans at and its simulation tick, s. The ego's response time RSS
        reckons with is reckoned from them and the vehicle's lag
        (`Limits.rss_response`); this policy's limits, where they give them,
        keep theirs.

        Raises:
            ValueError: If either is not finite and positive.
        """
        timing = (float(replan_period_s), float(tick_s))
        if not all(math.isfinite(x) and x > 0.0 for x in timing):
            raise ValueError(f"the session's timing must be positive, got {timing!r}")
        with self._rollouts_lock:
            self._lent_timing[session_uuid] = timing

    def lend_actor_range(self, session_uuid: str, range_m: float) -> None:
        """Take how far from the ego the runtime reports road users for
        session *session_uuid*, m, which it is about to start, as
        `lend_session_timing` takes its timing (``autoware_carla_scenario``'s
        ``driver.actor_horizon_m``, or its forward ``actor_sensors``' range
        when that is shorter). The egodriver contract carries none. Each step
        gives it to the core as ``actor_range_m``: road beyond it is unseen,
        not empty, and a pass waits while the way round needs to see farther
        (``docs/RULES.md``, passing; #3721). An infinite range reports every
        road user, as no range does: nothing is given. A session lent none
        counts road no reported road user covers as empty.

        Raises:
            ValueError: If *range_m* is NaN or negative.
        """
        reach = float(range_m)
        if math.isnan(reach) or reach < 0.0:
            raise ValueError(f"the actor range must not be negative, got {range_m!r}")
        with self._rollouts_lock:
            self._lent_actor_range[session_uuid] = reach

    def lent_actor_range(self, session_uuid: str) -> float | None:
        """The finite range lent for session *session_uuid*
        (`lend_actor_range`), m; ``None`` for none, or an infinite one."""
        with self._rollouts_lock:
            reach = self._lent_actor_range.get(session_uuid)
        return reach if reach is not None and math.isfinite(reach) else None

    def session_config(self, session: SessionState) -> STLDriverConfig:
        """This policy's config, with the ego's body as the session declares it,
        and its steering as the runtime lent it (`lend_vehicle_steering`).
        Its tracking errors and lag, where this policy's limits do not give
        them, are its vehicle's as measured (`EGO_TRACKING_ERROR_M`,
        `ACCEL_TRACKING_ERROR_MPS2`, `ACTUATION_LAG_S`), by the blueprint the
        runtime lent (`lend_vehicle_type`), and its timing the session's
        (`lend_session_timing`); a vehicle not measured keeps none, and is
        refused (`STLDriverConfig.check_ego`).

        The runtime declares the vehicle's box (alpasim's
        ``VehicleDefinition.bounding_box``) and where its centre sits in the
        rig (``rig_to_bounding_box``): they give `ego_length_m`, `ego_width_m`
        and `ego_rear_axle_to_centre_m`, which then describe the vehicle being
        driven rather than a nominal one. A session that declares neither
        keeps the config's. The footprint is laid along the rig's x, so the
        centre's lateral offset and the box's rotation are not read.

        Raises:
            ValueError: If the declared box is not one: a size not finite and
                positive, or a centre not finite.
        """
        limits = self.config.limits
        with self._rollouts_lock:
            steering = self._lent_steering.get(session.uuid)
            vehicle_type = self._lent_vehicle_type.get(session.uuid)
            timing = self._lent_timing.get(session.uuid)
        config = self.config if steering is None else replace(self.config, steering=steering)
        changes: dict[str, float] = {}
        if session.bounding_box is not None:
            changes["ego_length_m"] = float(session.bounding_box.size_x)
            changes["ego_width_m"] = float(session.bounding_box.size_y)
        if session.rig_to_bounding_box is not None:
            changes["ego_rear_axle_to_centre_m"] = float(session.rig_to_bounding_box.position[0])
        for name, value in changes.items():
            if not math.isfinite(value) or (name != "ego_rear_axle_to_centre_m" and value <= 0.0):
                raise ValueError(f"the session declares the ego's {name} as {value!r}")
        if vehicle_type is not None:
            for name, table in (
                ("ego_tracking_error_m", EGO_TRACKING_ERROR_M),
                ("accel_tracking_error_mps2", ACCEL_TRACKING_ERROR_MPS2),
                ("actuation_lag_s", ACTUATION_LAG_S),
            ):
                if getattr(limits, name) is None and vehicle_type in table:
                    changes[name] = table[vehicle_type]
        if timing is not None:
            for name, value in zip(("replan_period_s", "tick_s"), timing, strict=True):
                if getattr(limits, name) is None:
                    changes[name] = value
        if not changes:
            return config
        return replace(config, limits=replace(limits, **changes))

    # -- session hooks -----------------------------------------------------

    def on_session_start(self, session: SessionState) -> None:
        """Reset this rollout's state, and only this session's: others the
        service is driving keep theirs.

        The rollout drives the vehicle the session declares
        (`session_config`); a declared box that is not one refuses the session,
        and so does an ego whose turning or tracking errors are not given
        (`STLDriverConfig.check_ego`, naming the blueprint lent).
        """
        config = self.session_config(session)
        self._check_ego(session.uuid, config)
        driver = self._new_driver(config)
        with self._rollouts_lock:
            self._rollouts.pop(session.uuid, None)
            self._remember(session.uuid, driver)

    def _check_ego(self, uuid: str, config: STLDriverConfig) -> None:
        """`STLDriverConfig.check_ego`, its refusal naming the ego's
        blueprint where the runtime lent one (`lend_vehicle_type`)."""
        try:
            config.check_ego()
        except ValueError as error:
            with self._rollouts_lock:
                vehicle_type = self._lent_vehicle_type.get(uuid)
            if vehicle_type is None:
                raise
            raise ValueError(f"{error} (the ego is {vehicle_type})") from None

    def on_session_close(self, session: SessionState) -> None:
        """Forget this rollout's state, and only this one's."""
        if self._profiler is not None:
            self._profiler.close_session(session.uuid)
        with self._rollouts_lock:
            self._rollouts.pop(session.uuid, None)
            self._lent_steering.pop(session.uuid, None)
            self._lent_vehicle_type.pop(session.uuid, None)
            self._lent_timing.pop(session.uuid, None)
            self._lent_actor_range.pop(session.uuid, None)

    def _memory(self, uuid: str, session: SessionState | None = None) -> _core.Driver:
        """The core driver -- the step-to-step memory -- of session ``uuid``,
        made on first use (for ``session``'s vehicle, when given).

        A session the policy was never told about -- driven without
        `on_session_start`, or after a cap eviction -- starts with an empty
        memory, as at the start of a session.
        """
        with self._rollouts_lock:
            driver = self._rollouts.get(uuid)
            if driver is not None:
                self._rollouts.move_to_end(uuid)
                return driver
        config = None if session is None else self.session_config(session)
        if config is not None:
            self._check_ego(uuid, config)
        fresh = self._new_driver(config)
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

        It needs a vehicle to plan for: with none in this policy's config (its
        steering and tightest turn, `STLDriverConfig.check_ego`) there is
        nothing to warm up until a session lends one, and it is skipped.
        """
        try:
            self.config.check_ego()
        except ValueError as no_vehicle:
            logger.info("no warm-up: %s", no_vehicle)
            return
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
        profiler = self._profiler
        timer = NO_TIMER if profiler is None else profiler.timer()
        # This rollout's driver, held for the whole step: should the session
        # close meanwhile, the step finishes on it and it is dropped with it.
        driver = self._memory(session.uuid, session)
        # Hold the lock only for the snapshot: gRPC handler threads write to
        # the session concurrently, but the search must not block them.
        with session.lock:
            route = np.asarray(session.route_waypoints_in_rig, dtype=np.float64)
            anchor = session.latest_pose()
            speed_mps = float(session.speed_mps())
            state = session.latest_dynamic_state()
            accel_mps2 = float(state.linear_acceleration.x) if state is not None else None
        timer.mark("snapshot")

        notes: list[str] = []
        step_input = _step_input(ctx, route, anchor, speed_mps, accel_mps2, notes)
        actor_range_m = self.lent_actor_range(session.uuid)
        if actor_range_m is not None and "actors" in step_input:
            # The range the reported road users were filtered by: only with
            # a report of them (#3721).
            step_input["actor_range_m"] = actor_range_m
        # RSS keeps the ego safe from what each road user may do within the
        # scenario's bounds, which the driver has none of its own of: a road
        # user of a kind the settings give none for refuses the step.
        for kind in sorted({road_user_kind(actor) for actor in step_input.get("actors", ())}):
            self.config.road_users.check(kind)
        if notes:
            self._actor_readings.record(notes)
        timer.mark("observation")
        junction = _junction_ahead(ctx, route, anchor)
        if junction is not None:
            step_input["junction_ahead_m"] = junction.entry_m
            step_input["junction_exit_m"] = junction.exit_m
            if junction.turn in ("left", "right", "straight"):
                step_input["junction_turn"] = junction.turn
        timer.mark("junction")
        stop_lines = _stop_lines_ahead(ctx, route, anchor)
        if stop_lines:
            step_input["stop_lines"] = stop_lines
        timer.mark("stop_lines")
        speed_limits = _speed_limits_ahead(ctx, route, anchor)
        if speed_limits:
            step_input["speed_limits"] = speed_limits
        timer.mark("speed_limits")
        half_width_m = 0.5 * (
            self.config.limits.ego_width_m
            if session.bounding_box is None
            # The width `session_config` gives the rollout.
            else float(session.bounding_box.size_y)
        )
        crosswalks = _crosswalks_ahead(ctx, route, anchor, half_width_m)
        if crosswalks:
            step_input["crosswalks"] = crosswalks
        timer.mark("crosswalks")
        route_lanes = _route_lanes(ctx, route, anchor)
        if route_lanes is not None:
            step_input["lane_change_offsets_m"] = route_lanes.offsets_m
            step_input["lane_centres_m"] = route_lanes.centres_m
            if route_lanes.changes_at:
                step_input["lane_changes_at"] = route_lanes.changes_at
            if any(way is not None for pair in route_lanes.beside for way in pair):
                # Which way the lanes beside run: a pass into one that runs
                # the route's way reckons unseen traffic from behind in it.
                step_input["lanes_beside"] = [list(pair) for pair in route_lanes.beside]
        timer.mark("route_lanes")
        actor_lanes = _actor_lanes(ctx, route, anchor, step_input.get("actors", []))
        if actor_lanes:
            step_input["actor_lanes"] = actor_lanes
        timer.mark("actor_lanes")
        if self.config.driving_side is None:
            # Which turn crosses the oncoming flow: the config's side wins.
            side = _map_driving_side(ctx.map)
            if side is not None:
                step_input["driving_side"] = side
        timer.mark("driving_side")
        road = None if ctx.map is None else _RoadQuery(ctx.map)
        unreadable_before = road is not None and driver.road_unreadable
        # `allow_nan=False`: a non-finite number would be written as a bare
        # `NaN`/`Infinity` token, which the core refuses with only a column
        # number to go on (#3626). Every reading is checked above; should one
        # slip through, this fails naming the cause instead.
        encoded = json.dumps(step_input, allow_nan=False)
        timer.mark("encode")
        stepped = driver.step(encoded, road)
        timer.mark("core")
        output = json.loads(stepped)
        if road is not None and road.error is not None and not unreadable_before:
            logger.warning(
                "the map cannot say where the road is; lateral offsets are driven as asked",
                exc_info=road.error,
            )
        result = _drive_result(output)
        if profiler is not None:
            timer.mark("decode")
            timer.extend(driver.profile() or ())
            profiler.record(session.uuid, int(ctx.time_now_us), timer)
        return result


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
            # Its arrows lit green, as the turns they point ("right").
            "green_arrows": [
                TrafficLightArrow.Name(arrow).removeprefix("TRAFFIC_LIGHT_ARROW_").lower()
                for arrow in data.ego_traffic_light_green_arrows
                if arrow != TrafficLightArrow.TRAFFIC_LIGHT_ARROW_UNSPECIFIED
            ],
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
    # One `yield_at_crosswalk` gives way to: a pedestrian -- the runtime
    # tells road users apart by their `type_id`'s prefix -- or a cyclist, whom
    # the Japanese road law puts with pedestrians at a crosswalk (Road Traffic
    # Act art. 38: "pedestrians or bicycles").
    type_id = str(actor.type_id)
    if type_id.startswith("walker.") or type_id in CARLA_BICYCLE_BLUEPRINTS:
        read["pedestrian"] = True
    # A hook gives way to a two-wheeler too: a cyclist, or a motorcyclist,
    # whom the crosswalk does not (#4325).
    if type_id in CARLA_BICYCLE_BLUEPRINTS or type_id in CARLA_MOTORCYCLE_BLUEPRINTS:
        read["two_wheeler"] = True
    # A prop (`static.prop.*`) is an obstacle that does not move: it needs no
    # bounds from the scenario on how it may.
    if type_id.startswith("static."):
        read["static_object"] = True
    return read


def road_user_kind(actor: Mapping[str, Any]) -> str:
    """The kind of road user an actor of the step input is, as `RoadUsers`
    bounds it (``perception::Actor::kind`` in the core): a cyclist is a
    pedestrian and a two-wheeler, a motorcyclist a two-wheeler alone, a prop
    ``static``."""
    if actor.get("static_object"):
        return "static"
    pedestrian, two_wheeler = bool(actor.get("pedestrian")), bool(actor.get("two_wheeler"))
    if two_wheeler:
        return "bicycle" if pedestrian else "motorcycle"
    return "pedestrian" if pedestrian else "vehicle"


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
