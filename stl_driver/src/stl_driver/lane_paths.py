# SPDX-License-Identifier: Apache-2.0
"""Where a road user goes along the map's lanes: the lanelet it is on and the
lanelets that follow it, read off a Lanelet2 map in its ``local`` frame.

The oncoming-traffic rule (``core/src/oncoming.rs``) asks when a vehicle
coming the other way reaches the band the ego sweeps through its turn. A
vehicle drives its lane, so its way is read along the map: from where it is
on the lanelet it is on, along that lanelet's centreline and on along every
lanelet that follows (a junction's ways in branch), through the first
junction its lanes go through and no further -- its way through the ego's
turn is there. A straight line from its velocity misses a vehicle on a
curved lane, which turns into the ego's way off its line.

The lanelets and which follow which are read as Lanelet2 reads them
(:mod:`stl_driver.stop_lines`): a German routing graph for a vehicle.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from stl_driver import _core
from stl_driver.lanelet2_osm import Osm
from stl_driver.stop_lines import _BoxGrid, _Graph, _is_junction, _Map, _Ring, _View

__all__ = ["LanePaths", "RouteLanes"]

#: How far, in degrees, a road user's heading may run off the way a lanelet
#: it is in runs and still be on it: junction lanelets overlap, and one going
#: through a junction along one is across the others. The tolerance the
#: stop lines read a route against a lanelet with (``policy._ALONG_LANELET_DEG``).
ALONG_LANELET_DEG = 45.0
#: A way branches at most this many times: a junction's ways in and out,
#: with room for a lanelet split along the way.
_MAX_BRANCHES = 64
#: How much nearer the centreline of another of the lanelets a point is in
#: it has to be for the route to be read on that one instead, m.
_NEARER_M = 0.05
#: How far on a point on the edge between two lanelets is read, m.
_EDGE_STEP_M = 1e-3
#: How many routes' readings along the lanes are kept (:meth:`LanePaths.route_lanes`).
_ROUTES_CACHED = 8
#: :data:`ALONG_LANELET_DEG`, rad.
_ALONG_LANELET_RAD = math.radians(ALONG_LANELET_DEG)


class RouteLanes(NamedTuple):
    """A route's way along the map's lanes (:meth:`LanePaths.route_lanes`)."""

    #: How far off the lane its first point is on each point is, m, positive left.
    offsets_m: list[float]
    #: The points where it moves onto the lane beside, in order.
    changes_at: list[int]
    #: Where the centre of the lane each point is on is, in the same terms:
    #: 0 along the lane the first is on, a lane's width (about) on the lane
    #: beside it -- where the route is headed on each lane, whatever it
    #: wobbles about it.
    centres_m: list[float]
    #: Which way the lane beside the lane each point is on runs, to its
    #: left and its right (:meth:`LanePaths.beside_ways`): ``"same"``,
    #: ``"opposite"`` or ``None``; ``(None, None)`` for a point on no lane.
    beside: list[tuple[str | None, str | None]]


class _Segments(NamedTuple):
    """A polyline's segments (``(K - 1, 2)`` each): where each starts, the
    vector to where it ends and that vector's squared length, worked out once
    rather than for each point measured against it."""

    starts: np.ndarray
    steps: np.ndarray
    length2: np.ndarray

    @classmethod
    def of(cls, line: np.ndarray) -> _Segments:
        starts = line[:-1]
        steps = line[1:] - starts
        return cls(starts, steps, np.einsum("ij,ij->i", steps, steps))


class _Lane:
    """A lanelet's outline, read up front, and its centreline, computed the
    first time a road user is found on it or goes along it (Lanelet2's
    computed centreline is the costly part, and a map has thousands)."""

    __slots__ = (
        "_bounds",
        "_points",
        "_projected",
        "_ring",
        "_segments",
        "box",
        "junction",
        "outline",
        "view",
    )

    def __init__(self, view: _View, junction: bool) -> None:
        self.view = view
        self._points: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._segments: _Segments | None = None
        self._bounds: tuple[tuple[np.ndarray, _Segments], tuple[np.ndarray, _Segments]] | None = (
            None
        )
        self._ring: _Ring | None = None
        self._projected: tuple[bytes, tuple[int, float]] | None = None
        self.outline = np.asarray(view.outline(), dtype=np.float64).reshape(-1, 2)
        self.box = np.array([*self.outline.min(axis=0), *self.outline.max(axis=0)])
        self.junction = junction

    @property
    def ring(self) -> _Ring:
        """Its outline, to ask whether a point is strictly inside it."""
        if self._ring is None:
            self._ring = _Ring(self.outline)
        return self._ring

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Its left and right bounds, ``(K, 2)`` each, the way it runs."""
        left, right = self.bound_segments()
        return left[0], right[0]

    def bound_segments(
        self,
    ) -> tuple[tuple[np.ndarray, _Segments], tuple[np.ndarray, _Segments]]:
        """Its left and right bounds (:meth:`bounds`), each with its segments."""
        if self._bounds is None:
            left = np.asarray(self.view.left.points, dtype=np.float64).reshape(-1, 2)
            right = np.asarray(self.view.right.points, dtype=np.float64).reshape(-1, 2)
            self._bounds = ((left, _Segments.of(left)), (right, _Segments.of(right)))
        return self._bounds

    def _centreline(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._points is None:
            points = np.asarray(self.view.centreline(), dtype=np.float64).reshape(-1, 2)
            steps = np.diff(points, axis=0)
            stations = np.concatenate(([0.0], np.cumsum(np.hypot(steps[:, 0], steps[:, 1]))))
            self._segments = _Segments.of(points)
            self._points = (points, stations, np.arctan2(steps[:, 1], steps[:, 0]))
        return self._points

    @property
    def points(self) -> np.ndarray:
        return self._centreline()[0]

    @property
    def stations(self) -> np.ndarray:
        return self._centreline()[1]

    @property
    def heading(self) -> np.ndarray:
        return self._centreline()[2]

    def project(self, point: np.ndarray) -> tuple[int, float]:
        """The segment nearest ``point`` and the station of its foot.

        The last point's is kept: a route's point found on the lane is
        projected onto it again to read where it is across it."""
        key = np.asarray(point, dtype=np.float64).tobytes()
        last = self._projected
        if last is not None and last[0] == key:
            return last[1]
        self._centreline()
        assert self._segments is not None
        a, d, length2 = self._segments
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.clip(np.einsum("ij,ij->i", point - a, d) / length2, 0.0, 1.0)
        t = np.where(length2 > 0.0, t, 0.0)
        feet = a + t[:, None] * d
        i = int(np.argmin(np.hypot(*(feet - point).T)))
        found = (i, float(self.stations[i] + t[i] * math.sqrt(length2[i])))
        self._projected = (key, found)
        return found


def _signed_distance(line: np.ndarray, p: np.ndarray, segments: _Segments | None = None) -> float:
    """How far ``p`` is from the polyline ``line`` (``(K, 2)``), positive to
    its left: by the segment nearest it, past its ends along the end ones.
    ``segments`` are ``line``'s, when they are held already."""
    if len(line) < 2:
        return 0.0
    a, d, length2 = _Segments.of(line) if segments is None else segments
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(length2 > 0.0, np.einsum("ij,ij->i", p - a, d) / length2, 0.0)
    feet = a + np.clip(t, 0.0, 1.0)[:, None] * d
    i = int(np.argmin(np.hypot(*(feet - p).T)))
    length = math.sqrt(length2[i])
    if length <= 0.0:
        return 0.0
    away = p - a[i]
    return float((d[i, 0] * away[1] - d[i, 1] * away[0]) / length)


class LanePaths:
    """The lanes of a Lanelet2 map, and the ways a road user goes along them."""

    def __init__(self, osm: Osm) -> None:
        lanelet_map = _Map(osm)
        graph = _Graph(lanelet_map.lanelets)
        lanes = [_Lane(v, _is_junction(graph, v)) for v in graph.vertices]
        # A lanelet both of whose bounds have points has a centreline of two.
        keep = [i for i, v in enumerate(graph.vertices) if v.left.points and v.right.points]
        self._lanes = [lanes[i] for i in keep]
        index = {i: k for k, i in enumerate(keep)}
        self._next: list[list[int]] = [
            [
                index[j]
                for j in (graph._find(n) for n in graph.following(lanes[i].view))
                if j is not None and j in index
            ]
            for i in keep
        ]
        # The lanes beside each, to its left and its right in its direction
        # (Lanelet2's left/right: a bound shared the same way round).
        self._beside: list[tuple[int | None, int | None]] = [
            (
                None if left is None else index.get(left),
                None if right is None else index.get(right),
            )
            for left, right in (graph._beside[i] for i in keep)
        ]
        # Which way the lane beside each runs, on its left and its right:
        # one sharing the bound the same way round runs its way (Lanelet2's
        # left/right); one sharing it inverted -- its own bound on that side
        # the same way, run the other way round -- runs the other way. A
        # lanelet that may be driven either way is both, and counts as the
        # other way: traffic may come along it towards the lane.
        by_left: dict[tuple[str, bool], list[int]] = {}
        by_right: dict[tuple[str, bool], list[int]] = {}
        for i, v in enumerate(graph.vertices):
            by_left.setdefault((v.left.way, v.left.inverted), []).append(i)
            by_right.setdefault((v.right.way, v.right.inverted), []).append(i)

        def way_beside(v: _View, left: bool) -> str | None:
            bound = v.left if left else v.right
            # The same way round, a neighbour has it on its other side; run
            # the other way, on the same side.
            same = (by_right if left else by_left).get((bound.way, bound.inverted), [])
            opposite = (by_left if left else by_right).get((bound.way, not bound.inverted), [])
            if any(graph.vertices[j].id != v.id for j in opposite):
                return "opposite"
            if any(graph.vertices[j].id != v.id for j in same):
                return "same"
            return None

        self._beside_ways: list[tuple[str | None, str | None]] = [
            (way_beside(graph.vertices[i], True), way_beside(graph.vertices[i], False))
            for i in keep
        ]
        self._boxes = np.array([lane.box for lane in self._lanes], dtype=np.float64).reshape(-1, 4)
        self._grid = _BoxGrid(self._boxes)
        # The lookups each point of a route asks, in the core: the same
        # arithmetic as `_along_numpy` and `_lateral_numpy`, without a numpy
        # call per lane per point. A lane's lines are handed over the first
        # time a point is found in it (`_give_lines`).
        self._geometry = _core.LaneGeometry(
            [lane.outline.tolist() for lane in self._lanes], self._boxes.tolist()
        )
        self._route_lanes: OrderedDict[bytes, tuple[RouteLanes | None]] = OrderedDict()
        self._route_lanes_lock = threading.Lock()

    def _give_lines(self, lanes: list[int]) -> None:
        """Hands ``lanes``' centrelines and bounds to the core's lookups,
        computing them first where they are not yet."""
        for k in lanes:
            lane = self._lanes[k]
            left, right = lane.bounds()
            self._geometry.set_lines(
                k,
                lane.points.tolist(),
                lane.stations.tolist(),
                lane.heading.tolist(),
                left.tolist(),
                right.tolist(),
            )

    def _along_each(
        self, points: list[list[float]], headings: list[float]
    ) -> list[list[tuple[int, float]]]:
        """:meth:`_along` of each of ``points`` (``[x, y]``), at once."""
        while True:
            found, missing = self._geometry.along_each(points, headings, _ALONG_LANELET_RAD)
            if not missing:
                return found
            self._give_lines(missing)

    def _along(self, p: np.ndarray, heading_rad: float) -> list[tuple[int, float]]:
        """The lanes ``p`` is in that run its way (within
        :data:`ALONG_LANELET_DEG` of ``heading_rad``), each with the station
        of its foot on the lane's centreline."""
        return self._along_each([[float(p[0]), float(p[1])]], [float(heading_rad)])[0]

    def _along_numpy(self, p: np.ndarray, heading_rad: float) -> list[tuple[int, float]]:
        """:meth:`_along`, in numpy: what the core's lookup is checked against."""
        x, y = float(p[0]), float(p[1])
        tolerance = math.radians(ALONG_LANELET_DEG)
        found: list[tuple[int, float]] = []
        for k in self._grid.holding(x, y):
            lane = self._lanes[k]
            if not lane.ring.strictly_contains(x, y) or len(lane.points) < 2:
                continue
            i, station = lane.project(p)
            off = abs((lane.heading[i] - heading_rad + math.pi) % (2.0 * math.pi) - math.pi)
            if off <= tolerance:
                found.append((int(k), station))
        return found

    def ways(
        self, position: tuple[float, float], heading_rad: float, length_m: float
    ) -> list[list[list[float]]]:
        """The ways a road user at ``position`` heading ``heading_rad`` goes,
        each a polyline in the ``local`` frame from where it is: along each
        lanelet it is in that runs its way (within :data:`ALONG_LANELET_DEG`),
        and on along the lanelets that follow, every branch, until the way
        has left the first junction it goes through or is ``length_m`` long.
        Empty when it is on no lanelet running its way.
        """
        p = np.asarray(position, dtype=np.float64)
        starts = self._along(p, heading_rad)
        ways: list[list[list[float]]] = []
        for start, station in starts:
            self._follow(start, station, [list(map(float, p))], 0.0, length_m, False, set(), ways)
        return ways

    def route_lanes(self, route_xy: np.ndarray) -> RouteLanes | None:
        """How a route (``(N, 2)``, the ``local`` frame) runs along the map's
        lanes: how far off the lane its first point is on each point is, m,
        positive to the left, measured continuously along the lanes it goes
        through, and the points where it moves onto the lane beside.
        ``None`` when no point is on a lane.

        Each point is read on the lanelet it is in that runs its way -- the
        one it was on, or one following it, or the one beside, before any
        other -- at its signed distance from that lanelet's centreline. Along
        lanelets that follow one another the distances join up (their
        centrelines do); onto the lane beside (a lanelet sharing a bound
        with it, the same way round, or beside the lanelet following it, or
        following the lanelet beside: Lanelet2's left and right) the move
        across is carried over, so the offset runs on from the lane the
        route set out on however the lanelets are cut; onto any other (a
        junction's lanelets overlap) the offset is held across the step. A
        point on no lane (on a bound, say) is read between the points either
        side that are (the nearest, at either end). The route's lane changes
        are the points it first reaches a lane beside on; a lane that bends,
        and a turn, keep to lanelets that follow one another and have none.

        Cached for the last few routes: a route sent again, as to an ego
        standing still, is not read again.
        """
        route = np.ascontiguousarray(route_xy, dtype=np.float64).reshape(-1, 2)
        key = route.tobytes()
        with self._route_lanes_lock:
            cached = self._route_lanes.get(key)
            if cached is not None:
                self._route_lanes.move_to_end(key)
                return cached[0]
        found = self._read_route_lanes(route)
        with self._route_lanes_lock:
            self._route_lanes[key] = (found,)
            while len(self._route_lanes) > _ROUTES_CACHED:
                self._route_lanes.popitem(last=False)
        return found

    def _read_route_lanes(self, route: np.ndarray) -> RouteLanes | None:
        if len(route) < 2:
            return None
        steps = np.diff(route, axis=0)
        headings = np.arctan2(steps[:, 1], steps[:, 0])
        # A point repeated, or one that does not advance, runs the way the
        # route did before it (after it, at its start).
        still = np.hypot(steps[:, 0], steps[:, 1]) <= 1e-9
        if still.all():
            return None
        for j in np.flatnonzero(still):
            headings[j] = headings[j - 1] if j > 0 else headings[np.flatnonzero(~still)[0]]
        headings = np.append(headings, headings[-1])
        # Each point's reading on a lane, the same each time it is asked for
        # (the lanes near it are weighed, then the one taken read again).
        readings: dict[tuple[int, bytes], tuple[float, float]] = {}

        def lateral(k: int, p: np.ndarray) -> tuple[float, float]:
            key = (k, p.tobytes())
            reading = readings.get(key)
            if reading is None:
                reading = readings[key] = self._lateral(k, p)
            return reading

        offsets: list[float | None] = []
        centres: list[float | None] = []
        ways_beside: list[tuple[str | None, str | None]] = []
        changes: list[int] = []
        lane: int | None = None
        # The lane the route was on before ``lane``: those following it are
        # ``lane``'s siblings, a junction's ways out of one edge.
        came_from: int | None = None
        shift = 0.0
        last_i = 0
        along = self._along_each(route.tolist(), headings.tolist())
        for i, (p, heading) in enumerate(zip(route, headings, strict=True)):
            here = [k for k, _ in along[i]]
            if not here:
                # On an edge between lanelets: read a millimetre on.
                on = p + _EDGE_STEP_M * np.array([math.cos(heading), math.sin(heading)])
                here = [k for k, _ in self._along(on, float(heading))]
            if not here:
                offsets.append(None)
                centres.append(None)
                ways_beside.append((None, None))
                continue
            if lane is None:
                lane = self._nearest(here, p, lateral)
                shift = 0.0
                offsets.append(lateral(lane, p)[1])
                centres.append(shift)
                ways_beside.append(self._beside_ways[lane])
                last_i = i
                continue
            following = [k for k in here if k in self._next[lane]]
            if lane in here:
                # Of lanelets that leave one edge and overlap (a junction's
                # ways out of it), the one the route keeps to the centre of:
                # they start on the same centre, so the offset carries on.
                siblings = [] if came_from is None else self._next[came_from]
                k = self._nearest([lane, *(j for j in here if j in siblings)], p, lateral)
            elif following:
                k = self._nearest(following, p, lateral)
                came_from = lane
            else:
                beside = [k for k in here if self._is_beside(lane, k)]
                k = beside[0] if beside else here[0]
                last = offsets[last_i]
                assert last is not None
                if beside:
                    changes.append(i)
                    moved = self._moved_across(lane, k, route[last_i], p, lateral)
                else:
                    moved = 0.0
                # The offset carries on from the last point's, moved across.
                shift = last + moved - lateral(k, p)[1]
                came_from = None
            lane = k
            offsets.append(shift + lateral(k, p)[1])
            centres.append(shift)
            ways_beside.append(self._beside_ways[k])
            last_i = i
        known = [i for i, o in enumerate(offsets) if o is not None]
        if not known:
            return None
        values = [offsets[i] for i in known]
        # A point on no lane is on the lane of the last point that is (the
        # first's, before any).
        held: list[float] = []
        centre = next(c for c in centres if c is not None)
        for c in centres:
            centre = centre if c is None else c
            held.append(float(centre))
        return RouteLanes(
            [float(v) for v in np.interp(range(len(offsets)), known, values)],
            changes,
            held,
            ways_beside,
        )

    def _nearest(
        self,
        lanes: list[int],
        p: np.ndarray,
        lateral: Callable[[int, np.ndarray], tuple[float, float]] | None = None,
    ) -> int:
        """Of ``lanes``, the one ``p`` is nearest the centreline of: the
        first, unless another is :data:`_NEARER_M` nearer (or it is in a
        tie, as where they fork, the one of lowest id). ``lateral`` reads
        ``p`` on a lane (:meth:`_lateral`, the default)."""
        lateral = self._lateral if lateral is None else lateral
        away = [abs(lateral(k, p)[1]) for k in lanes]
        best = min(range(len(lanes)), key=lambda i: (away[i], lanes[i]))
        return lanes[0] if away[0] <= away[best] + _NEARER_M else lanes[best]

    def _is_beside(self, lane: int, other: int) -> bool:
        """Whether ``other`` is the lane beside ``lane``: beside it, beside
        the lane following it, or following the lane beside it."""
        for along in (lane, *self._next[lane]):
            for beside in self._beside[along]:
                if beside is not None and (beside == other or other in self._next[beside]):
                    return True
        return False

    def _lateral(self, k: int, p: np.ndarray) -> tuple[float, float]:
        """Where ``p`` is along lane ``k``: the station of its foot on the
        lane's centreline, and how far left of the middle between the lane's
        bounds it is -- half the sum of its signed distances from the two,
        positive to the left of each. Not its distance from the centreline:
        Lanelet2's runs straight on past where a lane tapers, when its bounds
        have points far apart (a lane narrowing to a merge), and a route down
        the middle of the lane would read as moving across it.

        Read in the core (:meth:`_lateral_numpy`'s arithmetic), on a lane a
        point was found in (:meth:`_along`), whose lines it has."""
        if not self._geometry.has_lines(k):
            self._give_lines([k])
        return self._geometry.lateral(k, float(p[0]), float(p[1]))

    def _lateral_numpy(self, k: int, p: np.ndarray) -> tuple[float, float]:
        """:meth:`_lateral`, in numpy: what the core's reading is checked against."""
        lane = self._lanes[k]
        _, station = lane.project(p)
        (left, left_segments), (right, right_segments) = lane.bound_segments()
        return station, 0.5 * (
            _signed_distance(left, p, left_segments) + _signed_distance(right, p, right_segments)
        )

    def _moved_across(
        self,
        was: int,
        now: int,
        before: np.ndarray,
        after: np.ndarray,
        lateral: Callable[[int, np.ndarray], tuple[float, float]] | None = None,
    ) -> float:
        """How far a route moves across, positive left, from ``before`` on
        lane ``was`` to ``after`` on the lane beside, ``now``: measured on
        a lane both lie alongside, else across the route's own heading.
        ``lateral`` reads a point on a lane (:meth:`_lateral`, the default)."""
        lateral = self._lateral if lateral is None else lateral
        for k in (now, was):
            lane = self._lanes[k]
            s0, d0 = lateral(k, before)
            s1, d1 = lateral(k, after)
            end = float(lane.stations[-1])
            if 0.0 < s0 < end and 0.0 < s1 < end:
                return d1 - d0
        step = after - before
        length = math.hypot(step[0], step[1])
        if length <= 0.0:
            return 0.0
        # Across the way the lane it left runs, at its end.
        lane = self._lanes[was]
        t = lane.points[-1] - lane.points[-2]
        t = t / max(math.hypot(t[0], t[1]), 1e-12)
        return float(t[0] * step[1] - t[1] * step[0])

    def _follow(
        self,
        k: int,
        station: float,
        way: list[list[float]],
        travelled: float,
        length_m: float,
        been_in_junction: bool,
        seen: set[int],
        ways: list[list[list[float]]],
    ) -> None:
        lane = self._lanes[k]
        if been_in_junction and not lane.junction:
            ways.append(way)  # out of the junction: its way through it is read
            return
        seen = seen | {k}
        last = way[-1]
        for s, point in zip(lane.stations, lane.points, strict=True):
            if s <= station:
                continue
            step = math.dist(last, point)
            if travelled + step >= length_m:
                t = (length_m - travelled) / step if step > 0.0 else 0.0
                way.append([last[0] + t * (point[0] - last[0]), last[1] + t * (point[1] - last[1])])
                ways.append(way)
                return
            travelled += step
            last = [float(point[0]), float(point[1])]
            way.append(last)
        after = [j for j in self._next[k] if j not in seen]
        if not after or len(ways) >= _MAX_BRANCHES:
            ways.append(way)
            return
        for j in after:
            self._follow(
                j,
                0.0,
                list(way),
                travelled,
                length_m,
                been_in_junction or lane.junction,
                seen,
                ways,
            )
