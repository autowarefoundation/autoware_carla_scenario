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

import numpy as np

from stl_driver.lanelet2_osm import Osm
from stl_driver.stop_lines import _Graph, _is_junction, _Map, _strictly_inside, _View

__all__ = ["LanePaths"]

#: How far, in degrees, a road user's heading may run off the way a lanelet
#: it is in runs and still be on it: junction lanelets overlap, and one going
#: through a junction along one is across the others. The tolerance the
#: stop lines read a route against a lanelet with (``policy._ALONG_LANELET_DEG``).
ALONG_LANELET_DEG = 45.0
#: A way branches at most this many times: a junction's ways in and out,
#: with room for a lanelet split along the way.
_MAX_BRANCHES = 64


class _Lane:
    """A lanelet's outline, read up front, and its centreline, computed the
    first time a road user is found on it or goes along it (Lanelet2's
    computed centreline is the costly part, and a map has thousands)."""

    __slots__ = ("_points", "box", "junction", "outline", "view")

    def __init__(self, view: _View, junction: bool) -> None:
        self.view = view
        self._points: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self.outline = np.asarray(view.outline(), dtype=np.float64).reshape(-1, 2)
        self.box = np.array([*self.outline.min(axis=0), *self.outline.max(axis=0)])
        self.junction = junction

    def _centreline(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._points is None:
            points = np.asarray(self.view.centreline(), dtype=np.float64).reshape(-1, 2)
            steps = np.diff(points, axis=0)
            stations = np.concatenate(([0.0], np.cumsum(np.hypot(steps[:, 0], steps[:, 1]))))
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
        """The segment nearest ``point`` and the station of its foot."""
        a, b = self.points[:-1], self.points[1:]
        d = b - a
        length2 = np.einsum("ij,ij->i", d, d)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.clip(np.einsum("ij,ij->i", point - a, d) / length2, 0.0, 1.0)
        t = np.where(length2 > 0.0, t, 0.0)
        feet = a + t[:, None] * d
        i = int(np.argmin(np.hypot(*(feet - point).T)))
        return i, float(self.stations[i] + t[i] * math.sqrt(length2[i]))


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
        self._boxes = np.array([lane.box for lane in self._lanes], dtype=np.float64).reshape(-1, 4)

    def _along(self, p: np.ndarray, heading_rad: float) -> list[tuple[int, float]]:
        """The lanes ``p`` is in that run its way (within
        :data:`ALONG_LANELET_DEG` of ``heading_rad``), each with the station
        of its foot on the lane's centreline."""
        b = self._boxes
        near = np.flatnonzero(
            (b[:, 0] <= p[0]) & (p[0] <= b[:, 2]) & (b[:, 1] <= p[1]) & (p[1] <= b[:, 3])
        )
        tolerance = math.radians(ALONG_LANELET_DEG)
        found: list[tuple[int, float]] = []
        for k in near:
            lane = self._lanes[k]
            if not _strictly_inside(p[None, :], lane.outline)[0] or len(lane.points) < 2:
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

    def lane_change_offsets(
        self, route_xy: np.ndarray, ego_xy: tuple[float, float]
    ) -> list[float] | None:
        """Where a route (``(N, 2)``, the ``local`` frame) changes lanes: how
        far off the lane it sets out on it is at each of its points, m,
        positive to the left -- 0 along that lane, a lane's width once on the
        lane beside it. ``None`` when it changes no lanes ahead of the ego at
        ``ego_xy``.

        A lane change is where the route leaves the lanes it was in for the
        lane beside one of them (or beside the lane following it, or one
        following the lane beside, where the route crosses over at their
        ends): a lanelet sharing a bound with it, the same way round, as
        Lanelet2's routing graph relates the lanes either side of a lane
        change. A lane that bends, and a turn, keep to lanelets that follow
        one another, and are none. The first such change is read whose lane
        the ego is not yet past the end of: each point is measured from that
        lane's centreline (with the lane following it where the route
        crosses over at its end), points before it as the first on it, and
        points past its end as the last on it.
        """
        route = np.asarray(route_xy, dtype=np.float64).reshape(-1, 2)
        if len(route) < 2:
            return None
        steps = np.diff(route, axis=0)
        headings = np.arctan2(steps[:, 1], steps[:, 0])
        headings = np.append(headings, headings[-1])
        ego = np.asarray(ego_xy, dtype=np.float64)
        on: set[int] = set()
        for p, heading in zip(route, headings, strict=True):
            here = {k for k, _ in self._along(p, float(heading))}
            if not here:
                continue
            if on and not here & on:
                change = self._beside_of(on, here)
                if change is not None:
                    offsets = self._offsets_off(change, route, ego)
                    if offsets is not None:
                        return offsets
            on = here
        return None

    def _beside_of(self, was: set[int], now: set[int]) -> list[int] | None:
        """The lane of ``was`` (with the one following it that ``now`` is
        beside, when it is that one's) that the lanes of ``now`` are beside:
        a lane change from it; ``None`` when none is."""
        for k in sorted(was):
            for along in (k, *self._next[k]):
                for beside in self._beside[along]:
                    if beside is None:
                        continue
                    if beside in now or any(j in now for j in self._next[beside]):
                        return [k] if along == k else [k, along]
        return None

    def _offsets_off(
        self, lanes: list[int], route: np.ndarray, ego: np.ndarray
    ) -> list[float] | None:
        """How far off the centreline of ``lanes`` (one, or one and the one
        following it) each of ``route``'s points is, m, positive left; ``None``
        when the ego is past its end, or no point is alongside it."""
        line = np.concatenate([self._lanes[k].points for k in lanes])
        keep = np.concatenate(([True], np.hypot(*np.diff(line, axis=0).T) > 1e-9))
        line = line[keep]
        if len(line) < 2:
            return None
        a, d = line[:-1], np.diff(line, axis=0)
        length2 = np.einsum("ij,ij->i", d, d)
        stations = np.concatenate(([0.0], np.cumsum(np.sqrt(length2))))
        end = float(stations[-1])

        def foot(point: np.ndarray) -> tuple[float, float]:
            t = np.clip(np.einsum("ij,ij->i", point - a, d) / length2, 0.0, 1.0)
            feet = a + t[:, None] * d
            i = int(np.argmin(np.hypot(*(feet - point).T)))
            station = float(stations[i] + t[i] * math.sqrt(length2[i]))
            away = point - feet[i]
            side = float(d[i, 0] * away[1] - d[i, 1] * away[0])
            return station, math.copysign(float(np.hypot(*away)), side)

        if foot(ego)[0] >= end:
            return None
        read = [foot(p) for p in route]
        alongside = [i for i, (station, _) in enumerate(read) if 0.0 < station < end]
        if not alongside:
            return None
        first, last = read[alongside[0]][1], read[alongside[-1]][1]
        return [
            first if i < alongside[0] else last if i > alongside[-1] else read[i][1]
            for i in range(len(read))
        ]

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
