# SPDX-License-Identifier: Apache-2.0
"""The map lookups a policy step makes along its route -- where the route
runs along the lanes (``LanePaths.route_lanes``), the posted speeds along it
(``_SpeedLimits.spans``) and the junction ahead (``_Junctions.span_ahead``)
-- answer exactly as they did when every point was tested against every
lanelet with the arrays rebuilt each time: the lanelets near a point are
found from a grid, what the tests ask of a lanelet is worked out once, and
the tests themselves run in the core (``stl_driver._core.LaneGeometry``,
``SpeedLimitGeometry``, ``EvenOddIndex``), numpy's arithmetic in Rust.

The reference here is that earlier per-point computation, kept as it was.
Each is run over the rolling windows a session's route is sent as, a step
at a time along routes through a city map, and must give the same outputs,
bit for bit, at every step.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from stl_driver import _core
from stl_driver.lane_paths import _ALONG_LANELET_RAD, LanePaths
from stl_driver.lanelet2_osm import read_osm
from stl_driver.policy import (
    _SPEED_LIMIT_ALONG_DEG,
    _EvenOdd,
    _in_polygon,
    _Junctions,
    _nearest_on,
    _NearestOn,
    _SpeedLimits,
)
from stl_driver.stop_lines import _BoxGrid, _Ring, _strictly_inside

OSM = Path(__file__).resolve().parents[2] / "data" / "nishishinjuku.osm"


# -- the earlier per-point computation ---------------------------------------


def _reference_project(lane, point: np.ndarray) -> tuple[int, float]:
    a, b = lane.points[:-1], lane.points[1:]
    d = b - a
    length2 = np.einsum("ij,ij->i", d, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.clip(np.einsum("ij,ij->i", point - a, d) / length2, 0.0, 1.0)
    t = np.where(length2 > 0.0, t, 0.0)
    feet = a + t[:, None] * d
    i = int(np.argmin(np.hypot(*(feet - point).T)))
    return i, float(lane.stations[i] + t[i] * math.sqrt(length2[i]))


def _reference_signed_distance(line: np.ndarray, p: np.ndarray) -> float:
    if len(line) < 2:
        return 0.0
    a, d = line[:-1], np.diff(line, axis=0)
    length2 = np.einsum("ij,ij->i", d, d)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(length2 > 0.0, np.einsum("ij,ij->i", p - a, d) / length2, 0.0)
    feet = a + np.clip(t, 0.0, 1.0)[:, None] * d
    i = int(np.argmin(np.hypot(*(feet - p).T)))
    length = math.sqrt(length2[i])
    if length <= 0.0:
        return 0.0
    away = p - a[i]
    return float((d[i, 0] * away[1] - d[i, 1] * away[0]) / length)


class _ReferenceLanePaths(LanePaths):
    def _along_each(
        self, points: list[list[float]], headings: list[float]
    ) -> list[list[tuple[int, float]]]:
        return [self._along(np.array(p), h) for p, h in zip(points, headings, strict=True)]

    def _along(self, p: np.ndarray, heading_rad: float) -> list[tuple[int, float]]:
        b = self._boxes
        near = np.flatnonzero(
            (b[:, 0] <= p[0]) & (p[0] <= b[:, 2]) & (b[:, 1] <= p[1]) & (p[1] <= b[:, 3])
        )
        tolerance = math.radians(45.0)
        found: list[tuple[int, float]] = []
        for k in near:
            lane = self._lanes[k]
            if not _strictly_inside(p[None, :], lane.outline)[0] or len(lane.points) < 2:
                continue
            i, station = _reference_project(lane, p)
            off = abs((lane.heading[i] - heading_rad + math.pi) % (2.0 * math.pi) - math.pi)
            if off <= tolerance:
                found.append((int(k), station))
        return found

    def _lateral(self, k: int, p: np.ndarray) -> tuple[float, float]:
        lane = self._lanes[k]
        _, station = _reference_project(lane, p)
        left, right = lane.bounds()
        return station, 0.5 * (
            _reference_signed_distance(left, p) + _reference_signed_distance(right, p)
        )


class _ReferenceSpeedLimits(_SpeedLimits):
    def limit_at(self, point: np.ndarray, heading: float) -> float | None:
        x, y = float(point[0]), float(point[1])
        b = self.boxes
        near = np.flatnonzero((b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3]))
        best: tuple[float, float] | None = None
        for k in near:
            outline = self.outlines[k]
            if not _in_polygon(x, y, outline.points, outline.previous):
                continue
            distance, along = _nearest_on(self.centres[k], point)
            if (
                math.degrees(abs(math.remainder(heading - along, math.tau)))
                > _SPEED_LIMIT_ALONG_DEG
            ):
                continue
            if best is None or distance < best[0]:
                best = (distance, self.speeds[k])
        return None if best is None else best[1]


class _ReferenceJunctions(_Junctions):
    def inside(self, points: np.ndarray) -> np.ndarray:
        inside = np.zeros(len(points), dtype=bool)
        b = self.boxes
        for i, (x, y) in enumerate(points):
            near = np.flatnonzero((b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3]))
            inside[i] = any(_in_polygon(x, y, self.outlines[k]) for k in near)
        return inside


# -- routes through the map, and the windows they are sent as ----------------


@lru_cache(maxsize=1)
def _maps():
    osm = read_osm(str(OSM))
    return (
        (LanePaths(osm), _ReferenceLanePaths(osm)),
        (_SpeedLimits(osm), _ReferenceSpeedLimits(osm)),
        (_Junctions(osm), _ReferenceJunctions(osm)),
    )


def _route(lanes: LanePaths, start: int, length_m: float, wobble_m: float) -> np.ndarray:
    """A route from lane ``start`` on along the lanes following it (the
    first of each), ``length_m`` long, wandering ``wobble_m`` either side of
    their centrelines -- far enough, with a large one, to move onto the
    lane beside -- every 0.5 m."""
    k, points = start, [lanes._lanes[start].points]
    total = float(lanes._lanes[start].stations[-1])
    seen = {start}
    while total < length_m and lanes._next[k] and lanes._next[k][0] not in seen:
        k = lanes._next[k][0]
        seen.add(k)
        points.append(lanes._lanes[k].points[1:])
        total += float(lanes._lanes[k].stations[-1])
    line = np.concatenate(points)
    steps = np.hypot(*np.diff(line, axis=0).T)
    keep = np.concatenate(([True], steps > 1e-6))
    line = line[keep]
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(line, axis=0).T))))
    at = np.arange(0.0, s[-1], 0.5)
    xy = np.column_stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])])
    d = np.gradient(xy, axis=0)
    normal = np.column_stack([-d[:, 1], d[:, 0]]) / np.hypot(d[:, 0], d[:, 1])[:, None]
    return xy + (wobble_m * np.sin(at / 37.0))[:, None] * normal


def _windows(route: np.ndarray, horizon_m: float, step_m: float, advance_m: float):
    """The route's rolling windows: from each place along it, ``advance_m``
    apart, a point every ``step_m`` out to ``horizon_m`` (interpolated, as
    the runtime sends them)."""
    s = np.concatenate(([0.0], np.cumsum(np.hypot(*np.diff(route, axis=0).T))))
    here = 0.0
    while here + step_m < s[-1]:
        at = here + step_m * np.arange(int(horizon_m / step_m) + 1)
        at = at[at <= s[-1]]
        yield np.column_stack([np.interp(at, s, route[:, 0]), np.interp(at, s, route[:, 1])])
        here += advance_m


def _starts(lanes: LanePaths, count: int) -> list[int]:
    """``count`` lanes spread through the map, each with lanes following."""
    candidates = [k for k in range(len(lanes._lanes)) if lanes._next[k]]
    return candidates[:: max(1, len(candidates) // count)][:count]


@pytest.mark.parametrize("wobble_m", [0.0, 2.5])
def test_route_readings_match_the_per_point_computation(wobble_m: float) -> None:
    (lanes, reference), (limits, reference_limits), (junctions, reference_junctions) = _maps()
    windows = 0
    changes = 0
    junctions_met = 0
    for start in _starts(lanes, 4):
        route = _route(lanes, start, 260.0, wobble_m)
        for window in _windows(route, 100.0, 2.0, 5.3):
            windows += 1
            found = lanes._read_route_lanes(window)
            assert found == reference._read_route_lanes(window)
            changes += 0 if found is None else len(found.changes_at)
            assert limits.spans(window) == reference_limits.spans(window)
            span = junctions.span_ahead(window)
            assert span == reference_junctions.span_ahead(window)
            junctions_met += span is not None
    assert windows > 150
    assert junctions_met
    if wobble_m:
        assert changes  # the wander onto the lane beside is read


def test_ways_match_the_per_point_computation() -> None:
    (lanes, reference), _, _ = _maps()
    for start in _starts(lanes, 12):
        lane = lanes._lanes[start]
        for p, heading in zip(lane.points[:-1], lane.heading, strict=True):
            for off in (0.0, 0.7, -1.3):
                q = (float(p[0]) - off * math.sin(heading), float(p[1]) + off * math.cos(heading))
                assert lanes.ways(q, float(heading), 80.0) == reference.ways(
                    q, float(heading), 80.0
                )


# -- the pieces, at the edges ---------------------------------------------------


def _rings() -> list[np.ndarray]:
    (lanes, _), _, _ = _maps()
    return [lanes._lanes[k].outline for k in _starts(lanes, 40)] + [
        np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 3.0], [0.0, 3.0]]),
        np.array([[0.0, 0.0], [4.0, 0.0], [4.0, 0.0], [2.0, 2.0]]),  # a vertex repeated
        np.array([[0.0, 0.0], [1.0, 1.0]]),
        np.zeros((0, 2)),
    ]


def _probes(ring: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Points in, out, on the vertices and on the edges of ``ring``."""
    if not len(ring):
        return rng.uniform(-5.0, 5.0, (20, 2))
    lo, hi = ring.min(axis=0) - 1.0, ring.max(axis=0) + 1.0
    edge = np.roll(ring, -1, axis=0)
    t = rng.uniform(0.0, 1.0, (len(ring), 1))
    return np.concatenate(
        [
            rng.uniform(lo, hi, (200, 2)),
            ring,
            ring + t * (edge - ring),
            0.5 * (ring + edge),
            ring + 1e-13,
        ]
    )


def test_ring_is_strictly_inside() -> None:
    rng = np.random.default_rng(7)
    for ring in _rings():
        shape = _Ring(ring)
        points = _probes(ring, rng)
        expected = _strictly_inside(points, ring)
        assert [shape.strictly_contains(float(x), float(y)) for x, y in points] == list(expected)


def test_even_odd_is_in_polygon() -> None:
    rng = np.random.default_rng(11)
    for ring in _rings():
        if len(ring) < 1:
            continue
        shape = _EvenOdd(ring)
        for x, y in _probes(ring, rng):
            assert shape(x, y) == _in_polygon(x, y, ring)


def test_nearest_on_is_nearest_on() -> None:
    rng = np.random.default_rng(13)
    for ring in _rings():
        if len(ring) < 2:
            continue
        shape = _NearestOn(ring)
        for point in _probes(ring, rng):
            assert shape(point) == _nearest_on(ring, point)


def test_box_grid_finds_what_testing_every_box_does() -> None:
    rng = np.random.default_rng(17)
    corners = rng.uniform(-300.0, 300.0, (300, 2))
    sizes = rng.uniform(0.0, 80.0, (300, 2))
    boxes = np.concatenate([corners, corners + sizes], axis=1)
    boxes[:5] = [
        [-1e6, -1e6, 1e6, 1e6],  # over too many cells
        [0.0, 0.0, 0.0, 0.0],  # a point
        [-64.0, -32.0, 32.0, 64.0],  # on the cells' edges
        [np.nan, 0.0, 1.0, 1.0],
        [-np.inf, -1.0, np.inf, 1.0],
    ]
    grid = _BoxGrid(boxes)
    b = boxes
    probes = np.concatenate(
        [
            rng.uniform(-400.0, 400.0, (2000, 2)),
            boxes[:, :2],
            boxes[:, 2:],
            boxes[:, [0, 3]],
            [[0.0, 0.0], [-64.0, 64.0], [32.0, -32.0], [np.nan, 0.0], [np.inf, 0.0]],
        ]
    )
    for x, y in probes.tolist():
        near = (b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3])
        assert grid.holding(x, y) == [int(k) for k in np.flatnonzero(near)]


# -- the core's lookups, against the numpy ones ----------------------------------


def _bits(values) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


def test_core_ring_is_strictly_inside() -> None:
    """A lanelet the core has no lines for is named for each point strictly
    inside its outline: the ring test alone, as ``_Ring`` answers it."""
    rng = np.random.default_rng(19)
    for ring in _rings():
        geometry = _core.LaneGeometry([ring.tolist()], [[-1e9, -1e9, 1e9, 1e9]])
        points = _probes(ring, rng)
        shape = _Ring(ring)
        for x, y in points.tolist():
            _, missing = geometry.along_each([[x, y]], [0.0], _ALONG_LANELET_RAD)
            assert (missing == [0]) == shape.strictly_contains(x, y)


def test_core_even_odd_is_in_polygon() -> None:
    rng = np.random.default_rng(23)
    for ring in _rings():
        index = _core.EvenOddIndex(
            [ring.tolist()], [np.roll(ring, 1, axis=0).tolist()], [[-1e9, -1e9, 1e9, 1e9]]
        )
        points = _probes(ring, rng)
        assert index.inside_each(points.tolist()) == [_in_polygon(x, y, ring) for x, y in points]


def test_core_nearest_on_is_nearest_on() -> None:
    """The distance from a lanelet's centreline and the way it runs there,
    bit for bit: each ring read as the centreline of a lanelet whose
    outline holds every probe."""
    rng = np.random.default_rng(29)
    square = np.array([[-1e6, -1e6], [1e6, -1e6], [1e6, 1e6], [-1e6, 1e6]])
    for ring in _rings():
        if len(ring) < 2:
            continue
        nearest = _NearestOn(ring)
        geometry = _core.SpeedLimitGeometry(
            [square.tolist()],
            [np.roll(square, 1, axis=0).tolist()],
            [ring.tolist()],
            [nearest._ways],
            [[-1e6, -1e6, 1e6, 1e6]],
        )
        points = _probes(ring, rng)
        for point, found in zip(points, geometry.holding_each(points.tolist()), strict=True):
            ((k, distance, way),) = found
            expected = nearest(point)
            assert (k, _bits(distance), way) == (0, _bits(expected[0]), expected[1])


def test_core_lane_readings_are_the_numpy_ones() -> None:
    """Where a point is along and across each lane it is in, read in the
    core, is ``_along_numpy``'s and ``_lateral_numpy``'s, bit for bit: at
    points all over each lane, on its vertices and its edges, every way."""
    (lanes, _), _, _ = _maps()
    rng = np.random.default_rng(31)
    read = 0
    for k in _starts(lanes, 60):
        lane = lanes._lanes[k]
        heading = float(lane.heading[0])
        for p in _probes(lane.outline, rng):
            for h in (heading, heading + 0.7, heading + math.pi, float(rng.uniform(-4.0, 4.0))):
                found = lanes._along(p, h)
                expected = lanes._along_numpy(p, h)
                assert [(j, _bits(s)) for j, s in found] == [(j, _bits(s)) for j, s in expected]
                for j, _ in expected:
                    assert _bits(lanes._lateral(j, p)) == _bits(lanes._lateral_numpy(j, p))
                    read += 1
    assert read > 1000


def test_the_core_is_given_a_lanes_lines_once_a_point_is_found_in_it() -> None:
    """A lane's centreline is computed when a point is first found in it
    (Lanelet2's is the costly part), and handed to the core then: until it
    is, a lookup in the lane names it instead of answering, and once it is,
    it answers."""
    lanes = LanePaths(read_osm(str(OSM)))
    geometry = lanes._geometry

    def inside(k: int) -> tuple[np.ndarray, float] | None:
        """A point in lane ``k``, halfway across it at its left bound's
        first point, and the way that bound runs there."""
        left, right = lanes._lanes[k].bounds()
        p = 0.5 * (left[0] + left[1] + right[0] + right[1]) / 2.0
        if not _Ring(lanes._lanes[k].outline).strictly_contains(*p):
            return None
        return p, math.atan2(left[1, 1] - left[0, 1], left[1, 0] - left[0, 0])

    k, (p, heading) = next((k, at) for k in _starts(lanes, 40) if (at := inside(k)) is not None)
    lane = lanes._lanes[k]
    assert not geometry.has_lines(k)
    assert lane._points is None
    found, missing = geometry.along_each([p.tolist()], [heading], _ALONG_LANELET_RAD)
    assert k in missing
    assert found == [[]]
    lanes._along(p, heading)
    assert geometry.has_lines(k)
    assert lane._points is not None
    found, missing = geometry.along_each([p.tolist()], [heading], _ALONG_LANELET_RAD)
    assert k not in missing
    assert found[0] == lanes._along_numpy(p, heading)
    with pytest.raises(ValueError, match="lines are not given"):
        _core.LaneGeometry([lane.outline.tolist()], [lane.box.tolist()]).lateral(0, *p)
    with pytest.raises(ValueError, match="no lanelet"):
        geometry.lateral(len(lanes._lanes), *p)
    with pytest.raises(ValueError, match="stations"):
        geometry.set_lines(k, lane.points.tolist(), [0.0], lane.heading.tolist(), [], [])
