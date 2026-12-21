"""``route_readings`` reads a route in near-linear time, as it read it (#3812).

``_old_route_readings`` is the quadratic reading it replaced, copied verbatim
(with its ``_length`` and ``_project``): each frame projected the ego onto the
whole prefix of the route sampled so far and summed that prefix's length.
The new reading must find the same nearest segment -- the first of equally
near ones -- and so the same gaps, bit for bit; the lengths along the route
are cumulative sums now, so they may differ from the old pairwise sums in
their last bits.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence

import numpy as np
import pytest

from autoware_carla_scenario import reference_route
from autoware_carla_scenario.reference_route import (
    ReferenceRoute,
    RouteReading,
    _Polyline,
    route_readings,
)

Track = list[Optional[tuple[float, float, float]]]


def _old_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.hypot(*(points[1:] - points[:-1]).T).sum())


def _old_project(points: np.ndarray, p: tuple[float, float]) -> tuple[float, float]:
    a = points[:-1]
    d = points[1:] - a
    lengths = np.hypot(d[:, 0], d[:, 1])
    length2 = lengths * lengths
    rel = np.array(p, dtype=float) - a
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(length2 > 0.0, (rel * d).sum(axis=1) / length2, 0.0)
    k = np.clip(k, 0.0, 1.0)
    nearest = a + d * k[:, None]
    gaps = np.hypot(nearest[:, 0] - p[0], nearest[:, 1] - p[1])
    i = int(np.argmin(gaps))
    before = float(lengths[:i].sum())
    return float(gaps[i]), before + float(k[i] * lengths[i])


def _old_route_readings(
    route: ReferenceRoute,
    track: Sequence[Optional[tuple[float, float, float]]],
) -> list[RouteReading]:
    points = np.asarray(route.points, dtype=float)
    total = _old_length(points)
    timed = route.times_s is not None
    present = [i for i, entry in enumerate(track) if entry is not None]
    expected = np.zeros((0, 2))
    if timed and present:
        expected = np.array(
            [route.position_at(_old_entry(track, i)[0]) for i in present],
            dtype=float,
        )
    readings: list[RouteReading] = [reference_route._UNREAD] * len(track)
    measured: list[RouteReading] = []
    for n, i in enumerate(present):
        _, x, y = _old_entry(track, i)
        gap, along = _old_project(points, (x, y))
        progress_rel: Optional[float] = None
        location: Optional[float] = None
        if timed:
            ex, ey = expected[n]
            location = math.hypot(x - float(ex), y - float(ey))
            so_far = expected[: n + 1]
            so_far_length = _old_length(so_far)
            if so_far_length > 0.0:
                progress_rel = _old_project(so_far, (x, y))[1] / so_far_length
        measured.append(RouteReading(along / total, progress_rel, gap, location, total))
    if len(measured) > 2:
        third = measured[2].progress
        assert third is not None
        for n in (0, 1):
            measured[n] = RouteReading(
                third * n / 2.0,
                1.0 if timed else None,
                0.0,
                0.0 if timed else None,
                total,
            )
    else:
        for n in range(len(measured)):
            measured[n] = RouteReading(
                0.0, 1.0 if timed else None, 0.0, 0.0 if timed else None, total
            )
    for n, i in enumerate(present):
        readings[i] = measured[n]
    return readings


def _old_entry(
    track: Sequence[Optional[tuple[float, float, float]]], i: int
) -> tuple[float, float, float]:
    entry = track[i]
    assert entry is not None
    return entry


def _same(new: Optional[float], old: Optional[float], *, exact: bool) -> bool:
    if new is None or old is None:
        return new is old
    if math.isnan(old):
        return math.isnan(new)
    if exact:
        return new == old
    return math.isclose(new, old, rel_tol=1e-9, abs_tol=1e-12)


def _assert_same_readings(route: ReferenceRoute, track: Track) -> None:
    new = route_readings(route, track)
    old = _old_route_readings(route, track)
    assert len(new) == len(old)
    for frame, (a, b) in enumerate(zip(new, old)):
        # The gaps are found on the same segment, so they are the very same.
        assert _same(a.dist_to_gt_trajectory, b.dist_to_gt_trajectory, exact=True)
        assert _same(a.dist_to_gt_location, b.dist_to_gt_location, exact=True)
        assert _same(a.gt_dist_traveled_m, b.gt_dist_traveled_m, exact=True)
        assert _same(a.progress, b.progress, exact=False), (frame, a, b)
        assert _same(a.progress_rel, b.progress_rel, exact=False), (frame, a, b)


# ---------------------------------------------------------------------------
# Routes and drives, random and adversarial
# ---------------------------------------------------------------------------


def _random_walk(rng: random.Random, n: int, step: float) -> list[tuple[float, float]]:
    x, y, heading = rng.uniform(-100, 100), rng.uniform(-100, 100), 0.0
    points = [(x, y)]
    for _ in range(n - 1):
        heading += rng.gauss(0.0, 0.6)
        length = step * rng.random()
        x += length * math.cos(heading)
        y += length * math.sin(heading)
        points.append((x, y))
    return points


def _lattice_walk(rng: random.Random, n: int) -> list[tuple[float, float]]:
    """Integer points, stalls and reversals included: exact ties galore."""
    x, y = 0, 0
    points = [(0.0, 0.0)]
    for _ in range(n - 1):
        dx, dy = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1), (0, 0)])
        x, y = x + dx, y + dy
        points.append((float(x), float(y)))
    return points


def _circle(laps: float, n: int, radius: float = 20.0) -> list[tuple[float, float]]:
    return [
        (
            radius * math.cos(2 * math.pi * laps * i / (n - 1)),
            radius * math.sin(2 * math.pi * laps * i / (n - 1)),
        )
        for i in range(n)
    ]


def _back_and_forth(n: int) -> list[tuple[float, float]]:
    """Out and back along one line, again and again: every point many times."""
    return [(float(10 - abs(i % 20 - 10)), 0.0) for i in range(n)]


def _drive_along(
    rng: random.Random,
    points: list[tuple[float, float]],
    frames: int,
    noise: float,
    duration: float,
    gaps: bool = False,
) -> Track:
    """An ego following *points* loosely, timed over *duration* seconds and
    driving on past the route's end; with *gaps*, frames without an ego."""
    track: Track = []
    for f in range(frames):
        if gaps and rng.random() < 0.1:
            track.append(None)
            continue
        t = 1.2 * duration * f / max(frames - 1, 1) - 0.1 * duration
        j = min(int(len(points) * f / frames), len(points) - 1)
        px, py = points[j]
        track.append((t, px + rng.gauss(0.0, noise), py + rng.gauss(0.0, noise)))
    return track


def _timed(points: list[tuple[float, float]], duration: float) -> ReferenceRoute:
    n = len(points)
    return ReferenceRoute(points, [duration * i / (n - 1) for i in range(n)])


@pytest.mark.parametrize("seed", range(12))
def test_random_routes_read_as_before(seed: int) -> None:
    rng = random.Random(seed)
    points = _random_walk(rng, rng.randint(2, 120), step=rng.choice([0.5, 5.0]))
    if seed % 3 == 0:
        points = points + points[::-1]  # turn back along itself
    frames = rng.randint(1, 400)
    noise = rng.choice([0.0, 0.5, 5.0, 50.0])
    track = _drive_along(rng, points, frames, noise, 30.0, gaps=seed % 2 == 0)
    _assert_same_readings(_timed(points, 30.0), track)
    _assert_same_readings(ReferenceRoute(points), track)


@pytest.mark.parametrize("seed", range(6))
def test_lattice_routes_break_ties_as_before(seed: int) -> None:
    rng = random.Random(100 + seed)
    points = _lattice_walk(rng, 200)
    if all(p == points[0] for p in points):
        points.append((points[0][0] + 1.0, points[0][1]))
    # The ego on lattice points and half-points too: equidistant segments.
    track: Track = [
        (0.05 * f, float(rng.randint(-8, 8)) / 2, float(rng.randint(-8, 8)) / 2)
        for f in range(400)
    ]
    _assert_same_readings(_timed(points, 10.0), track)
    _assert_same_readings(ReferenceRoute(points), track)


@pytest.mark.parametrize(
    "points",
    [
        _circle(laps=5.0, n=300),
        _back_and_forth(300),
        [(0.0, 0.0), (0.0, 0.0), (10.0, 0.0), (10.0, 0.0), (10.0, 0.0), (0.0, 0.0)],
        [(0.0, 0.0), (1.0, 0.0)],
    ],
    ids=["loops", "back-and-forth", "zero-length-segments", "one-segment"],
)
def test_adversarial_routes_read_as_before(points: list[tuple[float, float]]) -> None:
    rng = random.Random(7)
    for noise in (0.0, 1.0, 30.0):
        track = _drive_along(rng, points, 500, noise, 20.0)
        _assert_same_readings(_timed(points, 20.0), track)
        _assert_same_readings(ReferenceRoute(points), track)


def test_an_ego_that_stays_put_or_far_away_reads_as_before() -> None:
    points = _random_walk(random.Random(3), 50, step=4.0)
    route = _timed(points, 10.0)
    still: Track = [(0.02 * f, 5.0, -3.0) for f in range(600)]
    far: Track = [(0.02 * f, 1e5, 1e5 + f) for f in range(600)]
    # Frames far past the route's end: the route so far stalls at its end.
    late: Track = [(50.0 + f, points[-1][0], points[-1][1]) for f in range(300)]
    for track in (still, far, late, still[:2], still[:1], []):
        _assert_same_readings(route, track)


def test_a_frame_whose_time_is_not_a_number_reads_as_before() -> None:
    points = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    track: Track = [(0.5 * f, f * 0.4, 0.1) for f in range(40)]
    track[20] = (math.nan, 8.0, 0.1)
    _assert_same_readings(_timed(points, 10.0), track)


@pytest.mark.parametrize("seed", range(4))
def test_every_prefix_is_projected_onto_the_same_segment(seed: int) -> None:
    """The projection itself, against a search of the whole prefix."""
    rng = random.Random(200 + seed)
    walks = [
        _random_walk(rng, 150, 3.0),
        _lattice_walk(rng, 150),
        _circle(3.0, 150),
        _back_and_forth(150),
    ]
    points = np.array(walks[seed], dtype=float)
    polyline = _Polyline(points)
    for segments in range(1, len(points)):
        prefix = points[: segments + 1]
        for _ in range(4):
            p = (rng.uniform(-30, 30), rng.uniform(-30, 30))
            if seed == 1:
                p = (float(round(p[0])), float(round(p[1])))
            gap, along = polyline.project(p, segments)
            old_gap, old_along = _old_project(prefix, p)
            assert gap == old_gap
            assert math.isclose(along, old_along, rel_tol=1e-9, abs_tol=1e-12)
        assert math.isclose(
            float(polyline.cumulative[segments]),
            _old_length(prefix),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )


def test_a_long_drive_reads_a_bounded_number_of_segments_a_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not a timing: the segments the projections look at, counted.  The old
    reading looked at every segment of the route so far, ``n * n / 2`` of
    them over ``n`` frames."""
    examined = [0]
    gaps = _Polyline._gaps

    def counted(
        self: _Polyline, lo: int, hi: int, p: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        examined[0] += hi - lo
        return gaps(self, lo, hi, p)

    monkeypatch.setattr(_Polyline, "_gaps", counted)
    rng = random.Random(11)
    points = _random_walk(rng, 400, step=5.0)
    frames = 4000
    route_readings(_timed(points, 200.0), _drive_along(rng, points, frames, 1.0, 200.0))
    # Two projections a frame (the whole route and the route so far), each a
    # handful of leaves; the old reading examined ~frames**2 / 2 = 8e6.
    assert examined[0] < 2 * frames * 8 * reference_route._LEAF
