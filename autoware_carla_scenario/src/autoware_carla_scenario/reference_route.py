"""The route the ego is expected to drive, and how far it kept to it.

AlpaSim judges a run against the ego's logged ground-truth trajectory
(``src/eval/src/eval/scorers/ground_truth.py``): how far along it the ego got,
how far from it the ego strayed.  A CARLA scenario has no logged drive, so it
gives that trajectory itself: a :class:`ReferenceRoute`, CARLA world points,
optionally timed, handed to the
:class:`~autoware_carla_scenario.conditions.MetricCondition` that judges one
of the route metrics (``progress``, ``progress_rel``,
``dist_to_gt_trajectory``, ``dist_to_gt_location``, ``gt_dist_traveled_m``;
docs/metrics.md, "Route").

Once the run is over, the replay of its frames
(:mod:`~autoware_carla_scenario.metric_batch`) reads the ego's track off the
frames -- the centre of its box on the ground, the point AlpaSim measures
(the centroid of the ego's polygon) -- and :func:`route_readings` compares it
with the route frame by frame, as AlpaSim's ``GroundTruthScorer`` does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "ReferenceRoute",
    "RouteReading",
    "route_readings",
]


@dataclass(frozen=True)
class ReferenceRoute:
    """The route the ego is expected to drive: AlpaSim's ground-truth
    trajectory of the ego.

    Attributes:
        points: The route's points in order, CARLA world ``(x, y)`` in metres:
            at least two, and the route longer than zero.
        times_s: When the ego is expected at each point, in the run's
            simulated seconds (the clock of the run's frames, ``0`` as the
            scenario starts), strictly increasing; ``None`` for a route that
            says where but not when.  ``progress_rel`` and
            ``dist_to_gt_location`` need it.

    Raises:
        ValueError: Fewer than two points, a point or time that is not
            finite, a route of zero length, times not one per point, or
            times not strictly increasing.
    """

    points: tuple[tuple[float, float], ...]
    times_s: Optional[tuple[float, ...]] = None

    def __init__(
        self,
        points: Sequence[Sequence[float]],
        times_s: Optional[Sequence[float]] = None,
    ) -> None:
        held: list[tuple[float, float]] = []
        for point in points:
            if len(point) != 2:
                raise ValueError(
                    f"ReferenceRoute: a point is (x, y), not {tuple(point)!r}"
                )
            x, y = float(point[0]), float(point[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"ReferenceRoute: point {(x, y)!r} is not finite")
            held.append((x, y))
        if len(held) < 2:
            raise ValueError("ReferenceRoute: a route needs at least two points")
        length = sum(
            math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(held, held[1:])
        )
        if length <= 0.0:
            raise ValueError("ReferenceRoute: the route has zero length")
        times: Optional[tuple[float, ...]] = None
        if times_s is not None:
            times = tuple(float(t) for t in times_s)
            if len(times) != len(held):
                raise ValueError(
                    f"ReferenceRoute: {len(times)} times for {len(held)} points"
                )
            if not all(math.isfinite(t) for t in times):
                raise ValueError("ReferenceRoute: a time is not finite")
            if any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError("ReferenceRoute: times must strictly increase")
        object.__setattr__(self, "points", tuple(held))
        object.__setattr__(self, "times_s", times)

    @property
    def timed(self) -> bool:
        """Whether the route says when the ego is expected at its points."""
        return self.times_s is not None

    @property
    def length_m(self) -> float:
        """The route's length, metres."""
        return _length(np.asarray(self.points, dtype=float))

    def position_at(self, t: float) -> tuple[float, float]:
        """Where the ego is expected at *t* (the run's seconds), interpolated
        linearly between the points; held at the first or the last point
        before or after the route's times.

        Raises:
            ValueError: The route is not timed.
        """
        times = self.times_s
        if times is None:
            raise ValueError("ReferenceRoute.position_at: the route is not timed")
        xs = [p[0] for p in self.points]
        ys = [p[1] for p in self.points]
        return (float(np.interp(t, times, xs)), float(np.interp(t, times, ys)))


@dataclass(frozen=True)
class RouteReading:
    """How the ego kept to its route in one frame, under AlpaSim's names.

    Every value is ``None`` in a frame without an ego; :attr:`progress_rel`
    and :attr:`dist_to_gt_location` are ``None`` for a route that is not
    timed, and :attr:`progress_rel` while the route so far has no length.

    Attributes:
        progress: How far along the whole route the point of it nearest the
            ego is, as a fraction of its length, ``[0, 1]``.
        progress_rel: The same along the route so far: the route sampled at
            the run's frames up to this one, as a fraction of its length.
        dist_to_gt_trajectory: Metres from the ego to the nearest point of
            the whole route, whenever the route is there.
        dist_to_gt_location: Metres from the ego to where the route has it
            at the frame's time.
        gt_dist_traveled_m: The route's whole length, metres.
    """

    progress: Optional[float]
    progress_rel: Optional[float]
    dist_to_gt_trajectory: Optional[float]
    dist_to_gt_location: Optional[float]
    gt_dist_traveled_m: Optional[float]


_UNREAD = RouteReading(None, None, None, None, None)


def _length(points: np.ndarray) -> float:
    """The length of the polyline through *points* (``n x 2``)."""
    if len(points) < 2:
        return 0.0
    return float(np.hypot(*(points[1:] - points[:-1]).T).sum())


def _project(points: np.ndarray, p: tuple[float, float]) -> tuple[float, float]:
    """The distance from *p* to the polyline through *points* (``n x 2``,
    ``n >= 2``) and how far along it, in metres, its nearest point is: the
    first such point, as shapely's ``project`` takes it."""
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


def route_readings(
    route: ReferenceRoute,
    track: Sequence[Optional[tuple[float, float, float]]],
) -> list[RouteReading]:
    """How the ego kept to *route* in each frame of *track*.

    As AlpaSim's ``GroundTruthScorer``: the ego's first two frames are not
    measured but given its values for them -- ``0`` for the distances,
    ``1`` for ``progress_rel``, and ``progress`` rising evenly from ``0`` to
    its third frame's -- and a frame's ``progress_rel`` is measured on the
    route sampled at the times of the frames with an ego up to it.

    Args:
        route: The route.
        track: Each frame's ``(time, x, y)``: the run's seconds and the
            centre of the ego's box on the ground, CARLA world metres;
            ``None`` for a frame without an ego.

    Returns:
        One reading a frame of *track*, in order.
    """
    points = np.asarray(route.points, dtype=float)
    total = _length(points)
    timed = route.times_s is not None
    present = [i for i, entry in enumerate(track) if entry is not None]
    expected = np.zeros((0, 2))
    if timed and present:
        expected = np.array(
            [route.position_at(_entry(track, i)[0]) for i in present], dtype=float
        )
    readings: list[RouteReading] = [_UNREAD] * len(track)
    measured: list[RouteReading] = []
    for n, i in enumerate(present):
        _, x, y = _entry(track, i)
        gap, along = _project(points, (x, y))
        progress_rel: Optional[float] = None
        location: Optional[float] = None
        if timed:
            ex, ey = expected[n]
            location = math.hypot(x - float(ex), y - float(ey))
            so_far = expected[: n + 1]
            so_far_length = _length(so_far)
            if so_far_length > 0.0:
                progress_rel = _project(so_far, (x, y))[1] / so_far_length
        measured.append(RouteReading(along / total, progress_rel, gap, location, total))
    # AlpaSim's first two steps: given, not measured.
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


def _entry(
    track: Sequence[Optional[tuple[float, float, float]]], i: int
) -> tuple[float, float, float]:
    entry = track[i]
    assert entry is not None
    return entry
