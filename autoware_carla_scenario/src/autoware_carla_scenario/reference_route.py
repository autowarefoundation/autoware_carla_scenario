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

A route can also be given in Autoware's ``map`` frame, as the scenario editor
gives it: a :class:`MapRoute` -- points in the ``map`` frame, or a route of
lanelets along their centrelines, timed by a speed -- which the runner turns
into a :class:`ReferenceRoute` on the run's map once the run is over
(:meth:`MapRoute.resolve`).

Once the run is over, the replay of its frames
(:mod:`~autoware_carla_scenario.metric_batch`) reads the ego's track off the
frames -- the centre of its box on the ground, the point AlpaSim measures
(the centroid of the ego's polygon) -- and :func:`route_readings` compares it
with the route frame by frame, as AlpaSim's ``GroundTruthScorer`` does.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Union

import numpy as np

from .number_settings import finite_number_setting, number_setting
from .value_text import shown

__all__ = [
    "MapRoute",
    "ROUTE_SOURCES",
    "ReferenceRoute",
    "RouteInput",
    "RouteReading",
    "authored_reference_route",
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
        ValueError: Fewer than two points, a coordinate or time that is not
            a finite number (a bool, a string), a route of zero length,
            times not one per point, or times not strictly increasing.
    """

    points: tuple[tuple[float, float], ...]
    times_s: Optional[tuple[float, ...]] = None

    def __init__(
        self,
        points: Sequence[Sequence[float]],
        times_s: Optional[Sequence[float]] = None,
    ) -> None:
        held: list[tuple[float, float]] = []
        for i, point in enumerate(points):
            if len(point) != 2:
                raise ValueError(
                    f"ReferenceRoute: a point is (x, y), not {tuple(point)!r}"
                )
            # Not True as 1 nor "1" as 1.0, as MapRoute (#3949).
            held.append(_coordinates("ReferenceRoute", i, point[0], point[1]))
        if len(held) < 2:
            raise ValueError("ReferenceRoute: a route needs at least two points")
        length = sum(
            math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(held, held[1:])
        )
        if length <= 0.0:
            raise ValueError("ReferenceRoute: the route has zero length")
        times: Optional[tuple[float, ...]] = None
        if times_s is not None:
            times = tuple(
                finite_number_setting(f"ReferenceRoute: time {i}", t)
                for i, t in enumerate(times_s)
            )
            if len(times) != len(held):
                raise ValueError(
                    f"ReferenceRoute: {len(times)} times for {len(held)} points"
                )
            if any(b <= a for a, b in zip(times, times[1:])):
                raise ValueError("ReferenceRoute: times must strictly increase")
        object.__setattr__(self, "points", tuple(held))
        object.__setattr__(self, "times_s", times)

    @property
    def timed(self) -> bool:
        """Whether the route says when the ego is expected at its points."""
        return self.times_s is not None

    def resolve(self) -> ReferenceRoute:
        """The route in CARLA's world frame: this one, which is."""
        return self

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


def _coordinates(owner: str, index: int, x: Any, y: Any) -> tuple[float, float]:
    """Point *index*'s ``(x, y)`` as finite floats: a number, numpy's
    included, but not a bool nor a string, which ``float()`` alone reads as
    1.0 (#3949).

    Raises:
        ValueError: naming *owner* and the point.
    """
    return (
        finite_number_setting(f"{owner}: point {index} x", x),
        finite_number_setting(f"{owner}: point {index} y", y),
    )


def _lanelet_id(value: Any) -> int:
    """A route's lanelet id: a whole number, ``242`` or ``242.0``.

    Raises:
        ValueError: A bool, or a number that is not whole (#3186).
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"MapRoute: a lanelet id must be a whole number, not {value!r}"
        )
    if isinstance(value, (int, np.integer)):
        return int(value)
    refused = ValueError(
        f"MapRoute: a lanelet id must be a whole number, not {shown(value)}"
    )
    try:
        if isinstance(value, str):
            # "242.0" too, as the docstring says, not int()'s own error (#3285).
            text = value.strip()
            return (
                int(text) if text.lstrip("+-").isdigit() else _lanelet_id(float(text))
            )
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise refused from None
    if not math.isfinite(number) or not number.is_integer():
        raise refused
    return int(number)


@dataclass(frozen=True)
class MapRoute:
    """A route in Autoware's ``map`` frame, placed on the run's map once the
    run is over (:meth:`resolve`): the route the scenario editor gives.

    Exactly one of :attr:`points` and :attr:`lanelet_ids` is given.

    Attributes:
        points: The route's points, ``map``-frame ``(x, y)`` in metres (the
            frame :class:`~autoware_carla_scenario.trajectory.model.MapPose`
            is in): at least two.  The route is not timed.
        lanelet_ids: A route of lanelets, in the order the ego drives them,
            each starting within 8 m of where the one before it ends
            (:func:`~.coordinate.transform.check_lanelet_follows`; the lane
            beside, starting back where it started, does not): the route
            runs along their centrelines (moved by
            :attr:`lateral_offset_m`), from the first one's start to the
            last one's end, straight on across a gap from one's end to the
            next one's start.
        speed_kmh: For :attr:`lanelet_ids`: the speed the route is timed
            at, across a gap between lanelets too, the ego expected at the
            first lanelet's start at :attr:`start_s`; ``0`` leaves it
            untimed.
        start_s: For a timed route: when, in the run's seconds, the ego is
            expected at its start.
        lateral_offset_m: For :attr:`lanelet_ids`: how far from the
            centrelines the route runs, positive to the left.

    Raises:
        ValueError: Neither or both of the points and the lanelets, fewer
            than two points or points all at one place, a value that is not
            a finite number (a bool, a string), a negative speed, a lanelet
            id that is not a whole number, or a speed, start or offset given
            with points.
    """

    points: tuple[tuple[float, float], ...] = ()
    lanelet_ids: tuple[int, ...] = ()
    speed_kmh: float = 0.0
    start_s: float = 0.0
    lateral_offset_m: float = 0.0

    def __post_init__(self) -> None:
        # finite_number_setting, as the numbers below: not True as 1 nor
        # "1" as 1.0 (#3949).
        points = tuple(
            _coordinates("MapRoute", i, x, y) for i, (x, y) in enumerate(self.points)
        )
        # int() alone would read 242.7 as 242 and True as 1 (#3186).
        lanelets = tuple(_lanelet_id(i) for i in self.lanelet_ids)
        if bool(points) == bool(lanelets):
            raise ValueError("MapRoute: give the route's points or its lanelets")
        # A number, not True as 1 nor a string the comparisons below fail
        # on with a TypeError (#3285).
        numbers = tuple(
            finite_number_setting(f"MapRoute: {name}", value)
            for name, value in (
                ("speed_kmh", self.speed_kmh),
                ("start_s", self.start_s),
                ("lateral_offset_m", self.lateral_offset_m),
            )
        )
        if points:
            if len(points) < 2:
                raise ValueError("MapRoute: a route needs at least two points")
            if all(a == b for a, b in zip(points, points[1:])):
                # As ReferenceRoute refuses it, but now: resolve() runs only
                # once the run is over (#3285).
                raise ValueError("MapRoute: the route has zero length")
            if any(v != 0.0 for v in numbers):
                raise ValueError(
                    "MapRoute: a route of points takes no speed, start or "
                    "offset: those time and move a route of lanelets"
                )
        speed_kmh, start_s, lateral_offset_m = numbers
        if speed_kmh < 0.0:
            raise ValueError("MapRoute: the speed must not be negative")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "lanelet_ids", lanelets)
        object.__setattr__(self, "speed_kmh", speed_kmh)
        object.__setattr__(self, "start_s", start_s)
        object.__setattr__(self, "lateral_offset_m", lateral_offset_m)

    @property
    def timed(self) -> bool:
        """Whether the route says when the ego is expected where: a route of
        lanelets with a speed."""
        return bool(self.lanelet_ids) and self.speed_kmh > 0.0

    def resolve(self) -> ReferenceRoute:
        """The route in CARLA's world frame, on the loaded map.

        Raises:
            ValueError: A point or a lanelet cannot be placed on the map, or
                a lanelet does not start within 8 m of where the one before
                it ends (#4363).
        """
        # Imported here: placing needs the loaded map, which the editor
        # process -- building a MapRoute without a simulator -- never loads.
        from .trajectory.authored import _lanelet_path  # noqa: PLC0415
        from .trajectory.model import (  # noqa: PLC0415
            MapPose,
            Trajectory,
            TrajectoryVertex,
        )
        from .trajectory.resolve import resolve_trajectory  # noqa: PLC0415

        name = "reference route"
        if self.points:
            trajectory = Trajectory(
                name, [TrajectoryVertex(MapPose(x, y)) for x, y in self.points]
            )
        else:
            trajectory = _lanelet_path(
                name,
                list(self.lanelet_ids),
                self.speed_kmh or None,
                self.lateral_offset_m,
            )
        resolved = resolve_trajectory(trajectory)
        times = resolved.times
        return ReferenceRoute(
            list(zip(resolved.xs, resolved.ys)),
            None if times is None else [self.start_s + t for t in times],
        )


#: What a route a metric reads the ego against is given as.
RouteInput = Union[ReferenceRoute, MapRoute]

#: Where the scenario editor's Metric card takes its route from: none, points
#: in the ``map`` frame, or a route of lanelets.
ROUTE_SOURCES: tuple[str, str, str] = ("none", "vertices", "lanelets")


def _card_number(name: str, value: Any) -> float:
    """A Metric card's number *name*: ``0`` when unset (``None`` or a blank
    field), a string read as the number it spells, a bool refused.

    Raises:
        ValueError: naming *name*.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return 0.0
    return number_setting(f"reference route: {name}", value, text=True)


def authored_reference_route(
    route_source: str,
    vertices: Any = None,
    lanelet_ids: Optional[Sequence[int]] = None,
    speed_kmh: Union[float, str, None] = 0.0,
    start_s: Union[float, str, None] = 0.0,
    lateral_offset_m: Union[float, str, None] = 0.0,
) -> Optional[MapRoute]:
    """The route a scenario editor's Metric card gives: ``None`` for
    ``route_source`` ``none``, else a :class:`MapRoute` of its points
    (``vertices``, the rows of a trajectory field: ``x, y[, yaw]`` in the
    ``map`` frame, the yaw unread) or of its lanelets.

    Raises:
        ValueError: An unknown source, a source without what it needs, or a
            value :class:`MapRoute` refuses.
    """
    if route_source == "none":
        return None
    if route_source == "vertices":
        # Imported here: the rows' parser lives with the trajectory cards'.
        from .trajectory.authoring import (  # noqa: PLC0415
            parse_vertices,
            vertex_problems,
        )

        rows = parse_vertices(vertices)
        problems = vertex_problems(rows)
        if problems:
            raise ValueError(f"reference route: {problems[0]}")
        return MapRoute(points=tuple((x, y) for x, y, _ in rows))
    if route_source == "lanelets":
        # A card's field reads "30" as 30, but not True as 1 (#3285).
        return MapRoute(
            lanelet_ids=tuple(lanelet_ids or ()),
            speed_kmh=_card_number("speed_kmh", speed_kmh),
            start_s=_card_number("start_s", start_s),
            lateral_offset_m=_card_number("lateral_offset_m", lateral_offset_m),
        )
    raise ValueError(f"reference route: unknown route source {route_source!r}")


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


#: Segments a leaf of :class:`_Polyline`'s tree holds.
_LEAF = 16

#: Coordinates beyond this may overflow a gap's squares: every segment is read.
_HUGE = 1e150


class _Polyline:
    """The polyline through *points* (``n x 2``, ``n >= 2``), indexed for
    finding the point nearest a given one on its first segments (#3812).

    A frame's ``progress_rel`` projects the ego onto the route sampled so
    far: the polyline's first segments.  Projecting onto each prefix anew is
    quadratic in the frames, so the segments sit in a tree of index ranges,
    each node holding its segments' bounding box, searched nearest box first.
    The gaps are computed on the segments the search reaches as on all of
    them before, and a box is skipped only when it lies farther than the
    best gap by more than rounding could account for: the segment found, the
    gap and the point along it are the ones a search of every segment finds.
    The length before the segment is a cumulative sum, so ``along`` can
    differ from a pairwise sum of the prefix in its last bits.
    """

    def __init__(self, points: np.ndarray) -> None:
        a = points[:-1]
        d = points[1:] - a
        lengths = np.hypot(d[:, 0], d[:, 1])
        self._a = a
        self._d = d
        self._lengths = lengths
        self._length2 = lengths * lengths
        #: The leaf the last search found its segment in.
        self._last = 0
        #: The length of the first i segments, at index i.
        self.cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
        finite = bool(np.isfinite(points).all())
        self._scale = float(np.abs(points).max()) if finite else math.inf
        #: No box bounds a gap that is not finite: every segment is read.
        self._exhaustive = not self._scale < _HUGE
        low = np.minimum(points[:-1], points[1:])
        high = np.maximum(points[:-1], points[1:])
        starts = np.arange(0, len(a), _LEAF)
        # Each level's boxes as Python floats, leaves first.
        self._levels: list[list[tuple[float, float, float, float]]] = []
        low = np.minimum.reduceat(low, starts)
        high = np.maximum.reduceat(high, starts)
        while True:
            self._levels.append(
                list(
                    zip(
                        low[:, 0].tolist(),
                        low[:, 1].tolist(),
                        high[:, 0].tolist(),
                        high[:, 1].tolist(),
                    )
                )
            )
            if len(low) == 1:
                break
            pairs = np.arange(0, len(low), 2)
            low = np.minimum.reduceat(low, pairs)
            high = np.maximum.reduceat(high, pairs)

    def _gaps(
        self, lo: int, hi: int, p: tuple[float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The distances from *p* to segments ``lo`` to ``hi - 1`` and where
        along each its nearest point is, as a fraction of it."""
        a = self._a[lo:hi]
        d = self._d[lo:hi]
        length2 = self._length2[lo:hi]
        rel = np.array(p, dtype=float) - a
        with np.errstate(invalid="ignore", divide="ignore"):
            k = np.where(length2 > 0.0, (rel * d).sum(axis=1) / length2, 0.0)
        k = np.clip(k, 0.0, 1.0)
        nearest = a + d * k[:, None]
        gaps = np.hypot(nearest[:, 0] - p[0], nearest[:, 1] - p[1])
        return gaps, k

    def project(self, p: tuple[float, float], segments: int) -> tuple[float, float]:
        """The distance from *p* to the polyline's first *segments* segments
        (``>= 1``) and how far along them, in metres, their nearest point is:
        the first such point, as shapely's ``project`` takes it."""
        px, py = p
        if self._exhaustive or not (abs(px) < _HUGE and abs(py) < _HUGE):
            gaps, k = self._gaps(0, segments, p)
            i = int(np.argmin(gaps))
            return float(gaps[i]), self._along(i, float(k[i]))
        # A box nearer than the best gap by less than this may hold a segment
        # whose computed gap ties it or beats it; rounding is far smaller.
        slack = 1e-9 * (1.0 + max(self._scale, abs(px), abs(py)))
        top = len(self._levels) - 1
        # Start from the leaf the last search ended in: the ego moves little
        # from frame to frame, so its gap prunes most of the tree at once.
        first = min(self._last, (segments - 1) // _LEAF)
        best_gap, best_i, best_k = self._leaf(first, segments, p)
        heap: list[tuple[float, int, int]] = [(0.0, top, 0)]
        while heap:
            bound, level, node = heapq.heappop(heap)
            if bound > best_gap + slack:
                break
            if level == 0:
                if node != first:
                    gap, at, fraction = self._leaf(node, segments, p)
                    if gap < best_gap or (gap == best_gap and at < best_i):
                        best_gap, best_i, best_k = gap, at, fraction
                continue
            span = _LEAF << (level - 1)
            boxes = self._levels[level - 1]
            for child in (2 * node, 2 * node + 1):
                if child >= len(boxes) or child * span >= segments:
                    continue
                x0, y0, x1, y1 = boxes[child]
                bound = math.hypot(
                    max(x0 - px, 0.0, px - x1), max(y0 - py, 0.0, py - y1)
                )
                if bound <= best_gap + slack:
                    heapq.heappush(heap, (bound, level - 1, child))
        self._last = best_i // _LEAF
        return best_gap, self._along(best_i, best_k)

    def _leaf(
        self, leaf: int, segments: int, p: tuple[float, float]
    ) -> tuple[float, int, float]:
        """The gap from *p* to the nearest of the leaf's segments among the
        first *segments*, that segment and the fraction along it."""
        lo = leaf * _LEAF
        gaps, k = self._gaps(lo, min(lo + _LEAF, segments), p)
        j = int(np.argmin(gaps))
        return float(gaps[j]), lo + j, float(k[j])

    def _along(self, i: int, k: float) -> float:
        return float(self.cumulative[i]) + float(k * self._lengths[i])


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
    whole = _Polyline(points)
    timed = route.times_s is not None
    present = [i for i, entry in enumerate(track) if entry is not None]
    expected = np.zeros((0, 2))
    if route.times_s is not None and present:
        # route.position_at at every frame's time, in one call per axis.
        at = np.array([_entry(track, i)[0] for i in present], dtype=float)
        expected = np.column_stack(
            (
                np.interp(at, route.times_s, points[:, 0]),
                np.interp(at, route.times_s, points[:, 1]),
            )
        )
    so_far = _Polyline(expected) if len(expected) >= 2 else None
    readings: list[RouteReading] = [_UNREAD] * len(track)
    measured: list[RouteReading] = []
    for n, i in enumerate(present):
        _, x, y = _entry(track, i)
        gap, along = whole.project((x, y), len(points) - 1)
        progress_rel: Optional[float] = None
        location: Optional[float] = None
        if timed:
            ex, ey = expected[n]
            location = math.hypot(x - float(ex), y - float(ey))
            # The route so far: the expected points up to this frame's.
            if so_far is not None and n >= 1:
                so_far_length = float(so_far.cumulative[n])
                if so_far_length > 0.0:
                    progress_rel = so_far.project((x, y), n)[1] / so_far_length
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
