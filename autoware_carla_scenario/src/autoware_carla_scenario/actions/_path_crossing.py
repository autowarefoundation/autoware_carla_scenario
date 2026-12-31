"""Where two paths cross, and the points two road users meet there.

An :class:`~.arrive_together.ArriveTogetherAction` with ``meet="paths_cross"``
is not told the two points to arrive at: it finds where its partner's path
(the ego's: the scenario route's reference line) first crosses its own entity's
path, and puts the two points there -- the conflict point of a turn across a
junction, which no route pose names on every map because the ego's path
through the junction is a curve.

Both paths are polylines in CARLA world coordinates (left-handed: x forward,
y to the right, seen from above), each from where its road user is now.
:func:`find_crossing` returns the first crossing along the partner's path (of
those ahead of both), or, where they never cross, their closest approach.
:func:`meeting_offset` places the entity's point off the crossing, as Euro
NCAP's impact location asks.

``meet="reference_points"`` meets by points on the two bodies instead
(:func:`find_reference_meeting`): a point fixed in the partner's body frame
(``x`` forward from its origin, ``y`` to its left) -- a fraction of the
VUT's front, a point of its side -- reaching a point fixed in the entity's
(a car's front corner, a pedestrian's hip, a bicycle's front wheel), each
body posed on its path with the path's tangent as its heading.  On a curved
path that is not the centrelines' crossing moved by straight offsets: the
partner's front is half a length ahead of its origin along the heading it
has *there*.  Tangents are smooth along a polyline (each vertex the
bisector of its two segments, blended linearly in between), so a turning
body's points move continuously.
"""

from __future__ import annotations

import math
from typing import Optional

__all__ = [
    "MIN_CROSSING_SINE",
    "PathCrossing",
    "ReferenceMeeting",
    "body_point",
    "find_crossing",
    "find_reference_meeting",
    "meeting_offset",
    "point_along",
    "pose_along",
]

#: The least |sine| of the crossing angle :func:`meeting_offset` divides by
#: (about 11.5°): paths crossing more shallowly than that are treated as
#: crossing at it, rather than shifting the point tens of metres.
MIN_CROSSING_SINE = 0.2


class PathCrossing:
    """Where an entity's path and its partner's cross (or come closest).

    Attributes:
        x, y: The point, in CARLA world coordinates (on the entity's path).
        along: How far (m) along the entity's path it is.
        partner_along: How far (m) along the partner's path it is.
        heading_x, heading_y: The entity's path's direction there (unit).
        partner_heading_x, partner_heading_y: The partner's path's direction
            there (unit).
        gap: How far apart (m) the paths are there: 0 where they cross.
    """

    x: float
    y: float
    along: float
    partner_along: float
    heading_x: float
    heading_y: float
    partner_heading_x: float
    partner_heading_y: float
    gap: float

    def __init__(
        self,
        x: float,
        y: float,
        along: float,
        partner_along: float,
        heading: tuple[float, float],
        partner_heading: tuple[float, float],
        gap: float,
    ) -> None:
        self.x = float(x)
        self.y = float(y)
        self.along = float(along)
        self.partner_along = float(partner_along)
        self.heading_x, self.heading_y = heading
        self.partner_heading_x, self.partner_heading_y = partner_heading
        self.gap = float(gap)

    @property
    def crosses(self) -> bool:
        """Whether the paths cross (rather than only come closest) there."""
        return self.gap <= 1e-9

    @property
    def sine(self) -> float:
        """The sine of the angle from the partner's heading to the entity's,
        positive when the entity heads to the partner's left: the entity's
        heading against the partner's left, ``(hy, -hx)`` in CARLA's frame."""
        return (
            self.heading_x * self.partner_heading_y
            - self.heading_y * self.partner_heading_x
        )


def _arcs(points: list[tuple[float, float]]) -> list[float]:
    """The distance (m) along *points* to each of them."""
    arcs = [0.0]
    for k in range(1, len(points)):
        x0, y0 = points[k - 1]
        x1, y1 = points[k]
        arcs.append(arcs[-1] + math.hypot(x1 - x0, y1 - y0))
    return arcs


def _unit(points: list[tuple[float, float]], k: int) -> tuple[float, float]:
    """The direction (unit) of segment *k* of *points* (+x if it has none)."""
    x0, y0 = points[k]
    x1, y1 = points[k + 1]
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 1e-12:
        return (1.0, 0.0)
    return ((x1 - x0) / length, (y1 - y0) / length)


def point_along(
    points: list[tuple[float, float]], distance: float
) -> tuple[float, float, float, float]:
    """``(x, y, heading_x, heading_y)`` *distance* m along *points*, held at
    its ends (a polyline of one point is that point, heading +x).

    Raises:
        ValueError: For no points.
    """
    if not points:
        raise ValueError("a path of no points")
    if len(points) == 1:
        return (points[0][0], points[0][1], 1.0, 0.0)
    arcs = _arcs(points)
    k = 0
    while k < len(points) - 2 and arcs[k + 1] < distance:
        k += 1
    hx, hy = _unit(points, k)
    span = arcs[k + 1] - arcs[k]
    f = 0.0
    if span > 1e-12:
        f = min(max((distance - arcs[k]) / span, 0.0), 1.0)
    x0, y0 = points[k]
    x1, y1 = points[k + 1]
    return (x0 + f * (x1 - x0), y0 + f * (y1 - y0), hx, hy)


def _closest_on_segment(
    px: float, py: float, a: tuple[float, float], b: tuple[float, float]
) -> tuple[float, float]:
    """``(fraction along a-b, distance)`` of the point of segment a-b nearest
    ``(px, py)``."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    length2 = dx * dx + dy * dy
    f = 0.0
    if length2 > 1e-24:
        f = min(max(((px - a[0]) * dx + (py - a[1]) * dy) / length2, 0.0), 1.0)
    return (f, math.hypot(a[0] + f * dx - px, a[1] + f * dy - py))


#: How much closer (m) a point must be than another to be the closer one, in
#: :func:`find_crossing`'s closest approach: within it, the tie is broken by
#: where the points are along the paths.
_TIE_M = 1e-9


def find_crossing(
    path: list[tuple[float, float]], partner_path: list[tuple[float, float]]
) -> PathCrossing:
    """Where *partner_path* first crosses *path* (both from where their road
    users are now, CARLA world coordinates); where they never cross, where
    they come closest (:attr:`PathCrossing.gap` says how far apart).

    Raises:
        ValueError: If either path has fewer than two points.
    """
    if len(path) < 2 or len(partner_path) < 2:
        raise ValueError("a path to cross needs two points or more")
    arcs = _arcs(path)
    partner_arcs = _arcs(partner_path)
    for j in range(len(partner_path) - 1):
        qx, qy = partner_path[j]
        sx = partner_path[j + 1][0] - qx
        sy = partner_path[j + 1][1] - qy
        best_u = 2.0
        best_i = -1
        best_t = 0.0
        for i in range(len(path) - 1):
            px, py = path[i]
            rx = path[i + 1][0] - px
            ry = path[i + 1][1] - py
            denominator = rx * sy - ry * sx
            if abs(denominator) <= 1e-12:
                # Parallel: no single crossing point.
                continue
            t = ((qx - px) * sy - (qy - py) * sx) / denominator
            u = ((qx - px) * ry - (qy - py) * rx) / denominator
            if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9 and u < best_u:
                # The first along the partner's segment, if two cross it.
                best_u, best_i, best_t = u, i, t
        if best_i >= 0:
            i = best_i
            px, py = path[i]
            x = px + best_t * (path[i + 1][0] - px)
            y = py + best_t * (path[i + 1][1] - py)
            along = arcs[i] + best_t * (arcs[i + 1] - arcs[i])
            partner_along = partner_arcs[j] + best_u * (
                partner_arcs[j + 1] - partner_arcs[j]
            )
            return PathCrossing(
                x,
                y,
                along,
                partner_along,
                _heading_at(path, i, best_t),
                _heading_at(partner_path, j, best_u),
                0.0,
            )
    return _closest_approach(path, partner_path, arcs, partner_arcs)


def _closest_approach(
    path: list[tuple[float, float]],
    partner_path: list[tuple[float, float]],
    arcs: list[float],
    partner_arcs: list[float],
) -> PathCrossing:
    """Where *path* and *partner_path*, which never cross, come closest: the
    point of the entity's path nearest the partner's, with the partner's
    point nearest it.

    Two segments that do not cross are closest at an end of one of them, so
    each pair of segments is measured both ways: each end of the entity's
    segment against the partner's segment, and each end of the partner's
    against the entity's -- the closest approach of the polylines, wherever
    it falls on either, not only at the entity's vertices (#4511).  A pair
    whose bounding boxes are further apart than the closest yet is skipped:
    no point of it is nearer.  Where several points are as close (parallel
    stretches side by side), the first along the partner's path is taken, as
    a crossing is, then the first along the entity's.  The headings are
    :func:`_heading_at`'s, as a crossing's are."""
    gap = math.inf
    best = (0, 0.0, 0, 0.0)
    best_key = (math.inf, math.inf)
    # Each of the partner's segments' bounding box: (min x, max x, min y,
    # max y).
    boxes = [
        (
            min(c[0], d[0]),
            max(c[0], d[0]),
            min(c[1], d[1]),
            max(c[1], d[1]),
        )
        for c, d in zip(partner_path[:-1], partner_path[1:])
    ]
    for i in range(len(path) - 1):
        a = path[i]
        b = path[i + 1]
        x_low = min(a[0], b[0])
        x_high = max(a[0], b[0])
        y_low = min(a[1], b[1])
        y_high = max(a[1], b[1])
        for j in range(len(partner_path) - 1):
            box = boxes[j]
            apart_x = max(x_low - box[1], box[0] - x_high, 0.0)
            apart_y = max(y_low - box[3], box[2] - y_high, 0.0)
            reach = gap + _TIE_M
            if apart_x * apart_x + apart_y * apart_y > reach * reach:
                continue
            c = partner_path[j]
            d = partner_path[j + 1]
            f_a, d_a = _closest_on_segment(a[0], a[1], c, d)
            f_b, d_b = _closest_on_segment(b[0], b[1], c, d)
            f_c, d_c = _closest_on_segment(c[0], c[1], a, b)
            f_d, d_d = _closest_on_segment(d[0], d[1], a, b)
            # (distance, fraction along the entity's segment, along the
            # partner's) of each end against the other segment.
            candidates = (
                (d_a, 0.0, f_a),
                (d_b, 1.0, f_b),
                (d_c, f_c, 0.0),
                (d_d, f_d, 1.0),
            )
            for distance, t, u in candidates:
                if distance > gap + _TIE_M:
                    continue
                key = (_along(partner_arcs, j, u), _along(arcs, i, t))
                if distance < gap - _TIE_M or key < best_key:
                    # Closer, or as close and first along the paths.
                    gap = min(gap, distance)
                    best = (i, t, j, u)
                    best_key = key
    i, t, j, u = best
    a = path[i]
    b = path[i + 1]
    x = a[0] + t * (b[0] - a[0])
    y = a[1] + t * (b[1] - a[1])
    return PathCrossing(
        x,
        y,
        best_key[1],
        best_key[0],
        _heading_at(path, i, t),
        _heading_at(partner_path, j, u),
        gap,
    )


def _along(arcs: list[float], k: int, f: float) -> float:
    """How far (m) along a path whose :func:`_arcs` are *arcs* the point
    fraction *f* along its segment *k* is (exactly a vertex's at its ends)."""
    if f <= 0.0:
        return arcs[k]
    if f >= 1.0:
        return arcs[k + 1]
    return arcs[k] + f * (arcs[k + 1] - arcs[k])


#: How near (as a fraction of a segment) its end a point is on it, for
#: :func:`_heading_at`.
_VERTEX_FRACTION = 1e-9


def _heading_at(
    points: list[tuple[float, float]], k: int, f: float
) -> tuple[float, float]:
    """The direction (unit) of *points* at the point fraction *f* along its
    segment *k*: that segment's, between its ends; on a vertex, the segment
    arriving at it, or, at the path's start, the one leaving it -- segments
    of no length passed over, having no direction (+x if all are).

    Both of :func:`find_crossing`'s answers take their headings here."""
    segments = len(points) - 1

    def has_length(m: int) -> bool:
        x0, y0 = points[m]
        x1, y1 = points[m + 1]
        return math.hypot(x1 - x0, y1 - y0) > 1e-12

    if _VERTEX_FRACTION < f < 1.0 - _VERTEX_FRACTION and has_length(k):
        return _unit(points, k)
    vertex = k + 1 if f >= 0.5 else k
    for m in range(vertex - 1, -1, -1):
        if has_length(m):
            return _unit(points, m)
    for m in range(vertex, segments):
        if has_length(m):
            return _unit(points, m)
    return (1.0, 0.0)


def meeting_offset(crossing: PathCrossing, across_partner: float) -> float:
    """How far (m) along the entity's path from *crossing* its point is, for
    it to lie *across_partner* metres to the partner's left (negative: right),
    measured square to the partner's heading at the crossing.

    Moving ``u`` along the entity's heading moves the point ``u sin θ`` to
    the partner's left, θ the angle from the partner's heading to the
    entity's (:attr:`PathCrossing.sine`), so ``u = across_partner / sin θ``;
    for paths crossing more shallowly than :data:`MIN_CROSSING_SINE`, its
    value (with the crossing's sign) is divided by instead.
    """
    sine = crossing.sine
    if abs(sine) < MIN_CROSSING_SINE:
        sine = MIN_CROSSING_SINE if sine >= 0.0 else -MIN_CROSSING_SINE
    return across_partner / sine


#: How far apart (m) :func:`find_reference_meeting` samples a body's
#: reference point along its path before refining the meeting.
REFERENCE_SAMPLE_M = 0.5
#: Newton steps refining a meeting, and the residual (m) that ends them.
_NEWTON_STEPS = 30
_NEWTON_TOLERANCE_M = 1e-7
#: The step (m) of the tangent's finite differences in the refinement.
_DIFFERENCE_M = 0.01


class ReferenceMeeting:
    """Where two bodies' reference points meet (or come closest), each body
    on its path.

    Attributes:
        along: How far (m) along the entity's path its origin is then.
        partner_along: How far (m) along the partner's path its origin is.
        x, y: The meeting point, CARLA world coordinates (the entity's
            reference point; the partner's, to within :attr:`gap`).
        gap: How far apart (m) the two reference points are there: 0 where
            they meet.
    """

    along: float
    partner_along: float
    x: float
    y: float
    gap: float

    def __init__(
        self, along: float, partner_along: float, x: float, y: float, gap: float
    ) -> None:
        self.along = float(along)
        self.partner_along = float(partner_along)
        self.x = float(x)
        self.y = float(y)
        self.gap = float(gap)

    @property
    def meets(self) -> bool:
        """Whether the reference points meet (to a millimetre) rather than
        only come closest."""
        return self.gap <= 1e-3


def _tangents(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The unit tangent at each vertex of *points*: the bisector of its two
    segments (a segment's own direction at the ends, or where they cancel).

    A segment that does not move (the same point written again: a stop, its
    time kept by the vertices' times, not here) has no direction of its
    own, so each vertex takes the nearest segments either side of it that
    do move, looking past those that do not, as
    ``ResolvedTrajectory._find_corners`` does; its +x stood in for one, and a car that pulls away from a stop
    written at its path's first point started its rear axle off a straight
    path heading anywhere but +x (#4449).  A path that never moves faces +x.
    """
    count = len(points)
    if count < 2:
        return [(1.0, 0.0)] * count
    moving: list[Optional[tuple[float, float]]] = []
    for k in range(count - 1):
        x0, y0 = points[k]
        x1, y1 = points[k + 1]
        moving.append(
            _unit(points, k) if math.hypot(x1 - x0, y1 - y0) > 1e-12 else None
        )
    # The nearest moving segment arriving at (ending at or before) each
    # vertex, and leaving (starting at or after) it.
    arriving: list[Optional[tuple[float, float]]] = [None] * count
    for k in range(1, count):
        arriving[k] = moving[k - 1] if moving[k - 1] is not None else arriving[k - 1]
    leaving: list[Optional[tuple[float, float]]] = [None] * count
    for k in range(count - 2, -1, -1):
        leaving[k] = moving[k] if moving[k] is not None else leaving[k + 1]
    tangents: list[tuple[float, float]] = []
    for k in range(count):
        before = arriving[k]
        after = leaving[k]
        if before is None or after is None:
            one = after if after is not None else before
            tangents.append(one if one is not None else (1.0, 0.0))
            continue
        bx = before[0] + after[0]
        by = before[1] + after[1]
        length = math.hypot(bx, by)
        if length <= 1e-9:
            tangents.append(after)
        else:
            tangents.append((bx / length, by / length))
    return tangents


#: How far (m) the origin moves between the rear axle's steps along a
#: path (:meth:`_SmoothPath.body_pose`).
_TRACTRIX_STEP_M: float = 0.05


class _SmoothPath:
    """A polyline with smooth tangents: :meth:`pose` at any distance.

    *rear_axle_m* is how far (m, not negative) behind the body's origin its
    rear axle is, for a vehicle: a car whose origin follows the path heads
    from its rear axle to its origin, and its rear axle follows the origin
    as a trailer does its hitch (a tractrix: on a circle it runs inside, the
    body ``atan(rear_axle_m * curvature)`` short of the tangent; out of a
    turn it is still turning in after the origin has straightened).
    :meth:`reference` poses the body so.

    *start_heading_deg* is the body's heading (deg, CARLA's yaw) at the
    start, where its axle starts :attr:`rear_axle_m` behind it: the path's
    own first tangent for none.  A vehicle that is not lined up with its
    path's first piece -- one whose path starts at its own place, the next
    point beside it -- starts its axle where it really is.

    *lap* is whether the path is a closed loop that the body runs round and
    round (its last point its first one again): its axle then starts where
    it is at the end of a lap, worked out by running one lap first, so that
    its track carries on across the seam into the next lap rather than
    stepping back to the first tangent every lap (#3323).  One lap settles
    any axle shorter than the loop's tightest radius by far, as a car's is.
    """

    points: list[tuple[float, float]]
    arcs: list[float]
    tangents: list[tuple[float, float]]
    rear_axle_m: float
    # The body's heading at the start (unit vector), where it is given
    # (has_start_heading): the first tangent's otherwise.
    _start_hx: float
    _start_hy: float
    has_start_heading: bool
    lap: bool
    # The rear axle along the path, every _TRACTRIX_STEP_M of the origin's
    # distance (its heading from the axle to the origin), once worked out.
    _axle_headings: list[tuple[float, float]]

    def __init__(
        self,
        points: list[tuple[float, float]],
        rear_axle_m: float = 0.0,
        start_heading_deg: Optional[float] = None,
        lap: bool = False,
    ) -> None:
        self.points = points
        self.arcs = _arcs(points)
        self.tangents = _tangents(points)
        self.rear_axle_m = max(0.0, float(rear_axle_m))
        self._start_hx = 1.0
        self._start_hy = 0.0
        self.has_start_heading = False
        if start_heading_deg is not None:
            heading = math.radians(float(start_heading_deg))
            if math.isfinite(heading):
                self._start_hx = math.cos(heading)
                self._start_hy = math.sin(heading)
                self.has_start_heading = True
        # Only a path whose last point is its first one runs on into
        # its next lap; any other one is posed as an open path.
        self.lap = bool(lap) and (
            len(points) > 1
            and math.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])
            <= 1e-9
        )
        self._axle_headings = []

    @property
    def length(self) -> float:
        """Its length (m)."""
        return self.arcs[-1]

    def pose(self, distance: float) -> tuple[float, float, float, float]:
        """``(x, y, heading_x, heading_y)`` *distance* m along it (held at
        its ends), the heading blended between the vertex tangents."""
        points = self.points
        arcs = self.arcs
        if len(points) == 1:
            return (points[0][0], points[0][1], 1.0, 0.0)
        lo = 0
        hi = len(points) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if arcs[mid] <= distance:
                lo = mid
            else:
                hi = mid - 1
        k = lo
        span = arcs[k + 1] - arcs[k]
        f = 0.0
        if span > 1e-12:
            f = min(max((distance - arcs[k]) / span, 0.0), 1.0)
        x0, y0 = points[k]
        x1, y1 = points[k + 1]
        t0x, t0y = self.tangents[k]
        t1x, t1y = self.tangents[k + 1]
        hx = (1.0 - f) * t0x + f * t1x
        hy = (1.0 - f) * t0y + f * t1y
        length = math.hypot(hx, hy)
        if length <= 1e-12:
            hx, hy = _unit(points, k)
        else:
            hx, hy = hx / length, hy / length
        return (x0 + f * (x1 - x0), y0 + f * (y1 - y0), hx, hy)

    def body_pose(self, distance: float) -> tuple[float, float, float, float]:
        """The body's pose with its origin *distance* m along it: the path's
        :meth:`pose`, heading from the rear axle :attr:`rear_axle_m` behind
        to the origin, the axle trailing the origin along the path (a
        tractrix from the start, where the body heads the tangent); the
        tangent for none, or for a path of two points (on which it heads
        the tangent) unless it starts at a heading of its own."""
        x, y, hx, hy = self.pose(distance)
        if self.rear_axle_m <= 0.0 or (
            len(self.points) < 3 and not self.has_start_heading
        ):
            return (x, y, hx, hy)
        headings = self._axle_heading_table()
        k = min(max(distance, 0.0), self.length) / _TRACTRIX_STEP_M
        i = min(int(k), len(headings) - 1)
        j = min(i + 1, len(headings) - 1)
        f = k - i
        bx = (1.0 - f) * headings[i][0] + f * headings[j][0]
        by = (1.0 - f) * headings[i][1] + f * headings[j][1]
        norm = math.hypot(bx, by)
        if norm <= 1e-12:
            return (x, y, hx, hy)
        return (x, y, bx / norm, by / norm)

    def _axle_heading_table(self) -> list[tuple[float, float]]:
        """The body's heading every :data:`_TRACTRIX_STEP_M` of the origin's
        distance: the rear axle, from :attr:`rear_axle_m` behind the start
        on its tangent (or its given start heading), moved each step to the
        point :attr:`rear_axle_m` from the origin's new place along the line
        to it.  On a :attr:`lap`, the table is the second lap's: the first
        one settles the axle, which then starts the second where the first
        left it."""
        if self._axle_headings:
            return self._axle_headings
        rear = self.rear_axle_m
        x, y, hx, hy = self.pose(0.0)
        if self.has_start_heading:
            hx, hy = self._start_hx, self._start_hy
        ax, ay = x - rear * hx, y - rear * hy
        out = [(hx, hy)]
        steps = max(1, int(math.ceil(self.length / _TRACTRIX_STEP_M)))
        for _lap in range(2 if self.lap else 1):
            if _lap:
                # The last point is the first: the axle is already behind
                # it, on the heading it ended the lap with.
                out = [out[-1]]
            for k in range(1, steps + 1):
                x, y, _hx, _hy = self.pose(min(k * _TRACTRIX_STEP_M, self.length))
                dx, dy = x - ax, y - ay
                norm = math.hypot(dx, dy)
                if norm > 1e-12:
                    ux, uy = dx / norm, dy / norm
                    ax, ay = x - rear * ux, y - rear * uy
                    out.append((ux, uy))
                else:
                    out.append(out[-1])
        self._axle_headings = out
        return out

    def reference(
        self, distance: float, reference: tuple[float, float]
    ) -> tuple[float, float]:
        """Where the body point *reference* is with the body *distance* m
        along it."""
        return body_point(self.body_pose(distance), reference)


def pose_along(
    points: list[tuple[float, float]], distance: float
) -> tuple[float, float, float, float]:
    """``(x, y, heading_x, heading_y)`` *distance* m along *points*, held at
    its ends, the heading the path's smooth tangent there (each vertex's the
    bisector of its segments, blended linearly between them).

    Raises:
        ValueError: For no points.
    """
    if not points:
        raise ValueError("a path of no points")
    return _SmoothPath(points).pose(distance)


def body_point(
    pose: tuple[float, float, float, float], reference: tuple[float, float]
) -> tuple[float, float]:
    """Where the point *reference* -- ``(x, y)`` in a body's frame, x
    forward from its origin, y to its **left** -- is in CARLA world
    coordinates, for the body at *pose* ``(x, y, heading_x, heading_y)``.
    CARLA's frame is left-handed (y to the right seen from above), so the
    body's left is ``(heading_y, -heading_x)``."""
    x, y, hx, hy = pose
    forward, left = reference
    return (x + forward * hx + left * hy, y + forward * hy - left * hx)


def _samples(
    path: _SmoothPath, reference: tuple[float, float]
) -> tuple[list[tuple[float, float]], list[float]]:
    """The body point *reference* every :data:`REFERENCE_SAMPLE_M` (and at
    every vertex) along *path*, and the distance along it of each sample."""
    distances: list[float] = []
    for k in range(len(path.points) - 1):
        start = path.arcs[k]
        span = path.arcs[k + 1] - start
        pieces = max(1, int(math.ceil(span / REFERENCE_SAMPLE_M)))
        for piece in range(pieces):
            distances.append(start + span * piece / pieces)
    distances.append(path.length)
    return ([path.reference(d, reference) for d in distances], distances)


def _distance_at(arcs: list[float], distances: list[float], along: float) -> float:
    """The path distance a point *along* m along a sampled reference curve
    is at (its arcs *arcs*, its samples' path distances *distances*)."""
    if along <= arcs[0]:
        return distances[0]
    for k in range(1, len(arcs)):
        if along <= arcs[k]:
            span = arcs[k] - arcs[k - 1]
            f = 0.0 if span <= 1e-12 else (along - arcs[k - 1]) / span
            return distances[k - 1] + f * (distances[k] - distances[k - 1])
    return distances[-1]


def _refine(
    path: _SmoothPath,
    partner_path: _SmoothPath,
    reference: tuple[float, float],
    partner_reference: tuple[float, float],
    along: float,
    partner_along: float,
) -> tuple[float, float]:
    """Newton's method on ``partner_ref(s_p) - ref(s_a) = 0`` from
    ``(along, partner_along)``, kept within both paths; the start where a
    step does not converge."""
    sa = along
    sp = partner_along
    h = _DIFFERENCE_M
    for _ in range(_NEWTON_STEPS):
        ax, ay = path.reference(sa, reference)
        px, py = partner_path.reference(sp, partner_reference)
        fx = px - ax
        fy = py - ay
        if math.hypot(fx, fy) <= _NEWTON_TOLERANCE_M:
            break
        pfx, pfy = partner_path.reference(sp + h, partner_reference)
        pbx, pby = partner_path.reference(sp - h, partner_reference)
        afx, afy = path.reference(sa + h, reference)
        abx, aby = path.reference(sa - h, reference)
        # Jacobian columns: d/ds_p of the partner's point, -d/ds_a of the
        # entity's.
        j11 = (pfx - pbx) / (2.0 * h)
        j21 = (pfy - pby) / (2.0 * h)
        j12 = -(afx - abx) / (2.0 * h)
        j22 = -(afy - aby) / (2.0 * h)
        det = j11 * j22 - j12 * j21
        if abs(det) <= 1e-12:
            return (along, partner_along)
        dsp = (fx * j22 - fy * j12) / det
        dsa = (j11 * fy - j21 * fx) / det
        sp = min(max(sp - dsp, 0.0), partner_path.length)
        sa = min(max(sa - dsa, 0.0), path.length)
    ax, ay = path.reference(sa, reference)
    px, py = partner_path.reference(sp, partner_reference)
    start_a = path.reference(along, reference)
    start_p = partner_path.reference(partner_along, partner_reference)
    if math.hypot(px - ax, py - ay) > math.hypot(
        start_p[0] - start_a[0], start_p[1] - start_a[1]
    ):
        return (along, partner_along)
    return (sa, sp)


def find_reference_meeting(
    path: list[tuple[float, float]],
    partner_path: list[tuple[float, float]],
    reference: tuple[float, float],
    partner_reference: tuple[float, float],
    rear_axle_m: float = 0.0,
    partner_rear_axle_m: float = 0.0,
) -> ReferenceMeeting:
    """Where the entity on *path* and the partner on *partner_path* (both
    from where they are now, CARLA world coordinates) must be for the
    partner's body point *partner_reference* to lie on the entity's body
    point *reference* (each ``(x forward, y left)`` in its body's frame,
    each body heading its path's tangent): ``partner_ref(s_p) ==
    ref(s_a)``, the first such meeting along the partner's path.  The two
    reference curves are sampled every :data:`REFERENCE_SAMPLE_M`, crossed as
    polylines (:func:`find_crossing`), and the crossing refined by Newton's
    method on the exact poses; where they never meet, where they come
    closest (:attr:`ReferenceMeeting.gap` says how far apart).  A vehicle's
    *rear_axle_m* (*partner_rear_axle_m*), how far behind its origin its rear
    axle is, heads its body from that axle, trailing its origin along its
    path, to its origin (:class:`_SmoothPath`): short of a curve's tangent by
    its slip angle, still turning in out of the curve -- a turning car's
    front is half a metre off a tangent-headed one's on a junction's 8 m
    corner.

    Raises:
        ValueError: If either path has fewer than two points.
    """
    if len(path) < 2 or len(partner_path) < 2:
        raise ValueError("a path to meet on needs two points or more")
    mine = _SmoothPath(path, rear_axle_m)
    theirs = _SmoothPath(partner_path, partner_rear_axle_m)
    curve, distances = _samples(mine, reference)
    partner_curve, partner_distances = _samples(theirs, partner_reference)
    crossing = find_crossing(curve, partner_curve)
    along = _distance_at(_arcs(curve), distances, crossing.along)
    partner_along = _distance_at(
        _arcs(partner_curve), partner_distances, crossing.partner_along
    )
    along, partner_along = _refine(
        mine, theirs, reference, partner_reference, along, partner_along
    )
    ax, ay = mine.reference(along, reference)
    px, py = theirs.reference(partner_along, partner_reference)
    return ReferenceMeeting(along, partner_along, ax, ay, math.hypot(px - ax, py - ay))
