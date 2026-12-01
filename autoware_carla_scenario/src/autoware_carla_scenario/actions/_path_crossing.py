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
"""

from __future__ import annotations

import math

__all__ = [
    "MIN_CROSSING_SINE",
    "PathCrossing",
    "find_crossing",
    "meeting_offset",
    "point_along",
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
                x, y, along, partner_along, _unit(path, i), _unit(partner_path, j), 0.0
            )
    # No crossing: the point of the entity's path nearest the partner's.
    gap = math.inf
    at_i = 0
    at_j = 0
    at_f = 0.0
    for i in range(len(path)):
        px, py = path[i]
        for j in range(len(partner_path) - 1):
            f, distance = _closest_on_segment(
                px, py, partner_path[j], partner_path[j + 1]
            )
            if distance < gap:
                gap, at_i, at_j, at_f = distance, i, j, f
    x, y = path[at_i]
    k = min(at_i, len(path) - 2)
    partner_along = partner_arcs[at_j] + at_f * (
        partner_arcs[at_j + 1] - partner_arcs[at_j]
    )
    return PathCrossing(
        x,
        y,
        arcs[at_i],
        partner_along,
        _unit(path, k),
        _unit(partner_path, at_j),
        gap,
    )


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
