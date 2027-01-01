"""A lane shift: the stretch arriving at a route vertex drawn as the quickest
sideways move the vertex's bounds allow at the speed the run goes.

A ``lane`` route vertex with ``lateral_speed`` (m/s) and/or
``lateral_acceleration`` (m/s²) (:class:`~.model.RouteLanePose`) says how the
entity gets there from the vertex before it: not along a straight chord,
whose sideways speed is the run's speed times the lane spacing over the
chord's length, but sideways at most that fast and that hard, across the
distance between the two places measured across the scenario's route.

* **Across.**  Both places are measured in the route's frame
  (:meth:`~autoware_carla_scenario.route.frame.RouteFrame.project`): route s
  and the offset to the left of the reference line there.  The move starts at
  the vertex before (route s ``s0``, offset ``o0``) and covers
  ``W = |o_e - o0|``, ``o_e`` the vertex's own offset where the move ends.
  The vertex is placed there by its own keys (its lane, ``d_lane``,
  ``offset``, ``side``), so where lanes are wider further on, ``W`` is what
  it is there; where the end moves while it is settled the largest ``W``
  met is kept, so the time is never short for the width crossed.
* **The profile** is the minimum-time one under ``|v_lat| <= lateral_speed``
  and ``|a_lat| <= lateral_acceleration``: accelerate sideways, coast,
  decelerate (a triangle when ``W < v_lat² / a_lat``).  With only
  ``lateral_speed`` it is a constant sideways speed, ``T = W / v_lat``; with
  only ``lateral_acceleration`` a triangle, ``T = 2 sqrt(W / a_lat)``.
* **Along.**  At the run's speed ``v`` the move takes ``v T`` metres of
  route: it ends at route s ``s0 + v T``, and the vertex is placed at route
  s ``max(written, s0 + v T)``.  Where the vertex is written further on
  (a slow run), the move is still the quickest one and the path then keeps to
  the vertex's lane up to it.
* **The points** between are in the route's frame, so the move follows a
  curved road: ``o(s) = o0 + (o_e - o0) p((s - s0) / v)``, ``p`` the profile
  normalised to 0..1, then the vertex's lane (the vertex placed at each
  route s) to the vertex.

The sideways speed and acceleration bound are those of the offset from the
route's reference line over time at ``v`` along it.  A vehicle going at
``v`` along the path itself moves sideways a little slower
(``v sin(angle)`` rather than ``v tan(angle)``); on a curve of radius ``R``
its progress along the reference line is faster or slower by
``R / (R - o)``, a few per cent on a road's curves.

The planning here is pure: a frame, the start and a function placing the
vertex at a route s are given to :func:`plan_lane_shift`, which imports
nothing from the map, so it can be tested with a fake frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

__all__ = [
    "LaneShift",
    "RouteFrameLike",
    "plan_lane_shift",
    "route_offset",
    "shift_duration",
    "shift_offset",
]

#: The most times the move's end is settled before it is refused: each pass
#: moves it only where the width it crosses grew (a lane widening).
_MAX_SETTLE = 32
#: How close (m) the move's end must come to where it is needed.
_SETTLE_TOL_M = 1e-3
#: Fewest intervals a move is drawn with, however short.
_MIN_INTERVALS = 16
#: Closest (m) two points of a move are put.
_MIN_STEP_M = 0.1
#: Points closer (m) than this to the vertex are left out: the vertex is one.
_NEAR_VERTEX_M = 0.05


class RouteFrameLike(Protocol):
    """What :func:`plan_lane_shift` reads of a
    :class:`~autoware_carla_scenario.route.frame.RouteFrame`: map frame."""

    def reference(self, s: float) -> tuple[float, float, float]:
        """``(x, y, heading)`` of route s *s* on the reference line."""
        ...

    def project(
        self, x: float, y: float, near: Optional[float] = None
    ) -> tuple[float, float]:
        """``(s, distance)`` of the reference-line point nearest ``(x, y)``."""
        ...


def _check_bounds(
    lateral_speed: Optional[float], lateral_acceleration: Optional[float]
) -> None:
    if lateral_speed is None and lateral_acceleration is None:
        raise ValueError(
            "a lane shift needs a lateral_speed, a lateral_acceleration or both"
        )
    for name, bound in (
        ("lateral_speed", lateral_speed),
        ("lateral_acceleration", lateral_acceleration),
    ):
        if bound is not None and not (math.isfinite(bound) and bound > 0.0):
            raise ValueError(f"{name} must be finite and positive, got {bound!r}")


def shift_duration(
    width: float,
    lateral_speed: Optional[float],
    lateral_acceleration: Optional[float],
) -> float:
    """The least time (s) to move *width* metres sideways, from rest to rest
    across, with the sideways speed at most *lateral_speed* and the sideways
    acceleration at most *lateral_acceleration* (either ``None``: unbounded,
    not both).

    Raises:
        ValueError: With neither bound, or one that is not finite and
            positive.
    """
    _check_bounds(lateral_speed, lateral_acceleration)
    width = abs(float(width))
    if width == 0.0:
        return 0.0
    if lateral_acceleration is None:
        assert lateral_speed is not None
        return width / lateral_speed
    if lateral_speed is None or width < lateral_speed**2 / lateral_acceleration:
        # A triangle: the speed never reaches its bound.
        return 2.0 * math.sqrt(width / lateral_acceleration)
    # A trapezoid: up to the bound, along it, down again.
    return width / lateral_speed + lateral_speed / lateral_acceleration


def shift_offset(
    t: float,
    width: float,
    lateral_speed: Optional[float],
    lateral_acceleration: Optional[float],
) -> float:
    """How far (m, 0 to *width*) the move of :func:`shift_duration` has gone
    sideways *t* seconds after it starts: 0 before, *width* after."""
    width = abs(float(width))
    total = shift_duration(width, lateral_speed, lateral_acceleration)
    if total == 0.0 or t >= total:
        return width
    if t <= 0.0:
        return 0.0
    if lateral_acceleration is None:
        return width * t / total
    a = lateral_acceleration
    # The top speed: the bound, or the triangle's peak.
    top = a * total / 2.0
    if lateral_speed is not None:
        top = min(top, lateral_speed)
    rise = top / a
    if t <= rise:
        return 0.5 * a * t * t
    if t >= total - rise:
        left = total - t
        return width - 0.5 * a * left * left
    return 0.5 * a * rise * rise + top * (t - rise)


def route_offset(
    frame: RouteFrameLike, x: float, y: float, near: Optional[float] = None
) -> tuple[float, float]:
    """``(s, offset)`` of map point ``(x, y)`` in *frame*: the route s it
    projects to, and how far it is to the left of the reference line there
    (negative: to the right), as
    :func:`~autoware_carla_scenario.conditions.composition.route_distance.route_place`
    measures an entity."""
    s, _gap = frame.project(x, y, near)
    rx, ry, heading = frame.reference(s)
    return s, (x - rx) * -math.sin(heading) + (y - ry) * math.cos(heading)


def _on_frame(frame: RouteFrameLike, s: float, offset: float) -> tuple[float, float]:
    """The map point *offset* metres left of the reference line at route s."""
    rx, ry, heading = frame.reference(s)
    return rx - offset * math.sin(heading), ry + offset * math.cos(heading)


@dataclass(frozen=True)
class LaneShift:
    """A lane shift as :func:`plan_lane_shift` draws it (map frame).

    Attributes:
        start_s: Route s the move starts at: the vertex before's.
        start_offset: That vertex's offset left of the reference line.
        end_s: Route s the move ends at, ``start_s + speed * duration``.
        end_offset: The vertex's lane's offset there.
        vertex_s: Route s the vertex is placed at, as *target* takes it:
            ``max(written, end_s)``.
        width: The sideways distance (m) the move is timed for.
        duration: How long (s) the move takes at the run's speed.
        points: ``(x, y, s)`` of the points between the vertex before and the
            vertex, in order, neither included.
    """

    start_s: float
    start_offset: float
    end_s: float
    end_offset: float
    vertex_s: float
    width: float
    duration: float
    points: tuple[tuple[float, float, float], ...]


def plan_lane_shift(
    frame: RouteFrameLike,
    start: tuple[float, float],
    target: Callable[[float], tuple[float, float]],
    written_s: float,
    speed: float,
    lateral_speed: Optional[float],
    lateral_acceleration: Optional[float],
    step: float = 2.0,
) -> LaneShift:
    """Draw the lane shift from *start* to the vertex *target* places.

    Args:
        frame: The route's frame (map frame).
        start: Where the vertex before is, map ``(x, y)``.
        target: The vertex placed at route s (its ``base + ds``), map
            ``(x, y)``: its own lane, ``d_lane`` and ``offset`` there.
        written_s: The route s the vertex is written at.
        speed: The speed (m/s) the run goes at.
        lateral_speed: The sideways speed's bound (m/s), or ``None``.
        lateral_acceleration: The sideways acceleration's bound (m/s²), or
            ``None``.
        step: How far apart (m) the points after the move are, along the
            vertex's lane; the move's own are this far apart at most, and
            at least 16 to a move.

    Raises:
        ValueError: With no speed to draw it for (not finite and positive),
            with neither bound, or where the move's end does not settle.
    """
    _check_bounds(lateral_speed, lateral_acceleration)
    if not (math.isfinite(speed) and speed > 0.0):
        raise ValueError(
            "a lane shift (lateral_speed, lateral_acceleration) is drawn for "
            f"the speed the run goes at, and it goes at {speed!r} m/s: at rest, "
            "an entity cannot move across; give the run a speed"
        )
    s0, o0 = route_offset(frame, *start)
    end_s = s0
    width = 0.0
    end_offset = o0
    duration = 0.0
    for _ in range(_MAX_SETTLE):
        _s, end_offset = route_offset(frame, *target(end_s), near=end_s)
        width = max(width, abs(end_offset - o0))
        duration = shift_duration(width, lateral_speed, lateral_acceleration)
        needed = s0 + speed * duration
        if needed <= end_s + _SETTLE_TOL_M:
            break
        end_s = needed
    else:
        raise ValueError(
            "the lane shift's end does not settle: the lanes keep widening "
            f"past route s={end_s:.1f} m"
        )
    vertex_s = max(float(written_s), end_s)
    points: list[tuple[float, float, float]] = []
    span = end_s - s0
    if span > 0.0:
        intervals = max(math.ceil(span / step), _MIN_INTERVALS)
        intervals = min(intervals, max(math.ceil(span / _MIN_STEP_M), 1))
        shifted = end_offset - o0
        for k in range(1, intervals):
            s = s0 + span * k / intervals
            fraction = 1.0
            if width > 0.0:
                fraction = (
                    shift_offset(
                        (s - s0) / speed, width, lateral_speed, lateral_acceleration
                    )
                    / width
                )
            x, y = _on_frame(frame, s, o0 + shifted * fraction)
            points.append((x, y, s))
        if vertex_s - end_s > _NEAR_VERTEX_M:
            # The move's end is on the vertex's lane: the vertex placed there.
            x, y = target(end_s)
            points.append((x, y, end_s))
    # On along the vertex's lane to it.
    s = end_s + step
    while s < vertex_s - _NEAR_VERTEX_M:
        x, y = target(s)
        points.append((x, y, s))
        s += step
    return LaneShift(
        start_s=s0,
        start_offset=o0,
        end_s=end_s,
        end_offset=end_offset,
        vertex_s=vertex_s,
        width=width,
        duration=duration,
        points=tuple(points),
    )
