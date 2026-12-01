"""Where and how fast the ego hit another road user: Euro NCAP's impact
measurements, from two boxes on the ground and two velocities.

Euro NCAP's AEB protocols score a test by the ego's speed at impact
(*Vimpact*), its speed relative to the target along its own axis
(*Vrel_impact*), how much speed it shed before the impact (*Vreduction*), and
where on the ego the target touched (*impact location*).  This module measures
all but *Vreduction* -- which needs the run up to the impact, and is the
metrics' (:data:`~autoware_carla_scenario.metrics.SPEED_REDUCTION_KMH`) -- from
one frame: the ego's box and velocity, and the other road user's
(:func:`measure_impact`).  The collision condition measures the collision it
latches with it, and the impact metrics the first frame the ego's box meets
another road user's.

The ego's frame is ISO 8855's turned to CARLA's: ``x`` forward and ``y`` to
the ego's right (CARLA's world frame is left-handed), both from the centre of
its box.  The impact location reads, as Euro NCAP's does:

* on the front or the rear face, across the ego's width, ``0`` % at its right
  edge and ``100`` % at its left.  For a car driving on the right, the right
  is Euro NCAP's *nearside* (the kerb side), so ``0`` % is the nearside edge
  and ``50`` % the centre line;
* on the left or the right face, along the ego's length, ``0`` % at its rear
  and ``100`` % at its front.

Where the boxes overlap -- the frame a collision is seen in, the box of the
other road user a little into the ego's -- the face is the one the other box
meets, the front before the rear and either before a side (as
:data:`~autoware_carla_scenario.metrics.COLLISION_FRONT` reads it), and the
point is the middle of the stretch of that face inside the other box: for a
pedestrian, where it stands across the bumper; for a car hit with a 50 %
overlap, the middle of the overlap.  Where they do not quite touch -- CARLA's
collision sensor reports the vehicles' meshes, not their boxes -- the point is
the one of the ego's outline nearest the other box, and the face the one it is
on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .utils.polygon import Box, Point, boxes_meet, segment_meets_box

__all__ = [
    "IMPACT_FACES",
    "ImpactMeasurement",
    "MPS_TO_KMH",
    "measure_impact",
]

#: Metres a second to kilometres an hour.
MPS_TO_KMH = 3.6

#: The faces of the ego a road user can hit, in the order a corner hit is
#: given to: the front, then the rear, then a side.
IMPACT_FACES: tuple[str, ...] = ("front", "rear", "left", "right")

#: The ego's frame: its box's centre, and its forward and right unit vectors.
_Axes = tuple[Point, Point, Point]

#: How near (m) a point must be to an edge of the ego's box to be on it.
_ON_FACE_M = 1e-6


@dataclass(frozen=True)
class ImpactMeasurement:
    """An impact of the ego with another road user, measured in one frame.

    Attributes:
        ego_speed_mps: The ego's speed on the ground (m/s): Euro NCAP's
            *Vimpact*.
        other_speed_mps: The other road user's speed on the ground (m/s).
        relative_speed_mps: The ego's velocity along its own ``x`` axis less
            the other's along that axis (m/s): Euro NCAP's *Vrel_impact*.
            Positive while the ego closes on a road user ahead of it: the ego
            at 50 km/h into a car going its way at 20 km/h is 30 km/h; into
            one coming the other way at 20 km/h, 70 km/h.  Negative when a
            road user runs into the ego's rear faster than the ego goes.
        face: The face of the ego hit: one of :data:`IMPACT_FACES`.
        location_pct: Euro NCAP's impact location: :attr:`lateral_pct` on the
            front or the rear, :attr:`longitudinal_pct` on a side.
        lateral_pct: Where the contact point is across the ego's width, ``0``
            at its right edge (the nearside, driving on the right) and
            ``100`` at its left.
        longitudinal_pct: Where it is along the ego's length, ``0`` at its
            rear and ``100`` at its front.
        contact_x_m: The contact point ahead of the centre of the ego's box
            (m).
        contact_y_m: The contact point to the right of it (m).
    """

    ego_speed_mps: float
    other_speed_mps: float
    relative_speed_mps: float
    face: str
    location_pct: float
    lateral_pct: float
    longitudinal_pct: float
    contact_x_m: float
    contact_y_m: float

    @property
    def ego_speed_kmh(self) -> float:
        """:attr:`ego_speed_mps` in km/h."""
        return self.ego_speed_mps * MPS_TO_KMH

    @property
    def other_speed_kmh(self) -> float:
        """:attr:`other_speed_mps` in km/h."""
        return self.other_speed_mps * MPS_TO_KMH

    @property
    def relative_speed_kmh(self) -> float:
        """:attr:`relative_speed_mps` in km/h."""
        return self.relative_speed_mps * MPS_TO_KMH


def _mid(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _centre(box: Box) -> Point:
    return (
        sum(p[0] for p in box) / len(box),
        sum(p[1] for p in box) / len(box),
    )


def _clip(a: Point, b: Point, box: Box) -> Optional[tuple[float, float]]:
    """The stretch of segment *ab* inside the convex *box*, as the fractions
    ``(t0, t1)`` along it (``0`` at *a*, ``1`` at *b*); ``None`` when none is,
    or the box has no area (Cyrus-Beck: each edge's inside is the side its
    centre is on)."""
    centre = _centre(box)
    t0, t1 = 0.0, 1.0
    dx, dy = b[0] - a[0], b[1] - a[1]
    count = len(box)
    for i in range(count):
        p, q = box[i], box[(i + 1) % count]
        # The edge's normal, turned to the box's inside.
        nx, ny = -(q[1] - p[1]), q[0] - p[0]
        inside = nx * (centre[0] - p[0]) + ny * (centre[1] - p[1])
        if abs(inside) <= 1e-12:
            return None
        if inside < 0.0:
            nx, ny = -nx, -ny
        # Inside where n . (a + t d - p) >= 0.
        start = nx * (a[0] - p[0]) + ny * (a[1] - p[1])
        rate = nx * dx + ny * dy
        if abs(rate) <= 1e-12:
            if start < -1e-9:
                return None
            continue
        t = -start / rate
        if rate > 0.0:
            t0 = max(t0, t)
        else:
            t1 = min(t1, t)
        if t0 > t1 + 1e-12:
            return None
    return (t0, t1)


def _nearest_on_segment(p: Point, a: Point, b: Point) -> Point:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0
    if length2 > 0.0:
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return (a[0] + t * dx, a[1] + t * dy)


def _nearest_on_outline(box: Box, other: Box) -> Point:
    """The point of *box*'s outline nearest *other* (two boxes apart).

    The nearest points are from a corner of *other* to an edge of *box*, or a
    corner of *box* itself.  Where a face of each is parallel to the other's
    -- a car square behind another -- every point of the stretch of the face
    across from the other box is as near; the middle of that stretch is
    taken, as where the boxes overlap (:func:`_face_point`).
    """
    found: list[tuple[float, Point]] = []
    count = len(box)
    for p in other:
        for i in range(count):
            on = _nearest_on_segment(p, box[i], box[(i + 1) % count])
            found.append((math.hypot(p[0] - on[0], p[1] - on[1]), on))
    other_count = len(other)
    for corner in box:
        for j in range(other_count):
            on = _nearest_on_segment(corner, other[j], other[(j + 1) % other_count])
            found.append((math.hypot(corner[0] - on[0], corner[1] - on[1]), corner))
    best = min(gap for gap, _ in found)
    nearest = [point for gap, point in found if gap <= best + _ON_FACE_M]
    low_x = min(p[0] for p in nearest)
    high_x = max(p[0] for p in nearest)
    low_y = min(p[1] for p in nearest)
    high_y = max(p[1] for p in nearest)
    return ((low_x + high_x) / 2.0, (low_y + high_y) / 2.0)


def _face_of(x: float, y: float, half_length: float, half_width: float) -> str:
    """The face of a box a point of its outline (in its frame) is on: the
    front or the rear at a corner."""
    if x >= half_length - _ON_FACE_M:
        return "front"
    if x <= -half_length + _ON_FACE_M:
        return "rear"
    if abs(y - half_width) <= abs(y + half_width):
        return "right"
    return "left"


def _pct(value: float, low: float, span: float) -> float:
    """*value* as a percentage of *span* from *low*, held to 0..100."""
    if span <= 0.0:
        return 50.0
    return max(0.0, min(100.0, (value - low) / span * 100.0))


def measure_impact(
    ego_box: Box,
    ego_yaw_deg: float,
    ego_velocity: tuple[float, float],
    other_box: Box,
    other_velocity: tuple[float, float],
) -> ImpactMeasurement:
    """The impact of the ego, its box *ego_box* (front left, front right, rear
    right, rear left, :func:`~autoware_carla_scenario.utils.polygon.ground_box`)
    heading *ego_yaw_deg* and going at *ego_velocity* (``(vx, vy)`` in the
    world, m/s), with a road user whose box is *other_box*, going at
    *other_velocity*.

    The ego's axes are its box's, *ego_yaw_deg* only where the box has no
    length.  The boxes need not meet: apart, the contact is the point of the
    ego's outline nearest the other box (module docstring).
    """
    front = _mid(ego_box[0], ego_box[1])
    rear = _mid(ego_box[2], ego_box[3])
    length = math.hypot(front[0] - rear[0], front[1] - rear[1])
    width = math.hypot(ego_box[1][0] - ego_box[0][0], ego_box[1][1] - ego_box[0][1])
    yaw = math.radians(ego_yaw_deg)
    forward: Point = (math.cos(yaw), math.sin(yaw))
    if length > 0.0:
        forward = ((front[0] - rear[0]) / length, (front[1] - rear[1]) / length)
    # CARLA's frame is left-handed: the right of +x is +y.
    right = (-forward[1], forward[0])
    centre = _centre(ego_box)
    half_length, half_width = length / 2.0, width / 2.0

    axes: _Axes = (centre, forward, right)

    if boxes_meet(ego_box, other_box):
        face, contact = _overlap_contact(ego_box, other_box, axes)
    else:
        contact = _in_ego(_nearest_on_outline(ego_box, other_box), axes)
        face = _face_of(contact[0], contact[1], half_length, half_width)

    lateral_pct = _pct(half_width - contact[1], 0.0, width)
    longitudinal_pct = _pct(contact[0], -half_length, length)
    location = lateral_pct if face in ("front", "rear") else longitudinal_pct

    ego_along = ego_velocity[0] * forward[0] + ego_velocity[1] * forward[1]
    other_along = other_velocity[0] * forward[0] + other_velocity[1] * forward[1]
    return ImpactMeasurement(
        ego_speed_mps=math.hypot(ego_velocity[0], ego_velocity[1]),
        other_speed_mps=math.hypot(other_velocity[0], other_velocity[1]),
        relative_speed_mps=ego_along - other_along,
        face=face,
        location_pct=location,
        lateral_pct=lateral_pct,
        longitudinal_pct=longitudinal_pct,
        contact_x_m=contact[0],
        contact_y_m=contact[1],
    )


def _in_ego(point: Point, axes: _Axes) -> Point:
    """*point* in the ego's frame, *axes* its box's centre, forward and right
    unit vectors: ``(ahead, right)`` in metres."""
    centre, forward, right = axes
    dx, dy = point[0] - centre[0], point[1] - centre[1]
    return (dx * forward[0] + dy * forward[1], dx * right[0] + dy * right[1])


def _overlap_contact(ego_box: Box, other_box: Box, axes: _Axes) -> tuple[str, Point]:
    """The face of *ego_box* that *other_box*, meeting it, hits, and the
    contact point on it in the ego's frame (:func:`measure_impact`)."""
    # Each face as the ego's box draws it: front left -> front right, rear
    # right -> rear left, rear left -> front left, front right -> rear right.
    faces: list[tuple[str, Point, Point]] = [
        ("front", ego_box[0], ego_box[1]),
        ("rear", ego_box[2], ego_box[3]),
    ]
    sides: list[tuple[str, Point, Point]] = [
        ("left", ego_box[3], ego_box[0]),
        ("right", ego_box[1], ego_box[2]),
    ]
    for name, a, b in faces:
        if segment_meets_box(a, b, other_box):
            return (name, _in_ego(_face_point(a, b, other_box), axes))
    met = [side for side in sides if segment_meets_box(side[1], side[2], other_box)]
    if len(met) == 1:
        name, a, b = met[0]
        return (name, _in_ego(_face_point(a, b, other_box), axes))
    # Across both sides, or wholly inside the ego's box: its centre, on the
    # side it is towards.
    point = _in_ego(_centre(other_box), axes)
    return ("right" if point[1] >= 0.0 else "left", point)


def _face_point(a: Point, b: Point, other_box: Box) -> Point:
    """The middle of the stretch of the face *ab* inside *other_box*; the
    point of the face nearest the other box's centre when the box has no
    area (a pedestrian of no extent)."""
    stretch = _clip(a, b, other_box)
    if stretch is None:
        return _nearest_on_segment(_centre(other_box), a, b)
    t = (stretch[0] + stretch[1]) / 2.0
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
