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
overlap, the middle of the overlap.  Wholly inside the ego's box, the face
is the one nearest the other box's centre, and the point the one of that
face nearest it.  Where they do not quite touch -- CARLA's
collision sensor reports the vehicles' meshes, not their boxes -- the point is
the one of the ego's outline nearest the other box, and the face the one it is
on.

The frame a collision is seen in is the wrong one to measure: by then the
physics has exchanged the momentum of the impact, the ego has lost most of
its speed and the other road user has been pushed on, while Euro NCAP's
*Vimpact* is the speed the two first touch at.  :func:`first_contact`
measures from the last frame *before* the contact: it sweeps the two boxes
from there along their motion to the instant they first touch (in closed
form, by the separating axes of the two boxes,
:func:`sweep_to_contact`), takes that frame's speeds, and the contact point
a bumper's crush (:data:`CONTACT_DEPTH_M`) past first touch, so that two
faces meeting square still read the middle of their overlap and not the one
corner that touches first.  The push stops where the other box would pass
wholly through the face it came in by, or be on no face at all: a box
shallower than the crush (a point or a segment, of no depth, at first touch)
is read on the face it hits, not inside the ego's box on none, at the middle
of the stretch of that face it swept from first touch on.

The velocities are what CARLA reports, checked against how far the actor
moved since the tick before (:func:`moving_velocity`): CARLA reports 0 for
an actor it moves by placing it rather than by its physics -- a walker on
its controller, an actor put where its trajectory says each tick
(``set_transform``) -- though it walks or drives on.  Where the reported
velocity disagrees with the motion that much, the motion's is taken.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .constants import FIXED_DELTA_SECONDS
from .utils.polygon import Box, Point, box_centre, boxes_meet, segment_meets_box

__all__ = [
    "CONTACT_DEPTH_M",
    "CONTACT_WINDOW_SLACK_S",
    "IMPACT_FACES",
    "ImpactMeasurement",
    "MPS_TO_KMH",
    "MAX_POSE_SPAN_S",
    "POSE_TELEPORT_MPS",
    "contact_window_s",
    "first_contact",
    "measure_impact",
    "moving_velocity",
    "pose_velocity",
    "sweep_to_contact",
]

#: Metres a second to kilometres an hour.
MPS_TO_KMH = 3.6

#: The faces of the ego a road user can hit, in the order a corner hit is
#: given to: the front, then the rear, then a side.
IMPACT_FACES: tuple[str, ...] = ("front", "rear", "left", "right")

#: How far (m), along their relative motion, the boxes are pushed into each
#: other past first touch to read the contact point (:func:`first_contact`):
#: a real bumper crushes that much in a millisecond.  Enough to take in the
#: whole of two faces meeting square though one is turned a degree or so to
#: the other (at 1 degree, the far end of a 2 m face is 3.5 cm behind).
CONTACT_DEPTH_M = 0.05

#: How far (s) past the interval between the frame before an impact and the
#: impact's own the first touch swept from the frame before may lie
#: (:func:`contact_window_s`): the clocks' rounding, not a contact the motion
#: of the frame before only brings about later.
CONTACT_WINDOW_SLACK_S = 0.005

#: Faster than this (m/s) between two ticks no road user moves: a move that
#: fast is a teleport (put where its run starts, brought in from under the
#: map), which says nothing of its velocity (:func:`pose_velocity`).
POSE_TELEPORT_MPS = 100.0

#: Further apart than this (s) two poses are not consecutive ticks, and say
#: nothing of the velocity now (:func:`pose_velocity`).
MAX_POSE_SPAN_S = 1.0

#: How far (m/s) the reported velocity must be from the poses' to be taken
#: for a misreading (:func:`moving_velocity`): at least this, ...
_DISAGREE_MPS = 0.5
#: ... and at least this fraction of the poses' speed.
_DISAGREE_FRACTION = 0.5

#: The ego's frame: its box's centre, and its forward and right unit vectors.
_Axes = tuple[Point, Point, Point]

#: How near (m) a point must be to an edge of the ego's box to be on it.
_ON_FACE_M = 1e-6

#: The most halvings :func:`_last_on_a_face` makes: more than a double has
#: bits, so the floats run out first.
_BISECTIONS = 64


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
        contact_time_s: Seconds from the frame measured to the instant the
            boxes first touch (:func:`first_contact`; negative when they
            already met in it); ``None`` when measured in the frame as it
            is (:func:`measure_impact`).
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
    contact_time_s: Optional[float] = None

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


def pose_velocity(
    previous: Point, current: Point, span_s: float
) -> Optional[tuple[float, float]]:
    """The velocity (``(vx, vy)``, m/s) of a road user at *current* that was
    at *previous* *span_s* seconds before: the finite difference of the two
    poses.  ``None`` when they say nothing of it: no time between them, more
    than :data:`MAX_POSE_SPAN_S`, or a move faster than
    :data:`POSE_TELEPORT_MPS` (a teleport)."""
    if not (0.0 < span_s <= MAX_POSE_SPAN_S):
        return None
    vx = (current[0] - previous[0]) / span_s
    vy = (current[1] - previous[1]) / span_s
    if math.hypot(vx, vy) > POSE_TELEPORT_MPS:
        return None
    return (vx, vy)


def moving_velocity(
    reported: tuple[float, float],
    previous: Optional[Point],
    current: Point,
    span_s: float,
) -> tuple[float, float]:
    """A road user's velocity (``(vx, vy)``, m/s): what CARLA *reported*,
    unless it disagrees strongly with its motion from *previous* (``None``:
    not known) to *current* over *span_s* seconds
    (:func:`pose_velocity`), whose velocity is then taken.

    CARLA reports 0 for an actor it does not move by its physics: a walker on
    its controller, a walker or a vehicle placed by ``set_transform`` each
    tick (a trajectory in ``position`` mode).  Such a reading differs from
    the motion by the actor's whole speed.  An actor its physics drives
    reports its velocity at the tick, which the poses only average over the
    tick before (behind by half a tick's change of speed: 0.25 m/s braking
    at 1 g, ticked at 20 Hz): it is kept unless the two differ by more than
    :data:`_DISAGREE_MPS` *and* half the poses' speed, which no physics
    reading does and every misreading of a moving actor does.
    """
    if previous is None:
        return reported
    at: Point = previous
    moved = pose_velocity(at, current, span_s)
    if moved is None:
        return reported
    found: tuple[float, float] = moved
    off = math.hypot(reported[0] - found[0], reported[1] - found[1])
    speed = math.hypot(found[0], found[1])
    if off > _DISAGREE_MPS and off > _DISAGREE_FRACTION * speed:
        return found
    return reported


def _mid(a: Point, b: Point) -> Point:
    return ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)


def _clip(a: Point, b: Point, box: Box) -> Optional[tuple[float, float]]:
    """The stretch of segment *ab* inside the convex *box*, as the fractions
    ``(t0, t1)`` along it (``0`` at *a*, ``1`` at *b*); ``None`` when none is,
    or the box has no area (Cyrus-Beck: each edge's inside is the side its
    centre is on)."""
    centre = box_centre(box)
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

    The boxes and velocities are taken as they are: in the frame a collision
    is seen in, the impact has already happened (:func:`first_contact`
    measures from the frame before it).  A road user wholly inside the ego's
    box there, on none of its faces, hits the face nearest its centre, at the
    point of that face nearest it.
    """
    return _measure(ego_box, ego_yaw_deg, ego_velocity, other_box, other_velocity)


def _measure(
    ego_box: Box,
    ego_yaw_deg: float,
    ego_velocity: tuple[float, float],
    other_box: Box,
    other_velocity: tuple[float, float],
    swept: Optional[Box] = None,
) -> ImpactMeasurement:
    """:func:`measure_impact`, the contact point read on the face hit from
    *swept*, the region the other box swept on its way in, where given
    (:func:`first_contact`)."""
    axes, half_length, half_width = _frame_of(ego_box, ego_yaw_deg)
    forward = axes[1]
    length, width = 2.0 * half_length, 2.0 * half_width

    if boxes_meet(ego_box, other_box):
        face, contact = _overlap_contact(ego_box, other_box, axes, swept)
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


def _frame_of(ego_box: Box, ego_yaw_deg: float) -> tuple[_Axes, float, float]:
    """The ego's frame (:data:`_Axes`), its half length and its half width,
    from its box; its axes from *ego_yaw_deg* only where the box has no
    length."""
    front = _mid(ego_box[0], ego_box[1])
    rear = _mid(ego_box[2], ego_box[3])
    length = math.hypot(front[0] - rear[0], front[1] - rear[1])
    width = math.hypot(ego_box[1][0] - ego_box[0][0], ego_box[1][1] - ego_box[0][1])
    yaw = math.radians(ego_yaw_deg)
    forward: Point = (math.cos(yaw), math.sin(yaw))
    if length > 0.0:
        forward = ((front[0] - rear[0]) / length, (front[1] - rear[1]) / length)
    # CARLA's frame is left-handed: the right of +x is +y.
    right: Point = (-forward[1], forward[0])
    axes: _Axes = (box_centre(ego_box), forward, right)
    return (axes, length / 2.0, width / 2.0)


def _moved(box: Box, velocity: tuple[float, float], t: float) -> Box:
    return [(p[0] + velocity[0] * t, p[1] + velocity[1] * t) for p in box]


def _axes_of(box: Box) -> list[Point]:
    """The normals of *box*'s edges (not of unit length)."""
    count = len(box)
    found: list[Point] = []
    for i in range(count):
        p, q = box[i], box[(i + 1) % count]
        found.append((-(q[1] - p[1]), q[0] - p[0]))
    return found


def _span(box: Box, axis: Point) -> tuple[float, float]:
    values = [p[0] * axis[0] + p[1] * axis[1] for p in box]
    return (min(values), max(values))


def sweep_to_contact(
    ego_box: Box,
    ego_velocity: tuple[float, float],
    other_box: Box,
    other_velocity: tuple[float, float],
) -> Optional[tuple[float, float]]:
    """When the two boxes, each moving on at its velocity (``(vx, vy)``,
    m/s) without turning, touch: the seconds ``(t_enter, t_exit)`` from now
    they first meet and last do; ``None`` when they never do.

    *t_enter* is negative when they already overlap, and ``-inf`` (and
    *t_exit* ``inf``) when they overlap and do not move apart.  The
    separating axis theorem over time: on each axis of the two boxes, the
    times their shadows overlap, and the times all do.
    """
    vx = other_velocity[0] - ego_velocity[0]
    vy = other_velocity[1] - ego_velocity[1]
    t_enter, t_exit = -math.inf, math.inf
    for axis in _axes_of(ego_box) + _axes_of(other_box):
        if abs(axis[0]) <= 1e-12 and abs(axis[1]) <= 1e-12:
            # An edge of no length (a box of no extent) has no normal.
            continue
        ego_low, ego_high = _span(ego_box, axis)
        other_low, other_high = _span(other_box, axis)
        rate = vx * axis[0] + vy * axis[1]
        if abs(rate) <= 1e-12:
            if other_low > ego_high or other_high < ego_low:
                return None
            continue
        # Overlap while other_low + rate t <= ego_high and
        # other_high + rate t >= ego_low.
        first = (ego_low - other_high) / rate
        last = (ego_high - other_low) / rate
        if first > last:
            first, last = last, first
        t_enter = max(t_enter, first)
        t_exit = min(t_exit, last)
        if t_enter > t_exit:
            return None
    return (t_enter, t_exit)


def contact_window_s(span_s: Optional[float]) -> float:
    """How far on (s) from the frame before an impact :func:`first_contact`
    may find the boxes' first touch: *span_s*, the time from that frame to
    the one the impact is seen in, or one tick
    (:data:`~autoware_carla_scenario.constants.FIXED_DELTA_SECONDS`) when it
    is not known, and :data:`CONTACT_WINDOW_SLACK_S` more.

    The boxes met by the impact's frame, so a first touch their motion puts
    later than that is not the impact's: the motion changed between the two
    frames (a road user that turned or sped up into the ego), and the impact
    is measured as the impact's frame has it.
    """
    span = FIXED_DELTA_SECONDS
    if span_s is not None and span_s > 0.0:
        known: float = span_s
        span = known
    return span + CONTACT_WINDOW_SLACK_S


def first_contact(
    ego_box: Box,
    ego_yaw_deg: float,
    ego_velocity: tuple[float, float],
    other_box: Box,
    other_velocity: tuple[float, float],
    *,
    earliest_s: float = 0.0,
    latest_s: float = math.inf,
) -> Optional[ImpactMeasurement]:
    """The impact of the ego with another road user, measured where their
    boxes first touch: the boxes and velocities those of the last frame
    *before* the contact (arguments as :func:`measure_impact`'s).

    Both boxes are moved on at their velocities, without turning, to the
    instant they first touch (:func:`sweep_to_contact`), which must be
    between *earliest_s* and *latest_s* seconds from the frame: by default
    from it on.  A caller measuring an impact seen in a later frame bounds
    *latest_s* by the time to that frame (:func:`contact_window_s`): a touch
    further on is not the impact's.  The speeds are the frame's -- those
    before the impact, Euro NCAP's -- and the contact point (the middle of
    the overlap, as :func:`measure_impact` reads it) :data:`CONTACT_DEPTH_M`
    along their relative motion past first touch (half-way through their
    overlap if they cross in less), and no further than the other box takes
    to pass wholly through the face it came in by
    (:func:`_through_face_s`), or, first touched by a corner of the ego, to
    be on none of its faces (:func:`_last_on_a_face`): a box shallower than
    the crush -- a point or a segment of no depth, at first touch itself --
    is read on that face, not inside the ego's box on none of its faces
    (#3746), at the middle of the stretch of the face it swept from first
    touch on.
    :attr:`ImpactMeasurement.contact_time_s` is the instant of first touch.

    ``None`` when the boxes do not touch in that window along their motion:
    they already overlap from before *earliest_s*, or their motion does not
    bring them together (a road user that turned into the ego, an ego that
    sped up); the caller then measures a frame as it is
    (:func:`measure_impact`).
    """
    swept = sweep_to_contact(ego_box, ego_velocity, other_box, other_velocity)
    if swept is None:
        return None
    t_enter, t_exit = swept
    if not (earliest_s <= t_enter <= latest_s):
        return None
    relative = math.hypot(
        other_velocity[0] - ego_velocity[0], other_velocity[1] - ego_velocity[1]
    )
    t_contact = t_enter
    passed: Optional[Box] = None
    if relative > 0.0:
        t_contact = min(t_enter + CONTACT_DEPTH_M / relative, (t_enter + t_exit) / 2.0)
        through = max(
            t_enter,
            _through_face_s(ego_box, ego_velocity, other_box, other_velocity, t_enter),
        )
        if through < t_contact:
            # A box shallower than the crush: read where it has passed
            # through the face it came in by.
            t_contact = through
        elif _on_no_face(ego_box, ego_velocity, other_box, other_velocity, t_contact):
            # One shallower than the crush, first touched by a corner of the
            # ego, pushed past all its faces: read the last instant it is
            # still on one.
            t_contact = _last_on_a_face(
                ego_box, ego_velocity, other_box, other_velocity, t_enter, t_contact
            )
        if (
            t_contact < t_enter + CONTACT_DEPTH_M / relative
            and t_contact < (t_enter + t_exit) / 2.0
        ):
            # Over all of the face it swept from first touch on.
            back = t_contact - t_enter
            passed = _hull(
                [
                    (
                        p[0] + other_velocity[0] * t_enter + ego_velocity[0] * back,
                        p[1] + other_velocity[1] * t_enter + ego_velocity[1] * back,
                    )
                    for p in other_box
                ]
                + _moved(other_box, other_velocity, t_contact)
            )
    found = _measure(
        _moved(ego_box, ego_velocity, t_contact),
        ego_yaw_deg,
        ego_velocity,
        _moved(other_box, other_velocity, t_contact),
        other_velocity,
        passed,
    )
    return ImpactMeasurement(
        ego_speed_mps=found.ego_speed_mps,
        other_speed_mps=found.other_speed_mps,
        relative_speed_mps=found.relative_speed_mps,
        face=found.face,
        location_pct=found.location_pct,
        lateral_pct=found.lateral_pct,
        longitudinal_pct=found.longitudinal_pct,
        contact_x_m=found.contact_x_m,
        contact_y_m=found.contact_y_m,
        contact_time_s=t_enter,
    )


def _in_ego(point: Point, axes: _Axes) -> Point:
    """*point* in the ego's frame, *axes* its box's centre, forward and right
    unit vectors: ``(ahead, right)`` in metres."""
    centre, forward, right = axes
    dx, dy = point[0] - centre[0], point[1] - centre[1]
    return (dx * forward[0] + dy * forward[1], dx * right[0] + dy * right[1])


def _overlap_contact(
    ego_box: Box, other_box: Box, axes: _Axes, swept: Optional[Box] = None
) -> tuple[str, Point]:
    """The face of *ego_box* that *other_box*, meeting it, hits, and the
    contact point on it in the ego's frame (:func:`measure_impact`): the
    middle of the stretch of the face inside *other_box*, or inside *swept*
    where given."""
    reading = other_box if swept is None else swept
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
            return (name, _in_ego(_face_point(a, b, reading), axes))
    met = [side for side in sides if segment_meets_box(side[1], side[2], other_box)]
    if len(met) == 1:
        name, a, b = met[0]
        return (name, _in_ego(_face_point(a, b, reading), axes))
    point = _in_ego(box_centre(other_box), axes)
    if not met:
        # Wholly inside the ego's box (#3746): the face nearest its centre,
        # and the point of that face nearest it.
        return _nearest_face(point, ego_box)
    # Across both sides: its centre, on the side it is towards.
    return ("right" if point[1] >= 0.0 else "left", point)


def _on_no_face(
    ego_box: Box,
    ego_velocity: tuple[float, float],
    other_box: Box,
    other_velocity: tuple[float, float],
    t: float,
) -> bool:
    """Whether the two boxes, moved on *t* seconds, overlap with the other on
    neither the front nor the rear of the ego's box nor on one side alone:
    wholly inside it, or across both its sides (:func:`_overlap_contact`'s
    fallbacks)."""
    ego = _moved(ego_box, ego_velocity, t)
    other = _moved(other_box, other_velocity, t)
    if not boxes_meet(ego, other):
        return False
    if segment_meets_box(ego[0], ego[1], other) or segment_meets_box(
        ego[2], ego[3], other
    ):
        return False
    left = segment_meets_box(ego[3], ego[0], other)
    right = segment_meets_box(ego[1], ego[2], other)
    return left == right


def _last_on_a_face(
    ego_box: Box,
    ego_velocity: tuple[float, float],
    other_box: Box,
    other_velocity: tuple[float, float],
    t_enter: float,
    t_late: float,
) -> float:
    """The last instant between *t_enter*, when the boxes first touch, and
    *t_late*, when the other is on no face of the ego's box
    (:func:`_on_no_face`), that it is still on one: by bisection, to
    within a nanosecond or as near as the floats between them go
    (:data:`_BISECTIONS` halvings at most, so that it ends however far off
    the contact is).  *t_enter* when it is on none then either."""
    early, late = t_enter, t_late
    if _on_no_face(ego_box, ego_velocity, other_box, other_velocity, early):
        return t_enter
    for _ in range(_BISECTIONS):
        if late - early <= 1e-9:
            break
        middle = (early + late) / 2.0
        if middle <= early or middle >= late:
            # No float between them: as near as it gets.
            break
        if _on_no_face(ego_box, ego_velocity, other_box, other_velocity, middle):
            late = middle
        else:
            early = middle
    return early


def _through_face_s(
    ego_box: Box,
    ego_velocity: tuple[float, float],
    other_box: Box,
    other_velocity: tuple[float, float],
    t_enter: float,
) -> float:
    """Seconds from the frame to the instant *other_box*, moving into the
    ego's box at their relative velocity, has passed wholly through the face
    of the ego's box it came in by at *t_enter* -- all of it on the inside of
    that face's line; ``inf`` when it came in by none (a corner of the ego
    first touching a face of the other box) or never passes one.

    A face is one it came in by when, at first touch, the other box is all
    on or beyond its line.  A box at least :data:`CONTACT_DEPTH_M` deep
    across that line takes at least the crush depth along the relative
    motion to pass it; a point or a segment of no depth passes it at first
    touch.
    """
    vx = other_velocity[0] - ego_velocity[0]
    vy = other_velocity[1] - ego_velocity[1]
    centre = box_centre(ego_box)
    found = math.inf
    count = len(ego_box)
    for i in range(count):
        p, q = ego_box[i], ego_box[(i + 1) % count]
        length = math.hypot(q[0] - p[0], q[1] - p[1])
        if length <= 0.0:
            continue
        # The face's unit normal, turned outwards.
        nx, ny = (q[1] - p[1]) / length, -(q[0] - p[0]) / length
        if nx * (centre[0] - p[0]) + ny * (centre[1] - p[1]) > 0.0:
            nx, ny = -nx, -ny
        rate = nx * vx + ny * vy
        if rate >= 0.0:
            continue
        # How far out of the face's line each corner is, in the frame.
        out = [nx * (c[0] - p[0]) + ny * (c[1] - p[1]) for c in other_box]
        if min(out) + rate * t_enter < -_ON_FACE_M:
            continue
        found = min(found, max(out) / -rate)
    return found


def _nearest_face(point: Point, ego_box: Box) -> tuple[str, Point]:
    """The face of the ego's box nearest *point* (in the ego's frame, inside
    the box), the front before the rear before a side where two are as near,
    and *point* moved onto it."""
    _, half_length, half_width = _frame_of(ego_box, 0.0)
    x, y = point
    gaps = [
        (half_length - x, "front"),
        (half_length + x, "rear"),
        (half_width + y, "left"),
        (half_width - y, "right"),
    ]
    gap = min(found for found, _ in gaps)
    face = next(name for found, name in gaps if found <= gap + _ON_FACE_M)
    if face == "front":
        return (face, (half_length, y))
    if face == "rear":
        return (face, (-half_length, y))
    if face == "left":
        return (face, (x, -half_width))
    return (face, (x, half_width))


def _face_point(a: Point, b: Point, other_box: Box) -> Point:
    """The middle of the stretch of the face *ab* inside *other_box*.  A box
    of no area (a pedestrian of no extent) is the point or the segment it
    is: the middle of the stretch of the face it lies along, the point it
    crosses the face at, or else the point of the face nearest its
    centre."""
    stretch = _clip(a, b, other_box)
    if stretch is None:
        stretch = _on_face(a, b, other_box)
    if stretch is None:
        return _nearest_on_segment(box_centre(other_box), a, b)
    t = (stretch[0] + stretch[1]) / 2.0
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))


def _on_face(a: Point, b: Point, other_box: Box) -> Optional[tuple[float, float]]:
    """The stretch of the face *ab* that *other_box*, a point or a segment of
    no area, covers, as the fractions ``(t0, t1)`` along it: the stretch it
    lies along, or the one point it crosses the face at; ``None`` when it
    does neither."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length <= 0.0:
        return None
    # The segment's ends: the two corners furthest apart.
    first, last = other_box[0], other_box[0]
    spread = -1.0
    for p in other_box:
        for q in other_box:
            gap = math.hypot(q[0] - p[0], q[1] - p[1])
            if gap > spread:
                first, last, spread = p, q, gap
    # How far across the face's line each end is, and along the face.
    across = [(dx * (e[1] - a[1]) - dy * (e[0] - a[0])) / length for e in (first, last)]
    along = [
        ((e[0] - a[0]) * dx + (e[1] - a[1]) * dy) / (length * length)
        for e in (first, last)
    ]
    slack = _ON_FACE_M / length
    on = [abs(value) <= _ON_FACE_M for value in across]
    if on[0] and on[1]:
        t0, t1 = min(along), max(along)
    elif on[0] or on[1]:
        # An end on the face's line: it touches the face there.
        t0 = t1 = along[0] if on[0] else along[1]
    elif across[0] * across[1] > 0.0:
        return None
    else:
        # It crosses the face's line: where.
        t0 = t1 = along[0] + across[0] / (across[0] - across[1]) * (along[1] - along[0])
    if t1 < -slack or t0 > 1.0 + slack:
        return None
    return (min(1.0, max(0.0, t0)), min(1.0, max(0.0, t1)))


def _hull(points: list[Point]) -> Box:
    """The convex hull of *points* (Andrew's monotone chain), points nearer
    than :data:`_ON_FACE_M` to one kept taken as one."""
    kept: list[Point] = []
    for p in sorted(points):
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > _ON_FACE_M for q in kept):
            kept.append(p)
    if len(kept) < 3:
        return kept
    lower: list[Point] = []
    for p in kept:
        while len(lower) >= 2 and _turn(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(kept):
        while len(upper) >= 2 and _turn(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _turn(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
