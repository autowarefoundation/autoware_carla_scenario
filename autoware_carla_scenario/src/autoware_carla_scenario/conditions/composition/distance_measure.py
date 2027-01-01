"""How far apart two actors are, and what "apart" is being asked about.

Three measurements share this module because the answer to "are they 20 m
apart?" depends on two choices that a bare Euclidean distance quietly makes for
the author:

* **along which axis** -- the straight line between the two, or the gap along
  the road, or the offset across it;
* **between which points** -- centre to centre, or edge to edge.

Both are load-bearing.  A car in the next lane is not "20 m away" in any sense
a following-distance scenario means, and centre-to-centre is wrong by about a
vehicle length at exactly the ranges a close-quarters scenario is written
about.
"""

from __future__ import annotations

import enum
import math
from typing import TYPE_CHECKING, Optional

from ...kinematics import Vector3
from ...utils.polygon import polygon_distance
from .base import entity_axes

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ...coordinate.lane_lateral import LaneLateral

__all__ = ["RelativeDistanceType", "half_extent_along", "separation"]


class RelativeDistanceType(enum.Enum):
    """Which component of the separation is being measured.

    Mirrors OpenSCENARIO's ``RelativeDistanceType`` for the three values that
    have a meaning without a road reference.  ``LONGITUDINAL`` and ``LATERAL``
    are taken in the **source** entity's frame -- the entity coordinate system,
    in OpenSCENARIO's terms.

    OpenSCENARIO's ``lane`` coordinate system is a separate axis, chosen with
    ``coordinate_system`` rather than here, and measured by
    :mod:`autoware_carla_scenario.coordinate.lane_distance` along the road (the
    euclidean and longitudinal values) and, between two entities, by
    :mod:`autoware_carla_scenario.coordinate.lane_lateral` across the source's
    lane (the lateral one).

    Every value is a *distance*: non-negative, whichever side the target is on.
    A signed reading would make ``< 20`` true for a vehicle 30 m behind, which
    is not what a following-distance rule is asking.

    Attributes:
        EUCLIDEAN: Straight-line distance.
        LONGITUDINAL: Distance along the source's heading.
        LATERAL: Distance across it.
    """

    EUCLIDEAN = "euclidean"
    LONGITUDINAL = "longitudinal"
    LATERAL = "lateral"


def _box_yaw_degrees(box: "carla.BoundingBox") -> float:
    """Return *box*'s own yaw relative to its actor, in degrees.

    Zero for a box that reports no rotation.  Every vehicle and walker
    blueprint CARLA ships has an axis-aligned box, so this is nearly always
    zero -- which is exactly why it has to be read rather than assumed: the
    cases where it is not are the ones nobody would think to check.
    """
    try:
        rotation = box.rotation
    except AttributeError:
        return 0.0
    if rotation is None:
        return 0.0
    try:
        return float(rotation.yaw)
    except AttributeError:
        return 0.0
    except TypeError:
        return 0.0


def _bounding_box(actor: "carla.Actor") -> "Optional[carla.BoundingBox]":
    """Return *actor*'s bounding box, or ``None`` if it has none."""
    try:
        return actor.bounding_box
    except AttributeError:
        return None


def _box_axes(actor: "carla.Actor") -> "Optional[tuple[Vector3, Vector3]]":
    """Return the world ``(forward, left)`` axes of *actor*'s bounding box.

    The actor's own axes turned by the box's yaw.  ``left`` is re-derived from
    the turned forward rather than turned separately, so the two axes are
    produced by the same rule here as in :func:`entity_axes` and cannot come to
    disagree about which way left is.

    The box's yaw is in the same sense as the actor's, so adding the two is
    adding two angles of one convention -- there is no handedness conversion
    to get backwards.
    """
    box = _bounding_box(actor)
    axes = entity_axes(actor)
    if box is None or axes is None:
        return axes
    yaw = _box_yaw_degrees(box)
    if yaw == 0.0:
        return axes

    forward, _ = axes
    angle = math.radians(yaw)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    turned = Vector3(
        forward.x * cos_a - forward.y * sin_a,
        forward.x * sin_a + forward.y * cos_a,
        0.0,
    )
    return turned, Vector3(turned.y, -turned.x, 0.0)


def half_extent_along(actor: "carla.Actor", direction: Vector3) -> float:
    """Return how far *actor*'s bounding box reaches along *direction*.

    The support function of an oriented box: the box's half-extents projected
    onto the direction, summed.  Using the oriented box rather than a radius
    matters because a car is three times longer than it is wide, so a circle
    around it is wrong by a metre in one axis or the other whichever radius is
    picked.

    The box's own axes are used, not the actor's; see :func:`_box_axes`.

    An actor with no bounding box contributes nothing, which makes an
    edge-to-edge measurement degrade to centre-to-centre for that actor rather
    than fail.
    """
    box = _bounding_box(actor)
    if box is None:
        return 0.0
    axes = _box_axes(actor)
    if axes is None:
        return 0.0
    forward, left = axes
    extent = box.extent
    return (
        abs(direction.dot(forward)) * extent.x
        + abs(direction.dot(left)) * extent.y
        + abs(direction.z) * extent.z
    )


def free_along_road(
    source: "carla.Actor",
    target: Optional["carla.Actor"],
    along: float,
    yaw: float,
) -> float:
    """*along*, a distance along the road from *source* to *target*, between
    their bounding boxes: less each box's reach along the way the source faces
    (*yaw*, degrees; a half length, or a half width for one square across),
    clamped at zero while they overlap, keeping its sign.  A *target* of
    ``None`` is a place, a point with no box, so only the source's reach comes
    off.  This is how
    :class:`~autoware_carla_scenario.conditions.relative_clearance.RelativeClearanceCondition`
    measures free space, and what an entity distance (#4661) and a time to
    collision (#4665) measure along the road with *edge_to_edge*."""
    heading = math.radians(yaw)
    forward = Vector3(math.cos(heading), math.sin(heading), 0.0)
    reach = half_extent_along(source, forward)
    if target is not None:
        reach += half_extent_along(target, forward)
    return math.copysign(max(0.0, abs(along) - reach), along)


def free_across_lane(
    source: "carla.Actor", target: "carla.Actor", across: "LaneLateral"
) -> float:
    """*across*'s offset between the two bounding boxes: less each box's reach
    across the lane where it stands, clamped at zero while they overlap across
    it, keeping its side."""
    reach = 0.0
    for actor, yaw in ((source, across.source_yaw), (target, across.target_yaw)):
        heading = math.radians(yaw)
        reach += half_extent_along(
            actor, Vector3(-math.sin(heading), math.cos(heading), 0.0)
        )
    return math.copysign(max(0.0, abs(across.offset) - reach), across.offset)


def _box_centre(actor: "carla.Actor") -> Vector3:
    """Return the world-space centre of *actor*'s bounding box.

    A CARLA bounding box is positioned relative to the actor's origin rather
    than on it -- for a vehicle the box sits a little above and, on some
    models, slightly forward of the origin -- so measuring from the actor's
    location alone puts the box in the wrong place by that offset.
    """
    location = actor.get_location()
    centre = Vector3(location.x, location.y, location.z)
    box = _bounding_box(actor)
    axes = entity_axes(actor)
    if box is None or axes is None:
        return centre
    forward, left = axes
    offset = box.location
    # `left` is the negation of CARLA's own y, which is the axis a box offset
    # is written in, so the y term is subtracted rather than added.
    return Vector3(
        centre.x + forward.x * offset.x - left.x * offset.y,
        centre.y + forward.y * offset.x - left.y * offset.y,
        centre.z + offset.z,
    )


#: The world's vertical axis, for the height gap of the Euclidean measurement.
_WORLD_Z = Vector3(0.0, 0.0, 1.0)


def _ground_corners(actor: "carla.Actor", centre: Vector3) -> list[tuple[float, float]]:
    """Return the corners of *actor*'s oriented box on the ground plane.

    The box sits at *centre* (:func:`_box_centre`) and is turned to its own
    axes (:func:`_box_axes`), so its offset and its yaw are those every other
    measurement in this module uses.  An actor with no bounding box, or whose
    heading is degenerate, is the single point *centre* -- the same "contributes
    nothing" :func:`half_extent_along` gives it.
    """
    box = _bounding_box(actor)
    axes = _box_axes(actor)
    if box is None or axes is None:
        return [(centre.x, centre.y)]
    forward, left = axes
    extent = box.extent
    fx, fy = forward.x * extent.x, forward.y * extent.x
    lx, ly = left.x * extent.y, left.y * extent.y
    return [
        (centre.x + fx + lx, centre.y + fy + ly),
        (centre.x + fx - lx, centre.y + fy - ly),
        (centre.x - fx - lx, centre.y - fy - ly),
        (centre.x - fx + lx, centre.y - fy + ly),
    ]


def _euclidean_gap(
    source: "carla.Actor",
    target: "carla.Actor",
    src: Vector3,
    tgt: Vector3,
    vertical: bool,
) -> float:
    """Return the closest distance between the two boxes centred at *src*, *tgt*.

    The ground-plane gap is the distance between the two oriented boxes
    (:func:`~autoware_carla_scenario.utils.polygon.polygon_distance`), zero
    once they touch or overlap, so it does not depend on how the road happens
    to be turned on the map.  Subtracting each box's reach along the
    centre-to-centre line is wrong whenever the two are separated along more
    than one of their axes (for boxes of half-extent ``(2.5, 1.0)`` whose
    centres are ``(6, 6)`` apart it gives 3.54 m where the true gap is
    4.12 m), and taking each box as its world-aligned enclosure is wrong for
    any heading off a world axis (two cars 10 m apart on a 45 degree road
    read 3 m rather than 5 m).

    With *vertical*, the height gap -- the boxes' separation along z beyond
    their two half-heights -- is combined with the ground gap as the other leg
    of a right angle, which is exact for two upright boxes.
    """
    ground = polygon_distance(
        _ground_corners(source, src), _ground_corners(target, tgt)
    )
    if not vertical:
        return ground
    reach = half_extent_along(source, _WORLD_Z) + half_extent_along(target, _WORLD_Z)
    height = max(0.0, abs(tgt.z - src.z) - reach)
    return math.sqrt(ground * ground + height * height)


#: Two closest-point pairs this close in length are the same distance.
_TIE_TOLERANCE_M = 1e-9

#: Below this gap, or between normals this close to parallel, the normal
#: from one closest point to the other is not well defined.
_NORMAL_EPSILON = 1e-9


def _foot(
    p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
) -> tuple[float, float]:
    """Return the point of segment *ab* nearest *p* (*a* when the ends meet)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    t = 0.0
    if length2 > 0.0:
        t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2))
    return (a[0] + t * dx, a[1] + t * dy)


def _closest_points(
    one: list[tuple[float, float]], other: list[tuple[float, float]]
) -> Optional[tuple[tuple[float, float], tuple[float, float]]]:
    """Return the closest points ``(on one, on other)`` of two convex polygons
    that do not meet, or ``None`` when they are not one pair.

    Two convex polygons apart are closest between a corner of one and an edge
    of the other, so every corner is footed on every edge of the other
    polygon, both ways round.  A polygon of one corner is a point, its single
    edge that point twice.  The pairs that tie for the shortest are kept: on
    parallel edges facing each other there are many, all along the same
    normal, and those are one answer; pairs along different normals, which
    convex polygons apart cannot have but rounding can, give ``None``, as
    does no polygon or a gap too small for a normal.
    """
    if not one or not other:
        return None
    pairs: list[tuple[float, tuple[float, float], tuple[float, float]]] = []
    for mine, theirs, flipped in ((one, other, False), (other, one, True)):
        count = len(theirs)
        for p in mine:
            for j in range(count):
                q = _foot(p, theirs[j], theirs[(j + 1) % count])
                length = math.hypot(q[0] - p[0], q[1] - p[1])
                pairs.append((length, q, p) if flipped else (length, p, q))
    best, near, far = min(pairs, key=lambda pair: pair[0])
    if best < _NORMAL_EPSILON:
        return None
    found = (near, far)  # the shortest itself, the ties checked against it
    for length, p, q in pairs:
        if length > best + _TIE_TOLERANCE_M:
            continue
        fx, fy = found[1][0] - found[0][0], found[1][1] - found[0][1]
        nx, ny = q[0] - p[0], q[1] - p[1]
        if (fx * nx + fy * ny) < (1.0 - _NORMAL_EPSILON) * math.hypot(
            fx, fy
        ) * math.hypot(nx, ny):
            return None  # a tie along two normals
    return found


def _gap_and_normal(
    source: "carla.Actor",
    target: "Optional[carla.Actor]",
    src: Vector3,
    tgt: Vector3,
) -> tuple[float, Optional[Vector3]]:
    """Return the ground-plane gap from *source*'s box at *src* to *target*'s
    at *tgt* -- or, with no *target*, to the point *tgt* -- and the unit
    normal from the closest point of the first to that of the second.

    The gap is :func:`_euclidean_gap`'s (on the ground), zero once the two
    touch or overlap; to a point it is the oriented box's distance to it.
    The normal is the direction the gap shrinks fastest along when either
    moves, so ``-d(gap)/dt`` is the relative velocity on it.  It is ``None``
    when the gap is zero or the closest points do not single one out.
    """
    corners = _ground_corners(source, src)
    others = _ground_corners(target, tgt) if target is not None else [(tgt.x, tgt.y)]
    gap = polygon_distance(corners, others)
    if not gap > 0.0 or math.isinf(gap):
        return gap, None
    closest = _closest_points(corners, others)
    if closest is None:
        return gap, None
    p, q = closest
    nx, ny = q[0] - p[0], q[1] - p[1]
    length = math.hypot(nx, ny)
    if length < _NORMAL_EPSILON:
        return gap, None
    return gap, Vector3(nx / length, ny / length, 0.0)


def separation(
    source: "carla.Actor",
    target: "carla.Actor",
    *,
    distance_type: RelativeDistanceType = RelativeDistanceType.EUCLIDEAN,
    edge_to_edge: bool = False,
    vertical: bool = False,
    signed: bool = False,
) -> Optional[float]:
    """Return the distance from *source* to *target*, or ``None`` if unknowable.

    Args:
        source: The actor measured from; its heading defines the axes for a
            directional *distance_type*.
        target: The actor measured to.
        distance_type: Which component to measure.
        edge_to_edge: Measure between the two bounding boxes rather than
            between the two centres, clamped at zero once they overlap.  This
            is OpenSCENARIO's ``freespace``, under a name that says what the
            measurement runs between.
        vertical: Include the height difference.  Only meaningful for
            :attr:`RelativeDistanceType.EUCLIDEAN`; the directional components
            are ground-plane by construction.
        signed: For a directional *distance_type*, which side of *source*
            the target is on: positive ahead of it (or to its left), negative
            behind it (or to its right).  With *edge_to_edge*, the gap between
            the boxes keeps that sign and is zero while they overlap along
            that axis.  Ignored for :attr:`RelativeDistanceType.EUCLIDEAN`,
            which has no side.

    Returns:
        The distance in metres, or ``None`` when a directional component was
        asked for and the source's heading is degenerate -- which is "cannot
        tell" and must not be reported as a zero component.
    """
    if edge_to_edge:
        src = _box_centre(source)
        tgt = _box_centre(target)
    else:
        src_location = source.get_location()
        tgt_location = target.get_location()
        src = Vector3(src_location.x, src_location.y, src_location.z)
        tgt = Vector3(tgt_location.x, tgt_location.y, tgt_location.z)

    delta = Vector3(
        tgt.x - src.x,
        tgt.y - src.y,
        (tgt.z - src.z) if vertical else 0.0,
    )

    if distance_type is RelativeDistanceType.EUCLIDEAN:
        if not edge_to_edge:
            return delta.magnitude()
        return _euclidean_gap(source, target, src, tgt, vertical)

    axes = entity_axes(source)
    if axes is None:
        return None
    forward, left = axes
    axis = forward if distance_type is RelativeDistanceType.LONGITUDINAL else left

    along = delta.dot(axis)
    side = -1.0 if signed and along < 0.0 else 1.0
    distance = abs(along)
    if not edge_to_edge:
        return side * distance
    return side * max(
        0.0,
        distance - half_extent_along(source, axis) - half_extent_along(target, axis),
    )
