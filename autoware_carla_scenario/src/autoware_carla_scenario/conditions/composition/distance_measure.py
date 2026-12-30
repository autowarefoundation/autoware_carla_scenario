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

__all__ = ["RelativeDistanceType", "half_extent_along", "separation"]


class RelativeDistanceType(enum.Enum):
    """Which component of the separation is being measured.

    Mirrors OpenSCENARIO's ``RelativeDistanceType`` for the three values that
    have a meaning without a road reference.  ``LONGITUDINAL`` and ``LATERAL``
    are taken in the **source** entity's frame -- the entity coordinate system,
    in OpenSCENARIO's terms.

    OpenSCENARIO's ``lane`` coordinate system is a separate axis, chosen with
    ``coordinate_system`` rather than here, and measured by
    :mod:`autoware_carla_scenario.coordinate.lane_distance`.  It is along the
    road by construction, so of the three values below only the euclidean and
    longitudinal ones still mean anything once it is picked.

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


def _gap_to_point(actor: "carla.Actor", centre: Vector3, point: Vector3) -> float:
    """Return the ground-plane distance from *actor*'s box, centred at
    *centre*, to *point*: zero once the point is on or in the box.

    The point has no box, so this is :func:`_euclidean_gap` with the target
    shrunk to a single corner -- the oriented-box distance, not the box's
    reach along the line to the point, which under-reads off the box's axes.
    """
    return polygon_distance(_ground_corners(actor, centre), [(point.x, point.y)])


def separation(
    source: "carla.Actor",
    target: "carla.Actor",
    *,
    distance_type: RelativeDistanceType = RelativeDistanceType.EUCLIDEAN,
    edge_to_edge: bool = False,
    vertical: bool = False,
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

    distance = abs(delta.dot(axis))
    if not edge_to_edge:
        return distance
    return max(
        0.0,
        distance - half_extent_along(source, axis) - half_extent_along(target, axis),
    )
