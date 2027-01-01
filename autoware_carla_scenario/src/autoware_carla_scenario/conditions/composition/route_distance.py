"""The separation of two entities in the scenario route's frame.

Along the route is route s, the metres along the route's reference line
where an entity projects onto it (as :class:`~..route_progress.RouteProgressCondition`
reads it); across it is how far the entity stands to the left of that line
where it projects.  Both follow the route through a turn, so a road user
crossing the road the route turns into is ahead of the ego on it and in its
way there, which the ego's own axes, still pointing down the road it is
leaving, do not say.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from ...kinematics import Vector3
from .distance_measure import RelativeDistanceType, half_extent_along

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = ["RoutePlace", "route_place", "route_separation"]


class RoutePlace:
    """Where an entity is in the route's frame: its route s, its offset to
    the left of the reference line there (negative to the right), and the
    route's forward and left directions there, in CARLA's frame."""

    __slots__ = ("forward", "left", "offset", "s")

    def __init__(
        self, s: float, offset: float, forward: Vector3, left: Vector3
    ) -> None:
        self.s = s
        self.offset = offset
        self.forward = forward
        self.left = left


def route_place(actor: "carla.Actor", near: Optional[float] = None) -> RoutePlace:
    """*actor*'s :class:`RoutePlace` on the scenario route.

    *near* is the route s it was last found at, so a route that passes the
    same place twice answers with the pass that is meant.

    Raises:
        ValueError: If the scenario has no route.
    """
    from ...route.active import scenario_route_frame  # noqa: PLC0415
    from ..route_progress import route_map_point  # noqa: PLC0415

    location = actor.get_location()
    x, y = route_map_point(location.x, location.y)
    frame = scenario_route_frame()
    s, _gap = frame.project(x, y, near)
    rx, ry, heading = frame.reference(s)
    # The map's frame is right-handed: left of the heading is a quarter turn
    # anticlockwise.  CARLA's is the map's with y flipped.
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    offset = (x - rx) * -sin_h + (y - ry) * cos_h
    return RoutePlace(
        s,
        offset,
        Vector3(cos_h, -sin_h, 0.0),
        Vector3(-sin_h, -cos_h, 0.0),
    )


def route_separation(
    source: "carla.Actor",
    target: "carla.Actor",
    source_place: RoutePlace,
    target_place: RoutePlace,
    *,
    distance_type: RelativeDistanceType,
    edge_to_edge: bool = False,
    signed: bool = False,
) -> float:
    """The distance from *source* to *target* along or across the route.

    ``LONGITUDINAL`` is the difference of their route s, ``LATERAL`` of their
    offsets from the reference line.  *signed* keeps which side of *source*
    the target is on: ahead of it along the route (or to the route's left of
    it) positive, behind it (or to the right) negative.  With *edge_to_edge*
    each box's reach along the route (or across it) where it stands comes
    off, clamped at zero while the two overlap along that axis, the gap
    keeping its side.

    Raises:
        ValueError: For a ``EUCLIDEAN`` distance, which has no route axis.
    """
    if distance_type is RelativeDistanceType.EUCLIDEAN:
        raise ValueError(
            "along the route a distance is measured along it or across it: "
            "choose LONGITUDINAL or LATERAL"
        )
    along = distance_type is RelativeDistanceType.LONGITUDINAL
    if along:
        delta = target_place.s - source_place.s
    else:
        delta = target_place.offset - source_place.offset
    side = -1.0 if signed and delta < 0.0 else 1.0
    distance = abs(delta)
    if not edge_to_edge:
        return side * distance
    reach = half_extent_along(
        source, source_place.forward if along else source_place.left
    ) + half_extent_along(target, target_place.forward if along else target_place.left)
    return side * max(0.0, distance - reach)
