"""Route poses placed by the gap between two boxes along the route (``gap=``).

A ``lane``, ``opposite`` or ``roadside`` route pose with a ``gap`` is not put
at route s ``base + ds``: ``base + ds`` is where the *reference*'s origin is
(``ref``, the ego by default; with no ``anchor`` the base is where the
reference is on the route now, so ``ds`` is usually 0), and the pose is put
so that the gap between the reference's bounding box and the box of the thing
placed there, measured along the route, is ``gap`` metres:

* ``gap >= 0``: ahead of the reference, from its front to the thing's rear;
* ``gap < 0``: behind it, from its rear to the thing's front.

A box reaches along the route from its actor's origin by its half extent
along its heading and by where its centre is off the origin
(``bounding_box.location``): :class:`Box` and :meth:`Box.reach`.  Nothing here
is guessed from a size range: the boxes are the actors' own, read when the
pose is placed (:func:`settle_gap`).  Where nothing is put at the pose (a
condition's place) the thing placed is a point (:data:`POINT_BOX`), or the
rectangle the condition looks at.

The reference's box is taken along the route (it drives, or stands, along
it); the placed thing's at its pose's heading: ``yaw`` relative to the route
(a ``lane`` or ``roadside`` pose), or to the opposite lane, which runs the
other way (an ``opposite`` pose).

This module imports nothing from CARLA or Lanelet2; :func:`settle_gap_in_run`
looks the actors up when it is called.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

from .model import RouteLanePose, RouteOppositePose, RouteRoadsidePose

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..coordinate.poses import CarlaWorldPose
    from ..entity_role import EntityRole

__all__ = [
    "GAP_KINDS",
    "POINT_BOX",
    "Box",
    "Reach",
    "actor_box",
    "entity_box",
    "gap_origin_shift",
    "has_gap",
    "placed_yaw",
    "settle_gap",
    "settle_gap_in_run",
]

#: The route vertex kinds that take a ``gap``: those placed at a route s.  A
#: ``crossing`` is placed along its own path, a ``crosswalk`` across the
#: route: neither has a place along the route to put a gap on.
GAP_KINDS: tuple[str, ...] = ("lane", "opposite", "roadside")

GapPose = Union[RouteLanePose, RouteOppositePose, RouteRoadsidePose]


@dataclass(frozen=True)
class Reach:
    """How far a box reaches along the route from its actor's origin (m):
    ``front`` ahead of it, ``rear`` behind it."""

    front: float
    rear: float


@dataclass(frozen=True)
class Box:
    """A bounding box as CARLA gives it, in its actor's own frame (x
    forward, y right): its half extents and where its centre is off the
    actor's origin."""

    extent_x: float
    extent_y: float
    centre_x: float = 0.0
    centre_y: float = 0.0

    def reach(self, yaw: float = 0.0) -> Reach:
        """:class:`Reach` of the box turned *yaw* radians (anticlockwise)
        from the route's direction."""
        c, s = math.cos(yaw), math.sin(yaw)
        half = abs(c) * self.extent_x + abs(s) * self.extent_y
        # The centre's offset along the route: x forward, y right (CARLA's
        # frame) turned anticlockwise by yaw.
        centre = c * self.centre_x + s * self.centre_y
        return Reach(front=centre + half, rear=half - centre)


#: A point: what is placed where nothing is put (a condition's place).
POINT_BOX = Box(0.0, 0.0)


def has_gap(position: Any) -> bool:
    """Whether *position* is a route pose with a ``gap`` still to settle."""
    if isinstance(position, (RouteLanePose, RouteOppositePose, RouteRoadsidePose)):
        return position.gap is not None
    return False


def placed_yaw(pose: GapPose) -> float:
    """The heading (rad) of the thing placed at *pose* from the route's
    direction: its ``yaw`` (``None``: along), turned half round on the
    opposite road."""
    yaw = 0.0 if pose.yaw is None else float(pose.yaw)
    if isinstance(pose, RouteOppositePose):
        return yaw + math.pi
    return yaw


def gap_origin_shift(gap: float, placed: Reach, ref: Reach) -> float:
    """Metres along the route from the reference's origin to the placed
    thing's, for a *gap* between their boxes (ahead for ``gap >= 0``,
    behind for ``gap < 0``)."""
    if gap >= 0.0:
        return ref.front + gap + placed.rear
    return gap - ref.rear - placed.front


def settle_gap(
    pose: GapPose, placed: Box, ref: Box, ref_from_base: float = 0.0
) -> GapPose:
    """*pose* with its ``gap`` turned into a ``ds``: the pose of the thing
    *placed* (its box) the gap from the reference's box *ref*, its ``gap``
    and ``ref`` dropped.

    *ref_from_base* is the reference's route s less the base's, where they
    differ: a pose without an anchor against another entity than the ego
    counts its ``ds`` from that entity, and the pose it becomes from the ego.
    """
    if pose.gap is None:
        return pose
    shift = gap_origin_shift(
        float(pose.gap), placed.reach(placed_yaw(pose)), ref.reach(0.0)
    )
    return dataclasses.replace(
        pose, ds=pose.ds + ref_from_base + shift, gap=None, ref=None
    )


# ---------------------------------------------------------------------------
# In a run: the actors' boxes
# ---------------------------------------------------------------------------


def actor_box(actor: "carla.Actor") -> Box:
    """*actor*'s :class:`Box`, read off its ``bounding_box``."""
    box = actor.bounding_box
    return Box(
        float(box.extent.x),
        float(box.extent.y),
        float(box.location.x),
        float(box.location.y),
    )


def entity_box(name: str, world: Optional["carla.World"] = None) -> Box:
    """The box of the entity whose role is *name*: its actor's (spawned
    hidden or in the scene); for one declared but not spawned yet, the box
    of the blueprint it will spawn as, read before the clock started; else,
    given *world*, the actor of that role in it (a prop).

    Raises:
        ValueError: When there is no such entity, or its box is not known.
    """
    from ..actions._trajectory_run import _entity_actor  # noqa: PLC0415
    from ..entity.registry import (  # noqa: PLC0415
        find_pedestrian_entity,
        find_vehicle_entity,
    )
    from ..entity.vehicle_entity import VehicleEntity  # noqa: PLC0415

    actor = _entity_actor(name)
    if actor is not None:
        return actor_box(actor)
    size: Optional[tuple[float, float]] = None
    centre: Optional[tuple[float, float]] = None
    vehicle = find_vehicle_entity(name)
    pedestrian = find_pedestrian_entity(name)
    if isinstance(vehicle, VehicleEntity):
        size, centre = vehicle.deferred_size, vehicle.deferred_centre
    elif pedestrian is not None:
        size, centre = pedestrian.deferred_size, pedestrian.deferred_centre
    if size is not None:
        length, width = size
        cx, cy = (0.0, 0.0) if centre is None else centre
        return Box(length / 2.0, width / 2.0, float(cx), float(cy))
    if world is not None:
        from ..conditions.base import find_actor_by_role_name  # noqa: PLC0415

        found = find_actor_by_role_name(world, name)
        if found is not None:
            return actor_box(found)
    raise ValueError(f"a gap is measured from '{name}''s box, and it has none here")


def settle_gap_in_run(
    position: Any,
    reference: Optional[
        Callable[[Optional[Union["EntityRole", str]]], "CarlaWorldPose"]
    ],
    placed: Box = POINT_BOX,
    world: Optional["carla.World"] = None,
) -> Any:
    """*position* with its ``gap`` settled (:func:`settle_gap`) against the
    boxes as they are in the run: *placed*, the box of what is put there
    (a point by default), and the reference's (:func:`entity_box`).  Any
    other position comes back as it is.

    *reference* is where entities are now (as
    :func:`~.resolve.resolve_position` takes it); read only for a pose
    without an anchor against another entity than the ego.

    Raises:
        ValueError: When the reference's box, or where it is, is not known
            (:class:`~..conditions.entity_existence.ReferenceAbsentError`
            when it is not in the scene).
    """
    if not has_gap(position):
        return position
    from ..constants import EGO_ROLE_NAME  # noqa: PLC0415

    pose: GapPose = position
    ego_name = str(EGO_ROLE_NAME)
    ref_name = ego_name if pose.ref is None else str(pose.ref)
    ref_box = entity_box(ref_name, world)
    ref_from_base = 0.0
    if pose.anchor is None and ref_name != ego_name:
        if reference is None:
            raise ValueError(
                f"a gap from '{ref_name}' without an anchor counts from where it "
                "is, and no reference pose was given to find it with"
            )
        from ..conditions.route_progress import (  # noqa: PLC0415
            route_s_of_carla_point,
        )

        other = reference(ref_name)
        ego = reference(ego_name)
        ref_from_base = (
            route_s_of_carla_point(other.x, other.y)[0]
            - route_s_of_carla_point(ego.x, ego.y)[0]
        )
    return settle_gap(pose, placed, ref_box, ref_from_base)
