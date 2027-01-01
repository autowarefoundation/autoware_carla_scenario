"""A place written against where another entity is when an action runs.

A ``spawn`` or ``teleport`` card's ``relative_to`` (#4525): the place is
resolved on the tick the action fires, from where its reference entity is
then -- not from where that entity spawned.  Two forms, OpenSCENARIO's:

* in the entity's frame, :class:`RelativeObjectPose` (``RelativeObjectPosition``:
  ``dx`` metres ahead of it, ``dy`` to its left, turned ``yaw`` from its
  heading);
* along its lane, the trajectory's
  :class:`~.model.RelativeLanePose` (``RelativeLanePosition``: ``ds`` metres
  on along its lane, ``d_lane`` lanes across, ``offset`` from that lane's
  centre), resolved with the same lanelet arithmetic a relative trajectory
  vertex is (:mod:`.relative_lane`).

:func:`resolve_relative_to` places either in CARLA world coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Tuple, Union

from ..entity_role import EntityRole, canonical_role_name, resolve_selected
from .model import RelativeLanePose, _finite, _finite_or_none, _role_name

if TYPE_CHECKING:
    # Annotations only: the editor builds a place without CARLA's client.
    from ..coordinate.poses import CarlaWorldPose

__all__ = [
    "RelativeObjectPose",
    "RelativeTo",
    "check_relative_to",
    "in_frame_of",
    "placed_against_itself",
    "relative_to_entity",
    "resolve_relative_to",
]


@dataclass(frozen=True)
class RelativeObjectPose:
    """A pose in an entity's own frame, where it is when the action runs.

    OpenSCENARIO's ``RelativeObjectPosition`` (``entityRef``, ``dx``, ``dy``,
    an orientation relative to the entity's): *dx* metres ahead of the
    reference entity's origin along its heading, *dy* to its left, facing
    its heading turned *yaw* counter-clockwise.

    Args:
        dx: Metres ahead of the reference entity (negative: behind).
        dy: Metres to its left (negative: to its right).
        yaw: Radians turned from its heading, counter-clockwise (left)
            positive -- the sense of
            :attr:`~autoware_carla_scenario.coordinate.poses.Lanelet2Pose.heading`;
            ``None`` faces its heading.
        entity_ref: ``role_name`` of the reference entity.

    Raises:
        ValueError: For a *dx*, *dy* or *yaw* that is not a finite number,
            or no *entity_ref*.
    """

    dx: float = 0.0
    dy: float = 0.0
    yaw: Optional[float] = None
    #: The reference entity's ``role_name``; an :class:`EntityRole` is stored
    #: as its string.
    entity_ref: str = ""

    def __init__(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        yaw: Optional[float] = None,
        entity_ref: Union[EntityRole, str, None] = None,
    ) -> None:
        role = _role_name(entity_ref)
        if role is None:
            raise ValueError("RelativeObjectPose.entity_ref must name an entity")
        object.__setattr__(self, "dx", _finite("RelativeObjectPose", "dx", dx))
        object.__setattr__(self, "dy", _finite("RelativeObjectPose", "dy", dy))
        object.__setattr__(
            self, "yaw", _finite_or_none("RelativeObjectPose", "yaw", yaw)
        )
        object.__setattr__(self, "entity_ref", role)


#: A ``relative_to`` place: in the reference entity's frame, or along its lane.
RelativeTo = Union[RelativeObjectPose, RelativeLanePose]


def relative_to_entity(position: object) -> Optional[str]:
    """The ``role_name`` *position* is written against, when it is a
    ``relative_to`` place naming one (a :class:`RelativeObjectPose`, or a
    :class:`~.model.RelativeLanePose` with an ``entity_ref``); ``None`` for
    any other position."""
    if isinstance(position, RelativeObjectPose):
        return position.entity_ref
    if isinstance(position, RelativeLanePose):
        return position.entity_ref
    return None


def check_relative_to(label: str, role: str, position: object) -> None:
    """Refuse a place relative to *role* itself, the entity the action
    places (a spawn's or a teleport's): where it is is what is being
    decided.

    Raises:
        ValueError: For a relative place (:func:`relative_to_entity`)
            against *role*, under any of its names.
    """
    against = relative_to_entity(position)
    if against is None or not role:
        return
    if canonical_role_name(against) == canonical_role_name(role):
        raise ValueError(f"{label}: '{role}' cannot be placed relative to itself")


def placed_against_itself(role: str, position: object) -> bool:
    """Whether *position* is written, as the action fires, against *role*
    itself: :func:`check_relative_to` at run time, for a selector
    (``selector:<id>``) that picked the entity placed this tick -- which the
    names compared when the action was built cannot say."""
    against = relative_to_entity(position)
    if against is None or not role:
        return False
    picked = resolve_selected(str(against))
    return canonical_role_name(picked) == canonical_role_name(role)


def in_frame_of(
    pose: RelativeObjectPose, reference: CarlaWorldPose
) -> Tuple[float, float, float, float]:
    """``(x, y, z, yaw_deg)`` in CARLA world coordinates of *pose* placed in
    the frame of an entity standing at *reference*; ``z`` is the
    reference's own height (a caller puts the place on the road under it).

    CARLA's frame is left-handed (y South, yaw clockwise from East seen from
    above), so the entity's left is its heading turned -90 degrees, and a
    counter-clockwise *yaw* is taken off CARLA's yaw.
    """
    heading = math.radians(float(reference.yaw))
    cos, sin = math.cos(heading), math.sin(heading)
    x = float(reference.x) + pose.dx * cos + pose.dy * sin
    y = float(reference.y) + pose.dx * sin - pose.dy * cos
    yaw = float(reference.yaw)
    if pose.yaw is not None:
        yaw -= math.degrees(pose.yaw)
    return x, y, float(reference.z), yaw


def resolve_relative_to(
    position: RelativeTo,
    reference: Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose],
) -> Tuple[float, float, Optional[float], float]:
    """``(x, y, z, yaw_deg)`` in CARLA world coordinates of a ``relative_to``
    place, against where its reference entity is now (*reference*: where an
    entity is, by its ``role_name``).

    A :class:`~.model.RelativeLanePose` is placed with the lanelet helpers a
    relative trajectory vertex is, facing along its target lane turned by its
    ``yaw`` (:func:`~.resolve.resolve_along_lane`); a
    :class:`RelativeObjectPose` in the entity's frame (:func:`in_frame_of`).

    Raises:
        ValueError: When the reference entity is not in the scene
            (:class:`~..conditions.entity_existence.ReferenceAbsentError`,
            from *reference*), stands on no lanelet, or the lane place falls
            off the map (no lane that many lanes across, the lane ends
            before ``ds``).
    """
    if isinstance(position, RelativeObjectPose):
        return in_frame_of(position, reference(position.entity_ref))
    from .resolve import resolve_along_lane  # noqa: PLC0415 -- needs the map

    x, y, z, yaw = resolve_along_lane(position, reference)
    # Along the lane it lands on: resolve_along_lane always states a yaw.
    return x, y, z, 0.0 if yaw is None else float(yaw)
