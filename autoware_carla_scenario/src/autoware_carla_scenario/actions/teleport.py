"""Move an entity in the scene to another place at once."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition
from ..constants import EGO_ROLE_NAME
from ..coordinate.poses import Lanelet2Pose
from ..entity_role import EntityRole, canonical_role_name
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["TeleportAction"]

#: How far above the road surface a prop is stood, as a spawned one is.
_PROP_LIFT_M = 0.05


class TeleportAction(BaseAction):
    """Put an entity in the scene somewhere else, at once (not the ego).

    The entity -- a vehicle, a pedestrian or a prop entity -- is moved to
    *position*, on the road surface under it, facing along its lane turned by
    the position's ``heading``.  A road user keeps the speed it had, along
    its new heading, and whatever drives it drives it on from there.  This is
    OpenSCENARIO's TeleportAction during a run; the place an entity starts at
    is its spawn's.  Instantaneous.

    Args:
        entity_name: ``role_name`` of the entity moved.
        position: Where it is put, as a Lanelet2 pose.
        condition: When it is moved; ``None`` at once.
        timing: Tick phase.
        label: Human-readable identifier.
        once: Whether it fires at most once (the default).
        keep_speed: Whether a road user keeps its speed (the default), or is
            put down standing.

    Raises:
        ValueError: For the ego, whose run is measured on the path it
            drives, or a blank *entity_name*.
    """

    _entity_name: str
    _position: Lanelet2Pose
    _keep_speed: bool

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        position: Lanelet2Pose,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "teleport",
        once: bool = True,
        keep_speed: bool = True,
    ) -> None:
        role = str(entity_name)
        if role.strip() == "":
            raise ValueError(f"{label}: no entity to teleport")
        if canonical_role_name(role) == str(EGO_ROLE_NAME):
            raise ValueError(f"{label}: the ego cannot be teleported")
        super().__init__(label=label, condition=condition, timing=timing, once=once)
        self._entity_name = role
        self._position = position
        self._keep_speed = bool(keep_speed)

    @property
    def entity_name(self) -> str:
        """``role_name`` of the entity moved."""
        return self._entity_name

    def execute(self, world: "carla.World") -> None:
        """Move the entity to its place."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        from ..coordinate.transform import to_carla_world  # noqa: PLC0415
        from ..trajectory.resolve import road_height  # noqa: PLC0415
        from ._trajectory_run import _entity_actor  # noqa: PLC0415
        from .spawn import _put, standing_prop  # noqa: PLC0415

        try:
            place = to_carla_world(self._position)
        except (KeyError, ValueError) as exc:
            logger.warning("%s: no place to teleport to: %s", self.label, exc)
            return
        surface = road_height(world)(place.x, place.y, place.z)
        z = float(surface) if surface is not None else float(place.z)
        actor = _entity_actor(self._entity_name)
        if actor is not None:
            found: "carla.Actor" = actor
            speed = 0.0
            if self._keep_speed:
                velocity = found.get_velocity()
                speed = math.hypot(float(velocity.x), float(velocity.y))
            _put(world, found, place.x, place.y, z, place.yaw, speed)
            logger.info(
                "%s: '%s' teleported to (%.1f, %.1f) at %.1f m/s",
                self.label,
                self._entity_name,
                place.x,
                place.y,
                speed,
            )
            return
        prop = standing_prop(self._entity_name)
        if prop is None:
            if self._report_missing():
                logger.warning(
                    "%s: '%s' is not in the world", self.label, self._entity_name
                )
            return
        standing: "carla.Actor" = prop
        standing.set_transform(
            carla.Transform(
                carla.Location(x=place.x, y=place.y, z=z + _PROP_LIFT_M),
                carla.Rotation(yaw=place.yaw),
            )
        )
        logger.info(
            "%s: prop '%s' teleported to (%.1f, %.1f)",
            self.label,
            self._entity_name,
            place.x,
            place.y,
        )
