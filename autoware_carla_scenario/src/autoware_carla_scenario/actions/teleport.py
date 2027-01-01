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
        lane_offset_m: Metres left of its lane's centre a vehicle keeps as it
            drives on from there (negative is right), through its backend's
            ``set_lane_offset``, as ssv2 keeps a road user at the lane offset
            it was teleported to.  ``None`` (default): the one it keeps
            already (none unless a route or a lane change set one).

    Raises:
        ValueError: For the ego, whose run is measured on the path it
            drives, or a blank *entity_name*; a *lane_offset_m* that is not
            a finite number.
    """

    _entity_name: str
    _position: Lanelet2Pose
    _keep_speed: bool
    _lane_offset_m: Optional[float]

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
        lane_offset_m: Optional[float] = None,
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
        if lane_offset_m is not None and (
            isinstance(lane_offset_m, bool)
            or not isinstance(lane_offset_m, (int, float))
            or not math.isfinite(lane_offset_m)
        ):
            raise ValueError(
                f"{label}: lane_offset_m must be a finite number, not {lane_offset_m!r}"
            )
        self._lane_offset_m = None if lane_offset_m is None else float(lane_offset_m)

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
        from .spawn import _LIFT_M, _put, standing_prop  # noqa: PLC0415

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
            self._keep_lane_offset(world)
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
                carla.Location(x=place.x, y=place.y, z=z + _LIFT_M),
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

    def _keep_lane_offset(self, world: "carla.World") -> None:
        """Give the vehicle moved the lane offset it keeps from here
        (*lane_offset_m*), when one is asked for."""
        if self._lane_offset_m is None:
            return
        from ..entity.registry import find_vehicle_entity  # noqa: PLC0415

        entity = find_vehicle_entity(self._entity_name)
        keep = getattr(entity, "set_lane_offset", None)
        if callable(keep):
            keep(world, self._lane_offset_m)
        else:
            logger.warning(
                "%s: '%s' has no lane offset to keep; lane_offset_m is not "
                "carried out",
                self.label,
                self._entity_name,
            )
