"""Move an entity in the scene to another place at once."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition
from ..constants import EGO_ROLE_NAME
from ..coordinate.poses import Lanelet2Pose
from ..entity_role import EntityRole, canonical_role_name
from ..trajectory.model import RelativeLanePose
from ..coordinate.poses import CarlaWorldPose
from ..trajectory.relative_to import (
    RelativeObjectPose,
    check_relative_to,
    placed_against_itself,
    relative_to_entity,
)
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

    A place written against another entity (a card's ``relative_to``: a
    :class:`~..trajectory.relative_to.RelativeObjectPose` in its frame, or a
    :class:`~..trajectory.model.RelativeLanePose` along its lane) is resolved
    when the action fires, from where that entity is then -- or, brought in
    by a spawn or another teleport on that very frame, where it was put.
    Once moved, it is read where it was put by a place written against it
    later on the same frame.  While it is not in the
    scene (not spawned yet, gone, or parked under the map), or the place
    falls off the map, nothing is moved: said as a warning, as a place that
    cannot be resolved is.

    Args:
        entity_name: ``role_name`` of the entity moved.
        position: Where it is put: a Lanelet2 pose, or a place relative to
            another entity (its ``entity_ref``, which must be named and must
            not be the entity moved), facing along its lane turned by its
            ``yaw`` (a lane place) or the entity's heading turned by it.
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
            a finite number; a relative place against no entity, or against
            the entity moved
            (:func:`~..trajectory.relative_to.check_relative_to`).
    """

    _entity_name: str
    _position: Union[Lanelet2Pose, RelativeObjectPose, RelativeLanePose]
    _keep_speed: bool
    _lane_offset_m: Optional[float]

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        position: Union[Lanelet2Pose, RelativeObjectPose, RelativeLanePose],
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
        if isinstance(position, RelativeLanePose) and position.entity_ref is None:
            raise ValueError(f"{label}: a place relative to an entity needs one named")
        check_relative_to(label, role, position)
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

        from ..trajectory.resolve import road_height  # noqa: PLC0415
        from ._trajectory_run import _entity_actor  # noqa: PLC0415
        from .spawn import (  # noqa: PLC0415
            _LIFT_M,
            _put,
            note_brought_in,
            standing_prop,
        )

        try:
            x, y, hint, yaw = self._place(world)
        except (KeyError, ValueError) as exc:
            logger.warning("%s: no place to teleport to: %s", self.label, exc)
            return
        surface = road_height(world)(x, y, hint)
        z = float(surface) if surface is not None else hint
        actor = _entity_actor(self._entity_name)
        if actor is not None:
            found: "carla.Actor" = actor
            speed = 0.0
            if self._keep_speed:
                velocity = found.get_velocity()
                speed = math.hypot(float(velocity.x), float(velocity.y))
            put_z = _put(world, found, x, y, z, yaw, speed)
            # Read by a place written against it later on this frame (another
            # teleport's or a spawn's relative_to): the world shows where it
            # was put only from the next tick on.
            note_brought_in(
                world, self._entity_name, CarlaWorldPose(x, y, put_z, yaw=yaw)
            )
            logger.info(
                "%s: '%s' teleported to (%.1f, %.1f) at %.1f m/s",
                self.label,
                self._entity_name,
                x,
                y,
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
                carla.Location(x=x, y=y, z=z + _LIFT_M),
                carla.Rotation(yaw=yaw),
            )
        )
        note_brought_in(
            world, self._entity_name, CarlaWorldPose(x, y, z + _LIFT_M, yaw=yaw)
        )
        logger.info(
            "%s: prop '%s' teleported to (%.1f, %.1f)",
            self.label,
            self._entity_name,
            x,
            y,
        )

    def _place(self, world: "carla.World") -> tuple[float, float, float, float]:
        """CARLA ``(x, y, z, yaw_deg)`` of the place, *z* the height to read
        the road under it near: a Lanelet2 pose's own; a relative place
        resolved against where its entity is now.

        Raises:
            KeyError: For a lanelet the map does not have.
            ValueError: For a place that cannot be resolved -- among them one
                against an entity not in the scene.
        """
        from ..coordinate.transform import to_carla_world  # noqa: PLC0415

        position = self._position
        if isinstance(position, Lanelet2Pose):
            place = to_carla_world(position)
            return float(place.x), float(place.y), float(place.z), float(place.yaw)
        from ..trajectory.relative_to import resolve_relative_to  # noqa: PLC0415
        from .spawn import _BroughtInReferences  # noqa: PLC0415

        if placed_against_itself(self._entity_name, position):
            raise ValueError(
                f"its reference picked '{self._entity_name}' itself this tick"
            )
        # As a spawn reads it: an entity brought in on this very frame where
        # it was put, any other where it stands if it is in the scene.
        reference = _BroughtInReferences(world)
        x, y, z, yaw = resolve_relative_to(position, reference.pose)
        if z is None:
            z = reference.pose(relative_to_entity(position)).z
        return x, y, float(z), yaw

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
