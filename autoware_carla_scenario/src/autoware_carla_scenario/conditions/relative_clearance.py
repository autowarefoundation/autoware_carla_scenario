"""Pass condition that holds while no other entity is close ahead of or behind
an entity along the road."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

from ..coordinate.lane_distance import lane_offset
from ..coordinate.poses import CarlaWorldPose
from ..entity_role import EntityRole
from ..number_settings import is_finite
from .base import BaseCondition, ScenarioResult
from .entity_existence import find_present_actor_by_role_name

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["RelativeClearanceCondition"]


class RelativeClearanceCondition(BaseCondition):
    """Pass while none of *targets* is within *forward* m ahead of the entity
    or *backward* m behind it, along the road.

    How far ahead or behind is :func:`~..coordinate.lane_distance.lane_offset`:
    along the roads that join the two, by the shortest chain of them, signed
    the way the entity faces, whichever lane of those roads each is in.  A
    target that no chain of roads reaches (further than a measurement reaches,
    on a road not joined to the entity's) is clear, and so is one not in the
    scene (not spawned yet, parked under the map, taken out).  This is
    OpenSCENARIO's ``RelativeClearanceCondition`` over all lanes.

    Args:
        entity_name: ``role_name`` of the entity the clearance is around.
        targets: ``role_name`` of each entity that must keep clear.
        forward: How far ahead of the entity must be clear, in metres;
            ``None``: all the way.
        backward: How far behind it must be clear; ``None``: all the way.
        free_space: Measure between the bounding boxes, along the road,
            rather than between the actors' origins: each box's extent along
            the way the entity faces comes off.
        label: Human-readable identifier for this condition.

    The entity itself among *targets* is passed over, as OpenSCENARIO leaves
    the triggering entities out: with nothing else, it always holds.

    Raises:
        ValueError: If *targets* is empty, or a distance is negative or not
            finite.
    """

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        targets: Sequence[Union[EntityRole, str]],
        forward: Optional[float] = None,
        backward: Optional[float] = None,
        free_space: bool = False,
        *,
        label: str,
    ) -> None:
        super().__init__(label=label)
        if isinstance(targets, str):
            targets = [part for part in targets.replace(",", " ").split()]
        names = tuple(str(t) for t in targets)
        if not names:
            raise ValueError("targets must name at least one entity")
        names = tuple(name for name in names if name != str(entity_name))
        for name, value in (("forward", forward), ("backward", backward)):
            if value is not None and (not is_finite(value) or value < 0):
                raise ValueError(f"{name} must be non-negative and finite, or None")
        self._entity_name = str(entity_name)
        self._targets = names
        self._forward = forward
        self._backward = backward
        self._free_space = bool(free_space)
        self._said_blocker: Optional[str] = None

    def reset(self) -> None:
        super().reset()
        self._said_blocker = None

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "entity": self._entity_name,
                "targets": list(self._targets),
                "forward_m": self._forward,
                "backward_m": self._backward,
                "free_space": self._free_space,
            }
        )
        return details

    def _offset(self, source: "carla.Actor", target: "carla.Actor") -> Optional[float]:
        src = source.get_location()
        tgt = target.get_location()
        yaw = float(source.get_transform().rotation.yaw)
        offset = lane_offset(
            CarlaWorldPose(x=src.x, y=src.y, z=src.z, yaw=yaw),
            CarlaWorldPose(x=tgt.x, y=tgt.y, z=tgt.z, yaw=0.0),
        )
        if offset is None or not self._free_space:
            return offset
        reach = _half_along(source, yaw) + _half_along(target, yaw)
        return math.copysign(max(0.0, abs(offset) - reach), offset)

    def _within(self, offset: float) -> bool:
        if offset >= 0:
            return self._forward is None or offset <= self._forward
        return self._backward is None or -offset <= self._backward

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result while every target keeps clear.

        Args:
            world: The CARLA world instance.
            elapsed: Simulated seconds since the run began.

        Returns:
            ScenarioResult with passed=True while no target is in the range,
            ``None`` while one is (said once each time it changes) or while
            the entity is not in the scene.
        """
        source = find_present_actor_by_role_name(world, self._entity_name)
        if source is None:
            return None
        for name in self._targets:
            target = find_present_actor_by_role_name(world, name)
            if target is None:
                continue
            offset = self._offset(source, target)
            if offset is not None and self._within(offset):
                if self._said_blocker != name:
                    self._said_blocker = name
                    logger.info(
                        "%s: %s is %.1f m %s %s at %.2fs",
                        self.label,
                        name,
                        abs(offset),
                        "ahead of" if offset >= 0 else "behind",
                        self._entity_name,
                        elapsed,
                    )
                return None
        self._said_blocker = None
        return ScenarioResult(
            passed=True,
            message=(
                f"Nothing of {', '.join(self._targets)} is within"
                f" {_range(self._forward)} ahead of or {_range(self._backward)}"
                f" behind {self._entity_name} at {elapsed:.2f}s"
            ),
            elapsed_seconds=elapsed,
        )


def _half_along(actor: "carla.Actor", yaw: float) -> float:
    """How far *actor*'s box reaches from its middle along heading *yaw*
    (degrees): its half length, for one going the same way or back; its half
    width, for one square across."""
    extent = getattr(getattr(actor, "bounding_box", None), "extent", None)
    half_length = float(getattr(extent, "x", 0.0))
    half_width = float(getattr(extent, "y", 0.0))
    if not (is_finite(half_length) and is_finite(half_width)):
        return 0.0
    turn = math.radians(float(actor.get_transform().rotation.yaw) - yaw)
    return abs(half_length * math.cos(turn)) + abs(half_width * math.sin(turn))


def _range(value: Optional[float]) -> str:
    return "any distance" if value is None else f"{value:g} m"
