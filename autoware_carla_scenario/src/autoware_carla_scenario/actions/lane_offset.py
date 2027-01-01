"""Keep a vehicle off its lane's centre from now on."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition
from ..entity_role import EntityRole
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["LaneOffsetAction"]


class LaneOffsetAction(BaseAction):
    """Have a vehicle keep *offset_m* metres left of its lane's centre from
    now on (negative is right), whatever it drives: OpenSCENARIO's
    LaneOffsetAction, at once.

    Through its traffic backend's ``set_lane_offset`` (the TrafficManager's
    ``vehicle_lane_offset``): a later routing's ``lane_offset_m``, a lane
    change's ``target_lane_offset_m`` or a teleport's ``lane_offset_m`` moves
    it on.  A vehicle not found, or with no lane offset to keep, is warned of
    once; a backend that cannot keep one says so itself.  An ego driven by a
    policy or its own stack keeps its own place in the lane.
    Instantaneous.

    Args:
        entity_name: ``role_name`` of the vehicle.
        offset_m: Metres left of its lane's centre; negative is right.
        condition: When; ``None`` at once.
        timing: Tick phase.
        label: Human-readable identifier.
        once: Whether it fires at most once (the default).

    Raises:
        ValueError: A blank *entity_name*, or an *offset_m* that is not a
            finite number.
    """

    _entity_name: str
    _offset_m: float

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        offset_m: float = 0.0,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "lane_offset",
        once: bool = True,
    ) -> None:
        role = str(entity_name)
        if role.strip() == "":
            raise ValueError(f"{label}: no vehicle to keep off its lane's centre")
        if (
            isinstance(offset_m, bool)
            or not isinstance(offset_m, (int, float))
            or not math.isfinite(offset_m)
        ):
            raise ValueError(
                f"{label}: offset_m must be a finite number, not {offset_m!r}"
            )
        super().__init__(label=label, condition=condition, timing=timing, once=once)
        self._entity_name = role
        self._offset_m = float(offset_m)

    @property
    def entity_name(self) -> str:
        """``role_name`` of the vehicle."""
        return self._entity_name

    def execute(self, world: "carla.World") -> None:
        """Give the vehicle's backend the lane offset to keep."""
        from ..entity.registry import find_vehicle_entity  # noqa: PLC0415

        entity = find_vehicle_entity(self._entity_name)
        keep = getattr(entity, "set_lane_offset", None)
        if not callable(keep):
            if self._report_missing():
                logger.warning(
                    "%s: '%s' %s",
                    self.label,
                    self._entity_name,
                    "is not found"
                    if entity is None
                    else "has no lane offset to keep; left as it is",
                )
            return
        keep(world, self._offset_m)
