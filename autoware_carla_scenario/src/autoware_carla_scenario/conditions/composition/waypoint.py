"""Waypoint condition for scenario evaluation."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Optional, Union

from ...coordinate.map_manager import run_carla_map
from ...entity_role import EntityRole
from ...enum_settings import enum_setting
from ..base import ScenarioResult, find_actor_by_role_name
from .base import CompositionCondition
from ...number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla


class WaypointCheckType(Enum):
    """Type of check to perform on ``waypoint.next(distance)`` results.

    Attributes:
        IS_EMPTY: True when ``waypoint.next(distance)`` returns an empty list,
            indicating the vehicle has no further waypoints ahead (e.g. near
            the end of a road or before a dead-end).
    """

    IS_EMPTY = auto()


class WaypointCondition(CompositionCondition):
    """Condition that evaluates ``waypoint.next(distance)`` for a given entity.

    Retrieves the CARLA waypoint closest to the entity's current location,
    calls ``waypoint.next(distance)``, and applies the specified check.

    Args:
        entity_name: The ``role_name`` attribute of the actor to evaluate.
        distance: Look-ahead distance (metres) passed to ``waypoint.next()``.
        check_type: The check to apply to the resulting waypoint list.
        label: Human-readable label for this condition.
    """

    # Declared for the static check (docs/typecheck.md).
    _distance: float
    _check_type: WaypointCheckType
    _carla_map: Optional[carla.Map]

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        distance: float,
        check_type: WaypointCheckType = WaypointCheckType.IS_EMPTY,
        *,
        label: str,
    ) -> None:
        # A name as text ("IS_EMPTY") matched no check (#3296).
        check_type = enum_setting("check_type", WaypointCheckType, check_type)
        if isinstance(distance, bool) or not is_finite(distance) or distance <= 0:
            raise ValueError("distance must be positive and finite")
        super().__init__(entity_name=entity_name, label=label)
        self._distance = distance
        self._check_type = check_type
        self._carla_map: Optional[carla.Map] = None

    def reset(self) -> None:
        """Forget the map held (:meth:`CompositionCondition.reset`): the next
        run's world is its own."""
        super().reset()
        self._carla_map = None

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "distance": self._distance,
                "check_type": self._check_type.name,
            }
        )
        return details

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result if the waypoint check is satisfied.

        Args:
            world: The CARLA world instance.
            elapsed: Elapsed time in seconds since the scenario started.

        Returns:
            :class:`ScenarioResult` with ``passed=True`` if the check is met,
            ``None`` otherwise.
        """
        assert self._entity_name is not None
        entity = find_actor_by_role_name(world, self._entity_name)
        if entity is None:
            return None

        if self._carla_map is None:
            # The run's: one fetched here would stay with the scenario.
            self._carla_map = run_carla_map(world)

        waypoint = self._carla_map.get_waypoint(entity.get_location())
        if waypoint is None:
            return None

        next_waypoints = waypoint.next(self._distance)

        if self._check_type == WaypointCheckType.IS_EMPTY:
            if not next_waypoints:
                return ScenarioResult(
                    passed=True,
                    message=(
                        f"Entity '{self._entity_name}' waypoint.next({self._distance})"
                        f" is empty at road={waypoint.road_id}"
                        f" lane={waypoint.lane_id} s={waypoint.s:.2f}"
                    ),
                    elapsed_seconds=elapsed,
                )

        return None
