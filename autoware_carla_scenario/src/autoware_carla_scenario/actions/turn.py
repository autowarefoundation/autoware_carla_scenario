"""Turn action: have a vehicle take a left, right or straight path through
the next junction, or turn round in it (a U-turn, #3608)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Union

from ..conditions.base import BaseCondition
from ..entity.registry import fail_if_pedestrian, find_vehicle_entity
from ..traffic import TurnDirection
from ..traffic.base import entity_actor_gone
from ..entity_role import EntityRole
from ..enum_settings import enum_setting
from ..control_domain import ControlDomain
from .base import BaseAction, TickTiming
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)


#: How fast (m/s) a vehicle turns round in a junction, unless told otherwise.
DEFAULT_U_TURN_SPEED_MS = 3.0

#: How far (m) it goes on along the lane it turned round onto, unless told
#: otherwise (the U-Turn card's default,
#: :data:`~.u_turn.DEFAULT_DISTANCE_AFTER_M`).
DEFAULT_U_TURN_DISTANCE_AFTER_M = 10.0


def _asks_u_turn(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Whether a :class:`TurnAction` made with *args* and *kwargs* asks for a
    U-turn: a *direction* of :attr:`TurnDirection.U_TURN`, or its name."""
    direction = kwargs["direction"] if "direction" in kwargs else None
    if direction is None and len(args) > 1:
        direction = args[1]
    if isinstance(direction, TurnDirection):
        return direction is TurnDirection.U_TURN
    return isinstance(direction, str) and direction.strip().upper() == "U_TURN"


def check_turn_distances(
    search_distance: float, waypoint_step: float, post_junction_distance: float
) -> None:
    """Refuse a *search_distance*, *waypoint_step* or
    *post_junction_distance* that is a boolean, not positive or not finite.

    Raises:
        ValueError: Naming the one refused.
    """
    # #2077: a step of 0 (or less) failed mid-run in the waypoint walk,
    # and a NaN search distance silently set no turn.  A boolean would
    # read as 0 or 1 m (#2273).
    if (
        isinstance(search_distance, bool)
        or not is_finite(search_distance)
        or search_distance <= 0.0
    ):
        raise ValueError(
            f"search_distance must be finite and positive, not {shown(search_distance)}"
        )
    if (
        isinstance(waypoint_step, bool)
        or not is_finite(waypoint_step)
        or waypoint_step <= 0.0
    ):
        raise ValueError(
            f"waypoint_step must be finite and positive, not {shown(waypoint_step)}"
        )
    if (
        isinstance(post_junction_distance, bool)
        or not is_finite(post_junction_distance)
        or post_junction_distance <= 0.0
    ):
        raise ValueError(
            "post_junction_distance must be finite and positive, "
            f"not {shown(post_junction_distance)}"
        )


class TurnAction(BaseAction):
    """Have a vehicle take a left, right or straight path through the next
    junction, or turn round in it.

    When the associated condition is satisfied, this action locates the
    vehicle by its ``role_name`` and hands the turn to it
    (:meth:`~autoware_carla_scenario.traffic.driven.BackendDriven.turn_at_junction`),
    which carries it to the run's traffic backend.  The TrafficManager backend,
    for one, walks forward along CARLA waypoints (which reflect the underlying
    OpenDRIVE road network) to the next junction, picks the path through it
    whose heading change best matches *direction* (approximately -90 degrees
    for left, +90 for right and 0 for straight on, in CARLA's yaw convention)
    and sets it as the vehicle's path.

    A vehicle not in the world, or whose actor was destroyed (a traffic
    backend removed it), is not turned: the action warns once and ends
    (#4405).

    **U-turn.**  With :attr:`TurnDirection.U_TURN` no backend is asked:
    ``TurnAction(...)`` makes a
    :class:`~.junction_u_turn.JunctionUTurnAction` (a subclass of this one),
    which lays the path itself when it fires and places the vehicle along
    it at *speed* -- through a U-turn lanelet the map has at the junction
    ahead, else along a turn of bounded curvature from the end of the
    approach lane -- and then along the lane it turned round onto for
    *distance_after* metres.  Only a U-turn reads *speed*, *radius* and
    *distance_after*; the ego is refused (#3608).

    The default *label* is ``"turn"`` (#2191): ``"turn_signal"``, its old
    default, read as :class:`~.turn_indicator.TurnIndicatorAction`'s.

    Args:
        entity_name: ``role_name`` of the vehicle actor to control.
        direction: :class:`TurnDirection` — ``LEFT``, ``RIGHT``, ``STRAIGHT``
            or ``U_TURN``.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).
        search_distance: Maximum distance (m) to look ahead for a junction.
        waypoint_step: Sampling distance (m) between waypoints.
        post_junction_distance: How far (m) past the junction exit to extend
            the route for a stable heading measurement.
        speed: A U-turn's speed (m/s), > 0.
        radius: A U-turn's radius (m) where the map has no U-turn lanelet:
            the tightest the vehicle turns at, at least
            :data:`~.u_turn.MIN_RADIUS_M`; ``None`` (default) the largest
            that fits.
        distance_after: How far (m) a U-turn goes on along the lane it
            turned round onto, >= 0.

    Raises:
        ValueError: *search_distance*, *waypoint_step* or
            *post_junction_distance* is a boolean, not positive or not
            finite.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: Union[EntityRole, str]
    _direction: TurnDirection
    _search_distance: float
    _waypoint_step: float
    _post_junction_distance: float

    def __new__(cls, *args: Any, **kwargs: Any) -> "TurnAction":
        """A :class:`~.junction_u_turn.JunctionUTurnAction` for a U-turn
        (which no traffic backend drives), else a :class:`TurnAction`."""
        if cls is TurnAction and _asks_u_turn(args, kwargs):
            from .junction_u_turn import JunctionUTurnAction  # noqa: PLC0415

            return super().__new__(JunctionUTurnAction)
        return super().__new__(cls)

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        direction: TurnDirection,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "turn",
        once: bool = True,
        overrides: bool = False,
        search_distance: float = 200.0,
        waypoint_step: float = 2.0,
        post_junction_distance: float = 20.0,
        speed: float = DEFAULT_U_TURN_SPEED_MS,
        radius: Optional[float] = None,
        distance_after: float = DEFAULT_U_TURN_DISTANCE_AFTER_M,
    ) -> None:
        check_turn_distances(search_distance, waypoint_step, post_junction_distance)
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            overrides=overrides,
        )
        self._entity_name = str(entity_name)
        self._direction = enum_setting("direction", TurnDirection, direction)
        self._search_distance = search_distance
        self._waypoint_step = waypoint_step
        self._post_junction_distance = post_junction_distance

    # ------------------------------------------------------------------
    # BaseAction interface
    # ------------------------------------------------------------------

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The way the vehicle turns: its lateral domain."""
        return [(str(self._entity_name), ControlDomain.LATERAL)]

    def execute(self, world: "carla.World") -> None:
        """Ask the named entity to turn at the next junction."""
        entity = find_vehicle_entity(self._entity_name)
        gone = entity is not None and entity_actor_gone(entity)
        if gone:
            # Its actor was destroyed (a traffic backend removed it): no
            # vehicle to command, as when there is no entity at all, rather
            # than read a destroyed actor (#4405).
            entity = None
        if entity is None:
            if not gone:
                fail_if_pedestrian(str(self._entity_name), "turn_at_junction")
            if self._report_missing():
                logger.warning(
                    "TurnAction: entity '%s' %s",
                    str(self._entity_name),
                    "is gone" if gone else "not found",
                )
            return

        entity.turn_at_junction(
            world,
            self._direction,
            search_distance=self._search_distance,
            waypoint_step=self._waypoint_step,
            post_junction_distance=self._post_junction_distance,
        )
