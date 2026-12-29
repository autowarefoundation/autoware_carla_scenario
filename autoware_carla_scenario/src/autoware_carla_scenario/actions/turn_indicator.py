"""Turn indicator action: light a vehicle's turn indicators."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition, find_actor_in_list
from ..entity_role import EntityRole
from ..route.active import map_traffic_side
from ..utils.turn_indicator import (
    RequestedIndicator,
    TurnIndicatorState,
    is_vehicle,
    on_map,
    requested_indicator,
    set_turn_indicators,
    with_turn_indicators,
)
from ..control_domain import ControlDomain
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["TurnIndicatorAction"]


class TurnIndicatorAction(BaseAction):
    """Show *state* on a vehicle's turn indicators.

    Sets the blinker bits of the CARLA vehicle's light state and leaves its
    other lights as they are; the indicators stay so until something sets them
    again -- another of these actions, or, on an ego that commands its own
    indicators, its next turn-indicator command: a policy's
    (``ego.entity=carla_driver``), Autoware's (``ego.entity=autoware``,
    through its bridge) or a ROS 2 stack's ``TurnIndicatorsCommand``
    (``ego.entity=ros2``).
    What a camera sees, and what
    :class:`~autoware_carla_scenario.conditions.TurnIndicatorCondition` reads.

    It takes the vehicle's lighting domain (:class:`ControlDomain`), but only
    its blinker bits, both of them, whatever it shows: an action switching the
    beams or the siren lights in the same tick does not conflict with it,
    another indicator action does (#4441).

    Args:
        entity_name: ``role_name`` of the vehicle whose indicators to set.
        state: The indicators to show, e.g. ``LEFT``, or ``KERB`` read on
            the loaded map when the action runs
            (:func:`~autoware_carla_scenario.utils.turn_indicator.on_map`).
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _state: RequestedIndicator

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        state: Union[RequestedIndicator, TurnIndicatorState],
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "turn_indicator",
        once: bool = True,
        overrides: bool = False,
    ) -> None:
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            overrides=overrides,
        )
        self._entity_name = str(entity_name)
        # A name as text matched no member and turned the indicators off (#3292).
        self._state = requested_indicator(state)

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The vehicle's indicators: its lighting domain."""
        return [(str(self._entity_name), ControlDomain.LIGHTING)]

    def _control_bits(self, domain: ControlDomain) -> int:
        """Both blinker bits of the light state: it sets the one and clears
        the other, or sets or clears both."""
        return with_turn_indicators(0, TurnIndicatorState.HAZARD)

    def execute(self, world: "carla.World") -> None:
        """Set the named vehicle's turn indicators."""
        actor = find_actor_in_list(world.get_actors(), self._entity_name)
        if actor is None:
            if self._report_missing():
                logger.warning(
                    "TurnIndicatorAction: entity '%s' not found", self._entity_name
                )
            return
        if not is_vehicle(actor):
            if self._report_unfit():
                logger.warning(
                    "TurnIndicatorAction: entity '%s' is not a vehicle; it has no "
                    "turn indicators",
                    self._entity_name,
                )
            return
        shown = on_map(self._state, map_traffic_side)
        set_turn_indicators(actor, shown)
        logger.info(
            "TurnIndicatorAction: '%s' turn indicators %s",
            self._entity_name,
            shown.name,
        )
