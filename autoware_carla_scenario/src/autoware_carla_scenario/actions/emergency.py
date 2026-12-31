"""Emergency action: put an emergency vehicle on a call, or take it off one."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition
from ..control_domain import ControlDomain
from ..entity.registry import fail_if_pedestrian, find_vehicle_entity
from ..entity_role import EntityRole
from ..enum_settings import bool_setting
from ..traffic.base import entity_actor_gone
from ..utils.vehicles import with_siren_lights
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["EmergencyAction"]


class EmergencyAction(BaseAction):
    """Put an emergency vehicle on a call (*active*, the default) or off duty.

    Calls :meth:`~autoware_carla_scenario.entity.EmergencyVehicleEntity.set_emergency`
    on the :class:`~autoware_carla_scenario.entity.EmergencyVehicleEntity`
    named: on a call its siren lights (CARLA's ``VehicleLightState.Special1``)
    are on and the run's traffic backend drives it as one -- through red
    lights and stop signs, and, under SUMO, with SUMO's vehicles making way;
    off duty it is lit and driven as any other vehicle.  It stays so until set
    again.  A vehicle that is not an emergency vehicle is left as it is, with
    a warning; a vehicle not found is too, but a pedestrian raises, as for
    the other vehicle actions.

    It takes the vehicle's lighting domain (:class:`ControlDomain`), but only
    its siren bit: an action switching the beams or the indicators in the
    same tick does not conflict with it, another emergency action does
    (#4441).

    Args:
        entity_name: ``role_name`` of the emergency vehicle.
        active: ``True`` to put it on a call, ``False`` to take it off one.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _active: bool

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        active: bool = True,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "emergency",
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
        # "false" would read as true (#3292).
        self._active = bool_setting("active", active)

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The vehicle's siren lights: its lighting domain."""
        return [(str(self._entity_name), ControlDomain.LIGHTING)]

    def _control_bits(self, domain: ControlDomain) -> int:
        """The siren bit of the light state (``Special1``), all it writes."""
        return with_siren_lights(0, True)

    def execute(self, world: "carla.World") -> None:
        """Put the named emergency vehicle on a call, or take it off one."""
        entity = find_vehicle_entity(self._entity_name)
        gone = entity is not None and entity_actor_gone(entity)
        if gone:
            # Its actor was destroyed (a traffic backend removed it): no
            # vehicle to command, as when there is no entity at all, rather
            # than read a destroyed actor's lights (#4498).
            entity = None
        if entity is None:
            if not gone:
                # A pedestrian is not a vehicle that is missing (#2273).
                fail_if_pedestrian(self._entity_name, "set_emergency")
            if self._report_missing():
                logger.warning(
                    "EmergencyAction: entity '%s' %s",
                    self._entity_name,
                    "is gone" if gone else "not found",
                )
            return
        # Logged only when it took: a vehicle that is not an emergency vehicle
        # stays as it was, as set_emergency has warned (#2191).
        if not entity.set_emergency(self._active):
            return
        logger.info(
            "EmergencyAction: '%s' %s",
            self._entity_name,
            "on a call" if self._active else "off duty",
        )
