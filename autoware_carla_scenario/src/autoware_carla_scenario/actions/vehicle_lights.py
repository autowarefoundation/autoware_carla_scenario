"""Vehicle lights action: switch a vehicle's beams, position and fog lights."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition, find_actor_in_list
from ..control_domain import ControlDomain
from ..entity_role import EntityRole
from ..utils.turn_indicator import is_vehicle
from ..utils.vehicles import LIGHT_SETTINGS, set_vehicle_lights, vehicle_light_bits
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["VehicleLightsAction"]


class VehicleLightsAction(BaseAction):
    """Switch a vehicle's low beams, high beams, position lights and fog
    lights on or off -- the ego's too.

    Each light is ``unchanged`` (the default: left as it is), ``on`` or
    ``off``.  Sets those bits of the CARLA vehicle's light state and leaves
    the others -- the turn indicators, the brake lights, the siren lights --
    as they are, as :class:`~.turn_indicator.TurnIndicatorAction` leaves the beams: an
    indicator turned on later does not put the beams out.  The lights stay so
    until set again; nothing the framework runs rewrites them, an ego that
    commands its own indicators (Autoware, ROS 2, a driver policy) included,
    nor the TrafficManager, which lights the vehicles it drives but stops
    lighting this one as the action fires
    (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.take_lights`).
    What a camera sees: CARLA renders a light only where the blueprint has it.
    CARLA has one fog light bit, for the front and the rear fog lights
    together.

    It takes the vehicle's lighting domain (:class:`ControlDomain`), as the
    turn indicators do, but only the bits of the lights it switches: one
    switching the indicators, or other lights, in the same tick does not
    conflict with it, one switching any of the same lights does (#4441).

    Args:
        entity_name: ``role_name`` of the vehicle.
        low_beam: The low (dipped) beams: ``unchanged``, ``on`` or ``off``.
        high_beam: The high (main) beams.
        position: The position (side) lights.
        fog: The fog lights, front and rear.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).

    Raises:
        ValueError: A light is none of ``unchanged``, ``on`` and ``off``;
            the message names it.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _low_beam: str
    _high_beam: str
    _position: str
    _fog: str

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        low_beam: str = "unchanged",
        high_beam: str = "unchanged",
        position: str = "unchanged",
        fog: str = "unchanged",
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "vehicle_lights",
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
        self._low_beam = low_beam
        self._high_beam = high_beam
        self._position = position
        self._fog = fog
        for name, setting in self._lights():
            if setting not in LIGHT_SETTINGS:
                raise ValueError(
                    f"VehicleLightsAction: {name} must be one of "
                    f"{list(LIGHT_SETTINGS)}, got {setting!r}"
                )

    def _lights(self) -> list[tuple[str, str]]:
        """Each light, by name, with how the action sets it."""
        return [
            ("low_beam", self._low_beam),
            ("high_beam", self._high_beam),
            ("position", self._position),
            ("fog", self._fog),
        ]

    @property
    def settings(self) -> dict[str, str]:
        """Each light the action switches, by name, and how; one it leaves
        ``unchanged`` is not named."""
        named: dict[str, str] = {}
        for name, setting in self._lights():
            if setting != "unchanged":
                named[name] = setting
        return named

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The vehicle's lights: its lighting domain."""
        return [(str(self._entity_name), ControlDomain.LIGHTING)]

    def _control_bits(self, domain: ControlDomain) -> int:
        """The light state bits of the lights it switches; none it leaves
        ``unchanged``."""
        bits = 0
        for (_, setting), bit in zip(self._lights(), vehicle_light_bits()):
            if setting != "unchanged":
                bits |= bit
        return bits

    def execute(self, world: "carla.World") -> None:
        """Switch the named vehicle's lights."""
        actor = find_actor_in_list(world.get_actors(), self._entity_name)
        if actor is None:
            if self._report_missing():
                logger.warning(
                    "VehicleLightsAction: entity '%s' not found", self._entity_name
                )
            return
        if not is_vehicle(actor):
            if self._report_unfit():
                logger.warning(
                    "VehicleLightsAction: entity '%s' is not a vehicle; it has no "
                    "vehicle lights",
                    self._entity_name,
                )
            return
        set_vehicle_lights(
            actor, self._low_beam, self._high_beam, self._position, self._fog
        )
        settings = self.settings
        logger.info(
            "VehicleLightsAction: '%s' %s",
            self._entity_name,
            ", ".join(f"{name} {setting}" for name, setting in settings.items())
            if len(settings) > 0
            else "lights unchanged",
        )
