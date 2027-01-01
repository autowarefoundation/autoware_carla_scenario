"""Cap a vehicle's speed by another entity's, for as long as the run lasts."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.always_true import NeverCondition
from ..conditions.base import BaseCondition
from ..conditions.entity_existence import find_present_actor_by_role_name
from ..control_domain import ControlDomain
from ..entity.commanded_speed import commanded_kmh
from ..entity.externally_driven import ExternallyDrivenEgo
from ..entity.registry import find_vehicle_entity
from ..entity_role import EntityRole
from ..kinematics.walker_motion import WalkerVelocities, simulated_seconds
from ..traffic.base import entity_actor_gone
from .base import BaseAction, TickTiming
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

_KMH_PER_MS = 3.6


class SpeedCapAction(BaseAction):
    """Keep a vehicle no faster than another entity's speed times *factor*
    plus *delta_kmh*, from when it fires until the scenario ends.

    It commands no speed of its own: it caps the one the scenario's speed
    cards commanded last (:mod:`~autoware_carla_scenario.entity.commanded_speed`).
    Each tick, after every other action has acted -- the document's scenario
    runs the speed caps last among the pre-tick actions -- it sends the lower
    of that target and the cap, and the target again once the cap no longer
    binds.  So it takes no control domain, and a speed card fired later still
    sets the target it caps: ``Set Speed 40 km/h`` with a cap at the vehicle
    ahead plus 2 m/s drives at 40 km/h with nothing ahead and closes on a
    slower vehicle at 2 m/s more than it.  A rate-limited speed change then
    does not arrive while the cap holds it below its target, as a vehicle held
    up by traffic does not.

    *relative_to* may name an entity selector
    (:mod:`~autoware_carla_scenario.actions.entity_selection`): the cap is
    then whichever entity it picked this tick, and none while it picks none.
    With no reference in the scene, or no target commanded yet (the driver's
    own speed), nothing is capped; nor is an ego its own stack drives
    (:class:`~..entity.externally_driven.ExternallyDrivenEgo`: Autoware, a
    driver policy), which takes no speed from the traffic backend.  A walker's speed is measured from where
    it moved, as :class:`~.set_speed.SetSpeedAction` measures one.

    Args:
        entity_name: ``role_name`` of the vehicle to cap.
        relative_to: ``role_name`` of the entity whose speed caps it.
        delta_kmh: Added to that speed (times *factor*), km/h.
        factor: That speed is multiplied by it first.
        condition: Trigger condition.
        timing: Tick phase.
        label: Human-readable identifier.

    Raises:
        ValueError: *delta_kmh* not finite, or *factor* negative or not
            finite (or either a boolean).
    """

    _entity_name: str
    _relative_to: str
    _delta_kmh: float
    _factor: float
    _capping: bool
    _told_own_stack: bool
    _velocities: WalkerVelocities

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        relative_to: Union[EntityRole, str],
        delta_kmh: float = 0.0,
        factor: float = 1.0,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "speed_cap",
        once: bool = True,
        overrides: bool = False,
    ) -> None:
        if isinstance(delta_kmh, bool) or not is_finite(delta_kmh):
            raise ValueError(f"delta_kmh must be finite, not {shown(delta_kmh)}")
        if isinstance(factor, bool) or not (is_finite(factor) and factor >= 0):
            raise ValueError(
                f"factor must be finite and not negative, not {shown(factor)}"
            )
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            overrides=overrides,
            until=NeverCondition(label=f"{label}_runs"),
            reissue=True,
        )
        self._entity_name = str(entity_name)
        self._relative_to = str(relative_to)
        self._delta_kmh = float(delta_kmh)
        self._factor = float(factor)
        self._capping = False
        self._told_own_stack = False
        self._velocities = WalkerVelocities()

    @property
    def entity_name(self) -> str:
        """The vehicle it caps."""
        return self._entity_name

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """None: it caps the target another action holds the speed for."""
        return []

    def reset(self) -> None:
        """Back to standby, capping nothing."""
        super().reset()
        self._capping = False
        self._velocities.clear()

    def cap_kmh(self, world: "carla.World") -> Optional[float]:
        """The cap this tick, km/h; ``None`` with no reference in the scene
        (or a walker not measured yet)."""
        reference = find_present_actor_by_role_name(world, self._relative_to)
        if reference is None:
            return None
        read = self._velocities.velocity(reference, simulated_seconds(world))
        if read is None:
            return None
        return max(0.0, read.magnitude() * _KMH_PER_MS * self._factor + self._delta_kmh)

    def execute(self, world: "carla.World") -> None:
        """Send the capped target, or the target once the cap stops binding."""
        entity = find_vehicle_entity(self._entity_name)
        if entity is None or entity_actor_gone(entity):
            self._capping = False
            return
        if isinstance(entity, ExternallyDrivenEgo):
            # Autoware, a driver policy, ROS 2 nodes: its stack sets its own
            # speed, and takes none from a traffic backend (one info line).
            if not self._told_own_stack:
                logger.info(
                    "SpeedCapAction: '%s' is driven by its own stack: nothing to cap",
                    self._entity_name,
                )
                self._told_own_stack = True
            return
        target = commanded_kmh(self._entity_name)
        if target is None:
            return
        cap = self.cap_kmh(world)
        if cap is not None and cap < target:
            # Every tick it binds: the reference's speed moves, and a speed
            # card may have sent its target again this tick.
            entity.set_desired_speed(world, cap)
            if not self._capping:
                logger.debug(
                    "SpeedCapAction: '%s' capped at %.1f km/h (target %.1f) by '%s'",
                    self._entity_name,
                    cap,
                    target,
                    self._relative_to,
                )
            self._capping = True
        elif self._capping:
            entity.set_desired_speed(world, target)
            self._capping = False
