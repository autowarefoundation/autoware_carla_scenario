"""Change Path Speed: retime the path an entity is driven along, from now.

A :class:`~autoware_carla_scenario.actions.RoutingAction` in ``follow`` or
``position`` mode with no waypoint times paces its entity by a speed (and,
given an acceleration, ramps to it).  This action changes that pace part way:
from the moment it fires, the run ramps from the speed it has to a new one at
a set rate -- a lead car braking at exactly -4 m/s² to a standstill on its
path (Euro NCAP CCRb), a target speeding up when the ego is near.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Union

from ..conditions.base import BaseCondition
from ..control_domain import ControlDomain
from ..entity_role import EntityRole
from .base import BaseAction, TickTiming, control_holding
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["FollowSpeedAction"]


class FollowSpeedAction(BaseAction):
    """Ramp the pace of an entity's path run to *target_speed_ms* at *rate_mps2*.

    The run is the one holding the entity's longitudinal control: a
    ``RoutingAction`` in ``follow`` or ``position`` mode whose route has no
    waypoint times or conditions (``TrajectoryRun``'s **Speed profile**).
    From the scenario time this action fires at, its pace ramps from the
    speed the profile has then -- not the speed the vehicle is measured at,
    so the profile is the same on every run of the scenario -- to the target,
    by exactly *rate_mps2* every second, and holds it; a target of 0 stops
    the entity on its path, where it stays (the routing run goes on, holding
    it, until its own *until* or the scenario ends).  ``position`` mode places
    the entity on that profile; ``follow`` mode's controller tracks it with the
    vehicle's own powertrain and brakes, a few ticks behind
    (docs/trajectory.md).

    The action commands no control domain itself: the run keeps the entity,
    so there is no conflict with it and no hand-back to the traffic backend.
    It is over the moment it fires.  An entity with no such run under way --
    no routing card holding it, one in ``driver`` mode, one paced by its
    waypoints' times -- is left as it is, with a warning saying why.

    Args:
        entity_name: ``role_name`` of the entity whose path run to retime.
        target_speed_ms: The speed to ramp to (m/s, not negative); 0 stops
            the entity on its path and holds it there.
        rate_mps2: How fast the speed changes, up or down (m/s², positive).
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.

    Raises:
        ValueError: If *target_speed_ms* is negative, *rate_mps2* not
            positive, or either is not finite or is a boolean.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _target_speed: float
    _rate: float
    _elapsed: float
    #: Why the path speed was last said not to be changeable ("" for none).
    _said_unretimable: str

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        target_speed_ms: float,
        rate_mps2: float,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "follow_speed",
        once: bool = True,
    ) -> None:
        if (
            isinstance(target_speed_ms, bool)
            or not is_finite(target_speed_ms)
            or target_speed_ms < 0.0
        ):
            raise ValueError(
                "target_speed_ms must be finite and not negative, "
                f"not {shown(target_speed_ms)}"
            )
        if isinstance(rate_mps2, bool) or not is_finite(rate_mps2) or rate_mps2 <= 0.0:
            raise ValueError(
                f"rate_mps2 must be finite and positive, not {shown(rate_mps2)}"
            )
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
        )
        self._entity_name = str(entity_name)
        self._target_speed = float(target_speed_ms)
        self._rate = float(rate_mps2)
        self._elapsed = 0.0
        self._said_unretimable = ""

    @property
    def target_speed_ms(self) -> float:
        """The speed (m/s) the path run is ramped to."""
        return self._target_speed

    @property
    def rate_mps2(self) -> float:
        """How fast (m/s²) the speed changes."""
        return self._rate

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Remember the scenario time, which :meth:`execute` is not given:
        the ramp starts at it."""
        self._elapsed = elapsed
        super().tick(world, elapsed)

    def reset(self) -> None:
        """Say again, in the next run, why the path speed cannot be changed
        (:meth:`BaseAction.reset`)."""
        super().reset()
        self._said_unretimable = ""

    def execute(self, world: "carla.World") -> None:
        """Retime the run holding the entity's longitudinal control."""
        holder = control_holding(
            self._entity_name, ControlDomain.LONGITUDINAL, self._elapsed
        )
        if holder is None:
            # A repeating action fires on every tick its trigger holds: said
            # once a run, not on each of them (#2430).
            if self._report_missing():
                logger.warning(
                    "%s: '%s' is driven along no path (no routing action in "
                    "follow or position mode holds its speed); its speed is "
                    "left as it is",
                    self.label,
                    self._entity_name,
                )
            return
        run: BaseAction = holder
        why = run._retime_path(self._target_speed, self._rate, self._elapsed, 0.0)
        if why:
            # Said when the reason is new, not on every tick a repeating
            # action fires with the same one (#2430); another run holding the
            # speed, or the same one's run ending, is said again.
            if why != self._said_unretimable:
                self._said_unretimable = why
                logger.warning(
                    "%s: the path speed of '%s' cannot be changed: %s",
                    self.label,
                    self._entity_name,
                    why,
                )
            return
        self._said_unretimable = ""
        logger.info(
            "%s: '%s' ramps to %.2f m/s at %.2f m/s² along its path from t=%.2f s",
            self.label,
            self._entity_name,
            self._target_speed,
            self._rate,
            self._elapsed,
        )
