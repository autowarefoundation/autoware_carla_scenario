"""How soon an entity reaches a point of the scenario's route at its present speed.

:class:`~autoware_carla_scenario.conditions.route_progress.RouteProgressCondition`
times an event by *where* the ego is ("15 m short of the junction").  Some
events have to be timed by *when* it will get somewhere: a road user that
should come into sight far enough away to drive its way at its own speed and
still reach a crossing a set time before the ego does.  How far away the ego
is then depends on how fast it goes -- a slow ego in a large junction is a
long way off in time though near in metres -- so a distance alone puts the
road user on the road too early, and it has to wait there for the ego.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Optional, Union

from ..constants import EGO_ROLE_NAME
from ..entity_role import EntityRole
from ..enum_settings import enum_setting
from ..kinematics.walker_motion import WalkerVelocities
from .base import BaseCondition, ScenarioResult, find_actor_by_role_name
from .comparison import ComparisonRule, ScalarComparisonRule
from .route_progress import HIDDEN_BELOW_ROUTE_M, route_below, route_s_of_carla_point

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = ["RouteArrivalTimeCondition"]


class RouteArrivalTimeCondition(BaseCondition):
    """Satisfied when an entity's time to a route point, at its present speed,
    meets a rule.

    The point is *value* metres past the *anchor* along the scenario's route,
    as :class:`~.route_progress.RouteProgressCondition` names one; the
    entity's progress is measured the same way (projected onto the route's
    reference line, pass by pass).  Its time to the point is the distance
    still to go over its present speed:

    * at or past the point, ``0`` -- it has arrived;
    * standing (speed exactly ``0``) short of it, infinite -- it is not
      arriving.  ``LESS_THAN`` and ``LESS_THAN_OR_EQUAL`` then never hold and
      ``GREATER_THAN`` and ``GREATER_THAN_OR_EQUAL`` always do: an ego that
      waits keeps an event timed on it waiting too, and a crawl gives a time
      as long as the crawl is slow, with no speed of its own below which it
      counts as standing.

    The speed is the entity's speed (the magnitude of its velocity, a
    walker's measured from its moves), not a component along the route: on
    the route's curve through a junction the two are the same.

    An entity :data:`~.route_progress.HIDDEN_BELOW_ROUTE_M` or more below the
    route, or not in the world, has no time: the condition does not hold.

    Args:
        entity_name: ``role_name`` of the entity measured; ``None`` is the ego.
        seconds: The time (s) to compare with; finite and not negative.
        rule: Comparison operator; ``LESS_THAN_OR_EQUAL`` (default) reads
            "will be there within *seconds*".
        anchor: The named point *value* counts from; ``None`` is ``start``.
        value: Metres past the anchor of the point; negative is before it.
        tolerance: Tolerance (s) for :attr:`ComparisonRule.EQUAL_TO`.

    Raises:
        ValueError: On an anchor that is not one, a value or seconds that is
            not finite, seconds below zero, or a tolerance that is negative or
            not finite.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _seconds: float
    _rule: ComparisonRule
    _anchor: Optional[str]
    _value: float
    _tolerance: float
    _last: Optional[float]
    _time: Optional[float]
    _velocities: WalkerVelocities

    def __init__(
        self,
        entity_name: Union[EntityRole, str, None] = None,
        seconds: float = 0.0,
        rule: ComparisonRule = ComparisonRule.LESS_THAN_OR_EQUAL,
        anchor: Optional[str] = None,
        value: float = 0.0,
        tolerance: float = 1e-6,
        *,
        label: str,
    ) -> None:
        from ..route.model import parse_anchor  # noqa: PLC0415

        super().__init__(label=label)
        if isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite")
        if isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("value must be finite")
        if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
            raise ValueError("seconds must be non-negative and finite")
        if anchor is not None and str(anchor).strip():
            parse_anchor(anchor)
        else:
            anchor = None
        self._entity_name = str(EGO_ROLE_NAME if entity_name is None else entity_name)
        self._seconds = float(seconds)
        self._rule = enum_setting("rule", ComparisonRule, rule)
        self._anchor = anchor
        self._value = float(value)
        self._tolerance = float(tolerance)
        self._last = None
        self._time = None
        self._velocities = WalkerVelocities()

    def reset(self) -> None:
        """Forget the progress and the walkers measured: the run's entity
        starts from wherever it is placed."""
        super().reset()
        self._last = None
        self._time = None
        self._velocities.clear()

    @property
    def entity_name(self) -> str:
        """``role_name`` of the entity measured."""
        return self._entity_name

    @property
    def time_to_arrival(self) -> Optional[float]:
        """The entity's time (s) to the point when last checked (``inf``
        standing short of it), or ``None``."""
        return self._time

    def get_details(self) -> dict[str, Any]:
        return {
            "entity_name": str(self._entity_name),
            "seconds": self._seconds,
            "anchor": self._anchor or "start",
            "value": self._value,
            "rule": self._rule.name,
            "progress": self._last,
            "time_to_arrival": self._time,
        }

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a success result when the entity's time to the point meets
        the rule."""
        from ..route.active import scenario_anchor_s, scenario_route  # noqa: PLC0415

        if scenario_route() is None:
            raise ValueError(
                f"{self.label}: a route_arrival_time condition needs the "
                "scenario's route, and this scenario has none"
            )
        actor = find_actor_by_role_name(world, self._entity_name)
        if actor is None:
            self._last = self._time = None
            return None
        location = actor.get_transform().location
        s, _gap = route_s_of_carla_point(location.x, location.y, self._last)
        if route_below(s, location.z) >= HIDDEN_BELOW_ROUTE_M:
            self._last = self._time = None
            return None
        self._last = s
        velocity = self._velocities.velocity(actor, elapsed, location)
        if velocity is None:
            self._time = None
            return None  # a walker not measured yet
        remaining = scenario_anchor_s(self._anchor) + self._value - s
        speed = velocity.magnitude()
        if remaining <= 0.0:
            time = 0.0
        elif speed > 0.0:
            time = remaining / speed
        else:
            time = math.inf
        self._time = time
        comparison = ScalarComparisonRule(
            field="time_to_arrival",
            rule=self._rule,
            value=self._seconds,
            tolerance=self._tolerance,
        )
        if not comparison.satisfied(time):
            return None
        offset = self._value.__format__("+.1f")
        return ScenarioResult(
            passed=True,
            message=(
                f"{self._entity_name} {time:.1f} s from route s "
                f"{scenario_anchor_s(self._anchor) + self._value:.1f} m "
                f"({self._anchor or 'start'} {offset} m), {self._rule.text} "
                f"{self._seconds:.1f} s"
            ),
            elapsed_seconds=elapsed,
        )
