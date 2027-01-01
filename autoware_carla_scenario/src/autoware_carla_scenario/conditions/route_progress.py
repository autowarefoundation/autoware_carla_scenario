"""How far an entity has come along the scenario's route.

The condition a logical scenario times its events by: not "12.4 s into the
run" or "at x = 81234", which mean nothing on another map, but "once the ego
is 15 m short of the junction" -- a distance along the route the scenario's
route search found (:mod:`autoware_carla_scenario.route`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

from ..constants import EGO_ROLE_NAME
from ..entity_role import EntityRole
from ..enum_settings import enum_setting
from .base import BaseCondition, ScenarioResult, find_actor_by_role_name
from .comparison import ComparisonRule, ScalarComparisonRule
from ..number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = [
    "HIDDEN_BELOW_ROUTE_M",
    "RouteProgressCondition",
    "route_map_point",
    "route_s_of_carla_point",
]

#: An entity this far (m) or more below the route where it projects is out of
#: the world -- spawned hidden, parked under the map -- and has no progress.
HIDDEN_BELOW_ROUTE_M = 50.0


def route_below(s: float, z: float) -> float:
    """How far (m) CARLA height *z* is below the scenario route at route s *s*."""
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..route.active import scenario_route_frame  # noqa: PLC0415

    frame = scenario_route_frame()
    return frame.height(s) - MapManager.get_instance().z_offset - z


def route_map_point(x: float, y: float) -> tuple[float, float]:
    """The Lanelet2 map point a route is laid on of CARLA world point ``(x, y)``."""
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import carla_xy_to_map  # noqa: PLC0415

    return carla_xy_to_map(x, y, MapManager.get_instance().mgrs_offset)


def route_s_of_carla_point(
    x: float, y: float, near: Optional[float] = None
) -> tuple[float, float]:
    """``(route s, distance)`` of a CARLA world point on the scenario's route.

    The point is projected onto the route's reference line (see
    :class:`~autoware_carla_scenario.route.frame.RouteFrame.project`), so an
    entity on a lane beside the route -- after a lane change, say -- is at the
    route s it is abreast of.

    Raises:
        ValueError: If the scenario has no route.
    """
    from ..route.active import scenario_route_frame  # noqa: PLC0415

    map_x, map_y = route_map_point(x, y)
    return scenario_route_frame().project(map_x, map_y, near)


class RouteProgressCondition(BaseCondition):
    """Satisfied when an entity's distance along the route meets a rule.

    The entity's progress is its route s -- metres along the scenario's route
    from where the route starts -- found by projecting its position onto the
    route's reference line, so a lane change onto a parallel lane does not
    change it.  It is compared with ``anchor_s + value``: *value* metres past
    the *anchor* (``start``, ``end``, ``segment:K:start``, ``segment:K:end``,
    ``junction:K:entry``, ``junction:K:exit``, ``junction:K:centre``,
    ``junction:K:stop``,
    ``cross:K:<approach>[:<turn>[:<path>]]``; see
    :func:`~autoware_carla_scenario.route.model.parse_anchor`), negative before
    it.  So ``value=-15, anchor="junction:0:entry"`` with
    ``GREATER_THAN_OR_EQUAL`` holds from 15 m before the route's first
    junction on, on whatever map the route was found.

    Successive checks look for the entity near where it was last found, so a
    route that passes the same place twice is followed pass by pass -- and
    over the whole route again when it is not near there any more (it was
    teleported, or the condition was not checked for a while).  An entity
    :data:`HIDDEN_BELOW_ROUTE_M` or more below the route (spawned hidden,
    parked under the map) or not in the world has no progress: the condition
    does not hold and :attr:`progress` is ``None``.

    Usable as an action's trigger and as a waypoint condition (a waypoint of
    a *Set Goal* route departs once it holds; in ``driver`` mode the routed
    entity is paced to arrive when it is predicted to, from the measured
    entity's progress rate).

    Args:
        entity_name: ``role_name`` of the entity measured; ``None`` is the ego.
        value: Metres past the anchor to compare with.
        rule: Comparison operator; ``GREATER_THAN_OR_EQUAL`` (default) reads
            "has come at least this far".
        anchor: The named point *value* counts from; ``None`` is ``start``.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.

    Raises:
        ValueError: On an anchor that is not one, a value that is not
            finite, or a tolerance that is negative or not finite.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _value: float
    _rule: ComparisonRule
    _anchor: Optional[str]
    _tolerance: float
    _last: Optional[float]
    _target: Optional[float]

    def __init__(
        self,
        entity_name: Union[EntityRole, str, None] = None,
        value: float = 0.0,
        rule: ComparisonRule = ComparisonRule.GREATER_THAN_OR_EQUAL,
        anchor: Optional[str] = None,
        tolerance: float = 1e-6,
        *,
        label: str,
    ) -> None:
        from ..route.model import parse_anchor  # noqa: PLC0415

        super().__init__(label=label)
        if isinstance(tolerance, bool) or not is_finite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite")
        if isinstance(value, bool) or not is_finite(value):
            raise ValueError("value must be finite")
        if anchor is not None and str(anchor).strip():
            parse_anchor(anchor)
        else:
            anchor = None
        # Kept as its string, the one thing every use of it reads.
        self._entity_name = str(EGO_ROLE_NAME if entity_name is None else entity_name)
        self._value = float(value)
        self._rule = enum_setting("rule", ComparisonRule, rule)  # #3292
        self._anchor = anchor
        self._tolerance = float(tolerance)
        self._last: Optional[float] = None
        self._target: Optional[float] = None

    def reset(self) -> None:
        """Forget the progress measured (:meth:`BaseCondition.reset`): the
        run's entity starts from wherever it is placed."""
        super().reset()
        self._last = None
        self._target = None

    @property
    def entity_name(self) -> str:
        """``role_name`` of the entity measured."""
        return self._entity_name

    @property
    def progress(self) -> Optional[float]:
        """The entity's route s when last checked, or ``None``."""
        return self._last

    @property
    def target(self) -> Optional[float]:
        """The route s the progress is compared with, once checked; ``None`` before."""
        return self._target

    @property
    def rises(self) -> bool:
        """Whether the condition holds once the entity has come far enough
        (``GREATER_THAN`` or ``GREATER_THAN_OR_EQUAL``): one a forward-moving
        entity's progress rate predicts the moment of."""
        return self._rule in (
            ComparisonRule.GREATER_THAN,
            ComparisonRule.GREATER_THAN_OR_EQUAL,
        )

    def get_details(self) -> dict[str, Any]:
        return {
            "entity_name": str(self._entity_name),
            "value": self._value,
            "anchor": self._anchor or "start",
            "rule": self._rule.name,
            "progress": self._last,
        }

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a success result when the entity's progress meets the rule."""
        from ..route.active import scenario_route  # noqa: PLC0415

        route = scenario_route()
        if route is None:
            raise ValueError(
                f"{self.label}: a route_progress condition needs the scenario's "
                "route, and this scenario has none"
            )
        actor = find_actor_by_role_name(world, self._entity_name)
        if actor is None:
            self._last = None
            return None
        location = actor.get_transform().location
        s, _gap = route_s_of_carla_point(location.x, location.y, self._last)
        if route_below(s, location.z) >= HIDDEN_BELOW_ROUTE_M:
            # Parked out of the world: wherever it projects is not progress.
            self._last = None
            return None
        self._last = s
        from ..route.active import scenario_anchor_s  # noqa: PLC0415

        target = scenario_anchor_s(self._anchor) + self._value
        self._target = target
        comparison = ScalarComparisonRule(
            field="route_s", rule=self._rule, value=target, tolerance=self._tolerance
        )
        if not comparison.satisfied(s):
            return None
        offset = self._value.__format__("+.1f")
        return ScenarioResult(
            passed=True,
            message=(
                f"{self._entity_name} at route s {s:.1f} m {self._rule.text} "
                f"{target:.1f} m ({self._anchor or 'start'} {offset} m)"
            ),
            elapsed_seconds=elapsed,
        )
