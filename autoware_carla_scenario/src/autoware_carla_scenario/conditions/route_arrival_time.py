"""How soon an entity reaches a point of the scenario's route, at its present speed
or speeding up.

:class:`~autoware_carla_scenario.conditions.route_progress.RouteProgressCondition`
times an event by *where* the ego is ("15 m short of the junction").  Some
events have to be timed by *when* it will get somewhere: a road user that
should come into sight far enough away to drive its way at its own speed and
still reach a crossing a set time before the ego does.  How far away the ego
is then depends on how fast it goes -- a slow ego in a large junction is a
long way off in time though near in metres -- so a distance alone puts the
road user on the road too early, and it has to wait there for the ego.

A road user that crosses the route (a pedestrian or a cyclist stepping out)
is started the same way, with the point where it stands abreast of on the
route and its own time to the route subtracted: it steps out once the ego is
due at its crossing no more than *seconds* after it would reach the route at
its own speed, and so never has to stop on the way for an ego that slows.

An ego that is slow now and speeds up later (turning through a junction, then
pulling away) is nearer in time than its present speed says, and a road user
timed on that speed steps out too late: the ego is past before it reaches the
route.  Given an acceleration and a top speed, the time is instead the
entity's *earliest* arrival were it to speed up at that acceleration from its
present speed to the top speed (:func:`earliest_arrival_time`), so the road
user is started early enough however the ego speeds up within that bound.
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
from ..number_settings import is_finite

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

__all__ = ["RouteArrivalTimeCondition", "earliest_arrival_time"]


def earliest_arrival_time(
    distance: float, speed: float, acceleration: float, max_speed: float
) -> float:
    """The earliest time (s) to cover *distance* (m) from *speed* (m/s),
    speeding up at *acceleration* (m/s², positive) to *max_speed* (m/s,
    positive) and keeping it.

    ``0`` for a distance of ``0`` or less.  An entity already at or above
    *max_speed* keeps its present speed (it is not slowed to the bound): the
    time is *distance* over *speed*.  One from rest gets a finite time.
    """
    if distance <= 0.0:
        return 0.0
    if speed >= max_speed:
        return distance / speed
    speed = max(speed, 0.0)
    to_top = (max_speed - speed) / acceleration
    covered = (max_speed * max_speed - speed * speed) / (2.0 * acceleration)
    if distance <= covered:
        return (
            -speed + math.sqrt(speed * speed + 2.0 * acceleration * distance)
        ) / acceleration
    return to_top + (distance - covered) / max_speed


class RouteArrivalTimeCondition(BaseCondition):
    """Satisfied when an entity's time to a route point, at its present speed
    (or its earliest, speeding up), meets a rule.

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

    **Against a partner.**  With *partner* (and its *partner_speed_ms*) the
    point is where the partner is abreast of on the route (it is projected
    onto the route's reference line like the entity; *value* is metres past
    that, and there is no *anchor*), and the time compared is the entity's
    time to it less the partner's time to the route: its distance from the
    reference line over *partner_speed_ms*.  ``LESS_THAN_OR_EQUAL`` with
    *seconds* ``Tgap`` reads "the entity is due at the partner's crossing no
    more than Tgap after the partner, were it to set off now at its speed".
    A partner not in the world, or hidden below the route, gives no time.

    **Speeding up.**  With *acceleration_mps2* and *max_speed_ms* (both or
    neither) the entity's time to the point is its *earliest* arrival were it
    to speed up from its present speed at *acceleration_mps2* until it goes
    *max_speed_ms*, and keep that (:func:`earliest_arrival_time`): never
    later than the present-speed time.  An entity already going *max_speed_ms* or faster keeps its present
    speed (it is not slowed to the bound).  A standing entity gets its
    earliest time from rest, a finite one: an ego that waits no longer keeps
    the event waiting, which fires once the ego is near enough in time that
    it could be at the point within *seconds* were it to set off now.  With a
    partner, ``LESS_THAN_OR_EQUAL`` with *seconds* ``Tgap`` then reads "the
    entity cannot be due at the partner's crossing sooner than Tgap after the
    partner": the partner reaches the route at least Tgap ahead of the entity
    however it speeds up within the bound.  Without them the time is the
    present-speed one, exactly as before.

    An entity :data:`~.route_progress.HIDDEN_BELOW_ROUTE_M` or more below the
    route, or not in the world, has no time: the condition does not hold.

    Args:
        entity_name: ``role_name`` of the entity measured; ``None`` is the ego.
        seconds: The time (s) to compare with; finite and not negative.
        rule: Comparison operator; ``LESS_THAN_OR_EQUAL`` (default) reads
            "will be there within *seconds*".
        anchor: The named point *value* counts from; ``None`` is ``start``
            (or, with *partner*, the partner's place on the route).
        value: Metres past the anchor of the point; negative is before it.
        partner: ``role_name`` of a road user crossing the route; see
            *Against a partner*.
        partner_speed_ms: The partner's speed (m/s) to the route; positive,
            and given exactly when *partner* is.
        tolerance: Tolerance (s) for :attr:`ComparisonRule.EQUAL_TO`.
        acceleration_mps2: The entity's acceleration (m/s²) for its earliest
            arrival; positive and finite, and given exactly when
            *max_speed_ms* is.  See *Speeding up*.
        max_speed_ms: The speed (m/s) it speeds up to; positive and finite,
            and given exactly when *acceleration_mps2* is.

    Raises:
        ValueError: On an anchor that is not one, a value or seconds that is
            not finite, seconds below zero, a tolerance that is negative or
            not finite, a partner with an anchor or without a positive finite
            speed, a partner speed without a partner, or an acceleration or
            top speed that is not positive and finite or given without the
            other.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _seconds: float
    _rule: ComparisonRule
    _anchor: Optional[str]
    _value: float
    _tolerance: float
    _partner: Optional[str]
    _partner_speed: Optional[float]
    _acceleration: Optional[float]
    _max_speed: Optional[float]
    _last: Optional[float]
    _partner_last: Optional[float]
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
        partner: Union[EntityRole, str, None] = None,
        partner_speed_ms: Optional[float] = None,
        acceleration_mps2: Optional[float] = None,
        max_speed_ms: Optional[float] = None,
        *,
        label: str,
    ) -> None:
        from ..route.model import parse_anchor  # noqa: PLC0415

        super().__init__(label=label)
        if isinstance(tolerance, bool) or not is_finite(tolerance) or tolerance < 0:
            raise ValueError("tolerance must be non-negative and finite")
        if isinstance(value, bool) or not is_finite(value):
            raise ValueError("value must be finite")
        if isinstance(seconds, bool) or not is_finite(seconds) or seconds < 0:
            raise ValueError("seconds must be non-negative and finite")
        if anchor is not None and str(anchor).strip():
            parse_anchor(anchor)
        else:
            anchor = None
        if partner is not None and not str(partner).strip():
            partner = None
        if partner is None:
            if partner_speed_ms is not None:
                raise ValueError("partner_speed_ms needs a partner")
        else:
            if anchor is not None:
                raise ValueError(
                    "a partner gives the point (where it is abreast of on the "
                    "route); give no anchor with it"
                )
            if (
                partner_speed_ms is None
                or isinstance(partner_speed_ms, bool)
                or not is_finite(partner_speed_ms)
                or partner_speed_ms <= 0
            ):
                raise ValueError("partner_speed_ms must be positive and finite")
        if (acceleration_mps2 is None) != (max_speed_ms is None):
            raise ValueError(
                "acceleration_mps2 and max_speed_ms are given together: the "
                "earliest arrival speeds up at the one to the other"
            )
        for name, bound in (
            ("acceleration_mps2", acceleration_mps2),
            ("max_speed_ms", max_speed_ms),
        ):
            if bound is not None and (
                isinstance(bound, bool) or not is_finite(bound) or bound <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        self._entity_name = str(EGO_ROLE_NAME if entity_name is None else entity_name)
        self._seconds = float(seconds)
        self._rule = enum_setting("rule", ComparisonRule, rule)
        self._anchor = anchor
        self._value = float(value)
        self._tolerance = float(tolerance)
        self._partner = None if partner is None else str(partner)
        self._partner_speed = (
            None if partner_speed_ms is None else float(partner_speed_ms)
        )
        self._acceleration = (
            None if acceleration_mps2 is None else float(acceleration_mps2)
        )
        self._max_speed = None if max_speed_ms is None else float(max_speed_ms)
        self._last = None
        self._partner_last = None
        self._time = None
        # Not measured across ticks a walker was not read on (#4359).
        self._velocities = WalkerVelocities(consecutive=True)

    def reset(self) -> None:
        """Forget the progress and the walkers measured: the run's entity
        starts from wherever it is placed."""
        super().reset()
        self._last = None
        self._partner_last = None
        self._time = None
        self._velocities.clear()

    @property
    def entity_name(self) -> str:
        """``role_name`` of the entity measured."""
        return self._entity_name

    @property
    def time_to_arrival(self) -> Optional[float]:
        """The entity's time (s) to the point when last checked (``inf``
        standing short of it, unless it is its earliest time speeding up),
        less the partner's time to the route with a
        partner, or ``None``."""
        return self._time

    def get_details(self) -> dict[str, Any]:
        return {
            "entity_name": str(self._entity_name),
            "seconds": self._seconds,
            "anchor": self._anchor or "start",
            "value": self._value,
            "rule": self._rule.name,
            "partner": self._partner,
            "partner_speed_ms": self._partner_speed,
            "acceleration_mps2": self._acceleration,
            "max_speed_ms": self._max_speed,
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
        base = scenario_anchor_s(self._anchor)
        ahead = 0.0  # the partner's time to the route
        where = f"{self._anchor or 'start'}"
        if self._partner is not None:
            crossing = self._partner_place(world)
            if crossing is None:
                self._time = None
                return None
            base, off_route = crossing
            assert self._partner_speed is not None  # noqa: S101 -- with a partner
            ahead = off_route / self._partner_speed
            where = f"where '{self._partner}' crosses"
        point = base + self._value
        remaining = point - s
        speed = velocity.magnitude()
        if remaining <= 0.0:
            time = 0.0
        elif self._acceleration is not None:
            assert self._max_speed is not None  # noqa: S101 -- given together
            time = earliest_arrival_time(
                remaining, speed, self._acceleration, self._max_speed
            )
        elif speed > 0.0:
            time = remaining / speed
        else:
            time = math.inf
        time -= ahead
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
                f"{point:.1f} m ({where} {offset} m"
                + (
                    f", less {ahead:.1f} s for '{self._partner}' to reach the route"
                    if self._partner is not None
                    else ""
                )
                + (
                    f", speeding up at {self._acceleration:g} m/s² to "
                    f"{self._max_speed:g} m/s"
                    if self._acceleration is not None
                    else ""
                )
                + f"), {self._rule.text} {self._seconds:.1f} s"
            ),
            elapsed_seconds=elapsed,
        )

    def _partner_place(self, world: "carla.World") -> Optional[tuple[float, float]]:
        """``(route s, distance from the reference line)`` of the partner, or
        ``None`` when it is not in the world or hidden below the route."""
        assert self._partner is not None  # noqa: S101 -- called with a partner
        actor = find_actor_by_role_name(world, self._partner)
        if actor is None:
            self._partner_last = None
            return None
        location = actor.get_transform().location
        s, off_route = route_s_of_carla_point(
            location.x, location.y, self._partner_last
        )
        if route_below(s, location.z) >= HIDDEN_BELOW_ROUTE_M:
            self._partner_last = None
            return None
        self._partner_last = s
        return s, off_route
