"""Time-headway condition between two entities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

from ...entity_role import EntityRole
from ...enum_settings import enum_setting
from ...kinematics import Vector3
from ...kinematics.walker_motion import WalkerVelocities
from ...coordinate.assigned_route import along_assigned_route
from ...coordinate.lane_distance import _along_s, _gap_on_road
from ...coordinate.poses import CarlaWorldPose
from ..base import ScenarioResult, find_actor_by_role_name
from ..entity_existence import find_present_actor_by_role_name
from ..comparison import ComparisonRule, ScalarComparisonRule
from .base import (
    CompositionCondition,
    DistanceCoordinateSystem,
    actor_id,
    entity_axes,
)
from .speed import STANDSTILL_SPEED_MPS
from ...failure import FailureCategory

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

_AHEAD_EPSILON_M = 1e-6
"""A target no further ahead than this is abeam, not ahead."""

_HEADING_AXIS_SPEED_MPS = 1.0
"""Below this speed the entity frame's forward axis is the heading.

Just above a standstill the velocity's direction is mostly CARLA's noise at
rest, and projecting onto it can turn a leader in front into one beside or
behind the follower.
"""

_NEAR_ZERO_RATE = 1e-9
"""A follower whose foot runs along its route slower than this (m/s) makes
no progress along it -- it moves square across it -- and has no headway."""


class TimeHeadwayCondition(CompositionCondition):
    """Pass condition on the time headway from a *source* to a *target* entity.

    Headway is the distance *ahead* divided by the source's own speed (in the
    lane frame, by the rate it covers that distance at; see below)::

        ahead   = (p_target - p_source) . unit(v_source)
        headway = ahead / |v_source|

    The distance is the component along the direction the follower is
    travelling, not the straight-line range, and the difference is the whole
    correctness of the measure: an unsigned range gives a car 10 m *behind* a
    follower doing 10 m/s a headway of 1 s, so a "less than 2 s" tailgating
    rule fires the moment the follower passes the vehicle it was following.
    A target that is not ahead has no headway at all, and the condition says
    so by returning nothing.

    Projecting onto the velocity rather than onto the heading is deliberate:
    the follower is known to be moving -- a standstill, a speed at or below
    ``STANDSTILL_SPEED_MPS`` (0.1 m/s, the threshold of
    :class:`StandstillCondition`), has no headway either -- so the direction
    of travel is defined, and it is the direction the gap is actually closing
    along.  Below 1 m/s the velocity's direction is not to be trusted (CARLA's
    noise at rest is a few cm/s), and the entity frame takes the follower's
    heading instead, pointed the way the velocity goes (a reversing follower
    still looks behind it).

    *coordinate_system* chooses what "the distance ahead" means, and a
    following distance is the measure that cares most.

    :attr:`~DistanceCoordinateSystem.ENTITY`, the default, projects the
    straight-line offset onto the direction of travel.  On a straight road that
    is the along-lane gap.  On a curve it reads short, and the error grows with
    the curvature: for a leader 20 m ahead along the lane it gives 19.5 m at a
    50 m radius, 17.9 m at 25 m and 14.6 m at 15 m (``R * sin(L / R)`` for an
    arc *L* on radius *R*).  Past a half turn (an arc of ``pi * R`` or more) it
    does worse than under-read -- the projection goes negative, the target is
    taken to be *not ahead*, and the condition stops firing at all.

    :attr:`~DistanceCoordinateSystem.LANE` measures along the road instead,
    which is what `scenario_simulator_v2` does and what OpenSCENARIO's
    ``coordinateSystem: lane`` asks for.  It needs a loaded map and follows the
    roads that connect the two, a junction's connecting roads included; where no
    chain of roads joins them it has no answer, rather than falling back to the
    straight line.  The gap is then a difference of OpenDRIVE reference-line
    ``s``, so it is divided by the rate the follower's ``s`` changes rather
    than by its speed: ``|v| * cos(angle to the road) / (1 - curvature * t)``
    for a follower offset ``t`` from a reference line of that curvature.  On
    the reference line, or where it is straight, and driving along the road,
    that is the speed; a follower off it on a bend covers ``s`` faster (inside)
    or slower (outside) than it drives, and the time to reach where the leader
    is would otherwise be off by as much.  Within 5 % of the centre of
    curvature (``1 - curvature * t < 0.05``) there is no headway.

    That is the difference from :class:`TimeToCollisionCondition`, and it is
    not a detail.  TTC divides by the *closing* speed, so it is undefined
    whenever the pair is not closing -- two cars holding a steady gap have no
    time to collision at all.  Headway asks a different question: how long
    until the follower reaches where the leader is *now*.  It is the standard
    following-distance measure, and it is defined for any moving follower.

    Both positions are evaluated in the horizontal plane, the convention
    :class:`EntityDistanceCondition` and :class:`TimeToCollisionCondition`
    share.

    Args:
        source: ``role_name`` of the following entity.
        target: ``role_name`` of the entity ahead.
        value: Threshold time in seconds.
        rule: Comparison operator applied to ``headway`` vs *value*.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.
        coordinate_system: Whether to measure the gap in the entity frame
            (default) or along the lane.  See above -- on a curve they are
            different measurements, not different spellings.
        label: Human-readable identifier for this condition.

    Raises:
        ValueError: If *tolerance* is negative, if *coordinate_system* is
            ROUTE (an entity distance's only), or if *coordinate_system*
            names no member.
    """

    # Declared for the static check (docs/typecheck.md).
    _target: str
    _coordinate_system: DistanceCoordinateSystem
    _comparison: ScalarComparisonRule
    _velocities: WalkerVelocities

    def __init__(
        self,
        source: Union[EntityRole, str],
        target: Union[EntityRole, str],
        value: float,
        rule: ComparisonRule = ComparisonRule.LESS_THAN,
        tolerance: float = 1e-6,
        coordinate_system: DistanceCoordinateSystem = (DistanceCoordinateSystem.ENTITY),
        *,
        label: str,
    ) -> None:
        # A name as text ("LANE") matched no member and measured the entity
        # frame (#3296).
        coordinate_system = enum_setting(
            "coordinate_system", DistanceCoordinateSystem, coordinate_system
        )
        if coordinate_system is DistanceCoordinateSystem.ROUTE:
            raise ValueError(
                "a headway is measured in the entity frame or along the road "
                "(LANE); the route frame is an entity distance's"
            )
        super().__init__(entity_name=source, label=label)
        # Kept as its string, the one thing every use of it reads.
        self._target = str(target)
        self._coordinate_system = coordinate_system
        self._comparison = ScalarComparisonRule(
            field="headway", rule=rule, value=value, tolerance=tolerance
        )
        # A walker's velocity, measured from where it stood when last checked
        # -- on the tick before: not across ticks the guards skipped (#4359).
        self._velocities = WalkerVelocities(consecutive=True)

    def close(self) -> None:
        """Forget the walkers measured (the run is over), then close the
        guards (:meth:`CompositionCondition.close`): a condition registered
        once is checked again next run."""
        self._velocities.clear()
        super().close()

    def reset(self) -> None:
        """Forget the walkers measured, then reset the guards
        (:meth:`CompositionCondition.reset`): a repeating action resets its
        *until* for each of its runs, and a walker last read before the
        action stood by would be measured across that wait."""
        self._velocities.clear()
        super().reset()

    def failure_category(self) -> Optional[FailureCategory]:
        """Too little headway: :attr:`~FailureCategory.SAFETY_MARGIN`."""
        return FailureCategory.SAFETY_MARGIN

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "source": str(self._entity_name),
                "target": str(self._target),
                "value": self._comparison.value,
                "rule": self._comparison.rule.name,
                "coordinate_system": self._coordinate_system.name,
            }
        )
        return details

    def _measure(self, world: "carla.World", elapsed: float = 0.0) -> Optional[float]:
        """Return the headway in seconds, or ``None`` when it is undefined.

        A walker's velocity is measured from where it stood when last checked
        (*elapsed* the scenario's time): CARLA's walker controller places its
        walker, and ``get_velocity`` reads 0.

        Two cases have no answer rather than a large one.  A stationary
        follower has no headway: reporting an unbounded value would make a
        ``less than`` rule quietly false, which reads in a report as "the ego
        is keeping its distance" when the question does not apply.  A target
        that is not ahead has none either, and there the failure is the
        opposite way round -- an unsigned range would report a small number
        and fire a tailgating rule for a vehicle the follower has already
        overtaken.
        """
        assert self._entity_name is not None  # noqa: S101
        source = find_actor_by_role_name(world, self._entity_name)
        target = find_present_actor_by_role_name(world, self._target)
        if source is None or target is None:
            return None

        src_loc = source.get_location()
        tgt_loc = target.get_location()
        offset = Vector3(tgt_loc.x - src_loc.x, tgt_loc.y - src_loc.y, 0.0)

        read = self._velocities.velocity(source, elapsed)
        if read is None:
            return None  # a walker not measured yet
        velocity: Vector3 = read
        travel = Vector3(velocity.x, velocity.y, 0.0)
        speed = travel.magnitude()
        if speed <= STANDSTILL_SPEED_MPS:
            return None  # a standstill: velocity noise, no direction of travel

        # How fast the gap ahead is covered, in the measure it is in.
        covering = speed
        route = None
        if self._coordinate_system is DistanceCoordinateSystem.LANE:
            route = along_assigned_route(
                str(self._entity_name),
                actor_id(source),
                (src_loc.x, src_loc.y),
                (tgt_loc.x, tgt_loc.y),
            )
        if route is not None:
            # Along the route assigned to the follower (coordinate.
            # assigned_route), covered at the rate its foot runs along it.
            ahead = route.gap
            rate_on_route = route.rate(route.source, travel.x, travel.y)
            if rate_on_route is None:
                return None
            covering = abs(rate_on_route)
            if covering < _NEAR_ZERO_RATE:
                return None  # square across its route: no progress along it
        elif self._coordinate_system is DistanceCoordinateSystem.LANE:
            src_pose = CarlaWorldPose(x=src_loc.x, y=src_loc.y, z=src_loc.z, yaw=0.0)
            gap = _gap_on_road(
                src_pose,
                travel.x,
                travel.y,
                CarlaWorldPose(x=tgt_loc.x, y=tgt_loc.y, z=tgt_loc.z, yaw=0.0),
            )
            if gap is None:
                return None
            ahead, on_road = gap
            # The gap is a difference of reference-line `s`, so it is covered
            # at the rate the follower's `s` changes, not at its speed: off
            # the reference line on a bend the two differ by `1 - curvature *
            # t` (`lane_distance._speed_along_s`).  None near the centre of
            # curvature, where no rate can be read.  Its sign is which way
            # along `s` the follower goes, and `ahead` is already signed by
            # that, so only the magnitude counts.  Read on the road the gap
            # was measured on: the two entities' roads are chosen together,
            # and in a junction the follower's nearest road may be another
            # (#2908).
            rate = _along_s(src_pose, travel.x, travel.y, road_id=on_road.road_id)
            if rate is None:
                return None
            along: float = rate
            covering = abs(along)
        else:
            axis = travel / speed
            if speed < _HEADING_AXIS_SPEED_MPS:
                axes = entity_axes(source)
                if axes is not None:
                    forward, _left = axes
                    # The heading, pointed the way the follower is going.
                    axis = forward if forward.dot(travel) >= 0.0 else -forward
            ahead = offset.dot(axis)

        if ahead <= _AHEAD_EPSILON_M:
            # Behind, or exactly abeam: there is no gap in front to close.
            #
            # In the entity frame a leader more than a half turn round a curve
            # also reaches here although it *is* ahead along the lane, because
            # the straight-line projection has gone negative by then.
            # That is the cost of that frame, and what the lane one removes;
            # see the class docstring.
            return None

        return ahead / covering

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result when the headway satisfies the comparison rule."""
        headway = self._measure(world, elapsed)
        if headway is None:
            return None
        if not self._comparison.satisfied(headway):
            return None

        return ScenarioResult(
            passed=True,
            message=(
                f"Headway from '{self._entity_name}' to '{self._target}'"
                f" ({headway:.2f} s)"
                f" {self._comparison.rule.text} {self._comparison.value:.2f} s"
            ),
            elapsed_seconds=elapsed,
        )
