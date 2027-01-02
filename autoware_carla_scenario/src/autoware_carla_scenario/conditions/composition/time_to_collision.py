"""Time-to-collision (TTC) condition between two entities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Union

from ...coordinate.assigned_route import AlongRoute, along_assigned_route
from ...coordinate.lane_distance import lane_closing_speed, lane_separation
from ...coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ...coordinate.transform import to_carla_location
from ...entity_role import EntityRole
from ...enum_settings import bool_setting, enum_setting
from ...kinematics import Vector3
from ...kinematics.walker_motion import WalkerVelocities
from ..base import ScenarioResult, find_actor_by_role_name
from ..entity_existence import find_present_actor_by_role_name
from ..comparison import ComparisonRule, ScalarComparisonRule
from .base import CompositionCondition, DistanceCoordinateSystem, actor_id
from .distance_measure import _box_centre, _gap_and_normal, free_along_road
from ...failure import FailureCategory

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

_CLOSING_SPEED_EPSILON = 1e-6
"""Closing speeds below this are treated as "not closing" (infinite TTC)."""


class TimeToCollisionCondition(CompositionCondition):
    """Pass condition on the time-to-collision from a *source* to a *target* entity.

    TTC is the range divided by the closing speed, where the closing speed is
    the component of the relative velocity along the line joining the two
    actors::

        range        = |p_target - p_source|
        closing      = (v_source - v_target) . unit(p_target - p_source)
        ttc          = range / closing

    With *edge_to_edge* both halves are taken between the bounding boxes
    instead, from the closest point of the source's box (``q_source``) to that
    of the target's box (``q_target``; for a place, the place itself)::

        range        = gap between the two oriented boxes
        closing      = (v_source - v_target) . unit(q_target - q_source)
        ttc          = range / closing

    so ``closing`` is the rate the gap shrinks at, ``-d(range)/dt``.

    When the pair is not closing (``closing <= 0``) the TTC is unbounded and
    the condition never fires -- a receding vehicle has no time-to-collision.
    Both positions and velocities are evaluated in the horizontal plane, the
    same convention :class:`EntityDistanceCondition` uses.

    The target may instead be a **place on the map**, which is what an
    intersection scenario is usually about: time to the stop line, time to the
    conflict point.  A place does not move, so the closing speed is simply the
    source's own speed along the line of sight -- the same expression with the
    target's velocity zero, rather than a second code path.

    By default the range runs between the two actors' locations (their
    origins), as :func:`~.distance_measure.separation` measures centre to
    centre.  *edge_to_edge* measures between the bounding boxes instead: the
    range is the ground-plane distance between the two oriented boxes, the
    Euclidean gap :func:`~.distance_measure.separation` reports with
    ``edge_to_edge=True`` -- each box placed at its own centre, for a CARLA
    box sits at an offset from its actor's origin, a vehicle's about a metre
    forward -- and ``0`` once they touch or overlap.  The closing speed is
    taken along the normal between the boxes' closest points, the direction
    that gap closes along, so the two halves measure one thing: a car
    overtaking another one lane over, on a parallel course, has no time to
    collision, and one cutting in closes at its lateral speed (#4493).
    Subtracting each box's reach along the centre line instead would leave
    the gap between the boxes' shadows on it, which collapses to 0 m for a
    car alongside in the next lane.  Where the boxes overlap there is no such
    normal, and the closing speed falls back to the line between the box
    centres: closing along it, the TTC is 0, a collision; and so it does
    where the closest points single out no normal.  For a pair lined up
    along an axis of both boxes -- one following the other in a lane, head
    on, on a road turned any way on the map -- the normal is the centre line
    and the range the centre distance less the two half lengths.  The
    velocities are the actors' own (``get_velocity``; a walker's measured
    from where it stood when last checked, for CARLA's walker controller
    places its walker and ``get_velocity`` reads 0), not their box centres':
    a turning actor's box centre moves a little faster or slower than its
    origin, which is ignored.  A place has no box, so the range to it is the
    distance from the source's oriented box to the point, and the normal runs
    from the box's closest point to it.  Measuring between
    the boxes matters more here than anywhere else: TTC is compared against a
    handful of seconds, so a vehicle length in the numerator is a large
    fraction of the answer.

    Along the road (the lane frame) *edge_to_edge* takes each box's reach
    along the way the source faces off the distance along the road -- a half
    length, or a half width for one square across; a place has no box --, as
    :class:`~.entity_distance.EntityDistanceCondition` measures between the
    boxes there (#4661), zero while the two overlap.  The closing speed is
    the one along the road, as without it (:meth:`_lane_ttc`, #4665).  Two
    whose centres coincide along the road still have no TTC (``None``), as
    in the entity frame: there is no way along it to close.

    It reads as ``source -> target | TTC | <rule> <value> s``.

    Args:
        source: ``role_name`` of the entity the TTC is measured *from*.
        target: ``role_name`` of the entity the TTC is measured *to*.  Give
            this or *position*, never both.
        position: A place the TTC is measured to, as a Lanelet2, OpenDRIVE or
            CARLA world pose.  Resolved once, in this constructor.
        value: Threshold time in seconds.
        rule: Comparison operator applied to ``ttc`` vs *value*.
        edge_to_edge: Measure between the bounding boxes rather than
            between the actors' locations.  The range is then the gap
            between the two oriented boxes (to a place: from the source's
            box to it), and the closing speed is the relative velocity along
            the normal from the source box's closest point to the target's,
            falling back to the line between the box centres where the boxes
            overlap.  In the lane frame, the distance along the road less
            each box's reach along the way the source faces, over the
            closing speed along the road.  This is OpenSCENARIO's
            ``freespace``.
        tolerance: Tolerance for :attr:`ComparisonRule.EQUAL_TO`.
        coordinate_system: :attr:`~DistanceCoordinateSystem.ENTITY` (default)
            measures the straight line; :attr:`~DistanceCoordinateSystem.LANE`
            measures along the roads that connect the two, a junction's
            connecting roads included.  Both halves of the TTC change frame
            together -- see :meth:`_lane_ttc`.
        label: Human-readable identifier for this condition.

    Raises:
        ValueError: If *tolerance* is negative, if the target is given neither
            way or both ways, or if *coordinate_system* names no member or
            the route frame.  Both target
            spellings would be two answers to one question, and neither
            leaves the condition with nothing to measure to.  All are
            mistakes worth reporting while the scenario is being built
            rather than a condition that never fires, or quietly answers
            something else, during the run.
    """

    # Declared for the static check (docs/typecheck.md).
    _target: Optional[str]
    _coordinate_system: DistanceCoordinateSystem
    _edge_to_edge: bool
    _place: Optional[Vector3]
    _comparison: ScalarComparisonRule
    _velocities: WalkerVelocities

    def __init__(
        self,
        source: Union[EntityRole, str],
        target: Union[EntityRole, str, None] = None,
        value: float = 4.0,
        rule: ComparisonRule = ComparisonRule.LESS_THAN,
        position: Union[Lanelet2Pose, OpenDrivePose, CarlaWorldPose, None] = None,
        edge_to_edge: bool = False,
        tolerance: float = 1e-6,
        coordinate_system: DistanceCoordinateSystem = (DistanceCoordinateSystem.ENTITY),
        *,
        label: str,
    ) -> None:
        # "false" would read as true (#3468).
        edge_to_edge = bool_setting("edge_to_edge", edge_to_edge)
        # A name as text ("LANE") matched no member and measured the entity
        # frame (#3296).
        coordinate_system = enum_setting(
            "coordinate_system", DistanceCoordinateSystem, coordinate_system
        )
        if coordinate_system is DistanceCoordinateSystem.ROUTE:
            raise ValueError(
                "a time to collision is measured in the entity frame or along the road "
                "(LANE); the route frame is an entity distance's"
            )
        if (target is None) == (position is None):
            raise ValueError(
                "a time-to-collision condition measures to an entity or to a "
                "position; give exactly one"
            )
        super().__init__(entity_name=source, label=label)
        # Kept as its string, the one thing every use of it reads.
        self._target = str(target) if target is not None else None
        self._coordinate_system = coordinate_system
        self._edge_to_edge = edge_to_edge
        # Before the place is looked up, so a bad tolerance is refused first.
        self._comparison = ScalarComparisonRule(
            field="ttc", rule=rule, value=value, tolerance=tolerance
        )
        self._place: Optional[Vector3] = None
        if position is not None:
            location = to_carla_location(position)
            self._place = Vector3(location.x, location.y, 0.0)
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

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def failure_category(self) -> Optional[FailureCategory]:
        """Too little time to collision: :attr:`~FailureCategory.SAFETY_MARGIN`."""
        return FailureCategory.SAFETY_MARGIN

    def get_details(self) -> dict[str, Any]:
        details = super().get_details()
        details.update(
            {
                "source": str(self._entity_name),
                "value": self._comparison.value,
                "rule": self._comparison.rule.name,
                "coordinate_system": self._coordinate_system.name,
                "edge_to_edge": self._edge_to_edge,
            }
        )
        if self._target is not None:
            details["target"] = str(self._target)
        if self._place is not None:
            details["target_x"] = self._place.x
            details["target_y"] = self._place.y
        return details

    # ------------------------------------------------------------------
    # Measurement
    # ------------------------------------------------------------------

    def _velocities_of(
        self,
        source: "carla.Actor",
        target: Optional["carla.Actor"],
        elapsed: float,
    ) -> Optional[tuple[Vector3, Vector3]]:
        """The source's and the target's velocities (a place's zero), or
        ``None`` while a walker among them is not measured yet.  Both are
        read either way, so each walker is measured from this tick on."""
        src_read = self._velocities.velocity(source, elapsed)
        tgt_read: Optional[Vector3] = Vector3.zero()
        if target is not None:
            found: "carla.Actor" = target
            tgt_read = self._velocities.velocity(found, elapsed)
        if src_read is None or tgt_read is None:
            return None
        src_vel: Vector3 = src_read
        tgt_vel: Vector3 = tgt_read
        return src_vel, tgt_vel

    def _measure(self, world: "carla.World", elapsed: float = 0.0) -> Optional[float]:
        """Return the source-to-target TTC in seconds (*elapsed* the
        scenario's time, to measure a walker's velocity by).

        Returns ``None`` when either actor is missing, when the two are
        co-located (no direction to close along), or when the pair is not
        closing at all.
        """
        assert self._entity_name is not None  # noqa: S101
        target = None
        if self._target is not None:
            target = find_present_actor_by_role_name(world, self._target)
            if target is None:
                return None
        source = find_actor_by_role_name(world, self._entity_name)
        if source is None:
            return None

        src_loc = source.get_location()
        if target is not None:
            target_location = target.get_location()
            tgt = Vector3(target_location.x, target_location.y, target_location.z)
        else:
            assert self._place is not None  # noqa: S101
            # A place carries no height of its own; the road's is close enough
            # for a projection that only reads s.
            tgt = Vector3(self._place.x, self._place.y, src_loc.z)

        if self._coordinate_system is DistanceCoordinateSystem.LANE:
            moving = self._velocities_of(source, target, elapsed)
            if moving is None:
                return None  # a walker not measured yet
            pair: tuple[Vector3, Vector3] = moving
            src_vel, tgt_vel = pair
            along = along_assigned_route(
                str(self._entity_name),
                actor_id(source),
                (src_loc.x, src_loc.y),
                (tgt.x, tgt.y),
            )
            if along is not None:
                return self._route_ttc(along, src_vel, tgt_vel, source, target)
            return self._lane_ttc(src_loc, tgt, src_vel, tgt_vel, source, target)

        # Edge to edge runs between the box centres, not the origins: a box
        # sits at an offset from its actor's origin, and subtracting its reach
        # from the origin would put the box in the wrong place by that offset
        # (#888).  The same points `separation` measures between.
        src = Vector3(src_loc.x, src_loc.y, src_loc.z)
        if self._edge_to_edge:
            src = _box_centre(source)
            if target is not None:
                tgt = _box_centre(target)

        offset = Vector3(tgt.x - src.x, tgt.y - src.y, 0.0)
        distance = offset.magnitude()
        if distance < _CLOSING_SPEED_EPSILON:
            return None
        direction = offset / distance

        if self._edge_to_edge:
            # The gap between the two oriented boxes, as `separation` measures
            # it (#4493): subtracting each box's reach along the line of sight
            # leaves the gap between their shadows on it, which reads 0 m for
            # a car alongside in the next lane.  A place is a point, not a
            # box.  The gap closes along the normal between the closest
            # points, so that is where the closing speed is read: along the
            # centre line a parallel overtake would close, and a cut-in close
            # slower than its gap does.  Overlapping boxes read 0 m, a
            # collision, and have no such normal; they, and closest points
            # that single out no normal, keep the centre line.
            distance, normal = _gap_and_normal(source, target, src, tgt)
            if normal is not None:
                direction = normal

        # A place does not move, so the closing speed is the source's own
        # speed along the line of sight (edge to edge, along the normal).
        # Written as a zero velocity rather than as a separate branch: the
        # two are the same expression, and a second one would be a second
        # place for the sign to go wrong.
        moving = self._velocities_of(source, target, elapsed)
        if moving is None:
            return None  # a walker not measured yet
        velocities: tuple[Vector3, Vector3] = moving
        src_vel, tgt_vel = velocities
        relative = Vector3(src_vel.x - tgt_vel.x, src_vel.y - tgt_vel.y, 0.0)
        closing_speed = relative.dot(direction)
        if closing_speed <= _CLOSING_SPEED_EPSILON:
            # Receding (or holding station): the TTC is unbounded.
            return None

        return distance / closing_speed

    def _route_ttc(
        self,
        along: AlongRoute,
        src_vel: Vector3,
        tgt_vel: Vector3,
        source: "carla.Actor",
        target: Optional["carla.Actor"],
    ) -> Optional[float]:
        """Return the TTC measured along the route assigned to the source
        (:mod:`~...coordinate.assigned_route`), or ``None``.

        :meth:`_lane_ttc` on the source's route rather than on the chain of
        roads: the distance along it between the two feet over the rate it
        shrinks at (each foot's rate along it,
        :meth:`~...coordinate.assigned_route.AlongRoute.rate`), and with
        *edge_to_edge* each box's reach off the distance, as there.
        """
        separation = abs(along.gap)
        if separation < _CLOSING_SPEED_EPSILON:
            return None
        if self._edge_to_edge:
            yaw = float(source.get_transform().rotation.yaw)
            separation = free_along_road(source, target, separation, yaw)
        closing_speed = along.closing_speed(
            (src_vel.x, src_vel.y), (tgt_vel.x, tgt_vel.y)
        )
        if closing_speed is None or closing_speed <= _CLOSING_SPEED_EPSILON:
            return None
        return separation / closing_speed

    def _lane_ttc(
        self,
        src_loc: "carla.Location",
        tgt_loc: Vector3,
        src_vel: Vector3,
        tgt_vel: Vector3,
        source: Optional["carla.Actor"] = None,
        target: Optional["carla.Actor"] = None,
    ) -> Optional[float]:
        """Return the TTC measured along the road, or ``None``.

        Both halves change frame together, and that is the point.  Reusing the
        straight-line closing speed under a lane-measured gap would count a
        vehicle's cornering as approach and make the TTC short for a reason
        that has nothing to do with the road -- the same silent swap of one
        measure for another that the lane frame exists to remove.

        Otherwise this asks exactly what the entity frame asks, and answers it
        for the same pairs.  The separation is unsigned and which way is
        "towards" comes from where the two are along the road, not from how the
        source is driving, so neither of these is lost:

        * a **stationary** source with something bearing down on it, whose time
          to collision is finite and is the target's approach;
        * a **faster target behind**, which is a rear-end collision.

        Taking the gap from the source's own direction of travel would answer
        ``None`` to both -- a collision measure that goes quiet exactly when a
        collision is coming.

        A place on the map is measured the same way, with a zero velocity: it
        does not move, so the closing speed reduces to the source's own speed
        along the road, which is what "time to the stop line" means on a bend.

        With *edge_to_edge* (and *source*, the source actor, given) the
        distance is taken between the boxes
        (:func:`~.distance_measure.free_along_road`: each box's reach along
        the way *source* faces off it; *target* ``None``, a place, has
        none), and the closing speed is the same one
        along the road: the gap between the boxes shrinks at the rate the
        distance between the centres does.  Boxes that overlap are 0 apart,
        a TTC of 0 while they close; centres that coincide still give
        ``None``, before the boxes are looked at, as in the entity frame.
        """
        source_pose = CarlaWorldPose(x=src_loc.x, y=src_loc.y, z=src_loc.z, yaw=0.0)
        target_pose = CarlaWorldPose(x=tgt_loc.x, y=tgt_loc.y, z=tgt_loc.z, yaw=0.0)

        separation = lane_separation(source_pose, target_pose)
        if separation is None or separation < _CLOSING_SPEED_EPSILON:
            return None
        if self._edge_to_edge and source is not None:
            yaw = float(source.get_transform().rotation.yaw)
            separation = free_along_road(source, target, separation, yaw)

        closing_speed = lane_closing_speed(
            source_pose,
            src_vel.x,
            src_vel.y,
            target_pose,
            tgt_vel.x,
            tgt_vel.y,
        )
        if closing_speed is None or closing_speed <= _CLOSING_SPEED_EPSILON:
            # Receding, or holding station: the TTC is unbounded, which is the
            # same answer the entity frame gives.
            return None

        return separation / closing_speed

    def _target_name(self) -> str:
        """Return how the target reads in a result message."""
        if self._target is not None:
            return f"'{self._target}'"
        assert self._place is not None  # noqa: S101
        return f"({self._place.x:.1f}, {self._place.y:.1f})"

    def _check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """Return a pass result when the TTC satisfies the comparison rule."""
        ttc = self._measure(world, elapsed)
        if ttc is None:
            return None

        if not self._comparison.satisfied(ttc):
            return None

        rule_text = self._comparison.rule.text
        return ScenarioResult(
            passed=True,
            message=(
                f"TTC '{self._entity_name}' -> {self._target_name()}"
                f" ({ttc:.2f} s) {rule_text}"
                f" {self._comparison.value:.2f} s at {elapsed:.2f}s"
            ),
            elapsed_seconds=elapsed,
        )
