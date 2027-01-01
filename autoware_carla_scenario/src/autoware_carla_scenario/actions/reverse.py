"""Reverse a vehicle: back it up along its lane, or along a path, in reverse gear.

:class:`ReverseAction` is a :class:`~._trajectory_run.TrajectoryRun` driven
backwards: the path runs behind the vehicle from where it stands when the
action starts, every vertex of it facing the way the vehicle already faces,
so the run carries the vehicle back without turning it round.  The vehicle is
placed along it (``POSITION`` mode) at the given speed, with the reverse gear
engaged and its reverse lights on, and the run ends once the distance is
covered.  In a scenario document it is the Reverse card (``type: reverse``).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional, Union

from ..action_state import ActionState
from ..conditions.base import BaseCondition
from ..control_domain import ControlDomain, movement_of
from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose
from ..entity.registry import find_pedestrian_entity, find_vehicle_entity
from ..entity_role import EntityRole
from ..kinematics.angle import normalize_angle_deg
from ..number_settings import is_finite
from ..trajectory.model import (
    MapPose,
    RelativeLanePose,
    ResolvedTrajectory,
    Trajectory,
    TrajectoryFollowingMode,
    TrajectoryVertex,
)
from ..utils.vehicles import as_vehicle
from ..value_text import shown
from ._trajectory_run import TrajectoryRun, _entity_actor
from .base import TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["REVERSE_PATH_SOURCES", "ReverseAction", "reverse_path"]

#: Where a Reverse card's path comes from: ``lane`` backs along the lane the
#: vehicle is on, ``vertices`` through map-frame points written out.
REVERSE_PATH_SOURCES: tuple[str, ...] = ("lane", "vertices")

#: How far apart (m) the vertices are that the lane behind the vehicle is
#: followed by: dense enough that a bend is driven round, not cut.
LANE_STEP_M = 1.0

#: How much shorter (m) than the distance a written-out path may be before
#: the run says it ends short of it.
_SHORT_PATH_M = 1e-3


def reverse_path(
    path_source: str = "lane", vertices: Any = None
) -> Optional[list[MapPose]]:
    """The path a Reverse card backs its vehicle through: ``None`` for
    ``lane`` (along the lane behind it), else the ``vertices`` source's
    map-frame points (see
    :func:`~autoware_carla_scenario.trajectory.authoring.parse_vertices`),
    one at least: the path starts where the vehicle is.

    Raises:
        ValueError: On an unknown source, or a ``vertices`` source with no
            vertex or one that does not parse.
    """
    if path_source == "lane":
        return None
    if path_source != "vertices":
        raise ValueError(
            f"reverse: path_source must be one of {list(REVERSE_PATH_SOURCES)}, "
            f"got {path_source!r}"
        )
    from ..trajectory.authoring import parse_vertices  # noqa: PLC0415

    rows = parse_vertices(vertices)
    if not rows:
        raise ValueError(
            "reverse: a vertices path needs at least one vertex to back to"
        )
    return [MapPose(x, y, yaw) for x, y, yaw in rows]


def _positive(name: str, value: float) -> float:
    """*value* as a float, refused unless a finite number above zero."""
    # NaN passes `<= 0.0`; True would read as 1 m or 1 m/s (#2532).
    if isinstance(value, bool) or not is_finite(value) or value <= 0.0:
        raise ValueError(
            f"ReverseAction: {name} must be finite and positive, not {shown(value)}"
        )
    return float(value)


def _stations(distance: float) -> list[float]:
    """How far behind (m) each vertex of a lane path is: every
    :data:`LANE_STEP_M` from 0, and *distance* itself last."""
    count = int(math.floor(distance / LANE_STEP_M + 1e-9))
    stations = [LANE_STEP_M * k for k in range(count + 1)]
    if distance - stations[-1] > 1e-6:
        stations.append(distance)
    return stations


def _direction(resolved: ResolvedTrajectory, first: int, last: int) -> Optional[float]:
    """The direction (CARLA degrees) from point *first* to point *last*, or
    ``None`` if they are the same point."""
    dx = resolved.xs[last] - resolved.xs[first]
    dy = resolved.ys[last] - resolved.ys[first]
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.degrees(math.atan2(dy, dx))


def _facing_back(resolved: ResolvedTrajectory, index: int) -> Optional[float]:
    """The yaw (CARLA degrees) a vehicle backing along *resolved* faces at
    point *index*: away from the way it travels there, half way between the
    segments either side of it."""
    count = len(resolved.xs)
    arriving = _direction(resolved, index - 1, index) if index > 0 else None
    leaving = _direction(resolved, index, index + 1) if index < count - 1 else None
    if arriving is None and leaving is None:
        return None
    if arriving is None or leaving is None:
        travel = arriving if leaving is None else leaving
        assert travel is not None  # noqa: S101 -- one of them is not None
        return normalize_angle_deg(travel + 180.0)
    half = normalize_angle_deg(leaving - arriving) / 2.0
    return normalize_angle_deg(arriving + half + 180.0)


def backward_path(resolved: ResolvedTrajectory, distance: float) -> ResolvedTrajectory:
    """*resolved* made a path to back along, and cut at *distance*.

    A vertex without a yaw of its own faces away from the way the path goes
    there (:func:`_facing_back`), so a vehicle placed along it travels
    backwards, the reverse of what a path without yaws means; a given yaw is
    kept.  The path ends *distance* metres along, or where it ends if that is
    sooner.
    """
    xs = list(resolved.xs)
    ys = list(resolved.ys)
    zs = list(resolved.zs)
    yaws: list[Optional[float]] = []
    for index, yaw in enumerate(resolved.yaws):
        yaws.append(yaw if yaw is not None else _facing_back(resolved, index))
    facing = ResolvedTrajectory(xs=xs, ys=ys, zs=zs, yaws=yaws)
    if facing.length <= distance + 1e-9:
        return facing
    kept = [i for i in range(len(xs)) if facing.point_distance(i) < distance - 1e-9]
    end = facing.at_distance(distance)
    return ResolvedTrajectory(
        xs=[xs[i] for i in kept] + [end.x],
        ys=[ys[i] for i in kept] + [end.y],
        zs=[zs[i] for i in kept] + [end.z],
        yaws=[yaws[i] for i in kept] + [end.yaw],
    )


class ReverseAction(TrajectoryRun):
    """Back a vehicle up for *distance* metres at *speed* m/s, in reverse gear.

    **Path.**  From where the vehicle stands when the action starts, either

    * along the lane it is on (*path* ``None``, the default): back along the
      lane's centreline, through the lanelets that precede it (the lane that
      leads in, as a :class:`~autoware_carla_scenario.RelativeLanePose` with
      a negative ``ds`` goes), keeping the vehicle's own lateral offset from
      the centreline and its heading relative to the lane -- an angled
      vehicle stays as angled to the lane -- a vertex every
      :data:`LANE_STEP_M`, so it follows a bend.  A vehicle facing against
      its lane (a one-way road or aisle, stood the wrong way round) backs
      the way the lane goes.  A lane that ends behind it before *distance*
      is refused when the run starts; or
    * through the map-frame points *path* gives, in order (straight legs
      between them): backing out of a parking space or a driveway onto the
      road.  A point with a ``yaw`` is where the vehicle faces that way
      there (the lane's direction, say, at the last point); one without
      faces away from the way the path goes, and the vehicle turns from its
      own heading towards the next given one along the way.  The points
      are to lie behind the vehicle: a first point ahead of it (its first
      leg within 90 degrees of the way it faces) turns it round, with a
      warning.

    Either way the vehicle keeps facing the way it faced: it travels
    backwards, and does not turn round.  *distance* is measured along the
    path the vehicle takes -- on a lane, along its offset from the
    centreline, not the centreline itself; a path shorter than it ends the
    run at its end, with a warning.

    **Motion.**  The vehicle is placed along the path every tick at *speed*
    (:class:`~._trajectory_run.TrajectoryRun`'s ``POSITION`` mode, as a
    ``position`` routing is), its velocity pointing backwards, with its
    controls in reverse gear -- no throttle, no brake, ``reverse`` set -- and
    its reverse lights (CARLA's ``VehicleLightState.Reverse``) on.  The
    controller behind ``follow`` mode drives forward gear only, so the
    vehicle is not driven backwards on its own powertrain.

    **End.**  The run ends once *distance* is covered: the vehicle stands
    there, its velocity zeroed, on the brake, out of reverse, its reverse
    lights back as they were before the run (off, unless something else had
    them on).  An *until* condition, or another action taking the vehicle
    over, ends it sooner, and the vehicle is stopped and handed back to its
    traffic backend, as a trajectory run's is.

    **Who.**  A vehicle (an ego the traffic backend drives too); a pedestrian
    is refused at run time, with one warning, and an ego driven by its own
    stack (Autoware, a driver policy) is refused as every trajectory run
    refuses it.  Its run then ends at once, moving nothing.

    Args:
        entity_name: ``role_name`` of the vehicle.
        distance: How far to back up (m), > 0.
        speed: How fast (m/s), > 0.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (pre-tick by default).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the vehicle another action
            holds (:attr:`~BaseAction.overrides`).
        until: Ends the run sooner than covering the distance.
        path: The map-frame points to back through (see **Path**); ``None``
            backs along the lane.

    Raises:
        ValueError: A *distance* or *speed* that is not a finite number above
            zero (or is a boolean), or an empty *path*.
    """

    _reverse_distance: float
    _reverse_speed: float
    _path: Optional[list[MapPose]]
    _lit: bool
    # Whether the reverse lights were on before the run lit them: what they
    # are put back to as it ends.
    _reverse_before: bool
    _warned_short: bool
    _warned_ahead: bool
    _start_yaw: float

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        distance: float,
        speed: float,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "reverse",
        once: bool = True,
        overrides: bool = False,
        until: Optional[BaseCondition] = None,
        path: Optional[Sequence[MapPose]] = None,
    ) -> None:
        reverse_distance = _positive("distance", distance)
        reverse_speed = _positive("speed", speed)
        if path is not None and len(path) == 0:
            raise ValueError("ReverseAction: path needs at least one point")
        # A placeholder until the run starts: the path is laid from where the
        # vehicle then stands (_resolve).
        placeholder = Trajectory(
            label,
            [
                TrajectoryVertex(RelativeLanePose(ds=0.0)),
                TrajectoryVertex(RelativeLanePose(ds=-reverse_distance)),
            ],
        )
        super().__init__(
            entity_name,
            placeholder,
            None,
            TrajectoryFollowingMode.POSITION,
            condition=condition,
            timing=timing,
            label=label,
            once=once,
            overrides=overrides,
            until=until,
            speed=reverse_speed,
        )
        self._reverse_distance = reverse_distance
        self._reverse_speed = reverse_speed
        self._path = None if path is None else list(path)
        self._lit = False
        self._reverse_before = False
        self._warned_short = False
        self._warned_ahead = False
        self._start_yaw = 0.0

    @property
    def distance(self) -> float:
        """How far the vehicle backs up (m)."""
        return self._reverse_distance

    @property
    def speed(self) -> float:
        """How fast it backs up (m/s)."""
        return self._reverse_speed

    @property
    def path(self) -> Optional[list[MapPose]]:
        """The map-frame points it backs through; ``None`` along its lane."""
        return None if self._path is None else list(self._path)

    # ------------------------------------------------------------------
    # TrajectoryRun interface
    # ------------------------------------------------------------------

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The vehicle's movement, and its lighting: the reverse lights."""
        name = str(self._entity_name)
        return [*movement_of(name), (name, ControlDomain.LIGHTING)]

    def _control_bits(self, domain: ControlDomain) -> int:
        """Of the lighting, the reverse lights' bit alone; all of the rest."""
        if domain is ControlDomain.LIGHTING:
            return _reverse_bit()
        return super()._control_bits(domain)

    def execute(self, world: "carla.World") -> None:
        """Back the vehicle one tick; a run starting lays its path afresh,
        from where the vehicle now stands."""
        if self.state is ActionState.STANDBY:
            self._resolved = None
            self._warned_short = False
            self._warned_ahead = False
        super().execute(world)

    def _drive_target(self, world: "carla.World") -> None:
        """Back the vehicle the role names; a pedestrian is refused."""
        name = self._entity_name
        if (
            find_vehicle_entity(name) is None
            and find_pedestrian_entity(name) is not None
        ):
            if self._report_unfit():
                logger.warning(
                    "%s: '%s' is a pedestrian, not a vehicle; it cannot "
                    "reverse, and the run ends",
                    self.label,
                    str(name),
                )
            self._finished = True
            return
        super()._drive_target(world)

    def _resolve(
        self, world: "carla.World", actor: Optional["carla.Actor"] = None
    ) -> Optional[ResolvedTrajectory]:
        """The path behind the vehicle, from where it stands, facing the way
        it faces (:func:`backward_path`)."""
        if actor is not None:
            self._trajectory = self._run_trajectory(actor)
        resolved = super()._resolve(world, actor)
        if resolved is None:
            return None
        if self._path is not None:
            self._check_first_leg(resolved)
        backward = backward_path(resolved, self._reverse_distance)
        short = self._reverse_distance - backward.length
        if short > _SHORT_PATH_M and not self._warned_short:
            self._warned_short = True
            logger.warning(
                "%s: the path '%s' backs through is %.2f m long, %.2f m short "
                "of the %g m to reverse; it stops at its end",
                self.label,
                str(self._entity_name),
                backward.length,
                short,
                self._reverse_distance,
            )
        return backward

    def _check_first_leg(self, resolved: ResolvedTrajectory) -> None:
        """Warn, once a run, when the first of the points lies ahead of the
        vehicle: its first leg leaves within 90 degrees of the way the
        vehicle faces, so backing along it turns the vehicle round."""
        leg = _direction(resolved, 0, 1)
        if leg is None or self._warned_ahead:
            return
        off = abs(normalize_angle_deg(leg - self._start_yaw))
        if off >= 90.0:
            return
        self._warned_ahead = True
        logger.warning(
            "%s: the first point '%s' backs to lies ahead of it (its first "
            "leg leaves %.0f degrees from the way it faces): backing there "
            "turns it round; put the points behind it",
            self.label,
            str(self._entity_name),
            off,
        )

    def _run_trajectory(self, actor: "carla.Actor") -> Trajectory:
        """The trajectory this run backs *actor* along, from where it is."""
        here = CarlaWorldPose.from_carla_transform(actor.get_transform())
        self._start_yaw = here.yaw
        if self._path is not None:
            start = CarlaWorldPose(here.x, here.y, here.z, yaw=here.yaw)
            return Trajectory(
                self.label,
                [
                    TrajectoryVertex(start),
                    *(TrajectoryVertex(point) for point in self._path),
                ],
            )
        from ..trajectory.relative_lane import reference_lane_pose_of  # noqa: PLC0415

        lane = reference_lane_pose_of(here)
        # Backwards for the vehicle: against the lane's direction, unless it
        # faces against the lane (a one-way road or aisle it stands on the
        # wrong way round), when backing goes with the lane.
        along = 1.0 if abs(lane.heading) > math.pi / 2.0 else -1.0
        # Past the distance by what a bend can take off a path at the
        # vehicle's offset (half a turn's worth), so the path is cut at the
        # distance along the offset path, not along the centreline.
        reach = self._lane_behind(lane, along, abs(lane.t) * math.pi)
        return Trajectory(
            self.label,
            [
                TrajectoryVertex(
                    RelativeLanePose(
                        ds=along * station, offset=lane.t, yaw=lane.heading
                    )
                )
                for station in _stations(reach)
            ],
        )

    def _lane_behind(self, lane: Lanelet2Pose, along: float, spare: float) -> float:
        """How far (m) along the lane behind the vehicle its path is laid:
        the distance and *spare* metres more, or as far as the lane goes if
        that is less (but not less than the distance).

        Raises:
            ValueError: Saying how far back the lane ends, in which lanelet,
                and how much of ``distance_m`` that leaves uncovered.
        """
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..trajectory.relative_lane import advance_along_lane  # noqa: PLC0415

        manager = MapManager.get_instance()

        def reach(metres: float) -> Optional[int]:
            try:
                lanelet_id, _ = advance_along_lane(
                    manager.lanelet_map,
                    manager.routing_graph,
                    lane.lanelet_id,
                    lane.s,
                    along * metres,
                )
            except ValueError:
                return None
            return lanelet_id

        wanted = self._reverse_distance + spare
        if reach(wanted) is not None:
            return wanted
        low, high = 0.0, wanted
        for _step in range(40):
            middle = (low + high) / 2.0
            if reach(middle) is None:
                high = middle
            else:
                low = middle
        if low >= self._reverse_distance - 1e-6:
            return low
        last = reach(low)
        raise ValueError(
            f"{self.label}: the lane behind '{self._entity_name}' ends "
            f"{low:.2f} m back (in lanelet {last}), "
            f"{self._reverse_distance - low:.2f} m short of distance_m="
            f"{self._reverse_distance:g}: shorten distance_m, or back "
            "through vertices"
        )

    def _advance(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Place the vehicle one tick back along the path, in reverse gear
        with its reverse lights on; at the end, out of reverse, its reverse
        lights as they were."""
        if self._finished:
            return
        super()._advance(world, actor)
        if self._finished:
            # Stopped on the brake by the run (stop_at_end), which leaves
            # reverse off.
            self._light(actor, False)
            return
        import typesafe_carla.carla as carla  # noqa: PLC0415

        as_vehicle(actor).apply_control(
            carla.VehicleControl(throttle=0.0, brake=0.0, steer=0.0, reverse=True)
        )
        self._light(actor, True)

    def _stopped(self, world: "carla.World") -> None:
        """Ended before the distance is covered: the reverse lights as they
        were, and
        the vehicle stopped and handed back (:meth:`TrajectoryRun._stopped`)."""
        if self._lit:
            actor = _entity_actor(str(self._entity_name))
            if actor is not None:
                lit: "carla.Actor" = actor
                try:
                    self._light(lit, False)
                except RuntimeError:
                    pass  # the actor is gone from the world
            self._lit = False
        super()._stopped(world)

    def _light(self, actor: "carla.Actor", on: bool) -> None:
        """Switch *actor*'s reverse lights on, or back to what they were
        before the run lit them; its other lights as they are."""
        vehicle = as_vehicle(actor)
        bit = _reverse_bit()
        state = int(vehicle.get_light_state())
        if on and not self._lit:
            self._reverse_before = bool(state & bit)
        if not on and not self._lit:
            return  # never lit by this run: nothing to put back
        lit = state | bit if on or self._reverse_before else state & ~bit
        if lit != state:
            vehicle.set_light_state(lit)
        self._lit = on


def _reverse_bit() -> int:
    """CARLA's ``VehicleLightState.Reverse`` light bit."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    return int(carla.VehicleLightState.Reverse)
