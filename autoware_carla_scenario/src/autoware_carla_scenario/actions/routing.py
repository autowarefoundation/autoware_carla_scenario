"""Send an entity along a route: through its waypoints, on time, to a goal.

The one action that moves a road user from place to place.  It says *where*
-- a goal, and the waypoints on the way, each of which may carry *when*: an
arrival time or a departure condition -- and the :class:`RoutingMode` says
*who drives*:

* ``driver`` (the default): the entity's own driver.  An Autoware ego is
  given a mission; a vehicle a traffic backend drives (the TrafficManager,
  SUMO) the route as a path to follow
  (:meth:`~autoware_carla_scenario.traffic.driven.BackendDriven.route_to`);
  a pedestrian is walked along its route on the walkable lanelets
  (:meth:`~autoware_carla_scenario.entity.pedestrian_entity.PedestrianEntity.route_to`).
  The legs between waypoints are Lanelet2 routes.  Waypoint times are met by
  speed alone (:mod:`._route_pacing`); an Autoware ego takes no speed, so it
  is only given the route, with a warning that its timing cannot be met.
* ``follow``: the action drives the entity itself, along straight legs
  between the waypoints, with the controller the driver interface uses -- a
  pedestrian is steered along them -- and the waypoints' times kept by that
  controller (:class:`~._trajectory_run.TrajectoryRun`).
* ``position``: the entity is placed on the legs every tick: a kinematic
  replay that keeps the times exactly, whatever the vehicle could do.

**When it runs is the caller's choice, with one hard constraint.**  The ego
needs a goal at least once during initialization: the runner waits for it to
report ready *before* the tick loop starts, and an Autoware ego only becomes
ready once it has localized, routed and engaged, so a first goal delivered from
inside the loop would never arrive.  That one is registered with
:meth:`~autoware_carla_scenario.scenario_base.BaseScenario.register_init`.
Re-routing part-way through a run, or routing another entity once something
has happened, is an ordinary tick-loop action.
"""

from __future__ import annotations

import bisect
import enum
import logging
import math
from typing import TYPE_CHECKING, Optional, Sequence, Union, cast

from ..entity.commanded_speed import command_speed
from ..carla_release import walker_max_speed_mps
from ..conditions.base import BaseCondition
from ..constants import tick_seconds
from ..coordinate import CarlaWorldPose, GroundProjectionConfig, Lanelet2Pose
from ..entity.pedestrian_entity import DEFAULT_WALKING_SPEED_MPS, PedestrianEntity
from ..entity.registry import find_pedestrian_entity, find_vehicle_entity
from ..entity_role import EntityRole
from ..enum_settings import bool_setting, enum_setting
from ..traffic.base import actor_destroyed, entity_actor_gone
from ..traffic.driven import BackendDriven
from ..traffic.final_approach import lane_changes
from ..trajectory.model import (
    ResolvedTrajectory,
    Trajectory,
    TrajectoryFollowingMode,
    TrajectoryTiming,
    TrajectoryVertex,
    shifts_lanes,
)
from ..utils.clearance import HIDDEN_BELOW_M
from ..waypoint_arrival import WaypointArrival
from ._route_pacing import PaceMark, RoutePacer
from ._road_threat import DEFAULT_TURN_BACK_WITHIN_M
from ._trajectory_run import (
    ARRIVAL_TOLERANCE_M,
    TrajectoryRun,
    _assign,
    _entity_actor,
)
from ..control_domain import ControlDomain, movement_of
from .base import TickTiming
from ..number_settings import finite_number_setting, is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from lanelet2.routing import LaneletPath

    from ..driver.control import ControlConfig

logger = logging.getLogger(__name__)

__all__ = ["RoutingAction", "RoutingMode"]

#: Metres between the points of the path a vehicle's route is paced on.
_PACE_STEP_M = 2.0
#: The speed (m/s) a vehicle with no speed limit to read may go at.
_DEFAULT_LIMIT_MPS = 50.0 / 3.6
#: The farthest (m) a pedestrian's written-out waypoint may be from the one
#: before for the waypoints to be walked as written (a recorded walk).
_WALK_AS_WRITTEN_M = 10.0
#: How far (m) off its planned route a vehicle is said to have left it.
_OFF_PATH_M = 8.0
#: Metres between the samples of a track matched to the lanes.
_MATCH_STEP_M = 2.0
#: A speed command that changes less than this (m/s) is not sent again.
_SPEED_RESEND_MPS = 0.05
#: How far (m) off its path an entity may stand for its run to start where
#: it stands, the path's nearest point.
_ON_PATH_M: float = 6.0

#: How near (m) its goal a stop_at_goal vehicle is driven the rest of the way
#: itself, to stop exactly where it is to (:meth:`RoutingAction._finish_exactly`).
_FINISH_M: float = 15.0
#: The spacing (m) of the points it is driven along.
_FINISH_STEP_M: float = 2.0
#: Waypoints further apart (m) than this are joined along the lanes, not
#: straight (_finish_points).
_CHORD_M: float = 4.0
#: How far (m) before such a change a stop_at_goal vehicle is driven itself.
_BEFORE_LANE_CHANGE_M: float = 5.0
#: A waypoint this far (m) off its lanes' middle leaves them; and how far
#: before its goal (m) one may, for it to be driven itself from before.
_OFF_LANE_M: float = 0.75
_OFF_LANE_WITHIN_M: float = 40.0


def _finish_points(
    written: ResolvedTrajectory,
    planned: Optional[ResolvedTrajectory],
    x: float,
    y: float,
) -> list[tuple[float, float, float]]:
    """The points, every :data:`_FINISH_STEP_M` m from ``(x, y)``, a
    stop_at_goal vehicle drives the rest of its route along (its goal not
    among them): its trajectory as written -- off its lanes' middle as the
    recording was (vehicle_96, moved over early to pass vehicle_88) -- but
    where two of its waypoints are more than :data:`_CHORD_M` apart, along
    its lanes (*planned*) between them, moved over from how far off them the
    one lies to how far the other does: straight, the line cut the corner its
    lanes turn (vehicle_41, onto the kerb)."""
    out: list[tuple[float, float, float]] = []
    here = written.project(x, y)
    # Every point it resolved to, the ones following its lanes included.
    marks = [written.point_distance(i) for i in range(len(written.xs))]
    along = here + _FINISH_STEP_M
    # Where along its lanes each waypoint lies, walked once from the lanes'
    # start.
    on_lanes: list[float] = []
    if planned is not None:
        on_lanes = _along_path(planned, written)
    while along < written.length:
        index = max(bisect.bisect_right(marks, along) - 1, 0)
        index = min(index, len(marks) - 2)
        span = marks[index + 1] - marks[index]
        sample = written.at_distance(along)
        if planned is None or span <= _CHORD_M:
            out.append((sample.x, sample.y, sample.z))
            along += _FINISH_STEP_M
            continue
        lanes: ResolvedTrajectory = planned
        ax, ay = written.xs[index], written.ys[index]
        bx, by = written.xs[index + 1], written.ys[index + 1]
        a_s = on_lanes[index]
        b_s = on_lanes[index + 1]
        share = (along - marks[index]) / span
        on = a_s + (b_s - a_s) * share
        side = (
            _side(lanes, a_s, ax, ay) * (1.0 - share)
            + _side(lanes, b_s, bx, by) * share
        )
        px, py, pz = _beside(lanes, on, side)
        out.append((px, py, pz))
        along += _FINISH_STEP_M
    return out


def _kerb_free(
    world: "carla.World",
    actor: "carla.Actor",
    points: list[tuple[float, float, float]],
    x: float,
    y: float,
) -> list[tuple[float, float, float]]:
    """*points* -- *actor*'s path from ``(x, y)`` -- moved off the sidewalks
    its corners would stand on (:func:`~..utils.clearance.off_the_kerb`), as
    they are with no map to look at."""
    from ..coordinate.map_manager import run_carla_map  # noqa: PLC0415
    from ..utils.clearance import off_the_kerb  # noqa: PLC0415

    try:
        carla_map = run_carla_map(world)
    except (AttributeError, RuntimeError):
        return points
    extent = actor.bounding_box.extent
    return off_the_kerb(carla_map, points, float(extent.x), float(extent.y), x, y)


def _direction(path: ResolvedTrajectory, s: float) -> tuple[float, float]:
    """The unit direction of *path* at *s*; ``(0, 0)`` where it has none."""
    ahead = path.at_distance(min(s + 0.5, path.length))
    behind = path.at_distance(max(s - 0.5, 0.0))
    hx, hy = ahead.x - behind.x, ahead.y - behind.y
    norm = math.hypot(hx, hy)
    if norm < 1e-6:
        return 0.0, 0.0
    return hx / norm, hy / norm


def _side(path: ResolvedTrajectory, s: float, x: float, y: float) -> float:
    """How far (m) ``(x, y)`` lies right of *path* at *s* (negative: left).

    Right, not left: CARLA's frame is left-handed (+y is 90 degrees clockwise
    of +x), so the cross product of the heading and the offset is positive to
    the right."""
    at = path.at_distance(s)
    hx, hy = _direction(path, s)
    return hx * (y - at.y) - hy * (x - at.x)


def _beside(
    path: ResolvedTrajectory, s: float, side: float
) -> tuple[float, float, float]:
    """The point *side* m right of *path* at *s* (negative: left), in CARLA's
    left-handed frame, as :func:`_side` measures it."""
    at = path.at_distance(s)
    hx, hy = _direction(path, s)
    return at.x - hy * side, at.y + hx * side, at.z


def _finish_from(
    path: ResolvedTrajectory,
    written: Optional[ResolvedTrajectory] = None,
    change_within: Optional[float] = None,
) -> float:
    """How far (m) before *path*'s end a stop_at_goal vehicle is driven the
    rest of the way itself: :data:`_FINISH_M`, or from before the route's last
    change to the lane beside -- which its driver, keeping to its lane, would
    leave to the last metres (vehicle_134, crossing behind a lorry) -- when
    that is no more than *change_within* m (``None``: any distance) before
    the end: a route to a goal, planned on the lanes, changes lanes wherever
    the lanes do, and its driver makes a change far from the goal itself."""
    changes = lane_changes(list(path.xs), list(path.ys))
    last = changes[-1][0] if changes else -1
    finish = _FINISH_M
    if last >= 0:
        left = path.length - path.point_distance(last)
        near = True
        if change_within is not None:
            within: float = change_within
            near = left <= within
        if near:
            finish = max(finish, left + _BEFORE_LANE_CHANGE_M)
    if written is not None:
        # And from before where its trajectory as written leaves its lanes'
        # middle (vehicle_96, moved over early to pass a bus's corner, which
        # its driver -- keeping to the middle -- ran into): the first such
        # waypoint within _OFF_LANE_WITHIN_M of the goal, however many lie
        # off the middle before it (a recording starting at the kerb).
        off = _leaves_lanes(path, written, path.length - _OFF_LANE_WITHIN_M)
        if off is not None:
            finish = max(finish, path.length - off + _BEFORE_LANE_CHANGE_M)
    return finish


def _leaves_lanes(
    path: ResolvedTrajectory, written: ResolvedTrajectory, from_s: float = 0.0
) -> Optional[float]:
    """How far (m) along *path* the first of *written*'s waypoints more than
    :data:`_OFF_LANE_M` off it lies, of those projecting at or past *from_s*
    m along it, or ``None``.  Every waypoint still moves the projection on,
    so one before *from_s* keeps the next from snapping back."""
    for at, x, y in zip(_along_path(path, written), written.xs, written.ys):
        if at >= from_s and abs(_side(path, at, x, y)) > _OFF_LANE_M:
            return at
    return None


def _along_path(path: ResolvedTrajectory, written: ResolvedTrajectory) -> list[float]:
    """How far (m) along *path* each of *written*'s waypoints lies, each
    looked for on from the one before -- so a path passing the same place
    twice answers with the pass the waypoints are on -- as far as the
    straight line from it could take the path (as
    :meth:`RoutingAction._start_pacing` does): waypoints far apart are found
    at their own place, not short of it (#3325)."""
    out: list[float] = []
    near = 0.0
    previous_x, previous_y = path.xs[0], path.ys[0]
    for x, y in zip(written.xs, written.ys):
        window = math.hypot(x - previous_x, y - previous_y) * 2.0 + 30.0
        near = path.project(x, y, near=near, window=window)
        previous_x, previous_y = x, y
        out.append(near)
    return out


class RoutingMode(enum.Enum):
    """Who moves the entity along its route (see :mod:`.routing`)."""

    #: The entity's own driver: TrafficManager / SUMO, the pedestrian route
    #: walker, Autoware; legs between waypoints routed on the Lanelet2 map.
    DRIVER = "driver"
    #: The action's own controller, along straight legs between waypoints.
    FOLLOW = "follow"
    #: Placed on the straight legs every tick (a kinematic replay).
    POSITION = "position"


class RoutingAction(TrajectoryRun):
    """Send an entity through waypoints to a goal (see :mod:`.routing`).

    Names the entity rather than holding it, as every other action does: the
    lookup happens when the action runs, so an NPC registered during ``setup()``
    or an ego swapped in after the action was built is still found.

    **The route** is either a *goal* with Lanelet2 *waypoints* -- the
    destination an ego is given -- or a *trajectory*, whose vertices are the
    waypoints and whose last vertex is the goal: map poses, Lanelet2 poses,
    poses relative to an entity's lane or to the scenario's route, each with
    an optional departure condition (:class:`~autoware_carla_scenario.TrajectoryVertex`):
    a ``TrajectoryTimeCondition`` is the waypoint's arrival time (on the
    clock *time_reference* sets; ignored without one), any other condition
    is waited for before the entity goes on.

    It routes an entity already in the scene: one spawned out of the world
    is brought in by a :class:`~.spawn.SpawnAction` first (the routing card
    triggered on the spawn card completing).  Only a ``driver`` run starts
    where the entity stands, at the nearest point of its path within
    :data:`_ON_PATH_M` (past *initial_distance_offset*): a spawn moved along
    its lane to a clear spot starts its route there.  ``follow`` and
    ``position`` keep the trajectory's clock instead: on an absolute
    *time_reference* the entity is placed at (or driven to keep) its pose for
    the current time, so one whose spawn was held back joins its track part
    way; on a relative one the clock starts when the run does.

    **In ``driver`` mode** the route starts where the entity is and goes
    through every vertex after it.  With nothing to time it is handed over once and the run
    ends at once for a vehicle; a pedestrian's run ends when it arrives.  A
    route with times or conditions keeps running until the entity reaches
    the goal, the action setting its driver's speed every tick.  ``follow``
    and ``position`` move the entity along the trajectory itself, its first
    vertex the start, until it reaches the end (see
    :class:`~._trajectory_run.TrajectoryRun` for waypoint conditions and
    the end of a run).

    Every mode logs when each timed waypoint was reached against when it was
    due (:meth:`take_waypoint_arrivals`, the trajectory log's
    ``waypoint_arrival`` records).

    Args:
        entity_name: Role name of the entity to route.
        goal: Lanelet2 pose the entity is routed to; or give *trajectory*.
        condition: Condition gating the action.
        timing: Which tick phase to run on, when registered on the loop.
        label: Action label.
        once: Whether the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).
        initial_pose: CARLA world pose the entity is expected to start at, used
            to initialize localization (``driver`` mode).  ``None`` reads the
            attached actor instead.
        ground_projection: Settings used to snap the goal to the road surface.
        waypoints: Lanelet2 poses the route passes through, with *goal*.
        walking_speed: How fast a pedestrian walks the route in ``driver``
            mode where *speed* does not say, in m/s.
        turn_back_ttc_s: For a pedestrian stepped over a road stretch: a
            vehicle at most this (s) from it, along the road, is a threat --
            it waits at the kerb for it, and turns back from it within
            *turn_back_within_m* of the kerb.  ``None`` (default): not by time
            to collision.  The names, meanings and test of
            :class:`~.walk_straight.WalkStraightAction`'s.
        turn_back_distance_m: Likewise, a vehicle at most this far (m) along
            the road.  ``None`` (default): not by distance.  With neither, a
            pedestrian waits at the kerb only for the light.
        turn_back_within_m: How far onto the road, from the kerb, it may be
            and still turn back (m).  Across a road narrower than that it
            turns back no more, unless more road starts within it ahead (at
            most 30 m): on a median, it may turn back to the median.
        cross_factor: The probability (0..1) that a pedestrian walked by
            CARLA's walker controller (``driver`` mode, a map with a
            navigation mesh) may cross a road away from a crossing: 1 for a
            recorded walk that did, 0 keeps it to crossings; ``None`` is
            CARLA's default (0).  Beside *walking_speed*: both are how this
            pedestrian walks this route.
        trajectory: The waypoints, the last one the goal, instead of *goal*
            and *waypoints*.
        mode: Who moves the entity (:class:`RoutingMode`); a route to a
            *goal* is ``driver`` only.
        time_reference: How the waypoints' times map onto the scenario clock;
            ``None`` ignores them.
        initial_distance_offset: Start this many metres along the trajectory
            (a *trajectory* only: a goal's stops are no way to start along).
        until: Overrides what ends the run.  A ``follow`` or ``position``
            run it ends before the end of the trajectory stops the entity and
            gives a vehicle back to its driver, as an override does.
        control_config: Gains for ``follow`` mode.
        speed: The speed (m/s) the entity goes at where no time paces it;
            ``None`` takes its own (``follow``/``position``: the speed it has
            when the run starts; ``driver``: its driver's).
        stop_at_end: Brake a vehicle to a stop where a ``follow`` or
            ``position`` run ends (default; ``follow``: on its own brakes,
            a little past the end, the run ending once it is at rest, no
            harder than *end_deceleration*).
        end_deceleration: ``follow``: the hardest (m/s², > 0) a vehicle
            is braked at to its stop at the end -- the scenario's bound for
            its kind of road user, which a declarative scenario gives it
            (``<kind>_decel_max_mps2``); ``None`` (default) brakes it on
            full brake (see :class:`~._trajectory_run.TrajectoryRun`).
        stop_for_walkers: In ``follow`` mode, brake a vehicle for a walker
            in its way, as the TrafficManager would (default); ``False``
            drives it on along its route whatever is in its way (a test's
            driving robot, run into its target on purpose).
        stop_at_goal: In ``driver`` mode, stop a vehicle where its route ends
            and hold it there (its driver asked for no speed) rather than let
            its driver drive on (the default) at its own speed or at the
            speed it was last sent: *speed* for an untimed route to a goal,
            sent as the run starts; for a route followed to its end, paced
            or given *speed*, the cruise speed sent on arrival (the speed
            limit there, or *speed* if lower).  With it, a road user
            replayed from a recording waits where it was last seen going.
            A route to a goal is then followed to its end, as a timed one is:
            the run goes on until the vehicle arrives.  For an externally
            driven ego nothing is held: its stack stops it, and the run only
            watches for its arrival.
        initial_speed: ``follow``/``position``, with *acceleration*: the
            speed (m/s) the run's pace ramps from; ``None`` (default) takes
            the speed the entity has when the run starts.
        acceleration: ``follow``/``position``, a route with no waypoint
            times or conditions: ramp the pace from *initial_speed* to
            *speed* at this rate (m/s², > 0), up or down, instead of going
            at *speed* from the start (``None``, the default).  A
            :class:`~.follow_speed.FollowSpeedAction` changes the pace of
            such a run later (see :class:`~._trajectory_run.TrajectoryRun`,
            **Speed profile**).
        lane_offset_m: In ``driver`` mode, the lateral offset (m, left of the
            lane centre: acs's ``t``, positive left) the entity's driver keeps
            while it drives the route, as a scenario_simulator_v2 NPC spawned
            with a lane offset keeps it along its route (a bicycle near the
            road's edge).  Given to the backend
            (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.set_lane_offset`)
            just before the route, and kept after the route ends, as
            scenario_simulator_v2 keeps it.  ``None`` (default) leaves the
            driver's offset as it is.  Not for an externally driven ego, whose
            stack keeps its own place in the lane, nor a pedestrian, which
            walks its own way (both warned of and left as they are).

    Raises:
        ValueError: Without a goal or a trajectory, with both, with
            waypoints beside a trajectory, a goal with a mode other than
            ``driver`` or a positive *initial_distance_offset*, a walking
            speed that is a boolean or not finite and positive, a *speed* or
            turn-back threshold that is negative or not finite (or, a
            turn-back one, a boolean), an *acceleration* or *initial_speed*
            in ``driver`` mode, a *lane_offset_m* that is not a finite number
            (a boolean included), or given in a mode other than ``driver``, a
            *cross_factor* that is a boolean or outside 0..1, a *mode* that
            names no :class:`RoutingMode`, a lane shift
            (:attr:`~autoware_carla_scenario.trajectory.RouteLanePose.lateral_speed`)
            in ``driver`` mode, or what
            :class:`~._trajectory_run.TrajectoryRun` refuses.
    """

    _stop_at_goal: bool
    _lane_offset_m: Optional[float]
    _finishing: bool
    _finish_m: Optional[float]
    _goal: Optional[Lanelet2Pose]
    _from_where_it_stands: bool
    _initial_pose: Optional[CarlaWorldPose]
    _ground_projection: Optional[GroundProjectionConfig]
    _waypoints: tuple[Lanelet2Pose, ...]
    _walking_speed: float
    _cross_factor: Optional[float]
    _turn_back_ttc_s: Optional[float]
    _turn_back_distance_m: Optional[float]
    _turn_back_within_m: float
    _mode: RoutingMode
    _walking: bool
    _stepping: bool
    _pacer: Optional[RoutePacer]
    _path: Optional[ResolvedTrajectory]
    _here: float
    _sent: float
    _arrivals: list[WaypointArrival]
    _stop_vertices: list[int]
    _mark_points: list[tuple[int, float, float]]
    _mark_lanes: list[tuple[int, Lanelet2Pose]]
    _start_pose: Optional[CarlaWorldPose]
    _warned_off: bool
    _route_start: Optional[Lanelet2Pose]
    _route_held: bool
    _until_given: bool
    _external: bool

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        goal: Optional[Lanelet2Pose] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "routing",
        once: bool = True,
        overrides: bool = False,
        initial_pose: Optional[CarlaWorldPose] = None,
        ground_projection: Optional[GroundProjectionConfig] = None,
        waypoints: Sequence[Lanelet2Pose] = (),
        walking_speed: float = DEFAULT_WALKING_SPEED_MPS,
        cross_factor: Optional[float] = None,
        turn_back_ttc_s: Optional[float] = None,
        turn_back_distance_m: Optional[float] = None,
        turn_back_within_m: float = DEFAULT_TURN_BACK_WITHIN_M,
        trajectory: Optional[Trajectory] = None,
        mode: RoutingMode = RoutingMode.DRIVER,
        time_reference: Optional[TrajectoryTiming] = None,
        initial_distance_offset: float = 0.0,
        until: Optional[BaseCondition] = None,
        control_config: Optional["ControlConfig"] = None,
        speed: Optional[float] = None,
        stop_at_end: bool = True,
        stop_at_goal: bool = False,
        initial_speed: Optional[float] = None,
        acceleration: Optional[float] = None,
        stop_for_walkers: bool = True,
        lane_offset_m: Optional[float] = None,
        end_deceleration: Optional[float] = None,
    ) -> None:
        # A name as text ("POSITION") is not DRIVER and matched no mode (#3296).
        mode = enum_setting("mode", RoutingMode, mode)
        # NaN passes `< 0.0` and would never trigger a turn back; ``None`` is
        # how a threshold is off.  A boolean speed is refused too: True would
        # be read as 1 m/s (#2532).
        if (
            isinstance(walking_speed, bool)
            or not is_finite(walking_speed)
            or walking_speed <= 0.0
        ):
            raise ValueError(
                f"walking_speed must be finite and positive, not {shown(walking_speed)}"
            )
        # A boolean turn-back threshold would read as 0 or 1, too (#2597).
        if turn_back_ttc_s is not None and (
            isinstance(turn_back_ttc_s, bool)
            or not is_finite(turn_back_ttc_s)
            or turn_back_ttc_s < 0.0
        ):
            raise ValueError(
                "turn_back_ttc_s must be finite and not negative, "
                f"not {shown(turn_back_ttc_s)}"
            )
        if turn_back_distance_m is not None and (
            isinstance(turn_back_distance_m, bool)
            or not is_finite(turn_back_distance_m)
            or turn_back_distance_m < 0.0
        ):
            raise ValueError(
                "turn_back_distance_m must be finite and not negative, "
                f"not {shown(turn_back_distance_m)}"
            )
        if (
            isinstance(turn_back_within_m, bool)
            or not is_finite(turn_back_within_m)
            or turn_back_within_m < 0.0
        ):
            raise ValueError(
                "turn_back_within_m must be finite and not negative, "
                f"not {shown(turn_back_within_m)}"
            )
        if cross_factor is not None:
            share: float = cross_factor
            if isinstance(cross_factor, bool) or not 0.0 <= share <= 1.0:
                raise ValueError("cross_factor is a probability, 0 to 1")
        if (goal is None) == (trajectory is None):
            raise ValueError(
                f"{label}: give a route a goal (with its waypoints) or a "
                "trajectory, one of the two"
            )
        if goal is not None and mode is not RoutingMode.DRIVER:
            # A goal is a destination for the entity's driver to route to:
            # the trajectory standing for it is only its stops, with no legs
            # between them for a controller to follow or a pose to place.
            raise ValueError(
                f"{label}: a route to a goal is driven by the entity's driver; "
                "write the waypoints out as a trajectory to follow or place it "
                "along, or choose driver mode"
            )
        if goal is not None and initial_distance_offset > 0.0:
            # Refused rather than ignored, as the validator refuses it: the
            # stops stand for no distance along a way, so an offset would drop
            # them all and the run would end without routing anywhere.
            raise ValueError(
                f"{label}: a route to a goal has no trajectory to start along; "
                "give initial_distance_offset only with a trajectory"
            )
        if mode is RoutingMode.DRIVER and (
            acceleration is not None or initial_speed is not None
        ):
            # Its driver keeps its own acceleration: the action sets a
            # target speed, which it may reach however it likes.
            raise ValueError(
                f"{label}: a speed profile (acceleration, initial_speed) is "
                "followed in follow or position mode; driver mode sets its "
                "driver's target speed only"
            )
        if (
            mode is RoutingMode.DRIVER
            and trajectory is not None
            and any(shifts_lanes(vertex.position) for vertex in trajectory.vertices)
        ):
            # Its driver changes lanes its own way: the shift's path is for
            # a run that follows or places the entity on it.
            raise ValueError(
                f"{label}: a lane shift (lateral_speed, lateral_acceleration) "
                "is drawn for an entity that follows or is placed along the "
                "trajectory; in driver mode its driver changes lanes its own "
                "way: choose follow or position mode, or drop the lateral bounds"
            )
        kept_offset: Optional[float] = None
        if lane_offset_m is not None:
            # A boolean, a string or a NaN would be kept as no offset meant.
            kept_offset = finite_number_setting("lane_offset_m", lane_offset_m)
            if mode is not RoutingMode.DRIVER:
                # follow/position put the entity on the trajectory itself:
                # its offset is the trajectory's to say.
                raise ValueError(
                    f"{label}: lane_offset_m is kept by the entity's driver "
                    "(driver mode); in follow or position mode the trajectory "
                    "itself says where in the lane it goes"
                )
        stops = tuple(waypoints)
        route: Trajectory = _goal_route(label, stops, goal, trajectory)
        if trajectory is not None and stops:
            raise ValueError(
                f"{label}: a trajectory's vertices are its waypoints; give no "
                "waypoints beside it"
            )
        following = TrajectoryFollowingMode.FOLLOW
        if mode is RoutingMode.POSITION:
            following = TrajectoryFollowingMode.POSITION
        super().__init__(
            entity_name,
            route,
            time_reference,
            following,
            initial_distance_offset,
            condition,
            timing,
            label=label,
            once=once,
            overrides=overrides,
            until=until,
            control_config=control_config,
            speed=speed,
            stop_at_end=stop_at_end,
            initial_speed=initial_speed,
            acceleration=acceleration,
            stop_for_walkers=stop_for_walkers,
            end_deceleration=end_deceleration,
        )
        self._goal = goal
        self._stop_at_goal = bool_setting("stop_at_goal", stop_at_goal)
        self._lane_offset_m = kept_offset
        self._until_given = until is not None
        self._finishing = False
        self._finish_m = None
        self._from_where_it_stands = False
        self._initial_pose = initial_pose
        self._ground_projection = ground_projection
        self._waypoints = stops
        self._walking_speed = float(walking_speed)
        self._cross_factor = cross_factor
        self._turn_back_ttc_s = turn_back_ttc_s
        self._turn_back_distance_m = turn_back_distance_m
        self._turn_back_within_m = float(turn_back_within_m)
        self._mode = mode
        self._walking = False
        self._stepping = False
        self._route_held = False
        self._pacer = None
        self._path = None
        self._here = 0.0
        self._sent = -1.0
        self._arrivals = []
        self._stop_vertices = []
        self._mark_points = []
        self._mark_lanes = []
        self._start_pose = None
        self._warned_off = False
        self._route_start = None
        self._external = False

    def reset(self) -> None:
        """Forget the earlier runs' routes (:meth:`TrajectoryRun.reset`)."""
        super().reset()
        self._clear_run()
        self._arrivals = []
        self._stop_vertices = []
        self._mark_points = []
        self._mark_lanes = []
        self._start_pose = None
        self._route_held = False

    def _clear_run(self) -> None:
        """Forget the last run's progress, as a new run starts: by
        :meth:`reset` between scenario runs and by :meth:`execute` between
        the runs of a repeating (``once=False``) action.  Its arrivals not
        taken yet are kept apart, by :meth:`_keep`."""
        # Raised to where the entity stood when a run began (_begin_route):
        # the next run starts from the offset given, not from that.
        self._initial_distance_offset = self._given_offset
        self._finishing = False
        self._finish_m = None
        self._from_where_it_stands = False
        self._walking = False
        self._stepping = False
        self._pacer = None
        self._path = None
        self._here = 0.0
        self._sent = -1.0
        self._warned_off = False
        self._route_start = None
        self._external = False

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Step the run (:meth:`TrajectoryRun.tick`); a pedestrian's walk that
        the run's ``until`` condition ended before it arrived is stopped."""
        from ..action_state import ActionState  # noqa: PLC0415

        super().tick(world, elapsed)
        if self._walking and self.state is ActionState.END_TRANSITION:
            self._stop_walk()

    def _stopped(self, world: "carla.World") -> None:
        """Overridden mid-run: the pedestrian's walk is stopped, and CARLA's
        walker controller with it, as on arrival; an entity a ``follow`` or
        ``position`` run took from its driver is stopped and given back
        (:meth:`TrajectoryRun._stopped`)."""
        self._stop_walk()
        self._end_route(world)
        TrajectoryRun._stopped(self, world)

    def close(self) -> None:
        """Stop a pedestrian's walk the run ends in the middle of, end a
        vehicle's route it ends in the middle of (:meth:`_end_route`), and
        close the conditions (:meth:`TrajectoryRun.close`)."""
        self._stop_walk()
        self._end_route_at_close()
        # Named, not super(), as _stopped is.
        TrajectoryRun.close(self)

    def _stop_walk(self) -> None:
        """Stop the walk this action's ``driver`` run gave a pedestrian, if it
        is still being walked (:meth:`PedestrianEntity.stop_walk`)."""
        if not self._walking:
            return
        self._walking = False
        self._stepping = False
        pedestrian = find_pedestrian_entity(self._entity_name)
        if pedestrian is not None:
            walker: PedestrianEntity = pedestrian
            walker.stop_walk()

    def _end_route_at_close(self) -> None:
        """:meth:`_end_route` from :meth:`close`, which is given no world:
        the vehicle's own."""
        if not self._route_held:
            return
        actor = _entity_actor(str(self._entity_name))
        if actor is None:
            self._route_held = False
            return
        found: "carla.Actor" = actor
        try:
            world = found.get_world()
        except RuntimeError:
            self._route_held = False
            return  # the actor is gone from the world
        self._end_route(world)

    def _end_route(self, world: "carla.World") -> None:
        """End the route this action's ``driver`` run gave a vehicle and
        watched (:meth:`BackendDriven.end_route`), once: it arrived, or the
        run was stopped, overridden or closed before it did.  Its backend
        gives back what the route changed -- its own lane changes -- as the
        run's settings say."""
        if not self._route_held:
            return
        self._route_held = False
        vehicle = find_vehicle_entity(self._entity_name)
        if vehicle is None:
            return
        driven: BackendDriven = vehicle
        try:
            driven.end_route(world)
        except RuntimeError:
            pass  # the actor is gone from the world

    # ------------------------------------------------------------------
    # Public state
    # ------------------------------------------------------------------

    @property
    def waypoints(self) -> tuple[Lanelet2Pose, ...]:
        """The Lanelet2 poses the route given with a goal passes through."""
        return self._waypoints

    @property
    def goal(self) -> Optional[Lanelet2Pose]:
        """The Lanelet2 pose the entity is routed to; ``None`` for a trajectory."""
        return self._goal

    @property
    def entity_name(self) -> Union[EntityRole, str]:
        """Role name of the entity this routes."""
        return self._entity_name

    @property
    def mode(self) -> RoutingMode:
        """Who moves the entity."""
        return self._mode

    @property
    def walking(self) -> bool:
        """Whether a pedestrian this routed in ``driver`` mode is still walking."""
        return self._walking

    @property
    def needs_tick_loop(self) -> bool:
        """Anything but a vehicle handed an untimed route keeps acting; a
        vehicle to stop at its goal is watched until it arrives there.  A run
        given an *until* waits on it, which only the tick loop asks again:
        left in the initialization phase it would stay running with nothing
        to end it (#2687).  So does a route on a vehicle declared but not
        spawned yet (``pending``), which waits for its actor (#4130); read
        when the action is registered, after the entities are declared."""
        if self._mode is not RoutingMode.DRIVER:
            return True
        if self._until_given:
            return True
        if self._goal is None:
            return True  # a route written out is followed to its end
        if self._timed() or self._stop_at_goal:
            return True
        if self._vehicle_pending():
            # Waited for until a spawn brings it in (_begin_route), which
            # only the tick loop asks again (#4130).  Read at registration
            # (register_init), when a hidden entity is pending already.
            return True
        return self._walks_pedestrian()

    def _vehicle_pending(self) -> bool:
        """Whether the entity is a vehicle declared but not spawned yet
        (``spawn.hidden``: ``pending``)."""
        vehicle = find_vehicle_entity(self._entity_name)
        return vehicle is not None and bool(getattr(vehicle, "pending", False))

    def _walks_pedestrian(self) -> bool:
        """Whether the entity is a pedestrian, which ``driver`` mode walks."""
        return (
            find_vehicle_entity(self._entity_name) is None
            and find_pedestrian_entity(self._entity_name) is not None
        )

    def take_waypoint_arrivals(self) -> list[WaypointArrival]:
        """The timed waypoints reached since the last call, for the run's log."""
        arrivals = self._arrivals
        self._arrivals = []
        pacer = self._pacer
        if pacer is not None:
            paced: RoutePacer = pacer
            arrivals.extend(paced.take_arrivals())
        return arrivals

    # ------------------------------------------------------------------
    # BaseAction / TrajectoryRun interface
    # ------------------------------------------------------------------

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """``follow``/``position``: the entity's movement.  ``driver``: its
        lateral domain (the route its driver takes), and its longitudinal one
        too where the action sets the pace -- a speed, a timed waypoint, a
        stop at the goal -- or walks a pedestrian."""
        entity = str(self._entity_name)
        if (
            self._mode is not RoutingMode.DRIVER
            or self._given_speed is not None
            or self._stop_at_goal
            or self._timed()
            or self._walks_pedestrian()
        ):
            return movement_of(entity)
        return [(entity, ControlDomain.LATERAL)]

    def _reissues_by_default(self) -> bool:
        """``follow``/``position`` move the entity every tick; ``driver`` mode
        while it paces or walks the entity, and until its run has begun: one
        that could not begin on its trigger's tick (waiting for where it
        appears to clear, for its actor or its references) tries again on
        the next."""
        if self._mode is not RoutingMode.DRIVER:
            return True
        return self._stepping or not self._begun

    def execute(self, world: "carla.World") -> None:
        """Route the entity, or move it one tick along its route."""
        from ..action_state import ActionState  # noqa: PLC0415

        if self.state is ActionState.STANDBY:
            self._keep(self._pacer)
            self._clear_run()
        super().execute(world)

    def _drive_target(self, world: "carla.World") -> None:
        """Move what this action drives one tick, as its mode says."""
        if self._mode is not RoutingMode.DRIVER:
            super()._drive_target(world)
            self._observe_run()
            return
        vehicle = find_vehicle_entity(self._entity_name)
        if vehicle is not None:
            driven: BackendDriven = vehicle
            self._drive_route(world, driven)
            return
        pedestrian = find_pedestrian_entity(self._entity_name)
        if pedestrian is None:
            self._stepping = False
            self._walking = False
            self._entity_absent()
            return
        walker: PedestrianEntity = pedestrian
        self._walk_route(world, walker)

    def _retime_path(
        self, target_speed: float, rate: float, at: float, delay: float = 0.0
    ) -> str:
        """Change the pace of a ``follow``/``position`` run under way
        (:meth:`TrajectoryRun._retime_path`); a ``driver`` run's pace is its
        driver's, set by a target speed, and is not retimed."""
        if self._mode is RoutingMode.DRIVER:
            return (
                f"{self.label} hands the route to the entity's driver "
                "(driver mode), which keeps its own pace; use follow or "
                "position mode"
            )
        # Named, not super(), as _stopped is.
        return TrajectoryRun._retime_path(self, target_speed, rate, at, delay)

    def _path_position(
        self, x: float, y: float, at: float
    ) -> Optional[tuple[float, float, float]]:
        """Where a ``follow``/``position`` run has its entity on its path
        (:meth:`TrajectoryRun._path_position`); ``None`` in ``driver`` mode,
        whose driver keeps its own place on the route."""
        if self._mode is RoutingMode.DRIVER:
            return None
        return TrajectoryRun._path_position(self, x, y, at)

    def _path_ahead(self, at: float) -> list[tuple[float, float]]:
        """The path ahead of a ``follow``/``position`` run's entity
        (:meth:`TrajectoryRun._path_ahead`); none in ``driver`` mode."""
        if self._mode is RoutingMode.DRIVER:
            none: list[tuple[float, float]] = []
            return none
        return TrajectoryRun._path_ahead(self, at)

    def _gate_opened(self, index: int) -> None:
        """Note when a ``follow``/``position`` waypoint's condition held: on
        the run's first tick too, before :meth:`_observe_run` has seen it --
        a condition at the point the run starts from holds then."""
        pacer = self._run_pacer()
        if pacer is not None:
            paced: RoutePacer = pacer
            paced.note_open(index, self._elapsed)

    # ------------------------------------------------------------------
    # follow / position: arrivals on the trajectory
    # ------------------------------------------------------------------

    def _observe_run(self) -> None:
        """Note the waypoints a ``follow``/``position`` run has reached."""
        resolved = self._resolved
        pacer = self._run_pacer()
        if resolved is None or pacer is None:
            return
        path: ResolvedTrajectory = resolved
        actor = _entity_actor(str(self._entity_name))
        if actor is None:
            return
        found: "carla.Actor" = actor
        paced: RoutePacer = pacer
        location = found.get_transform().location
        self._here = path.project(location.x, location.y, near=self._here)
        paced.observe(self._here, self._elapsed)

    def _run_pacer(self) -> Optional[RoutePacer]:
        """The waypoints of a ``follow``/``position`` run under way, laid out
        the first time they are asked for; ``None`` before it has begun.  A
        ``driver`` run's are its own (:meth:`_start_pacing`)."""
        if self._mode is RoutingMode.DRIVER:
            return self._pacer
        resolved = self._resolved
        if not self._begun or resolved is None:
            return None
        if self._pacer is None:
            path: ResolvedTrajectory = resolved
            # The point the run starts from: a vertex before it is passed
            # already, not reached -- it is neither checked nor logged, as a
            # driver run leaves it out of its route (_stops).  One at the
            # point is the run's first, due when the run starts.
            start = self._initial_distance_offset
            if path.closed and path.length > 1e-6:
                start %= path.length
                if start >= path.length - 1e-6:
                    start = 0.0  # a whole lap on: the first vertex again
            # Where the entity is first looked for (_observe_run): the window
            # round it is 30 m, so from 0 a run that starts further on would
            # be found short of where it is, and its first vertices late.
            self._here = start
            marks: list[PaceMark] = []
            for index, vertex in enumerate(self._trajectory.vertices):
                if path.vertex_distance(index) < start - 1e-6:
                    continue
                marks.append(
                    PaceMark(
                        index,
                        path.vertex_distance(index),
                        self._due(vertex),
                        vertex.gate,
                    )
                )
            self._pacer = RoutePacer(
                str(self._entity_name),
                self._mode.value,
                marks,
                ARRIVAL_TOLERANCE_M,
            )
        return self._pacer

    # ------------------------------------------------------------------
    # driver: a vehicle
    # ------------------------------------------------------------------

    def _drive_route(self, world: "carla.World", entity: BackendDriven) -> None:
        """One tick of ``driver`` mode for a vehicle."""
        actor: Optional["carla.Actor"] = cast(
            "Optional[carla.Actor]", getattr(entity, "actor", None)
        )
        if self._begun:
            if actor is not None:
                moving: "carla.Actor" = actor
                self._pace_vehicle(world, entity, moving)
            elif self._external and self._stepping:
                # An external stack's ego with no actor left is gone for good
                # (none waits out of the world): nothing left to watch.
                self._vehicle_gone()
            return
        if entity_actor_gone(entity):
            # Its actor was destroyed before the run began (a traffic backend
            # removed it): no vehicle to route, so the run ends with no route
            # handed over, as one gone mid-run does (_vehicle_gone), rather
            # than read the destroyed actor (#4498).
            self._finished = True
            self._stepping = False
            if self._report_missing():
                logger.warning(
                    "%s: '%s' is gone; its route ends here",
                    self.label,
                    str(self._entity_name),
                )
            return
        external = hasattr(entity, "use_autopilot") and entity.use_autopilot is False
        self._external = external
        # One declared but not spawned yet (spawn.hidden) has no backend to
        # route it either: waited for.  Any other is handed its route with no
        # actor, which its backend keeps until it has one (a mesoscopic SUMO
        # vehicle far off, one SUMO has not placed yet).
        routes_without_actor = not bool(getattr(entity, "pending", False))
        if not self._begin_route(world, actor, routes_without_actor):
            return
        stops = self._stops(False)
        if not external and self._resolved is not None:
            stops = self._lane_stops(stops)
        if actor is not None and not external:
            # Spawned out of the world and kept from its backend until it was
            # brought in: back on it, to drive the route it is about to be
            # given (nothing for one its backend drives already).
            entity.resume_traffic(world)
        initial = self._initial_pose
        if initial is None and self._resolved is not None:
            initial = self._start_pose
        route_start = self._route_start
        if stops:
            self._keep_lane_offset(world, entity, external)
        if stops and route_start is not None:
            begin: Lanelet2Pose = route_start
            logger.info(
                "%s: '%s' routed from %d@%.1f through %s",
                self.label,
                str(self._entity_name),
                begin.lanelet_id,
                begin.s,
                ", ".join(f"{p.lanelet_id}@{p.s:.1f}" for p in stops),
            )
            whole: list[Lanelet2Pose] = [begin]
            whole.extend(stops)
            entity.follow_route(world, whole)
        elif stops:
            self._hand_route(world, entity, stops, initial)
        if external:
            if self._timed():
                logger.warning(
                    "%s: '%s' is driven by an external stack, which takes no "
                    "speed: it is given the route, and its waypoints' times "
                    "and conditions cannot be met",
                    self.label,
                    str(self._entity_name),
                )
        start = self._start_pose
        # A route written out is followed to its end, timed or not: what
        # ends the run (and so what a despawn after it waits for) is arrival.
        # So is one to stop at its goal, which is told no speed on arrival.
        # An external stack's ego is watched to the same end, unpaced: its
        # stack takes no speed and stops at its goal itself.
        follows = self._timed() or self._goal is None or self._stop_at_goal
        if actor is not None and start is not None and stops and follows:
            vehicle: "carla.Actor" = actor
            here: CarlaWorldPose = start
            self._plan_vehicle_pacing(here, stops, vehicle)
        if external:
            # Its route is its stack's: watched, if planned, but none to end
            # (_end_route).
            self._stepping = self._pacer is not None
            self._finished = not self._stepping
            return
        if self._pacer is None and self._given_speed is not None:
            cruise: float = self._given_speed
            command_speed(entity, world, self._entity_name, cruise * 3.6)
        if self._pacer is None:
            self._finished = True
            return
        self._stepping = True
        # Watched to its end: the route is ended there (_end_route).  One
        # handed over untimed is ended by its backend, where the vehicle uses
        # its path up (the TrafficManager's _end_route_at_path_end).
        self._route_held = True

    def _keep_lane_offset(
        self, world: "carla.World", entity: BackendDriven, external: bool
    ) -> None:
        """Give *entity*'s backend the lane offset to keep (*lane_offset_m*),
        just before its route; an external stack's ego keeps its own."""
        if self._lane_offset_m is None:
            return
        if external:
            logger.warning(
                "%s: '%s' is driven by an external stack, which keeps its own "
                "place in the lane: lane_offset_m %.2f is not kept",
                self.label,
                str(self._entity_name),
                self._lane_offset_m,
            )
            return
        entity.set_lane_offset(world, self._lane_offset_m)

    def _hand_route(
        self,
        world: "carla.World",
        entity: BackendDriven,
        stops: list[Lanelet2Pose],
        initial: Optional[CarlaWorldPose],
    ) -> None:
        """Give *entity* the route through *stops*, the last the goal."""
        goal = stops[-1]
        via = stops[:-1]
        entity.route_to(
            world,
            goal,
            initial_pose=initial,
            ground_projection=self._ground_projection,
            waypoints=via,
        )

    def _plan_vehicle_pacing(
        self, start: CarlaWorldPose, stops: list[Lanelet2Pose], actor: "carla.Actor"
    ) -> None:
        """Lay out the path the backend drives *stops* on, to pace it along."""
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..coordinate.transform import to_carla_world  # noqa: PLC0415
        from ..odd.route_plan import PlannedRoute, RouteError, route_poses  # noqa: PLC0415
        from ..trajectory.relative_lane import reference_lane_pose_of  # noqa: PLC0415

        mm = MapManager.get_instance()
        route_start = self._route_start
        if route_start is not None:
            begin: Lanelet2Pose = route_start
        else:
            begin = reference_lane_pose_of(start)
        route = PlannedRoute(
            start=begin,
            goal=stops[-1],
            via=tuple(stops[:-1]),
        )
        try:
            poses = route_poses(route, mm.lanelet_map, mm.routing_graph, _PACE_STEP_M)
        except RouteError as error:
            if self._external:
                logger.warning(
                    "%s: '%s' cannot be watched along its route until it "
                    "arrives, so its run ends now: %s",
                    self.label,
                    str(self._entity_name),
                    error,
                )
                return
            unstopped = ""
            if self._stop_at_goal:
                unstopped = ", nor stopped at its goal"
            logger.warning(
                "%s: '%s' cannot be paced along its route%s: %s",
                self.label,
                str(self._entity_name),
                unstopped,
                error,
            )
            return
        xs, ys, zs = [start.x], [start.y], [start.z]
        yaws: list[Optional[float]] = [None]
        for pose in poses:
            point = to_carla_world(pose)
            xs.append(point.x)
            ys.append(point.y)
            zs.append(point.z)
            yaws.append(None)
        path = ResolvedTrajectory(xs, ys, zs, yaws)
        self._start_pacing(path, actor, ARRIVAL_TOLERANCE_M)

    def _pace_vehicle(
        self, world: "carla.World", entity: BackendDriven, actor: "carla.Actor"
    ) -> None:
        """Set the vehicle's speed for its next timed waypoint."""
        path = self._path
        pacer = self._pacer
        if path is None or pacer is None:
            return
        planned: ResolvedTrajectory = path
        paced: RoutePacer = pacer
        if actor_destroyed(actor):
            # Destroyed by the TrafficManager: its handle raises nothing but
            # reads a default snapshot at the origin, so only is_alive says
            # it is gone (#4498).
            self._vehicle_gone()
            return
        try:
            location = actor.get_transform().location
        except RuntimeError:
            # Gone from the world (a traffic backend removed it): nothing
            # left to pace.
            self._vehicle_gone()
            return
        self._here = planned.project(location.x, location.y, near=self._here)
        paced.observe(self._here, self._elapsed)
        on_path = planned.at_distance(self._here)
        off = math.hypot(on_path.x - location.x, on_path.y - location.y)
        if off > _OFF_PATH_M and not self._warned_off:
            self._warned_off = True
            logger.warning(
                "%s: '%s' is %.0f m off its route, %.0f of %.0f m along it",
                self.label,
                str(self._entity_name),
                off,
                self._here,
                planned.length,
            )
        if self._external:
            # Its stack's to drive, at its own speed: only its arrival is
            # watched for.
            if self._here >= planned.length - ARRIVAL_TOLERANCE_M:
                logger.info(
                    "%s: '%s' reached the end of its route",
                    self.label,
                    str(self._entity_name),
                )
                self._finished = True
                self._stepping = False
            return
        limit = _speed_limit(actor)
        cruise = limit
        if self._given_speed is not None:
            given: float = self._given_speed
            cruise = min(given, limit)
        if (
            self._stop_at_goal
            and not self._finishing
            and planned.length - self._here <= self._finish_distance(planned)
        ):
            self._finish_exactly(world, entity, location)
        if self._here >= planned.length - ARRIVAL_TOLERANCE_M:
            logger.info(
                "%s: '%s' reached the end of its route",
                self.label,
                str(self._entity_name),
            )
            if self._stop_at_goal:
                # Stopped where it arrived, and held there.
                command_speed(entity, world, self._entity_name, 0.0)
            elif paced.paced or self._given_speed is not None:
                # Arrived: sent the cruise speed (the speed limit here, or
                # *speed* if lower) in place of the last paced one.  Not the
                # driver's own speed: a TrafficManager keeps this target as
                # it is through later speed zones.
                command_speed(entity, world, self._entity_name, cruise * 3.6)
            self._end_route(world)
            self._finished = True
            self._stepping = False
            return
        if not paced.paced and self._given_speed is None:
            return  # nothing to time: the driver's own speed
        speed = paced.speed(
            world,
            self._here,
            self._elapsed,
            cruise,
            limit,
            (location.x, location.y),
            tick_seconds(world),
        )
        if abs(speed - self._sent) >= _SPEED_RESEND_MPS or (
            speed == 0.0 and self._sent != 0.0
        ):
            command_speed(entity, world, self._entity_name, speed * 3.6)
            self._sent = speed

    def _vehicle_gone(self) -> None:
        """End the ``driver`` run, whose vehicle is gone from the world:
        there is nothing left to watch or pace."""
        logger.warning(
            "%s: '%s' is gone; its route ends here",
            self.label,
            str(self._entity_name),
        )
        self._finished = True
        self._stepping = False

    def _finish_distance(self, planned: ResolvedTrajectory) -> float:
        """:func:`_finish_from` for *planned*, worked out once."""
        if self._finish_m is None:
            within: Optional[float] = None
            if self._resolved is None:
                # A route to a goal: only a change near it, which its driver
                # would leave to the last metres.
                within = _OFF_LANE_WITHIN_M
            self._finish_m = _finish_from(planned, self._resolved, within)
        finish: float = self._finish_m
        return finish

    def _finish_exactly(
        self, world: "carla.World", entity: BackendDriven, location: "carla.Location"
    ) -> None:
        """Have the backend drive the rest of the route -- the trajectory as
        written, its last vertex where it is to stop, a lane's width off the
        middle as it may be -- itself and stop there (stop_at_goal)."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        self._finishing = True
        resolved = self._resolved
        if resolved is None:
            # A route to a goal, with no trajectory written: the middle of
            # the lanes it is paced along, which ends at the goal.
            resolved = self._path
        if resolved is None:
            return
        written: ResolvedTrajectory = resolved
        end = written.end()
        here = written.project(location.x, location.y)
        placed = _finish_points(written, self._path, location.x, location.y)
        entity_actor = cast("Optional[carla.Actor]", getattr(entity, "actor", None))
        if entity_actor is not None:
            moving: "carla.Actor" = entity_actor
            placed = _kerb_free(world, moving, placed, location.x, location.y)
        points = [carla.Location(x=x, y=y, z=z) for x, y, z in placed]
        points.append(carla.Location(x=end.x, y=end.y, z=end.z))
        if entity.finish_at(world, points):
            logger.info(
                "%s: '%s' is driven the last %.0f m to where it is to stop",
                self.label,
                str(self._entity_name),
                written.length - here,
            )

    # ------------------------------------------------------------------
    # driver: a pedestrian
    # ------------------------------------------------------------------

    def _walk_route(self, world: "carla.World", walker: PedestrianEntity) -> None:
        """One tick of ``driver`` mode for a pedestrian."""
        actor: Optional["carla.Actor"] = None
        if hasattr(walker, "actor"):
            actor = walker.actor
        if not self._begun:
            # A walk is planned from the walker's actor: none without one.
            if not self._begin_route(world, actor, False):
                return
            stops = self._stops(True)
            if not stops:
                self._finished = True
                return
            if self._lane_offset_m is not None:
                logger.warning(
                    "%s: '%s' is a pedestrian, which walks its own way: "
                    "lane_offset_m %.2f is not kept",
                    self.label,
                    str(self._entity_name),
                    self._lane_offset_m,
                )
            initial = self._initial_pose
            if initial is None and self._resolved is not None:
                initial = self._start_pose
            walker.set_turn_back(
                self._turn_back_distance_m,
                self._turn_back_ttc_s,
                self._turn_back_within_m,
            )
            track = self._walked_track()
            if track is not None:
                # A recorded walk, its points a few metres apart: walked as it
                # was, not re-routed between them on the walkable lanelets
                # (which sends a pedestrian at a junction's corner down a
                # walkway the recording never took).
                walked: ResolvedTrajectory = track
                walker.walk_along(walked, self._cruise_walk(), self._cross_factor)
            else:
                walker.route_to(
                    world,
                    stops[-1],
                    initial_pose=initial,
                    ground_projection=self._ground_projection,
                    waypoints=stops[:-1],
                    walking_speed=self._cruise_walk(),
                    cross_factor=self._cross_factor,
                )
            if actor is not None and self._timed():
                walk = walker.walk_path
                if walk is not None:
                    planned: ResolvedTrajectory = walk
                    standing: "carla.Actor" = actor
                    self._start_pacing(planned, standing, 1.0)
            self._walking = walker.walking
            self._stepping = self._walking
            if not self._walking:
                self._finished = True
            return
        speed: Optional[float] = None
        path = self._path
        pacer = self._pacer
        if path is not None and pacer is not None and actor is not None:
            planned_walk: ResolvedTrajectory = path
            paced: RoutePacer = pacer
            moving: "carla.Actor" = actor
            location = moving.get_transform().location
            self._here = planned_walk.project(location.x, location.y, near=self._here)
            paced.observe(self._here, self._elapsed)
            speed = paced.speed(
                world,
                self._here,
                self._elapsed,
                self._cruise_walk(),
                walker_max_speed_mps(),
                (location.x, location.y),
                tick_seconds(world),
            )
        if actor is not None:
            from ._trajectory_run import _vehicle_before_walker  # noqa: PLC0415

            walking_actor: "carla.Actor" = actor
            if _vehicle_before_walker(walking_actor):
                # A vehicle in its way (a car stopped where a cyclist rides
                # on): it waits for it rather than walk into it.
                speed = 0.0
        if speed is None:
            walker.walk_on()
        else:
            walker.walk_on(speed)
        self._walking = walker.walking
        if not self._walking:
            self._finished = True
            self._stepping = False

    def _walked_track(self) -> Optional[ResolvedTrajectory]:
        """The written-out waypoints from where the run starts, as a walk, when
        none is more than :data:`_WALK_AS_WRITTEN_M` from the one before;
        ``None`` for waypoints to route between."""
        resolved = self._resolved
        start = self._start_pose
        if self._goal is not None or resolved is None or start is None:
            return None
        path: ResolvedTrajectory = resolved
        here: CarlaWorldPose = start
        xs, ys, zs = [here.x], [here.y], [here.z]
        yaws: list[Optional[float]] = [None]
        for index in self._stop_vertices:
            sample = path.at_vertex(index)
            if math.hypot(sample.x - xs[-1], sample.y - ys[-1]) > _WALK_AS_WRITTEN_M:
                return None
            if math.hypot(sample.x - xs[-1], sample.y - ys[-1]) < 0.05:
                continue
            xs.append(sample.x)
            ys.append(sample.y)
            zs.append(sample.z)
            yaws.append(None)
        if len(xs) < 2:
            return None
        return ResolvedTrajectory(xs, ys, zs, yaws)

    def _cruise_walk(self) -> float:
        """The speed a pedestrian walks its route at where nothing paces it."""
        if self._given_speed is not None:
            given: float = self._given_speed
            if given > 0.0:
                return given
        return self._walking_speed

    # ------------------------------------------------------------------
    # driver: shared
    # ------------------------------------------------------------------

    def _timed(self) -> bool:
        """Whether a waypoint has a time (with a reference) or a condition."""
        for vertex in self._trajectory.vertices:
            if vertex.gate is not None:
                return True
            if vertex.time is not None and self._time_reference is not None:
                return True
        return False

    def _due(self, vertex: TrajectoryVertex) -> Optional[float]:
        """The scenario time *vertex* is due at, or ``None``."""
        time = vertex.time
        if time is None or self._time_reference is None:
            return None
        at: float = time
        return self._scenario_time_of(at)

    def _begin_route(
        self,
        world: "carla.World",
        actor: Optional["carla.Actor"],
        routes_without_actor: bool,
    ) -> bool:
        """Start a ``driver`` run: resolve the waypoints, bring the entity in,
        note where it starts (:attr:`_start_pose`).  ``False`` to try again
        next tick: an entity with no actor yet, or references not there yet.

        An entity with no actor is waited for when its waypoints have to be
        placed in the world, or when it cannot be routed without one
        (*routes_without_actor* false: a pedestrian, a vehicle not spawned
        yet, #4130); otherwise its run begins with no actor, its route handed
        to the backend that drives it.
        """
        needs_world = self._needs_world()
        if actor is None and (needs_world or not routes_without_actor):
            # Waited for, and said once a run, not every tick (#2687's
            # trajectory runs alike).
            if not self._warned_no_actor:
                self._warned_no_actor = True
                logger.warning(
                    "%s: '%s' has no actor; waiting for it",
                    self.label,
                    str(self._entity_name),
                )
            return False
        if self._resolved is None and needs_world:
            self._resolved = self._resolve(world)
            if self._resolved is None:
                return False
        self._begun = True
        self._finished = False
        self._start_time = self._elapsed
        self._clock_shift = 0.0
        self._here = 0.0
        self._start_pose = self._initial_pose
        if actor is None:
            return True
        found: "carla.Actor" = actor
        standing = found.get_transform()
        resolved = self._resolved
        if resolved is not None and standing.location.z >= HIDDEN_BELOW_M:
            path: ResolvedTrajectory = resolved
            # Where it stands: a spawn may have moved it along its lane.
            here = path.project(standing.location.x, standing.location.y)
            on = path.at_distance(here)
            gap = math.hypot(standing.location.x - on.x, standing.location.y - on.y)
            if gap <= _ON_PATH_M and here > self._initial_distance_offset:
                self._initial_distance_offset = here
            self._from_where_it_stands = gap <= _ON_PATH_M
        if self._start_pose is None:
            self._start_pose = CarlaWorldPose.from_carla_transform(standing)
        return True

    def _needs_world(self) -> bool:
        """Whether the waypoints have to be placed in the world first."""
        if self._initial_distance_offset > 0.0:
            return True
        for vertex in self._trajectory.vertices:
            if not isinstance(vertex.position, Lanelet2Pose):
                return True
        return False

    def _stops(self, walker: bool) -> list[Lanelet2Pose]:
        """The waypoints of a ``driver`` route, as Lanelet2 poses.

        A vertex before *initial_distance_offset* is passed already, and the
        one the entity appears on is where it stands.  Their indices go to
        :attr:`_stop_vertices`, in the same order.
        """
        resolved = self._resolved
        offset = self._initial_distance_offset
        stops: list[Lanelet2Pose] = []
        self._stop_vertices = []
        self._mark_points = []
        self._mark_lanes = []
        goal = self._goal
        if goal is not None and resolved is None:
            # As given: the goal stands for both ends of a route without
            # waypoints, and is not to be passed twice.
            end: Lanelet2Pose = goal
            count = len(self._trajectory.vertices)
            stops.extend(self._waypoints)
            stops.append(end)
            first = count - len(stops)
            self._stop_vertices = list(range(first, count))
            self._mark_lanes = list(zip(self._stop_vertices, stops))
            return stops
        for index, vertex in enumerate(self._trajectory.vertices):
            if resolved is not None:
                placed: ResolvedTrajectory = resolved
                along = placed.vertex_distance(index)
                if along < offset - 1e-6:
                    continue
                if self._from_where_it_stands and along <= offset + 0.5:
                    continue  # the vertex it stands on
            position = vertex.position
            if isinstance(position, Lanelet2Pose):
                lane: Lanelet2Pose = position
                stops.append(lane)
                self._mark_lanes.append((index, lane))
            elif resolved is not None:
                world_path: ResolvedTrajectory = resolved
                sample = world_path.at_vertex(index)
                self._mark_points.append((index, sample.x, sample.y))
                stops.append(
                    _lane_pose(
                        CarlaWorldPose(
                            x=sample.x, y=sample.y, z=sample.z, yaw=sample.yaw
                        ),
                        walker,
                    )
                )
            else:
                continue
            self._stop_vertices.append(index)
        return stops

    def _lane_stops(self, stops: list[Lanelet2Pose]) -> list[Lanelet2Pose]:
        """The stops a vehicle's route takes to keep to the lanes its written
        waypoints were driven on: the track between them matched to the
        lanes (:func:`~autoware_carla_scenario.traffic.route_match.match_track`),
        from where the run starts.  A track that cannot be matched falls back
        to *stops*, less those no lane route reaches (:meth:`_drivable`),
        with a warning that says why."""
        resolved = self._resolved
        if resolved is None:
            return stops
        path: ResolvedTrajectory = resolved
        samples: list[tuple[float, float, float]] = []
        along = self._initial_distance_offset
        while along < path.length + _MATCH_STEP_M:
            sample = path.at_distance(min(along, path.length))
            samples.append((sample.x, sample.y, sample.yaw))
            along += _MATCH_STEP_M
        matched, problem = _matched_lanes(samples)
        if matched:
            # Started where the track starts, on its lane, rather than on
            # whichever lane is under the vehicle (the opposite one, a
            # junction branch), which a route would have to loop back from.
            self._route_start = matched[0]
            return matched[1:] or matched
        logger.warning(
            "%s: the track of '%s' was not matched to lanes (%s); its "
            "waypoints are routed one by one instead",
            self.label,
            str(self._entity_name),
            problem,
        )
        return self._drivable(stops)

    def _drivable(self, stops: list[Lanelet2Pose]) -> list[Lanelet2Pose]:
        """*stops* less the ones no lane route reaches from the stop before.

        A waypoint written off the lanes (at the roadside, inside a junction)
        is placed on the lanelet under it, which may be one the route cannot
        drive to next -- the opposite lane, a crossing branch, or behind the
        stop before, on its lanelet or on one a lane change reaches.  Such a
        waypoint is left out, with :attr:`_stop_vertices`, rather than lose
        the whole route; its time or condition goes with it: it is dropped
        from the pace marks too (:attr:`_mark_points`, :attr:`_mark_lanes`),
        so it is neither waited at nor paced to, and no arrival at it is
        logged.
        """
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..odd.route_plan import _runs_back  # noqa: PLC0415
        from ..trajectory.relative_lane import reference_lane_pose_of  # noqa: PLC0415

        start = self._start_pose
        if start is None or not stops:
            return stops
        here: CarlaWorldPose = start
        mm = MapManager.get_instance()
        layer = mm.lanelet_map.laneletLayer
        graph = mm.routing_graph
        last = reference_lane_pose_of(here)
        kept: list[Lanelet2Pose] = []
        indices: list[int] = []
        for stop, index in zip(stops, self._stop_vertices):
            reachable = stop.lanelet_id == last.lanelet_id and stop.s >= last.s - 0.5
            if not reachable and stop.lanelet_id != last.lanelet_id:
                path = graph.shortestPath(
                    layer[int(last.lanelet_id)], layer[int(stop.lanelet_id)]
                )
                if path is not None:
                    # Not by changing lanes to behind the stop before, as
                    # behind it on its own lanelet is not: the route there
                    # would run back, or round the block (#2807).
                    found: LaneletPath = path
                    reachable = not _runs_back(list(found), last, stop, graph)
            if not reachable:
                continue
            kept.append(stop)
            indices.append(index)
            last = stop
        if len(kept) < len(stops):
            logger.warning(
                "%s: %d of the %d waypoints of '%s' are on no lane route from "
                "the one before; left out",
                self.label,
                len(stops) - len(kept),
                len(stops),
                str(self._entity_name),
            )
        self._stop_vertices = indices
        # The pace marks (and so the gates waited at, the times paced to and
        # the arrivals logged) are by vertex: only the kept ones (#2532).
        held = set(indices)
        self._mark_points = [p for p in self._mark_points if p[0] in held]
        self._mark_lanes = [m for m in self._mark_lanes if m[0] in held]
        return kept

    def _start_pacing(
        self, path: ResolvedTrajectory, actor: "carla.Actor", tolerance: float
    ) -> None:
        """Pace the entity along *path*, on which it passes its waypoints
        (:attr:`_mark_points`)."""
        vertices = self._trajectory.vertices
        marks: list[PaceMark] = []
        near = 0.0
        previous_x, previous_y = path.xs[0], path.ys[0]
        points = list(self._mark_points)
        for at, lane in self._mark_lanes:
            points.append(_mark_point(at, lane))
        points.sort(key=_vertex_of)
        for index, x, y in points:
            # As far on as the straight line there could take the path.
            window = math.hypot(x - previous_x, y - previous_y) * 2.0 + 30.0
            near = path.project(x, y, near=near, window=window)
            previous_x, previous_y = x, y
            vertex = vertices[index]
            marks.append(PaceMark(index, near, self._due(vertex), vertex.gate))
        velocity = actor.get_velocity()
        self._path = path
        # The path its driver drives: its route (coordinate.assigned_route).
        _assign(self, actor, path)
        self._pacer = RoutePacer(
            str(self._entity_name),
            self._mode.value,
            marks,
            tolerance,
            math.hypot(velocity.x, velocity.y),
        )

    def _keep(self, pacer: Optional[RoutePacer]) -> None:
        """Keep the arrivals a run's *pacer* noted that were not taken yet."""
        if pacer is not None:
            done: RoutePacer = pacer
            self._arrivals.extend(done.take_arrivals())


def _goal_route(
    label: str,
    waypoints: tuple[Lanelet2Pose, ...],
    goal: Optional[Lanelet2Pose],
    trajectory: Optional[Trajectory],
) -> Trajectory:
    """The trajectory a route given as *waypoints* and a *goal* stands for,
    or *trajectory* itself."""
    if trajectory is not None:
        given: Trajectory = trajectory
        return given
    assert goal is not None
    end: Lanelet2Pose = goal
    vertices: list[TrajectoryVertex] = [TrajectoryVertex(pose) for pose in waypoints]
    vertices.append(TrajectoryVertex(end))
    if len(vertices) < 2:
        # A trajectory needs two vertices; the goal stands for both ends.
        vertices.insert(0, TrajectoryVertex(end))
    return Trajectory(label, vertices)


def _vertex_of(point: tuple[int, float, float]) -> int:
    return point[0]


def _mark_point(index: int, pose: Lanelet2Pose) -> tuple[int, float, float]:
    """Vertex *index* at Lanelet2 *pose*, as a CARLA world point."""
    from ..coordinate.transform import to_carla_world  # noqa: PLC0415

    point = to_carla_world(pose)
    return (index, point.x, point.y)


def _matched_lanes(
    samples: list[tuple[float, float, float]],
) -> tuple[list[Lanelet2Pose], str]:
    """The lane stops a track of CARLA ``(x, y, yaw)`` samples runs along,
    or none and why (:func:`~autoware_carla_scenario.traffic.route_match.match_track`)."""
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import carla_xy_to_map  # noqa: PLC0415
    from ..traffic.route_match import TrackMatchError, match_track  # noqa: PLC0415

    mm = MapManager.get_instance()
    offset = mm.mgrs_offset
    frame: list[tuple[float, float, float]] = []
    for x, y, yaw in samples:
        map_x, map_y = carla_xy_to_map(x, y, offset)
        frame.append((map_x, map_y, -math.radians(yaw)))
    try:
        return match_track(frame, mm.lanelet_map, mm.routing_graph), ""
    except TrackMatchError as error:
        return [], str(error)


def _lane_pose(pose: CarlaWorldPose, walker: bool) -> Lanelet2Pose:
    """*pose* on the lanelet under it: a walkable one for a *walker*."""
    from ..trajectory.relative_lane import reference_lane_pose_of  # noqa: PLC0415

    if walker:
        from ..entity.pedestrian_entity import _on_walkable_lanelet  # noqa: PLC0415

        on = _on_walkable_lanelet(pose)
        if on is not None:
            walkable: Lanelet2Pose = on
            return walkable
    return reference_lane_pose_of(pose)


def _speed_limit(actor: "carla.Actor") -> float:
    """The speed limit (m/s) where *actor* drives, or a town default."""
    from ..utils.vehicles import as_vehicle  # noqa: PLC0415

    try:
        limit = float(as_vehicle(actor).get_speed_limit()) / 3.6
    except (AttributeError, RuntimeError):
        return _DEFAULT_LIMIT_MPS
    if limit <= 0.0:
        return _DEFAULT_LIMIT_MPS
    return limit
