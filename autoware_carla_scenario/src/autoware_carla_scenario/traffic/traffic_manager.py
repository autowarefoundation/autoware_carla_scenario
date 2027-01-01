"""CARLA's TrafficManager as a traffic backend.

This is what drove every run before the backend seam existed, moved rather than
rewritten: the synchronous-mode and seeding block, the autopilot loop, and the
manoeuvres that used to live on the entity mixin are all here, doing exactly
what they did.

What *did* change is where the knowledge sits.  ``tm.set_path`` is TrafficManager
vocabulary -- an Autoware ego would not take a list of waypoints for "turn left",
it would take a goal, and a SUMO-driven vehicle would take neither -- so the
translation from intent to mechanism belongs to the thing that drives, not to the
action that asks or to the entity that is asked.
"""

from __future__ import annotations

import logging
import math
import random
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Collection,
    List,
    Optional,
    Tuple,
    cast,
)

from ..constants import (
    LANE_CHANGE_CENTER_TOLERANCE_M,
    LANE_CHANGE_HEADING_TOLERANCE_DEG,
    tick_seconds_or_fixed,
)
from ..coordinate.map_manager import run_carla_map
from ..entity_role import canonical_role_name
from ..utils.vehicles import traffic_manager_transient_bits
from ..kinematics.angle import normalize_angle_deg
from .base import (
    crossing_safe_speed,
    BACKGROUND_MAX_OFFSET_M,
    DrivenEntity,
    LaneChangeDirection,
    TrafficBackend,
    TrafficContext,
    TurnDirection,
    _entity_name,
    actor_destroyed,
    check_background_speed,
    refuse_u_turn,
)
from .config import TrafficManagerBackendConfig
from .final_approach import APPROACH_SPEED_MPS, FinalApproach, lane_changes
from .parameters import VEHICLE_BOUNDS, Spread, VehicleParameters
from ..utils.clearance import HIDDEN_BELOW_M
from ..seed import TRAFFIC_PARAMETERS_STREAM, derived_seed
from ..world_reset import episode_of
from ..visibility import (
    DEFAULT_DECEL,
    DEFAULT_REACTION_S,
    driver_quantile,
    sight_speed_at,
    world_visibility,
)

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..coordinate.poses import Lanelet2Pose

logger = logging.getLogger(__name__)

__all__ = [
    "ROUTE_POINT_STEP_M",
    "TrafficManagerBackend",
    "compute_turn_route",
    "TURN_SEARCH_DISTANCE_M",
    "TURN_WAYPOINT_STEP_M",
    "TURN_POST_JUNCTION_DISTANCE_M",
]

#: How far ahead to look for the next junction, in metres.
TURN_SEARCH_DISTANCE_M: float = 200.0
#: Spacing between the waypoints a route is traced with, in metres.
TURN_WAYPOINT_STEP_M: float = 2.0
#: How far past the junction exit to keep tracing, in metres.  The exit heading
#: is what the branches are compared by, and it is only stable once the road
#: has straightened out.
TURN_POST_JUNCTION_DISTANCE_M: float = 20.0
#: How far a turn route's first point must be from every other way through
#: the junction, in metres: half a lane.  The TrafficManager takes each point
#: of a path as its nearest waypoint, and where the branches leave the same
#: lane end they lie on top of each other, so a point there can take it the
#: other way (:func:`_clear_of_other_branches`).
TURN_BRANCH_SEPARATION_M: float = 1.5
#: Metres between the points of a route :meth:`TrafficManagerBackend.follow_route`
#: sets as a vehicle's path.
ROUTE_POINT_STEP_M: float = 5.0
#: How near (m) ahead of a junction a vehicle may start for the
#: TrafficManager to take its route through it (from its route's start, which
#: may lie a few metres short of where it appears).  It places a vehicle on its
#: map's waypoint nearest it, and just past a junction's entry the nearest is
#: on one of the junction's ways through, all starting there: whichever it is,
#: the vehicle keeps to it, whatever its path (a car meant to turn left went
#: right and off the map).  Such a vehicle is driven out of the junction
#: along its route first (:class:`FinalApproach`, not stopping), then handed
#: to the TrafficManager.
_JUNCTION_MOUTH_M: float = 4.0
#: How far (m) short of a junction a path point must lie for the
#: TrafficManager to go through the junction the way the path says.  Its
#: localization stage uses a path point up once the end of the vehicle's
#: waypoint buffer comes within sqrt(30) m (5.5 m) of it, and at a junction's
#: entrance (5 m ahead of the vehicle) it carries the buffer on through the
#: junction by the first of the junction's ways (``GetNextWaypoint().front()``),
#: whatever the path says, where the buffer ends short of the junction.  A
#: last point within 5.5 m of the entry is used up just there, with the buffer
#: ending at the entry, and the vehicle took the first way: on EuroNcapTrack a
#: car sent straight across turned left whenever its 5 m points left one
#: 5.1 m short of the entry (Euro NCAP CCCscp, 2 cells of 33).  With none this
#: near, the next point is the one on the road out by then.
_JUNCTION_APPROACH_CLEAR_M: float = 10.0
#: Spacing (m) of the look along the lane for a junction ahead of a point.
_JUNCTION_APPROACH_STEP_M: float = 1.0
#: How far (m) short of :data:`_JUNCTION_APPROACH_CLEAR_M` the last look is.
_JUNCTION_APPROACH_EDGE_M: float = 0.01

#: Heading change, in degrees, that each turn amounts to.  CARLA's yaw is
#: left-handed and clockwise-positive seen from above.
_LEFT_TARGET_DEG: float = -90.0
_RIGHT_TARGET_DEG: float = 90.0
#: The heading change each direction aims for through a junction.
_TARGET_DEG: dict[TurnDirection, float] = {
    TurnDirection.LEFT: _LEFT_TARGET_DEG,
    TurnDirection.RIGHT: _RIGHT_TARGET_DEG,
    TurnDirection.STRAIGHT: 0.0,
}
# Which way out of a junction counts as which direction is decided
# approximately as SUMO's netconvert labels its links (``s``, ``l``/``L``,
# ``r``/``R``, ``t``), which the SUMO backend's turns go by (#3866): by each
# way's heading change and by how it compares with the straightest way out,
# not by its distance from -90/0/+90 deg alone.  Only approximately: SUMO
# measures the angles at the edges next to the junction, the TrafficManager
# backend from the waypoint before it to some 20 m past it, and a junction
# near a threshold may be classed differently by the two.
#: A way out turning less than this many degrees either way may be the
#: straight one; one turning this much or more is a turn (netconvert: 44 deg).
_STRAIGHT_MAX_DEG: float = 45.0
#: Ways out under :data:`_STRAIGHT_MAX_DEG` turning less than this many
#: degrees more than the straightest are equally straight, and the leftmost of
#: them is the straight one -- as netconvert picks it in right-hand traffic
#: (a symmetric Y-fork's left leg is its ``s``, the right leg ``R``).  A way
#: within this many degrees of the straight one's heading change goes its way
#: and is straight on too: CARLA gives a junction's entry a waypoint per lane
#: through it, so a leg can come twice.  Every other way is a turn to its
#: side, a partial one (``L``/``R``) if it turns little: a highway off-ramp
#: bearing 25 deg right, a turn pocket splitting off 12 deg left.
#: netconvert's choice in left-hand traffic is not mirrored: the
#: TrafficManager backend does not know the map's traffic side.
_STRAIGHTER_BY_DEG: float = 5.0
#: A way out turning more than this many degrees either way turns the vehicle
#: round (SUMO ``t``): neither a left nor a right turn.  Approximate:
#: netconvert labels a 160 deg left ``t`` but a 160 deg right ``r``.
_TURNAROUND_MIN_DEG: float = 160.0


#: How often the vehicles held to what their drivers see are worked out again,
#: seconds of simulated time: one held as a percentage under its road's speed
#: limit is held to a limit that changes along its route.
SIGHT_UPDATE_S: float = 1.0
#: How much a percentage held to sight may differ from the one sent last, and
#: still not be sent again: each is an RPC.
_SIGHT_TOLERANCE_PCT: float = 0.5
#: The same for a speed held to sight, km/h.
_SIGHT_TOLERANCE_KMH: float = 0.5
#: The TrafficManager's percentage under the speed limit for every vehicle
#: with neither a percentage nor a speed of its own: what such a vehicle
#: drives at, and is given back after a hold to sight.  LibCarla's own
#: default is 0 (``trafficmanager/Constants.h``:
#: ``INITIAL_PERCENTAGE_SPEED_DIFFERENCE``; ``Parameters.h``:
#: ``global_percentage_difference_from_limit``), and :meth:`prepare` sets it
#: (``global_percentage_speed_difference``), so it holds whatever the build.
TM_DEFAULT_SPEED_DIFFERENCE_PCT: float = 0.0
#: The percentage of red lights and of stop signs an emergency vehicle on a
#: call runs (:meth:`TrafficManagerBackend.set_emergency`): every one.
EMERGENCY_IGNORE_PCT: float = 100.0

#: How far ahead the TrafficManager looks for a vehicle in its path to
#: follow: ``2.5 + (0.36 * v)**2`` m at ``v`` m/s along its heading, its
#: collision stage's boundary extension (LibCarla ``trafficmanager``:
#: ``CollisionStage::GetBoundingBoxExtention``, ``Constants.h``'s
#: ``BOUNDARY_EXTENSION_MINIMUM`` and ``VEL_EXT_FACTOR``), or the vehicle's
#: distance to the leading vehicle where that is longer.  A slower vehicle
#: that far ahead is a hazard, and the TrafficManager's target becomes that
#: vehicle's speed at once (``MotionPlanStage::CollisionHandling``), braking
#: for it as hard as it takes whatever speed it was given.
TM_FOLLOW_EXTENSION_MIN_M: float = 2.5
TM_FOLLOW_EXTENSION_FACTOR_S: float = 0.36
#: LibCarla's default distance to the leading vehicle, m (``Parameters.h``:
#: ``distance_margin``): what a vehicle with no ``min_gap_m`` drawn keeps.
TM_DEFAULT_LEAD_DISTANCE_M: float = 2.0
#: The spacing of the waypoints the TrafficManager's path is laid on, m
#: (``Constants.h``: ``MAP_RESOLUTION``).  Its look-ahead is laid on them
#: (``CollisionStage::GetGeodesicBoundary``): it starts on the first waypoint
#: at least the vehicle's half length past the first one ahead of the vehicle
#: (``GetTargetWaypoint``) -- under two spacings past its front -- and ends on
#: the first past the extension from there, under one more.  As the vehicle
#: passes its waypoints the reach sweeps up to three spacings beyond the
#: extension.
TM_MAP_RESOLUTION_M: float = 5.0
#: How many waypoint spacings past the extension the look-ahead may reach.
TM_LOOK_AHEAD_SPACINGS: int = 3

#: The blueprint a background vehicle gets when none is asked for: one CARLA
#: 0.9 and 0.10 both ship.
_BACKGROUND_BLUEPRINT = "vehicle.lincoln.mkz*"

# What the TrafficManager destroys a vehicle it drives for, and how a
# scenario's own vehicles are kept from it: "Vehicles the TrafficManager must
# not destroy" in docs/traffic_backends.md.  The TrafficManager's figures are
# LibCarla's ``trafficmanager/Constants.h``.

#: Seconds standing before the TrafficManager destroys a vehicle
#: (``BLOCKED_TIME_THRESHOLD``; twice that at a red light).
_TM_BLOCKED_TIME_THRESHOLD_S: float = 90.0
#: How long before that a standing kept vehicle is re-registered, s.
_TM_BLOCKED_MARGIN_S: float = 30.0
#: Below this the TrafficManager counts a vehicle as standing, m/s
#: (``STOPPED_VELOCITY_THRESHOLD``).
_TM_STOPPED_SPEED_MPS: float = 0.8
#: The least it plans a vehicle's path ahead, m (``MINIMUM_HORIZON_LENGTH``).
_TM_MIN_HORIZON_M: float = 15.0
#: The most driving it plans ahead, s (``HIGH_SPEED_HORIZON_RATE``).
_TM_HORIZON_S: float = 4.0
#: How often each kept vehicle is looked at, s.
_CHECK_PERIOD_S: float = 0.5
#: How many slices of a period the vehicles' first looks are spread over.
_CHECK_STAGGER: int = 8
#: Metres searched beyond the TrafficManager's horizon, for its rounding.
_DEAD_END_MARGIN_M: float = 10.0
#: Step the road ahead is walked in, m: a lane end is found within one step.
_DEAD_END_STEP_M: float = 5.0
#: Waypoints a search walks at the most; a road that branches more than that
#: is taken to go on.
_DEAD_END_MAX_WAYPOINTS: int = 256
#: The road a lane change's target lane is followed along, beyond twice the
#: straight-line distance the vehicle has come from where it was asked to
#: change lane, m: the vehicle has driven at least that far along the lane,
#: and on a bend more (:meth:`TrafficManagerBackend.lane_change_finished`).
_LANE_CHANGE_AHEAD_MARGIN_M: float = 50.0
#: Step the target lane is followed in, m: shorter than a road in a junction.
_LANE_CHANGE_AHEAD_STEP_M: float = 2.0
#: Waypoints that walk visits at the most.
_LANE_CHANGE_AHEAD_MAX_WAYPOINTS: int = 4096


#: How near (m) the last point of the path :meth:`TrafficManagerBackend.follow_route`
#: gave a vehicle it is taken to have used the path up, and is given its own
#: lane changes back: a path point's spacing, so it is met between two ticks.
_ROUTE_END_M: float = ROUTE_POINT_STEP_M
#: How many path points ahead of a vehicle's progress along its path
#: (:attr:`_Kept.progress`), and behind it for :func:`_ahead_index`, it is
#: looked for among: a vehicle that comes
#: within :data:`_ROUTE_END_M` of one of the points ahead of it has come that
#: far even if it missed the ones before, and a path that comes back near
#: itself (a loop, a U-turn, a route through a via point and back) is never
#: matched against its far part (#1105).
_PROGRESS_WINDOW: int = 8
#: How far (m) a vehicle is from every point about its progress along its
#: path for it to be taken as lost from it (driven off it, or round an
#: obstacle for longer than the window spans): its progress is then looked
#: for along all the rest of its path, so it does not stall for good.
_PROGRESS_LOST_M: float = _PROGRESS_WINDOW * ROUTE_POINT_STEP_M

#: How near (m) a point where its path crosses to the lane beside a vehicle is
#: told to change lanes.
_LANE_CHANGE_AHEAD_M = 8.0

#: The bits of ``carla.Waypoint.lane_change`` (``carla.LaneChange``) that say a
#: lane change is allowed to the right and to the left.
_LANE_CHANGE_RIGHT_BIT = 1
_LANE_CHANGE_LEFT_BIT = 2
#: How far (m) the vehicle may drift the wrong way at the start of a crossing
#: before the TrafficManager is taken to have refused it, and over how far (m)
#: of driving that is looked for.  The drift is measured across the lane, in
#: the frame of the lane the vehicle is on each tick, not along a fixed
#: direction, so the road bending is no drift (#4456).
_CROSSING_REFUSED_M = 0.5
_CROSSING_REFUSED_WITHIN_M = 15.0
#: How fast (rad per m driven) the lane's frame that drift is measured in may
#: turn, and by how much more (rad) for the waypoints' own unevenness: a
#: waypoint whose frame turned further since the last one taken is of another
#: lane crossing or overlapping this one, not the road bending, and is not
#: taken, or the vehicle's driving along its lane would read as drifting
#: across it.  The tightest bend of a lane outside a junction (where no frame
#: is taken anyway) is about 10 m in radius: 0.1 rad/m.  A lane overlapping at
#: a small angle for long enough is still taken in the end.
_CROSSING_FRAME_TURN_RAD_PER_M = 1.0 / 10.0
_CROSSING_FRAME_TURN_SLACK_RAD = 0.02


class _LaneChangeRequest:
    """A lane change asked for at a given place or over a given length.

    What :meth:`TrafficManagerBackend.tick` carries out a tick at a time.
    """

    entity: DrivenEntity
    actor: "carla.Actor"
    direction: LaneChangeDirection
    start_after_m: float
    length_m: float
    last_location: "carla.Location"
    #: Driven since asked, m; since the crossing started, once it has.
    travelled_m: float
    started: bool
    #: The lane offset the crossing starts from: where the vehicle was, from
    #: the centre of the lane it goes to, m to the right.
    start_offset_m: float
    #: Driven across the lane, towards the lane it goes to, m, since the
    #: crossing started: each tick's step across the lane's own frame, which
    #: turns with the road (:meth:`TrafficManagerBackend._crossing_refused`).
    across_m: float
    #: Where :attr:`across_m` was last measured, and the unit vector across,
    #: towards the lane, last taken from a waypoint there or before.
    across_location: "carla.Location"
    across_x: float
    across_y: float
    #: Driven since that vector was taken, m.
    across_since_m: float
    #: Slowed for something in the way, so to be given its own speed back.
    slowed: bool
    #: Being given a lane offset, so to have it taken off.
    stretched: bool
    #: Its own lane changes turned off for this, so to be given them back.
    locked_lanes: bool
    #: Given a lane offset to keep while it waited to start, so to be put on
    #: it as it ends (:meth:`TrafficManagerBackend.set_lane_offset`).
    offset_set: bool

    def __init__(
        self,
        entity: DrivenEntity,
        actor: "carla.Actor",
        direction: LaneChangeDirection,
        start_after_m: float,
        length_m: float,
    ) -> None:
        self.entity = entity
        self.actor = actor
        self.direction = direction
        self.start_after_m = start_after_m
        self.length_m = length_m
        self.last_location = actor.get_location()
        self.travelled_m = 0.0
        self.started = False
        self.start_offset_m = 0.0
        self.across_m = 0.0
        self.across_location = self.last_location
        self.across_x = 0.0
        self.across_y = 0.0
        self.across_since_m = 0.0
        self.slowed = False
        self.stretched = False
        self.locked_lanes = False
        self.offset_set = False


def _lane_change_marks(
    path: List["carla.Location"],
) -> List[tuple["carla.Location", bool]]:
    """Where *path* crosses to the lane beside
    (:func:`~.final_approach.lane_changes`), and whether to the right
    (CARLA's world is left-handed: y points south)."""
    xs = [float(p.x) for p in path]
    ys = [float(p.y) for p in path]
    return [(path[i], across > 0.0) for i, across in lane_changes(xs, ys)]


def _marks_not_passed(
    path: List["carla.Location"],
    progress: int,
    left: List[tuple["carla.Location", bool]],
) -> List[tuple["carla.Location", bool]]:
    """Of *left*, the lane-change marks of *path* not yet told (the last of
    :func:`_lane_change_marks`, told from the first), those a vehicle
    *progress* points along it has not passed: those whose next point, the
    first in the lane beside, it has not come to (:attr:`_Kept.progress`;
    not the mark's own, which it comes to within :data:`_ROUTE_END_M` of
    still in its lane).  The rest it was driven past (released, by the
    scenario): told of one, it would change lanes off its path."""
    xs = [float(p.x) for p in path]
    ys = [float(p.y) for p in path]
    ahead = 0
    for i, _across in lane_changes(xs, ys):
        if i + 1 >= progress:
            ahead += 1
    keep = min(len(left), ahead)
    return left[len(left) - keep :]


class _Kept:
    """One vehicle the backend keeps from the TrafficManager's removal
    (:meth:`TrafficManagerBackend._keep_scenario_vehicles`)."""

    actor: "carla.Actor"
    moved_at: float
    check_due: float
    path: List["carla.Location"]
    progress: int
    near_route_end: bool
    checked_x: float
    checked_y: float
    checked_lookahead: float
    held: bool
    refreshed: bool
    approach: Optional[FinalApproach]
    leading_out: bool
    at_goal: bool
    goal_reached: bool
    lane_changes: List[tuple["carla.Location", bool]]

    def __init__(self, actor: "carla.Actor") -> None:
        self.actor = actor
        #: When it was last seen moving, s of the run.
        self.moved_at = 0.0
        #: When it is next looked at, s of the run; negative: not yet.
        self.check_due = -1.0
        #: The path it was last given, to give the rest of again.
        self.path = []
        #: How many points of :attr:`path` it has come within
        #: :data:`_ROUTE_END_M` of, in order (:func:`_progressed`): where on
        #: its path it is, which straight-line distance alone cannot tell on
        #: a path that comes back near itself (#1105).  Never goes back.
        self.progress = 0
        #: Whether its path's end has come near: its road is searched for a
        #: dead end only then (or without a path).
        self.near_route_end = False
        #: Where the last walk found the road going on, and how far it looked;
        #: a negative lookahead: no walk to go by.
        self.checked_x = 0.0
        self.checked_y = 0.0
        self.checked_lookahead = -1.0
        #: Taken off autopilot before a dead end, braking where it is.
        self.held = False
        #: Re-registered at least once (logged at info once).
        self.refreshed = False
        #: Driving the last of its path itself, off autopilot, before a dead
        #: end the TrafficManager would plan into (:class:`FinalApproach`).
        self.approach = None
        #: The approach drives it out of the junction it started in, to be
        #: handed back to the TrafficManager at its end.
        self.leading_out = False
        #: The approach stops it at its route's goal (:meth:`finish_at`).
        self.at_goal = False
        #: Its route is over at that goal (:meth:`end_route`), so asking it
        #: to drive again (a speed above 0, a lane change) puts it back on
        #: autopilot (#3463).
        self.goal_reached = False
        #: Where its path crosses to the lane beside, and whether to the
        #: right, in order (:func:`_lane_change_marks`): it is told to change
        #: lanes there, as its own lane changes are off.
        self.lane_changes = []


class _Draws:
    """One vehicle's own draws, as last drawn (:meth:`TrafficManagerBackend._draw_for`):
    what a background vehicle that leaves CARLA and comes back
    (``traffic=hybrid``) is given again, rather than draw anew and
    shift every later vehicle's draws (#2823)."""

    #: The actor id it was first drawn under: where it stands among the
    #: vehicles a run-wide override draws for, in the order they were spawned.
    first_id: int
    #: Its driver's quantile of the sight speed (:meth:`TrafficManagerBackend._give_quantile`).
    quantile: float
    #: Each draw, as the TrafficManager is told it (a percentage under the
    #: limit, metres, percentages); ``None``: not drawn.
    speed_difference: Optional[float]
    min_gap: Optional[float]
    ignore_lights: Optional[float]
    ignore_signs: Optional[float]
    ignore_vehicles: Optional[float]
    ignore_walkers: Optional[float]
    random_lane_changes: Optional[float]

    def __init__(self, first_id: int, quantile: float) -> None:
        self.first_id = first_id
        self.quantile = quantile
        self.speed_difference = None
        self.min_gap = None
        self.ignore_lights = None
        self.ignore_signs = None
        self.ignore_vehicles = None
        self.ignore_walkers = None
        self.random_lane_changes = None


class TrafficManagerBackend(TrafficBackend):
    """Traffic driven by CARLA's own TrafficManager.

    The default backend, and the one every existing scenario gets: vehicles the
    scenario spawned are handed to the TrafficManager after warm-up, and the
    manoeuvres a scenario asks for become TrafficManager calls.

    How its vehicles drive is :class:`~autoware_carla_scenario.traffic.parameters.VehicleParameters`
    (those :data:`~autoware_carla_scenario.traffic.parameters.VEHICLE_PARAMETER_BACKENDS`
    gives ``traffic_manager``; it has no reaction time, braking or
    acceleration of a driver to set): each vehicle draws its own value of
    each from the parameter's spread as it is first put on autopilot, and the
    TrafficManager is told it for that vehicle.  Every vehicle it drives gets
    them, the scenario's own as well as its background traffic.

    The TrafficManager has no notion of sight either, so with
    ``follow_visibility: true`` this backend gives it one (:meth:`tick`): each
    vehicle it drives is held to the speed a driver stops from within what
    they see.  Off unless asked for, so a scenario's vehicles drive as they
    always did.

    The client is injected rather than passed to each call, from either of the
    two places that already hold one: :meth:`prepare`, when
    :class:`~autoware_carla_scenario.ScenarioRunner` builds the run's context,
    or the constructor, for an entity that was only ever given a client (see
    :meth:`~autoware_carla_scenario.traffic.driven.BackendDriven.set_client`).
    A backend that was never given one says so rather than failing inside CARLA.

    Only background vehicles may be destroyed by the TrafficManager (standing
    90 s, a dead end); see "Vehicles the TrafficManager must not destroy" in
    ``docs/traffic_backends.md``.
    """

    name: ClassVar[str] = "traffic_manager"

    _config: TrafficManagerBackendConfig
    _client: Optional["carla.Client"]
    _random_seed: Optional[int]
    _closed: bool
    _background: dict[str, "carla.Actor"]
    _capped: set[int]
    _unticked: dict[str, tuple[int, float, float, float]]
    _background_count: int
    _started: bool
    _released: set[int]
    _skipped: set[int]
    _lane_changed: List[DrivenEntity]
    _lane_change_requests: List[_LaneChangeRequest]
    _lane_offsets: dict[int, float]
    _visibility: Optional[float]
    _draws: Optional[random.Random]
    _drawn: set[int]
    _quantiles: dict[int, float]
    _sighted: int
    _records: dict[int, _Draws]
    _returning: dict[int, _Draws]
    _entity_overrides: dict[int, VehicleParameters]
    _emergencies: set[int]
    _own_ignores: dict[int, tuple[float, float]]
    _autopiloted: dict[int, "carla.Actor"]
    _speed_differences: dict[int, float]
    _exact_kmh: dict[int, float]
    _held: dict[int, float]
    _sight_kmh: float
    _sight_due: float
    _kept: dict[int, _Kept]
    _desired_mps: dict[int, float]
    _given: dict[int, List["carla.Location"]]
    _route_locked: set[int]
    _crossing_locked: set[int]
    _paused: dict[int, _Kept]
    _lead_from: dict[int, "carla.Location"]
    _lead_route: dict[int, List["carla.Location"]]
    _lit: set[int]
    _own_lights: List[DrivenEntity]
    _lights_unsupported: bool

    def __init__(
        self,
        config: Optional[TrafficManagerBackendConfig] = None,
        *,
        client: Optional["carla.Client"] = None,
        vehicles: Optional[VehicleParameters] = None,
    ) -> None:
        """Create the backend.

        Args:
            config: Backend options; defaults are used when omitted.
            client: The CARLA client the TrafficManager is reached through, for
                a caller that already holds one.  :meth:`prepare` supplies it
                otherwise.
            vehicles: How its vehicles drive; the TrafficManager's defaults
                when omitted.  It drives no pedestrians, so has no pedestrian
                parameters.

        Raises:
            TrafficParameterError: If *vehicles* sets a field the
                TrafficManager does not support.
        """
        self._config = config or TrafficManagerBackendConfig()
        self._client = client
        self._random_seed = None
        self._closed = False
        #: Handle -> actor of every background vehicle spawned this run.
        self._background = {}
        #: The background vehicles given a speed of their own (their spawn
        #: speed), by actor id: exactly that speed here, whatever the road's
        #: limit, as SUMO's is a cap (:meth:`TrafficBackend.spawn_background`),
        #: so no draw of their speed factor lifts or replaces it
        #: (:meth:`_draw_for`).
        self._capped = set()
        #: Handle -> the frame a background vehicle was spawned on and where
        #: (x, y, z): until the world ticks, a client reads a new actor as
        #: not alive and at the origin (actor_destroyed).
        self._unticked = {}
        self._background_count = 0
        self._started = False
        #: Actors taken back with :meth:`release`, never handed to autopilot.
        self._released = set()
        #: Actors :meth:`start` was told are driven elsewhere (an ego).
        self._skipped = set()
        #: The vehicles this backend left lane change state on (a map with
        #: it), forgotten when the run closes: the queue keeps a finished
        #: run's scenarios, and their entities with them.
        self._lane_changed = []
        self._lane_change_requests = []
        #: Actor id -> the lane offset (m, left of the lane centre: acs's
        #: convention, not CARLA's) each vehicle keeps (:meth:`set_lane_offset`),
        #: which a stretched lane change ramps back to rather than to none.
        self._lane_offsets = {}
        #: How far drivers see, m, as last reported; ``None``: nothing set.
        self._visibility = None
        #: Every vehicle put on autopilot here, by actor id.
        self._autopiloted = {}
        # The TrafficManager keeps a percentage under the limit or an exact
        # speed for a vehicle, not both: each call drops the other, and a
        # vehicle with neither drives at the global percentage
        # (LibCarla's ``Parameters.cpp``: ``SetPercentageSpeedDifference``,
        # ``SetDesiredSpeed``, ``GetVehicleTargetVelocity``).  Its own is the
        # one given last, and an actor id is in one of these at the most.
        #: Actor id -> the percentage under the speed limit its own speed
        #: factor drew, in force; with neither, it drives at
        #: :data:`TM_DEFAULT_SPEED_DIFFERENCE_PCT`.
        self._speed_differences = {}
        #: Actor id -> the speed (km/h) it was given (``set_desired_speed``,
        #: a background vehicle's spawn speed), in force.
        self._exact_kmh = {}
        #: Actor id -> what it is held to by what its driver sees: a speed
        #: (km/h) for one with a speed in :attr:`_exact_kmh`, else a
        #: percentage under the limit.
        self._held = {}
        #: The speed (km/h) vehicles are held to by sight; negative: none.
        self._sight_kmh = -1.0
        #: The simulated time the vehicles held to sight are worked out again.
        self._sight_due = 0.0
        #: Each vehicle's parameter draws, reseeded by prepare(); the actors
        #: that have theirs.
        self._draws = None
        self._drawn = set()
        #: Actor id -> its driver's quantile of the sight speed
        #: (:meth:`_sight_limit_kmh`), given with its first draw; how many
        #: vehicles were given one this run.
        self._quantiles = {}
        self._sighted = 0
        #: Actor id -> its draws and quantile, as last drawn: given its first
        #: draw.
        self._records = {}
        #: Actor id -> the draws of a background vehicle back in CARLA under
        #: a new actor (:meth:`_spawn_background_actor`), sent again in place
        #: of a first draw when it is put on autopilot.
        self._returning = {}
        #: Actor id -> what the entity overrides of its vehicle
        #: (:meth:`override_entity_parameters`) set, layered in order: its
        #: draws take these over the run's parameters, whenever they are made.
        self._entity_overrides = {}
        #: The emergency vehicles on a call (:meth:`set_emergency`), by actor
        #: id: they run red lights and stop signs whatever they drew.
        self._emergencies = set()
        #: Actor id -> its own draws of ``ignore_lights`` and
        #: ``ignore_signs`` (percentages; 0 undrawn), which an emergency
        #: vehicle goes back to off duty.
        self._own_ignores = {}
        #: Every vehicle on autopilot but a background one, by actor id.
        self._kept = {}
        #: The speed (m/s) each vehicle was last asked to hold, by actor id.
        self._desired_mps = {}
        #: The path each vehicle was last given, by actor id, kept or not yet.
        self._given = {}
        #: The vehicles :meth:`follow_route` turned the TrafficManager's own
        #: lane changes off for, until their route ends.
        self._route_locked = set()
        #: The vehicles a delayed or stretched :meth:`change_lane` turned them
        #: off for, until the crossing ends.  Two reasons kept apart: the end
        #: of one gives the lane changes back only if the other does not hold
        #: (:meth:`_unlock_lanes`), and either keeps them off at the first
        #: draw.
        self._crossing_locked = set()
        #: Kept vehicles taken back (:meth:`release_actor`), by actor id: their
        #: path and their progress along it, which goes on while the scenario
        #: drives them, for when they are resumed.
        self._paused = {}
        #: Vehicles given a route from a junction's mouth before they were
        #: kept (at their init, or while released), by actor id: where the
        #: route starts and its points, to drive them out of the junction
        #: from when they are put on autopilot (:meth:`_lead_out`).
        self._lead_from = {}
        self._lead_route = {}
        #: The vehicles whose lights the TrafficManager switches
        #: (``update_vehicle_lights``), by actor id: each it drives, but the
        #: ego and one whose lights the scenario took (:meth:`take_lights`).
        self._lit = set()
        #: The entities whose lights the scenario took: never lit by the
        #: TrafficManager again this run, under whatever actor they have
        #: (one respawned is still the scenario's to light).
        self._own_lights = []
        #: The TrafficManager has no ``update_vehicle_lights`` (a stand-in for
        #: one): not asked again this run.
        self._lights_unsupported = False
        if vehicles is not None:
            self.set_vehicle_parameters(vehicles)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def port(self) -> int:
        """Port the TrafficManager is reached on."""
        return self._config.port

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def prepare(self, context: TrafficContext) -> None:
        """Put the TrafficManager in step with the world and seed it.

        Synchronous mode and the seed are set here, before anything is spawned,
        because the seed only decides anything if it is set before the first
        ``set_autopilot`` call -- which is what makes a run reproducible.
        """
        self._closed = False
        if context.client is not None:
            self._client = context.client
        self._random_seed = context.random_seed

        tm = self._require_tm("prepare")
        if tm is None:
            return
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(context.random_seed)
        # What a vehicle with no speed of its own drives at, and is given back
        # after a hold to sight: LibCarla's default, set rather than assumed.
        tm.global_percentage_speed_difference(TM_DEFAULT_SPEED_DIFFERENCE_PCT)
        # Each vehicle's draws, from the run's seed: the same seed, the same
        # drivers, in the order the vehicles are put on autopilot.
        self._draws = None

    def start(
        self, world: "carla.World", *, skip_actor_ids: Collection[int] = ()
    ) -> None:
        """Hand every vehicle that is not driven elsewhere to the TrafficManager."""
        self._started = True
        skip = set(skip_actor_ids)
        self._skipped = skip
        enabled = 0
        background = {actor.id for actor in self._background.values()}
        # In the order they were spawned (CARLA hands ids out in that order),
        # not LibCarla's list order: each draws what it drew the run before.
        for actor in sorted(world.get_actors().filter("vehicle.*"), key=_actor_id):
            if actor.id in skip or actor.id in self._released:
                continue
            self._autopilot(actor, keep=actor.id not in background)
            enabled += 1
        if enabled:
            logger.info("Autopilot enabled on %d vehicle(s)", enabled)
        if skip:
            logger.info(
                "Autopilot skipped for %s — external control expected",
                ", ".join(str(actor_id) for actor_id in sorted(skip)),
            )

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Keep the scenario's vehicles from the TrafficManager's removal
        (:meth:`_keep_scenario_vehicles`), and hold the traffic to what its
        drivers see, with ``follow_visibility``.

        The TrafficManager has no notion of sight:
        its vehicles know where every actor is, fog or not
        (:mod:`autoware_carla_scenario.visibility`).  With
        ``follow_visibility: true`` each vehicle it drives is held to the
        speed its driver keeps in the visibility the run's weather set: the
        weather rules' ``sight_speed``, which reads the visibility, at the
        driver's own quantile
        (:func:`~autoware_carla_scenario.visibility.sight_speed_at`, for SUMO's
        default car's reaction and braking; never above the speed it stops
        from within the visibility), never faster than it drives
        anyway, worked out again every :data:`SIGHT_UPDATE_S` and whenever the
        visibility changes.  A vehicle given a speed of its own
        (``set_desired_speed``, a background vehicle's spawn speed) is given
        the lesser of that and the sight speed, so a stop stays a stop; any
        other, a percentage under its road's speed limit, never less than its
        own speed factor's.  Released, each gets its own back: its speed, or
        its percentage.  Without ``follow_visibility``, the visibility is only
        logged, with the speed it would hold a car to.

        Each vehicle follows it as its own parameters say
        (:meth:`_follows_visibility`): an entity override
        (``TrafficParametersAction`` with ``entity_name``) turns it on or off
        for that vehicle alone, whatever the run's.
        """
        self._keep_scenario_vehicles(world, elapsed)
        self._carry_out_lane_changes(world)
        seen = world_visibility(episode_of(world))
        follows = self._any_follows_visibility()
        changed = seen != self._visibility
        if changed:
            self._visibility = seen
            self._log_sight(seen, follows)
        # Negative: no hold, so every vehicle held is given its own back (no
        # visibility any more, or follow_visibility turned off during the run).
        limit_kmh = -1.0
        if follows and seen is not None:
            # The default car's median: each vehicle is held to its own
            # (_sight_limit_kmh).
            limit_kmh = sight_speed_at(seen) * 3.6
        if limit_kmh < 0.0 and len(self._held) == 0:
            self._sight_kmh = limit_kmh
            return
        if follows and not changed and elapsed < self._sight_due:
            return
        self._sight_due = elapsed + SIGHT_UPDATE_S
        tm = self._require_tm("follow_visibility")
        if tm is None:
            return
        self._sight_kmh = limit_kmh
        for actor_id, actor in list(self._autopiloted.items()):
            if not actor.is_alive:
                # Destroyed since it was put on autopilot: forgotten.
                del self._autopiloted[actor_id]
                if actor_id in self._held:
                    del self._held[actor_id]
                continue
            if actor_id in self._released:
                continue
            try:
                self._hold_to_sight(tm, actor, self._sight_limit_kmh(actor_id))
            except RuntimeError:
                continue  # destroyed under us: forgotten at the next update

    def _any_follows_visibility(self) -> bool:
        """Whether any vehicle may follow the visibility: the run's
        parameters ask for it, or an entity override does for its vehicle."""
        if self.vehicle_parameters.follow_visibility is True:
            return True
        for overrides in self._entity_overrides.values():
            if overrides.follow_visibility is True:
                return True
        return False

    def _follows_visibility(self, actor_id: int) -> bool:
        """Whether vehicle *actor_id* follows the visibility: its entity
        overrides' ``follow_visibility`` where they set it, else the run's
        (what :meth:`_parameters_of` merges, without building the merge)."""
        if actor_id in self._entity_overrides:
            own = self._entity_overrides[actor_id].follow_visibility
            if own is not None:
                return own is True
        return self.vehicle_parameters.follow_visibility is True

    def _sight_limit_kmh(self, actor_id: int) -> float:
        """The speed, km/h, vehicle *actor_id*'s driver keeps in the
        visibility it is held to: the weather rules' ``sight_speed`` at the
        driver's own quantile (:meth:`_give_quantile`), for SUMO's default
        car; negative when nothing holds it (no visibility, or it does not
        follow it: :meth:`_follows_visibility`), or it is not on autopilot."""
        seen = self._visibility
        if self._sight_kmh < 0.0 or seen is None:
            return -1.0
        if actor_id not in self._quantiles:
            return -1.0
        if not self._follows_visibility(actor_id):
            return -1.0
        return sight_speed_at(seen, self._quantiles[actor_id]) * 3.6

    def _give_quantile(self, actor_id: int) -> None:
        """Give vehicle *actor_id*'s driver its quantile of the sight speed,
        with its first draw: :func:`~autoware_carla_scenario.visibility.driver_quantile`
        of the run's seed and how many vehicles were given one before it.

        Not of its actor id, which climbs for the life of the server and
        shifts with every actor spawned before it, nor from the parameter
        draws, which would then each shift: the same seed, the same drivers,
        in the order the vehicles are put on autopilot, whatever ran on the
        server before."""
        self._quantiles[actor_id] = driver_quantile(
            f"{self._random_seed}:sight:{self._sighted}"
        )
        self._sighted += 1

    def _hold_to_sight(
        self, tm: "carla.TrafficManager", actor: "carla.Actor", limit_kmh: float
    ) -> None:
        """Hold *actor* to *limit_kmh*, never faster than its own speed; a
        negative *limit_kmh* gives it its own back.

        One with a speed of its own (:attr:`_exact_kmh`) is given a speed:
        a percentage would drop it in the TrafficManager.  Any other is given
        a percentage under its road's speed limit, from its own.
        """
        actor_id = int(actor.id)
        vehicle = _vehicle(actor)
        exact = actor_id in self._exact_kmh
        if exact:
            own = self._exact_kmh[actor_id]
            wanted = own
            if limit_kmh >= 0.0:
                wanted = min(own, limit_kmh)
            tolerance = _SIGHT_TOLERANCE_KMH
        else:
            own = self._speed_differences.get(actor_id, TM_DEFAULT_SPEED_DIFFERENCE_PCT)
            wanted = own
            if limit_kmh >= 0.0:
                road_kmh = float(vehicle.get_speed_limit())
                if road_kmh > 0.0:
                    wanted = max(own, 100.0 * (1.0 - limit_kmh / road_kmh))
            tolerance = _SIGHT_TOLERANCE_PCT
        if actor_id in self._held:
            # Its own back exactly, however near the hold was to it.
            if wanted != own and abs(self._held[actor_id] - wanted) < tolerance:
                return
        elif wanted == own:
            return  # never held, and not to be
        if exact:
            tm.set_desired_speed(vehicle, wanted)
        else:
            tm.vehicle_percentage_speed_difference(vehicle, wanted)
        if wanted == own:
            del self._held[actor_id]
        else:
            self._held[actor_id] = wanted

    def _log_sight(self, seen: Optional[float], follows: bool) -> None:
        """Say how far drivers see now, and what that does to the traffic."""
        if seen is None:
            logger.info("TrafficManager: no visibility set any more")
            return
        logger.info(
            "TrafficManager: drivers see %.0f m, so traffic %s about %.0f km/h "
            "(the weather rules' sight_speed, its median for a car braking at "
            "%.1f m/s² after %.1f s; each driver keeps its own)%s",
            seen,
            "drives" if follows else "that follows it would drive",
            sight_speed_at(seen) * 3.6,
            DEFAULT_DECEL,
            DEFAULT_REACTION_S,
            ""
            if follows
            else "; traffic.vehicles.follow_visibility is not on, and its "
            "vehicles drive as before",
        )

    def close(self) -> None:
        """Shut the TrafficManager down so the next run gets a fresh one.

        Resets its ``InMemoryMap`` cache and internal state.  Safe to call twice
        and safe to call after a failed :meth:`prepare`, because teardown runs
        whatever happened during the run.

        A step that fails is logged and the rest still runs: above all the
        parameters are put back (or the next case would draw this one's
        overrides) and the TrafficManager is shut down.
        """
        # First: nothing below may keep a finished run's map on its vehicles.
        for entity in self._lane_changed:
            try:
                entity.forget_lane_change()
            except Exception:  # noqa: BLE001 - teardown must go on
                logger.warning(
                    "TrafficManager: forgetting a lane change failed", exc_info=True
                )
        self._lane_changed = []
        self._lane_change_requests = []
        self._lane_offsets = {}
        for actor in self._background.values():
            try:
                actor.destroy()
            except RuntimeError:
                pass
        self._background = {}
        self._capped = set()
        self._unticked = {}
        self._background_count = 0
        self._started = False
        self._released = set()
        self._skipped = set()
        self._visibility = None
        self._autopiloted = {}
        self._speed_differences = {}
        self._exact_kmh = {}
        self._held = {}
        self._sight_kmh = -1.0
        self._sight_due = 0.0
        self._drawn = set()
        self._quantiles = {}
        self._sighted = 0
        self._records = {}
        self._returning = {}
        # Actor ids are reused across runs: none keeps a finished run's.
        self._entity_overrides = {}
        self._emergencies = set()
        self._own_ignores = {}
        self._draws = None
        self._kept = {}
        self._desired_mps = {}
        self._given = {}
        self._route_locked = set()
        self._crossing_locked = set()
        self._paused = {}
        self._lead_from = {}
        self._lead_route = {}
        self._lit = set()
        self._own_lights = []
        self._lights_unsupported = False
        try:
            self._restore_parameters()
        except Exception:  # noqa: BLE001 - the shut-down must still run
            logger.warning(
                "TrafficManager: restoring the parameters failed", exc_info=True
            )
        if self._closed or self._client is None:
            return
        self._closed = True
        try:
            self._client.get_trafficmanager(self.port).shut_down()
        except Exception:
            logger.warning("TrafficManager shut down failed", exc_info=True)
        else:
            logger.info("TrafficManager shut down")

    def describe(self) -> dict[str, Any]:
        """Return the backend name, its port and the seed it was given."""
        out = super().describe()
        out["port"] = self.port
        out["random_seed"] = self._random_seed
        out["follow_visibility"] = self.vehicle_parameters.follow_visibility is True
        out["visibility_m"] = self._visibility
        return out

    # ------------------------------------------------------------------
    # Background traffic
    # ------------------------------------------------------------------

    def spawn_background(
        self,
        world: "carla.World",
        transform: "carla.Transform",
        *,
        speed_kmh: float,
        blueprint: Optional[str] = None,
    ) -> Optional[str]:
        """Spawn a CARLA vehicle on the driving lane at *transform* and give it
        to the TrafficManager.

        *transform* is snapped to the nearest ``Driving`` lane's centre, as
        SUMO puts its vehicle on its nearest lane, and refused (``None``,
        logged) where that is farther than
        :data:`~.base.BACKGROUND_MAX_OFFSET_M`: a crosswalk, a footway, the
        middle of a junction's plaza.  Where the nearest lane runs more than
        90 degrees from *transform*'s yaw (a spot near a two-way road's centre
        line), the lane beside it that runs *transform*'s way is taken
        instead, or the spot is refused: a vehicle is never put facing
        traffic.  The vehicle faces along the lane, not exactly at
        *transform*'s yaw: the TrafficManager drives it along its lane, so one
        put askew would swerve at once, and SUMO's departs along its lane too.

        One spawned before :meth:`start` is put on autopilot there, with every
        other vehicle; one spawned during the run is put on it at once.  It is
        given exactly *speed_kmh* (``set_desired_speed``) and starts at it.
        LibCarla uses an exact desired speed as it is, not capped by the
        road's speed limit (``Parameters::GetVehicleTargetVelocity``), so on a
        road limited below it the vehicle still aims for *speed_kmh*, where
        SUMO's is capped by the limit (:meth:`TrafficBackend.spawn_background`).
        """
        speed_kmh = check_background_speed(speed_kmh)
        return self._spawn_background_actor(
            world,
            transform,
            blueprint or _BACKGROUND_BLUEPRINT,
            speed_kmh,
            speed_kmh / 3.6,
        )

    def _spawn_background_actor(
        self,
        world: "carla.World",
        transform: "carla.Transform",
        blueprint: str,
        speed_kmh: Optional[float],
        start_mps: float,
        handle: str = "",
        draws: Optional[_Draws] = None,
    ) -> Optional[str]:
        """Spawn background vehicle *handle* (a new one when empty) as
        :meth:`spawn_background` describes, starting at *start_mps* and capped
        at *speed_kmh* (``None``: at the TrafficManager's own speed); its
        handle, or ``None`` where it was refused or the spot is taken.

        *draws* are those it had before it left CARLA (:meth:`_take_draws`):
        put on autopilot, it is given them again, and its quantile, in place
        of a first draw, which would take new ones from the run's stream and
        shift every later vehicle's (#2823)."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        lane = _background_lane(world, transform)
        if lane is None:
            return None
        on_lane: "carla.Transform" = lane
        library = world.get_blueprint_library()
        found = library.filter(blueprint)
        if len(found) == 0:
            logger.warning("No vehicle blueprint %r for background traffic", blueprint)
            return None
        if not handle:
            self._background_count += 1
            handle = f"background{self._background_count}"
        chosen = found[0]
        if chosen.has_attribute("role_name"):
            chosen.set_attribute("role_name", handle)
        lifted = carla.Transform(
            carla.Location(
                on_lane.location.x, on_lane.location.y, on_lane.location.z + 0.5
            ),
            carla.Rotation(0.0, on_lane.rotation.yaw, 0.0),
        )
        actor = world.try_spawn_actor(chosen, lifted)
        if actor is None:
            return None  # The spot is taken; the caller tries elsewhere.
        self._background[handle] = actor
        if draws is not None:
            self._returning[int(actor.id)] = draws
        if speed_kmh is not None:
            # Capped: no later draw lifts the cap.  During the run the first
            # draw (in _autopilot() below) still sends a speed difference;
            # _give_speed() then sets the cap, which wins (#2713).
            self._capped.add(int(actor.id))
        frame = _frame_of(world)
        if frame >= 0:
            self._unticked[handle] = (
                frame,
                float(lifted.location.x),
                float(lifted.location.y),
                float(lifted.location.z),
            )
        forward = lifted.get_forward_vector()
        actor.set_target_velocity(
            carla.Vector3D(forward.x * start_mps, forward.y * start_mps, 0.0)
        )
        if self._started:
            self._autopilot(actor, keep=False)
        if speed_kmh is not None:
            tm = self._require_tm("spawn_background")
            if tm is not None:
                # Exactly the cap asked for, as SUMO gives it: no floor (#967).
                self._give_speed(tm, actor, speed_kmh)
        return handle

    def background_vehicles(
        self, world: "carla.World"
    ) -> dict[str, tuple[float, float, Optional[float]]]:
        """Every background vehicle still in the world, at its ``(x, y, z)``."""
        out: dict[str, tuple[float, float, Optional[float]]] = {}
        frame = _frame_of(world)
        for handle, actor in list(self._background.items()):
            spawned = self._spawned_at(handle, frame)
            if spawned is not None:
                # Spawned on this frame: where it was put, not the origin a
                # client reads it at until the world ticks.
                z_spawned: Optional[float] = spawned[2]
                out[handle] = (spawned[0], spawned[1], z_spawned)
                continue
            # Not by a RuntimeError alone: only the handle whose destroy() was
            # called raises one, and a vehicle the TrafficManager or the server
            # destroyed would stay counted, standing at the origin (#2245).
            if actor_destroyed(actor):
                self._drop_background(handle)
                continue
            try:
                location = actor.get_location()
            except RuntimeError:
                self._drop_background(handle)  # Destroyed under us.
                continue
            z: Optional[float] = location.z
            out[handle] = (location.x, location.y, z)
        return out

    def background_actors(self, world: "carla.World") -> dict[str, "carla.Actor"]:
        """Every background vehicle, by its handle, which is its ``role_name``;
        a destroyed one is no agent of the scene, so never chosen."""
        out: dict[str, "carla.Actor"] = {}
        frame = _frame_of(world)
        for handle, actor in list(self._background.items()):
            if self._spawned_at(handle, frame) is None and actor_destroyed(actor):
                self._drop_background(handle)
                continue
            out[handle] = actor
        return out

    def _spawned_at(
        self, handle: str, frame: int
    ) -> Optional[tuple[float, float, float]]:
        """Where background vehicle *handle* was spawned, if that was on
        *frame*, the world's frame now; ``None`` once the world has ticked
        since (the record is dropped then), or where no frame was read.

        Until the world ticks a client has no snapshot of a new actor: it
        reads it as not alive, at the origin, so it is not taken for one
        destroyed elsewhere (:func:`.base.actor_destroyed`) -- a second
        source, a sink or an adversity on the same phase as the spawn."""
        if handle not in self._unticked:
            return None
        record = self._unticked[handle]
        if frame >= 0 and record[0] == frame:
            return (record[1], record[2], record[3])
        del self._unticked[handle]
        return None

    def _drop_background(self, handle: str) -> None:
        """Forget background vehicle *handle*, destroyed by something else
        (the TrafficManager, after it stood too long, or the server): its
        id may be another vehicle's next."""
        actor = self._background.pop(handle)
        if handle in self._unticked:
            del self._unticked[handle]
        self._forget_actor(int(actor.id))

    def released_background(self, world: "carla.World") -> set[str]:
        """The background vehicles taken off autopilot for an adversity
        (:meth:`release_actor`) and not resumed yet."""
        del world
        return {
            handle
            for handle, actor in self._background.items()
            if actor.id in self._released
        }

    def remove_background(self, world: "carla.World", handle: str) -> None:
        """Destroy the background vehicle *handle*."""
        if handle not in self._background:
            return
        actor = self._background.pop(handle)
        if handle in self._unticked:
            del self._unticked[handle]
        self._forget_actor(int(actor.id))
        try:
            actor.destroy()
        except RuntimeError:
            pass

    # ------------------------------------------------------------------
    # Manoeuvres
    # ------------------------------------------------------------------

    def change_lane(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        direction: LaneChangeDirection,
        start_after_m: float = 0.0,
        lane_change_length_m: float = 0.0,
    ) -> bool:
        """Move *entity* one lane in *direction*.

        Records the lane aimed at on the entity so :meth:`lane_change_finished`
        can tell a completed manoeuvre from a vehicle that merely drove onto the
        next road: lane ids are scoped to a road, so ``(road_id, lane_id)``
        changes without the vehicle having moved sideways at all.  Its
        waypoint is kept too, so the lane can be followed onto the roads after
        it should the vehicle settle there.

        The bookkeeping lives on the entity rather than here because it is the
        state of *that vehicle's* manoeuvre: a backend is shared by every
        vehicle in the run, and the entity is the one thing there is exactly one
        of per manoeuvre.

        With *start_after_m*, the TrafficManager is told only once the vehicle
        has driven that far.  With *lane_change_length_m*, the crossing is
        stretched over that much driving: the TrafficManager has no setting for
        it (it crosses in 1.5 s of driving, between 5 m and 20 m), so the vehicle
        is told to change lanes with a lane offset that keeps it where it is,
        and the offset is taken down to nothing as it drives
        (:meth:`_carry_out_lane_changes`).

        The TrafficManager then looks for vehicles to follow only along the lane
        it goes to, so a stretched crossing also slows for one ahead anywhere
        between where the vehicle is and that lane's centre, and stops crossing
        while it stands.  Vehicles beside and behind it are not looked at.

        Returns:
            Whether the request was taken up
            (:meth:`TrafficBackend.change_lane`): ``False`` with no actor or
            TrafficManager, and for one started at once with no lane that way
            to change into (warned of), which :meth:`lane_change_finished`
            never sees settled (#2898).  One asked for after some driving is
            taken up; with no lane that way when it is to start, it is
            dropped (:meth:`lane_change_dropped`).
        """
        actor = _require_actor(entity, "change_lane")
        if actor is None:
            return False
        tm = self._require_tm("change_lane")
        if tm is None:
            return False
        if self._go_on_from_goal(actor, "asked to change lanes"):
            self._warn_standing(actor)
        else:
            self._warn_driven_to_goal(actor, "a lane change")

        # Asked again: the new request replaces one still being carried out.
        for pending in self._lane_change_requests:
            if pending.entity is entity:
                self._end_lane_change_request(pending, tm)
                self._lane_change_requests.remove(pending)
                break
        if start_after_m > 0.0 or lane_change_length_m > 0.0:
            entity._lane_change_target = None
            entity._lane_change_dropped = False
            request = _LaneChangeRequest(
                entity, actor, direction, start_after_m, lane_change_length_m
            )
            # Its own lane changes would have it cross elsewhere, or round
            # what is in the way, or back.
            actor_id = int(actor.id)
            if actor_id not in self._crossing_locked:
                if actor_id not in self._route_locked:
                    tm.auto_lane_change(_vehicle(actor), False)
                self._crossing_locked.add(actor_id)
                request.locked_lanes = True
            self._lane_change_requests.append(request)
            if start_after_m > 0.0:
                return True
            self._start_lane_change_request(request, tm, world)
            return entity._lane_change_target is not None
        aimed = self._aim_lane_change(entity, actor, world, direction)
        tm.force_lane_change(_vehicle(actor), direction.to_carla_bool())
        logger.info(
            "%s: forced a %s lane change", _entity_name(entity), direction.value
        )
        return aimed is not None

    def lane_change_dropped(self, entity: DrivenEntity, world: "carla.World") -> bool:
        """Whether *entity*'s lane change, taken up to start after some
        driving, found no lane that way to change into when it was to start
        (warned of, :meth:`_aim_lane_change`): it is never carried out
        (:meth:`TrafficBackend.lane_change_dropped`, #2898)."""
        return bool(getattr(entity, "_lane_change_dropped", False))

    def cancel_lane_change(self, entity: DrivenEntity, world: "carla.World") -> None:
        """Drop *entity*'s lane change still waiting for its ``start_after_m``
        or still being stretched over its ``lane_change_length_m``
        (:meth:`TrafficBackend.cancel_lane_change`): the vehicle is left to the
        TrafficManager, its lane offset put back to the one it keeps (none
        unless :meth:`set_lane_offset`) and its own speed and lane changes
        given back (:meth:`_end_lane_change_request`).  A lane change
        that is done, or that was forced at once, has no request left to drop.
        """
        for pending in self._lane_change_requests:
            if pending.entity is entity:
                tm = self._require_tm("cancel_lane_change")
                if tm is not None:
                    self._end_lane_change_request(pending, tm)
                self._lane_change_requests.remove(pending)
                logger.info(
                    "%s: the %s lane change asked for was cancelled",
                    _entity_name(entity),
                    pending.direction.value,
                )
                return

    def set_lane_offset(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        offset_m: float,
        *,
        ending_lane_change: bool = False,
    ) -> None:
        """Have the TrafficManager keep *entity*'s vehicle *offset_m* metres
        left of its lane's centre from now on, whatever route it drives
        (:meth:`TrafficBackend.set_lane_offset`).

        CARLA's ``TrafficManager.vehicle_lane_offset`` takes the offset with
        positive to the *right* of the centre line (its docs: "positive values
        imply a right offset"), acs's ``t`` positive to the left: the value is
        sent negated.  It is kept here, in acs's convention, so a stretched
        lane change ramps back to it and ends on it rather than on the centre
        (:meth:`_carry_out_lane_changes`, :meth:`_end_lane_change_request`).
        The TrafficManager keeps it across autopilot switches; it is forgotten
        with the actor.  A stretched lane change under way takes the vehicle
        to it as it ends, rather than jump there now; with
        *ending_lane_change* (a lane change's own target offset) one still
        to start ends on it too, rather than the vehicle moving there in its
        old lane first.
        """
        actor = _require_actor(entity, "set_lane_offset")
        if actor is None:
            return
        tm = self._require_tm("set_lane_offset")
        if tm is None:
            return
        self._lane_offsets[int(actor.id)] = float(offset_m)
        logger.info(
            "%s: keeps %.2f m %s of its lane's centre",
            _entity_name(entity),
            abs(offset_m),
            "left" if offset_m >= 0.0 else "right",
        )
        for pending in self._lane_change_requests:
            # A stretched crossing under way ramps to it as it ends, and one
            # still to start starts from where the vehicle is and ends on it
            # (or, not stretched, is left on it as it is forced): the vehicle
            # does not move there in its old lane first.
            if pending.entity is not entity:
                continue
            if pending.started and pending.stretched:
                return
            if ending_lane_change and not pending.started:
                pending.offset_set = True
                return
        tm.vehicle_lane_offset(_vehicle(actor), self._carla_lane_offset(actor))

    def _carla_lane_offset(self, actor: "carla.Actor") -> float:
        """The lane offset *actor* keeps, as CARLA's TrafficManager takes it
        (m, positive right; :meth:`set_lane_offset`): ``0.0`` unless set."""
        return 0.0 - self._lane_offsets.get(int(actor.id), 0.0)

    def _aim_lane_change(
        self,
        entity: DrivenEntity,
        actor: "carla.Actor",
        world: "carla.World",
        direction: LaneChangeDirection,
    ) -> Optional["carla.Waypoint"]:
        """Record the lane *entity* goes to (:meth:`change_lane`), and return
        its waypoint beside the vehicle; ``None`` when there is no such lane."""
        carla_map = run_carla_map(world)
        here = carla_map.get_waypoint(actor.get_location(), project_to_road=True)
        neighbour: Optional["carla.Waypoint"] = None
        if here is not None:
            origin: "carla.Waypoint" = here
            neighbour = _adjacent_lane(origin, direction)
            if neighbour is not None:
                beside: "carla.Waypoint" = neighbour
                if not _same_direction(origin, beside):
                    # An oncoming lane, which the TrafficManager never changes
                    # into: an offset measured from it would swing the vehicle
                    # into the oncoming traffic (#2902).
                    neighbour = None
        entity._lane_change_target = None
        entity._lane_change_waypoint = neighbour
        entity._lane_change_ahead = None
        entity._lane_change_horizon_m = 0.0
        entity._lane_change_origin = here
        entity._lane_change_origin_ahead = None
        entity._lane_change_crossed = False
        # Nothing to change into: the request is dropped, whether it was to
        # start at once (refused, change_lane) or after some driving.
        entity._lane_change_dropped = neighbour is None
        if neighbour is not None:
            lane: "carla.Waypoint" = neighbour
            entity._lane_change_target = _lane_key_of(lane)
        entity._lane_change_map = carla_map
        # Once, however many lanes it changes: close() resets each (#2713).
        if not any(entity is changed for changed in self._lane_changed):
            self._lane_changed.append(entity)
        if neighbour is None:
            logger.warning(
                "%s: no lane %s to change into",
                _entity_name(entity),
                direction.value,
            )
        return neighbour

    def _carry_out_lane_changes(self, world: "carla.World") -> None:
        """Start each asked-for lane change once its vehicle has driven far
        enough, and take a started one's lane offset down as it drives."""
        if len(self._lane_change_requests) == 0:
            return
        tm = self._require_tm("change_lane")
        if tm is None:
            return
        for request in list(self._lane_change_requests):
            if not request.actor.is_alive:
                self._lane_change_requests.remove(request)
                continue
            location = request.actor.get_location()
            request.travelled_m += location.distance(request.last_location)
            request.last_location = location
            if not request.started:
                if request.travelled_m < request.start_after_m:
                    continue
                self._start_lane_change_request(request, tm, world)
                if request not in self._lane_change_requests:
                    continue
            # One lookup a tick, for the drift and for what is in the way.
            waypoint = run_carla_map(world).get_waypoint(location, project_to_road=True)
            if self._crossing_refused(request, location, waypoint):
                logger.warning(
                    "%s: moved %.2f m away from the lane to its %s in the first %.1f m "
                    "of the crossing, so the TrafficManager is taken to have "
                    "refused the lane change; its lane offset is put back and "
                    "the lane change left to the TrafficManager",
                    _entity_name(request.entity),
                    -request.across_m,
                    request.direction.value,
                    request.travelled_m,
                )
                self._end_lane_change_request(request, tm)
                self._lane_change_requests.remove(request)
                continue
            progress = request.travelled_m / request.length_m
            if progress >= 1.0:
                self._end_lane_change_request(request, tm)
                self._lane_change_requests.remove(request)
                continue
            # From where it was to the lane offset it keeps (none by default).
            base = self._carla_lane_offset(request.actor)
            offset = base + (request.start_offset_m - base) * 0.5 * (
                1.0 + math.cos(math.pi * progress)
            )
            tm.vehicle_lane_offset(_vehicle(request.actor), offset)
            self._slow_for_way_ahead(request, tm, world, offset, location, waypoint)

    def _start_lane_change_request(
        self,
        request: _LaneChangeRequest,
        tm: "carla.TrafficManager",
        world: "carla.World",
    ) -> None:
        """Tell the TrafficManager to change lanes, from a lane offset that
        keeps the vehicle where it is when the crossing is to be stretched."""
        entity = request.entity
        actor = request.actor
        direction = request.direction
        neighbour = self._aim_lane_change(entity, actor, world, direction)
        here = entity._lane_change_origin
        vehicle = _vehicle(actor)
        request.started = True
        request.travelled_m = 0.0
        stretched = False
        if request.length_m > 0.0 and neighbour is not None and here is not None:
            lane: "carla.Waypoint" = neighbour
            origin: "carla.Waypoint" = here
            if _lane_change_allowed(origin, direction):
                location = actor.get_location()
                centre = lane.transform.location
                right = lane.transform.get_right_vector()
                offset = (location.x - centre.x) * right.x + (
                    location.y - centre.y
                ) * right.y
                request.start_offset_m = offset
                request.across_m = 0.0
                request.across_location = location
                sign = -1.0 if offset > 0.0 else 1.0
                request.across_x = sign * right.x
                request.across_y = sign * right.y
                request.across_since_m = 0.0
                tm.vehicle_lane_offset(vehicle, offset)
                stretched = True
            else:
                # An offset would carry it the wrong way: the TrafficManager
                # is taken to make no lane change the marking forbids, or in
                # a junction (_lane_change_allowed; not checked against a
                # CARLA here).
                logger.warning(
                    "%s: a lane change %s is not allowed here",
                    _entity_name(entity),
                    direction.value,
                )
        request.stretched = stretched
        tm.force_lane_change(vehicle, direction.to_carla_bool())
        logger.info(
            "%s: forced a %s lane change over %.1f m",
            _entity_name(entity),
            direction.value,
            request.length_m,
        )
        if not stretched:
            self._end_lane_change_request(request, tm)
            self._lane_change_requests.remove(request)

    def _crossing_refused(
        self,
        request: _LaneChangeRequest,
        location: "carla.Location",
        waypoint: Optional["carla.Waypoint"],
    ) -> bool:
        """Whether a crossing's vehicle, at *location* on the lane of
        *waypoint*, is moving away from the lane it goes to: the
        TrafficManager took no lane change, and the lane offset is carrying it
        the other way.

        The drift is added up a tick at a time across the lane the vehicle is
        on, whose right vector turns with the road: along a fixed direction,
        following a bend toward its outside reads as drifting the wrong way,
        by about d²/2R over d m of a bend of radius R (#4456).  Each step is
        taken across the mean of the frames at its two ends, which on a
        circular bend is square to the step along the lane.  A frame that
        turned faster than a lane bends
        (:data:`_CROSSING_FRAME_TURN_RAD_PER_M`) is another lane's, and the
        last one taken is kept."""
        if request.travelled_m > _CROSSING_REFUSED_WITHIN_M:
            return False
        start = request.across_location
        request.across_since_m += location.distance(start)
        across_x = request.across_x
        across_y = request.across_y
        if waypoint is not None:
            lane: "carla.Waypoint" = waypoint
            # In a junction the waypoint may be another road's.
            if not lane.is_junction:
                right = lane.transform.get_right_vector()
                # Towards the lane it goes to, whichever way the lane runs.
                dot = right.x * across_x + right.y * across_y
                sign = 1.0 if dot >= 0.0 else -1.0
                turn = math.atan2(
                    abs(right.x * across_y - right.y * across_x), sign * dot
                )
                bound = (
                    request.across_since_m * _CROSSING_FRAME_TURN_RAD_PER_M
                    + _CROSSING_FRAME_TURN_SLACK_RAD
                )
                if turn <= bound:
                    across_x = sign * right.x
                    across_y = sign * right.y
                    request.across_since_m = 0.0
        mean_x = 0.5 * (request.across_x + across_x)
        mean_y = 0.5 * (request.across_y + across_y)
        norm = math.hypot(mean_x, mean_y)
        if norm > 0.0:
            mean_x /= norm
            mean_y /= norm
        request.across_m += (location.x - start.x) * mean_x + (
            location.y - start.y
        ) * mean_y
        request.across_location = location
        request.across_x = across_x
        request.across_y = across_y
        return request.across_m < -_CROSSING_REFUSED_M

    def _end_lane_change_request(
        self, request: _LaneChangeRequest, tm: "carla.TrafficManager"
    ) -> None:
        """Leave the vehicle to the TrafficManager: back to the lane offset it
        keeps (:meth:`set_lane_offset`; none by default), and its own speed and
        lane changes back."""
        if not request.actor.is_alive:
            return
        if request.locked_lanes:
            request.locked_lanes = False
            self._unlock_lanes(request.actor, _entity_name(request.entity), False)
        if not request.stretched and not request.offset_set:
            return
        tm.vehicle_lane_offset(
            _vehicle(request.actor), self._carla_lane_offset(request.actor)
        )
        if request.slowed:
            self._give_own_speed_back(tm, request.actor)
            request.slowed = False

    def _give_own_speed_back(
        self, tm: "carla.TrafficManager", actor: "carla.Actor"
    ) -> None:
        """Undo a slowing for what is in the way of a crossing."""
        actor_id = int(actor.id)
        if actor_id in self._exact_kmh:
            self._give_speed(tm, actor, self._exact_kmh[actor_id])
            return
        difference = self._speed_differences.get(
            actor_id, TM_DEFAULT_SPEED_DIFFERENCE_PCT
        )
        if actor_id in self._held:
            difference = self._held[actor_id]
        tm.vehicle_percentage_speed_difference(_vehicle(actor), difference)

    def _own_speed_kmh(self, actor: "carla.Actor") -> float:
        """What *actor* drives at when nothing is in its way, km/h: under
        the sight speed it is held to if it is (:attr:`_held`, :meth:`tick`),
        which a slowing for a crossing must never lift."""
        actor_id = int(actor.id)
        held = actor_id in self._held
        if actor_id in self._exact_kmh:
            if held:
                return self._held[actor_id]
            return self._exact_kmh[actor_id]
        difference = self._speed_differences.get(
            actor_id, TM_DEFAULT_SPEED_DIFFERENCE_PCT
        )
        if held:
            difference = self._held[actor_id]
        road_kmh = float(_vehicle(actor).get_speed_limit())
        return road_kmh * (1.0 - difference / 100.0)

    def _slow_for_way_ahead(
        self,
        request: _LaneChangeRequest,
        tm: "carla.TrafficManager",
        world: "carla.World",
        offset: float,
        here: "carla.Location",
        waypoint: Optional["carla.Waypoint"],
    ) -> None:
        """Hold a crossing vehicle, at *here* on the lane of *waypoint*, to the
        speed it can slow to the speed of what is ahead of it from, anywhere
        between it and the lane's centre.

        The TrafficManager's own following looks along the lane the vehicle goes
        to, not along the way it gets there.
        """
        actor = request.actor
        safe_mps = _crossing_safe_speed(world, actor, offset, here, waypoint)
        own_kmh = self._own_speed_kmh(actor)
        if safe_mps >= 0.0 and safe_mps * 3.6 < own_kmh:
            tm.set_desired_speed(_vehicle(actor), safe_mps * 3.6)
            request.slowed = True
        elif request.slowed:
            self._give_own_speed_back(tm, actor)
            request.slowed = False

    def lane_change_finished(self, entity: DrivenEntity, world: "carla.World") -> bool:
        """Whether *entity* has settled onto the lane it was sent to.

        Three things have to be true, and a lane id change on its own is not
        enough: a vehicle whose centre has just crossed the boundary is still
        diagonal across two lanes, and calling that finished would let a
        reaction fire mid-manoeuvre.

        The target lane is the one aimed at or where its successors lead: a
        lane change often takes longer than a road is long, and lane ids are
        scoped to a road, so the vehicle settles on the next road's lane.  A
        lane the original lane's successors lead to as well (the two merge,
        or meet again past a junction) counts only once the vehicle has been
        seen on one only the target leads to: a vehicle that never left its
        lane reaches it too.

        A manoeuvre the TrafficManager never makes simply never finishes; see
        :meth:`TrafficBackend.lane_change_finished` for why that is the honest
        answer rather than a timeout of its own.
        """
        # An entity that is not a DrivenEntity (a test's stand-in) may lack
        # them.
        if not hasattr(entity, "_lane_change_target") or not hasattr(
            entity, "_lane_change_map"
        ):
            return False
        target = entity._lane_change_target
        carla_map = entity._lane_change_map
        actor = _actor_of(entity)
        if target is None or carla_map is None or actor is None:
            return False
        if actor_destroyed(actor):
            # Gone, not settled: reading it fails, or, another handle to it,
            # reads at the origin (#4405).  LaneChangeAction ends its run.
            return False
        aimed: Tuple[int, int] = target
        lane_map: "carla.Map" = carla_map

        # One RPC per tick: the transform carries both the location the map is
        # queried with and the heading the check needs.
        transform = actor.get_transform()
        found = lane_map.get_waypoint(transform.location, project_to_road=True)
        if found is None:
            return False
        waypoint: "carla.Waypoint" = found

        # The side first, every tick: the vehicle crosses onto the target
        # lane before it is centred, and that is where it is seen to cross.
        key = _lane_key_of(waypoint)
        if key == aimed:
            entity._lane_change_crossed = True
        elif not _on_target_side(entity, key, transform.location):
            return False

        # ``get_waypoint`` projects onto the lane centre, so the distance to it
        # across the ground is the lateral offset: its height is the road's
        # reference line's (LibCarla reads no superelevation), off a banked
        # lane by up to 0.76 m (autoware_carla_scenario#4317).
        if (
            _ground_distance(transform.location, waypoint.transform.location)
            > LANE_CHANGE_CENTER_TOLERANCE_M
        ):
            return False
        return (
            _heading_error_deg(transform.rotation.yaw, waypoint.transform.rotation.yaw)
            <= LANE_CHANGE_HEADING_TOLERANCE_DEG
        )

    def set_desired_speed(
        self, entity: DrivenEntity, world: "carla.World", speed_kmh: float
    ) -> None:
        """Hold *entity* at *speed_kmh*.

        ``set_desired_speed`` is a target, not a jump: the TrafficManager gets
        the vehicle there under its own acceleration limits.  A rate asked for
        by the scenario is therefore a walk of *targets*, which the action
        moves at the rate on its own clock from the vehicle's speed when it
        began (held within a band of the vehicle's speed), and this call is
        one step of it.  The value given here stays in force until it is changed, which
        is why the action reissues only when it has a rate to walk.
        """
        actor = _require_actor(entity, "set_desired_speed")
        if actor is None:
            return
        tm = self._require_tm("set_desired_speed")
        if tm is None:
            return

        if speed_kmh > 0.0:
            # Stopped at its route's goal, and asked to drive on (#3463).
            self._go_on_from_goal(actor, "given a speed")
        self._give_speed(tm, actor, speed_kmh)
        logger.debug(
            "%s: desired speed set to %.1f km/h", _entity_name(entity), speed_kmh
        )
        # Driven out of its junction off autopilot: at this speed too.
        self._desired_mps[int(actor.id)] = speed_kmh / 3.6
        found = self._kept.get(int(actor.id))
        if found is not None:
            kept: _Kept = found
            approach = kept.approach
            if kept.leading_out and approach is not None:
                leading: FinalApproach = approach
                leading.set_speed(speed_kmh / 3.6)

    def following_reach_m(
        self, entity: DrivenEntity, speed_mps: float
    ) -> Optional[float]:
        """How far ahead of its front the TrafficManager follows a slower
        vehicle in *entity*'s path rather than hold the speed it was given:
        its look-ahead at *speed_mps* (:data:`TM_FOLLOW_EXTENSION_MIN_M`,
        :data:`TM_FOLLOW_EXTENSION_FACTOR_S`), or the vehicle's distance to
        the leading vehicle where that is longer, and the
        :data:`TM_LOOK_AHEAD_SPACINGS` spacings of its waypoints
        (:data:`TM_MAP_RESOLUTION_M`) beyond, as far as the look-ahead may
        reach."""
        actor = _actor_of(entity)
        lead_m = TM_DEFAULT_LEAD_DISTANCE_M
        if actor is not None:
            record = self._records.get(int(actor.id))
            if record is not None and record.min_gap is not None:
                lead_m = record.min_gap
        extension_m = (
            TM_FOLLOW_EXTENSION_MIN_M
            + (TM_FOLLOW_EXTENSION_FACTOR_S * max(0.0, speed_mps)) ** 2
        )
        return max(extension_m, lead_m) + TM_LOOK_AHEAD_SPACINGS * TM_MAP_RESOLUTION_M

    def _give_speed(
        self, tm: "carla.TrafficManager", actor: "carla.Actor", speed_kmh: float
    ) -> None:
        """Give *actor* *speed_kmh* of its own, under the sight speed it is
        held to if it is (:meth:`tick`): the hold never raises it, and lifted,
        gives this back."""
        actor_id = int(actor.id)
        # The TrafficManager drops the vehicle's percentage for this speed.
        self._exact_kmh[actor_id] = speed_kmh
        if actor_id in self._speed_differences:
            del self._speed_differences[actor_id]
        if actor_id in self._held:
            del self._held[actor_id]
        sent = speed_kmh
        limit_kmh = self._sight_limit_kmh(actor_id)
        if (
            limit_kmh >= 0.0
            and speed_kmh > limit_kmh
            and actor_id in self._autopiloted
            and actor_id not in self._released
        ):
            sent = limit_kmh
            self._held[actor_id] = sent
        tm.set_desired_speed(_vehicle(actor), sent)

    def turn_at_junction(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        direction: TurnDirection,
        *,
        search_distance: float = TURN_SEARCH_DISTANCE_M,
        waypoint_step: float = TURN_WAYPOINT_STEP_M,
        post_junction_distance: float = TURN_POST_JUNCTION_DISTANCE_M,
        **kwargs: Any,
    ) -> None:
        """Send *entity* *direction* at the next junction ahead.

        The route through the junction is worked out from the map and handed to
        the TrafficManager, which is what steering this vehicle means.  Another
        backend answers the same intent differently -- by giving a SUMO vehicle
        a new route, or an Autoware ego a goal beyond the junction -- which is
        why the intent stops at this boundary.

        Raises:
            ValueError: For :attr:`TurnDirection.U_TURN`, which no backend
                makes (:func:`~.base.refuse_u_turn`).
        """
        refuse_u_turn(direction, "TrafficManagerBackend")
        actor = _require_actor(entity, "turn_at_junction")
        if actor is None:
            return
        tm = self._require_tm("turn_at_junction")
        if tm is None:
            return

        current = run_carla_map(world).get_waypoint(actor.get_location())
        path = (
            []
            if current is None  # a map without a driving lane
            else compute_turn_route(
                current,
                direction,
                search_distance=search_distance,
                waypoint_step=waypoint_step,
                post_junction_distance=post_junction_distance,
            )
        )
        if not path:
            logger.warning(
                "%s: no %s turn route found", _entity_name(entity), direction.value
            )
            return

        found = self._kept.get(int(actor.id))
        stood_at_goal = found is not None and found.at_goal and found.goal_reached
        tm.set_path(_vehicle(actor), path)
        self._remember_path(actor, path)
        self._drive_on(actor)
        if stood_at_goal:
            # Dropped its stop approach (_remember_path), back on autopilot.
            self._warn_standing(actor)
        logger.info(
            "%s: set a %s turn route (%d points)",
            _entity_name(entity),
            direction.value,
            len(path),
        )

    def follow_route(
        self, entity: DrivenEntity, world: "carla.World", stops: List["Lanelet2Pose"]
    ) -> None:
        """Set the route through *stops* as *entity*'s TrafficManager path: a point every
        :data:`ROUTE_POINT_STEP_M` metres, from the one after where it stands,
        junctions left out (:func:`_clear_of_junctions`); see
        ``docs/traffic_backends.md``."""
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from ..coordinate.transform import to_carla_location  # noqa: PLC0415
        from ..odd.route_plan import PlannedRoute, RouteError, route_poses  # noqa: PLC0415

        actor = _require_actor(entity, "follow_route")
        if actor is None:
            return
        tm = self._require_tm("follow_route")
        if tm is None:
            return
        mm = MapManager.get_instance()
        route = PlannedRoute(start=stops[0], goal=stops[-1], via=tuple(stops[1:-1]))
        try:
            poses = route_poses(
                route, mm.lanelet_map, mm.routing_graph, ROUTE_POINT_STEP_M
            )
        except RouteError as error:
            logger.warning("%s: no route to follow: %s", _entity_name(entity), error)
            return
        # Not the point it stands on: the TrafficManager waits for each point
        # to come within a few metres, and one behind the vehicle never does.
        first = to_carla_location(poses[0])
        ahead = [to_carla_location(pose) for pose in poses[1:] or poses]
        carla_map = run_carla_map(world)
        path = _clear_of_junctions(carla_map, ahead)
        if not path or _in_junction(carla_map, ahead[-1]):
            # A route that ends in a junction (or is all junction) has no
            # point on the road out to say which way: carry it on along the
            # lanes after its goal until it is clear of the junction.
            beyond = _beyond_goal(stops[-1], ROUTE_POINT_STEP_M)
            path = _clear_of_junctions(
                carla_map, ahead + [to_carla_location(pose) for pose in beyond]
            )
        if not path:
            # Still nothing clear of a junction: the points themselves, which
            # the TrafficManager follows less surely than none at all.
            logger.warning(
                "%s: its route runs through a junction only and leads nowhere "
                "past it; given as it is (%d points)",
                _entity_name(entity),
                len(ahead),
            )
            path = ahead
        # The route says where to change lane; the TrafficManager's own lane
        # changes would take the vehicle off it.
        tm.auto_lane_change(_vehicle(actor), False)
        self._route_locked.add(int(actor.id))
        tm.set_path(_vehicle(actor), path)
        self._remember_path(actor, path)
        self._drive_on(actor)
        logger.info("%s: set a route of %d points", _entity_name(entity), len(path))
        if _at_junction_mouth(carla_map, first) and path:
            if actor.id in self._kept:
                self._lead_out(actor, first, ahead, path)
            else:
                # Not on autopilot yet (a RoutingAction at init, or released):
                # driven out of the junction once it is (:meth:`_autopilot`).
                self._lead_from[actor.id] = first
                self._lead_route[actor.id] = list(ahead)

    def end_route(self, entity: DrivenEntity, world: "carla.World") -> None:
        """Give *entity*'s vehicle, whose route is over, its own lane changes
        back as the run's parameters (and its entity's overrides) say:
        :meth:`follow_route` turned them off for the route alone.  Unset, the
        TrafficManager's own default, which is on."""
        actor = _require_actor(entity, "end_route")
        if actor is None:
            return
        vehicle: "carla.Actor" = actor
        found = self._kept.get(int(vehicle.id))
        if found is not None:
            kept: _Kept = found
            if kept.at_goal:
                # Its route is over: it stands at its goal until told to go.
                kept.goal_reached = True
        self._unlock_lanes(vehicle, _entity_name(entity), True)

    def _unlock_lanes(self, vehicle: "carla.Actor", name: str, route: bool) -> None:
        """End the lock :meth:`follow_route` (*route*) or :meth:`change_lane`
        (not *route*) put on *vehicle*'s own lane changes, and give them back
        unless the other lock still holds: the run's ``lane_changes`` with its
        entity's overrides, or, unset, the TrafficManager's default, on."""
        actor_id = int(vehicle.id)
        if route:
            if actor_id not in self._route_locked:
                return
            self._route_locked.discard(actor_id)
            if actor_id in self._crossing_locked:
                return  # Its crossing gives them back when it ends.
        else:
            if actor_id not in self._crossing_locked:
                return
            self._crossing_locked.discard(actor_id)
            if actor_id in self._route_locked:
                return  # Its route gives them back when it ends.
        tm = self._require_tm("end_route")
        if tm is None:
            return
        lane_changes = self._parameters_of(vehicle).lane_changes
        allowed = True
        if lane_changes is not None:
            allowed = bool(lane_changes)
        tm.auto_lane_change(_vehicle(vehicle), allowed)
        logger.info(
            "%s: its own lane changes are %s again",
            name,
            "on" if allowed else "off",
        )

    def _end_route_at_path_end(self, kept: _Kept) -> None:
        """End the route of a vehicle :meth:`follow_route` turned the lane
        changes off for once its progress (:meth:`_follow_progress`) has
        reached its path's last point: the TrafficManager has used the path
        up and drives on as it likes, which is what a route handed over with
        nothing to watch it (an untimed ``RoutingAction``) ends in (#1100).
        Not merely near that point: a route that ends near where it starts
        is near it from the start (#1105).  The route's lock alone: a crossing's
        is not ended by a path used up before it (an earlier route's or a
        turn's), and a route's lock, once ended, is gone, so its used-up path
        ends nothing more (#2005)."""
        if not kept.path or kept.progress < len(kept.path):
            return
        self._unlock_lanes(kept.actor, _actor_name(kept.actor), True)

    def _follow_progress(self, kept: _Kept) -> None:
        """Move *kept*'s progress along its path on to where its vehicle is
        (:func:`_progressed`)."""
        if kept.progress >= len(kept.path):
            return
        try:
            location = kept.actor.get_location()
        except RuntimeError:
            return  # destroyed under us: forgotten at its next look
        kept.progress = _progressed(kept.path, location, kept.progress)

    def _lead_out(
        self,
        actor: "carla.Actor",
        start: "carla.Location",
        route: List["carla.Location"],
        path: List["carla.Location"],
    ) -> None:
        """Drive *actor*, starting at *start* in a junction's mouth, along
        *route* out of the junction to its *path*'s first point past it, off
        autopilot; :meth:`_keep_scenario_vehicles` hands it to the
        TrafficManager there (:data:`_JUNCTION_MOUTH_M`)."""
        # To the first point of its path past the junction: the route's points
        # up to its first one in a junction lie on the road it comes from.
        carla_map = run_carla_map(actor.get_world())
        out: List["carla.Location"] = []
        through = False
        for point in route:
            out.append(point)
            if not through:
                through = _in_junction(carla_map, point)
            elif any(point.distance(kept_point) < 0.1 for kept_point in path):
                break
        # From where it stands, if it is in the world already (brought in by
        # a spawn, which may have put it on along its lane): the route's
        # points behind it are passed, and a path starting behind it would
        # steer it back (vehicle_129, wedged on the kerb).
        standing = actor.get_location()
        if standing.z >= HIDDEN_BELOW_M:
            start = standing
            out = _from_here(out, standing)
        kept = self._kept[actor.id]
        actor.set_autopilot(False, self.port)
        self._clear_held_lights(actor)
        kept.held = True
        approach = FinalApproach(
            actor,
            start,
            out,
            stop=False,
            speed=self._desired_mps.get(int(actor.id), APPROACH_SPEED_MPS),
        )
        kept.approach = approach
        kept.leading_out = True
        logger.info(
            "%s: starts in a junction's mouth, where the TrafficManager would "
            "take any way through it; off autopilot, it drives the %.0f m of its "
            "route out of the junction itself, then the TrafficManager takes it on",
            _actor_name(actor),
            approach.length,
        )

    def finish_at(
        self,
        entity: DrivenEntity,
        world: "carla.World",
        points: List["carla.Location"],
    ) -> bool:
        """Take *entity*'s vehicle off autopilot and drive it along *points* to
        the last and stop it there (:class:`FinalApproach`): the TrafficManager
        keeps a vehicle to the middle of its lane, and one that stopped beside
        a cyclist in the recording would stop in the cyclist's way."""
        actor = _require_actor(entity, "finish_at")
        if actor is None or len(points) == 0:
            return False
        kept = self._kept.get(int(actor.id))
        if kept is None:
            return False
        actor.set_autopilot(False, self.port)
        self._clear_held_lights(actor)
        kept.held = True
        kept.leading_out = False
        kept.at_goal = True
        kept.goal_reached = False
        approach = FinalApproach(actor, actor.get_location(), list(points), stop=True)
        kept.approach = approach
        logger.info(
            "%s: off autopilot, it drives the last %.0f m of its route to where "
            "it is to stop, itself, and stops there",
            _actor_name(actor),
            approach.length,
        )
        return True

    def release(self, entity: DrivenEntity, world: "carla.World") -> None:
        """Take *entity*'s vehicle off autopilot, and keep it off at :meth:`start`."""
        actor = _require_actor(entity, "release")
        if actor is None:
            return
        vehicle: "carla.Actor" = actor
        self.release_actor(world, vehicle)

    def release_actor(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Take *actor* off autopilot, and keep it off at :meth:`start`."""
        self._released.add(actor.id)
        # The scenario drives it now: neither kept nor held any more.
        if actor.id in self._kept:
            # Its path, and its progress along it, for when it is resumed.
            self._paused[actor.id] = self._kept[actor.id]
            del self._kept[actor.id]
        if self._started:
            actor.set_autopilot(False, self.port)
            # Its lights stay as they are, the scenario's to switch, until it
            # is resumed: but the brake lights and an indicator the
            # TrafficManager left on, which nothing would switch off.
            if int(actor.id) in self._lit:
                self._manage_lights(actor, False)
                _clear_lights(actor, traffic_manager_transient_bits())
            logger.info("%s: autopilot released", _actor_name(actor))

    def resume(self, entity: DrivenEntity, world: "carla.World") -> None:
        """Put *entity*'s vehicle back on autopilot, and on it at :meth:`start`.

        The TrafficManager keeps a vehicle's settings (its desired speed, its
        lane-change rules) across autopilot switches, so it drives on as it
        did before it was released.
        """
        actor = _require_actor(entity, "resume")
        if actor is None:
            return
        vehicle: "carla.Actor" = actor
        self.resume_actor(world, vehicle)

    def resume_actor(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Put *actor* back on autopilot, and on it at :meth:`start`."""
        if actor.id not in self._released:
            return
        if actor.id in self._skipped:
            # Driven elsewhere from the start (an ego's stack): never ours.
            return
        self._released.discard(actor.id)
        if self._started:
            background = any(b.id == actor.id for b in self._background.values())
            self._autopilot(actor, keep=not background)
            logger.info("%s: autopilot resumed", _actor_name(actor))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _autopilot(self, actor: "carla.Actor", keep: bool = True) -> None:
        """Put *actor* on autopilot, with its own draw of each parameter, and
        keep it from the TrafficManager's removal unless *keep* is false (a
        background vehicle).

        Drawn once per vehicle: one taken back (:meth:`release_actor`) and
        resumed keeps the draws the TrafficManager holds for it, and a
        background vehicle back in CARLA is given its draws again
        (:meth:`_give_draws_back`).
        """
        actor.set_autopilot(True, self.port)
        self._autopiloted[actor.id] = actor
        if not _is_ego(actor) and not self._lights_taken(actor):
            # Its lights with the weather and the time of day, its brake
            # lights and its indicators: off unless the TrafficManager is told.
            # Not the ego's, which are the scenario's or its driver's: its
            # indicators are measured and read (turn_indicator_changes,
            # intersection_passing, NADE's prediction).
            self._manage_lights(actor, True)
        if keep and actor.id not in self._kept:
            kept = _Kept(actor)
            if actor.id in self._paused:
                # Resumed: on along its path from where it has come to.
                paused = self._paused[actor.id]
                del self._paused[actor.id]
                kept.path = paused.path
                kept.progress = paused.progress
                # The lane changes it has still to make: not those it was
                # told of before it was released, nor those it was driven
                # past since.
                kept.lane_changes = _marks_not_passed(
                    paused.path, paused.progress, paused.lane_changes
                )
                self._kept[actor.id] = kept
                # Unregistered, the TrafficManager dropped the points of its
                # path it had planned (:meth:`_give_path_again`).
                self._give_path_again(kept)
            else:
                if actor.id in self._given:
                    # A path given before it was kept (the ego's, or a
                    # RoutingAction's at its init).
                    kept.path = list(self._given[actor.id])
                    kept.lane_changes = _lane_change_marks(kept.path)
                self._kept[actor.id] = kept
        if actor.id not in self._drawn:
            self._drawn.add(actor.id)
            actor_id = int(actor.id)
            if actor_id in self._returning:
                # Back in CARLA: the draws it had, not new ones (#2823).
                self._give_draws_back(actor, self._returning[actor_id])
                del self._returning[actor_id]
            else:
                self._give_quantile(actor_id)
                self._records[actor_id] = _Draws(actor_id, self._quantiles[actor_id])
                self._draw_for(actor, self._parameters_of(actor), first=True)
        if self._sight_kmh >= 0.0:
            # Held to sight at once, not at the next update: one resumed after
            # a speed was set on it while released would drive at that speed
            # until then.
            tm = self._require_tm("follow_visibility")
            if tm is not None:
                self._hold_to_sight(tm, actor, self._sight_limit_kmh(int(actor.id)))
        if actor.id in self._lead_from and actor.id in self._kept:
            # Given its route from a junction's mouth before it was kept.
            start = self._lead_from[actor.id]
            route = self._lead_route[actor.id]
            del self._lead_from[actor.id]
            del self._lead_route[actor.id]
            self._lead_out(actor, start, route, self._kept[actor.id].path)

    def _manage_lights(self, actor: "carla.Actor", on: bool) -> None:
        """Have the TrafficManager switch *actor*'s lights (*on*) for the
        time of day and the weather, as it drives it, or leave them as they
        are; nothing where it cannot (no client, or a TrafficManager with no
        ``update_vehicle_lights``)."""
        if self._lights_unsupported or self._client is None:
            return
        tm = self._client.get_trafficmanager(self.port)
        try:
            update = tm.update_vehicle_lights
        except AttributeError:
            self._lights_unsupported = True
            logger.debug(
                "TrafficManager: %s cannot switch vehicle lights "
                "(no update_vehicle_lights); its vehicles' lights stay as set",
                type(tm).__name__,
            )
            return
        update(_vehicle(actor), on)
        if on:
            self._lit.add(int(actor.id))
        else:
            self._lit.discard(int(actor.id))

    def _clear_held_lights(self, actor: "carla.Actor") -> None:
        """Switch off the brake lights and the indicators the TrafficManager
        left on *actor*, now off autopilot and driven here (a hold, a final
        approach): it switches them no more until it is handed back."""
        if int(actor.id) in self._lit:
            _clear_lights(actor, traffic_manager_transient_bits())

    def _lights_taken(self, actor: "carla.Actor") -> bool:
        """Whether the scenario took *actor*'s lights (:meth:`take_lights`):
        an entity whose actor it is now."""
        actor_id = int(actor.id)
        for entity in self._own_lights:
            own = _actor_of(entity)
            if own is not None and int(own.id) == actor_id:
                return True
        return False

    def take_lights(self, entity: DrivenEntity, bits: int = 0) -> None:
        """Stop the TrafficManager switching *entity*'s vehicle's lights, to
        the end of the run, whether it drives it now or later, respawned or
        not (:meth:`TrafficBackend.take_lights`): it would put back the
        headlights or the indicators the scenario set, every tick.

        The brake lights and the indicators it left on are switched off, but
        for those of *bits*, which the scenario is about to set itself: they
        would stay on for good otherwise."""
        if any(own is entity for own in self._own_lights):
            return
        self._own_lights.append(entity)
        actor = _actor_of(entity)
        if actor is None:
            return
        vehicle: "carla.Actor" = actor
        if int(vehicle.id) in self._lit:
            self._manage_lights(vehicle, False)
            _clear_lights(vehicle, traffic_manager_transient_bits() & ~bits)
            logger.info(
                "TrafficManager: %s's lights are the scenario's from now on",
                _actor_name(vehicle),
            )

    def _lanes_locked(self, actor_id: int) -> bool:
        """Whether a route or a crossing has the vehicle *actor_id*'s own lane
        changes off: its first draw leaves them so."""
        return actor_id in self._route_locked or actor_id in self._crossing_locked

    def _parameters_of(self, actor: "carla.Actor") -> VehicleParameters:
        """The run's parameters, overridden by those of *actor*'s entity
        overrides: what a draw of all of them for it is made from."""
        actor_id = int(actor.id)
        if actor_id in self._entity_overrides:
            return self.vehicle_parameters.overridden_by(
                self._entity_overrides[actor_id]
            )
        return self.vehicle_parameters

    def _forget_overrides(self, actor_id: int) -> None:
        """Drop the entity overrides of the actor *actor_id*, which is gone."""
        if actor_id in self._entity_overrides:
            del self._entity_overrides[actor_id]
        self._drawn.discard(actor_id)
        if actor_id in self._quantiles:
            del self._quantiles[actor_id]
        if actor_id in self._records:
            del self._records[actor_id]
        if actor_id in self._returning:
            del self._returning[actor_id]
        self._route_locked.discard(actor_id)
        self._crossing_locked.discard(actor_id)
        if actor_id in self._paused:
            del self._paused[actor_id]
        self._forget_lead_out(actor_id)

    def _forget_actor(self, actor_id: int) -> None:
        """Drop everything kept for the actor *actor_id*, which is gone: its
        id may be another vehicle's next."""
        if actor_id in self._autopiloted:
            del self._autopiloted[actor_id]
        if actor_id in self._exact_kmh:
            del self._exact_kmh[actor_id]
        if actor_id in self._speed_differences:
            del self._speed_differences[actor_id]
        if actor_id in self._held:
            del self._held[actor_id]
        if actor_id in self._own_ignores:
            del self._own_ignores[actor_id]
        self._emergencies.discard(actor_id)
        self._lit.discard(actor_id)
        self._capped.discard(actor_id)
        self._released.discard(actor_id)
        if actor_id in self._lane_offsets:
            del self._lane_offsets[actor_id]
        if actor_id in self._given:
            del self._given[actor_id]
        if actor_id in self._desired_mps:
            del self._desired_mps[actor_id]
        # _forget_overrides drops its crossing's and route's lane locks.
        self._forget_overrides(actor_id)

    def _forget_lead_out(self, actor_id: int) -> None:
        """Drop the drive out of a junction's mouth the actor *actor_id* was
        to start with: given a new path, or gone."""
        if actor_id in self._lead_from:
            del self._lead_from[actor_id]
        if actor_id in self._lead_route:
            del self._lead_route[actor_id]

    def _draw_for(
        self, actor: "carla.Actor", parameters: VehicleParameters, first: bool = False
    ) -> None:
        """Give *actor* its own draw of each field *parameters* sets.

        Its *first* draw, made when it is put on autopilot, comes after
        whatever was asked of it before (at the scenario's init, or while it
        was released), and does not undo it: the one given last wins, and that
        was the command.  A speed it was given (:attr:`_exact_kmh`) is kept
        over its speed factor, as a speed given after the draw is, and a route
        it follows keeps the TrafficManager's own lane changes off
        (:meth:`follow_route`).  A background vehicle's spawn speed
        (:attr:`_capped`) is kept over every draw of its speed factor, first
        or not: it is its exact speed here (a cap on SUMO).  Each value is
        drawn all the same, so the vehicles after it draw what they would
        have.
        """
        if not parameters.set_fields():
            return
        tm = self._require_tm("traffic parameters")
        if tm is None:
            return
        actor_id = int(actor.id)
        if actor_id not in self._records:
            self._records[actor_id] = _Draws(
                actor_id, self._quantiles.get(actor_id, 0.5)
            )
        record = self._records[actor_id]
        self._draw_into(record, parameters)
        self._send_draws(tm, actor, record, parameters, first)

    def _draw_into(self, record: _Draws, parameters: VehicleParameters) -> None:
        """Draw each field *parameters* sets from the run's stream into
        *record*, in the order every vehicle draws them."""
        if self._draws is None:
            # A stream of the run's seed of their own, not the seed itself,
            # which a traffic source (where a vehicle spawns) and the other
            # consumers of the seed derive theirs from (#2798).
            seed = self._random_seed
            self._draws = random.Random(
                None if seed is None else derived_seed(seed, TRAFFIC_PARAMETERS_STREAM)
            )
        rng: random.Random = self._draws
        speed_factor = parameters.speed_factor
        if speed_factor is not None:
            # The TrafficManager's is a percentage *under* the limit.
            factor = speed_factor.draw(rng, VEHICLE_BOUNDS["speed_factor"])
            record.speed_difference = (1.0 - factor) * 100.0
        min_gap = parameters.min_gap_m
        if min_gap is not None:
            record.min_gap = min_gap.draw(rng, VEHICLE_BOUNDS["min_gap_m"])
        # The TrafficManager's are percentages, the parameters' probabilities.
        ignore_lights = parameters.ignore_lights
        if ignore_lights is not None:
            record.ignore_lights = _percent(ignore_lights, rng, "ignore_lights")
        ignore_signs = parameters.ignore_signs
        if ignore_signs is not None:
            record.ignore_signs = _percent(ignore_signs, rng, "ignore_signs")
        ignore_vehicles = parameters.ignore_vehicles
        if ignore_vehicles is not None:
            record.ignore_vehicles = _percent(ignore_vehicles, rng, "ignore_vehicles")
        ignore_walkers = parameters.ignore_walkers
        if ignore_walkers is not None:
            record.ignore_walkers = _percent(ignore_walkers, rng, "ignore_walkers")
        random_lane_changes = parameters.random_lane_changes
        if random_lane_changes is not None:
            record.random_lane_changes = _percent(
                random_lane_changes, rng, "random_lane_changes"
            )

    def _send_draws(
        self,
        tm: "carla.TrafficManager",
        actor: "carla.Actor",
        record: _Draws,
        parameters: VehicleParameters,
        first: bool,
    ) -> None:
        """Tell the TrafficManager *record*'s value of each field *parameters*
        sets, for *actor*, as :meth:`_draw_for` describes."""
        vehicle = _vehicle(actor)
        actor_id = int(actor.id)
        difference = record.speed_difference
        if parameters.speed_factor is not None and difference is not None:
            # A first draw keeps a speed it was given before it, and a
            # background vehicle's cap is exactly its spawn speed whatever is
            # drawn after (TrafficBackend.spawn_background): drawn, unsent.
            capped = actor_id in self._capped and actor_id in self._exact_kmh
            if not capped and not (first and actor_id in self._exact_kmh):
                tm.vehicle_percentage_speed_difference(vehicle, difference)
                # Its own, which a hold to sight never drives it faster than:
                # the TrafficManager drops the speed it was given for it.
                self._speed_differences[actor_id] = difference
                if actor_id in self._exact_kmh:
                    del self._exact_kmh[actor_id]
                if actor_id in self._held:
                    del self._held[actor_id]
                if (
                    self._sight_kmh >= 0.0
                    and actor_id in self._autopiloted
                    and actor_id not in self._released
                ):
                    # Held, it is held again from this at once.
                    self._hold_to_sight(tm, actor, self._sight_limit_kmh(actor_id))
        min_gap = record.min_gap
        if parameters.min_gap_m is not None and min_gap is not None:
            tm.distance_to_leading_vehicle(vehicle, min_gap)
        lane_changes = parameters.lane_changes
        if lane_changes is not None and not (first and self._lanes_locked(actor_id)):
            tm.auto_lane_change(vehicle, lane_changes)
        # An emergency vehicle on a call keeps running lights and signs
        # (set_emergency): its draws are kept for when it is off duty again.
        lights, signs = self._own_ignores.get(actor_id, (0.0, 0.0))
        on_call = actor_id in self._emergencies
        drawn_lights = record.ignore_lights
        if parameters.ignore_lights is not None and drawn_lights is not None:
            lights = drawn_lights
            if not on_call:
                tm.ignore_lights_percentage(vehicle, lights)
        drawn_signs = record.ignore_signs
        if parameters.ignore_signs is not None and drawn_signs is not None:
            signs = drawn_signs
            if not on_call:
                tm.ignore_signs_percentage(vehicle, signs)
        self._own_ignores[actor_id] = (lights, signs)
        ignore_vehicles = record.ignore_vehicles
        if parameters.ignore_vehicles is not None and ignore_vehicles is not None:
            tm.ignore_vehicles_percentage(vehicle, ignore_vehicles)
        ignore_walkers = record.ignore_walkers
        if parameters.ignore_walkers is not None and ignore_walkers is not None:
            tm.ignore_walkers_percentage(vehicle, ignore_walkers)
        chance = record.random_lane_changes
        if parameters.random_lane_changes is not None and chance is not None:
            tm.random_left_lanechange_percentage(vehicle, chance)
            tm.random_right_lanechange_percentage(vehicle, chance)

    def _give_draws_back(self, actor: "carla.Actor", record: _Draws) -> None:
        """Give *actor*, a background vehicle back in CARLA under a new actor,
        the draws and quantile it had (*record*), as its first draw sent them:
        nothing is drawn from the run's stream, and no quantile is used up, so
        the vehicles after it draw what they would have had it never left
        (#2823)."""
        actor_id = int(actor.id)
        self._records[actor_id] = record
        self._quantiles[actor_id] = record.quantile
        parameters = self._parameters_of(actor)
        if not parameters.set_fields():
            return
        tm = self._require_tm("traffic parameters")
        if tm is None:
            return
        self._send_draws(tm, actor, record, parameters, True)

    def _take_draws(self, actor_id: int) -> Optional[_Draws]:
        """The draws of background vehicle *actor_id*, about to leave CARLA,
        to give it again when it comes back (:meth:`_spawn_background_actor`);
        ``None`` if it has none yet."""
        if actor_id in self._returning:
            # Back, and gone again before it was put on autopilot.
            return self._returning[actor_id]
        if actor_id in self._records:
            return self._records[actor_id]
        return None

    def _parked_draws(self) -> list[_Draws]:
        """The draws of the background vehicles out of CARLA, kept for when
        they come back: none here, as this backend's never leave it."""
        return []

    def _draw_for_everyone(
        self, world: "carla.World", parameters: VehicleParameters
    ) -> None:
        """Give every vehicle that drew already a new draw of the fields
        *parameters* sets, in the order they were spawned: those in CARLA,
        and those out of it (:meth:`_parked_draws`), whose new draws are kept
        for when they come back, so the vehicles after one draw what they
        would have had it never left (#2823)."""
        in_world: dict[int, "carla.Actor"] = {}
        for driven in world.get_actors().filter("vehicle.*"):
            actor_id = int(driven.id)
            if actor_id in self._drawn:
                first_id = actor_id
                if actor_id in self._records:
                    first_id = self._records[actor_id].first_id
                in_world[first_id] = driven
        parked: dict[int, _Draws] = {}
        for record in self._parked_draws():
            parked[record.first_id] = record
        if len(in_world) == 0 and len(parked) == 0:
            return
        # As _draw_for() draws for those in CARLA: with a TrafficManager.
        drawing = len(parameters.set_fields()) > 0 and self._client is not None
        for first_id in sorted(set(in_world) | set(parked)):
            if first_id in in_world:
                self._draw_for(in_world[first_id], parameters)
            elif drawing:
                self._draw_into(parked[first_id], parameters)

    # ------------------------------------------------------------------
    # Vehicles the TrafficManager must not destroy
    # ------------------------------------------------------------------

    def _keep_scenario_vehicles(self, world: "carla.World", elapsed: float) -> None:
        """Keep every vehicle on autopilot but a background one from the
        TrafficManager's removal, each looked at every :data:`_CHECK_PERIOD_S`
        (``docs/traffic_backends.md``)."""
        for actor_id, paused in list(self._paused.items()):
            # Driven by the scenario, it still comes along its path.
            if not paused.actor.is_alive:
                del self._paused[actor_id]
                continue
            self._follow_progress(paused)
        for actor_id, kept in list(self._kept.items()):
            if actor_destroyed(kept.actor):
                # Before its progress: a destroyed one reads at the origin.
                del self._kept[actor_id]  # Destroyed by something else.
                continue
            self._follow_progress(kept)
            approach = kept.approach
            if approach is not None:
                driving: FinalApproach = approach
                try:
                    driving.step(tick_seconds_or_fixed(world), elapsed)
                except RuntimeError as error:
                    if not kept.actor.is_alive:
                        del self._kept[actor_id]  # Destroyed under us.
                        continue
                    # Alive: not left standing off autopilot for the run.
                    logger.warning(
                        "%s: driving its path itself failed (%s); the "
                        "TrafficManager takes it on",
                        _actor_name(kept.actor),
                        error,
                    )
                    self._hand_on(kept)
                    continue
                if kept.leading_out and driving.done:
                    self._hand_on(kept)
                continue
            if kept.held:
                # Held braking before a dead end (`_keep_off_dead_ends`): the
                # brake is applied every tick, not once.  Off autopilot, the
                # vehicle keeps whatever control it was last given, and on the
                # tick it is taken off that is the TrafficManager's own, sent
                # after the brake: a lead stopped on its path and handed back
                # was left in reverse, wheel turned full over, by a
                # TrafficManager backing it away from the dead end, and drove
                # backwards in circles into the ego.
                _hold_braking(kept.actor)
            if not kept.held and len(kept.lane_changes) > 0:
                self._change_lanes_on_path(kept)
            if actor_id in self._route_locked:
                self._end_route_at_path_end(kept)
            if kept.held or elapsed < kept.check_due:
                continue
            actor = kept.actor
            if not actor.is_alive:
                del self._kept[actor_id]  # Destroyed by something else.
                continue
            if kept.check_due < 0.0:
                # First looked at: staggered, so the walks spread over a period.
                kept.moved_at = elapsed
                kept.check_due = elapsed + (actor_id % _CHECK_STAGGER) * (
                    _CHECK_PERIOD_S / _CHECK_STAGGER
                )
                continue
            kept.check_due = elapsed + _CHECK_PERIOD_S
            try:
                velocity = actor.get_velocity()
                # The TrafficManager's own measure: the 3-D speed, squared.
                speed_sq = (
                    velocity.x * velocity.x
                    + velocity.y * velocity.y
                    + velocity.z * velocity.z
                )
                self._keep_standing(kept, speed_sq, elapsed)
                self._keep_off_dead_ends(world, kept, math.sqrt(speed_sq))
            except RuntimeError:
                del self._kept[actor_id]  # Destroyed under us.

    def _keep_standing(self, kept: _Kept, speed_sq: float, elapsed: float) -> None:
        """Take a vehicle that has stood :data:`_TM_BLOCKED_TIME_THRESHOLD_S`
        less :data:`_TM_BLOCKED_MARGIN_S` off autopilot and straight back on,
        which restarts the TrafficManager's count."""
        if speed_sq > _TM_STOPPED_SPEED_MPS * _TM_STOPPED_SPEED_MPS:
            kept.moved_at = elapsed
            return
        stood = elapsed - kept.moved_at
        if stood < _TM_BLOCKED_TIME_THRESHOLD_S - _TM_BLOCKED_MARGIN_S:
            return
        actor = kept.actor
        actor.set_autopilot(False, self.port)
        actor.set_autopilot(True, self.port)
        kept.moved_at = elapsed
        self._give_path_again(kept)
        if kept.refreshed:
            logger.debug("%s: re-registered after %.0f s", _actor_name(actor), stood)
            return
        kept.refreshed = True
        logger.info(
            "%s: stood %.0f s; taken off autopilot and put back on so the "
            "TrafficManager, which destroys a vehicle standing %.0f s, keeps it "
            "(again each time it stands that long)",
            _actor_name(actor),
            stood,
            _TM_BLOCKED_TIME_THRESHOLD_S,
        )

    def _give_path_again(self, kept: _Kept) -> None:
        """Give a re-registered vehicle the rest of its path again.

        The TrafficManager moves a path's points into the vehicle's planned
        waypoints as it goes and drops them from the path it holds
        (``LocalizationStage::ImportPath``: ``UpdateUploadPath``, and
        ``RemoveUploadPath`` once all are in); unregistering drops the planned
        waypoints (``ALSM::RemoveActor``: ``buffer_map.erase``).  So the points
        it had planned would be lost.
        """
        if not kept.path:
            return
        cut = _ahead_index(kept.path, kept.actor.get_location(), kept.progress)
        # The points before the cut are not given again: passed.
        kept.progress = max(kept.progress, cut)
        if cut >= len(kept.path):
            return
        tm = self._require_tm("re-registering")
        if tm is not None:
            tm.set_path(_vehicle(kept.actor), kept.path[cut:])

    def _hand_on(self, kept: _Kept) -> None:
        """Give a vehicle driven out of its junction back to the
        TrafficManager, with the rest of its path."""
        kept.approach = None
        kept.leading_out = False
        kept.at_goal = False
        kept.goal_reached = False
        kept.held = False
        kept.check_due = -1.0
        self._autopilot(kept.actor)
        self._give_path_again(kept)
        logger.info(
            "%s: out of its junction, back on autopilot along its path",
            _actor_name(kept.actor),
        )

    def _remember_path(
        self, actor: "carla.Actor", path: List["carla.Location"]
    ) -> None:
        """Remember the path a vehicle was just given: for the keeping, now
        if it is kept, else from when it is put on autopilot."""
        self._given[actor.id] = list(path)
        self._forget_lead_out(int(actor.id))
        if actor.id in self._paused:
            # Released: this path, from its start, when it is resumed.
            del self._paused[actor.id]
        if actor.id not in self._kept:
            return
        kept = self._kept[actor.id]
        kept.path = list(path)
        kept.progress = 0
        kept.near_route_end = False
        kept.checked_lookahead = -1.0
        kept.approach = None
        kept.at_goal = False
        kept.goal_reached = False
        kept.lane_changes = _lane_change_marks(path)

    def _drive_on(self, actor: "carla.Actor") -> None:
        """Put a vehicle held at a dead end back on autopilot: it was given a
        new route, the way on it was waiting for."""
        if actor.id not in self._kept or not self._kept[actor.id].held:
            return
        kept = self._kept[actor.id]
        kept.held = False
        kept.check_due = -1.0
        self._autopilot(actor)
        logger.info(
            "%s: given a new route, back on autopilot from where it was held",
            _actor_name(actor),
        )

    def _go_on_from_goal(self, actor: "carla.Actor", why: str) -> bool:
        """Put *actor*, stopped and held at its route's goal
        (:meth:`finish_at`) once its route is over, back on autopilot from
        where it stands: it was asked to drive again (#3463).  Its stop
        approach, which would brake it for the rest of the run, is dropped.
        ``False`` (nothing done) for a vehicle not held so."""
        found = self._kept.get(int(actor.id))
        if found is None:
            return False
        kept: _Kept = found
        if not kept.at_goal or not kept.goal_reached:
            return False
        kept.approach = None
        kept.at_goal = False
        kept.goal_reached = False
        kept.held = False
        kept.check_due = -1.0
        self._autopilot(actor)
        logger.info(
            "%s: stopped at its goal and %s, back on autopilot from there",
            _actor_name(actor),
            why,
        )
        return True

    def _warn_standing(self, actor: "carla.Actor") -> None:
        """Warn that *actor*, driven on from its goal (:meth:`_go_on_from_goal`)
        without a speed, still has the 0 km/h its stop there asked for."""
        if self._exact_kmh.get(int(actor.id), -1.0) == 0.0:
            logger.warning(
                "%s: its desired speed is still the 0 km/h it stopped at its "
                "goal with; it stands until it is given a speed",
                _actor_name(actor),
            )

    def _warn_driven_to_goal(self, actor: "carla.Actor", what: str) -> None:
        """Warn that *what* asked of *actor* is not carried out: it is
        driven to its route's goal off autopilot, to stop there
        (:meth:`finish_at`), and the TrafficManager, which carries it out,
        drives it again only once the route is over."""
        found = self._kept.get(int(actor.id))
        if found is None:
            return
        kept: _Kept = found
        if not kept.at_goal or kept.approach is None:
            return
        logger.warning(
            "%s: %s was asked for while it is driven to its route's goal, off "
            "autopilot, to stop there; the TrafficManager, which would make "
            "it, does not drive it until the route is over",
            _actor_name(actor),
            what,
        )

    def _change_lanes_on_path(self, kept: _Kept) -> None:
        """Tell a vehicle to change lanes where its path crosses to the lane
        beside, once it is within :data:`_LANE_CHANGE_AHEAD_M` of that point
        (or past it): the TrafficManager keeps to its lane on a path that
        jumps across, and the vehicle would cross only at the path's end."""
        tm = self._require_tm("force_lane_change")
        if tm is None:
            return
        try:
            location = kept.actor.get_location()
        except RuntimeError:
            return
        mark, to_the_right = kept.lane_changes[0]
        if location.distance(mark) > _LANE_CHANGE_AHEAD_M:
            return
        kept.lane_changes = kept.lane_changes[1:]
        # CARLA's force_lane_change takes True for the right: the one
        # convention, LaneChangeDirection.to_carla_bool's.
        direction = (
            LaneChangeDirection.RIGHT if to_the_right else LaneChangeDirection.LEFT
        )
        tm.force_lane_change(_vehicle(kept.actor), direction.to_carla_bool())
        logger.info(
            "%s: changes lanes to the %s where its path crosses",
            _actor_name(kept.actor),
            "right" if to_the_right else "left",
        )

    def _keep_off_dead_ends(
        self, world: "carla.World", kept: _Kept, speed: float
    ) -> None:
        """Take a vehicle off autopilot, braking, before the TrafficManager's
        plan for it reaches a lane with no successor; on a path it was given,
        only once the path's end is near."""
        lookahead = (
            max(_TM_MIN_HORIZON_M, speed * _TM_HORIZON_S)
            + speed * _CHECK_PERIOD_S
            + _DEAD_END_MARGIN_M
        )
        actor = kept.actor
        location = actor.get_location()
        if kept.path and not kept.near_route_end:
            if location.distance(kept.path[-1]) > lookahead:
                return
            kept.near_route_end = True
        # Where the last walk found the road going on, no further ahead.
        if lookahead <= kept.checked_lookahead and (
            math.hypot(location.x - kept.checked_x, location.y - kept.checked_y)
            < _DEAD_END_STEP_M
        ):
            return
        found = run_carla_map(world).get_waypoint(location)
        if found is None:
            return
        start: "carla.Waypoint" = found
        if not _dead_end_within(start, lookahead):
            kept.checked_x = location.x
            kept.checked_y = location.y
            kept.checked_lookahead = lookahead
            return
        actor.set_autopilot(False, self.port)
        self._clear_held_lights(actor)
        kept.held = True
        ahead = _ahead_of(kept.path, location, kept.progress)
        if ahead:
            # On a path it was given, which ends before the dead end: the
            # TrafficManager would plan past its end into it.  The rest of the
            # path is driven here instead, and the vehicle stopped on its end.
            approach = FinalApproach(actor, location, ahead)
            kept.approach = approach
            logger.info(
                "%s: its road ends within %.0f m, past the end of its path, "
                "where the TrafficManager would destroy it; off autopilot, "
                "it drives the last %.0f m of its path itself and stops there",
                _actor_name(actor),
                lookahead,
                approach.length,
            )
            return
        way = _short_of_end(
            location,
            _way_to_dead_end(start, lookahead + _DEAD_END_STEP_M),
            _half_length(actor),
        )
        if way:
            # Driven on to where its road ends, and stopped there, as a
            # driver would (and scenario_simulator_v2 does), rather than
            # stopped at once a TrafficManager horizon short of it (#4531).
            approach = FinalApproach(
                actor,
                location,
                way,
                stop=True,
                speed=self._desired_mps.get(
                    int(actor.id), max(speed, APPROACH_SPEED_MPS)
                ),
            )
            kept.approach = approach
            logger.info(
                "%s: its road ends within %.0f m, where the TrafficManager would "
                "destroy it; off autopilot, it drives the last %.0f m to the end "
                "itself and stops there until it is given a new route",
                _actor_name(actor),
                lookahead,
                approach.length,
            )
            return
        _hold_braking(actor)
        logger.info(
            "%s: its road ends within %.0f m, where the TrafficManager would "
            "destroy it; taken off autopilot and held braking until it is "
            "given a new route",
            _actor_name(actor),
            lookahead,
        )

    # ------------------------------------------------------------------
    # Parameters changed during a run
    # ------------------------------------------------------------------

    def supported_vehicle_overrides(self) -> set[str]:
        """Every vehicle parameter it supports: each is set per vehicle."""
        return self.supported_vehicle_parameters()

    def override_vehicle_parameters(
        self, world: "carla.World", overrides: VehicleParameters
    ) -> None:
        """Give every vehicle it drives a new draw of the fields *overrides*
        sets; the vehicles put on autopilot later draw from the new
        parameters too."""
        self._remember_parameters()
        self._vehicle_parameters = self.vehicle_parameters.overridden_by(overrides)
        # The one given last wins: an entity override of a field this sets is
        # spent, so a vehicle that draws later draws it from the new
        # parameters, as one that drew already does here.
        overridden = set(overrides.set_fields())
        for undrawn in list(self._exact_kmh):
            if undrawn not in self._drawn:
                self._given_before_draw(undrawn, overrides)
        for undrawn in list(self._route_locked):
            if undrawn not in self._drawn:
                self._given_before_draw(undrawn, overrides)
        for actor_id in list(self._entity_overrides):
            own = self._entity_overrides[actor_id]
            kept = set(own.set_fields()) - overridden
            if kept:
                self._entity_overrides[actor_id] = own.restricted_to(kept)
            else:
                del self._entity_overrides[actor_id]
        if overrides.follow_visibility is not None:
            self._sight_due = 0.0  # held or let go at the next tick
        # The ones that drew already, in the order they were spawned, as
        # start() draws them: a vehicle not yet on autopilot draws from the
        # new parameters when it is put on it.
        self._draw_for_everyone(world, overrides)

    def override_entity_parameters(
        self, world: "carla.World", overrides: VehicleParameters, entity: DrivenEntity
    ) -> None:
        """Give *entity*'s vehicle alone a new draw of the fields *overrides* sets.

        Kept for it, layered over the overrides it was given before: a vehicle
        not yet on autopilot draws them when it is put on it, in place of the
        run's parameters, rather than lose them to its first draw.
        """
        actor = _require_actor(entity, "override_entity_parameters")
        if actor is None:
            return
        vehicle: "carla.Actor" = actor
        actor_id = int(vehicle.id)
        if actor_id in self._entity_overrides:
            self._entity_overrides[actor_id] = self._entity_overrides[
                actor_id
            ].overridden_by(overrides)
        else:
            self._entity_overrides[actor_id] = overrides
        if overrides.follow_visibility is not None:
            # Held, or given its own back, at the next tick: not at the next
            # update of the other vehicles that follow the visibility.
            self._sight_due = 0.0
        if actor_id in self._drawn:
            self._draw_for(vehicle, overrides)
        else:
            self._given_before_draw(actor_id, overrides)

    # ------------------------------------------------------------------
    # Emergency vehicles
    # ------------------------------------------------------------------

    def adopt(self, entity: DrivenEntity) -> None:
        """Drive an emergency vehicle on a call from its spawn as one
        (:meth:`set_emergency`); every other entity needs nothing here."""
        # DrivenEntity itself has no in_emergency.
        if hasattr(entity, "in_emergency"):
            if entity.in_emergency:
                self.set_emergency(entity, True)

    def set_emergency(self, entity: DrivenEntity, active: bool) -> None:
        """Have *entity*'s vehicle run red lights and stop signs while on a
        call (*active*), and obey them as it drew (``traffic.vehicles``'
        ``ignore_lights`` / ``ignore_signs``, else never) once off duty.

        It still keeps its distance to the vehicles and pedestrians ahead,
        and the TrafficManager's other vehicles do not make way for it: they
        have no notion of a siren.  A call before the vehicle is on autopilot
        holds: its first draw does not undo it.
        """
        actor = _require_actor(entity, "set_emergency")
        if actor is None:
            return
        emergency: "carla.Actor" = actor
        actor_id = int(emergency.id)
        if active:
            self._emergencies.add(actor_id)
        elif actor_id in self._emergencies:
            self._emergencies.remove(actor_id)
        else:
            return
        tm = self._require_tm("set_emergency")
        if tm is None:
            return
        vehicle = _vehicle(emergency)
        lights, signs = self._own_ignores.get(actor_id, (0.0, 0.0))
        if active:
            lights, signs = EMERGENCY_IGNORE_PCT, EMERGENCY_IGNORE_PCT
        tm.ignore_lights_percentage(vehicle, lights)
        tm.ignore_signs_percentage(vehicle, signs)
        logger.info(
            "TrafficManager: %s %s",
            _actor_name(emergency),
            "is on a call: it runs red lights and stop signs"
            if active
            else "is off duty: it obeys red lights and stop signs as drawn",
        )

    def _given_before_draw(self, actor_id: int, overrides: VehicleParameters) -> None:
        """*overrides*, given vehicle *actor_id* before its first draw, came
        after the speed or route it was given before them: the one given last
        wins, so its first draw sends the fields they set (:meth:`_draw_for`)."""
        if (
            overrides.speed_factor is not None
            and actor_id in self._exact_kmh
            and actor_id not in self._capped
        ):
            # A background vehicle's cap stays: no speed factor lifts it.
            del self._exact_kmh[actor_id]
        if overrides.lane_changes is not None:
            # The route's lock, not a crossing's: that one gives them back,
            # as these overrides say, when the crossing ends.
            self._route_locked.discard(actor_id)

    def _require_tm(self, what: str) -> Optional["carla.TrafficManager"]:
        """Return the TrafficManager handle, or ``None`` with a warning."""
        if self._client is None:
            logger.warning(
                "%s: %s needs a CARLA client; none was injected. "
                "ScenarioRunner gives one to the backend it builds, and "
                "set_client() to an entity built outside a run.",
                type(self).__name__,
                what,
            )
            return None
        return self._client.get_trafficmanager(self.port)


def _percent(spread: Spread, rng: random.Random, name: str) -> float:
    """One vehicle's draw of the probability *name*, as a percentage."""
    return spread.draw(rng, VEHICLE_BOUNDS[name]) * 100.0


def _actor_of(entity: DrivenEntity) -> Optional["carla.Actor"]:
    """Return *entity*'s actor, or ``None`` when it has none (yet).

    The mixin itself declares no ``actor``; the entities it is mixed into do.
    """
    return cast("Optional[carla.Actor]", getattr(entity, "actor", None))


def _hold_braking(actor: "carla.Actor") -> None:
    """Brake *actor* where it is: full brake, no throttle, wheel straight, in
    forward gear -- a whole control, so none of the last one is left."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    try:
        _vehicle(actor).apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
    except RuntimeError:
        pass  # Destroyed under us: dropped at its next look.


def _vehicle(actor: "carla.Actor") -> "carla.Vehicle":
    """Return *actor* as the vehicle a TrafficManager call takes.

    That is *actor* itself, which typesafe_carla's Python API takes as it is;
    the cast only tells the type checker so.
    """
    return cast("carla.Vehicle", actor)


def _actor_id(actor: "carla.Actor") -> int:
    """*actor*'s id: CARLA hands them out in the order actors are spawned."""
    return int(actor.id)


def _is_ego(actor: "carla.Actor") -> bool:
    """Whether *actor* is the ego (its role name, :func:`canonical_role_name`)."""
    attributes = actor.attributes
    if "role_name" not in attributes:
        return False
    return canonical_role_name(str(attributes["role_name"])) == "Ego"


def _clear_lights(actor: "carla.Actor", bits: int) -> None:
    """Switch the lights *bits* of vehicle *actor* off, its others as they are."""
    if bits == 0:
        return
    try:
        vehicle = _vehicle(actor)
        state = int(vehicle.get_light_state())
        if state & bits:
            vehicle.set_light_state(state & ~bits)
    except RuntimeError:
        pass  # Destroyed under us: dropped at its next look.


def _actor_name(actor: "carla.Actor") -> str:
    """*actor*'s role name, for the logs; its id when it has none."""
    attributes = actor.attributes
    if "role_name" in attributes:
        return str(attributes["role_name"])
    return f"actor {actor.id}"


def _in_junction(carla_map: "carla.Map", location: "carla.Location") -> bool:
    """Whether *location* is on a junction's road."""
    found = carla_map.get_waypoint(location)
    return found is not None and found.is_junction


def _at_junction_mouth(carla_map: "carla.Map", location: "carla.Location") -> bool:
    """Whether *location* is in a junction or within :data:`_JUNCTION_MOUTH_M`
    of one ahead along its lane."""
    found = carla_map.get_waypoint(location)
    if found is None:
        return False
    if found.is_junction:
        return True
    for following in found.next(_JUNCTION_MOUTH_M):
        if following.is_junction:
            return True
    return False


def _beyond_goal(
    goal: "Lanelet2Pose", step: float, distance: float = 40.0
) -> List["Lanelet2Pose"]:
    """Poses every *step* metres along the lanes after *goal*, up to
    *distance*: the first lanelet following each one (the routing graph's)."""
    from lanelet2.core import ConstLanelet  # noqa: PLC0415

    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.poses import Lanelet2Pose  # noqa: PLC0415
    from ..trajectory.relative_lane import _length  # noqa: PLC0415

    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    if not layer.exists(int(goal.lanelet_id)):
        return []
    lanelet: ConstLanelet = layer[int(goal.lanelet_id)]
    s = float(goal.s) + step
    covered = 0.0
    out: List[Lanelet2Pose] = []
    while covered < distance:
        length = _length(lanelet)
        while s <= length and covered < distance:
            out.append(Lanelet2Pose(lanelet_id=int(lanelet.id), s=s))
            s += step
            covered += step
        following = mm.routing_graph.following(lanelet)
        if not following:
            break
        lanelet = following[0]
        s -= length
    return out


def _clear_of_junctions(
    carla_map: "carla.Map", path: List["carla.Location"]
) -> List["carla.Location"]:
    """*path* without its points in a junction, next to one, or less than
    :data:`_JUNCTION_APPROACH_CLEAR_M` short of a junction the path goes on
    into.

    The TrafficManager takes a junction's way out whose road is the road of
    the next point, failing that the one nearest it.  A point in a junction is
    on a road of the junction's own -- or on several, at its edge -- and the
    nearest way out of a junction's middle is any of them; so the next point
    at a junction has to be on the road out.  And it has to be the next point
    already when the vehicle reaches the junction's entrance, which a point
    just short of the entry is not (:data:`_JUNCTION_APPROACH_CLEAR_M`).

    The approach rule serves the junction a path crosses, so it leaves alone
    the points after the path's last junction point: a path that ends short
    of a junction (or has none) keeps its points up to its goal, and is not
    taken for one that ends in a junction -- past its goal the TrafficManager
    picks its own way anyway, so dropping them would only end the route early
    or empty it.  And it gives way to the first
    rule: where it would leave no point on the road between two junctions
    the path crosses (a road of 10-20 m), the first point there that is not
    next to a junction stays.  That point is short of the second junction,
    where the TrafficManager may use it up and plan on by the junction's
    first way -- a chance of a wrong turn there; without it the next point
    after the first junction lies beyond the second, and the TrafficManager
    leaves the first by the nearest way out, a wrong turn there for sure.
    """
    inside: List[bool] = []
    approaching: List[bool] = []
    for location in path:
        found = carla_map.get_waypoint(location)
        inside.append(found is not None and found.is_junction)
        approaching.append(
            found is not None
            and not found.is_junction
            and _junction_ahead(found, _JUNCTION_APPROACH_CLEAR_M)
        )
    count = len(path)
    # Whether a point of the path after this one is in a junction.
    crossing: List[bool] = [False] * count
    later = False
    for i in range(count - 1, -1, -1):
        crossing[i] = later
        later = later or inside[i]
    apart: List[bool] = []
    kept: List[bool] = []
    for i in range(count):
        apart.append(not any(inside[max(0, i - 1) : i + 2]))
        kept.append(apart[i] and not (approaching[i] and crossing[i]))
    # The road out of each junction the path crosses keeps a point.
    for i in range(1, count):
        if not inside[i - 1] or inside[i]:
            continue
        end = i
        while end < count and not inside[end]:
            end += 1
        if end < count and not any(kept[i:end]):
            for j in range(i, end):
                if apart[j]:
                    kept[j] = True
                    break
    clear: List["carla.Location"] = []
    for i, location in enumerate(path):
        if kept[i]:
            clear.append(location)
    return clear


def _junction_ahead(waypoint: "carla.Waypoint", distance: float) -> bool:
    """Whether a junction begins less than *distance* ahead of *waypoint*
    along its lane (any of the lanes it leads on to), looked at every
    :data:`_JUNCTION_APPROACH_STEP_M` and just short of *distance*."""
    looks: List[float] = []
    ahead = _JUNCTION_APPROACH_STEP_M
    while ahead < distance - _JUNCTION_APPROACH_EDGE_M:
        looks.append(ahead)
        ahead += _JUNCTION_APPROACH_STEP_M
    looks.append(distance - _JUNCTION_APPROACH_EDGE_M)
    for ahead in looks:
        for following in waypoint.next(ahead):
            if following.is_junction:
                return True
    return False


def _frame_of(world: "carla.World") -> int:
    """The world's frame now, or ``-1`` where it cannot be read."""
    try:
        return int(world.get_snapshot().frame)
    except (AttributeError, RuntimeError, TypeError):
        return -1


def _from_here(
    path: List["carla.Location"], location: "carla.Location"
) -> List["carla.Location"]:
    """The points of *path* from *location* on: the one nearest it and those
    after, less that nearest one where *location* is already past it (nearer
    the next point than it is)."""
    nearest = 0
    best = float("inf")
    for i, point in enumerate(path):
        gap = location.distance(point)
        if gap < best:
            best = gap
            nearest = i
    if nearest + 1 < len(path) and location.distance(path[nearest + 1]) < path[
        nearest
    ].distance(path[nearest + 1]):
        nearest += 1
    return path[nearest:]


def _progressed(
    path: List["carla.Location"], location: "carla.Location", progress: int
) -> int:
    """How many points of *path* a vehicle at *location* has come to, given
    it had come to *progress*: past the last of the next
    :data:`_PROGRESS_WINDOW` points within :data:`_ROUTE_END_M` of it, again
    from there while one is (a vehicle that missed a point by a little has
    still come past it), and never fewer than *progress*.  Lost from its path
    (:data:`_PROGRESS_LOST_M` from every point about *progress*), past the
    first point of the rest of it within :data:`_ROUTE_END_M` of it."""
    reached = progress
    moved = True
    while moved:
        moved = False
        end = min(len(path), reached + _PROGRESS_WINDOW)
        for i in range(reached, end):
            if location.distance(path[i]) <= _ROUTE_END_M:
                reached = i + 1
                moved = True
    if reached > progress or reached >= len(path):
        return reached
    # Lost from its path: far from every point about its progress, it is
    # looked for along the rest, the first point it has come near.  Not
    # sooner: a path that comes back near itself would be matched against
    # its far part (#1105).
    end = min(len(path), progress + _PROGRESS_WINDOW)
    for i in range(max(0, progress - 1), end):
        if location.distance(path[i]) <= _PROGRESS_LOST_M:
            return reached
    for i in range(end, len(path)):
        if location.distance(path[i]) <= _ROUTE_END_M:
            return _progressed(path, location, i + 1)
    return reached


def _ahead_index(
    path: List["carla.Location"], location: "carla.Location", progress: int
) -> int:
    """Where the points of *path* ahead of *location* start, a vehicle
    *progress* points along it (:attr:`_Kept.progress`): after the one
    nearest it among the last it has come to that are still within
    :data:`_ROUTE_END_M` of it (back from *progress*, up to
    :data:`_PROGRESS_WINDOW` of them, to the first that is not), else at
    *progress*.

    Not that nearest one: the TrafficManager waits for each point to come
    within a few metres, and one beside or behind the vehicle may never.
    Not the nearest on all the path, nor any further back: one that comes
    back near itself (a loop, a U-turn) would be cut at its far part, or
    the vehicle sent back to a point it has passed (#1105).
    """
    cut = min(progress, len(path))
    best = float("inf")
    stop = max(0, progress - _PROGRESS_WINDOW)
    i = cut - 1
    while i >= stop:
        gap = location.distance(path[i])
        if gap > _ROUTE_END_M:
            break
        if gap < best:
            best = gap
            cut = i + 1
        i -= 1
    return cut


def _ahead_of(
    path: List["carla.Location"], location: "carla.Location", progress: int
) -> List["carla.Location"]:
    """The points of *path* ahead of *location*, a vehicle *progress* points
    along it (:func:`_ahead_index`)."""
    return path[_ahead_index(path, location, progress) :]


def _dead_end_within(start: "carla.Waypoint", distance: float) -> bool:
    """Whether some way on from *start* ends within *distance* metres.

    Walked in :data:`_DEAD_END_STEP_M` steps down every branch: ``next()`` is
    empty where a lane ends with no successor.  A road that branches into
    more than :data:`_DEAD_END_MAX_WAYPOINTS` waypoints is taken to go on.
    """
    # Breadth first: every step is as long, so a waypoint is first reached
    # the shortest way, and a branch that meets another again is not cut
    # short by having been reached the long way round first.
    frontier: List[Tuple["carla.Waypoint", float]] = [(start, 0.0)]
    index = 0
    # Where branches meet again, the road on is walked once.
    seen: set[Tuple[int, int, int, int]] = set()
    while index < len(frontier) and len(seen) < _DEAD_END_MAX_WAYPOINTS:
        waypoint, travelled = frontier[index]
        index += 1
        key = (waypoint.road_id, waypoint.section_id, waypoint.lane_id, int(waypoint.s))
        if travelled >= distance or key in seen:
            continue
        seen.add(key)
        ahead = waypoint.next(_DEAD_END_STEP_M)
        if not ahead:
            return True
        for following in ahead:
            frontier.append((following, travelled + _DEAD_END_STEP_M))
    return False


def _half_length(actor: "carla.Actor") -> float:
    """Half of *actor*'s length, m; 0 where its box cannot be read."""
    try:
        return max(0.0, float(actor.bounding_box.extent.x))
    except (AttributeError, RuntimeError):
        return 0.0


def _short_of_end(
    start: "carla.Location", points: List["carla.Location"], short_m: float
) -> List["carla.Location"]:
    """*points* (a way from *start*) ending *short_m* metres sooner along it:
    a vehicle driven to the end stops with its front there, not its middle.
    Empty where the way is no longer than that."""
    if not points or short_m <= 0.0:
        return points
    chain = [start, *points]
    left = short_m
    while len(chain) > 1:
        last, before = chain[-1], chain[-2]
        step = math.hypot(last.x - before.x, last.y - before.y)
        if step > left:
            f = (step - left) / step
            end = type(last)(
                before.x + (last.x - before.x) * f,
                before.y + (last.y - before.y) * f,
                before.z + (last.z - before.z) * f,
            )
            return [*chain[1:-1], end]
        left -= step
        chain.pop()
    return []


def _way_to_dead_end(
    start: "carla.Waypoint", distance: float
) -> List["carla.Location"]:
    """The points from *start* to the nearest end of its lane with no
    successor within *distance* metres, its end last; empty with none.

    Walked as :func:`_dead_end_within` walks, breadth first in
    :data:`_DEAD_END_STEP_M` steps, so the end is the nearest one; the last
    point is the lane's own end (``next_until_lane_end``'s last waypoint),
    not the step before it.
    """
    frontier: List[Tuple["carla.Waypoint", float, int]] = [(start, 0.0, -1)]
    index = 0
    seen: set[Tuple[int, int, int, int]] = set()
    while index < len(frontier) and len(seen) < _DEAD_END_MAX_WAYPOINTS:
        waypoint, travelled, parent = frontier[index]
        here = index
        index += 1
        key = (waypoint.road_id, waypoint.section_id, waypoint.lane_id, int(waypoint.s))
        if travelled >= distance or key in seen:
            continue
        seen.add(key)
        ahead = waypoint.next(_DEAD_END_STEP_M)
        if ahead:
            for following in ahead:
                frontier.append((following, travelled + _DEAD_END_STEP_M, here))
            continue
        chain: List["carla.Location"] = []
        at = here
        while at > 0:
            chain.append(frontier[at][0].transform.location)
            at = frontier[at][2]
        chain.reverse()
        # The lane's last metres, shorter than a step.
        tail = waypoint.next_until_lane_end(_DEAD_END_STEP_M)
        if tail:
            end = tail[-1].transform.location
            if not chain or chain[-1].distance(end) > 0.1:
                chain.append(end)
        return chain
    return []


def _background_lane(
    world: "carla.World", transform: "carla.Transform"
) -> Optional["carla.Transform"]:
    """The centre of the driving lane nearest *transform*, facing along it,
    or ``None`` (logged) where none is within
    :data:`~.base.BACKGROUND_MAX_OFFSET_M` of it."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    location = transform.location
    found = run_carla_map(world).get_waypoint(
        location, project_to_road=True, lane_type=int(carla.LaneType.Driving)
    )
    if found is None:
        logger.info(
            "Background vehicle refused: no driving lane near (%.1f, %.1f)",
            location.x,
            location.y,
        )
        return None
    waypoint: "carla.Waypoint" = found
    yaw = transform.rotation.yaw
    if _heading_error_deg(waypoint.transform.rotation.yaw, yaw) > 90.0:
        # The nearest lane runs against the spot's heading -- a spot near the
        # centre line of a two-way road: the lane beside it that runs the
        # spot's way, if there is one; never a vehicle put facing traffic.
        along = _background_lane_along(waypoint, location, yaw)
        if along is None:
            logger.info(
                "Background vehicle refused at (%.1f, %.1f): its nearest lane "
                "runs the other way",
                location.x,
                location.y,
            )
            return None
        waypoint = along
    lane = waypoint.transform
    offset = _ground_distance(lane.location, location)
    if offset > BACKGROUND_MAX_OFFSET_M:
        # The same value, and the same report, as SUMO's.
        logger.info(
            "Background vehicle refused at (%.1f, %.1f): its nearest lane is "
            "%.1f m away (at most %.1f m)",
            location.x,
            location.y,
            offset,
            BACKGROUND_MAX_OFFSET_M,
        )
        return None
    return lane


def _background_lane_along(
    waypoint: "carla.Waypoint", location: "carla.Location", yaw: float
) -> Optional["carla.Waypoint"]:
    """The driving lane beside *waypoint* nearest *location* whose heading is
    within 90 degrees of *yaw*, or ``None``."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    best: Optional["carla.Waypoint"] = None
    best_offset = math.inf
    for side in (LaneChangeDirection.LEFT, LaneChangeDirection.RIGHT):
        found = _adjacent_lane(waypoint, side)
        if found is None:
            continue
        neighbour: "carla.Waypoint" = found
        if neighbour.lane_type != carla.LaneType.Driving:
            continue
        if _heading_error_deg(neighbour.transform.rotation.yaw, yaw) > 90.0:
            continue
        offset = _ground_distance(neighbour.transform.location, location)
        if offset < best_offset:
            best, best_offset = neighbour, offset
    return best


def _ground_distance(a: "carla.Location", b: "carla.Location") -> float:
    """How far *a* is from *b* across the ground, m: as SUMO measures a
    background vehicle's offset, a lane on a slope or a bridge is no farther
    for the height the spot was asked at."""
    return math.hypot(a.x - b.x, a.y - b.y)


def _require_actor(entity: DrivenEntity, what: str) -> Optional["carla.Actor"]:
    """Return *entity*'s actor, or ``None`` with a warning."""
    actor = _actor_of(entity)
    if actor is None:
        logger.warning(
            "%s: %s asked for before the actor exists", _entity_name(entity), what
        )
    return actor


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _adjacent_lane(
    waypoint: "carla.Waypoint", direction: LaneChangeDirection
) -> Optional["carla.Waypoint"]:
    """Return the waypoint of the lane beside *waypoint* in *direction*.

    ``None`` when there is no lane that way, which is the honest answer to a
    lane change that cannot happen.
    """
    neighbour: Optional["carla.Waypoint"] = None
    if direction is LaneChangeDirection.RIGHT:
        neighbour = waypoint.get_right_lane()
    else:
        neighbour = waypoint.get_left_lane()
    return neighbour


def _same_direction(waypoint: "carla.Waypoint", other: "carla.Waypoint") -> bool:
    """Whether *other*, a lane beside *waypoint*, runs the same way: OpenDRIVE
    numbers the lanes of one direction with one sign, and the TrafficManager
    links only those (``InMemoryMap::FindAndLinkLaneChange`` takes a lane change
    only where the two lane ids' product is positive): a lane change into an
    oncoming lane it never makes."""
    return int(waypoint.lane_id) * int(other.lane_id) > 0


def _lane_change_allowed(
    waypoint: "carla.Waypoint", direction: LaneChangeDirection
) -> bool:
    """Whether the TrafficManager would take a lane change at *waypoint*.

    Taken to link lanes only where the marking lets it cross, and to start
    none in a junction, as CARLA's TrafficManager builds its road graph from
    the waypoints' ``lane_change``; this repository has no CARLA to check it
    against, so it is this backend's reading, not a tested fact."""
    if waypoint.is_junction:
        return False
    bit = _LANE_CHANGE_LEFT_BIT
    if direction is LaneChangeDirection.RIGHT:
        bit = _LANE_CHANGE_RIGHT_BIT
    return (int(waypoint.lane_change) & bit) != 0


def _crossing_safe_speed(
    world: "carla.World",
    actor: "carla.Actor",
    offset: float,
    here: "carla.Location",
    waypoint: Optional["carla.Waypoint"],
) -> float:
    """The speed (m/s) *actor*, at *here* on the lane of *waypoint*, can slow
    from to the nearest vehicle in the way of its crossing
    (:func:`~.base.crossing_safe_speed`); negative: none.

    In the lane's frame, as the vehicle's own heading is off it while crossing.
    """
    if waypoint is None:
        return -1.0
    lane: "carla.Waypoint" = waypoint
    forward = lane.transform.get_forward_vector()
    right = lane.transform.get_right_vector()
    extent = actor.bounding_box.extent
    safest = -1.0
    for other in world.get_actors().filter("vehicle.*"):
        if int(other.id) == int(actor.id):
            continue
        there = other.get_transform().location
        other_extent = other.bounding_box.extent
        velocity = other.get_velocity()
        safe = crossing_safe_speed(
            (there.x - here.x) * forward.x + (there.y - here.y) * forward.y,
            (there.x - here.x) * right.x + (there.y - here.y) * right.y,
            offset,
            extent.x,
            extent.y,
            other_extent.x,
            other_extent.y,
            velocity.x * forward.x + velocity.y * forward.y,
        )
        if safe >= 0.0 and (safest < 0.0 or safe < safest):
            safest = safe
    return safest


def _lane_key_of(waypoint: "carla.Waypoint") -> Tuple[int, int]:
    """Return the ``(road_id, lane_id)`` a waypoint sits on."""
    return (waypoint.road_id, waypoint.lane_id)


def _on_target_side(
    entity: DrivenEntity, key: Tuple[int, int], location: "carla.Location"
) -> bool:
    """Whether the lane *key*, which is not the one aimed at, is where
    *entity*'s target lane leads rather than where its original lane does.

    A lane both lead to is the target side only once the vehicle has been
    there (``_lane_change_crossed``); being on one only the target leads to
    records that it has.
    """
    if not hasattr(entity, "_lane_change_waypoint") or not hasattr(
        entity, "_lane_change_origin"
    ):
        return False
    ahead = _lane_keys_reached(entity, location)
    if key not in ahead:
        return False
    behind = entity._lane_change_origin_ahead
    if behind is not None:
        left: set[Tuple[int, int]] = behind
        if key in left:
            return entity._lane_change_crossed
    entity._lane_change_crossed = True
    return True


def _lane_keys_reached(
    entity: DrivenEntity, location: "carla.Location"
) -> set[Tuple[int, int]]:
    """The lanes *entity*'s lane change target leads to, for one at *location*.

    Walked from the target's waypoint as far as the vehicle can have driven
    (:data:`_LANE_CHANGE_AHEAD_MARGIN_M`), and kept on the entity: walked
    again only when the vehicle has come further than the last walk reached,
    then at least twice as far.  The original lane is walked as far beside
    it, into ``_lane_change_origin_ahead``.  Empty without a target waypoint.
    """
    target = entity._lane_change_waypoint
    if target is None:
        return set[Tuple[int, int]]()
    start: "carla.Waypoint" = target
    needed = (
        2.0 * location.distance(start.transform.location) + _LANE_CHANGE_AHEAD_MARGIN_M
    )
    cached = entity._lane_change_ahead
    if cached is not None and needed <= entity._lane_change_horizon_m:
        known: set[Tuple[int, int]] = cached
        return known
    horizon = max(needed, 2.0 * entity._lane_change_horizon_m)
    keys = _lane_keys_ahead(start, horizon)
    entity._lane_change_ahead = keys
    entity._lane_change_horizon_m = horizon
    origin = entity._lane_change_origin
    if origin is not None:
        beside: "carla.Waypoint" = origin
        entity._lane_change_origin_ahead = _lane_keys_ahead(beside, horizon)
    return keys


def _lane_keys_ahead(start: "carla.Waypoint", distance: float) -> set[Tuple[int, int]]:
    """The ``(road_id, lane_id)`` of every lane *start*'s lane leads to within
    *distance* metres, its own included.

    Walked in :data:`_LANE_CHANGE_AHEAD_STEP_M` steps down every branch,
    nearest first, and no further than
    :data:`_LANE_CHANGE_AHEAD_MAX_WAYPOINTS` waypoints.
    """
    keys: set[Tuple[int, int]] = set()
    keys.add(_lane_key_of(start))
    # Breadth first: every step is as long, so a waypoint is first reached
    # the shortest way, and a branch that meets another again is not cut
    # short by having been reached the long way round first.
    frontier: List[Tuple["carla.Waypoint", float]] = [(start, 0.0)]
    index = 0
    # Where branches meet again, the road on is walked once.
    seen: set[Tuple[int, int, int, int]] = set()
    while index < len(frontier) and len(seen) < _LANE_CHANGE_AHEAD_MAX_WAYPOINTS:
        waypoint, travelled = frontier[index]
        index += 1
        key = (waypoint.road_id, waypoint.section_id, waypoint.lane_id, int(waypoint.s))
        if travelled >= distance or key in seen:
            continue
        seen.add(key)
        for following in waypoint.next(_LANE_CHANGE_AHEAD_STEP_M):
            keys.add(_lane_key_of(following))
            frontier.append((following, travelled + _LANE_CHANGE_AHEAD_STEP_M))
    return keys


def _heading_error_deg(yaw: float, reference_yaw: float) -> float:
    """Return the absolute heading difference in degrees, wrapped to 180."""
    return abs(normalize_angle_deg(yaw - reference_yaw))


# ---------------------------------------------------------------------------
# Turn route geometry
# ---------------------------------------------------------------------------


def compute_turn_route(
    current_wp: "carla.Waypoint",
    direction: TurnDirection,
    *,
    search_distance: float = TURN_SEARCH_DISTANCE_M,
    waypoint_step: float = TURN_WAYPOINT_STEP_M,
    post_junction_distance: float = TURN_POST_JUNCTION_DISTANCE_M,
) -> List["carla.Location"]:
    """Build a waypoint path through the next junction in the desired direction.

    Empty when there is no junction within *search_distance*, or when the
    junction has no way out from the vehicle's lane in *direction*
    (:func:`_pick_branch`).  Unlike the SUMO backend, a junction without the
    turn is not passed for a later one that has it.
    """
    pre_junction_wp, junction_entries = _walk_to_junction(
        current_wp, search_distance, waypoint_step
    )
    if pre_junction_wp is None or not junction_entries:
        return []

    branches: List[List["carla.Waypoint"]] = []
    for entry_wp in junction_entries:
        branch = _trace_through_junction(
            entry_wp, waypoint_step, post_junction_distance
        )
        if branch:
            branches.append(branch)

    if not branches:
        return []

    best = _pick_branch(pre_junction_wp, branches, direction)
    if best is None:
        return []

    path = _clear_of_other_branches(best, branches, TURN_BRANCH_SEPARATION_M)
    return [wp.transform.location for wp in path]


def _clear_of_other_branches(
    best: List["carla.Waypoint"],
    branches: List[List["carla.Waypoint"]],
    separation: float,
) -> List["carla.Waypoint"]:
    """*best* from its first point that is *separation* metres or more from
    every other branch (or, failing that, from the junction's exit).

    The TrafficManager follows a path by taking each point as its nearest
    waypoint and, at a fork, the branch that leads nearest to the next point
    it has not reached.  The branches leave the same lane end together, so a
    point at the start of the junction is as near the straight branch as the
    turning one, and the vehicle can go straight on.
    """
    others = [
        branch
        for branch in branches
        if branch
        and (branch[0].road_id, branch[0].lane_id) != (best[0].road_id, best[0].lane_id)
    ]
    for i in range(len(best)):
        wp = best[i]
        if not wp.is_junction:
            return best[i:]
        location = wp.transform.location
        clear = True
        for other in others:
            if _distance_to_polyline(location, other) < separation:
                clear = False
                break
        if clear:
            return best[i:]
    return best


def _distance_to_polyline(
    location: "carla.Location", polyline: List["carla.Waypoint"]
) -> float:
    """How far *location* is from the polyline through *polyline*'s
    waypoints, across the ground, m."""
    best = math.inf
    for i in range(len(polyline)):
        a = polyline[i].transform.location
        if i + 1 == len(polyline):
            best = min(best, _ground_distance(location, a))
            break
        b = polyline[i + 1].transform.location
        dx = b.x - a.x
        dy = b.y - a.y
        length_sq = dx * dx + dy * dy
        t = 0.0
        if length_sq > 0.0:
            t = ((location.x - a.x) * dx + (location.y - a.y) * dy) / length_sq
            t = max(0.0, min(1.0, t))
        best = min(
            best, math.hypot(location.x - (a.x + t * dx), location.y - (a.y + t * dy))
        )
    return best


def _walk_to_junction(
    start_wp: "carla.Waypoint", search_distance: float, waypoint_step: float
) -> tuple[Optional["carla.Waypoint"], List["carla.Waypoint"]]:
    """Walk forward from *start_wp* until the next OpenDRIVE junction.

    If *start_wp* is already inside a junction it is first skipped so that
    the *next* junction ahead is found.

    Returns:
        ``(pre_junction_waypoint, junction_entry_waypoints)`` where the
        entries are the first waypoints on connecting roads inside the
        junction, or ``(None, [])`` when no junction is found within
        *search_distance*.
    """
    wp = start_wp
    distance = 0.0

    # Skip past current junction (if any)
    while wp.is_junction and distance < search_distance:
        nxt = wp.next(waypoint_step)
        if not nxt:
            return None, []
        wp = nxt[0]
        distance += waypoint_step

    # Walk forward to the next junction boundary
    while distance < search_distance:
        next_wps = wp.next(waypoint_step)
        if not next_wps:
            return None, []

        entries = [w for w in next_wps if w.is_junction]
        if entries:
            pre_junction: Optional["carla.Waypoint"] = wp
            return pre_junction, entries

        wp = next_wps[0]
        distance += waypoint_step

    return None, []


def _trace_through_junction(
    entry_wp: "carla.Waypoint", waypoint_step: float, post_junction_distance: float
) -> List["carla.Waypoint"]:
    """Follow waypoints from *entry_wp* through the junction and a bit beyond.

    The extra post-junction distance provides a stable exit heading for
    direction comparison.
    """
    path: List["carla.Waypoint"] = [entry_wp]
    wp = entry_wp

    # Walk through junction connecting road
    safety_limit = 500
    while wp.is_junction and safety_limit > 0:
        nxt = wp.next(waypoint_step)
        if not nxt:
            break
        wp = nxt[0]
        path.append(wp)
        safety_limit -= 1

    # Continue past junction exit for a reliable heading measurement
    post = 0.0
    while post < post_junction_distance:
        nxt = wp.next(waypoint_step)
        if not nxt:
            break
        wp = nxt[0]
        path.append(wp)
        post += waypoint_step

    return path


def _pick_branch(
    pre_junction_wp: "carla.Waypoint",
    branches: List[List["carla.Waypoint"]],
    direction: TurnDirection,
) -> Optional[List["carla.Waypoint"]]:
    """The branch out of the junction in *direction*, or ``None`` when the
    junction has none (#3866).

    CARLA's yaw is clockwise-positive seen from above, so a left turn's
    heading change is negative.  The branches are classed approximately as
    SUMO's netconvert labels its links in right-hand traffic
    (:data:`_STRAIGHT_MAX_DEG`, :data:`_STRAIGHTER_BY_DEG`,
    :data:`_TURNAROUND_MIN_DEG`):

    - straight: exactly one branch, if any turns less than
      :data:`_STRAIGHT_MAX_DEG` -- of those turning less than
      :data:`_STRAIGHTER_BY_DEG` more than the straightest, the leftmost;
    - left: any other branch turning left, more than
      :data:`_STRAIGHTER_BY_DEG` from the straight one's heading change (a
      branch going its way, such as another lane through the junction
      beside it, is straight on too), that is not a turnaround; right
      likewise.

    LEFT and RIGHT take their branch nearest a 90 deg turn.  The SUMO backend
    takes the first link of the direction its network lists.
    """
    refuse_u_turn(direction, "TrafficManagerBackend")
    entry_yaw = pre_junction_wp.transform.rotation.yaw
    target = _TARGET_DEG[direction]

    turns: List[tuple[float, List["carla.Waypoint"]]] = []
    for branch in branches:
        if not branch:
            continue
        exit_yaw = branch[-1].transform.rotation.yaw
        diff = normalize_angle_deg(exit_yaw - entry_yaw)
        logger.debug("turn route: branch exit_yaw=%.1f, diff=%.1f", exit_yaw, diff)
        turns.append((diff, branch))
    if not turns:
        return None

    straightest = min(abs(diff) for diff, _ in turns)
    straight: Optional[List["carla.Waypoint"]] = None
    straight_diff = math.inf
    for diff, branch in turns:
        if (
            abs(diff) < _STRAIGHT_MAX_DEG
            and abs(diff) - straightest < _STRAIGHTER_BY_DEG
            and diff < straight_diff
        ):
            straight_diff = diff
            straight = branch

    best: Optional[List["carla.Waypoint"]] = None
    if direction is TurnDirection.STRAIGHT:
        best = straight
    else:
        best_score = math.inf
        for diff, branch in turns:
            side = diff < 0.0 if direction is TurnDirection.LEFT else diff > 0.0
            if (
                side
                # A leg going the straight one's way -- another lane of
                # it, which the junction's entry gives a waypoint of its
                # own -- is straight on too.
                and (straight is None or abs(diff - straight_diff) > _STRAIGHTER_BY_DEG)
                and abs(diff) <= _TURNAROUND_MIN_DEG
                and abs(diff - target) < best_score
            ):
                best_score = abs(diff - target)
                best = branch

    if best is None:
        logger.info(
            "turn route: no %s branch; heading changes offered: %s deg",
            direction.value,
            ", ".join(f"{diff:.1f}" for diff, _ in turns),
        )
        return None

    exit_yaw = best[-1].transform.rotation.yaw
    diff = normalize_angle_deg(exit_yaw - entry_yaw)
    logger.info(
        "turn route: selected branch with heading change %.1f deg "
        "(target: %.1f deg %s)",
        diff,
        target,
        direction.value,
    )
    return best
