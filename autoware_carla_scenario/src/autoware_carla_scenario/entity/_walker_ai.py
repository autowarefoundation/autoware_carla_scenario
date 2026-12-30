"""Walk a routed pedestrian with CARLA's own walker controller (#521).

A pedestrian a ``RoutingAction`` sends along its route in ``driver`` mode is
walked by CARLA's ``controller.ai.walker`` where the map has a pedestrian
navigation mesh: the controller keeps to pavements, crosses at crossings
(waiting at the kerb as CARLA's walkers do) and walks round what stands in
its way, which a walker steered straight at its path does not.  It is given
the route a few targets at a time (:data:`TARGET_SPACING_M` apart along the
walk, the next once it is :data:`REACHED_M` short of the last along the
walk, or that near it), and its top speed is the walk's pace.

**Crossing a road away from a crossing** is a walker's own:
``cross_factor`` (0..1, ``None`` CARLA's default, 0) is the probability that
its routes may use the road anywhere.  CARLA keeps one factor for the world,
and reads it only when a walker's controller starts (``Navigation::AddWalker``,
on the client, which draws the walker's road filter from it then): so the
factor is set to the walker's own just before its controller starts, and
back to CARLA's default straight after -- deterministic for 0 and 1, the
draw CARLA makes for a share in between.  Everything runs on the tick loop's
thread, so no two walkers' factors meet.

**Holding.**  A walker held by its route's timing stays on its controller
with a top speed of 0: taken off it, it would be put back on the navigation
mesh's nearest point when it walked on -- a jump, for one that stood off it.
CARLA gives a walker that has stood 4 s a random new target
(``Navigation::UpdateCrowd``, "unblocking"), so every walker's current
target is sent again every :data:`RETARGET_S` seconds and at once when it
walks on.

**A target out of the controller's reach is moved.**  CARLA routes a walker
that may not use the road (its road filter) only to a point within 2 m of a
walkable polygon off the road (``Navigation::GetAgentRoute``'s pick extent);
for any other it finds no route and the walker walks to a random point of
the map instead (``WalkerManager::SetWalkerRoute``), again each time the
target is sent.  A walk recorded on the road is given a cross factor of 1 and
its road stretches are stepped (below); as a safety net for one that is not
(cross factor under a half: the scenario and the map disagree, which is
warned of), a target on a road lanelet and on no walkway or crossing is
moved to the nearest point of a walkway or crossing.

**The walk ends where it is held at its last target.**  Within
:data:`REACHED_M` of its last target (the end of its walk, or the point it was
moved to) the walker's top speed is set to 0 -- as near as its controller
takes it -- and the walk has arrived (:func:`at_walk_end`): the caller ends
it and releases the controller, though the walker stands short of
:data:`~.pedestrian_entity.WALK_ARRIVAL_M` from the end.

**Road stretches are stepped.**  CARLA's controller does not take a walker
across a road where it was recorded crossing it, whatever its cross factor:
the road costs ten times the pavement in its routing, so any crossing within
that is taken instead, and stepping off a kerb starts a stop-and-check that
re-sending a target restarts.  So for a walker that may cross (cross factor
at least a half) the walk is read along its line, a point a metre, against
the Lanelet2 map: a stretch on a road lanelet and on no walkway or crossing
is walked with the framework's own stepping (``drive`` answers ``False`` and
the caller steps it), off the controller.  It is handed back to the
controller only once it stands on a walkway or a crossing again, at least
:data:`HAND_BACK_PAST_M` past the stretch's end along the walk -- never if
the walk ends on the road.  Its position is compared over the tick its
controller starts again, and a jump of more than :data:`SNAP_M` is said.
While stepped it is no crowd agent: walkers on the controller do not steer
round it, nor it round them, so it gives way instead (:func:`give_way`): it
stands while a walker -- or a vehicle -- stands within :data:`GIVE_WAY_M`
ahead of it on its walk, for at most :data:`GIVE_WAY_MAX_S` at a time (two
stepped walkers facing each other would otherwise wait for ever); it does not
stop in the road for traffic coming.

**At the kerb** it checks before it steps off, up to :data:`KERB_WAIT_MAX_S`:
it waits while the traffic light nearest it (the one whose stop waypoint is
nearest, ``WalkerManager::GetTrafficLightAffecting``, any distance) is green
or yellow for the vehicles -- the light rule CARLA's own walkers keep
(``WalkerEventStopAndCheck``) -- and, given turn-back thresholds, while a
vehicle is a threat by the test :class:`~..actions.walk_straight.WalkStraightAction`
turns back by (:func:`~..actions._road_threat.road_threat`: along the road,
by distance or by time to collision).  Once off the kerb it keeps watching:
a threat while it is within its turn-back distance of the kerb turns it back
to just behind the kerb, where it checks again; further out it carries
on.  It stays stepped while it turns back, waits there and steps off again
-- the controller would walk it straight back onto the road.  Turned back
for :data:`KERB_WAIT_MAX_S` in all (waits and steps off again included) it
crosses and turns back no more; one whose steps back get it no nearer the
kerb for :data:`BACK_STALL_S` (a walker behind it) waits where it stands.

A map without a navigation mesh -- ``get_random_location_from_navigation()``
finds nothing -- is said once, and its walkers are stepped along the route as
before (:func:`~.pedestrian_entity.steer_walker`).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional, cast

from ..constants import tick_seconds_or_fixed
from ..kinematics import Vector3
from ..kinematics.walker_motion import WalkerVelocities, simulated_seconds
from ..utils.clearance import HIDDEN_BELOW_M
from ..utils.traffic_light import traffic_light_state_name

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

    from ..trajectory.model import ResolvedTrajectory, TrajectorySample

logger = logging.getLogger(__name__)

__all__ = [
    "BACK_STALL_S",
    "CARLA_CROSS_FACTOR",
    "REACHED_M",
    "RETARGET_S",
    "TARGET_SPACING_M",
    "at_walk_end",
    "back_progress",
    "drive",
    "forget_all",
    "give_way",
    "killed_by_crowd",
    "own_steps",
    "has_navmesh",
    "release",
    "road_stretches",
    "seed_navigation",
    "time_reached",
]

#: CARLA's own pedestrian cross factor (``Navigation::_probability_crossing``).
CARLA_CROSS_FACTOR: float = 0.0
#: Metres between the targets a walker is sent to along its walk.
TARGET_SPACING_M: float = 10.0
#: How near (m) a target counts as reached: that far short of it along the
#: walk, or that far from it in a straight line.
REACHED_M: float = 2.0
#: How often (s of driving) a walker's current target is sent again.
RETARGET_S: float = 2.0
#: How many draws decide a map has no navigation mesh (a draw may miss on
#: one that has).
_NAVMESH_PROBES = 20
#: How near (m) its walk a walker has to stand for its controller to start.
_START_NEAR_M = 3.0
#: How many ticks a walker waits to stand there (one just brought in reads
#: its old place, or under the map, for a tick) before it is stepped toward
#: its walk instead, with a warning: one that stands off it would wait for
#: ever.
_START_WAIT_TICKS = 5
#: Below this (m/s) a walker is held: kept on its controller at a top speed
#: of 0 (taken off it, it would snap back onto the navigation mesh).
_HOLD_MPS = 0.05
#: The share of a walker's cross factor from which its road stretches are
#: stepped.
STEP_CROSSING_FROM: float = 0.5
#: How far (m) past a road stretch's end, along the walk, a stepped walker is
#: handed back to its controller (on a walkway or a crossing).
HAND_BACK_PAST_M: float = 1.0
#: How far (m) a walk is sampled apart to find its road stretches.
_SAMPLE_M: float = 1.0
#: A jump (m) over the tick a controller starts that is said.
SNAP_M: float = 0.5
#: How far (m) into a walkway a target moved off the road is put.
_INTO_WALK_M: float = 0.5
#: How many lanelets nearest a target are searched for a walkway.
_NEAREST_LANELETS = 40
#: How far ahead (m) along its walk a stepped walker gives way to a walker.
GIVE_WAY_M: float = 1.5
#: How far to each side (m) of its walk a walker it gives way to stands
#: (their own size added).
_GIVE_WAY_SIDE_M: float = 0.4
#: The longest (s) a stepped walker gives way at a time.
GIVE_WAY_MAX_S: float = 4.0
#: Below this speed (m/s) a vehicle in a stepped walker's way stands.
_STANDING_MPS: float = 0.5
#: The longest (s) a walker waits at the kerb before it steps off
#: (``WalkerEventStopAndCheck(60)``).
KERB_WAIT_MAX_S: float = 60.0
#: How far (m) beyond what a threat reaches a vehicle is not looked at
#: (to spare the lane search for the far ones).
_THREAT_MARGIN_M: float = 10.0
#: The fastest (m/s) a vehicle is taken to close on a walker at, to bound
#: how far out a time to collision reaches.
_THREAT_SPEED_MPS: float = 20.0
#: How near (m) the place behind the kerb a turned-back walker has reached.
_BACK_REACHED_M: float = 0.3
#: How long (s) a turned-back walker may get no nearer the place behind the
#: kerb (by :data:`_BACK_PROGRESS_M`) before it waits where it stands: its
#: steps back are blocked (a walker behind it).
BACK_STALL_S: float = 1.5
#: How much nearer (m) the place behind the kerb counts as progress.
_BACK_PROGRESS_M: float = 0.05
#: How long (s) each stepped walker has given way, by actor id.
_GIVING_WAY: dict[int, float] = {}
#: How many ticks each walker not yet on its controller has waited to stand
#: on its walk, by actor id.
_START_WAITED: dict[int, int] = {}

#: Whether each episode's map has a navigation mesh, by world id.
_NAVMESH: dict[int, bool] = {}
#: The worlds whose missing navigation mesh has been said, by world id.
_NAVMESH_SAID: set[int] = set()
#: The walkers' velocities, measured from where they stand: a walker on its
#: controller is placed, and its ``get_velocity()`` reads 0.
_WALKING = WalkerVelocities()


class _Driven:
    """A walker on its controller: where it is sent, and how fast."""

    controller: "carla.WalkerAIController"
    targets: list[tuple[float, "carla.Location"]]
    cross_factor: Optional[float]
    index: int
    speed: float
    running: bool
    since_sent: float
    stretches: list[tuple[float, float]]
    stepping: bool
    started_at: Optional[tuple[float, float]]
    kerb_waited: float
    kerb_light: Optional["carla.TrafficLight"]
    kerb_light_read: bool
    kerb_said: str
    turn_back: Optional[tuple[Optional[float], Optional[float], float]]
    kerb_here: float
    back_from: float
    turning_back: bool
    back_to: Optional["TrajectorySample"]
    waiting_back: bool
    back_s: float
    back_gap: float
    back_stalled: float
    held_at_end: bool

    def __init__(
        self,
        controller: "carla.WalkerAIController",
        targets: list[tuple[float, "carla.Location"]],
        cross_factor: Optional[float],
    ) -> None:
        self.controller = controller
        self.targets = targets
        self.cross_factor = cross_factor
        self.index = 0
        self.speed = -1.0
        self.running = False
        self.since_sent = 0.0
        #: ``(start, end)`` along the walk of its road stretches, stepped.
        self.stretches: list[tuple[float, float]] = []
        self.stepping = False
        #: Where the walker stood as its controller last started, to compare.
        self.started_at: Optional[tuple[float, float]] = None
        #: How long (s) it has waited at the kerb of the stretch ahead, and
        #: the light it checks there (read once, as CARLA does), if any.
        self.kerb_waited = 0.0
        self.kerb_light = None
        self.kerb_light_read = False
        self.kerb_said = ""
        #: ``(distance_m, ttc_s, within_m)`` it waits and turns back by, or
        #: ``None``: neither.
        self.turn_back: Optional[tuple[Optional[float], Optional[float], float]] = None
        #: Where along its walk it stepped off the kerb (negative: past
        #: turning back, or no kerb), turning back to, or waiting behind it.
        self.kerb_here = -1.0
        #: The furthest back along its walk (m) it steps back to: where it
        #: set off -- the walk's start, or where it came onto a median.
        self.back_from = 0.0
        self.turning_back = False
        self.back_to = None
        self.waiting_back = False
        #: How long (s) since it first turned back from this kerb: past
        #: :data:`KERB_WAIT_MAX_S` it turns back no more.
        self.back_s = 0.0
        #: The nearest (m) it has come to the place behind the kerb on its
        #: way back, and how long (s) it has come no nearer.
        self.back_gap = 0.0
        self.back_stalled = 0.0
        #: Whether it is held at its last target: its walk has arrived.
        self.held_at_end = False


#: Each driven walker, by actor id.
_DRIVEN: dict[int, _Driven] = {}


def time_reached(waited_s: float, limit_s: float) -> bool:
    """Whether a time added up tick by tick has reached *limit_s*: within
    1e-9 s, as the framework's timers are (#836), so that a limit of a
    whole number of ticks is not a tick late -- 80 ticks of 0.05 s add up to
    a little under 4.0 (#3231)."""
    return waited_s >= limit_s - 1e-9


def _probe_navmesh(world: "carla.World") -> bool:
    """Whether *world*'s map has a pedestrian navigation mesh, drawing
    navigation locations only the first time a world is asked; silent."""
    key = int(world.id) if hasattr(world, "id") else 0
    if key not in _NAVMESH:
        found = False
        for _ in range(_NAVMESH_PROBES):
            if world.get_random_location_from_navigation() is not None:
                found = True
                break
        _NAVMESH[key] = found
    return _NAVMESH[key]


def has_navmesh(world: "carla.World") -> bool:
    """Whether *world*'s map has a pedestrian navigation mesh (asked once per
    episode; a map without one is said once, when a walker first needs it)."""
    found = _probe_navmesh(world)
    key = int(world.id) if hasattr(world, "id") else 0
    if not found and key not in _NAVMESH_SAID:
        _NAVMESH_SAID.add(key)
        logger.warning(
            "The map has no pedestrian navigation mesh: routed walkers are "
            "stepped along their routes, not walked by CARLA's walker "
            "controller (build one when importing the map)"
        )
    return found


def seed_navigation(world: "carla.World", seed: int) -> None:
    """Seed *world*'s pedestrian navigation for a run, after asking (silently;
    :func:`has_navmesh` says a missing mesh when a walker needs it) whether
    its map has a mesh.

    The seed decides ``get_random_location_from_navigation()``, the cross
    factor's draw as a controller starts and random routes.  The probe draws
    navigation locations, but only the first time a world is asked (a soft
    reset keeps the world id), so probed lazily -- at a run's first
    :func:`drive` -- it would take draws from the first run on a world and not
    from the ones after it, and every draw after it would depend on the run's
    place in a batch (#2448).  Probed here, before the seed, its draws come
    before the run's sequence starts, whichever run it is."""
    _probe_navmesh(world)
    world.set_pedestrians_seed(seed)


def _start(world: "carla.World", driven: _Driven) -> None:
    """Put the walker on its controller, with its own cross factor."""
    factor = driven.cross_factor
    if factor is not None:
        # frand() <= factor: -1 is never, 1 is always.
        world.set_pedestrians_cross_factor(-1.0 if factor <= 0.0 else float(factor))
    try:
        driven.controller.start()
    finally:
        if factor is not None:
            world.set_pedestrians_cross_factor(CARLA_CROSS_FACTOR)
    driven.running = True
    driven.speed = -1.0
    driven.since_sent = RETARGET_S  # sent at once


def drive(
    walker: "carla.Actor",
    path: "ResolvedTrajectory",
    here: float,
    speed: float,
    location: Optional["carla.Location"] = None,
    cross_factor: Optional[float] = None,
    turn_back: Optional[tuple[Optional[float], Optional[float], float]] = None,
) -> bool:
    """One tick of *walker* (``here`` m along *path*, a ResolvedTrajectory, at
    *location*) on CARLA's walker controller at *speed* m/s, crossing roads
    away from crossings with probability *cross_factor*, waiting at a kerb and
    turning back by *turn_back* (``(distance_m, ttc_s, within_m)``); ``False``
    when the map has no navigation mesh, while it is stepped, or while it
    stands off its walk past :data:`_START_WAIT_TICKS` ticks, for the caller
    to step it."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    world = walker.get_world()
    if not has_navmesh(world):
        return False
    if location is None:
        location = walker.get_location()
    if int(walker.id) not in _DRIVEN:
        # Not before the walker stands where its walk is: one just brought in
        # (set where it appears) still reads its old place until the world
        # ticks, and a controller started then registers it there -- under
        # the map, at its spawn -- and walks it from wherever that is.
        # For a few ticks only: one that stands off its walk (an initial
        # pose, or a recorded track, more than _START_NEAR_M from it) is
        # stepped toward it (``False``) until it stands near enough.
        on = path.at_distance(here)
        off = math.hypot(location.x - on.x, location.y - on.y)
        if location.z < HIDDEN_BELOW_M or off > _START_NEAR_M:
            key = int(walker.id)
            waited = _START_WAITED.get(key, 0) + 1
            _START_WAITED[key] = waited
            if waited <= _START_WAIT_TICKS:
                return True
            if waited == _START_WAIT_TICKS + 1:
                logger.warning(
                    "walker %d stands %.1f m off its walk (z %.1f) after %d "
                    "ticks: stepped toward it until it is within %.1f m, "
                    "where CARLA's walker controller takes it",
                    key,
                    off,
                    location.z,
                    _START_WAIT_TICKS,
                    _START_NEAR_M,
                )
            return False
        _START_WAITED.pop(int(walker.id), None)
        targets: list[tuple[float, "carla.Location"]] = []
        along = TARGET_SPACING_M
        while along < path.length:
            sample = path.at_distance(along)
            targets.append((along, carla.Location(x=sample.x, y=sample.y, z=sample.z)))
            along += TARGET_SPACING_M
        end = path.at_distance(path.length)
        targets.append((path.length, carla.Location(x=end.x, y=end.y, z=end.z)))
        if cross_factor is None or cross_factor < STEP_CROSSING_FROM:
            moved = _onto_walkways(targets)
            if moved:
                # Its walk is on the road where it may not be: the document
                # (its cross factor) and the map disagree.
                logger.warning(
                    "walker %d: %d of its %d targets on the road, where its "
                    "cross factor (%s) keeps it off -- the scenario and the map "
                    "disagree; sent to the nearest walkway instead",
                    int(walker.id),
                    moved,
                    len(targets),
                    "default" if cross_factor is None else "%.2f" % float(cross_factor),
                )
        blueprint = world.get_blueprint_library().find("controller.ai.walker")
        spawned = world.spawn_actor(blueprint, carla.Transform(), attach_to=walker)
        controller = cast("carla.WalkerAIController", spawned)
        created = _Driven(controller, targets, cross_factor)
        if cross_factor is not None and cross_factor >= STEP_CROSSING_FROM:
            try:
                created.stretches = road_stretches(path)
            except RuntimeError:  # no Lanelet2 map to read the walk against
                created.stretches = []
            if created.stretches:
                logger.info(
                    "walker %d crosses a road away from a crossing: %s m of "
                    "its walk stepped",
                    int(walker.id),
                    ", ".join("%.0f-%.0f" % stretch for stretch in created.stretches),
                )
        _DRIVEN[int(walker.id)] = created
        logger.debug(
            "walker %d: on CARLA's controller (cross factor %s), %d targets to "
            "(%.1f, %.1f)",
            int(walker.id),
            "default" if cross_factor is None else "%.2f" % float(cross_factor),
            len(targets),
            targets[-1][1].x,
            targets[-1][1].y,
        )
    driven = _DRIVEN[int(walker.id)]
    driven.turn_back = turn_back
    _check_snap(walker, driven, location)
    stepped = _stepped(driven, here, location)
    # At a kerb unless it stands on the road: a stretch is stepped from half
    # a sample before it, so one that starts within a metre of the road is
    # stepped from its first tick, before its controller starts -- off the
    # road all the same, at the kerb (#4454).  Only one set off on the road
    # has no kerb behind it.  No Lanelet2 map ("") reads as off the road, as
    # where the controller starts, and has no stretches to step anyway.
    at_kerb = (
        stepped
        and not driven.stepping
        and (driven.running or _kind_at_or_none(location.x, location.y) != "road")
    )
    if at_kerb:
        waiting = _kerb_wait(walker, driven, path, here, location)
        if waiting:
            # Stands at the kerb until the way is clear: on its controller,
            # or, not yet on it, stepped at a standstill.
            if not driven.running:
                walker.apply_control(carla.WalkerControl(speed=0.0))
            elif driven.speed != 0.0:
                driven.controller.set_max_speed(0.0)
                driven.speed = 0.0
            return True
    if stepped and not driven.stepping:
        driven.stepping = True
        # Off the kerb it watches for a threat to turn back from; one that
        # set off on the road has no kerb behind it.
        driven.kerb_here = here if at_kerb else -1.0
        driven.back_from = 0.0
        driven.kerb_waited = 0.0
        driven.kerb_light_read = False
        driven.kerb_said = ""
        driven.turning_back = False
        driven.back_to = None
        driven.waiting_back = False
        driven.back_s = 0.0
        logger.info(
            "walker %d: stepped over the road from %.1f m", int(walker.id), here
        )
        if driven.running:
            _stop(driven)
            own_steps(walker)
    elif not stepped and driven.stepping:
        driven.stepping = False
        driven.since_sent = RETARGET_S
        # Done with this stretch's kerb: a turn-back left set would turn it
        # back again at the next step off.
        driven.turning_back = False
        driven.back_to = None
        driven.waiting_back = False
        driven.back_s = 0.0
        logger.info("walker %d: back on its controller at %.1f m", int(walker.id), here)
    while driven.index < len(driven.targets) - 1:
        along, target = driven.targets[driven.index]
        near = math.hypot(location.x - target.x, location.y - target.y) <= REACHED_M
        if here < along - REACHED_M and not near:
            break
        driven.index += 1
        driven.since_sent = RETARGET_S
    if driven.stepping and driven.turn_back is not None:
        if _turns_back(walker, driven, path, here, location, speed):
            return True  # walking back to the kerb, or waiting behind it
    if driven.stepping:
        return False  # the caller steps it, on the road
    wanted = max(speed, 0.0)
    last = driven.targets[-1][1]
    if (
        driven.index == len(driven.targets) - 1
        and math.hypot(location.x - last.x, location.y - last.y) <= REACHED_M
    ):
        wanted = 0.0  # at its walk's end, as near as its controller goes
        if not driven.held_at_end:
            driven.held_at_end = True
            logger.debug(
                "walker %d: held at its last target, %.1f m along its walk of "
                "%.1f m: arrived",
                int(walker.id),
                here,
                path.length,
            )
    if wanted < _HOLD_MPS:
        wanted = 0.0  # held: on its controller, at a standstill
    if driven.speed < _HOLD_MPS <= wanted:
        driven.since_sent = RETARGET_S  # walking on: its target, at once
    if not driven.running:
        if _kind_at_or_none(location.x, location.y) == "road":
            # Not started standing on the road, where the navigation mesh
            # would put it back on its nearest walkable point (a jump): stepped
            # along its walk until it stands on a walkway or a crossing.
            return False
        driven.started_at = (location.x, location.y)
        _start(world, driven)
    driven.since_sent += tick_seconds_or_fixed(world)
    if time_reached(driven.since_sent, RETARGET_S):
        driven.controller.go_to_location(driven.targets[driven.index][1])
        driven.since_sent = 0.0
    if abs(wanted - driven.speed) > 0.05:
        driven.controller.set_max_speed(wanted)
        driven.speed = wanted
    return True


def _threat(
    walker: "carla.Actor",
    location: "carla.Location",
    turn_back: Optional[tuple[Optional[float], Optional[float], float]],
    standing: bool,
) -> str:
    """What threatens *walker* at *location* by its turn-back thresholds
    (:func:`~..actions._road_threat.road_threat`), or ``""``; *standing*: as
    if it stood (at the kerb), not walking at its velocity."""
    if turn_back is None:
        return ""
    from ..actions._road_threat import road_threat  # noqa: PLC0415

    distance_m, ttc_s, _within = turn_back
    reach = _THREAT_MARGIN_M
    if distance_m is not None:
        reach += distance_m
    if ttc_s is not None:
        reach = max(reach, ttc_s * _THREAT_SPEED_MPS + _THREAT_MARGIN_M)
    walking_x = walking_y = 0.0
    if not standing:
        velocity = _walking(walker, location)
        if velocity is not None:
            walking_x, walking_y = float(velocity.x), float(velocity.y)
    try:
        found = road_threat(
            walker.get_world(), location, walking_x, walking_y, distance_m, ttc_s, reach
        )
    except (AttributeError, RuntimeError):
        return ""  # a world with no vehicles to ask (a test double)
    return "" if found is None else found


def _walking(walker: "carla.Actor", location: "carla.Location") -> Optional[Vector3]:
    """*walker*'s velocity at *location*, measured from where it stood when
    last asked (:class:`~..kinematics.walker_motion.WalkerVelocities`), or
    ``None`` where it cannot be read."""
    try:
        return _WALKING.walker(walker, simulated_seconds(walker.get_world()), location)
    except (AttributeError, RuntimeError):
        return None


def _turns_back(
    walker: "carla.Actor",
    driven: _Driven,
    path: "ResolvedTrajectory",
    here: float,
    location: "carla.Location",
    speed: float,
) -> bool:
    """One tick of a stepped walker watching for a threat off the kerb
    (``turn_back``): whether it walks back to the kerb, or waits behind it,
    this tick -- else the caller steps it on.  Within ``within_m`` of the
    kerb a threat turns it back to :data:`~..actions._road_threat.STEP_BACK_M`
    behind it (no further back than where its walk began), where it checks at
    the kerb again (where it waits if it gets no nearer for
    :data:`BACK_STALL_S`), stepped all the while -- for at most
    :data:`KERB_WAIT_MAX_S` from the first turn back, after which it crosses;
    further out it carries on.  Past the end of the stretch it stepped onto
    (across a road narrower than ``within_m``), it carries on too -- unless
    another stretch starts within ``within_m`` ahead (and at most
    :data:`~..actions._road_threat.TURN_BACK_AHEAD_MAX_M`): on a median, it
    sets off again from there, a kerb to turn back to (for
    :data:`KERB_WAIT_MAX_S` of its own), and steps back no further than onto
    the median.  As a
    :class:`~..actions.walk_straight.WalkStraightAction` pedestrian does."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from ..actions._road_threat import (  # noqa: PLC0415
        STEP_BACK_M,
        TURN_BACK_AHEAD_MAX_M,
    )

    turn_back = driven.turn_back
    assert turn_back is not None
    _distance, _ttc, within_m = turn_back
    # Where it stands each tick off the kerb, for its velocity when a threat
    # is looked for (asked again this tick, the same).
    _walking(walker, location)
    if driven.back_to is not None:
        driven.back_s += tick_seconds_or_fixed(walker.get_world())
        if time_reached(driven.back_s, KERB_WAIT_MAX_S) and (
            driven.turning_back or driven.waiting_back or driven.kerb_here >= 0.0
        ):
            # Turned back, waiting and stepping off again for as long as it
            # waits at a kerb at most (WalkerEventStopAndCheck(60)): it
            # crosses, and turns back no more -- a threat it walks into
            # whenever it steps off, or that never goes, would hold it for
            # ever.
            if driven.kerb_said != "crosses":
                logger.info(
                    "walker %d: crosses after %.0f s turning back from the kerb",
                    int(walker.id),
                    driven.back_s,
                )
            driven.turning_back = False
            driven.waiting_back = False
            driven.kerb_waited = 0.0
            driven.kerb_light_read = False
            driven.kerb_said = "crosses"
            if here >= driven.kerb_here:
                _give_up_kerb(driven)
                driven.kerb_said = ""
            # Else still behind the kerb: its kerb and the place behind it
            # kept, it stays stepped (_stepped) until it is off the kerb
            # again -- handed back to its controller there, it would wait at
            # the kerb and turn back all over again (#2003).
            return False
    if driven.waiting_back:
        if _kerb_wait(walker, driven, path, here, location):
            walker.apply_control(carla.WalkerControl(speed=0.0))
            return True
        driven.waiting_back = False
        # Off the kerb again, from behind it: still watched from the kerb it
        # stepped off (turned back again, to the same place), until it has
        # been turning back for KERB_WAIT_MAX_S (above).
        driven.kerb_waited = 0.0
        driven.kerb_light_read = False
        driven.kerb_said = ""
        return False
    if driven.turning_back:
        return _walk_back(walker, driven, location, speed)
    if driven.kerb_here < 0.0:
        return False
    # The stretch's ends are sampled (to within half a sample): the stretch
    # is looked for half a sample early, and passed once the map does not
    # have the walker on the road (no Lanelet2 map reads as off the road,
    # though without one there are no stretches), or once it is half a
    # sample past the sampled end.
    crossed = _crossed_to(driven.stretches, driven.kerb_here, here + _SAMPLE_M / 2.0)
    if crossed is not None:
        sampled_end, _next = crossed
        if (
            _kind_at_or_none(location.x, location.y) == "road"
            and here <= sampled_end + _SAMPLE_M / 2.0
        ):
            crossed = None  # still on the road it stepped onto
    if crossed is not None:
        _end, ahead = crossed
        if ahead < 0.0 or ahead - here > min(within_m, TURN_BACK_AHEAD_MAX_M):
            # Past the road it stepped onto, with no more road ahead within
            # turning back: across, on the far side.  Turning back would send
            # it back over the road it has just crossed (#2852).
            logger.info(
                "walker %d: has crossed the road at %.1f m; it keeps going",
                int(walker.id),
                here,
            )
            _give_up_kerb(driven)
            return False
        # More road ahead: a median, a refuge, a strip between carriageways.
        # It sets off again from here, the first place off the road, a kerb
        # (the next stretch's) to turn back to, stepping back no further
        # than onto the median (#2852) -- a fresh kerb, with its own
        # KERB_WAIT_MAX_S of turning back.
        driven.kerb_here = ahead
        driven.back_from = min(here, ahead)
        driven.back_to = None
        driven.back_s = 0.0
    out_m = here - driven.kerb_here
    if out_m > within_m:
        _give_up_kerb(driven)  # too far out to turn back: it carries on
        return False
    threat = _threat(walker, location, turn_back, standing=False)
    if not threat:
        return False
    kerb = driven.kerb_here
    if driven.back_from > 0.0:
        # On a median, short of the next carriageway: it steps back from
        # where it stands, as before the first one (where it stepped off
        # just short of the road), no further back than onto the median.
        kerb = min(kerb, here)
        if _kind_at_or_none(location.x, location.y) == "road":
            # On the next carriageway, whose start is sampled (to within half
            # a sample): stepped back from where it may start at the
            # earliest, so that stopping short of the place (by
            # _BACK_REACHED_M) still leaves it on the median.
            kerb = min(kerb, driven.kerb_here - _SAMPLE_M / 2.0)
    back = path.at_distance(max(driven.back_from, 0.0, kerb - STEP_BACK_M))
    driven.back_to = back
    driven.turning_back = True
    driven.back_gap = math.inf
    driven.back_stalled = 0.0
    logger.info(
        "walker %d: turns back %.2f m onto the road (%s)",
        int(walker.id),
        max(out_m, 0.0),
        threat,
    )
    # Its first step back this tick (not _turns_back again: this tick is
    # already counted in back_s).
    return _walk_back(walker, driven, location, speed)


def _give_up_kerb(driven: _Driven) -> None:
    """*driven* turns back from the kerb it stepped off no more: its kerb
    and its turn-back cleared, so that it is handed back to its controller
    once off the road and waits, or turns back, at the next road's kerb as on
    a walk with no turn-back.  A place behind the kerb left set kept it
    stepped behind the next road stretch (:func:`_stepped`), where it skipped
    the kerb wait, and the kerb given up, did not turn back (#4409)."""
    driven.kerb_here = -1.0
    driven.turning_back = False
    driven.back_to = None
    driven.waiting_back = False
    driven.back_s = 0.0


def back_progress(
    gap: float, nearest: float, stalled_s: float, tick_s: float
) -> tuple[float, float]:
    """A tick of a turned-back walker *gap* (m) from where it walks back to:
    the nearest it has come (by :data:`_BACK_PROGRESS_M`) and the seconds it
    has come no nearer, from the *nearest* and *stalled_s* before this tick
    of *tick_s* s.  Stalled for :data:`BACK_STALL_S`, its steps back are
    blocked.  Start with *nearest* ``math.inf``.  The turn-back both a routed
    walker (:func:`_walk_back`) and
    :class:`~..actions.walk_straight.WalkStraightAction` stall by."""
    if gap < nearest - _BACK_PROGRESS_M:
        return gap, 0.0
    return nearest, stalled_s + tick_s


def _walk_back(
    walker: "carla.Actor",
    driven: _Driven,
    location: "carla.Location",
    speed: float,
) -> bool:
    """One tick of a turned-back *walker* (at *location*) walking back to the
    place behind the kerb: once there -- or once its steps get it no nearer
    for :data:`BACK_STALL_S` -- it waits where it stands.  Always ``True``:
    it is stepped here this tick."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    from .pedestrian_entity import walker_control_speed  # noqa: PLC0415

    target = driven.back_to
    assert target is not None
    dx, dy = target.x - location.x, target.y - location.y
    gap = math.hypot(dx, dy)
    nearest, stalled_s = back_progress(
        gap,
        driven.back_gap,
        driven.back_stalled,
        tick_seconds_or_fixed(walker.get_world()),
    )
    driven.back_gap = nearest
    driven.back_stalled = stalled_s
    if gap <= _BACK_REACHED_M or time_reached(driven.back_stalled, BACK_STALL_S):
        walker.apply_control(carla.WalkerControl(speed=0.0))
        driven.turning_back = False
        driven.waiting_back = True
        if gap <= _BACK_REACHED_M:
            logger.info("walker %d: is back behind the kerb", int(walker.id))
        else:
            # Its steps back blocked (a walker behind it): it waits where
            # it stands, as it would behind the kerb.
            logger.info(
                "walker %d: gets no nearer the kerb in %.1f s, waits %.1f m "
                "short of it",
                int(walker.id),
                driven.back_stalled,
                gap,
            )
        return True
    walker.apply_control(
        carla.WalkerControl(
            direction=carla.Vector3D(x=dx / gap, y=dy / gap, z=0.0),
            speed=walker_control_speed(max(speed, 1.0)),
        )
    )
    return True


def _kerb_wait(
    walker: "carla.Actor",
    driven: _Driven,
    path: "ResolvedTrajectory",
    here: float,
    location: "carla.Location",
) -> bool:
    """Whether *walker*, at the kerb of the road stretch ahead (``here`` m
    along *path*, at *location*), waits this tick before it steps off: the
    light nearest it green or yellow for the vehicles, or a vehicle a threat
    by its turn-back thresholds -- for at most :data:`KERB_WAIT_MAX_S`."""
    world = walker.get_world()
    if time_reached(driven.kerb_waited, KERB_WAIT_MAX_S):
        if driven.kerb_said != "timeout":
            driven.kerb_said = "timeout"
            logger.info(
                "walker %d: steps off the kerb after %.0f s waiting",
                int(walker.id),
                driven.kerb_waited,
            )
        return False
    if not driven.kerb_light_read:
        driven.kerb_light_read = True
        driven.kerb_light = _nearest_light(world, location)
    why = ""
    light = driven.kerb_light
    if light is not None:
        # typesafe_carla's get_state() is a plain int, whose str() is "2",
        # not "Green": the name comes from the shared helper.
        try:
            state = traffic_light_state_name(light.get_state())
        except RuntimeError:
            state = ""
        if state == "Green" or state == "Yellow":
            why = "the light (%d) %s for the vehicles" % (int(light.id), state)
    if not why:
        threat = _threat(walker, location, driven.turn_back, standing=True)
        if threat:
            why = threat
    if not why:
        if driven.kerb_waited > 0.0:
            logger.info(
                "walker %d: steps off the kerb after %.1f s waiting",
                int(walker.id),
                driven.kerb_waited,
            )
        return False
    # Said once per light or vehicle waited for, not as its distance changes.
    said = why.split(" m away")[0].split(" s away")[0]
    said = said.rsplit(" ", 1)[0] if said != why else said
    if said != driven.kerb_said:
        driven.kerb_said = said
        logger.info("walker %d: waits at the kerb for %s", int(walker.id), why)
    driven.kerb_waited += tick_seconds_or_fixed(world)
    return True


#: Each episode's traffic lights' stop waypoints, by world id.
_LIGHTS: dict[int, list[tuple["carla.TrafficLight", float, float, float]]] = {}


def _nearest_light(
    world: "carla.World", location: "carla.Location"
) -> Optional["carla.TrafficLight"]:
    """The traffic light whose stop waypoint is nearest *location*, at any
    distance (``WalkerManager::GetTrafficLightAffecting``, max_distance -1),
    or ``None`` on a map with none."""
    key = int(world.id) if hasattr(world, "id") else 0
    if key not in _LIGHTS:
        stops: list[tuple["carla.TrafficLight", float, float, float]] = []
        try:
            for actor in world.get_actors().filter("traffic.traffic_light"):
                light = cast("carla.TrafficLight", actor)
                for waypoint in light.get_stop_waypoints():
                    at = waypoint.transform.location
                    stops.append((light, at.x, at.y, at.z))
        except (AttributeError, RuntimeError):
            stops = []
        _LIGHTS.clear()
        _LIGHTS[key] = stops
    best: Optional["carla.TrafficLight"] = None
    nearest = float("inf")
    for light, x, y, z in _LIGHTS[key]:
        d = (location.x - x) ** 2 + (location.y - y) ** 2 + (location.z - z) ** 2
        if d < nearest:
            nearest, best = d, light
    return best


def give_way(
    walker: "carla.Actor",
    path: "ResolvedTrajectory",
    here: float,
    location: "carla.Location",
) -> bool:
    """Whether *walker*, stepped (``here`` m along *path*, at *location*),
    is to stand this tick for a walker in its way: one within
    :data:`GIVE_WAY_M` ahead along its walk, for at most
    :data:`GIVE_WAY_MAX_S` at a time."""
    from ..utils.clearance import first_in_way  # noqa: PLC0415

    key = int(walker.id)
    world = walker.get_world()
    ahead = path.at_distance(min(here + 1.0, path.length))
    heading = math.degrees(math.atan2(ahead.y - location.y, ahead.x - location.x))
    found = first_in_way(
        world,
        key,
        location.x,
        location.y,
        heading,
        "walker",
        GIVE_WAY_M,
        _GIVE_WAY_SIDE_M,
        z=float(location.z),
    )
    what = "walker"
    if found is None:
        # A vehicle standing in its way (its width and the margin across);
        # traffic coming is not stopped for in the middle of the road.
        try:
            half = float(walker.bounding_box.extent.y) + _GIVE_WAY_SIDE_M
        except AttributeError:
            half = _GIVE_WAY_SIDE_M
        found = first_in_way(
            world,
            key,
            location.x,
            location.y,
            heading,
            "vehicle",
            GIVE_WAY_M,
            half,
            z=float(location.z),
        )
        if found is not None and found.speed >= _STANDING_MPS:
            found = None  # coming: not waited for in the middle of the road
        what = "vehicle"
    if found is None:
        _GIVING_WAY.pop(key, None)
        return False
    waited = _GIVING_WAY.get(key, 0.0)
    if time_reached(waited, GIVE_WAY_MAX_S):
        return False  # walks on; waits again once the way has been clear
    if waited == 0.0:
        logger.info(
            "walker %d: gives way to %s %d, %.1f m along its walk",
            key,
            what,
            int(found.id),
            here,
        )
    _GIVING_WAY[key] = waited + tick_seconds_or_fixed(world)
    return True


def road_stretches(path: "ResolvedTrajectory") -> list[tuple[float, float]]:
    """``(start, end)`` along *path* (m) of its stretches on a road lanelet
    and on no walkway or crossing: where it crosses a road away from one."""
    stretches: list[tuple[float, float]] = []
    start: Optional[float] = None
    along = 0.0
    while True:
        point = path.at_distance(min(along, path.length))
        if _kind_at(point.x, point.y) == "road":
            if start is None:
                start = max(0.0, along - _SAMPLE_M / 2.0)
        elif start is not None:
            stretches.append((float(start), along - _SAMPLE_M / 2.0))
            start = None
        if along >= path.length:
            break
        along += _SAMPLE_M
    if start is not None:
        stretches.append((float(start), path.length))
    return stretches


def _crossed_to(
    stretches: list[tuple[float, float]], kerb_here: float, here: float
) -> Optional[tuple[float, float]]:
    """Whether a walker *here* m along its walk is past the end of the road
    stretch (of *stretches*) it stepped onto at *kerb_here*: ``None`` if not
    (or if no stretch is found), else ``(end, ahead)`` -- that stretch's end
    and where the next one starts (``-1.0``: none)."""
    for index in range(len(stretches)):
        start, end = stretches[index]
        if end < kerb_here:
            continue
        if here <= end:
            return None
        if index + 1 < len(stretches):
            return end, stretches[index + 1][0]
        return end, -1.0
    return None


def _stepped(driven: _Driven, here: float, location: "carla.Location") -> bool:
    """Whether the walker, *here* m along its walk, is to be stepped: in a
    road stretch (from just before it), or past one and not yet on a
    walkway or a crossing :data:`HAND_BACK_PAST_M` beyond it -- and while it
    turns back from a stretch's kerb, waits behind it, or steps off again
    from there (behind the stretch, where the controller would walk it
    straight back onto the road)."""
    if driven.turning_back or driven.waiting_back:
        return True
    for start, end in driven.stretches:
        if here < start - 0.5:
            # Behind the stretch: stepped only on its way back onto it from
            # where it turned back to.
            return driven.stepping and driven.back_to is not None
        if here <= end:
            return True
        if driven.stepping and not (
            here >= end + HAND_BACK_PAST_M
            and _kind_at(location.x, location.y) == "walk"
        ):
            # Past the stretch: back to the controller only standing on a
            # walkway or a crossing, a metre on from the kerb.
            return True
    return False


def own_steps(walker: "carla.Actor") -> None:
    """Let *walker* take steps again (``apply_control``) off its controller.
    Starting the controller set the walker's physics and its collisions off
    (``WalkerAIController::Start``) and stopping it sets neither on again: a
    walker moved by CARLA's navigation ignores steps until its physics is on,
    and with its collisions off it falls through the ground."""
    try:
        walker.set_simulate_physics(True)
    except (AttributeError, RuntimeError):
        pass
    try:
        walker.set_collisions(True)
    except (AttributeError, RuntimeError):
        pass


def _check_snap(
    walker: "carla.Actor", driven: _Driven, location: "carla.Location"
) -> None:
    """Say a jump over the tick the walker's controller started."""
    before = driven.started_at
    if before is None:
        return
    driven.started_at = None
    jump = math.hypot(location.x - before[0], location.y - before[1])
    if jump > SNAP_M:
        logger.warning(
            "walker %d jumped %.1f m as its controller started at (%.1f, %.1f)",
            int(walker.id),
            jump,
            before[0],
            before[1],
        )


def _onto_walkways(targets: list[tuple[float, "carla.Location"]]) -> int:
    """Move each of *targets* on a road lanelet (and on no walkway or
    crossing) to the nearest walkway or crossing; how many were moved."""
    moved = 0
    for _along, target in targets:
        try:
            if _kind_at(target.x, target.y) != "road":
                continue
            onto = _nearest_walk(target.x, target.y)
        except RuntimeError:  # no Lanelet2 map to read
            return moved
        if onto is None:
            continue
        target.x, target.y = onto
        moved += 1
    return moved


def _nearest_walk(x: float, y: float) -> Optional[tuple[float, float]]:
    """The point of a walkway or crossing nearest CARLA ``(x, y)``,
    :data:`_INTO_WALK_M` inside it where that is still on one, or ``None``
    with none near."""
    import lanelet2.core  # noqa: PLC0415
    import lanelet2.geometry  # noqa: PLC0415

    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import (  # noqa: PLC0415
        carla_xy_to_map,
        map_xy_to_carla,
    )
    from ..route.geometry import MapFeatures  # noqa: PLC0415

    mm = MapManager.get_instance()
    offset = mm.mgrs_offset
    px, py = carla_xy_to_map(x, y, offset)
    point = lanelet2.core.BasicPoint2d(px, py)
    best: Optional[tuple[float, float, float]] = None
    for distance, lanelet in lanelet2.geometry.findNearest(
        mm.lanelet_map.laneletLayer, point, _NEAREST_LANELETS
    ):
        if not MapFeatures.is_walkable(lanelet):
            continue
        if best is not None and distance >= best[0]:
            break
        corners = [(c.x, c.y) for c in lanelet.polygon2d()]
        for i, (ax, ay) in enumerate(corners):
            bx, by = corners[(i + 1) % len(corners)]
            dx, dy = bx - ax, by - ay
            span = dx * dx + dy * dy
            u = 0.0 if span <= 0.0 else ((px - ax) * dx + (py - ay) * dy) / span
            u = min(1.0, max(0.0, u))
            qx, qy = ax + u * dx, ay + u * dy
            gap = math.hypot(px - qx, py - qy)
            if best is None or gap < best[0]:
                best = (gap, qx, qy)
    if best is None:
        return None
    gap, qx, qy = best
    if gap > 1e-6:
        ix = qx + (qx - px) / gap * _INTO_WALK_M
        iy = qy + (qy - py) / gap * _INTO_WALK_M
        inside_x, inside_y = map_xy_to_carla(ix, iy, offset)
        if _kind_at(inside_x, inside_y) == "walk":
            qx, qy = ix, iy
    return map_xy_to_carla(qx, qy, offset)


def _kind_at_or_none(x: float, y: float) -> str:
    """:func:`_kind_at`, or ``""`` without a Lanelet2 map to read."""
    try:
        return _kind_at(x, y)
    except RuntimeError:
        return ""


def _kind_at(x: float, y: float) -> str:
    """``"walk"`` on a walkway or a crossing, ``"road"`` on a road lanelet
    only, ``""`` on none: what the Lanelet2 map has at CARLA ``(x, y)``."""
    import lanelet2.core  # noqa: PLC0415
    import lanelet2.geometry  # noqa: PLC0415

    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import carla_xy_to_map  # noqa: PLC0415
    from ..route.geometry import MapFeatures  # noqa: PLC0415

    mm = MapManager.get_instance()
    map_x, map_y = carla_xy_to_map(x, y, mm.mgrs_offset)
    point = lanelet2.core.BasicPoint2d(map_x, map_y)
    kind = ""
    for _distance, lanelet in lanelet2.geometry.findWithin2d(
        mm.lanelet_map.laneletLayer, point, 0.0
    ):
        if MapFeatures.is_walkable(lanelet):
            return "walk"
        if MapFeatures.is_road(lanelet):
            kind = "road"
    return kind


def killed_by_crowd(walker_id: int) -> bool:
    """Whether CARLA's crowd has taken *walker_id* for run over: a vehicle
    came within its avoidance radius (``dtCrowd`` marks the agent dead with
    no contact -- a walker on its controller has its collisions off), and
    ``WalkerNavigation`` then destroys its controller and starts the walker's
    death life span, which removes it some ten seconds later."""
    driven = _DRIVEN.get(int(walker_id))
    if driven is None or not driven.running:
        return False
    try:
        return not bool(driven.controller.is_alive)
    except (AttributeError, RuntimeError):
        return False


def at_walk_end(walker_id: int) -> bool:
    """Whether *walker_id*, on its controller, is held at its walk's last
    target (within :data:`REACHED_M` of it): its walk has arrived, short of
    the end as near as the controller takes it, or at the point a target on
    the road was moved to."""
    driven = _DRIVEN.get(int(walker_id))
    return driven is not None and driven.held_at_end


def release(walker_id: int) -> bool:
    """Stop and destroy *walker_id*'s controller, if it has one; whether it
    was walking it (stopped here), for the caller to let the walker take
    steps again (:func:`own_steps`)."""
    _GIVING_WAY.pop(int(walker_id), None)
    _START_WAITED.pop(int(walker_id), None)
    _WALKING.forget(int(walker_id))
    driven = _DRIVEN.pop(int(walker_id), None)
    if driven is None:
        return False
    running = driven.running
    if running:
        _stop(driven)
    try:
        driven.controller.destroy()
    except RuntimeError:
        pass
    return running


def forget_all() -> None:
    """Forget every walker this module drives or watches -- a run ended, or
    one begins -- without a call to the server.

    What a run leaves is otherwise only released by :func:`release`, which
    the world reset after a run does not call: an actor id the next run's
    world reuses would be driven with the dead controller and the targets of
    the run before.  The controllers themselves are actors
    (``controller.ai.walker``) that the world reset and the leftovers' sweep
    at the start of a run destroy, so nothing is stopped or destroyed here:
    after a server that died mid-run, a call per walker could each wait out
    the client's timeout."""
    _DRIVEN.clear()
    _GIVING_WAY.clear()
    _START_WAITED.clear()
    _WALKING.clear()


def _stop(driven: _Driven) -> None:
    """Take the walker off its controller."""
    driven.running = False
    try:
        driven.controller.stop()
    except RuntimeError:
        pass
