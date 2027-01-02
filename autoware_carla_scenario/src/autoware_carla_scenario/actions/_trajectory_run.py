"""Move an entity along a trajectory: the engine behind ``RoutingAction``.

What OpenSCENARIO's trajectory-following action does, with the same four parts
-- the trajectory, its time reference, the following mode and an initial
distance offset (see :mod:`autoware_carla_scenario.trajectory.model`).  It is
not a scenario action of its own any more: a
:class:`~autoware_carla_scenario.actions.RoutingAction` in ``follow`` or
``position`` mode runs on it, and so do the adversities that drive a planned
path (:mod:`._adversarial_execution`, :mod:`.stalled_object`).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Callable, Optional, Union, cast

from ..enum_settings import bool_setting
from ..action_state import ActionState
from ..conditions import BaseCondition
from ..conditions.base import ScenarioResult
from ..constants import FIXED_DELTA_SECONDS, tick_seconds
from ..coordinate.assigned_route import assign_route, release_route
from ..coordinate.poses import CarlaWorldPose
from ..entity.pedestrian_entity import (
    WALKER_LOOKAHEAD_M,
    steer_walker,
    walker_control_speed,
)
from ..entity.registry import find_pedestrian_entity, find_vehicle_entity
from ..entity_role import EntityRole
from ..kinematics.vector import Vector3
from ..kinematics.walker_motion import (
    GAP_TICKS,
    WalkerVelocities,
    is_walker,
    simulated_seconds,
)
from ..traffic.base import actor_destroyed
from ..trajectory.model import (
    ReferenceContext,
    ResolvedTrajectory,
    Trajectory,
    TrajectoryFollowingMode,
    TrajectorySample,
    TrajectoryTiming,
    shifts_lanes,
)
from ._departures import DepartureTimeline, TimelineVertex
from ._speed_profile import SpeedRamp
from ..utils.vehicles import as_vehicle
from ..control_domain import ControlDomain, movement_of
from .base import PATH_AHEAD_STEP_M, BaseAction, TickTiming
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from collections.abc import Callable

    from carla_driver_interface.geometry import Pose as _Pose
    from carla_driver_interface.geometry import Trajectory as _Plan

    from ..driver.control import ControlConfig, TrajectoryFollower
    from ._path_crossing import _SmoothPath
    from ..entity.pedestrian_entity import PedestrianEntity
    from ..traffic.driven import BackendDriven

logger = logging.getLogger(__name__)

#: How far before its end (s) a run that does not stop is sampled at last, so
#: the entity keeps the last segment's velocity there.
_END_EPSILON_S = 1e-6

__all__ = ["ARRIVAL_TOLERANCE_M", "HIDDEN_DEPTH_M", "TrajectoryRun"]

#: How near the end of the path (m) a followed trajectory counts as finished.
#: A controller tracks a target rather than sitting on it, so ``follow`` mode
#: needs a band; ``position`` mode is on the path and needs none.
ARRIVAL_TOLERANCE_M: float = 1.0

#: How far under the road (m) a hidden entity is parked: out of every sensor's
#: view and of every other actor's way.
HIDDEN_DEPTH_M: float = 500.0

#: How far ahead of the entity (m) the controller is shown the path.  Past the
#: lookahead the controller never looks, and a window keeps a path that passes
#: the same place twice from being steered towards its other pass.
_PLAN_HORIZON_M = 60.0
#: The least lookahead (m) pure pursuit steers a FOLLOW-mode vehicle by (the
#: driver interface's is 4 m, for a policy's plans).  A path is to be kept
#: to: pursued 4 m ahead, a car cut into and out of a junction's 8 m corner
#: by 0.1-0.16 m, which moved a turning Euro NCAP impact by 5 % of its width;
#: at 2.5 m it keeps within a few centimetres.  Above 4.2 m/s the speed-scaled
#: lookahead (0.6 s) takes over.
FOLLOW_MIN_LOOKAHEAD_M: float = 2.5
#: How far behind the entity (m) the plan starts, so the controller's own
#: projection onto it has a segment to land on.
_PLAN_BEHIND_M = 2.0
#: Below this speed (m/s) an untimed trajectory is not moving at all.
_STANDSTILL_MPS = 0.05
#: How far ahead (m) a walker following the path is aimed.
_WALKER_LOOKAHEAD_M = WALKER_LOOKAHEAD_M
#: How near (m) a walker has to come to a waiting vertex to have reached it.
#: A walker stops where it is told to, so it needs less of a band than a car.
_WALKER_GATE_TOLERANCE_M = 0.3
#: The slowest (m/s) a walker is sent towards a waiting vertex it has not
#: reached yet, so that it gets there rather than creeping up on it for ever.
_WALKER_GATE_CREEP_MPS = 0.5
#: The deceleration (m/s²) a ``FOLLOW`` plan brakes at to stop at a vertex
#: whose condition has not held yet.
_GATE_DECELERATION_MPS2 = 2.0
#: A timed path that moves less than this (m) over its last
#: _AT_REST_WINDOW_S ends at rest: a vehicle there waits for its end time.
_AT_REST_DISTANCE_M = 0.05
_AT_REST_WINDOW_S = 0.5
#: How long (s) a timed path stays on one point, at least, for a ``FOLLOW``
#: vehicle to stand there on the brake: a **stop**, as the trajectory model
#: tells one from the pauses of a recording resampled onto a faster tick
#: (``trajectory.model._STOP_MIN_S``), which a vehicle drives through.
_STOP_HOLD_MIN_S = 0.5
#: The deceleration (m/s²) a ``FOLLOW`` vehicle is taken to brake at on full
#: brake, to put it on the brake where it comes to rest at a timed stop rather
#: than short of it: about the simulated MKZ's (7 m/s²).
_STOP_BRAKE_MPS2 = 7.0
#: How far apart in time (s) a ``FOLLOW`` vehicle's plan samples its speed
#: profile's ramp, besides every metre.
_RAMP_PLAN_STEP_S = 0.1
#: Below this speed (m/s) a ``FOLLOW`` vehicle whose speed profile has
#: stopped is held on the brake where it is.
_RAMP_HOLD_MPS = 0.3
#: Below this speed (m/s) a ``FOLLOW`` vehicle braked at the end of its
#: path (*stop_at_end*) on full brake is at rest, and its run ends.  One
#: braked within an *end_deceleration* ``a`` is at rest below ``a * tick``.
_END_REST_MPS = 0.1
#: The least deceleration (m/s²) a full brake is counted on for at the end
#: of a path, with no *end_deceleration* (one with a bound is counted by
#: :meth:`TrajectoryRun._end_braking_budget`): braked longer than ``v0 / _END_BRAKE_MIN_MPS2 + 1 s`` (at least
#: _END_BRAKE_MIN_S) from the speed ``v0`` it arrived at, a vehicle that has
#: not come to rest (pushed, or speed noise above _END_REST_MPS) ends its run
#: all the same, left on the brake.
_END_BRAKE_MIN_MPS2 = 3.0
_END_BRAKE_MIN_S = 2.0
#: Over how much of its end (m) a path's last heading is taken, which a
#: vehicle braked past the end is steered along.
_END_HEADING_M = 1.0
#: Within this (m) of where its stopped speed profile stands, a ``FOLLOW``
#: vehicle is held on the brake.
_RAMP_STOP_BAND_M = 0.3
#: On a closed path, a point less than this far (m) behind the entity is one
#: it has passed (:meth:`TrajectoryRun._path_position`); one further behind
#: is ahead of it on its next lap.
_LAP_BEHIND_M = 2.0
#: How far past now (s) a plan stamp may lie: a segment that is never
#: finished (no speed to go at) is stamped this far off rather than at
#: infinity.
_PLAN_FAR_S = 3600.0


class TrajectoryRun(BaseAction):
    """Make an entity follow a trajectory (as OpenSCENARIO follows one).

    **Time reference.**  With a :class:`~autoware_carla_scenario.TrajectoryTiming`
    the entity is where the trajectory says at each moment: a vertex at time
    ``τ`` is reached at ``τ * scale + offset`` seconds after the scenario
    (``ReferenceContext.ABSOLUTE``) or the action (``RELATIVE``) started.  With
    ``None`` -- OpenSCENARIO's ``<None/>`` -- the vertex times are ignored and
    the entity goes along the path at the speed it had when the action
    started, so give it an initial speed or use a timing.

    **Following mode.**  ``POSITION`` places the entity on the trajectory every
    tick, with the velocity the trajectory implies: a kinematic replay that
    reproduces a recording exactly, whatever the vehicle could actually do.
    ``FOLLOW`` drives it there with the pure-pursuit and speed controller the
    driver interface uses (:class:`~autoware_carla_scenario.driver.control.TrajectoryFollower`,
    by default with its ``time_indexed`` longitudinal controller, which tracks
    the trajectory's clock), so the motion is the vehicle's own.  A pedestrian is walked towards the
    path in ``FOLLOW`` mode.

    **Who drives.**  For the length of the run the action is the entity's only
    driver: a vehicle is taken back from the traffic backend first (see
    :meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.release`), and
    an ego driven by an external stack (Autoware, a driver policy) is refused,
    because two authorities on one vehicle is not a scenario anyone wrote: it
    moves nothing, with one warning, and its run ends as an arrived one does
    (at once, or when its *until* holds).  An entity with no
    actor (yet) is waited for, the run begun on the first tick that finds
    one, and said once a run.
    When the run ends a vehicle is braked to a stop (unless *stop_at_end* is
    off) and a walker stood still, where the trajectory ended: a placed
    (``POSITION``) vehicle stands at the end, its velocity zeroed; a
    ``FOLLOW`` vehicle is braked on its own brakes, every tick until it is at
    rest, so it stops a little past the end (``v² / 2a``) and the run ends
    once it has -- at full brake, or no harder than *end_deceleration*
    (the scenario's bound for its kind of road user) where one is given.

    **Waypoint conditions.**  Each vertex is departed on its condition
    (:attr:`~autoware_carla_scenario.TrajectoryVertex.advance`): a time
    (``TrajectoryTimeCondition``) -- on the trajectory's clock, so only with a
    time reference, and ignored without one -- any other condition, or
    nothing (on arrival).  A trajectory whose vertices carry
    times alone, or nothing at all, moves exactly as described above.  Once a
    vertex carries another condition (:attr:`Trajectory.is_gated`), the
    segment from a vertex departed at scenario time ``T`` to the next one
    arrives at the next vertex's time if it has one not before ``T`` (the
    timed interpolation), and otherwise goes at the action's *speed* -- so
    after a late departure, a next vertex whose time is at or just after it
    is reached at once (a jump in ``POSITION``; ``FOLLOW`` cannot keep up and
    drives as fast as it can).  In ``POSITION`` mode a vertex's condition is
    checked from the tick the entity reaches it (``FOLLOW``: see below), then
    every tick while it waits there -- standing still, at zero velocity -- with
    the scenario's elapsed time, as a trigger is; once it holds it is passed
    for that run (and, on a closed path, that lap).  If it holds on arrival
    the entity does not stop.  A condition that never holds keeps the entity
    there until ``until=`` ends the run.

    In ``FOLLOW`` mode a vehicle cannot stop in a tick, so a vertex with a
    condition still to hold is a stop line: the controller's plan ends on it,
    braking at 2 m/s².  So the condition is checked *before* arrival, from
    as far off as stopping there takes, and one that holds then is passed --
    the vehicle goes through at speed even if it would no longer hold on
    arrival, and a ``PersistentCondition`` starts counting from there; one
    that does not is looked at every tick after.  The last vertex of an open
    path is the exception: it is checked only on arrival.  The
    vehicle has reached the vertex within :data:`ARRIVAL_TOLERANCE_M` of it
    along the path (a walker within 0.3 m), and waits there on the brake (a
    walker standing).  On a closed path ``FOLLOW`` finds where the entity is
    by projecting it near where it was, a search that wraps from the end of
    the path to its start, so its gates are re-armed on every lap, as
    ``POSITION``'s are.

    **End.**  The run is
    :attr:`~autoware_carla_scenario.action_state.ActionState.RUNNING` until the
    entity reaches the end of the trajectory: the last vertex's time with a
    timing, the end of the path without one (never, for a closed trajectory),
    within :data:`ARRIVAL_TOLERANCE_M` of it in ``FOLLOW`` mode -- and then,
    with *stop_at_end*, at rest on the brake.  A last vertex
    with another condition is waited at, and the run ends when it holds.

    Args:
        entity_name: ``role_name`` of the vehicle or pedestrian to move.
        trajectory: What to follow.
        time_reference: How the vertex times map onto the scenario clock;
            ``None`` ignores them.  A timing needs a timed trajectory.
        following_mode: ``POSITION`` (default) or ``FOLLOW``.
        initial_distance_offset: Start this many metres along the trajectory
            instead of at its first vertex.  With a timing, the clock starts at
            the time the trajectory reaches that point, when the first vertex
            is due: the entity waits at the point until then (out of the
            world, with *hidden_outside_trajectory*), and the rest of the
            trajectory is brought forward by the time the part skipped takes.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase.  Pre-tick (default), so the pose set is the one the
            world then advances from.
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.
        overrides: Take over a control domain of the entity another action
            holds (:attr:`~BaseAction.overrides`).
        until: Overrides what ends the run; defaults to reaching the end of
            the trajectory as above.  One that ends a run before the entity
            reaches the end stops the entity (``FOLLOW``: puts a vehicle on
            the brake) and gives a vehicle back to its traffic backend, as an
            override does; one that ends it after -- a ``FOLLOW`` vehicle
            still braking at the end included -- leaves the entity held at
            the end.
        control_config: Gains for ``FOLLOW`` mode; ``None`` uses the
            controller's defaults with the ``time_indexed`` longitudinal
            controller, which keeps the vehicle where the trajectory's clock
            has it (the ego's default, Autoware's ``pid``, follows a plan's
            speeds wherever the vehicle is on it).
        speed: The speed (m/s) the entity goes at where no vertex time paces
            it: without a time reference, and on a gated trajectory's segments
            that end at no time (or a time already past).  ``None`` (default)
            takes the speed the entity had when the run started.
        hidden_outside_trajectory: Keep the entity out of the world while the
            trajectory's clock is before its first vertex (or the point
            *initial_distance_offset* starts it from) or past its last:
            parked under the map with its physics off, so it neither shows nor
            collides.  What a recording needs for a road user that enters it
            late or leaves it early, since an entity cannot be spawned once a
            run has started.  Not part of OpenSCENARIO; needs ``POSITION`` mode
            and a time reference.  On a gated trajectory: until the first
            vertex is departed on its time, and after the run ends.
        stop_at_end: Brake a vehicle to a stop where the trajectory ends
            (default; in ``FOLLOW`` mode on its own brakes, past the end, the
            run ending once it is at rest; see *end_deceleration*).  ``False``
            leaves it moving as it arrived, for an
            action that hands it back to traffic at once (an adversarial
            manoeuvre, :meth:`~autoware_carla_scenario.traffic.driven.BackendDriven.resume_traffic`);
            a walker is stood still either way.
        end_deceleration: In ``FOLLOW`` mode, the hardest (m/s², > 0) a
            vehicle is braked at to its stop at the end (*stop_at_end*): the
            scenario's bound on how hard its kind of road user brakes
            (``<kind>_decel_max_mps2``, :mod:`~..authoring.road_user_bounds`),
            which a declarative scenario gives its road users' runs
            (:meth:`bound_end_deceleration`).  It is braked from the speed it
            arrived at, as on full brake, only no harder: it stops
            ``v² / 2a`` past the end at that *a*.  ``None`` (the default):
            on full brake, whatever its brakes give.
        stop_for_walkers: In ``FOLLOW`` mode, brake a vehicle for a walker
            in its way, as the TrafficManager would (default).  ``False``
            drives it on along the trajectory whatever is in its way: a
            test's driving robot, which a synchronisation check runs into
            its target on purpose.
        initial_speed: With *acceleration*, the speed (m/s) the run starts
            the ramp from; ``None`` (default) takes the speed the entity has
            when the run starts.
        acceleration: Ramp the pace from *initial_speed* to *speed* at this
            rate (m/s², > 0), up or down, rather than step to *speed* at
            once (``None``, the default: as before).  Only for a run the
            speed paces all the way: no time reference and no waypoint
            conditions.  See **Speed profile** below.

    **Speed profile.**  An untimed run (no time reference, no waypoint
    conditions) goes at one speed, *speed* or the entity's own; given an
    *acceleration* it ramps to it instead, from *initial_speed* (or the
    entity's own speed), at exactly that rate on the scenario clock
    (:class:`~._speed_profile.SpeedRamp`: ``s = v0 t ± ½ a t²``).  A
    :class:`~.follow_speed.FollowSpeedAction` retimes a run under way the same
    way, from the speed the profile has at that moment
    (:meth:`_retime_path`): a target of 0 stops the entity on its path and
    holds it there, still the run's (the run goes on until its *until*).
    ``POSITION`` places the entity on that profile exactly; ``FOLLOW`` hands
    the controller a plan stamped with it, measured from where the vehicle
    was as the profile began (its ``time_indexed`` controller tracks the
    plan's speed, with the profile's acceleration fed forward and a lag
    behind it closed by its position term), so the vehicle's own powertrain
    and brakes follow it a tick or two behind, and a vehicle that has come
    to rest on a stopping profile is held on the brake; a walker is walked
    at the profile's speed.

    Raises:
        ValueError: If a timing is given for an untimed trajectory, the
            initial distance offset is negative, not finite or a boolean, the
            speed or the initial speed is negative, not finite or a boolean,
            the acceleration is not positive, not finite or a boolean, an
            acceleration is given with a time reference or waypoint
            conditions, an initial speed without an acceleration,
            or *hidden_outside_trajectory* is asked for without ``POSITION``
            mode and a time reference.
    """

    #: The command is a pose (or a control) for this tick only: the action
    #: moves the entity by being executed again on every tick of the run.
    REISSUES_BY_DEFAULT = True

    _entity_name: Union[EntityRole, str]
    _trajectory: Trajectory
    _time_reference: Optional[TrajectoryTiming]
    _following_mode: TrajectoryFollowingMode
    _initial_distance_offset: float
    _given_offset: float
    _control_config: Optional[ControlConfig]
    _hidden_outside: bool
    _stop_at_end: bool
    _stop_for_walkers: bool
    _given_speed: Optional[float]
    _given_initial: Optional[float]
    _acceleration: Optional[float]
    _ramp: Optional[SpeedRamp]
    _stepped: tuple[float, float, float]
    _ramp_origin: Optional[float]
    _gated: bool
    _timeline: Optional[DepartureTimeline]
    _waiting: bool
    _held_at: Optional[int]
    # The timed stops of the resolved path (_timed_stops), worked out once
    # for the path they are of; and the vertex time a FOLLOW vehicle standing
    # at one is held until (_held_at_stop).
    _timed_stop_list: list[tuple[float, float, float]]
    _timed_stops_of: Optional[ResolvedTrajectory]
    _timed_stop_until: Optional[float]
    _progress: float
    _last_here: float
    _resolved: Optional[ResolvedTrajectory]
    _elapsed: float
    _finished: bool
    # A FOLLOW vehicle at the end of its path, braked until at rest: until
    # when at most, and with what steer.
    _braking_to_end: bool
    _brake_until: float
    _end_steer: float
    # The hardest it is braked at there (end_deceleration), the pedals it is
    # on, (throttle, brake) (full brake, or what holds it to that bound), and
    # the bounded braking's
    # correction to the powertrain's brake: the speed, the brake applied and
    # the powertrain's brake of its last tick, and the factor the brake is
    # scaled by.
    _end_deceleration: Optional[float]
    _end_pedals: tuple[float, float]
    _end_last: Optional[tuple[float, float, float]]
    _end_gain: float
    _warned_missing: bool
    _warned_no_actor: bool
    _refused: bool
    _ends_on_arrival: bool
    _start_time: float
    _clock_shift: float
    _clock_start: float
    _distance: float
    _speed: float
    _follower: Optional[TrajectoryFollower]
    _rig_offset: float
    # The rear axle's track along the resolved path, once worked out (_rig_pose).
    _rear_track: Optional[_SmoothPath]
    _released: bool
    _hidden: bool
    _begun: bool

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        trajectory: Trajectory,
        time_reference: Optional[TrajectoryTiming] = None,
        following_mode: TrajectoryFollowingMode = TrajectoryFollowingMode.POSITION,
        initial_distance_offset: float = 0.0,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        label: str = "trajectory_run",
        once: bool = True,
        overrides: bool = False,
        until: Optional[BaseCondition] = None,
        control_config: Optional["ControlConfig"] = None,
        hidden_outside_trajectory: bool = False,
        speed: Optional[float] = None,
        stop_at_end: bool = True,
        initial_speed: Optional[float] = None,
        acceleration: Optional[float] = None,
        stop_for_walkers: bool = True,
        end_deceleration: Optional[float] = None,
    ) -> None:
        # "false" would read as true (#3468).
        hidden_outside_trajectory = bool_setting(
            "hidden_outside_trajectory", hidden_outside_trajectory
        )
        if hidden_outside_trajectory and (
            time_reference is None
            or following_mode is not TrajectoryFollowingMode.POSITION
        ):
            raise ValueError(
                "hidden_outside_trajectory needs POSITION mode and a time "
                "reference: only a timed replay knows when the entity is absent"
            )
        if time_reference is not None and not trajectory.has_times:
            raise ValueError(
                f"trajectory {trajectory.name!r} has no vertex times, so a "
                "time reference has nothing to apply to; pass time_reference=None"
            )
        # NaN passes `< 0.0`.  A boolean is refused too: True would be read
        # as 1 m or 1 m/s (#2532).
        if (
            isinstance(initial_distance_offset, bool)
            or not is_finite(initial_distance_offset)
            or initial_distance_offset < 0.0
        ):
            raise ValueError(
                "initial_distance_offset must be finite and not negative, "
                f"not {shown(initial_distance_offset)}"
            )
        # An infinite speed makes the run's distance infinite after one tick
        # (#1333); ``None`` is how the entity keeps its own speed.
        if speed is not None:
            given_speed: float = speed
            if (
                isinstance(given_speed, bool)
                or not is_finite(given_speed)
                or given_speed < 0.0
            ):
                raise ValueError(
                    f"speed must be finite and not negative, not {shown(given_speed)}"
                )
        _check_profile(
            initial_speed,
            acceleration,
            time_reference is not None,
            trajectory.is_gated,
            trajectory.name,
        )
        ending: Optional[BaseCondition] = until
        if ending is None:
            end: BaseCondition = _TrajectoryEnd(self, label)
            ending = end
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            overrides=overrides,
            until=ending,
        )
        self._entity_name = entity_name
        self._trajectory = trajectory
        # Whether the run ends on the entity reaching the end, which the
        # action knows itself, rather than on an *until* given to it.
        self._ends_on_arrival = until is None
        self._time_reference = time_reference
        self._following_mode = following_mode
        self._initial_distance_offset = float(initial_distance_offset)
        # As given: a run may move the offset to where its entity stands.
        self._given_offset = self._initial_distance_offset
        self._control_config = control_config
        self._hidden_outside = hidden_outside_trajectory
        self._stop_at_end = bool_setting("stop_at_end", stop_at_end)
        self._stop_for_walkers = bool_setting("stop_for_walkers", stop_for_walkers)
        self._end_deceleration = None
        self.bound_end_deceleration(end_deceleration)
        self._given_speed = None if speed is None else float(speed)
        self._given_initial = None if initial_speed is None else float(initial_speed)
        self._acceleration = None if acceleration is None else float(acceleration)
        self._ramp = None
        # The last untimed POSITION step: (from, seconds, metres).
        self._stepped = (-1.0, 0.0, 0.0)
        # Where along the path a FOLLOW vehicle's profile started.
        self._ramp_origin = None
        # Departure conditions other than times: the timeline engine.
        self._gated = trajectory.is_gated
        self._timeline = None
        self._waiting = False
        self._held_at = None
        self._timed_stop_list = []
        self._timed_stops_of = None
        self._timed_stop_until = None
        self._progress = 0.0
        self._last_here = 0.0

        self._resolved = None
        self._elapsed = 0.0
        # Per run.
        self._finished = False
        self._braking_to_end = False
        self._brake_until = 0.0
        self._end_steer = 0.0
        self._end_pedals = (0.0, 1.0)
        self._end_last = None
        self._end_gain = 1.0
        self._warned_missing = False
        self._warned_no_actor = False
        self._refused = False
        self._start_time = 0.0
        self._clock_shift = 0.0
        self._clock_start = 0.0
        self._distance = 0.0
        self._speed = 0.0
        self._follower = None
        self._rig_offset = 0.0
        self._rear_track = None
        self._released = False
        self._hidden = False
        self._begun = False

    def reset(self) -> None:
        """Forget the earlier runs (:meth:`BaseAction.reset`): the trajectory
        is placed, and the entity -- the run's own, spawned anew -- taken
        from its driver, afresh."""
        super().reset()
        release_route(str(self._entity_name), self)
        self._initial_distance_offset = self._given_offset
        self._timeline = None
        self._waiting = False
        self._held_at = None
        self._timed_stop_until = None
        self._progress = 0.0
        self._last_here = 0.0
        self._resolved = None
        self._elapsed = 0.0
        self._finished = False
        self._braking_to_end = False
        self._brake_until = 0.0
        self._end_steer = 0.0
        self._end_pedals = (0.0, 1.0)
        self._end_last = None
        self._end_gain = 1.0
        self._warned_missing = False
        self._warned_no_actor = False
        self._refused = False
        self._start_time = 0.0
        self._clock_shift = 0.0
        self._clock_start = 0.0
        self._distance = 0.0
        self._speed = 0.0
        self._ramp = None
        self._stepped = (-1.0, 0.0, 0.0)
        self._ramp_origin = None
        self._follower = None
        self._released = False
        self._hidden = False
        self._begun = False
        # A gate latched, or a hold timed, in an earlier run is not this one's.
        self._reset_gates()

    def _gates(self) -> list[BaseCondition]:
        """The vertices' departure conditions other than times
        (:attr:`~autoware_carla_scenario.TrajectoryVertex.gate`), which the
        action asks every tick as it asks its *until*."""
        gates: list[BaseCondition] = []
        for vertex in self._trajectory.vertices:
            gate = vertex.gate
            if gate is not None:
                found: BaseCondition = gate
                gates.append(found)
        return gates

    def _reset_gates(self) -> None:
        """Reset the vertices' departure conditions, as the *until* is reset:
        before a scenario run (:meth:`reset`) and as a repeating action's next
        run begins."""
        for gate in self._gates():
            gate.reset()

    # ------------------------------------------------------------------
    # Public state
    # ------------------------------------------------------------------

    @property
    def trajectory(self) -> Trajectory:
        """The trajectory followed."""
        return self._trajectory

    @property
    def end_deceleration(self) -> Optional[float]:
        """The hardest (m/s²) a ``FOLLOW`` vehicle is braked at to its stop
        at the end; ``None`` for full brake (*end_deceleration*)."""
        return self._end_deceleration

    def bound_end_deceleration(self, deceleration: Optional[float]) -> None:
        """Brake a ``FOLLOW`` vehicle no harder than *deceleration* (m/s²,
        > 0) to its stop at the end of the path (*end_deceleration*);
        ``None`` for full brake.

        Raises:
            ValueError: *deceleration* is no finite positive number.
        """
        if deceleration is None:
            self._end_deceleration = None
            return
        if (
            isinstance(deceleration, bool)
            or not isinstance(deceleration, (int, float))
            or not is_finite(deceleration)
            or deceleration <= 0.0
        ):
            raise ValueError(
                "end_deceleration must be finite and positive, "
                f"not {shown(deceleration)}"
            )
        self._end_deceleration = float(deceleration)

    @property
    def needs_tick_loop(self) -> bool:
        """Always: the entity is moved (or held, or hidden) a tick at a time
        until the trajectory, or *until*, ends the run."""
        return True

    @property
    def finished(self) -> bool:
        """Whether the current run has reached the end of the trajectory."""
        return self._finished

    @property
    def held_vertex(self) -> Optional[int]:
        """The vertex (0-based) the entity waits at for its ``advance`` condition.

        ``None`` while it moves, waits on a time, and before and after a run
        -- however the run ended, an ``until=`` condition included.
        """
        if self._finished or self.state is not ActionState.RUNNING:
            return None
        return self._held_at

    @property
    def _yields_control(self) -> bool:
        """While a ``FOLLOW`` vehicle is braked to rest at the end of its
        path: it has arrived, so an action written to command it after the
        run does not have to override it (:meth:`BaseAction._yields_control`)."""
        return self._braking_to_end

    # ------------------------------------------------------------------
    # BaseAction interface
    # ------------------------------------------------------------------

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Remember the scenario time, which :meth:`execute` is not given;
        a run its ``until`` condition ends before the trajectory's end gives
        its entity back, as an overridden one does (:meth:`_stopped`)."""
        self._elapsed = elapsed
        super().tick(world, elapsed)
        if self.state is ActionState.END_TRANSITION and not self._finished:
            if self._braking_to_end:
                # Arrived, and braking to rest at the end: held there, as an
                # entity that reached the end is (stop_at_end), on the brake.
                self._braking_to_end = False
                self._finished = True
                return
            # OpenSCENARIO's stop transition, not arrival.
            self._stopped(world)

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        """The entity's movement: it is driven, or placed, along the trajectory."""
        return movement_of(str(self._entity_name))

    def execute(self, world: "carla.World") -> None:
        """Move the entity one tick along the trajectory."""
        fired = self.state is ActionState.STANDBY
        if fired:
            # The trigger's call: a new run begins, on the first call that
            # finds the entity (and, for a relative trajectory, its references).
            self._begun = False
            # Not until it has run: a run waiting for its entity or its
            # references must not end on the last run's arrival.
            self._finished = False
            self._braking_to_end = False
            self._warned_missing = False
            self._warned_no_actor = False
            self._refused = False
            if self._done:
                # A repeating action's next run: its gates start afresh, as
                # its *until* does (BaseAction.tick); the first run's were
                # reset with the action (reset).
                self._reset_gates()
            if self._trajectory.is_relative:
                # Placed against where the reference entities are now, at
                # every start of a run rather than once for all of them.
                self._resolved = None
        self._drive_target(world)
        if fired and self._finished and self._ends_on_arrival:
            # Over on the trigger's call (an untimed route handed to the
            # entity's driver, a refused run, a timed one already past its
            # end): taken as a run that goes on, it holds control for this
            # tick alone, as an action over the moment it is commanded does.
            self._hold_for_the_trigger_tick()

    def _drive_target(self, world: "carla.World") -> None:
        """Move what this action drives one tick: the entity its role names."""
        # The entity of any kind the role names: a vehicle first, then a
        # pedestrian, as find_entity_by_role_name finds it.  Looked up by
        # kind, so the static check knows its type (docs/typecheck.md).
        vehicle = find_vehicle_entity(self._entity_name)
        if vehicle is not None:
            driven: BackendDriven = vehicle
            self._move(world, driven)
            return
        pedestrian = find_pedestrian_entity(self._entity_name)
        if pedestrian is None:
            self._entity_absent()
            return
        walking: PedestrianEntity = pedestrian
        self._move(world, walking)

    def _entity_absent(self) -> None:
        """The entity is not (or no longer) in the world -- despawned, or
        never spawned: said once (:meth:`BaseAction._report_missing`), and a
        run it was on ends."""
        if self._report_missing():
            logger.warning(
                "%s: entity '%s' not found; nothing to move",
                self.label,
                str(self._entity_name),
            )
        if self._begun:
            self._finished = True

    def _move(
        self, world: "carla.World", entity: Union[BackendDriven, PedestrianEntity]
    ) -> None:
        """Move the *entity* :meth:`execute` found one tick along the trajectory."""
        # BackendDriven, the mixin, declares no actor (the entities it is
        # mixed into do), hence getattr.
        maybe_actor: Optional[carla.Actor] = cast(
            "Optional[carla.Actor]", getattr(entity, "actor", None)
        )
        if maybe_actor is None:
            # Waited for -- an entity a backend keeps out of the world (a
            # mesoscopic one, far off) may get an actor later -- and said once
            # a run, not every tick.
            if not self._warned_no_actor:
                self._warned_no_actor = True
                logger.warning(
                    "%s: '%s' has no actor; waiting for it",
                    self.label,
                    str(self._entity_name),
                )
            return
        actor: carla.Actor = maybe_actor
        if not self._begun and actor_destroyed(actor):
            # Its actor was destroyed before the run began (a traffic backend
            # removed it): nothing to move, so the run ends, rather than read
            # the destroyed actor (#4498).
            if self._report_missing():
                logger.warning(
                    "%s: entity '%s' is gone; nothing to move",
                    self.label,
                    str(self._entity_name),
                )
            self._finished = True
            return
        if hasattr(entity, "use_autopilot") and entity.use_autopilot is False:
            # Refused, once: the run ends, and moves nothing.
            if not self._refused:
                self._refused = True
                logger.warning(
                    "%s: '%s' is driven by an external stack and "
                    "cannot also follow a trajectory; the run ends",
                    self.label,
                    str(self._entity_name),
                )
            self._finished = True
            return
        if self._resolved is None:
            self._resolved = self._resolve(world, actor)
            if self._resolved is None:
                return
        if not self._begun:
            # The trigger's call begins a run -- or, when the entity was not
            # there to begin it with, the first call that finds it.
            self._begin(world, actor)
            self._take_over(world, entity)
        self._advance(world, actor)

    def _take_over(
        self, world: "carla.World", entity: Union[BackendDriven, PedestrianEntity]
    ) -> None:
        """Take *entity* from its traffic backend, once for the action."""
        if self._released:
            return
        # A vehicle has the method, a pedestrian does not; an entity may
        # also have it as None, which releases nothing.
        release = getattr(entity, "release_from_traffic", None)
        if release is not None:
            release(world)
        self._released = True

    def _stopped(self, world: "carla.World") -> None:
        """Overridden mid-run (:meth:`BaseAction._stopped`), or ended before
        the trajectory's end by ``until``: the entity the run
        took from its driver is stopped -- a vehicle put on the brake, a
        walker stood still -- and a vehicle handed back to its traffic backend
        (:meth:`~autoware_carla_scenario.traffic.driven.BackendDriven.resume_traffic`),
        rather than left on the follower's last pedals and steer, out of
        reach of the backend's speed commands.

        A placed (``POSITION``) vehicle has its velocity zeroed too, so the
        action taking over commands it from a standstill.  A ``FOLLOW``
        vehicle keeps its speed (#4326): it is handed back on this tick with
        the brake applied, at the speed it has, and what it does from there
        is for the backend and the action taking over to say -- a
        TrafficManager drives it at its own target speed, or the one it is
        given -- while a backend that drives it not at all leaves it on the
        brake, which the simulator keeps.  It is not braked to rest first:
        the run's control is over (an override has taken it), and holding
        the vehicle longer would keep it from what took it over.

        A ``FOLLOW`` vehicle already braking to rest at the end of its path
        (:meth:`_brake_to_rest`) has arrived: taken over then, its run ends
        as an arrived one does (:meth:`_stop_overridden`), the vehicle left
        on the brake and not handed back.

        An actor hidden by ``hidden_outside_trajectory`` is left where it is
        parked, below the ground: showing it would need a pose outside the
        trajectory's times.
        """
        if self._braking_to_end:
            # Arrived, and braking to rest at the end, when its entity was
            # despawned (a takeover goes through _stop_overridden): nothing
            # to hand back.
            self._end_braking()
            return
        if not self._released or self._hidden:
            return
        # Given back: a later run of the action takes it over afresh.
        self._released = False
        self._follower = None
        name = str(self._entity_name)
        actor = _entity_actor(name)
        if actor is not None:
            moving: "carla.Actor" = actor
            try:
                _stop(moving, _is_walker(moving), self._places_its_entity())
            except RuntimeError:
                pass  # the actor is gone from the world
        vehicle = find_vehicle_entity(name)
        if vehicle is None:
            # A walker: stood still.  A traffic backend has no call that takes
            # back a pedestrian it released (release_pedestrian).
            return
        driven: BackendDriven = vehicle
        try:
            driven.resume_traffic(world)
        except RuntimeError:
            return  # the actor is gone from the world
        logger.info("%s: '%s' stopped and handed back to traffic", self.label, name)

    def _stop_overridden(
        self, world: "carla.World", by: str, *, despawned: str = ""
    ) -> None:
        """Stop the run, overridden by the action *by*
        (:meth:`BaseAction._stop_overridden`) -- unless a ``FOLLOW`` vehicle
        is braking to rest at the end of its path (:meth:`_brake_to_rest`).

        That run has arrived, and yields the vehicle (:attr:`_yields_control`):
        taken over, it ends as an arrived run does, through
        ``endTransition`` -- to ``completeState`` on its next tick, or back
        to ``standbyState`` for a repeating one -- rather than straight to
        ``completeState``.  The vehicle is left on the brake for the action
        taking over to command on this tick, and not handed back to traffic.
        Its domains were released as it was taken over.  An entity despawned
        stops it as any run is stopped.
        """
        if not self._braking_to_end or despawned:
            super()._stop_overridden(world, by, despawned=despawned)
            return
        logger.info(
            "%s: '%s' taken over by %s as it braked to rest at the end of %r",
            self.label,
            str(self._entity_name),
            by,
            self._trajectory.name,
        )
        self._end_braking()
        self._lifecycle = ActionState.END_TRANSITION

    def _end_braking(self) -> None:
        """End a run braking its vehicle to rest at the end of its path, the
        vehicle left on the brake."""
        self._braking_to_end = False
        self._finished = True
        braked = _entity_actor(str(self._entity_name))
        if braked is None:
            return
        vehicle_actor: "carla.Actor" = braked
        try:
            _brake(vehicle_actor, self._end_steer, *self._end_pedals)
        except RuntimeError:
            pass  # the actor is gone from the world

    def close(self) -> None:
        """Close the conditions and give back the domains, as
        :meth:`BaseAction.close` does.

        The vertices' departure conditions are closed too, as the *until* is:
        one that holds a resource (a sensor) gives it back."""
        super().close()
        for gate in self._gates():
            gate.close()
        release_route(str(self._entity_name), self)

    def _advance(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Move *actor* one tick along the trajectory of the run begun."""
        if self._finished:
            return

        walker = _is_walker(actor)
        if self._following_mode is TrajectoryFollowingMode.POSITION:
            sample = self._position_sample(world)
            if self._hidden_outside and self._absent():
                self._hide(world, actor, sample)
                return
            self._show(actor)
            put_z = _place(actor, sample, walker)
            # Teleported: a place written against it on this frame reads it
            # here, not where the world still shows it (or a SpawnAction put
            # it earlier on the frame).  FOLLOW mode moves it by control, so
            # it stays where it was this frame and nothing changes.
            from .spawn import note_brought_in  # noqa: PLC0415

            note_brought_in(
                world,
                str(self._entity_name),
                CarlaWorldPose(sample.x, sample.y, put_z, yaw=sample.yaw),
            )
        elif walker:
            self._walk(world, actor)
        else:
            self._drive(world, actor)
        if self._finished:
            if not self._hidden and (self._stop_at_end or walker):
                _stop(
                    actor,
                    walker,
                    self._places_its_entity(),
                    self._end_steer,
                    *self._end_pedals,
                )
            logger.info(
                "%s: '%s' reached the end of %r",
                self.label,
                str(self._entity_name),
                self._trajectory.name,
            )

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def _resolve(
        self, world: "carla.World", actor: Optional["carla.Actor"] = None
    ) -> Optional[ResolvedTrajectory]:
        """The trajectory in CARLA world coordinates, or ``None`` to retry.

        A :class:`~autoware_carla_scenario.trajectory.RelativeLanePose` is
        placed against where its reference entity is now; one not (yet) in the
        world puts the start off to a later tick.  A route vertex written by
        its ``gap`` to another's box is settled for *actor*'s own box, the
        entity that follows it (:func:`_gaps_settled`), so a path that starts
        where a Spawn card with the same pose put it starts there.
        """
        try:
            trajectory = self._trajectory
            if actor is not None:
                trajectory = _gaps_settled(
                    trajectory, actor, world, self._reference_pose
                )
            speed: Optional[float] = None
            if any(shifts_lanes(vertex.position) for vertex in trajectory.vertices):
                speed = self._shift_speed(actor)
            return _resolve_in_world(trajectory, world, self._reference_pose, speed)
        except _ReferenceMissing as missing:
            # Once a run: the action waits for it every tick, indefinitely.
            if not self._warned_missing:
                self._warned_missing = True
                logger.warning(
                    "%s: %r is placed relative to '%s', "
                    "which is not in the world yet; waiting for it",
                    self.label,
                    self._trajectory.name,
                    missing.name,
                )
            return None

    def _shift_speed(self, actor: Optional["carla.Actor"]) -> float:
        """The speed (m/s) a lane shift of the trajectory is drawn for
        (:mod:`~autoware_carla_scenario.trajectory.lane_shift`): the speed
        the run goes at -- *speed* as given; with an *acceleration*, the
        larger of the speed its ramp starts from and the one it ramps to;
        the entity's own where neither is given, as the run starts.

        Raises:
            _ReferenceMissing: When the entity's own speed is needed and it
                is not in the world yet.
        """
        own = 0.0
        needs_own = self._given_speed is None or (
            self._acceleration is not None and self._given_initial is None
        )
        if needs_own:
            name = str(self._entity_name)
            found = actor if actor is not None else _entity_actor(name)
            if found is None:
                raise _ReferenceMissing(name)
            moving: carla.Actor = found
            velocity = moving.get_velocity()
            own = math.hypot(velocity.x, velocity.y)
        speed = own if self._given_speed is None else self._given_speed
        if self._acceleration is not None:
            initial = own if self._given_initial is None else self._given_initial
            speed = max(speed, initial)
        return speed

    def _reference_pose(
        self, entity_ref: Optional[Union[EntityRole, str]]
    ) -> CarlaWorldPose:
        """Where a relative vertex's reference entity is now."""
        # The lookup takes the role as a string, as str(role) is what it keys
        # on anyway.
        name = str(self._entity_name) if entity_ref is None else str(entity_ref)
        actor = _entity_actor(name)
        if actor is None:
            raise _ReferenceMissing(name)
        found: carla.Actor = actor
        return CarlaWorldPose.from_carla_transform(found.get_transform())

    def _begin(self, world: "carla.World", actor: "carla.Actor") -> None:
        """Start a run: set the clock or the distance, and the follower."""
        assert self._resolved is not None
        self._begun = True
        self._finished = False
        # Its route from now on: what a lane-frame condition measured from
        # it measures along (coordinate.assigned_route).
        _assign(self, actor, self._resolved)
        self._braking_to_end = False
        self._end_steer = 0.0
        self._start_time = self._elapsed
        self._distance = self._initial_distance_offset
        self._clock_shift = 0.0
        self._clock_start = self._resolved.start_time
        if (
            self._time_reference is not None
            and self._initial_distance_offset > 0.0
            and not self._gated
        ):
            # Start that far along: the trajectory's clock begins where it is
            # there, not at its first vertex.  It begins when the first vertex
            # was due -- the rest of the trajectory brought forward by the time
            # the skipped part takes -- and until then the entity waits at the
            # point it starts from, as on a gated trajectory's timeline
            # (_begin_timeline).  Shifting the clock rather than waiting for
            # the time the point was due keeps the first vertex's time as when
            # the entity appears (hidden_outside_trajectory), and is the same
            # in both domains: an ABSOLUTE timing's vertex times are moved as a
            # RELATIVE one's are, which a first vertex at 0 always did.
            self._clock_start = self._resolved.time_at_distance(
                self._initial_distance_offset
            )
            self._clock_shift = self._clock_start - self._resolved.start_time
        velocity = actor.get_velocity()
        own = math.hypot(velocity.x, velocity.y)
        self._speed = own if self._given_speed is None else self._given_speed
        self._ramp = None
        self._ramp_origin = None
        if self._acceleration is not None:
            # The pace ramps from the initial speed (the entity's own unless
            # given) to the cruise speed, on the scenario clock from now.
            rate: float = self._acceleration
            initial = own if self._given_initial is None else self._given_initial
            self._ramp = SpeedRamp(self._elapsed, initial, self._speed, rate)
        if self._time_reference is None and self._speed < _STANDSTILL_MPS:
            logger.warning(
                "%s: '%s' is standing still and %r has no "
                "time reference, so it will not move along it",
                self.label,
                self._entity_name,
                self._trajectory.name,
            )
        elif self._gated and self._speed < _STANDSTILL_MPS:
            logger.warning(
                "%s: '%s' is standing still and has no "
                "speed, so it will not move along a segment of %r that no "
                "vertex time paces",
                self.label,
                self._entity_name,
                self._trajectory.name,
            )
        self._held_at = None
        self._timed_stop_until = None
        self._waiting = False
        # Where a speed profile's laps are counted from (_track).
        self._progress = self._distance
        self._last_here = self._distance
        if self._gated:
            self._begin_timeline()
        if self._following_mode is TrajectoryFollowingMode.FOLLOW and not _is_walker(
            actor
        ):
            from ..driver.control import (  # noqa: PLC0415
                ControlConfig,
                TrajectoryFollower,
            )
            from ..utils.powertrain import ChaosPowertrain  # noqa: PLC0415

            from ..driver.observation import (  # noqa: PLC0415
                rear_axle_offset,
                wheelbase,
            )

            # Pure pursuit steers from the rear axle, with the vehicle's own
            # wheelbase, and the speed is tracked at its origin: from the
            # origin, with a wheelbase not its own, a car cut a junction's
            # 8 m corners by half a metre.
            self._rig_offset = rear_axle_offset(actor)
            config = self._control_config
            if config is None:
                # A timed trajectory is a clock to keep, not a plan's speeds.
                # Its crawling pull-aways need the MKZ's 0.25 throttle floor.
                # A path to keep to, not a plan to smooth: pursued at least
                # FOLLOW_MIN_LOOKAHEAD_M ahead, not the driver's 4 m.
                base = wheelbase(actor)
                if base is None:
                    config = ControlConfig(
                        longitudinal_controller="time_indexed",
                        throttle_deadband=0.25,
                        min_lookahead_m=FOLLOW_MIN_LOOKAHEAD_M,
                    )
                else:
                    config = ControlConfig(
                        longitudinal_controller="time_indexed",
                        throttle_deadband=0.25,
                        wheelbase_m=base,
                        min_lookahead_m=FOLLOW_MIN_LOOKAHEAD_M,
                    )
            elif config.longitudinal_controller != "time_indexed":
                logger.warning(
                    "%s: '%s' follows %r with the %s longitudinal "
                    "controller, which follows the plan's speeds, not the "
                    "trajectory's clock; longitudinal_controller='time_indexed' "
                    "keeps its timing",
                    self.label,
                    self._entity_name,
                    self._trajectory.name,
                    config.longitudinal_controller,
                )
            self._follower = TrajectoryFollower(
                config,
                ChaosPowertrain.from_physics_control(
                    as_vehicle(actor).get_physics_control()
                ),
            )
            self._rear_track = None

    def _absent(self) -> bool:
        """Whether the trajectory's clock is outside its vertices' times."""
        assert self._resolved is not None
        # The scenario clock is a running sum of the tick, so a time that is
        # a whole number of ticks can come out a hair short of it; without
        # the tolerance the entity would appear (and go) one tick late.
        if self._timeline is not None:
            # Before the first departure (on its time), and once ended.
            return self._finished or self._elapsed < self._timeline.times[0] - 1e-9
        return self._before_start() or (
            self._trajectory_time() >= self._resolved.end_time - 1e-9
        )

    def _before_start(self) -> bool:
        """Whether a timed run's clock has not reached the time it starts
        at: the first vertex's, or the point *initial_distance_offset* starts
        it from."""
        return self._trajectory_time() < self._clock_start - 1e-9

    def _hide(
        self, world: "carla.World", actor: "carla.Actor", sample: TrajectorySample
    ) -> None:
        """Park *actor* under where *sample* is, out of the simulation."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        from .spawn import forget_brought_in  # noqa: PLC0415

        if not self._hidden:
            actor.set_simulate_physics(False)
            self._hidden = True
        actor.set_transform(
            carla.Transform(
                carla.Location(x=sample.x, y=sample.y, z=sample.z - HIDDEN_DEPTH_M),
                carla.Rotation(yaw=sample.yaw),
            )
        )
        # Brought in on this frame, it is not where a SpawnAction put it.
        forget_brought_in(world, str(self._entity_name))

    def _show(self, actor: "carla.Actor") -> None:
        """Bring a hidden *actor* back into the simulation."""
        if self._hidden:
            actor.set_simulate_physics(True)
            self._hidden = False

    def _trajectory_time(self) -> float:
        """The vertex time the trajectory is at, now."""
        assert self._time_reference is not None and self._resolved is not None
        return (
            self._time_reference.trajectory_time(self._elapsed, self._start_time)
            + self._clock_shift
        )

    def _position_sample(self, world: "carla.World") -> TrajectorySample:
        """Where ``POSITION`` mode puts the entity this tick."""
        resolved = self._resolved
        assert resolved is not None
        if self._timeline is not None:
            return self._timeline_sample(world)
        if self._time_reference is not None:
            now = self._trajectory_time()
            # Within the tolerance of _absent: it ends on the tick it goes.
            if now >= resolved.end_time - 1e-9:
                self._finished = True
                if not self._stop_at_end:
                    # At the end, but with the last segment's velocity rather
                    # than at rest: handed back to traffic still moving.
                    now = resolved.end_time - _END_EPSILON_S
            if self._initial_distance_offset > 0.0 and self._before_start():
                # Waiting at the point it starts from (_begin), at rest; the
                # clock before it reads the part skipped.
                start = resolved.at_time(self._clock_start)
                return TrajectorySample(start.x, start.y, start.z, start.yaw)
            sample = resolved.at_time(now)
            # The sample moves in vertex time; the world, in scenario time,
            # which runs `scale` times slower.
            scale = self._time_reference.scale
            return TrajectorySample(
                sample.x,
                sample.y,
                sample.z,
                sample.yaw,
                vx=sample.vx / scale,
                vy=sample.vy / scale,
                yaw_rate=sample.yaw_rate / scale,
            )
        sample = resolved.at_distance(self._distance, self._pace())
        # _distance is a running sum of speed * dt, so a path a whole number
        # of steps long can fall a hair short of its length on the step that
        # reaches it: the same tolerance as the timed branch above.
        if not resolved.closed and self._distance >= resolved.length - 1e-9:
            self._finished = True
        ramp = self._ramp
        dt = tick_seconds(world)
        step = self._speed * dt
        if ramp is not None:
            # The profile's own distance over the tick, exactly: a ramp's
            # speed changes within it.
            profile: SpeedRamp = ramp
            step = profile.distance_between(self._elapsed, self._elapsed + dt)
        self._distance += step
        self._stepped = (self._elapsed, dt, step)
        return sample

    def _drive(self, world: "carla.World", actor: "carla.Actor") -> None:
        """One tick of ``FOLLOW`` mode for a vehicle."""
        from ..driver.observation import to_local_pose  # noqa: PLC0415

        resolved = self._resolved
        assert resolved is not None and self._follower is not None
        transform = actor.get_transform()
        here = resolved.project(
            transform.location.x, transform.location.y, near=self._distance
        )
        self._distance = here
        if self._braking_to_end:
            self._brake_to_rest(world, actor)
            return
        stop: Optional[float] = None
        # Read once a tick, where it is first needed.
        velocity: Optional["carla.Vector3D"] = None
        if self._timeline is not None:
            velocity = actor.get_velocity()
            stop = self._follow_gates(
                world, here, ARRIVAL_TOLERANCE_M, math.hypot(velocity.x, velocity.y)
            )
            if self._held_at is not None:
                # Waiting at the vertex: on the brake, and the controller's
                # memory of the run up to it cleared, so it pulls away cleanly.
                import typesafe_carla.carla as carla  # noqa: PLC0415

                self._follower.reset()
                as_vehicle(actor).apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0)
                )
                return
            if self._finished:
                # Its last vertex departed: the end of the path.
                if self._stop_at_end:
                    self._finished = False
                    self._brake_to_rest(world, actor)
                return
        if not resolved.closed and here >= resolved.length - ARRIVAL_TOLERANCE_M:
            if self._held_at_end():
                import typesafe_carla.carla as carla  # noqa: PLC0415

                self._follower.reset()
                as_vehicle(actor).apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0)
                )
                return
            if self._stop_at_end:
                self._brake_to_rest(world, actor)
            else:
                self._finished = True
            return
        if (
            self._timeline is None
            and self._time_reference is not None
            and self._timed_stops()
        ):
            velocity = actor.get_velocity()
            if self._held_at_stop(here, math.hypot(velocity.x, velocity.y)):
                # At a stop of its timed path, the clock between its arrival
                # and its departure: on the brake, as at the end, the
                # controller's memory cleared so it pulls away cleanly.
                import typesafe_carla.carla as carla  # noqa: PLC0415

                self._follower.reset()
                as_vehicle(actor).apply_control(
                    carla.VehicleControl(throttle=0.0, brake=1.0)
                )
                return
        ramp = self._ramp
        # Tracked on every tick, ramp or not: a closed path's laps are
        # counted from where the vehicle is, so a later retime (a
        # FollowSpeedAction, an ArriveTogetherAction) unwraps its first
        # distance from the vehicle's last one, not from the run's start.
        tracked = self._track(here)
        along = here
        if ramp is not None:
            # Unwrapped across the laps of a closed path, as the profile's
            # distance is.
            along = tracked
            if self._ramp_origin is None:
                # The profile starts where the vehicle is when it is first
                # driven on it (the run's start, or a retime's).
                started: SpeedRamp = ramp
                self._ramp_origin = along - started.distance_at(self._elapsed)
        if self._held_by_ramp(along, actor):
            # Stopped on its path by its speed profile: held there on the
            # brake, the controller's memory cleared for a later pull-away.
            import typesafe_carla.carla as carla  # noqa: PLC0415

            self._follower.reset()
            as_vehicle(actor).apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0)
            )
            return
        plan = (
            self._plan(along)
            if self._timeline is None
            else self._timeline_plan(here, stop)
        )
        if velocity is None:
            velocity = actor.get_velocity()
        angular = actor.get_angular_velocity()
        control = as_vehicle(actor).get_control()
        # A control without a gear (a test double) reads as gear 0.
        try:
            gear = control.gear
        except AttributeError:
            gear = 0
        if self._stop_for_walkers and _walker_in_way(
            actor, transform, math.hypot(velocity.x, velocity.y)
        ):
            # A walker in its way: stopped for, as the TrafficManager would.
            import typesafe_carla.carla as carla  # noqa: PLC0415

            as_vehicle(actor).apply_control(
                carla.VehicleControl(throttle=0.0, brake=1.0)
            )
            return
        self._follower.follow_wheel_grip(actor)
        self._follower.follow_steering(actor)
        self._follower.follow_pitch(actor)
        command = self._follower.step(
            plan,
            # The plan's frame is CARLA's with y flipped: right-handed, as the
            # controller expects.
            to_local_pose(transform, self._rig_offset),
            math.hypot(velocity.x, velocity.y),
            tick_seconds(world),
            yaw_rate_rps=-math.radians(angular.z),
            now_us=int(round(self._elapsed * 1e6)),
            gear=int(gear),
        )
        as_vehicle(actor).apply_control(command.to_carla_control())

    def _brake_to_rest(self, world: "carla.World", actor: "carla.Actor") -> None:
        """A ``FOLLOW`` vehicle at the end of its path (*stop_at_end*): on the
        brake, on every tick, until it is at rest (below
        :data:`_END_REST_MPS`), when the run ends (:attr:`_finished`).

        Not ended while it still moves, as a timed path that ends at rest is
        not (:meth:`_held_at_end`): nothing drives the vehicle once its run is
        over, so the brake is held by the run that applied it.  Braked from
        the speed it arrived at, it stops past the end, ``v² / 2a`` on: about
        4.5 m from 8 m/s on the brakes of the unit tests' MKZ (7 m/s²),
        steered along the path's last heading (:meth:`_steer_past_end`).
        With an *end_deceleration* ``a`` it is braked no harder than that
        (:meth:`_bounded_brake`), so it stops ``v² / 2a`` on at that ``a``,
        and it is at rest once below ``a * tick``: the full brake it is left
        on then takes no more than ``a`` off in its last tick.
        Ended all the same, with a warning, once braked longer than
        :meth:`_end_braking_budget` from the speed ``v0`` it arrived at.
        Meanwhile the run
        holds the vehicle's movement but yields it (:attr:`_yields_control`):
        an action that fires to command it takes it over, ``overrides`` or
        not, and the run ends as one that arrived (:meth:`_stop_overridden`).
        """
        assert self._follower is not None
        self._follower.reset()
        velocity = actor.get_velocity()
        speed = math.hypot(velocity.x, velocity.y)
        bound = self._end_deceleration
        tick = _world_tick(world)
        if not self._braking_to_end:
            # The first tick at the end: the braking is bounded.
            self._brake_until = self._elapsed + self._end_braking_budget(
                speed, bound, tick
            )
            self._end_last = None
            self._end_gain = 1.0
        # Bounded, at rest once the full brake it is left on takes no more
        # off in a tick than the bound does.
        rest = _END_REST_MPS if bound is None else bound * tick
        if speed < rest or self._elapsed >= self._brake_until - 1e-9:
            if speed >= rest:
                logger.warning(
                    "%s: '%s' is still moving at %.2f m/s after braking at "
                    "the end of %r; its run ends, left on the brake",
                    self.label,
                    str(self._entity_name),
                    speed,
                    self._trajectory.name,
                )
            else:
                # At rest: held on full brake, which takes nothing more off.
                self._end_pedals = (0.0, 1.0)
            # The run ends, its vehicle left on the brake (_advance).
            self._braking_to_end = False
            self._finished = True
            return
        self._braking_to_end = True
        self._end_steer = self._steer_past_end(actor, speed)
        self._end_pedals = (
            (0.0, 1.0) if bound is None else self._bounded_brake(speed, bound, tick)
        )
        _brake(actor, self._end_steer, *self._end_pedals)

    def _end_braking_budget(
        self, speed: float, bound: Optional[float], tick: float
    ) -> float:
        """How long (s) a ``FOLLOW`` vehicle arriving at the end of its path
        at *speed* is braked before its run ends, at rest or not: a guard
        against one that never comes to rest (pushed along, or its speed
        noisy), which would otherwise hold the run for ever.

        On full brake (no *bound*): ``max(2 s, v0 / 3 m/s² + 1 s)``
        (:data:`_END_BRAKE_MIN_MPS2`, :data:`_END_BRAKE_MIN_S`), as before.
        Bounded: the time it takes to stop at the least deceleration its
        brake gives it, ``v0 / min(bound, full)`` -- ``full`` the least its
        full brake gives (the powertrain's
        :meth:`~..utils.powertrain.ChaosPowertrain.full_brake_deceleration`),
        which a bound past it leaves it on -- and two ticks: the first one's,
        braked by the model alone before the brake is corrected
        (:meth:`_bounded_brake`), and the one that reads it at rest.  With
        no powertrain to read, it is on full brake, counted as without a
        bound.
        """
        follower = self._follower
        powertrain = None if follower is None else follower.powertrain
        if bound is None or powertrain is None:
            return max(_END_BRAKE_MIN_S, speed / _END_BRAKE_MIN_MPS2 + 1.0)
        least = min(bound, powertrain.full_brake_deceleration())
        return speed / least + 2.0 * tick

    def _bounded_brake(
        self, speed: float, bound: float, tick: float
    ) -> tuple[float, float]:
        """The pedals, ``(throttle, brake)``, that slow a ``FOLLOW`` vehicle at *speed* by
        *bound* m/s² (its *end_deceleration*) as it brakes to rest at the
        end of its path.

        The powertrain's brake for that deceleration
        (:meth:`~..utils.powertrain.ChaosPowertrain.pedals`, from the
        vehicle's own physics), scaled by how far its brake fell short of or
        beyond *bound* on the tick before: a brake ``b`` that slowed it by
        ``d`` over the tick makes the next ``b * bound / d``, so a vehicle
        the model reads as weaker or stronger than it is is still braked at
        *bound*.  That holds for a full brake too, one that slowed it harder
        than *bound*: a vehicle whose brakes the model reads as too weak to
        give *bound* at all -- the powertrain asking for more than full
        brake -- but which is slowed harder than *bound* on full brake is
        braked less from the next tick on, not left on full brake to the
        stop.  A full brake that slowed it by *bound* or less says nothing
        more it could give, and is kept.  The throttle is the powertrain's creep, which
        pushes nothing but keeps engine braking off, so the brake alone
        slows it.  Full brake where the vehicle has no powertrain to read, as
        without a bound.
        """
        follower = self._follower
        powertrain = None if follower is None else follower.powertrain
        if powertrain is None:
            return 0.0, 1.0
        last = self._end_last
        if last is not None:
            was_speed, was_brake, was_model = last
            slowed = (was_speed - speed) / tick
            if (
                was_brake > 0.0
                and was_model > 0.0
                and slowed > 0.0
                and (was_brake < 1.0 or slowed > bound)
            ):
                # The brake applied, scaled to what gives the bound, as a
                # factor on the powertrain's: on an unsaturated brake the
                # factor scaled by bound / slowed, as it always was.
                self._end_gain = was_brake * bound / slowed / was_model
        # Slowing down is the brakes' alone, whatever the gear.
        throttle, model = powertrain.pedals(-bound, speed, 1)
        brake = min(max(model * self._end_gain, 0.0), 1.0)
        self._end_last = (speed, brake, model)
        return (0.0 if brake >= 1.0 else throttle), brake

    def _steer_past_end(self, actor: "carla.Actor", speed: float) -> float:
        """The steer that keeps a ``FOLLOW`` vehicle braking past the end of
        its open path on the path's last heading: pure pursuit, from its rear
        axle and with the follower's lookahead at *speed*, of a point on the
        straight line the path's end runs on, extended.

        Not the steer it arrived with: the follower's plan ends at the end of
        the path, so near it its target collapses onto the end point, and a
        few decimetres off the path its last steer is a correction several
        times what the offset needs -- held over the ``v² / 2a`` of braking,
        it turned the vehicle by 14° off a straight path's end.  Nor the
        wheel straightened: a vehicle still a few degrees off the path's
        heading would run on across the lane.
        """
        resolved = self._resolved
        follower = self._follower
        assert resolved is not None and follower is not None
        config = follower.config
        end = resolved.at_distance(resolved.length)
        # The heading its last metre runs on, from the points themselves: a
        # vertex's yaw need not be given.
        before = resolved.at_distance(max(0.0, resolved.length - _END_HEADING_M))
        run = math.hypot(end.x - before.x, end.y - before.y)
        if run < 1e-6:
            return 0.0
        ux, uy = (end.x - before.x) / run, (end.y - before.y) / run
        transform = actor.get_transform()
        heading = math.radians(transform.rotation.yaw)
        hx, hy = math.cos(heading), math.sin(heading)
        # The rear axle, _rig_offset (negative) along the vehicle's heading.
        rx = transform.location.x + self._rig_offset * hx
        ry = transform.location.y + self._rig_offset * hy
        lookahead = min(
            max(config.lookahead_gain_s * speed, config.min_lookahead_m),
            config.max_lookahead_m,
        )
        # A lookahead along the end's line past the rear axle's foot on it.
        along = (rx - end.x) * ux + (ry - end.y) * uy + lookahead
        dx, dy = end.x + along * ux - rx, end.y + along * uy - ry
        # CARLA's frame: an angle towards +y, to the right, is a right turn
        # and a positive steer.
        alpha = math.atan2(hx * dy - hy * dx, hx * dx + hy * dy)
        distance = max(math.hypot(dx, dy), config.min_lookahead_m)
        curvature = 2.0 * math.sin(alpha) / distance
        return follower.steer_command(math.atan(config.wheelbase_m * curvature), speed)

    def _rig_pose(self, distance: float, sample: TrajectorySample) -> "_Pose":
        """The controller's pose of the vehicle whose origin is *distance* m
        along the path, at *sample*: its rig's, the rear axle
        :attr:`_rig_offset` behind, which trails the origin along the path as
        a trailer does its hitch (:class:`~._path_crossing._SmoothPath`): the
        rear axle's own track, which pure pursuit then steers the rear axle
        along, so that the origin keeps to the path -- steering the rear axle
        along the origin's path put the origin 0.1-0.17 m outside a junction's
        8 m corner.  On a closed path *distance* may run past the lap (a
        speed profile's is the distance driven across laps, the plan's
        horizon runs past the seam): it is taken modulo the lap, as
        :meth:`ResolvedTrajectory.at_distance` takes it; clamped, the rear
        axle's heading froze at the lap's end (#3321)."""
        from carla_driver_interface.geometry import Pose  # noqa: PLC0415

        if self._rig_offset == 0.0:
            return Pose.from_xyz_yaw(
                sample.x, -sample.y, sample.z, -math.radians(sample.yaw)
            )
        resolved = self._resolved
        assert resolved is not None
        if self._rear_track is None:
            self._rear_track = rear_axle_track(resolved, self._rig_offset)
        track: _SmoothPath = self._rear_track
        if resolved.closed and track.length > 1e-9:
            # The track runs over the resolved path's points, the closing
            # one included, so track.length == resolved.length.
            distance = distance % track.length
        return rear_axle_pose(track, self._rig_offset, distance, sample)

    def _plan(self, here: float) -> "_Plan":
        """The path ahead of *here*, timed on the scenario clock, for the controller."""
        from carla_driver_interface.geometry import Trajectory as Plan  # noqa: PLC0415

        ramp = self._ramp
        if ramp is not None and self._time_reference is None:
            profile: SpeedRamp = ramp
            return self._profile_plan(here, profile)
        resolved = self._resolved
        assert resolved is not None
        plan = Plan.empty()
        step = 1.0
        distance = max(0.0, here - _PLAN_BEHIND_M)
        last = here + _PLAN_HORIZON_M
        if not resolved.closed:
            last = min(last, resolved.length)
        previous_us: Optional[int] = None
        while distance <= last + 1e-9:
            sample = resolved.at_distance(distance)
            if self._time_reference is not None:
                stamp = self._scenario_time_at(distance)
            else:
                speed = max(self._speed, _STANDSTILL_MPS)
                stamp = self._elapsed + (distance - here) / speed
            stamp_us = int(round(stamp * 1e6))
            if previous_us is not None and stamp_us <= previous_us:
                # Standing still on the recording: one microsecond on, so the
                # plan's clock keeps running forward.
                stamp_us = previous_us + 1
            plan.append(
                stamp_us,
                self._rig_pose(distance, sample),
            )
            previous_us = stamp_us
            distance += step
        return plan

    def _timed_stops(self) -> list[tuple[float, float, float]]:
        """The stops of a timed path, ``(distance, arrival, departure)``:
        where it stays on one point (a run of zero-length segments, the same
        point written twice in a row or more) for :data:`_STOP_HOLD_MIN_S` or
        longer, how far along it is (m), and the vertex times it arrives and
        departs at.  None at the end of the path, which :meth:`_held_at_end`
        holds; none on an untimed one.  A timed trajectory is never closed
        (:class:`Trajectory` refuses one), so the path is open."""
        resolved = self._resolved
        assert resolved is not None
        if self._timed_stops_of is resolved:
            return self._timed_stop_list
        stops: list[tuple[float, float, float]] = []
        times = resolved.times
        if times is not None:
            segments = len(times) - 1
            index = 0
            while index < segments:
                at = resolved.point_distance(index)
                end = index
                while (
                    end < segments and abs(resolved.point_distance(end + 1) - at) < 1e-6
                ):
                    end += 1
                if end == index:
                    index += 1
                    continue
                arrival, departure = float(times[index]), float(times[end])
                if departure - arrival >= _STOP_HOLD_MIN_S - 1e-9 and end < segments:
                    stops.append((at, arrival, departure))
                index = end
        self._timed_stop_list = stops
        self._timed_stops_of = resolved
        return stops

    def _held_at_stop(self, here: float, speed: float) -> bool:
        """Whether a ``FOLLOW`` vehicle at *here*, moving at *speed* (m/s), is
        to stand on the brake at a stop of its timed path
        (:meth:`_timed_stops`): the trajectory's clock is between the stop's
        arrival and its departure, the vehicle has come within
        :data:`ARRIVAL_TOLERANCE_M` of it, and braked now it would come to
        rest there or past it (at :data:`_STOP_BRAKE_MPS2`), or it has nearly
        stopped (below :data:`_RAMP_HOLD_MPS`).  The plan has only one of the
        stop's two times at its point (``time_at_distance``: the arrival at
        the start, else the departure), so on the clock alone the controller
        read the stop as a slow roll through it.  Once held, the vehicle is
        held until the departure wherever its braking leaves it, so one that
        arrives moving is not let go a few decimetres on to be driven back."""
        if self._time_reference is None:
            return False
        now = self._trajectory_time()
        until = self._timed_stop_until
        if until is not None:
            departure: float = until
            if now < departure - 1e-9:
                return True
            self._timed_stop_until = None
        for at, arrival, leaves in self._timed_stops():
            if not arrival - 1e-9 <= now < leaves - 1e-9:
                continue
            if abs(here - at) > ARRIVAL_TOLERANCE_M:
                continue
            # Braked from here, where it comes to rest: braked as it enters
            # the band, a car arriving at 3 m/s stopped 0.4 m short.
            reach = here + speed * speed / (2.0 * _STOP_BRAKE_MPS2)
            if reach >= at or speed < _RAMP_HOLD_MPS:
                self._timed_stop_until = leaves
                return True
        return False

    def _profile_plan(self, here: float, ramp: SpeedRamp) -> "_Plan":
        """The path about *here*, stamped with the speed profile *ramp*, for
        the controller: every point when the profile reaches it, measured
        from where the vehicle was as the profile started
        (:attr:`_ramp_origin`), so a vehicle that falls behind the profile
        is shown how far (the controller's position term closes the gap);
        a stopping profile's plan ends where it stands."""
        resolved = self._resolved
        assert resolved is not None
        origin = here if self._ramp_origin is None else self._ramp_origin
        now = self._elapsed
        # Before the profile's start, the plan goes back at its first speed.
        before = max(ramp.initial, _STANDSTILL_MPS)
        distances: list[float] = []
        stamps: list[float] = []
        distance = max(0.0, here - _PLAN_BEHIND_M)
        last = here + _PLAN_HORIZON_M
        if not resolved.closed:
            last = min(last, resolved.length)
        stops = ramp.stops
        if stops:
            last = min(last, origin + ramp.ramp_distance)
        while distance <= last + 1e-9:
            distances.append(distance)
            distance += 1.0
        first = distances[0] if distances else last
        # And a point every _RAMP_PLAN_STEP_S of the ramp itself: metres
        # apart, a slow ramp's speeds (the end of a stop) would be averaged
        # over a metre, which at 1 m/s is a second of it.
        tick = max(ramp.start, now - 1.0)
        while tick < ramp.end:
            along = origin + ramp.distance_at(tick)
            if along > last:
                break
            if along >= first:
                distances.append(along)
            tick += _RAMP_PLAN_STEP_S
        if stops and distances:
            # The point it stands at, exactly.
            distances.append(last)
        distances = _spread(sorted(distances))
        for along in distances:
            into = along - origin
            if into < 0.0:
                stamps.append(ramp.start + into / before)
                continue
            took = ramp.time_into(into)
            if took is None:
                # Not reached: the profile stops a rounding error short.
                stamps.append(now + _PLAN_FAR_S)
            else:
                seconds: float = took
                stamps.append(min(ramp.start + seconds, now + _PLAN_FAR_S))
        return _stamped_plan(resolved, distances, stamps, self._rig_pose)

    def _pace(self) -> float:
        """The speed (m/s) an untimed run goes at now: its speed profile's,
        or its one speed."""
        ramp = self._ramp
        if ramp is None:
            return self._speed
        profile: SpeedRamp = ramp
        return profile.speed_at(self._elapsed)

    def _held_by_ramp(self, here: float, actor: "carla.Actor") -> bool:
        """Whether a ``FOLLOW`` vehicle at *here* is to stand on the brake
        where its speed profile stopped it: the profile is at rest, and the
        vehicle has (nearly) stopped or come within :data:`_RAMP_STOP_BAND_M`
        of where the profile stands; until then the controller brings it
        there."""
        ramp = self._ramp
        if ramp is None:
            return False
        profile: SpeedRamp = ramp
        if not profile.at_rest(self._elapsed):
            return False
        velocity = actor.get_velocity()
        if math.hypot(velocity.x, velocity.y) < _RAMP_HOLD_MPS:
            return True
        origin = here if self._ramp_origin is None else self._ramp_origin
        return here >= origin + profile.ramp_distance - _RAMP_STOP_BAND_M

    def _retime_path(
        self, target_speed: float, rate: float, at: float, delay: float = 0.0
    ) -> str:
        """Change the pace of the run under way from scenario time *at*: ramp
        from the speed it has then to *target_speed* (m/s; 0 stops the entity
        on its path) at *rate* (m/s²), starting *delay* seconds after *at*
        (the speed it has then held until; a start between two ticks is
        stepped exactly in ``position`` mode).  What a
        :class:`~.follow_speed.FollowSpeedAction` asks of the action holding
        the entity's longitudinal control (:meth:`BaseAction._retime_path`).

        Returns:
            ``""`` once retimed, else why the run cannot be: none under way,
            or one its waypoints' times or conditions pace.
        """
        under_way = (
            self.state is ActionState.START_TRANSITION
            or self.state is ActionState.RUNNING
        )
        if not under_way or not self._begun or self._finished or self._braking_to_end:
            return f"{self.label} has no run under way"
        if self._time_reference is not None:
            return (
                f"{self.label} is paced by its waypoints' times (a time "
                "reference), not by a speed"
            )
        if self._gated:
            return (
                f"{self.label} has waypoint conditions, whose departures its "
                "speed does not pace"
            )
        ramp = self._ramp
        current = self._speed
        if ramp is not None:
            profile: SpeedRamp = ramp
            current = profile.speed_at(at)
        retimed = SpeedRamp(at + max(0.0, delay), current, target_speed, rate)
        # Measured from where the vehicle is when next driven (_drive).
        self._ramp_origin = None
        stepped_from, dt, step = self._stepped
        if (
            self._following_mode is TrajectoryFollowingMode.POSITION
            and abs(stepped_from - at) <= 1e-9
        ):
            # Retimed after this tick's step was taken on the old pace (the
            # card ticked after the routing action): the step is taken again
            # on the new one, so the profile does not depend on which of the
            # two ticks first.
            restep = retimed.distance_between(at, at + dt)
            self._distance += restep - step
            self._stepped = (at, dt, restep)
        self._ramp = retimed
        self._speed = float(target_speed)
        return ""

    def _path_here(self, at: float) -> Optional[tuple[ResolvedTrajectory, float]]:
        """``(the run's path, how far along it the entity is)`` at scenario
        time *at* -- ``POSITION`` mode, where the run places it at *at* (a
        timed or gated run by its clock, an untimed one where this tick's step
        began or begins), ``FOLLOW`` where the entity was last found on it -- for
        :meth:`_path_position` and :meth:`_path_ahead`; ``None`` without a
        run under way."""
        none: Optional[tuple[ResolvedTrajectory, float]] = None
        under_way = (
            self.state is ActionState.START_TRANSITION
            or self.state is ActionState.RUNNING
        )
        resolved = self._resolved
        if not under_way or not self._begun or resolved is None:
            return none
        path: ResolvedTrajectory = resolved
        if self._following_mode is TrajectoryFollowingMode.POSITION:
            timeline = self._timeline
            if timeline is not None:
                # A gated trajectory is placed where its timeline has it
                # (_timeline_sample), which _distance does not follow.
                gated: DepartureTimeline = timeline
                return (path, gated.at(at)[0])
            reference = self._time_reference
            if reference is not None:
                # A timed one, where its clock has it (_position_sample): at
                # the point it starts from until the clock reaches it.
                timing: TrajectoryTiming = reference
                now = timing.trajectory_time(at, self._start_time) + self._clock_shift
                return (path, path.distance_at_time(max(now, self._clock_start)))
        here = self._distance
        stepped_from, _dt, step = self._stepped
        if (
            self._following_mode is TrajectoryFollowingMode.POSITION
            and abs(stepped_from - at) <= 1e-9
        ):
            # Placed this tick where the step began.
            here -= step
        return (path, here)

    def _path_position(
        self, x: float, y: float, at: float
    ) -> Optional[tuple[float, float, float]]:
        """Where the entity is on its path at scenario time *at*, against the
        CARLA world point ``(x, y)``: ``(metres left to where the point
        projects onto the path, the run's pace in m/s, how far the point lies
        off the path in m)``.  What an
        :class:`~.arrive_together.ArriveTogetherAction` reads of the run
        holding its entity's (or its partner's) longitudinal control
        (:meth:`BaseAction._path_position`).

        The point is projected onto the whole path (the nearest pass, on a
        path that passes it twice).  The entity is where the run has it:
        ``POSITION`` mode, where its clock places it at *at* on a timed or
        gated run, and otherwise where this tick's step began (or begins, if
        the run has not stepped on this tick yet), ``FOLLOW`` where the vehicle
        or walker was last found on the path.  Metres left are negative once
        the point is passed; on a closed path a point less than 2 m behind
        counts as passed, one further behind as ahead on the next lap.  The
        pace is the speed profile's (the run's one speed without one), not
        the entity's measured speed: the speed a retime ramps from.

        Returns:
            ``None`` without a run under way.
        """
        none: Optional[tuple[float, float, float]] = None
        found = self._path_here(at)
        if found is None:
            return none
        on_path: tuple[ResolvedTrajectory, float] = found
        path, here = on_path
        target = path.project(x, y)
        sample = path.at_distance(target)
        off = math.hypot(sample.x - x, sample.y - y)
        left = target - here
        if path.closed and path.length > 1e-6:
            left = left % path.length
            if left > path.length - _LAP_BEHIND_M:
                left -= path.length
        pace = self._speed
        ramp = self._ramp
        if ramp is not None and self._time_reference is None:
            profile: SpeedRamp = ramp
            pace = profile.speed_at(at)
        return (left, pace, off)

    def _places_its_entity(self) -> bool:
        """``POSITION`` mode places the entity on the path every tick."""
        return self._following_mode is TrajectoryFollowingMode.POSITION

    def _path_ahead(self, at: float) -> list[tuple[float, float]]:
        """The run's path from where the entity is on it at scenario time
        *at* (as :meth:`_path_position` finds it) to its end -- a whole lap of
        a closed one -- every :data:`~.base.PATH_AHEAD_STEP_M` and at the end
        (:meth:`BaseAction._path_ahead`); no points without a run under way.
        """
        points: list[tuple[float, float]] = []
        found = self._path_here(at)
        if found is None:
            return points
        on_path: tuple[ResolvedTrajectory, float] = found
        path, here = on_path
        end = path.length
        if path.closed:
            end = here + path.length
        elif here >= end:
            here = end
        distance = here
        while distance < end:
            sample = path.at_distance(distance)
            points.append((sample.x, sample.y))
            distance += PATH_AHEAD_STEP_M
        last = path.at_distance(end)
        points.append((last.x, last.y))
        return points

    def _scenario_time_at(self, distance: float) -> float:
        """The scenario time at which a timed trajectory is *distance* along."""
        assert self._time_reference is not None and self._resolved is not None
        reference = self._time_reference
        vertex_time = self._resolved.time_at_distance(distance) - self._clock_shift
        origin = (
            0.0 if reference.domain is ReferenceContext.ABSOLUTE else self._start_time
        )
        return origin + reference.offset + vertex_time * reference.scale

    def _held_at_end(self) -> bool:
        """Whether a ``FOLLOW`` vehicle within the arrival band of the
        end of an open path, is to stand there rather than end: the path is
        timed, ends at rest, and its last vertex's time has not come.  A
        brake check is 2 s of braking that stops a few metres on; ended by
        distance, the vehicle would be let go still braking.  A path that
        ends in motion still ends on arrival."""
        resolved = self._resolved
        assert resolved is not None
        if self._time_reference is None or resolved.times is None:
            return False
        end = resolved.end_time
        if self._trajectory_time() >= end - 1e-9:
            return False
        last = resolved.distance_at_time(end) - resolved.distance_at_time(
            max(resolved.start_time, end - _AT_REST_WINDOW_S)
        )
        return last < _AT_REST_DISTANCE_M

    def _walk(self, world: "carla.World", actor: "carla.Actor") -> None:
        """One tick of ``FOLLOW`` mode for a pedestrian."""
        resolved = self._resolved
        assert resolved is not None
        location = actor.get_transform().location
        here = resolved.project(location.x, location.y, near=self._distance)
        self._distance = here
        if self._timeline is not None:
            self._walk_timeline(world, actor, here)
            return
        if not resolved.closed and here >= resolved.length - ARRIVAL_TOLERANCE_M:
            self._finished = True
            return
        if self._time_reference is not None and self._before_start():
            # Not started yet: it waits, as before its first vertex's time.
            speed = 0.0
        elif self._time_reference is not None:
            now = self._trajectory_time()
            wanted = resolved.distance_at_time(now)
            # The recorded speed in scenario time, plus a catch-up of the
            # distance it is behind, closed over about a second.
            speed = resolved.at_time(now).speed / self._time_reference.scale + max(
                0.0, wanted - here
            )
        else:
            speed = self._pace()
        steer_walker(actor, location, resolved, here, speed)

    # ------------------------------------------------------------------
    # Waypoint conditions: the departure timeline
    # ------------------------------------------------------------------

    def _scenario_time_of(self, vertex_time: float) -> float:
        """The scenario time the trajectory's clock reads *vertex_time* at."""
        assert self._time_reference is not None
        reference = self._time_reference
        origin = (
            0.0 if reference.domain is ReferenceContext.ABSOLUTE else self._start_time
        )
        return (
            origin
            + reference.offset
            + (vertex_time - self._clock_shift) * reference.scale
        )

    def _begin_timeline(self) -> None:
        """Lay out the run's timeline from where it starts."""
        resolved = self._resolved
        assert resolved is not None
        vertices = self._trajectory.vertices
        timed = self._time_reference is not None
        offset = self._initial_distance_offset
        closed = resolved.closed and resolved.length > 1e-6
        count = len(vertices)

        def distance(k: int) -> float:
            if not closed:
                return resolved.vertex_distance(min(k, count - 1))
            lap, index = divmod(k, count)
            return lap * resolved.length + resolved.vertex_distance(index)

        # The vertex the run starts at, or the one before the point it does.
        k = 0
        while (closed or k + 1 < count) and distance(k + 1) <= offset + 1e-9:
            k += 1
        at_vertex = abs(distance(k) - offset) <= 1e-9
        start_point = distance(k) if at_vertex else offset
        point_time: Optional[float] = None
        if timed:
            index = k % count
            here = vertices[index].time
            if at_vertex:
                point_time = here
            elif not closed and k + 1 < count:
                there = vertices[k + 1].time
                if here is not None and there is not None:
                    span = distance(k + 1) - distance(k)
                    fraction = 0.0 if span <= 1e-9 else (offset - distance(k)) / span
                    point_time = here + fraction * (there - here)
            if offset > 0.0 and point_time is not None:
                # As for a timed trajectory: the clock starts where it is there.
                first = vertices[0].time
                self._clock_shift = point_time - (first if first is not None else 0.0)
        self._timeline = DepartureTimeline(
            [
                TimelineVertex(
                    distance=resolved.vertex_distance(index),
                    time=(
                        None
                        if not timed or (time := vertex.time) is None
                        else self._scenario_time_of(time)
                    ),
                    gate=vertex.gate,
                )
                for index, vertex in enumerate(vertices)
            ],
            resolved.length,
            closed,
            self._speed,
        )
        self._progress = start_point
        self._last_here = start_point % resolved.length if closed else start_point
        if at_vertex and vertices[k % count].gate is not None:
            self._timeline.start_waiting(k, self._elapsed)
            return
        departure = (
            self._scenario_time_of(point_time)
            if point_time is not None
            else self._elapsed
        )
        self._timeline.start(k, start_point, departure)

    def _gate_opens(
        self,
        world: "carla.World",
        condition: BaseCondition,
        index: int,
        *,
        early: bool = False,
    ) -> bool:
        """Whether vertex *index*'s *condition* holds now; logs waits and departures.

        *early* is a ``FOLLOW`` entity looking ahead before it has reached the
        vertex: a ``None`` then neither waits nor logs.
        """
        opened = condition.check(world, self._elapsed) is not None
        if opened:
            self._gate_opened(index)
        if early and not opened:
            return False
        if opened and self._waiting:
            logger.info(
                "%s: '%s' departs vertex %d of %r: %s holds",
                self.label,
                self._entity_name,
                index,
                self._trajectory.name,
                condition.label,
            )
        elif not opened and not self._waiting:
            logger.info(
                "%s: '%s' waits at vertex %d of %r until %s " "holds",
                self.label,
                self._entity_name,
                index,
                self._trajectory.name,
                condition.label,
            )
        return opened

    def _gate_opened(self, index: int) -> None:
        """Vertex *index*'s condition held this tick: a hook for a subclass
        that keeps a record of it (a :class:`~.routing.RoutingAction`'s
        arrival times)."""
        return

    def _timeline_sample(self, world: "carla.World") -> TrajectorySample:
        """``POSITION`` mode on a gated trajectory: where the timeline has it now."""
        resolved = self._resolved
        timeline = self._timeline
        assert resolved is not None and timeline is not None
        elapsed = self._elapsed
        self._held_at = None
        last = timeline.count - 1
        for _ in range(timeline.count + 2):
            # Within the tolerance of _absent: the scenario clock is a running
            # sum of the tick, so an arrival on a whole number of ticks comes
            # out a hair short of it, and it would end one tick late.
            if elapsed < timeline.end_arrival - 1e-9:
                break
            index = timeline.index(timeline.end_vertex)
            if timeline.end_kind == "end":
                self._finished = True
                return resolved.at_vertex(index)
            condition = _gate_at(timeline, timeline.end_vertex)
            if not self._gate_opens(world, condition, index):
                self._waiting = True
                self._held_at = index
                return resolved.at_vertex(index)
            # Departed on the tick it held: on arrival, it does not stop.
            departure = elapsed if self._waiting else timeline.end_arrival
            self._waiting = False
            if not resolved.closed and index == last:
                self._finished = True
                return resolved.at_vertex(index)
            timeline.depart(departure)
        distance, speed = timeline.at(elapsed)
        return resolved.at_distance(distance, speed)

    def _track(self, here: float) -> float:
        """*here* unwrapped across the laps of a closed path."""
        resolved = self._resolved
        assert resolved is not None
        if not resolved.closed or resolved.length <= 1e-6:
            self._progress = here
            return here
        delta = here - self._last_here
        half = resolved.length / 2.0
        if delta < -half:
            delta += resolved.length
        elif delta > half:
            delta -= resolved.length
        self._last_here = here
        self._progress += delta
        return self._progress

    def _follow_gates(
        self, world: "carla.World", here: float, tolerance: float, speed: float
    ) -> Optional[float]:
        """Check the vertices a ``FOLLOW`` entity is at or nearing; the stop ahead.

        A vertex waiting for its condition is looked at from as far off as it
        would take to stop there (:func:`_approach_m`): a condition that holds
        then departs it at the time the timeline had the entity arrive (or
        now, if later), so it costs the schedule nothing.  One that does not
        is the stop line, and is looked at again every tick; reached and still
        not holding, the entity waits (:attr:`_held_at`).  The last vertex of
        an open path is not looked at early: departing it ends the run
        (:attr:`_finished`), so it is checked only once the entity is there.

        Returns:
            The stop line, as a distance in the frame of *here*, or ``None``.
        """
        resolved = self._resolved
        timeline = self._timeline
        assert resolved is not None and timeline is not None
        self._held_at = None
        progress = self._track(here)
        last = timeline.count - 1
        for _ in range(timeline.count + 2):
            if timeline.end_kind != "gate":
                return None
            k = timeline.end_vertex
            index = timeline.index(k)
            at = timeline.distance(k)
            stop = here + (at - progress)
            if timeline.vertex(k).gate is None:
                return stop  # a segment it has no speed for: never reached
            condition = _gate_at(timeline, k)
            if progress >= at - tolerance:
                if not self._gate_opens(world, condition, index):
                    self._waiting = True
                    self._held_at = index
                    return stop
                departure = (
                    self._elapsed
                    if self._waiting
                    else max(timeline.end_arrival, self._elapsed)
                )
            elif (
                # The end is not a vertex to pass: departing it ends the run,
                # so it is only ever checked once the entity is there.
                (resolved.closed or index != last)
                and progress >= at - _approach_m(speed, tolerance)
                and self._gate_opens(world, condition, index, early=True)
            ):
                departure = max(timeline.end_arrival, self._elapsed)
            else:
                return stop
            self._waiting = False
            if not resolved.closed and index == last:
                self._finished = True
                return None
            timeline.depart(departure)
        return None

    def _timeline_plan(self, here: float, stop: Optional[float]) -> "_Plan":
        """The path ahead of *here*, stamped from the timeline, for the controller."""
        resolved = self._resolved
        timeline = self._timeline
        assert resolved is not None and timeline is not None
        distances: list[float] = []
        distance = max(0.0, here - _PLAN_BEHIND_M)
        last = here + _PLAN_HORIZON_M
        if not resolved.closed:
            last = min(last, resolved.length)
        if stop is not None:
            last = min(last, stop)
        while distance <= last + 1e-9:
            distances.append(distance)
            distance += 1.0
        if stop is not None and stop <= last + 1e-9:
            if not distances or distances[-1] < stop - 1e-6:
                distances.append(stop)
        shift = self._progress - here
        far = self._elapsed + _PLAN_FAR_S
        stamps = [
            min(timeline.stamp(distance + shift, self._speed), far)
            for distance in distances
        ]
        if stop is not None:
            stamps = _brake_to(stop, distances, stamps)
        return _stamped_plan(resolved, distances, stamps, self._rig_pose)

    def _walk_timeline(
        self, world: "carla.World", actor: "carla.Actor", here: float
    ) -> None:
        """One ``FOLLOW`` tick for a pedestrian on a gated trajectory."""
        import typesafe_carla.carla as carla  # noqa: PLC0415

        resolved = self._resolved
        timeline = self._timeline
        assert resolved is not None and timeline is not None
        velocity = actor.get_velocity()
        stop = self._follow_gates(
            world, here, _WALKER_GATE_TOLERANCE_M, math.hypot(velocity.x, velocity.y)
        )
        if self._held_at is not None or self._finished:
            _as_walker(actor).apply_control(
                carla.WalkerControl(direction=carla.Vector3D(1.0, 0.0, 0.0), speed=0.0)
            )
            return
        if not resolved.closed and here >= resolved.length - ARRIVAL_TOLERANCE_M:
            self._finished = True
            return
        wanted, pace = timeline.at(self._elapsed)
        # The timeline's pace, plus a catch-up of the distance it is behind,
        # closed over about a second.
        speed = pace + max(0.0, wanted - self._progress)
        aim = here + _WALKER_LOOKAHEAD_M
        if stop is not None:
            # Slow down onto the vertex rather than walk past it.
            speed = min(speed, max(stop - here, _WALKER_GATE_CREEP_MPS))
            aim = min(aim, stop)
        target = resolved.at_distance(aim)
        dx, dy = (
            target.x - actor.get_transform().location.x,
            (target.y - actor.get_transform().location.y),
        )
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            speed, dx, dy, norm = 0.0, 1.0, 0.0, 1.0
        _as_walker(actor).apply_control(
            carla.WalkerControl(
                direction=carla.Vector3D(dx / norm, dy / norm, 0.0),
                speed=_walker_speed(speed),
            )
        )


def _walker_in_way(
    actor: "carla.Actor", transform: "carla.Transform", speed: float
) -> bool:
    """Whether a walker stands in *actor*'s way within its stopping distance
    (braking at 4 m/s², and 4 m more), across its width and
    :data:`~._road_threat.PASSING_CLEARANCE_M` to each side (a bicycle passed
    0.5 m off its side toppled), looked along from its bounding box's
    centre."""
    from ..utils.clearance import actor_box_centre, first_in_way  # noqa: PLC0415
    from ._road_threat import PASSING_CLEARANCE_M  # noqa: PLC0415

    try:
        half_width = float(actor.bounding_box.extent.y) + PASSING_CLEARANCE_M
        # From its box's centre, not its origin (#884).
        x, y = actor_box_centre(actor, transform)
        found = first_in_way(
            actor.get_world(),
            int(actor.id),
            x,
            y,
            transform.rotation.yaw,
            "walker",
            speed * speed / 8.0 + 4.0,
            half_width,
            z=float(transform.location.z),
        )
    except (AttributeError, RuntimeError):
        return False
    return found is not None


#: A walker walking at least this fast (m/s) across a vehicle's way, away from
#: it, is leaving the way.
_LEAVING_MPS = 0.3

#: The walkers' velocities this module decides on (:func:`_in_way_ahead`,
#: :func:`_vehicle_before_walker`), each measured from where the walker stood
#: when last read: a walker on CARLA's controller is placed, and its
#: ``get_velocity()`` reads 0.  One reader for each actor that reads (the
#: vehicle looking along its way, the walker looking ahead of itself), by its
#: id, and each measures a walker only across its own consecutive reads: a
#: vehicle reads one only while it is in its way, so one read again after a
#: gap is measured afresh -- not known yet, for a walker CARLA reports
#: standing -- not as its move over the gap (#4600).  A gap is a step since
#: the reader's last read longer than :data:`GAP_TICKS` of its tick: the
#: shortest step between its reads so far, else the world's tick
#: (:func:`_walkers_of`), so a reader's first step is judged too.  One that
#: reads every tick does not make another that reads on alternate ticks
#: measure nothing, since each learns its own step.  Two reads by one reader on
#: the same tick read the same.  Cleared when a run ends
#: (:func:`forget_walkers`); a reader not used for :data:`_READER_IDLE_S` (its
#: actor gone, or nothing in its way) is dropped, to free it: it would
#: measure afresh after that gap all the same.
_WALKERS: dict[int, WalkerVelocities] = {}
#: When each reader of :data:`_WALKERS` last read, by the reading actor's id.
_WALKERS_READ_AT: dict[int, float] = {}
#: The shortest step (s) each reader has taken between two reads, by id.
_WALKERS_STEP: dict[int, float] = {}
#: Simulated seconds after which a reader not used is dropped.
_READER_IDLE_S = 5.0


def forget_walkers() -> None:
    """Forget every walker measured (a run ended)."""
    _WALKERS.clear()
    _WALKERS_READ_AT.clear()
    _WALKERS_STEP.clear()


def _world_tick(world: "carla.World") -> float:
    """*world*'s tick (s), from its snapshot; the fixed step where it cannot
    say, or says something that is no tick (a test double)."""
    try:
        tick = float(tick_seconds(world))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return FIXED_DELTA_SECONDS
    if not is_finite(tick) or tick <= 0.0:
        return FIXED_DELTA_SECONDS
    return tick


def _walkers_of(
    reader: int, now: Optional[float], world_tick: float
) -> WalkerVelocities:
    """The walker reader of actor *reader* (:data:`_WALKERS`), made on its
    first read, at *now*.  Readers idle for :data:`_READER_IDLE_S` (or read
    after *now*: the clock went back) are dropped first.  One whose last read
    is more than :data:`GAP_TICKS` of its tick ago -- the shortest step it
    has taken between reads, or *world_tick* before it has taken one -- is
    cleared: what it measured is no tick before (#4600)."""
    found = _WALKERS.get(reader)
    if now is None:
        if found is None:
            made = WalkerVelocities(consecutive=True)
            _WALKERS[reader] = made
            return made
        return found
    at: float = now
    for key in [
        k
        for k, last in _WALKERS_READ_AT.items()
        if at - last > _READER_IDLE_S or last > at
    ]:
        _WALKERS.pop(key, None)
        _WALKERS_READ_AT.pop(key, None)
        _WALKERS_STEP.pop(key, None)
    found = _WALKERS.get(reader)
    if found is None:
        made = WalkerVelocities(consecutive=True)
        _WALKERS[reader] = made
        _WALKERS_READ_AT[reader] = at
        return made
    reads: WalkerVelocities = found
    last_read = _WALKERS_READ_AT.get(reader)
    if last_read is not None and at > last_read:
        step = at - last_read
        tick = _WALKERS_STEP.get(reader, world_tick)
        if step > GAP_TICKS * tick:
            reads.clear()
        if reader not in _WALKERS_STEP or step < _WALKERS_STEP[reader]:
            _WALKERS_STEP[reader] = step
    _WALKERS_READ_AT[reader] = at
    return reads


def _measured_velocity(
    world: "carla.World",
    actor: "carla.Actor",
    location: Optional["carla.Location"] = None,
    *,
    reader: int = -1,
) -> Vector3:
    """*actor*'s velocity: a walker's measured where it stands (*location*,
    where already read, else asked), on *world*'s simulated clock, by the
    reader of actor *reader* (:data:`_WALKERS`), any other actor's what CARLA
    reports (one that does not say what it is, too: a test double)."""
    try:
        walking = is_walker(actor)
    except AttributeError:
        walking = False
    if walking:
        now = simulated_seconds(world)
        reads = _walkers_of(reader, now, _world_tick(world))
        return reads.walker(actor, now, location)
    return Vector3.from_carla_vector3d(actor.get_velocity())


def _in_way_ahead(
    world: "carla.World",
    own: int,
    x: float,
    y: float,
    heading: float,
    kind: str,
    distance: float,
    half_width: float,
    behind: tuple[float, float, float, float],
    body_half_width: float = 0.0,
    z: Optional[float] = None,
    along: float = 0.0,
) -> int:
    """The *kind* actor other than *own* standing within *distance* ahead of
    ``(x, y)`` facing *heading* (deg, CARLA), *half_width* across -- one piece
    of a path looked along (traffic.final_approach) -- or ``-1``.  One behind
    *behind* -- ``(x, y, heading_deg, back_m)``: the vehicle's own centre,
    heading and how far behind its centre counts as behind it -- does not
    count: a
    path's first piece, from where the vehicle stands to the route's next
    point, may run off sideways.  A walker walking away from the piece, off
    the vehicle's own *body_half_width*, does not count either: it is leaving
    the way (pedestrian_66, walking off the corner vehicle_56 turned round).
    Only on *own*'s level of road, its origin at height *z* *along* m back
    along the path (:func:`~..utils.clearance.first_box_in_way`)."""
    from ..utils.clearance import first_box_in_way  # noqa: PLC0415

    try:
        found = first_box_in_way(
            world, own, x, y, heading, kind, distance, half_width, z=z, along=along
        )
    except (AttributeError, RuntimeError):
        return -1
    if found is None:
        return -1
    bx, by, bheading, rear = behind
    yaw = math.radians(bheading)
    if (found.x - bx) * math.cos(yaw) + (found.y - by) * math.sin(yaw) < -rear:
        return -1
    if kind == "walker" and abs(found.side) > body_half_width:
        across = 0.0
        try:
            other = world.get_actor(int(found.id))
            if other is not None:
                # Measured, not reported: a walker on its controller reports
                # standing while it walks off the way (#929).
                velocity = _measured_velocity(world, other, reader=int(own))
                across = -float(velocity.x) * math.sin(math.radians(heading)) + float(
                    velocity.y
                ) * math.cos(math.radians(heading))
        except (AttributeError, RuntimeError):
            across = 0.0
        if across * found.side > 0.0 and abs(across) >= _LEAVING_MPS:
            return -1
    return int(found.id)


def _vehicle_before_walker(walker: "carla.Actor") -> bool:
    """Whether a vehicle's outline stands within 1.5 m (and a second's walk)
    ahead of *walker*, the way it faces, across its width and 0.2 m: one it
    would walk (or ride) into.  Its speed is measured, not reported
    (:func:`_measured_velocity`): on its controller it reports standing."""
    from ..utils.clearance import first_box_in_way  # noqa: PLC0415

    try:
        world = walker.get_world()
        transform = walker.get_transform()
        velocity = _measured_velocity(
            world, walker, transform.location, reader=int(walker.id)
        )
        extent = walker.bounding_box.extent
        reach = 1.5 + math.hypot(float(velocity.x), float(velocity.y)) + float(extent.x)
        found = first_box_in_way(
            world,
            int(walker.id),
            transform.location.x,
            transform.location.y,
            transform.rotation.yaw,
            "vehicle",
            reach,
            float(extent.y) + 0.2,
            z=float(transform.location.z),
        )
    except (AttributeError, RuntimeError):
        return False
    return found is not None


def _spread(distances: list[float]) -> list[float]:
    """Sorted *distances* less those within a centimetre of the one before:
    a plan's points apart, so no segment of it has no length."""
    out: list[float] = []
    for distance in distances:
        if out and distance - out[-1] < 0.01:
            continue
        out.append(distance)
    return out


def rear_axle_track(
    resolved: ResolvedTrajectory,
    rig_offset: float,
    start_heading_deg: Optional[float] = None,
) -> "_SmoothPath":
    """The track a rear axle *rig_offset* m (negative: behind) from the origin
    runs along while the origin keeps to *resolved*, for
    :func:`rear_axle_pose`: from behind its start on the path's first
    tangent, or on *start_heading_deg* (deg, CARLA's yaw), the heading the
    vehicle really has there, where given.  On a closed path, with no
    *start_heading_deg*, from where the axle is at the end of a lap, so
    that its track runs on across the seam (#3323); the track still runs
    over *resolved*'s points, the closing one included, so its length is
    *resolved*'s."""
    from ._path_crossing import _SmoothPath  # noqa: PLC0415

    return _SmoothPath(
        [(float(x), float(y)) for x, y in zip(resolved.xs, resolved.ys)],
        -rig_offset,
        start_heading_deg,
        lap=resolved.closed and start_heading_deg is None,
    )


def rear_axle_pose(
    track: "_SmoothPath",
    rig_offset: float,
    distance: float,
    sample: TrajectorySample,
) -> "_Pose":
    """The controller's pose of a vehicle whose origin is *distance* m along
    its path, at *sample*: its rig's, the rear axle *rig_offset* m (negative:
    behind) from the origin, on its own *track* (:func:`rear_axle_track`),
    heading from the axle to the origin; the origin's own pose for no
    offset.  A ``FOLLOW`` run's plan (:meth:`TrajectoryRun._rig_pose`) and
    :class:`~autoware_carla_scenario.traffic.final_approach.FinalApproach`'s
    are posed so, for a :class:`~autoware_carla_scenario.driver.control.TrajectoryFollower`
    given the rear axle's pose (``to_local_pose(transform, rig_offset)``)."""
    from carla_driver_interface.geometry import Pose  # noqa: PLC0415

    if rig_offset == 0.0:
        return Pose.from_xyz_yaw(
            sample.x, -sample.y, sample.z, -math.radians(sample.yaw)
        )
    if track.length <= 0.0 or (len(track.points) < 3 and not track.has_start_heading):
        yaw = math.radians(sample.yaw)
        hx, hy = math.cos(yaw), math.sin(yaw)
    else:
        _x, _y, hx, hy = track.body_pose(min(max(distance, 0.0), track.length))
    x = sample.x + rig_offset * hx
    y = sample.y + rig_offset * hy
    return Pose.from_xyz_yaw(x, -y, sample.z, -math.atan2(hy, hx))


def _stamped_plan(
    resolved: ResolvedTrajectory,
    distances: list[float],
    stamps: list[float],
    rig_pose: "Callable[[float, TrajectorySample], _Pose]",
) -> "_Plan":
    """The controller's plan: the point *distances* along *resolved*, each at
    its scenario-time stamp (s) in *stamps*, one microsecond after the one
    before where they would not run forward, posed by *rig_pose*."""
    from carla_driver_interface.geometry import Trajectory as Plan  # noqa: PLC0415

    plan = Plan.empty()
    previous_us: Optional[int] = None
    for distance, stamp in zip(distances, stamps):
        sample = resolved.at_distance(distance)
        stamp_us = int(round(stamp * 1e6))
        if previous_us is not None and stamp_us <= previous_us:
            stamp_us = previous_us + 1
        plan.append(stamp_us, rig_pose(distance, sample))
        previous_us = stamp_us
    return plan


def _check_profile(
    initial_speed: Optional[float],
    acceleration: Optional[float],
    timed: bool,
    gated: bool,
    name: str,
) -> None:
    """Refuse a speed profile :class:`TrajectoryRun` could not follow: a
    number out of range, an acceleration on a run that times or gates its
    vertices (whose pace is not a speed), an initial speed with no
    acceleration to ramp from it.

    Raises:
        ValueError: As :class:`TrajectoryRun` says.
    """
    if initial_speed is not None:
        start: float = initial_speed
        if isinstance(start, bool) or not is_finite(start) or start < 0.0:
            raise ValueError(
                f"initial_speed must be finite and not negative, not {shown(start)}"
            )
    if acceleration is None:
        if initial_speed is not None:
            raise ValueError(
                "initial_speed is where an acceleration ramps from; give "
                "acceleration too, or leave initial_speed out"
            )
        return
    rate: float = acceleration
    if isinstance(rate, bool) or not is_finite(rate) or rate <= 0.0:
        raise ValueError(f"acceleration must be finite and positive, not {shown(rate)}")
    if timed:
        raise ValueError(
            f"{name!r} is paced by its vertex times (a time reference); an "
            "acceleration ramps a speed, so pass time_reference=None"
        )
    if gated:
        raise ValueError(
            f"{name!r} has waypoint conditions, which a speed profile does "
            "not pace; an acceleration needs a path with none"
        )


def _gate_at(timeline: DepartureTimeline, k: int) -> BaseCondition:
    """The condition vertex number *k* waits for, which it has."""
    condition = timeline.vertex(k).gate
    assert condition is not None
    return condition


def _approach_m(speed: float, tolerance: float) -> float:
    """From how far off (m) a ``FOLLOW`` entity looks at the vertex it may wait at.

    What stopping from *speed* at :data:`_GATE_DECELERATION_MPS2` takes, plus
    a second at that speed (the controller reads its plan a second ahead) and
    the arrival band.
    """
    return speed * speed / (2.0 * _GATE_DECELERATION_MPS2) + speed + tolerance


def _brake_to(stop: float, distances: list[float], stamps: list[float]) -> list[float]:
    """*stamps* slowed so the plan comes to rest at *stop*.

    Each step takes at least as long as braking at
    :data:`_GATE_DECELERATION_MPS2` towards *stop* would: the speed cap at a
    point *d* short of the stop is ``sqrt(2 * a * d)``, and a step between two
    caps takes ``2 * length / (v0 + v1)``.  The first stamp stays where it was.
    """
    caps = [
        math.sqrt(2.0 * _GATE_DECELERATION_MPS2 * max(0.0, stop - distance))
        for distance in distances
    ]
    out = stamps[:1]
    for index in range(1, len(stamps)):
        length = distances[index] - distances[index - 1]
        given = stamps[index] - stamps[index - 1]
        both = caps[index - 1] + caps[index]
        braking = 2.0 * length / both if both > 1e-9 else given
        out.append(out[-1] + max(given, braking))
    return out


def _assign(owner: object, actor: "carla.Actor", path: ResolvedTrajectory) -> None:
    """Assign *path* to the entity of *owner*, a run moving *actor* along it
    (:func:`~..coordinate.assigned_route.assign_route`); nothing for an actor
    with no id to tell it by (a test double)."""
    actor_id = getattr(actor, "id", None)
    name = getattr(owner, "_entity_name", None)
    if not isinstance(actor_id, int) or isinstance(actor_id, bool) or name is None:
        return
    assign_route(str(name), actor_id, path, owner)


class _ReferenceMissing(Exception):
    """A relative vertex's reference entity is not in the world."""

    name: str

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


class _TrajectoryEnd(BaseCondition):
    """Satisfied once the action it watches has reached the end of its trajectory."""

    _action: TrajectoryRun

    def __init__(self, action: TrajectoryRun, label: str) -> None:
        super().__init__(label=f"{label}_end")
        self._action = action

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        if not self._action.finished:
            return None
        return ScenarioResult(
            passed=True,
            message=f"{self._action.trajectory.name!r} followed to its end",
            elapsed_seconds=elapsed,
        )


# ---------------------------------------------------------------------------
# Actuation
# ---------------------------------------------------------------------------


def _is_walker(actor: "carla.Actor") -> bool:
    # A type id read once, and "" for an actor without one (a test double).
    try:
        type_id = actor.type_id
    except AttributeError:
        type_id = ""
    return str(type_id).startswith("walker.")


def _as_walker(actor: "carla.Actor") -> "carla.Walker":
    """*actor* as the walker a ``WalkerControl`` is applied to (:func:`~autoware_carla_scenario.utils.vehicles.as_vehicle`)."""
    return cast("carla.Walker", actor)


def _entity_actor(name: str) -> Optional["carla.Actor"]:
    """The actor of the entity *name* names, a vehicle first, or ``None``.

    What ``getattr(find_entity_by_role_name(name), "actor", None)`` read,
    looked up by kind (docs/typecheck.md).
    """
    vehicle = find_vehicle_entity(name)
    if vehicle is not None:
        driven: BackendDriven = vehicle
        # BackendDriven declares no actor, the entities it is mixed into do.
        return cast("Optional[carla.Actor]", getattr(driven, "actor", None))
    pedestrian = find_pedestrian_entity(name)
    if pedestrian is None:
        return None
    walker: PedestrianEntity = pedestrian
    if hasattr(walker, "actor"):
        return walker.actor
    return None


def _gaps_settled(
    trajectory: Trajectory,
    actor: "carla.Actor",
    world: "carla.World",
    reference: Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose],
) -> Trajectory:
    """*trajectory* with each route vertex written by its ``gap`` settled
    for *actor*'s box (:func:`~..trajectory.gap.settle_gap_in_run`); as it
    is when it has none.

    Raises:
        ValueError: When a gap's reference has no box, or is not in the
            scene (:class:`_ReferenceMissing` for the latter).
    """
    import dataclasses  # noqa: PLC0415

    from ..conditions.entity_existence import ReferenceAbsentError  # noqa: PLC0415
    from ..trajectory.gap import actor_box, has_gap, settle_gap_in_run  # noqa: PLC0415

    if not any(has_gap(vertex.position) for vertex in trajectory.vertices):
        return trajectory
    box = actor_box(actor)
    vertices = []
    for vertex in trajectory.vertices:
        if not has_gap(vertex.position):
            vertices.append(vertex)
            continue
        try:
            position = settle_gap_in_run(vertex.position, reference, box, world)
        except ReferenceAbsentError as exc:
            raise _ReferenceMissing(str(exc)) from exc
        vertices.append(dataclasses.replace(vertex, position=position))
    return Trajectory(trajectory.name, vertices, trajectory.closed)


def _resolve_in_world(
    trajectory: Trajectory,
    world: "carla.World",
    reference: Callable[[Optional[Union[EntityRole, str]]], CarlaWorldPose],
    speed: Optional[float] = None,
) -> ResolvedTrajectory:
    """*trajectory* in CARLA world coordinates, on the road of *world*'s map;
    a lane shift drawn for *speed* (m/s).

    Imports :mod:`~autoware_carla_scenario.trajectory.resolve` (lanelet2)
    here, as it always has: only a run that follows a trajectory loads it.
    """
    from ..trajectory.resolve import resolve_trajectory, road_height  # noqa: PLC0415

    return resolve_trajectory(
        trajectory, road_height(world), reference=reference, speed=speed
    )


def _walker_speed(speed_mps: float) -> float:
    """The ``WalkerControl`` speed for *speed_mps*, capped at what CARLA can walk.

    Capped here rather than left to warn: the command is re-sent every tick,
    and a recording of someone jogging would otherwise log on every one.
    """
    return walker_control_speed(speed_mps)


def _place(actor: "carla.Actor", sample: TrajectorySample, walker: bool) -> float:
    """Put *actor* at *sample*, moving with the sample's velocity; the z its
    origin was put at.

    The velocity goes with the pose so that what reads the actor's speed -- a
    speed condition, the recorder, a TrafficManager car behind it -- sees the
    trajectory's, and so that the tick the world then takes carries the actor
    towards where the next sample will put it rather than leaving it parked.
    A walker's origin is at its middle, so it is raised by half its height.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    lift = float(actor.bounding_box.extent.z) if walker else 0.0
    put_z = sample.z + lift
    actor.set_transform(
        carla.Transform(
            carla.Location(x=sample.x, y=sample.y, z=put_z),
            carla.Rotation(yaw=sample.yaw),
        )
    )
    if walker:
        speed = sample.speed
        direction = (
            carla.Vector3D(sample.vx / speed, sample.vy / speed, 0.0)
            if speed > 1e-6
            else carla.Vector3D(1.0, 0.0, 0.0)
        )
        _as_walker(actor).apply_control(
            carla.WalkerControl(direction=direction, speed=_walker_speed(speed))
        )
        return put_z
    actor.set_target_velocity(carla.Vector3D(sample.vx, sample.vy, 0.0))
    actor.set_target_angular_velocity(carla.Vector3D(0.0, 0.0, sample.yaw_rate))
    return put_z


def _stop(
    actor: "carla.Actor",
    walker: bool,
    placed: bool,
    steer: float = 0.0,
    throttle: float = 0.0,
    brake: float = 1.0,
) -> None:
    """Stop *actor*: a walker stood still, a vehicle put on the brake (at
    *throttle* and *brake*, none and full by default), its wheel at *steer*.

    Only a vehicle the run *placed* (``POSITION`` mode, moved kinematically)
    has its velocity zeroed as well.  A ``FOLLOW`` vehicle's motion is its
    own: zeroing its physics velocity stopped it in one tick, a deceleration
    of 16 g from 8 m/s (#4326), so it is braked, and slows on its brakes.
    """
    import typesafe_carla.carla as carla  # noqa: PLC0415

    if walker:
        _as_walker(actor).apply_control(
            carla.WalkerControl(direction=carla.Vector3D(1.0, 0.0, 0.0), speed=0.0)
        )
        return
    if placed:
        actor.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
    _brake(actor, steer, throttle, brake)


def _brake(
    actor: "carla.Actor", steer: float = 0.0, throttle: float = 0.0, brake: float = 1.0
) -> None:
    """Put the vehicle *actor* on the brake: *throttle* (none by default) and
    *brake* (full by default), its wheel at *steer*."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    as_vehicle(actor).apply_control(
        carla.VehicleControl(throttle=throttle, brake=brake, steer=steer)
    )
