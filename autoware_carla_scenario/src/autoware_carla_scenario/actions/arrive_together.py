"""Arrive Together: time a road user to reach its point when another reaches its own.

A crossing car that has to be at the conflict point of a junction exactly when
the ego is (a Euro NCAP crossing test), a pedestrian who must step in front of
the ego at a set place however fast the ego approaches: what happens is fixed
by *where* each of them is at one moment, not by when the scenario started.
An :class:`ArriveTogetherAction` takes over the longitudinal progress of an
entity driven along a path (a ``RoutingAction`` in ``follow`` or ``position``
mode) and, every tick, retimes that path run so the entity reaches its point
at the moment its *partner* is predicted to reach the partner's -- predicted
from the partner's actual progress, so a partner that speeds up or slows down
is followed.  Optionally it arrives at a final speed, held constant for a last
stretch (the steady state) during which the partner is no longer watched:
Euro NCAP's "assuming no system reaction" -- an ego braking after that point
does not slow the target down.
"""

from __future__ import annotations

import enum
import logging
import math
from typing import TYPE_CHECKING, Optional, Union

from ..action_state import ActionState
from ..conditions.base import BaseCondition, ScenarioResult, find_actor_by_role_name
from ..constants import EGO_ROLE_NAME, tick_seconds, tick_seconds_or_fixed
from ..control_domain import ControlDomain
from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ..entity_role import EntityRole, canonical_role_name
from ..enum_settings import enum_setting
from ..kinematics import Vector3
from ..kinematics.walker_motion import WalkerVelocities, simulated_seconds
from ..trajectory.model import (
    MapPose,
    RelativeLanePose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
    TrajectoryVertex,
)
from ._arrival_plan import (
    ARRIVAL_SLACK_M,
    FINAL_SPEED_SLACK_MPS,
    FINAL_SPEED_SLACK_TICKS,
    ArrivalPlan,
    plan_arrival,
    trim_rate,
    trimmed_steady_speed,
)
from ._path_crossing import (
    MIN_CROSSING_SINE,
    PathCrossing,
    find_crossing,
    find_reference_meeting,
    meeting_offset,
    point_along,
)
from ._speed_profile import SpeedRamp
from .base import BaseAction, TickTiming, control_holding
from ..number_settings import is_finite
from ..value_text import shown

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["ArrivalStart", "ArriveTogetherAction", "MeetingPoint"]

#: Below this speed (m/s) the partner is standing: it has no time of arrival,
#: and the entity's pace is left as it is until it moves.
PARTNER_STANDSTILL_MPS = 0.1
#: A point further than this (m) from the entity's path is warned about: the
#: entity arrives where the point projects onto its path.
OFF_PATH_WARN_M = 3.0
#: Bisection steps of :func:`_time_to_cover`: 60 halvings take any interval
#: of time to well below a microsecond.
_BISECTIONS = 60
#: How long (s) a plan has to stay short of the point before that is warned
#: about: a ramp's start falls on a tick, which a plan corrects on the next.
UNREACHABLE_WARN_S = 1.0
#: How far (m) the straight line a partner driven along no path is taken to
#: follow reaches ahead of it (``meet="paths_cross"`` or ``"reference_points"``).
PARTNER_RAY_M = 300.0
#: Over how long (s) the partner's measured speed is averaged for its time
#: of arrival: a speed read once a tick carries the simulator's noise, which
#: a plan made from it every tick would chase.
PARTNER_SPEED_WINDOW_S = 0.5
#: The least span (s) of that window over which the partner's speed is read
#: from its progress towards its point rather than from its velocity.
PARTNER_PROGRESS_MIN_S = 0.2
#: How far (a fraction) the speed read from the partner's progress may be off
#: the mean of its velocity readings before it is distrusted (a jump in the
#: measured distance, such as a projection onto the route skipping ahead).
PARTNER_PROGRESS_MAX_GAP = 0.2
#: How late or early (in ticks) the plan in force may predict the entity's
#: arrival before it is made again: inside this dead band it is kept, so
#: noise in the partner's time of arrival does not jerk the entity about.
ARRIVAL_DEAD_BAND_TICKS = 0.5
#: The least dead band (s), for a world that reports no tick.
ARRIVAL_DEAD_BAND_MIN_S = 1e-3
#: How many ticks into the steady state the last ramp to the final speed may
#: end (``overrun`` of :func:`~._arrival_plan.plan_arrival`): an entity a
#: little ahead of a ramp at its limit then waits a moment, rather than
#: braking and ramping back up.
RAMP_OVERRUN_TICKS = 2.0
#: How far (a fraction of it) the speed held through the steady state may be
#: off the final speed so the entity arrives exactly when its partner is then
#: predicted to: the plan before it is kept inside a dead band, so the steady
#: state begins up to half a tick (and the ramp's overrun) early or late, an
#: error the final speed held exactly would carry to the point.  1 % over a
#: 4 s steady state absorbs 0.04 s; at 40 km/h it is 0.4 km/h.
STEADY_TRIM_FRACTION = 0.01
#: Over how long (s) the steady state's speed changes to its trimmed value
#: (at most at the limit rate; at once at the limit for a final speed not yet
#: reached): gently, not as a step.
STEADY_TRIM_SETTLE_S = 0.5


class MeetingPoint(enum.Enum):
    """Where an :class:`ArriveTogetherAction`'s two points are."""

    #: Where the action's ``position`` and ``partner_position`` say.
    POSITIONS = "positions"
    #: Where the partner's path first crosses the entity's, found as the run
    #: begins (see :class:`ArriveTogetherAction`).
    PATHS_CROSS = "paths_cross"
    #: Where a point on the partner's body meets a point on the entity's,
    #: each body on its path, found as the run begins (see
    #: :class:`ArriveTogetherAction`).
    REFERENCE_POINTS = "reference_points"


class ArrivalStart(enum.Enum):
    """How an :class:`ArriveTogetherAction` changes its entity's speed to the
    final speed (see ``start``)."""

    #: At the gentlest constant rate that arrives on time, from now.
    GENTLE = "gentle"
    #: Keep the speed (stand, from rest), then change to the final speed at
    #: the full rate at the latest moment that still arrives on time: a Euro
    #: NCAP target launched at its run-up acceleration.
    HOLD = "hold"


class _Outcome:
    """Whether the action's run is over, shared with the condition that
    ends it."""

    done: bool

    def __init__(self) -> None:
        self.done = False


class _Over(BaseCondition):
    """The *until* of an :class:`ArriveTogetherAction`: holds once its run is
    over (:class:`_Outcome`)."""

    _outcome: _Outcome

    def __init__(self, outcome: _Outcome, *, label: str) -> None:
        super().__init__(label=label)
        self._outcome = outcome

    def check(self, world: "carla.World", elapsed: float) -> Optional[ScenarioResult]:
        """A result once the run is over."""
        if not self._outcome.done:
            waiting: Optional[ScenarioResult] = None
            return waiting
        return ScenarioResult(
            passed=True, message=f"{self.label}: over", elapsed_seconds=elapsed
        )


def _finite(name: str, value: Optional[float], *, minimum: float, strict: bool) -> None:
    """Refuse *value* (unless ``None``) if a boolean, not finite, or below
    *minimum* (at or below it, *strict*)."""
    if value is None:
        return
    number: float = value
    if isinstance(number, bool) or not is_finite(number):
        raise ValueError(f"{name} must be a finite number, not {shown(number)}")
    if strict and number <= minimum:
        raise ValueError(f"{name} must be above {minimum}, not {number!r}")
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}, not {number!r}")


def _body_reference(
    name: str, value: Optional[tuple[float, float]]
) -> tuple[float, float]:
    """*value* as a body-frame point ``(x, y)`` of finite numbers (``None``:
    the origin), else ``ValueError``."""
    if value is None:
        return (0.0, 0.0)
    point: tuple[float, float] = value
    if len(point) != 2:
        raise ValueError(f"{name} must be a point (x, y), not {point!r}")
    x, y = point
    _finite(f"{name} x", x, minimum=-math.inf, strict=False)
    _finite(f"{name} y", y, minimum=-math.inf, strict=False)
    return (float(x), float(y))


def _given(*values: Optional[float]) -> int:
    """How many of *values* are given (not ``None``)."""
    count = 0
    for value in values:
        if value is not None:
            count += 1
    return count


class ArriveTogetherAction(BaseAction):
    """Retime an entity's path run so it reaches its point when its partner
    reaches its own.

    **What it controls.**  The entity is driven along a path by a
    ``RoutingAction`` in ``follow`` or ``position`` mode whose route has no
    waypoint times or conditions; this action changes only how fast that run
    goes (as a :class:`~.follow_speed.FollowSpeedAction` does), never where:
    no routing or lateral change.  It claims no control domain, so it
    conflicts with nothing, and nothing is handed back to traffic.  An entity
    no such run drives is waited for (said once); if its run ends before it
    arrives, the action ends, saying so.  A repeating action (``once=False``)
    starts each run afresh: it places its points and plans again (#2870).

    **The two points.**  With ``meet=MeetingPoint.POSITIONS`` (default),
    *position* (the entity's) and *partner_position* (the partner's), any
    position a trajectory vertex takes -- a route pose, a Lanelet2 pose, a
    CARLA world pose -- placed once, when the action fires (a route pose
    without an anchor against the ego then).  The entity's point is where
    *position* projects onto its path.

    With ``meet=MeetingPoint.PATHS_CROSS`` the action finds them itself, on
    its first tick with both the entity's run under way and the partner in
    the scene: the point ``C`` where the partner's path -- the ego's: the
    scenario route's reference line from where the ego is; another entity's:
    the path its own path run drives it along; else the straight line ahead
    of it -- first crosses the entity's path ahead of both (where they never
    cross, their closest approach, warned about).  Then:

    * the partner's point is *partner_reference_ahead_m* before ``C`` along
      its path: its reference point (its front bumper, half its length ahead
      of its origin) reaches ``C`` as it arrives;
    * the entity's point is ``C`` moved ``u = across_partner_m / sin θ``
      along its own path, θ the angle from the partner's heading to the
      entity's at ``C`` (positive towards the partner's left; ``|sin θ|`` is
      taken as at least 0.2), so that it lies *across_partner_m* to the
      partner's left measured square to the partner's heading -- Euro NCAP's
      impact location ``(p / 100 - 0.5) * vut_width`` -- and then
      *actor_reference_ahead_m* back along it, so that the entity's own
      reference point (a bicycle's front wheel) is the one that gets there.

    These straight offsets are exact for straight paths crossing square; on
    a curved partner path (a turning VUT) the partner's front is not
    *partner_reference_ahead_m* before ``C`` along its path, and an oblique
    crossing puts the partner ``u cos θ`` off.  With
    ``meet=MeetingPoint.REFERENCE_POINTS`` the action meets by points on the
    two bodies instead: *partner_reference* and *actor_reference*, each
    ``(x, y)`` in its body's frame (x forward from its origin, y to its
    left; ``(0, 0)`` by default).  On the same first tick it finds the
    partner's path distance ``s_p*`` and the entity's ``s_a*`` at which the
    partner's reference point -- the partner posed at ``s_p*`` on its path,
    heading the path's tangent there (a driven car short of it by its slip
    angle, :func:`~._path_crossing.find_reference_meeting`; one a
    ``POSITION`` run places, on it) -- lies on the entity's, posed likewise
    at ``s_a*``: ``partner_ref(s_p) == actor_ref(s_a)``, the first such
    meeting along the partner's path, ahead of both
    (:func:`~._path_crossing.find_reference_meeting`: the two reference
    curves crossed, then refined by Newton's method; where they never meet,
    where they come closest, warned about).  The two points are the bodies'
    origins there, so the partner reaching ``s_p*`` as the entity reaches
    ``s_a*`` puts the two reference points together -- Euro NCAP's impact
    of a point on the VUT's front (a fraction of its width) on a point of
    the target (a car's front corner, a pedestrian's hip, a bicycle's front
    wheel) with the VUT's heading at that moment.

    **Every tick until the steady state.**  The partner's time of arrival is
    the distance it has left to its point over its measured speed.  The
    distance is measured along the scenario route (route s) for the ego when
    the scenario has a route; along the path its path run drives it along,
    for an entity one drives; else in a straight line (negative once the
    point is behind it).  A partner standing (below 0.1 m/s) has no time of
    arrival: the entity's pace is left as it is until it moves.  The entity's
    own distance is along its path, its speed its run's pace.  Then the pace
    is planned to cover that distance in that time within
    *max_acceleration_mps2*, *max_deceleration_mps2* and *max_speed_ms*
    (:func:`~._arrival_plan.plan_arrival`: with a final speed, one ramp to it
    at the gentlest rate that arrives on time, then constant; when that
    cannot be, ramps at the limits about a cruise speed), and the run is
    retimed to its first ramp -- which may start between two ticks (a ramp
    at the limit started at exactly the moment the closed form gives, see
    :mod:`._arrival_plan`).  Re-planned every tick, the plan closes the
    loop on the partner's actual progress.

    **Lead.**  With *lead_time_s* the entity is due that long before its
    partner (negative: after it), in time, not distance; see
    ``docs/trajectory.md``.

    **Stability.**  The partner's speed is read from its progress over the
    last :data:`PARTNER_SPEED_WINDOW_S` seconds (:meth:`_average_speed`),
    and the plan in force is kept --
    not made again -- while it still predicts the entity's arrival within
    half a tick of the partner's (:data:`ARRIVAL_DEAD_BAND_TICKS`), it ends
    at the final speed (when there is one) and nothing else has retimed the
    run.  A plan made again on every reading would answer the noise in a
    measured speed with a brake and a ramp the limits cannot undo in time
    (an entity ahead is slowed gently; one behind cannot go beyond its
    limit), always arriving late.  A ``HOLD`` plan not launched yet is made
    again all the same: that only moves the launch.

    **Start.**  With ``start=ArrivalStart.HOLD`` and a final speed the
    entity keeps its speed -- stands, from rest -- and changes to the final
    speed at the full rate (*max_acceleration_mps2* up,
    *max_deceleration_mps2* down) at the latest moment that arrives on time;
    with ``GENTLE`` (default) it ramps at the gentlest rate that does, from
    now.  Placed exactly its run-up and steady state before its point, a
    Euro NCAP target launches the same way either way; ``HOLD`` keeps the
    run-up acceleration wherever it stands.

    **Final speed and steady state.**  The final speed is *final_speed_ms*,
    or the partner's speed plus *final_speed_delta_ms*, or times
    *final_speed_factor* (read every tick until the steady state, then
    kept), clamped to ``[0, max_speed_ms]``.  With *steady_state_time_s*
    the steady state begins once the partner's time of arrival is that short;
    with *steady_state_distance_m*, once the entity is that near its point.
    The plan before it aims at where and when the steady state begins (the
    point less the final speed held for the steady state's time, or its
    distance).  From then on the entity is retimed once to its final speed
    (at the limit rate, if it is not there already) and holds it to its
    point whatever its partner does -- the final speed trimmed by at most
    :data:`STEADY_TRIM_FRACTION`, changed to over
    :data:`STEADY_TRIM_SETTLE_S`, so it arrives exactly when its partner is
    then predicted to (the dead band above leaves the steady state's start
    a fraction of a tick off; :func:`~._arrival_plan.trimmed_steady_speed`).

    **End.**  The run is over when the entity reaches its point: within
    *tolerance_m* of it along its path, or past it.  Its path run goes on at
    the pace it was left at.  It is also over, with a warning, when the
    partner reaches its point (within *partner_tolerance_m*, or past it)
    before the steady state begins and before the entity arrives (with a
    negative *lead_time_s*, once the entity is due too), and when the
    entity's run cannot be retimed.  A plan the limits cannot meet --
    too far for the time, too near, ramps that do not fit -- is flown at the
    limits, best effort, warned about once it has been short for a
    second; so is a final speed the ramp to it at the full rate does not
    reach by its point, even where the entity still arrives on time (the
    warning names the final speed and the speed it arrives at instead).
    It is judged by the distance left: the ramp runs at the limit to the
    point (on through a steady state, too), so only a final speed it does
    not reach by the point -- not merely by the due time, or where the
    steady state begins -- is warned about; a steady state begun still
    short of it is checked as it begins.  Every other miss is warned about
    as the run ends (:meth:`_judge_arrival`, #4513), judged by the speed the
    run is paced at where it passes its point: a ramp that fits in the time
    but leaves the entity within the arrival slack of its point (still a
    little fast on a final speed of 0, say), a plan floored at
    *min_speed_ms* that arrives early and above its final speed, a run
    shorter than the second; not one within the slack of the ramp at the
    limit in a tick, 0.1 m/s, or (with a steady state) its 1 % trim.

    **Least speed.**  With *min_speed_ms* the pace planned never drops below
    it: an entity that would be due late still speeds up (to *max_speed_ms*),
    but one that would be early holds *min_speed_ms* and arrives early,
    still at its final speed (its last ramp to it, at the full rate, placed
    by the distance left, not the time: :func:`~._arrival_plan.plan_arrival`),
    said once -- for a road user the test gives a speed it does not give up
    to wait for the partner (a car approaching behind the ego, which the ego
    has to yield to when it comes early).  A final speed from the partner's
    (*final_speed_delta_ms*, *final_speed_factor*) is raised to it, and the
    steady state's trim does not go below it.  Early, its steady state still
    begins: by *steady_state_time_s*, once it is that long at its final speed
    from its point (``left <= final x steady_state_time_s``), not only once
    its partner's time of arrival is; it then holds the final speed
    untrimmed.  It bounds only what the plan
    asks for: an entity slower than it -- spawned at rest, or slowed by
    something else -- is never slowed further, and is brought up to it as
    the plan ramps (with ``start=GENTLE`` from rest, at the gentle rate to
    the final speed; with ``HOLD``, at the full rate at the latest moment);
    spawned at *min_speed_ms* or above, it is never below it.  The pace is
    also left as it is while the partner stands.

    *max_acceleration_mps2*, *max_deceleration_mps2* and *max_speed_ms* are
    this framework's: the plan needs limits, which the speeds and positions
    alone do not give.

    Args:
        entity_name: ``role_name`` of the entity to time.
        position: Its point (``meet=POSITIONS``).
        partner_position: The partner's point (``meet=POSITIONS``).
        partner: ``role_name`` of the partner; ``None`` (default) is the ego.
        meet: Where the points are: given, or where the paths cross.
        final_speed_ms: The speed (m/s) to arrive at.
        final_speed_delta_ms: Or the partner's speed plus this (m/s).
        final_speed_factor: Or the partner's speed times this.
        steady_state_time_s: The final speed held for this long (s) before
            arriving; needs a final speed.
        steady_state_distance_m: Or for this far (m) before arriving.
        lead_time_s: Arrive this long (s) before the partner reaches its
            point (negative: after it); 0 (default): together.
        tolerance_m: How near (m) its point, along its path, counts as
            arrived; 0 (default): on reaching it.
        partner_tolerance_m: How near (m) its point counts as the partner
            having arrived; 0 (default): on reaching it.
        max_acceleration_mps2: The most the entity's speed may rise (m/s²).
        max_deceleration_mps2: The most it may fall (m/s²).
        max_speed_ms: The most it may be (m/s).
        min_speed_ms: The least pace (m/s) the plan asks for: early, it
            holds this and arrives early, at its final speed; ``None``
            (default): any, down to a standstill.
        start: How it changes to the final speed: gently from now, or held
            then at the full rate at the latest moment.
        partner_reference_ahead_m: ``meet=PATHS_CROSS``: the partner's
            reference point this far (m) ahead of its origin.
        across_partner_m: ``meet=PATHS_CROSS``: the entity's point this far
            (m) to the partner's left of the crossing (negative: right).
        actor_reference_ahead_m: ``meet=PATHS_CROSS``: the entity's
            reference point this far (m) ahead of its origin.
        partner_reference: ``meet=REFERENCE_POINTS``: the partner's
            reference point, ``(x, y)`` m in its body frame (x forward, y
            left); ``None``: its origin.
        actor_reference: ``meet=REFERENCE_POINTS``: the entity's, likewise.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase (``PRE_TICK`` or ``POST_TICK``).
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.

    Raises:
        ValueError: With ``meet=POSITIONS`` and a point missing; with more
            than one final speed, or both steady states; with a steady state
            and no final speed; with a number out of range (a speed,
            factor, steady state, limit or tolerance negative or, where it
            has to be, not positive; any not finite or a boolean), a final
            speed above *max_speed_ms*, or a *min_speed_ms* above either; with a *meet* or *start* that names
            no member.
    """

    # Declared for the static check (docs/typecheck.md).
    _entity_name: str
    _partner: str
    _meet: MeetingPoint
    # The partner's velocity, measured from its moves where it is a walker
    # (one on CARLA's controller is placed, so reports standing).
    _velocities: WalkerVelocities
    # The points, held as vertices.
    _at: Optional[TrajectoryVertex]
    _partner_at: Optional[TrajectoryVertex]
    _final_speed: Optional[float]
    _final_delta: Optional[float]
    _final_factor: Optional[float]
    _steady_time: Optional[float]
    _steady_distance: Optional[float]
    _lead_time: float
    _tolerance: float
    _partner_tolerance: float
    _max_acceleration: float
    _max_deceleration: float
    _max_speed: float
    _min_speed: float
    _start: ArrivalStart
    _partner_ahead: float
    _across: float
    _actor_ahead: float
    _partner_reference: tuple[float, float]
    _actor_reference: tuple[float, float]
    _outcome: _Outcome
    _elapsed: float
    _placed: bool
    _x: float
    _y: float
    _partner_x: float
    _partner_y: float
    _steady: bool
    _kept_final: float
    _had_run: bool
    _partner_s: Optional[float]
    _partner_target_s: Optional[float]
    _partner_reached_at: Optional[float]
    _short_since: Optional[float]
    _plan: Optional[ArrivalPlan]
    _committed: Optional[SpeedRamp]
    # The pace this action last gave the run (a plan's, or the steady
    # state's), and the final speed it aimed at then: what the speed at the
    # point is judged by on arrival.
    _flown: Optional[SpeedRamp]
    _aimed: Optional[float]
    # Whether that pace was held at min_speed_ms, early (a floored plan, or
    # a steady state begun early).
    _held_least: bool
    _speeds: list[tuple[float, float, float]]
    _said: set[str]

    def __init__(
        self,
        entity_name: Union[EntityRole, str],
        position: Optional[
            Union[
                CarlaWorldPose,
                Lanelet2Pose,
                OpenDrivePose,
                MapPose,
                RelativeLanePose,
                RouteLanePose,
                RouteOppositePose,
                RouteCrossingPose,
                RouteCrosswalkPose,
                RouteRoadsidePose,
            ]
        ] = None,
        partner_position: Optional[
            Union[
                CarlaWorldPose,
                Lanelet2Pose,
                OpenDrivePose,
                MapPose,
                RelativeLanePose,
                RouteLanePose,
                RouteOppositePose,
                RouteCrossingPose,
                RouteCrosswalkPose,
                RouteRoadsidePose,
            ]
        ] = None,
        partner: Union[EntityRole, str, None] = None,
        meet: MeetingPoint = MeetingPoint.POSITIONS,
        final_speed_ms: Optional[float] = None,
        final_speed_delta_ms: Optional[float] = None,
        final_speed_factor: Optional[float] = None,
        steady_state_time_s: Optional[float] = None,
        steady_state_distance_m: Optional[float] = None,
        lead_time_s: float = 0.0,
        tolerance_m: float = 0.0,
        partner_tolerance_m: float = 0.0,
        max_acceleration_mps2: float = 3.0,
        max_deceleration_mps2: float = 6.0,
        max_speed_ms: float = 30.0,
        start: ArrivalStart = ArrivalStart.GENTLE,
        partner_reference_ahead_m: float = 0.0,
        across_partner_m: float = 0.0,
        actor_reference_ahead_m: float = 0.0,
        partner_reference: Optional[tuple[float, float]] = None,
        actor_reference: Optional[tuple[float, float]] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        min_speed_ms: Optional[float] = None,
        label: str = "arrive_together",
        once: bool = True,
    ) -> None:
        # A name as text ("PATHS_CROSS") matched no member (#3296).
        meet = enum_setting("meet", MeetingPoint, meet)
        start = enum_setting("start", ArrivalStart, start)
        if meet is MeetingPoint.POSITIONS and (
            position is None or partner_position is None
        ):
            raise ValueError(
                f"{label}: give both position and partner_position, or "
                "meet=MeetingPoint.PATHS_CROSS (or REFERENCE_POINTS) to find "
                "them where the paths cross"
            )
        if _given(final_speed_ms, final_speed_delta_ms, final_speed_factor) > 1:
            raise ValueError(
                f"{label}: give one final speed: final_speed_ms, "
                "final_speed_delta_ms or final_speed_factor"
            )
        if steady_state_time_s is not None and steady_state_distance_m is not None:
            raise ValueError(
                f"{label}: a steady state is a time or a distance, not both"
            )
        steady = steady_state_time_s is not None or steady_state_distance_m is not None
        if (
            steady
            and _given(final_speed_ms, final_speed_delta_ms, final_speed_factor) == 0
        ):
            raise ValueError(f"{label}: a steady state holds the final speed; give one")
        _finite("final_speed_ms", final_speed_ms, minimum=0.0, strict=False)
        _finite(
            "final_speed_delta_ms",
            final_speed_delta_ms,
            minimum=-math.inf,
            strict=False,
        )
        _finite("final_speed_factor", final_speed_factor, minimum=0.0, strict=False)
        _finite("steady_state_time_s", steady_state_time_s, minimum=0.0, strict=True)
        _finite(
            "steady_state_distance_m", steady_state_distance_m, minimum=0.0, strict=True
        )
        _finite("lead_time_s", lead_time_s, minimum=-math.inf, strict=False)
        _finite("tolerance_m", tolerance_m, minimum=0.0, strict=False)
        _finite("partner_tolerance_m", partner_tolerance_m, minimum=0.0, strict=False)
        _finite(
            "max_acceleration_mps2", max_acceleration_mps2, minimum=0.0, strict=True
        )
        _finite(
            "max_deceleration_mps2", max_deceleration_mps2, minimum=0.0, strict=True
        )
        _finite("max_speed_ms", max_speed_ms, minimum=0.0, strict=True)
        _finite("min_speed_ms", min_speed_ms, minimum=0.0, strict=False)
        _finite(
            "partner_reference_ahead_m",
            partner_reference_ahead_m,
            minimum=-math.inf,
            strict=False,
        )
        _finite("across_partner_m", across_partner_m, minimum=-math.inf, strict=False)
        _finite(
            "actor_reference_ahead_m",
            actor_reference_ahead_m,
            minimum=-math.inf,
            strict=False,
        )
        partner_point = _body_reference("partner_reference", partner_reference)
        actor_point = _body_reference("actor_reference", actor_reference)
        if final_speed_ms is not None:
            final: float = final_speed_ms
            if final > max_speed_ms:
                raise ValueError(
                    f"{label}: final_speed_ms {final} is above max_speed_ms "
                    f"{max_speed_ms}"
                )
        if min_speed_ms is not None:
            least: float = min_speed_ms
            if least > max_speed_ms:
                raise ValueError(
                    f"{label}: min_speed_ms {least} is above max_speed_ms "
                    f"{max_speed_ms}"
                )
            if final_speed_ms is not None and least > final_speed_ms:
                raise ValueError(
                    f"{label}: min_speed_ms {least} is above final_speed_ms "
                    f"{final_speed_ms}"
                )
        outcome = _Outcome()
        over: BaseCondition = _Over(outcome, label=f"{label}_arrived")
        super().__init__(
            label=label,
            condition=condition,
            timing=timing,
            once=once,
            until=over,
        )
        self._entity_name = str(entity_name)
        self._partner = str(EGO_ROLE_NAME if partner is None else partner)
        self._meet = meet
        self._at = None
        if position is not None:
            self._at = TrajectoryVertex(position)
        self._partner_at = None
        if partner_position is not None:
            self._partner_at = TrajectoryVertex(partner_position)
        self._final_speed = None if final_speed_ms is None else float(final_speed_ms)
        self._final_delta = (
            None if final_speed_delta_ms is None else float(final_speed_delta_ms)
        )
        self._final_factor = (
            None if final_speed_factor is None else float(final_speed_factor)
        )
        self._steady_time = (
            None if steady_state_time_s is None else float(steady_state_time_s)
        )
        self._steady_distance = (
            None if steady_state_distance_m is None else float(steady_state_distance_m)
        )
        self._lead_time = float(lead_time_s)
        self._tolerance = float(tolerance_m)
        self._partner_tolerance = float(partner_tolerance_m)
        self._max_acceleration = float(max_acceleration_mps2)
        self._max_deceleration = float(max_deceleration_mps2)
        self._max_speed = float(max_speed_ms)
        self._min_speed = 0.0 if min_speed_ms is None else float(min_speed_ms)
        self._start = start
        self._partner_ahead = float(partner_reference_ahead_m)
        self._across = float(across_partner_m)
        self._actor_ahead = float(actor_reference_ahead_m)
        self._partner_reference = partner_point
        self._actor_reference = actor_point
        self._outcome = outcome
        self._elapsed = 0.0
        self._said = set()
        # Not consecutive, and needs not be (#4600): the partner is read on
        # every tick of the run, from its first read until the run is over or
        # steady -- looked up with find_actor_by_role_name, so one hidden
        # under the map is still read, and measured afresh by the reader's
        # check of its height -- and a new run starts over (`_forget`).
        self._velocities = WalkerVelocities()
        self._forget()

    def _forget(self) -> None:
        """Forget what a run found and decided."""
        self._outcome.done = False
        self._placed = False
        self._x = 0.0
        self._y = 0.0
        self._partner_x = 0.0
        self._partner_y = 0.0
        self._steady = False
        self._kept_final = 0.0
        self._had_run = False
        self._partner_s = None
        self._partner_target_s = None
        self._partner_reached_at = None
        self._short_since = None
        self._plan = None
        self._committed = None
        self._flown = None
        self._aimed = None
        self._held_least = False
        self._speeds = []
        self._said = set()
        self._velocities.clear()

    def reset(self) -> None:
        """Back to standby (:meth:`BaseAction.reset`), forgetting the points
        placed and the plan: the next run places and plans its own."""
        super().reset()
        self._forget()

    @property
    def partner(self) -> str:
        """``role_name`` of the partner."""
        return self._partner

    @property
    def in_steady_state(self) -> bool:
        """Whether the entity is holding its final speed to its point,
        whatever the partner does."""
        return self._steady

    def _reissues_by_default(self) -> bool:
        """Re-planned on every tick of the run."""
        return True

    def tick(self, world: "carla.World", elapsed: float) -> None:
        """Remember the scenario time, which :meth:`execute` is not given."""
        self._elapsed = elapsed
        super().tick(world, elapsed)

    # ------------------------------------------------------------------
    # The run
    # ------------------------------------------------------------------

    def _say(self, key: str, message: str, *, warn: bool = True) -> None:
        """Log *message* once a run (keyed on *key*)."""
        if key in self._said:
            return
        self._said.add(key)
        if warn:
            logger.warning("%s: %s", self.label, message)
        else:
            logger.info("%s: %s", self.label, message)

    def _finish(self, message: str, *, warn: bool = False) -> None:
        """End the run, saying why."""
        self._outcome.done = True
        if warn:
            logger.warning("%s: %s", self.label, message)
        else:
            logger.info("%s: %s", self.label, message)

    def execute(self, world: "carla.World") -> None:
        """Re-plan the entity's pace for this tick (see the class)."""
        if self._lifecycle is not ActionState.RUNNING:
            # The trigger fired: a run of its own, which places its points
            # and plans anew (a repeating action fires again after its last
            # run was over, #2870).
            self._forget()
        if self._outcome.done:
            return
        at = self._elapsed
        holder = control_holding(self._entity_name, ControlDomain.LONGITUDINAL, at)
        mine: Optional[tuple[float, float, float]] = None
        if holder is not None:
            run: BaseAction = holder
            # Against its point once placed (anywhere before: only whether
            # the run is under way is asked).
            mine = run._path_position(self._x, self._y, at)
        if holder is None or mine is None:
            if self._had_run:
                self._finish(
                    f"the path run of '{self._entity_name}' ended before it "
                    "reached its point",
                    warn=True,
                )
                return
            self._say(
                "no_run",
                f"'{self._entity_name}' is driven along no path (no routing "
                "action in follow or position mode holds its speed); waiting "
                "for one",
            )
            return
        driving: BaseAction = holder
        self._had_run = True
        if not self._placed:
            if not self._place(world, driving, at):
                return
            mine = driving._path_position(self._x, self._y, at)
            if mine is None:
                return
        assert mine is not None  # noqa: S101 -- returned above otherwise
        found: tuple[float, float, float] = mine
        left, pace, off = found
        if off > OFF_PATH_WARN_M:
            self._say(
                "off_path",
                f"its point is {off:.1f} m off the path of '{self._entity_name}'; "
                "it arrives where the point projects onto the path",
            )
        if left <= self._tolerance:
            self._finish(f"'{self._entity_name}' reached its point at t={at:.2f} s")
            self._judge_arrival(pace, at, left, tick_seconds_or_fixed(world))
            return
        if self._steady:
            return
        partner = self._partner_progress(world, at)
        if partner is None:
            self._say(
                "no_partner", f"its partner '{self._partner}' is not in the scene"
            )
            return
        partner_left, measured = partner
        partner_speed = self._average_speed(at, measured, partner_left)
        if partner_left <= self._partner_tolerance:
            if self._partner_reached_at is None:
                self._partner_reached_at = at
            reached: float = self._partner_reached_at
            # Over once the entity is due too (a negative lead: after it).
            if at - reached + 1e-9 >= -self._lead_time:
                later = f" {at - reached:.2f} s later" if at > reached else ""
                self._finish(
                    f"'{self._partner}' reached its point at t={reached:.2f} s, "
                    f"with '{self._entity_name}' still {left:.2f} m from its "
                    f"own{later}: they did not arrive together",
                    warn=left > max(self._tolerance, 1.0),
                )
                # Its run goes on at the pace it was left at: judged at the
                # point all the same.
                self._judge_arrival(
                    pace, at, left, tick_seconds_or_fixed(world), arrived=False
                )
                return
        final = self._final(partner_speed)
        if partner_speed < PARTNER_STANDSTILL_MPS:
            self._say(
                "standing",
                f"'{self._partner}' is standing, so has no time of arrival; "
                f"the pace of '{self._entity_name}' is left as it is until it "
                "moves",
                warn=False,
            )
            return
        # The entity's own time of arrival: the partner's, less the lead.
        eta = partner_left / partner_speed - self._lead_time
        if eta <= 0.0:
            # Due already (a lead longer than the partner's time left): as
            # soon as the limits allow, late.
            if "lead_late" not in self._said:
                self._say(
                    "lead_late",
                    f"'{self._entity_name}' was due at its point {-eta:.2f} s "
                    f"ago ({self._lead_time:g} s before '{self._partner}' "
                    "reaches its own); it arrives as soon as its limits allow",
                )
            eta = 0.0
        steady_time = 0.0
        steady_distance = 0.0
        if final is not None:
            kept: float = final
            # Early even at the least speed, read now: the final speed held
            # from here would reach the point more than the slack (and a
            # tick, beyond the dead band an entity on time is ahead by)
            # before it is due.  Its plan, placed by the distance, reaches
            # the final speed where the steady state begins, long before.
            early = False
            if self._min_speed > 0.0:
                margin = max(ARRIVAL_SLACK_M, kept * tick_seconds_or_fixed(world))
                early = kept * eta - left > margin
            if self._steady_time is not None:
                hold_time: float = self._steady_time
                steady_time = hold_time
                steady_distance = kept * hold_time
                if eta <= hold_time or (early and left <= steady_distance):
                    self._begin_steady(driving, pace, kept, at, eta, left, early)
                    return
            elif self._steady_distance is not None:
                hold_distance: float = self._steady_distance
                steady_distance = hold_distance
                steady_time = hold_distance / max(kept, PARTNER_STANDSTILL_MPS)
                if left <= hold_distance:
                    self._begin_steady(driving, pace, kept, at, eta, left, early)
                    return
        tick = tick_seconds(world)
        distance = left - steady_distance
        time = eta - steady_time
        overrun = 0.0
        if self._steady_time is not None:
            # Into a steady state its own due time begins: the entity's
            # arrival after it is still on time.
            overrun = min(steady_time, RAMP_OVERRUN_TICKS * tick)
        if self._keeps_plan(pace, at, distance, time, final, tick, overrun):
            return
        plan = plan_arrival(
            pace,
            distance,
            time,
            final,
            self._max_acceleration,
            self._max_deceleration,
            self._max_speed,
            tick,
            self._start is ArrivalStart.HOLD,
            overrun,
            self._min_speed,
        )
        self._plan = plan
        why = driving._retime_path(plan.target, plan.rate, at, plan.delay)
        if why:
            self._finish(
                f"the path speed of '{self._entity_name}' cannot be changed: {why}",
                warn=True,
            )
            return
        self._committed = SpeedRamp(at + plan.delay, pace, plan.target, plan.rate)
        self._flown = self._committed
        self._aimed = None if final is None else min(max(final, 0.0), self._max_speed)
        self._held_least = plan.floored
        self._watch_reach(plan, at, left, eta, pace)

    def _average_speed(self, at: float, measured: float, left: float) -> float:
        """The partner's speed (m/s) over the last
        :data:`PARTNER_SPEED_WINDOW_S` seconds: the distance it has covered
        towards its point (*left* now) over the time, once the window spans
        :data:`PARTNER_PROGRESS_MIN_S` -- its position carries none of the
        noise its velocity reading does -- else, or where that differs from
        the readings by more than :data:`PARTNER_PROGRESS_MAX_GAP` (a jump in
        the measured distance), the mean of the readings, *measured* now
        included."""
        kept: list[tuple[float, float, float]] = []
        for sample in self._speeds:
            when, _speed, _left = sample
            if at - when < PARTNER_SPEED_WINDOW_S - 1e-9 and when <= at:
                kept.append(sample)
        kept.append((at, measured, left))
        self._speeds = kept
        total = 0.0
        for sample in kept:
            _when, speed, _was = sample
            total += speed
        mean = total / len(kept)
        first_at, _first_speed, first_left = kept[0]
        span = at - first_at
        if span + 1e-9 < PARTNER_PROGRESS_MIN_S:
            return mean
        progress = (first_left - left) / span
        if progress < 0.0 or abs(progress - mean) > PARTNER_PROGRESS_MAX_GAP * max(
            mean, PARTNER_STANDSTILL_MPS
        ):
            return mean
        return progress

    def _keeps_plan(
        self,
        pace: float,
        at: float,
        distance: float,
        time: float,
        final: Optional[float],
        tick: float,
        overrun: float,
    ) -> bool:
        """Whether the plan in force still arrives on time (see the class's
        *Stability*): it covers *distance* within the dead band of *time*,
        ends at *final* (when given) by then (or *overrun* seconds after),
        and is the run's pace still."""
        committed = self._committed
        if committed is None or time <= 0.0:
            return False
        ramp: SpeedRamp = committed
        if abs(ramp.speed_at(at) - pace) > 1e-6:
            # Retimed by something else since.
            return False
        if ramp.target < PARTNER_STANDSTILL_MPS:
            return False
        if self._start is ArrivalStart.HOLD and ramp.start > at + 1e-9:
            # Still held before its launch: made again, which only moves the
            # launch (the speed stays as it is until then), so the entity
            # pulls away at the moment the latest reading gives.
            return False
        if ramp.end > at + time + overrun + 1e-9:
            return False
        if final is not None:
            wanted: float = final
            if abs(ramp.target - wanted) > max(0.01, 0.005 * wanted):
                return False
        band = max(ARRIVAL_DEAD_BAND_TICKS * tick, ARRIVAL_DEAD_BAND_MIN_S)
        return abs(_time_to_cover(ramp, at, distance) - at - time) <= band

    def _watch_reach(
        self, plan: ArrivalPlan, at: float, left: float, eta: float, pace: float
    ) -> None:
        """Warn, once, about a plan short of the point -- or of its final
        speed there (:attr:`~._arrival_plan.ArrivalPlan.final_missed`, then
        judged by :meth:`_warn_final_speed`) -- for
        :data:`UNREACHABLE_WARN_S`; say, once, that one held at the least
        speed arrives early."""
        if plan.floored:
            self._short_since = None
            self._say(
                "early",
                f"'{self._entity_name}' would be early at its point "
                f"({left:.1f} m on, due in {eta:.2f} s) even at its least "
                f"speed: it holds min_speed_ms {self._min_speed:g} m/s and "
                f"is {-plan.error:.1f} m past it when due",
                warn=False,
            )
            return
        if plan.reachable:
            self._short_since = None
            return
        if self._short_since is None:
            self._short_since = at
            return
        since: float = self._short_since
        if at - since + 1e-9 < UNREACHABLE_WARN_S:
            return
        if abs(plan.error) > ARRIVAL_SLACK_M:
            self._say(
                "unreachable",
                f"'{self._entity_name}' cannot reach its point ({left:.1f} m on) "
                f"in the {eta:.2f} s it is given within its limits "
                f"(max_acceleration {self._max_acceleration} m/s², max_deceleration "
                f"{self._max_deceleration} m/s², max_speed {self._max_speed} m/s): "
                f"it goes as near as they allow, {plan.error:.1f} m off",
            )
        if plan.final_missed != 0.0:
            self._warn_final_speed(pace, plan.target, plan.rate, left, eta)

    def _warn_final_speed(
        self, pace: float, final: float, rate: float, left: float, eta: float
    ) -> None:
        """Warn, once, that the entity at *pace*, ramping at the full *rate*
        to *final* from here to its point *left* metres on, is still short
        of it there (by more than :data:`~._arrival_plan.FINAL_SPEED_SLACK_MPS`,
        or with a steady state the :data:`STEADY_TRIM_FRACTION` its speed
        may be trimmed by).

        Judged by the distance, not the time: the ramp runs at the limit to
        the point -- re-planned to it every tick, and on through a steady
        state, which :meth:`_begin_steady` enters at the limit rate -- so it
        is there at ``sqrt(pace^2 +- 2 rate left)``, whenever it gets
        there."""
        if rate <= 0.0:
            return
        sign = 1.0 if final > pace else -1.0
        squared = pace * pace + 2.0 * sign * rate * max(left, 0.0)
        reached = math.sqrt(max(squared, 0.0))
        if (final - reached) * sign <= 0.0:
            return
        slack = FINAL_SPEED_SLACK_MPS
        if self._steady_time is not None or self._steady_distance is not None:
            slack = max(slack, STEADY_TRIM_FRACTION * final)
        if abs(final - reached) <= slack:
            return
        self._say(
            "final_speed",
            f"'{self._entity_name}' cannot reach its final speed "
            f"{final:.1f} m/s by its point ({left:.1f} m on, due in "
            f"{eta:.2f} s) within its limits (max_acceleration "
            f"{self._max_acceleration} m/s², max_deceleration "
            f"{self._max_deceleration} m/s²): it arrives at about "
            f"{reached:.1f} m/s",
        )

    def _judge_arrival(
        self, pace: float, at: float, left: float, tick: float, arrived: bool = True
    ) -> None:
        """Warn, once a run (unless :meth:`_warn_final_speed` has), that the
        entity, at *pace* with *left* metres to its point as its run ends --
        *arrived*, or not, its partner there first and the entity due -- passes
        the point off the final speed it was last planned to, or stops short
        of it: by more than
        :data:`~._arrival_plan.FINAL_SPEED_SLACK_MPS`, what its ramp at the
        limit gains in a *tick*
        (:data:`~._arrival_plan.FINAL_SPEED_SLACK_TICKS`) and, with a steady
        state, the :data:`STEADY_TRIM_FRACTION` its speed may be trimmed by.

        The speed is the one this action last paced the run at (its plan's,
        or its steady state's, ramp), *left* metres on (back, once past the
        point; on, within *tolerance_m* of it or short of it, as the run goes
        on at that pace) -- exact, whatever plan it was: one whose ramp ends
        within the arrival slack past the point, one held at *min_speed_ms*
        and early, a run shorter than :data:`UNREACHABLE_WARN_S`.  In
        ``FOLLOW`` mode that is the paced profile's speed, not the vehicle's
        measured one, so only approximately the speed it passes its point
        at.  A ramp to a standstill that ends short of the point stops the
        entity there: said, with how far short.  Not judged without a final
        speed, nor once something else has retimed the run.

        The warning says why: a ramp to the final speed not over yet, or --
        where the ramp in force aims elsewhere (a plan braking because it is
        early, a cruise, a partner there first) -- the speed the run was
        left ramping to, or holding, or held at before a launch not begun
        yet, as the action ended; and that it was held at *min_speed_ms*,
        early, when it arrived so (not once found due with its point still
        ahead)."""
        if "final_speed" in self._said:
            return
        aimed = self._aimed
        flown = self._flown
        if aimed is None or flown is None:
            return
        final: float = aimed
        ramp: SpeedRamp = flown
        if abs(ramp.speed_at(at) - pace) > 1e-6:
            # Retimed by something else since: not this action's pace.
            return
        reached = _speed_after(ramp, at, left)
        limit = self._max_acceleration if final > reached else self._max_deceleration
        slack = max(FINAL_SPEED_SLACK_MPS, FINAL_SPEED_SLACK_TICKS * tick * limit)
        if self._steady_time is not None or self._steady_distance is not None:
            slack = max(slack, STEADY_TRIM_FRACTION * final)
        if abs(final - reached) <= slack:
            return
        # How far short of the point a ramp to a standstill stops it.
        short = 0.0
        if ramp.stops:
            short = ramp.distance_at(at) + left - ramp.ramp_distance
        if ramp.start > at + 1e-9:
            why = (
                f"the action left its run held at {ramp.initial:.1f} m/s, its "
                f"ramp to {ramp.target:.1f} m/s not begun yet, as it ended"
            )
        elif abs(ramp.target - final) <= slack:
            why = (
                f"its ramp to it (max_acceleration {self._max_acceleration} "
                f"m/s², max_deceleration {self._max_deceleration} m/s²) not "
                "over yet"
            )
        elif abs(pace - ramp.target) <= 1e-6:
            why = f"the action left its run holding {ramp.target:.1f} m/s as it ended"
        else:
            why = (
                f"the action left its run ramping to {ramp.target:.1f} m/s as "
                "it ended"
            )
        if self._held_least and arrived:
            why = (
                f"held at min_speed_ms {self._min_speed:g} m/s, it arrives "
                f"early, {why}"
            )
        there = f"it arrives at about {reached:.1f} m/s"
        if short > 0.01:
            there = f"it stops about {short:.1f} m short of it"
        self._say(
            "final_speed",
            f"'{self._entity_name}' did not reach its final speed "
            f"{final:.1f} m/s by its point: {there}, {why}",
        )

    def _begin_steady(
        self,
        driving: BaseAction,
        pace: float,
        final: float,
        at: float,
        eta: float,
        left: float,
        early: bool = False,
    ) -> None:
        """Hold the final speed to the point from now on, whatever the
        partner does.

        It is trimmed to arrive exactly when the entity is now due, unless
        *early*: an entity early even at its least speed holds the final
        speed itself, as it has no arrival time to trim it to."""
        kept = min(max(final, 0.0), self._max_speed)
        # A change within the trim is spread over STEADY_TRIM_SETTLE_S (half
        # the time left at most); a larger one, to a final speed not yet
        # reached, is made at the limit rate.
        settle = 0.0
        if abs(kept - pace) <= 2.0 * STEADY_TRIM_FRACTION * kept:
            settle = min(STEADY_TRIM_SETTLE_S, 0.5 * eta)
        # Trimmed (within STEADY_TRIM_FRACTION) to arrive exactly when it is
        # now due (the partner's predicted arrival less the lead): the plan before was kept inside its
        # dead band, so the steady state begins a fraction of a tick off.
        kept = min(
            trimmed_steady_speed(
                pace,
                left,
                eta,
                kept,
                self._max_acceleration,
                self._max_deceleration,
                0.0 if early else STEADY_TRIM_FRACTION,
                settle,
                self._min_speed,
            ),
            self._max_speed,
        )
        rate = trim_rate(
            pace, kept, self._max_acceleration, self._max_deceleration, settle
        )
        why = driving._retime_path(kept, rate, at, 0.0)
        if why:
            self._finish(
                f"the path speed of '{self._entity_name}' cannot be changed: {why}",
                warn=True,
            )
            return
        self._steady = True
        self._committed = None
        self._flown = SpeedRamp(at, pace, kept, rate)
        self._aimed = min(max(final, 0.0), self._max_speed)
        self._held_least = early
        self._kept_final = kept
        if settle <= 0.0:
            # Still ramping at the limit to the final speed: said if it is
            # not there by the point (a steady state begun before a plan
            # was short for long enough to be warned about).
            self._warn_final_speed(
                pace, min(max(final, 0.0), self._max_speed), rate, left, eta
            )
        logger.info(
            "%s: steady state from t=%.2f s: '%s' holds %.4f m/s for its last "
            "%.3f m, due there in %.4f s",
            self.label,
            at,
            self._entity_name,
            kept,
            left,
            eta,
        )

    def _final(self, partner_speed: float) -> Optional[float]:
        """The final speed (m/s) for the partner's *partner_speed*, or
        ``None`` without one."""
        least = self._min_speed
        if self._final_speed is not None:
            absolute: float = self._final_speed
            return absolute
        if self._final_delta is not None:
            delta: float = self._final_delta
            return min(max(partner_speed + delta, least), self._max_speed)
        if self._final_factor is not None:
            factor: float = self._final_factor
            return min(max(partner_speed * factor, least), self._max_speed)
        none: Optional[float] = None
        return none

    # ------------------------------------------------------------------
    # The points
    # ------------------------------------------------------------------

    def _place(self, world: "carla.World", driving: BaseAction, at: float) -> bool:
        """Place the two points, once a run; ``False`` until they are (a
        reference not in the scene yet), or for good once they cannot be
        (said, and the run ended)."""
        if self._meet is MeetingPoint.PATHS_CROSS:
            return self._place_where_paths_cross(world, driving, at)
        if self._meet is MeetingPoint.REFERENCE_POINTS:
            return self._place_by_reference_points(world, driving, at)
        from ..conditions.entity_existence import (  # noqa: PLC0415
            ReferenceAbsentError,
            ReferencePoses,
        )
        from ..trajectory.resolve import resolve_position  # noqa: PLC0415

        mine = self._at
        theirs = self._partner_at
        assert mine is not None and theirs is not None  # noqa: S101
        own: TrajectoryVertex = mine
        other: TrajectoryVertex = theirs
        reference = ReferencePoses(world, present_only=True)
        try:
            x, y, _z, _yaw = resolve_position(own.position, reference.pose)
            px, py, _pz, _pyaw = resolve_position(other.position, reference.pose)
        except ReferenceAbsentError:
            return False
        except ValueError as exc:
            self._finish(f"its points cannot be placed: {exc}", warn=True)
            return False
        self._set_points(float(x), float(y), float(px), float(py))
        return True

    def _set_points(self, x: float, y: float, px: float, py: float) -> None:
        """Take ``(x, y)`` as the entity's point, ``(px, py)`` as the
        partner's (CARLA world coordinates)."""
        self._x, self._y = x, y
        self._partner_x, self._partner_y = px, py
        self._placed = True

    def _place_where_paths_cross(
        self, world: "carla.World", driving: BaseAction, at: float
    ) -> bool:
        """Place the points where the partner's path crosses the entity's
        (``meet=PATHS_CROSS``, see the class)."""
        paths = self._paths_to_meet(world, driving, at)
        if paths is None:
            return False
        found: tuple[list[tuple[float, float]], list[tuple[float, float]]] = paths
        path, theirs = found
        crossing = find_crossing(path, theirs)
        if not crossing.crosses:
            logger.warning(
                "%s: the paths of '%s' and '%s' do not cross; they meet where "
                "they come closest, %.1f m apart",
                self.label,
                self._entity_name,
                self._partner,
                crossing.gap,
            )
        if abs(crossing.sine) < MIN_CROSSING_SINE and self._across != 0.0:
            logger.warning(
                "%s: the paths cross at %.1f°, too shallow to place a point "
                "%.2f m across the partner's path by; taken as %.1f°",
                self.label,
                math.degrees(math.asin(min(1.0, abs(crossing.sine)))),
                self._across,
                math.degrees(math.asin(MIN_CROSSING_SINE)),
            )
        self._place_at_crossing(crossing, path, theirs)
        return True

    def _paths_to_meet(
        self, world: "carla.World", driving: BaseAction, at: float
    ) -> Optional[tuple[list[tuple[float, float]], list[tuple[float, float]]]]:
        """The entity's path ahead and its partner's (see the class), or
        ``None`` until both are there (said, and the run ended, for a path
        with nothing ahead)."""
        none: Optional[tuple[list[tuple[float, float]], list[tuple[float, float]]]]
        none = None
        path = driving._path_ahead(at)
        if len(path) < 2:
            self._finish(
                f"the path of '{self._entity_name}' has nothing ahead to cross",
                warn=True,
            )
            return none
        partner_path = self._partner_path(world, at)
        if partner_path is None:
            return none
        theirs: list[tuple[float, float]] = partner_path
        if len(theirs) < 2:
            self._finish(
                f"the path of '{self._partner}' has nothing ahead to cross",
                warn=True,
            )
            return none
        return (path, theirs)

    def _place_by_reference_points(
        self, world: "carla.World", driving: BaseAction, at: float
    ) -> bool:
        """Place the points where the two bodies' reference points meet
        (``meet=REFERENCE_POINTS``, see the class)."""
        paths = self._paths_to_meet(world, driving, at)
        if paths is None:
            return False
        found: tuple[list[tuple[float, float]], list[tuple[float, float]]] = paths
        path, partner_path = found
        meeting = find_reference_meeting(
            path,
            partner_path,
            self._actor_reference,
            self._partner_reference,
            0.0
            if driving._places_its_entity()
            else _rear_axle_behind(world, self._entity_name),
            self._partner_rear_axle(world, at),
        )
        if not meeting.meets:
            logger.warning(
                "%s: the reference points of '%s' and '%s' never meet along "
                "their paths; they meet where they come closest, %.2f m apart",
                self.label,
                self._entity_name,
                self._partner,
                meeting.gap,
            )
        x, y, _hx, _hy = point_along(path, meeting.along)
        px, py, _phx, _phy = point_along(partner_path, meeting.partner_along)
        self._set_points(x, y, px, py)
        logger.info(
            "%s: the reference points of '%s' and '%s' meet at (%.2f, %.2f), "
            "%.2f m and %.2f m along their paths; points at (%.2f, %.2f) and "
            "(%.2f, %.2f)",
            self.label,
            self._entity_name,
            self._partner,
            meeting.x,
            meeting.y,
            meeting.along,
            meeting.partner_along,
            x,
            y,
            px,
            py,
        )
        return True

    def _partner_rear_axle(self, world: "carla.World", at: float) -> float:
        """How far behind its origin the partner's rear axle is, for the
        slip angle a driven car turns with: ``0`` for a partner an action
        places on its path every tick (it heads the tangent)."""
        held = control_holding(self._partner, ControlDomain.LATERAL, at)
        if held is None:
            held = control_holding(self._partner, ControlDomain.LONGITUDINAL, at)
        if held is not None:
            run: BaseAction = held
            if run._places_its_entity():
                return 0.0
        return _rear_axle_behind(world, self._partner)

    def _place_at_crossing(
        self,
        crossing: PathCrossing,
        path: list[tuple[float, float]],
        partner_path: list[tuple[float, float]],
    ) -> None:
        """Set the points about *crossing* of *path* and *partner_path*, its
        offsets applied."""
        along = (
            crossing.along + meeting_offset(crossing, self._across) - self._actor_ahead
        )
        x, y, _hx, _hy = point_along(path, along)
        partner_along = crossing.partner_along - self._partner_ahead
        px, py, _phx, _phy = point_along(partner_path, partner_along)
        self._set_points(x, y, px, py)
        logger.info(
            "%s: the paths of '%s' and '%s' cross at (%.2f, %.2f); points at "
            "(%.2f, %.2f) and (%.2f, %.2f)",
            self.label,
            self._entity_name,
            self._partner,
            crossing.x,
            crossing.y,
            x,
            y,
            px,
            py,
        )

    def _partner_is_ego(self) -> bool:
        """Whether the partner is the ego."""
        return canonical_role_name(self._partner) == canonical_role_name(
            str(EGO_ROLE_NAME)
        )

    def _partner_path(
        self, world: "carla.World", at: float
    ) -> Optional[list[tuple[float, float]]]:
        """The partner's path ahead of it, CARLA world points: the scenario
        route's reference line for the ego (with a route), the path its path
        run drives it along, else :data:`PARTNER_RAY_M` straight ahead;
        ``None`` while it is not in the scene."""
        actor = find_actor_by_role_name(world, self._partner)
        if actor is None:
            self._say(
                "no_partner", f"its partner '{self._partner}' is not in the scene"
            )
            none: Optional[list[tuple[float, float]]] = None
            return none
        transform = actor.get_transform()
        location = transform.location
        if self._partner_is_ego():
            from ..route.active import scenario_route  # noqa: PLC0415

            if scenario_route() is not None:
                return _route_ahead(float(location.x), float(location.y))
        held = control_holding(self._partner, ControlDomain.LONGITUDINAL, at)
        if held is not None:
            run: BaseAction = held
            ahead = run._path_ahead(at)
            if len(ahead) >= 2:
                return ahead
        yaw = math.radians(transform.rotation.yaw)
        ray: list[tuple[float, float]] = [
            (float(location.x), float(location.y)),
            (
                float(location.x) + PARTNER_RAY_M * math.cos(yaw),
                float(location.y) + PARTNER_RAY_M * math.sin(yaw),
            ),
        ]
        return ray

    def _partner_progress(
        self, world: "carla.World", at: float
    ) -> Optional[tuple[float, float]]:
        """``(metres the partner has left to its point, its speed in m/s)``,
        ``None`` while it is not in the scene (see the class for how the
        distance is measured)."""
        actor = find_actor_by_role_name(world, self._partner)
        if actor is None:
            none: Optional[tuple[float, float]] = None
            return none
        transform = actor.get_transform()
        location = transform.location
        # A walker's measured from its moves: one walked by CARLA's
        # controller is placed, and reports standing (kinematics/walker_motion).
        # Not known on the first read: standing until the next.
        read = self._velocities.velocity(actor, simulated_seconds(world))
        speed = 0.0
        if read is not None:
            velocity: Vector3 = read
            speed = math.hypot(velocity.x, velocity.y)
        if self._partner_is_ego():
            from ..route.active import scenario_route  # noqa: PLC0415

            if scenario_route() is not None:
                from ..conditions.route_progress import (  # noqa: PLC0415
                    route_s_of_carla_point,
                )

                if self._partner_target_s is None:
                    self._partner_target_s = route_s_of_carla_point(
                        self._partner_x, self._partner_y
                    )[0]
                target_s: float = self._partner_target_s
                s, _gap = route_s_of_carla_point(
                    float(location.x), float(location.y), self._partner_s
                )
                self._partner_s = s
                return (target_s - s, speed)
        held = control_holding(self._partner, ControlDomain.LONGITUDINAL, at)
        if held is not None:
            run: BaseAction = held
            found = run._path_position(self._partner_x, self._partner_y, at)
            if found is not None:
                left, _pace, _off = found
                return (left, speed)
        dx = self._partner_x - float(location.x)
        dy = self._partner_y - float(location.y)
        distance = math.hypot(dx, dy)
        yaw = math.radians(transform.rotation.yaw)
        if dx * math.cos(yaw) + dy * math.sin(yaw) < 0.0:
            # Behind it: passed.
            distance = -distance
        return (distance, speed)


def _time_to_cover(ramp: SpeedRamp, at: float, distance: float) -> float:
    """The scenario time at which *ramp* (then its target speed held) has
    gone *distance* metres from scenario time *at*: its distance is
    monotonic in time, so bisected (``inf`` for a ramp that stops short).
    A *distance* behind (negative) was gone that long ago at the speed now."""
    if distance <= 0.0:
        return at + distance / max(ramp.speed_at(at), PARTNER_STANDSTILL_MPS)
    start = ramp.distance_at(at)
    low = at
    high = max(at, ramp.end) + 1.0
    if ramp.target > 0.0:
        high += distance / ramp.target
    if ramp.distance_at(high) - start < distance:
        return math.inf
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        if ramp.distance_at(middle) - start < distance:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _speed_after(ramp: SpeedRamp, at: float, distance: float) -> float:
    """The speed (m/s) of *ramp* (then its target speed held) *distance*
    metres on from where it is at scenario time *at* (negative: back): from
    the distance alone, ``sqrt(initial^2 +- 2 rate gone)`` partway through
    the ramp."""
    gone = ramp.distance_at(at) + distance
    if gone <= 0.0:
        return ramp.initial
    if gone >= ramp.ramp_distance:
        return ramp.target
    sign = 1.0 if ramp.target > ramp.initial else -1.0
    squared = ramp.initial * ramp.initial + 2.0 * sign * ramp.rate * gone
    return math.sqrt(max(squared, 0.0))


def _route_ahead(x: float, y: float) -> list[tuple[float, float]]:
    """The scenario route's reference line from where CARLA world point
    ``(x, y)`` projects onto it to the route's end, every
    :data:`~.base.PATH_AHEAD_STEP_M`, in CARLA world coordinates."""
    from ..conditions.route_progress import route_s_of_carla_point  # noqa: PLC0415
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import map_xy_to_carla  # noqa: PLC0415
    from ..route.active import scenario_route_frame  # noqa: PLC0415
    from .base import PATH_AHEAD_STEP_M  # noqa: PLC0415

    frame = scenario_route_frame()
    offset = MapManager.get_instance().mgrs_offset
    s, _gap = route_s_of_carla_point(x, y)
    points: list[tuple[float, float]] = []
    end = frame.length
    while s < end:
        map_x, map_y, _heading = frame.reference(s)
        points.append(map_xy_to_carla(map_x, map_y, offset))
        s += PATH_AHEAD_STEP_M
    map_x, map_y, _heading = frame.reference(end)
    points.append(map_xy_to_carla(map_x, map_y, offset))
    return points


def _rear_axle_behind(world: "carla.World", role_name: str) -> float:
    """How far (m) behind its origin the rear axle of the vehicle *role_name*
    is (``0`` for a walker, or an entity not in the world): a turning car's
    body heads short of its path's tangent by it."""
    from ..driver.observation import rear_axle_offset  # noqa: PLC0415

    actor = find_actor_by_role_name(world, role_name)
    if actor is None:
        return 0.0
    if not str(actor.type_id).startswith("vehicle."):
        return 0.0
    return max(0.0, -rear_axle_offset(actor))
