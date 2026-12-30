"""Pace an entity's own driver to its waypoints' times, and log the arrivals.

A :class:`~.routing.RoutingAction` in ``driver`` mode hands the route to
whatever drives the entity -- the TrafficManager, SUMO, a pedestrian's route
walker -- and has it keep the waypoints' timing by speed alone: every tick
:class:`RoutePacer` works out the speed that reaches the next timed waypoint
on time (the distance left along the planned path over the time left),
clamped to ``[0, limit]`` and smoothed, and the action sends it as the
driver's desired speed.  The driver still stops for lights and yields; a late
entity catches up as fast as the limit allows.

A waypoint with a departure condition rather than a time is met when the
condition is predicted to hold: for a rising ``route_progress`` (the
condition a logical scenario times its road users by) from the measured
entity's progress rate.  One that cannot be predicted -- another kind of
condition, or an entity that is not moving forward -- is approached at
cruise speed, braking to stop :data:`HOLD_MARGIN_M` short of the waypoint,
and held there until it holds.  A hold in the measured entity's way can
deadlock both (the ego waits behind the entity that waits for the ego's
progress): prediction slows the entity down well before it would hold, which
is why a prediction is preferred to a hold wherever there is one.

Whatever the mode, :meth:`RoutePacer.observe` notes when each timed waypoint
is reached against when it was meant to be, for the trajectory log
(:class:`~autoware_carla_scenario.waypoint_arrival.WaypointArrival`).
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

from ..conditions.base import BaseCondition
from ..constants import FIXED_DELTA_SECONDS
from ..conditions.route_progress import RouteProgressCondition, route_s_of_carla_point
from ..waypoint_arrival import WaypointArrival

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["BLOCK_WAIT_S", "HOLD_MARGIN_M", "PaceMark", "RoutePacer"]

#: How long (s) the measured entity of a ``route_progress`` hold has to stand
#: still, the held entity in its way ahead, before the hold is let go.
BLOCK_WAIT_S: float = 3.0
#: How far (m) from the route's line the held entity counts as in the
#: measured entity's way: its lane and the next, so a walker held on a
#: crossing of its road, or a car in the lane beside it, counts.
_IN_LANE_M: float = 4.0
#: How far (m) ahead of the measured entity, along the route, it counts as in
#: its way.
_BLOCK_RANGE_M: float = 30.0

#: How far short (m) of a waypoint whose condition cannot be predicted the
#: entity stops to wait for it.
HOLD_MARGIN_M: float = 2.0
#: The deceleration (m/s²) the speed cap towards a hold brakes at.
_HOLD_DECELERATION_MPS2: float = 1.5
#: How much of the way to a new target speed the command moves in a tick of
#: :data:`~autoware_carla_scenario.constants.FIXED_DELTA_SECONDS`, the step
#: it was tuned at; a tick of another length moves it as far as the same
#: simulated time does (:func:`_per_tick`).
_SMOOTHING: float = 0.3
#: Below this progress rate (m/s) a measured entity is not moving forward,
#: and when it will have come far enough cannot be told.
_PREDICTABLE_RATE_MPS: float = 0.5
#: How much of a new progress rate reading the estimate takes over a
#: :data:`~autoware_carla_scenario.constants.FIXED_DELTA_SECONDS` tick (the
#: first reading of an estimate it takes whole); scaled to the time a
#: reading covers as :data:`_SMOOTHING` is.
_RATE_SMOOTHING: float = 0.1
#: The shortest time to go (s) a target speed towards a predicted departure
#: condition is worked out over.  A timed waypoint is not floored by it: it is
#: worked out over the time actually left, so an entity on time keeps its
#: speed up to the waypoint, and only one due now or past is caught up with at
#: the limit (#4448).
_MIN_TIME_TO_GO_S: float = 0.5


class PaceMark:
    """A waypoint on the planned path: where, and when it is due.

    Args:
        vertex: Its index among the route's vertices.
        distance: How far along the planned path it is (m).
        time: The scenario time it is due at, or ``None``.
        gate: The condition it departs on, or ``None``.
    """

    vertex: int
    distance: float
    time: Optional[float]
    gate: Optional[BaseCondition]
    opened_at: Optional[float]
    reached_at: Optional[float]
    recorded: bool

    def __init__(
        self,
        vertex: int,
        distance: float,
        time: Optional[float] = None,
        gate: Optional[BaseCondition] = None,
    ) -> None:
        self.vertex = vertex
        self.distance = distance
        self.time = time
        self.gate = gate
        self.opened_at = None
        self.reached_at = None
        self.recorded = False

    @property
    def timed(self) -> bool:
        """Whether the waypoint has a time or a condition to meet."""
        return self.time is not None or self.gate is not None

    @property
    def passed(self) -> bool:
        """Whether the entity has reached it and may go on."""
        return self.reached_at is not None and (
            self.gate is None or self.opened_at is not None
        )


class RoutePacer:
    """The waypoints of one run of a route, and the speed that meets them.

    Args:
        entity: ``role_name`` of the entity routed, for the log.
        mode: The routing mode's value, for the log.
        marks: The waypoints, in the order the path passes them.
        tolerance: How near (m) a waypoint counts as reached.
        speed: The entity's speed when the run starts (m/s): where the
            smoothed command starts from.
    """

    _entity: str
    _mode: str
    _marks: list[PaceMark]
    _tolerance: float
    _command: float
    _reached: int
    _arrivals: list[WaypointArrival]
    _rate: float
    _rate_entity: Optional[str]
    _rate_readings: int
    _rate_progress: Optional[float]
    _rate_time: float
    _still_entity: Optional[str]
    _still_at: Optional[float]
    _still_since: float
    _let_go: bool

    def __init__(
        self,
        entity: str,
        mode: str,
        marks: list[PaceMark],
        tolerance: float,
        speed: float = 0.0,
    ) -> None:
        self._entity = entity
        self._mode = mode
        self._marks = marks
        self._tolerance = tolerance
        self._command = speed
        self._reached = 0
        self._arrivals = []
        self._rate = 0.0
        self._rate_entity = None
        self._rate_readings = 0
        self._rate_progress = None
        self._rate_time = 0.0
        self._still_entity = None
        self._still_at = None
        self._still_since = 0.0
        self._let_go = False

    @property
    def paced(self) -> bool:
        """Whether any waypoint has a time or a condition to meet."""
        for mark in self._marks:
            if mark.timed:
                return True
        return False

    @property
    def marks(self) -> list[PaceMark]:
        """The waypoints, in path order."""
        return self._marks

    def note_open(self, vertex: int, elapsed: float) -> None:
        """Vertex *vertex*'s condition held at *elapsed*, first time only."""
        for mark in self._marks:
            if mark.vertex == vertex and mark.opened_at is None:
                mark.opened_at = elapsed

    def observe(self, here: float, elapsed: float) -> None:
        """The entity is *here* (m along the path) at *elapsed*: note the
        waypoints it has reached, and the arrivals there are to log."""
        while (
            self._reached < len(self._marks)
            and here >= self._marks[self._reached].distance - self._tolerance
        ):
            self._marks[self._reached].reached_at = elapsed
            self._reached += 1
        for mark in self._marks[: self._reached]:
            if mark.recorded:
                continue
            reached = mark.reached_at
            assert reached is not None
            target: Optional[float] = None
            kind = "time"
            if mark.time is not None:
                target = mark.time
            elif mark.gate is not None:
                kind = "condition"
                target = mark.opened_at
            else:
                mark.recorded = True
                continue
            if target is None:
                continue  # its condition has not held yet
            due: float = target
            mark.recorded = True
            self._arrivals.append(
                WaypointArrival(
                    entity=self._entity,
                    vertex=mark.vertex,
                    kind=kind,
                    mode=self._mode,
                    target_t=due,
                    actual_t=reached,
                )
            )

    def take_arrivals(self) -> list[WaypointArrival]:
        """The arrivals noted since the last call."""
        arrivals = self._arrivals
        self._arrivals = []
        return arrivals

    def speed(
        self,
        world: "carla.World",
        here: float,
        elapsed: float,
        cruise: float,
        limit: float,
        position: Optional[tuple[float, float]] = None,
        tick_seconds: float = FIXED_DELTA_SECONDS,
    ) -> float:
        """The speed (m/s) to command now, the entity being *here* (at CARLA
        *position*, for the deadlock guard).

        *cruise* is the speed where nothing ahead is due, *limit* the most
        it may go at.  Checks the departure condition of the next waypoint
        not yet passed (only that one, to keep a tick cheap).  *tick_seconds*
        is the simulated time the last tick covered: the command closes on
        its target at the same rate in simulated time whatever the tick.
        """
        target = cruise
        pending = self._pending()
        if pending is not None:
            mark: PaceMark = pending
            target = self._towards(world, mark, here, elapsed, cruise, limit, position)
        target = min(max(target, 0.0), limit)
        self._command += _per_tick(_SMOOTHING, tick_seconds) * (target - self._command)
        if target <= 0.0 and self._command < 0.1:
            self._command = 0.0
        return self._command

    # ------------------------------------------------------------------

    def _pending(self) -> Optional[PaceMark]:
        """The first waypoint with a time or a condition still to meet."""
        for mark in self._marks:
            if mark.passed or not mark.timed:
                continue
            if mark.time is not None and mark.reached_at is not None:
                continue
            return mark
        return None

    def _towards(
        self,
        world: "carla.World",
        mark: PaceMark,
        here: float,
        elapsed: float,
        cruise: float,
        limit: float,
        position: Optional[tuple[float, float]],
    ) -> float:
        """The speed that meets *mark* from *here*."""
        remaining = max(0.0, mark.distance - here)
        due = mark.time
        if due is not None:
            to_go = due - elapsed
            if to_go <= 0.0:
                return limit  # due now or past: catch up
            # Over the time actually left: on time this is the speed the
            # entity goes at, to the last tick (it reaches the waypoint
            # tolerance early, so a waypoint met on time is never due here);
            # behind, it rises to the limit as the time runs out.  A floor on
            # the time would sag an on-time entity's speed (or, as before
            # #4448, jump it to the limit) before every waypoint.
            return remaining / to_go
        condition = mark.gate
        assert condition is not None
        if mark.opened_at is None and condition.check(world, elapsed) is not None:
            mark.opened_at = elapsed
        if mark.opened_at is not None:
            return cruise
        if self._in_the_way(condition, mark, remaining, elapsed, position):
            mark.opened_at = elapsed
            return cruise
        if mark.reached_at is not None:
            return 0.0  # there, and it has not held: wait
        eta = self._eta(condition, elapsed)
        if eta is None:
            # Not predictable: at cruise, braking to a stop short of it.
            room = max(0.0, remaining - HOLD_MARGIN_M)
            return min(cruise, math.sqrt(2.0 * _HOLD_DECELERATION_MPS2 * room))
        arrive: float = eta
        speed = remaining / max(arrive - elapsed, _MIN_TIME_TO_GO_S)
        return min(speed, math.sqrt(2.0 * _HOLD_DECELERATION_MPS2 * remaining))

    def _in_the_way(
        self,
        condition: BaseCondition,
        mark: PaceMark,
        remaining: float,
        elapsed: float,
        position: Optional[tuple[float, float]],
    ) -> bool:
        """Whether holding for *condition* would deadlock: the entity holds in
        the measured entity's lane, just ahead of it along the route, and the
        measured entity has stood :data:`BLOCK_WAIT_S` -- waiting, most
        likely, for the entity that waits for it.  Then the hold is let go."""
        gate = _progress_gate(condition)
        held = mark.reached_at is not None or remaining <= HOLD_MARGIN_M + 1.0
        if gate is None or position is None or not held:
            return False
        progress_gate: RouteProgressCondition = gate
        progress = progress_gate.progress
        if progress is None:
            return False
        measured: float = progress
        entity = progress_gate.entity_name
        still = self._still_at
        if still is None or entity != self._still_entity or abs(measured - still) > 0.5:
            # Another entity's route s says nothing of how long this one
            # has stood.
            self._still_entity = entity
            self._still_at = measured
            self._still_since = elapsed
            self._let_go = False
            return False
        if self._let_go:
            return True  # still standing behind it: the next hold too
        # With the clock's 1e-9 s tolerance, as ElapsedTimeCondition has.
        if elapsed - self._still_since < BLOCK_WAIT_S - 1e-9:
            return False
        x, y = position
        try:
            s, gap = route_s_of_carla_point(x, y, measured)
        except ValueError:
            return False
        if gap > _IN_LANE_M or not 0.0 < s - measured <= _BLOCK_RANGE_M:
            return False
        self._let_go = True
        logger.warning(
            "'%s' stops holding at waypoint %d for %s: it stands %.0f m ahead "
            "of the measured entity in its lane, which has stood %.0f s "
            "behind it",
            self._entity,
            mark.vertex,
            condition.label,
            s - measured,
            elapsed - self._still_since,
        )
        return True

    def _eta(self, condition: BaseCondition, elapsed: float) -> Optional[float]:
        """When a rising ``route_progress`` *condition* will hold, from the
        measured entity's progress rate; ``None`` when it cannot be told.

        The rate is the measured entity's: consecutive waypoints gated on the
        same entity go on with its estimate, and one gated on another entity
        starts a new estimate -- the difference between two entities' route s
        is no progress of either.  So does an entity that comes back into the
        world."""
        gate = _progress_gate(condition)
        if gate is None:
            return None
        progress_gate: RouteProgressCondition = gate
        progress = progress_gate.progress
        threshold = progress_gate.target
        if progress is None:
            # Out of the world: where it comes back is no progress either.
            self._rate_entity = None
            return None
        if threshold is None:
            return None
        now: float = progress
        entity = progress_gate.entity_name
        if entity != self._rate_entity:
            self._rate_entity = entity
            self._rate = 0.0
            self._rate_readings = 0
            self._rate_progress = None
        if self._rate_progress is not None and elapsed > self._rate_time:
            before: float = self._rate_progress
            reading = (now - before) / (elapsed - self._rate_time)
            if self._rate_readings == 0:
                self._rate = reading
            else:
                share = _per_tick(_RATE_SMOOTHING, elapsed - self._rate_time)
                self._rate += share * (reading - self._rate)
            self._rate_readings += 1
        self._rate_progress = now
        self._rate_time = elapsed
        if self._rate < _PREDICTABLE_RATE_MPS:
            return None
        far: float = threshold
        return elapsed + max(0.0, far - now) / self._rate


def _per_tick(share: float, seconds: float) -> float:
    """How much of the way to its target a smoothed value moves over
    *seconds*, given it moves *share* of it over a tick of
    :data:`~autoware_carla_scenario.constants.FIXED_DELTA_SECONDS`.

    ``1 - (1 - share) ** (seconds / FIXED_DELTA_SECONDS)``: what is left of
    the way decays at the same rate in simulated time, so the smoothing
    settles as fast at 20 Hz as at 10 Hz.  A tick of the reference length
    gets *share* itself, bit for bit, as before the smoothing was scaled
    (#2219); a tick that covered no time moves nothing.
    """
    if seconds <= 0.0:
        return 0.0
    if abs(seconds - FIXED_DELTA_SECONDS) <= 1e-9:
        return share
    return 1.0 - (1.0 - share) ** (seconds / FIXED_DELTA_SECONDS)


def _progress_gate(condition: BaseCondition) -> Optional[RouteProgressCondition]:
    """*condition* as a rising ``route_progress``, or ``None``."""
    if isinstance(condition, RouteProgressCondition) and condition.rises:
        return condition
    return None
