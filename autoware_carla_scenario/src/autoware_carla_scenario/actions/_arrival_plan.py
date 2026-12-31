"""The speed to go at now to cover a distance in a time: Arrive Together's plan.

An :class:`~.arrive_together.ArriveTogetherAction` re-plans its entity's pace
on every tick: from the speed ``v0`` the entity's path run has now, cover the
``distance`` left to its point in the ``time`` its partner needs to reach its
own, at most ``max_speed``, changing speed by at most ``max_acceleration`` up
and ``max_deceleration`` down -- and, given a final speed ``vf``, arriving at
it.  This module answers with the ramp to start now
(:class:`~._speed_profile.SpeedRamp`: a target speed and a rate); the next
tick asks again from where the entity then is, so only the first part of a
plan is ever followed, and the plan closes the loop on the partner's actual
progress.  The ramp need not start now: :attr:`ArrivalPlan.delay` may put its
start between two ticks.

**With a final speed** the profile is, in order of preference:

1. one ramp from ``v0`` to ``vf`` at the gentlest constant rate that covers
   the distance in the time, then ``vf`` held to the point (a ramp up to a
   test speed, then constant -- what a Euro NCAP target does).  It covers
   ``vf T + (v0 - vf) t / 2`` with the ramp ``t`` seconds long, so
   ``t = 2 (D - vf T) / (v0 - vf)``, taken when ``0 < t <= T`` and the rate
   ``|vf - v0| / t`` is within its limit;
2. otherwise, when the entity has time to spare, ``v0`` held for ``w``
   seconds, then the ramp to ``vf`` at the full rate ``a`` (``ta = |vf - v0|
   / a`` seconds long), then ``vf`` held.  It covers ``vf T + (v0 - vf)(w +
   ta / 2)``, so the latest moment to start that ramp is, in closed form,

       ``w = (D - vf T) / (v0 - vf) - ta / 2``  (``0 <= w <= T - ta``),

   and the ramp is started exactly then (:func:`latest_ramp_delay`), not on
   the tick before or after it.  An entity launched from rest at its limit
   is then on its plan to the millimetre, and a caller that keeps a plan
   while it still arrives on time (as Arrive Together does) never has to
   correct it.  *overrun* lets the ramp end a little after ``T`` -- into a
   steady state that follows, where the point after it is still reached on
   time -- so an entity a little ahead of a ramp at the limit waits a moment
   instead of braking;
3. otherwise three phases at the limits: ramp to a cruise speed ``vc`` at
   full rate, hold it, ramp to ``vf`` at full rate on arrival.  It covers
   ``vc T - (vc - v0)|vc - v0| / 2a1 - (vc - vf)|vc - vf| / 2a2``, which
   grows with ``vc`` wherever the two ramps fit in the time (its slope is the
   time left to cruise), so ``vc`` is found by bisection.  As the entity
   cruises on, profile 2 becomes possible, and agrees with this one's last
   ramp.  Should it still be missed by rounding, a cruise with less than a
   tick (*tick*) left starts its last ramp at once, a little gentler than
   the limit, spread over the time left.

With ``hold=True`` profile 2 comes first: the entity keeps its speed (stands,
from rest) and changes to the final speed at the full rate at the latest
moment -- how a Euro NCAP crossing target launches at its run-up
acceleration -- whenever that arrives on time.

**Without a final speed** it is a ramp at full rate to the cruise speed that
covers the distance in the time, then that speed held: the least change of
speed that arrives on time.

**With a least speed** (``min_speed``) no cruise is below it: an entity that
would be due late still speeds up as above, but one that would be early holds
``min_speed`` and arrives early (the plan's :attr:`ArrivalPlan.error` is then
negative, :attr:`ArrivalPlan.floored` ``True``).  With a final speed, from
``min_speed`` or above, early is measured against the distance: the ramps of
profile 3 -- to ``min_speed`` and from it to ``vf``, both at the full rate --
placed so the last one ends at the point (:func:`_floored_plan`: the cruise
held ``(D - ramps) / vc`` seconds, the ramp to ``vf`` then started exactly,
between two ticks if need be, as in profile 2) are the latest any profile
at or above ``min_speed`` arrives at ``vf``; when even they are early, they
are the plan, so the entity still arrives at its final speed, and is not
braked partway up its last ramp.  A final speed below
``min_speed`` is raised to it, so profiles 1 and 2, which change
speed only between ``v0`` and ``vf``, never go below it.  An entity slower
than ``min_speed`` -- one standing at its spawn, say -- is never slowed: every
ramp it is given rises (a held ``v0`` waits, as in profile 2, at that speed).

A distance no cruise speed within ``[min_speed, max_speed]`` covers -- too far for the
time, or too near (the entity would have to wait at a standstill longer than
it has) -- or ramps that do not fit in the time are planned at the nearest
limit instead (:attr:`ArrivalPlan.reachable` is then ``False``, by more than
:data:`ARRIVAL_SLACK_M`).  A ramp to the final speed that does not fit is
made now at the full rate, and :attr:`ArrivalPlan.reachable` is ``False``
even where that ramp happens to cover the distance in the time: the entity
then arrives on time, as near its final speed as its limits allow, but not
at it (:attr:`ArrivalPlan.final_missed`, by more than the ramp gains in a
tick and the *overrun*, :data:`FINAL_SPEED_SLACK_TICKS`, and by more than
:data:`FINAL_SPEED_SLACK_MPS`).  That is the speed where the plan ends; a
caller that goes on ramping past it -- through a steady state -- judges the
speed at its point with :func:`final_missed_after`.
"""

from __future__ import annotations

import math
from typing import Optional

__all__ = [
    "ARRIVAL_SLACK_M",
    "FINAL_SPEED_SLACK_MPS",
    "FINAL_SPEED_SLACK_TICKS",
    "ArrivalPlan",
    "final_missed_after",
    "latest_ramp_delay",
    "plan_arrival",
    "trim_rate",
    "trimmed_steady_speed",
]

#: How far (m) a plan may miss the point and still be on time: a single
#: ramp's start falls on a tick, so the profile's distance can be off by the
#: fraction of a tick it starts late.
ARRIVAL_SLACK_M = 0.5

#: How many ticks (beyond the *overrun* it is allowed) the ramp to the final
#: speed may end after the time and the plan still count as arriving at that
#: speed: a ramp's start falls on a tick, so a plan that ramps at the limit
#: may end up to a tick late, and on the last tick, with a fraction of a tick
#: left, the change still to make is within what the ramp gains in one.  The
#: speed is then at most ``rate x (tick x this + overrun)`` off.
FINAL_SPEED_SLACK_TICKS = 1.0

#: The least miss (m/s) of the final speed that counts: 0.1 m/s (0.36 km/h)
#: is well inside Euro NCAP's +-1 km/h speed tolerance, and below what a
#: speed read once a tick in a simulator can tell apart, so a gentler limit
#: or a finer tick than the tick-based slack above allows for is not
#: flagged for a fraction of that.
FINAL_SPEED_SLACK_MPS = 0.1

#: Bisection steps: 60 halvings take any speed interval to below 1e-15 m/s.
_BISECTIONS = 60


class ArrivalPlan:
    """What to do now: ramp to :attr:`target` at :attr:`rate`.

    Attributes:
        target: The speed (m/s) to ramp to now (the speed held, when it is
            already the entity's).
        rate: The rate (m/s², > 0) to ramp at.
        cruise: The speed (m/s) the plan holds before arriving (the final
            speed, for a single ramp to it).
        reachable: Whether the plan covers the distance in the time, to
            within :data:`ARRIVAL_SLACK_M`, and arrives at the final speed
            (:attr:`final_missed` is 0); ``False`` means it is the best the
            limits allow.
        error: How far (m) short of the point the plan arrives at the time
            (negative: past it).
        delay: How long (s) from now the ramp starts; the speed is held
            until then (0: at once).
        floored: Whether the plan holds the least speed it was given, so
            arrives early (by :attr:`error`, negative).
        final_missed: How far (m/s) below the final speed the plan is at
            the time (negative: above it), when not even its ramp to the
            final speed at the full rate ends in time (by more than
            :data:`FINAL_SPEED_SLACK_TICKS` and
            :data:`FINAL_SPEED_SLACK_MPS`); the speed it is at then is
            :attr:`target` less this.  Only that profile is judged: 0
            otherwise, and for no final speed -- so 0 does not say that
            every other plan arrives at its final speed (a floored one, or
            profile 3 at the limits, may not either).
    """

    target: float
    rate: float
    cruise: float
    reachable: bool
    error: float
    delay: float
    floored: bool
    final_missed: float

    def __init__(
        self,
        target: float,
        rate: float,
        cruise: float,
        error: float,
        delay: float = 0.0,
        floored: bool = False,
        final_missed: float = 0.0,
    ) -> None:
        self.target = float(target)
        self.rate = float(rate)
        self.cruise = float(cruise)
        self.error = float(error)
        self.delay = max(0.0, float(delay))
        self.final_missed = float(final_missed)
        self.reachable = abs(error) <= ARRIVAL_SLACK_M and self.final_missed == 0.0
        self.floored = bool(floored) and error < -ARRIVAL_SLACK_M

    def __repr__(self) -> str:
        return (
            f"ArrivalPlan(target={self.target:.3f}, rate={self.rate:.3f}, "
            f"cruise={self.cruise:.3f}, delay={self.delay:.4f}, "
            f"reachable={self.reachable})"
        )


def _rate(v_from: float, v_to: float, up: float, down: float) -> float:
    """The rate (m/s²) a change of speed from *v_from* to *v_to* takes."""
    return up if v_to > v_from else down


def _loss(v_from: float, v_to: float, up: float, down: float) -> float:
    """How much shorter (m) a full-rate ramp from *v_from* to *v_to* goes
    than *v_to* held for as long: ``(v_to - v_from)|v_to - v_from| / 2a``
    (negative for a ramp down, which goes further)."""
    change = v_to - v_from
    return change * abs(change) / (2.0 * _rate(v_from, v_to, up, down))


class _Profile:
    """The three-phase profile at the limits: its covered distance and how
    long its ramps take, as functions of the cruise speed."""

    v0: float
    vf: float
    has_final: bool
    time: float
    up: float
    down: float

    def __init__(
        self,
        v0: float,
        vf: float,
        has_final: bool,
        time: float,
        up: float,
        down: float,
    ) -> None:
        self.v0 = v0
        self.vf = vf
        self.has_final = has_final
        self.time = time
        self.up = up
        self.down = down

    def busy(self, cruise: float) -> float:
        """How long (s) the ramps to and from *cruise* take, less the time."""
        took = abs(cruise - self.v0) / _rate(self.v0, cruise, self.up, self.down)
        if self.has_final:
            took += abs(self.vf - cruise) / _rate(cruise, self.vf, self.up, self.down)
        return took - self.time

    def covered(self, cruise: float) -> float:
        """How far (m) the profile cruising at *cruise* goes in the time."""
        distance = cruise * self.time - _loss(self.v0, cruise, self.up, self.down)
        if self.has_final:
            # The ramp from the cruise to the final speed, ending on arrival:
            # (vf - vc)|vf - vc| / 2a further than the cruise held.
            change = self.vf - cruise
            rate = _rate(cruise, self.vf, self.up, self.down)
            distance += change * abs(change) / (2.0 * rate)
        return distance


def _ramp_length(v_from: float, v_to: float, up: float, down: float) -> float:
    """How far (m) a full-rate ramp from *v_from* to *v_to* goes."""
    if abs(v_to - v_from) <= 1e-12:
        return 0.0
    rate = _rate(v_from, v_to, up, down)
    return abs(v_to * v_to - v_from * v_from) / (2.0 * rate)


def _ramps_length(v0: float, cruise: float, vf: float, up: float, down: float) -> float:
    """How far (m) the full-rate ramps from *v0* to *cruise* and from it to
    *vf* go together."""
    return _ramp_length(v0, cruise, up, down) + _ramp_length(cruise, vf, up, down)


def _phases_covered(
    v0: float,
    cruise: float,
    held: float,
    vf: float,
    up: float,
    down: float,
    time: float,
) -> float:
    """How far (m) a full-rate ramp from *v0* to *cruise*, *cruise* held for
    *held* seconds, then the full-rate ramp to *vf* and *vf* held, goes in
    *time*."""
    first = _rate(v0, cruise, up, down)
    took = abs(cruise - v0) / first
    if time <= took:
        return _ramp_then_hold(v0, cruise, first, time)
    covered = 0.5 * (v0 + cruise) * took
    rest = time - took
    if rest <= held:
        return covered + cruise * rest
    covered += cruise * held
    rest -= held
    return covered + _ramp_then_hold(cruise, vf, _rate(cruise, vf, up, down), rest)


def _floored_plan(
    v0: float,
    distance: float,
    time: float,
    vf: float,
    floor: float,
    up: float,
    down: float,
    tick: float,
) -> ArrivalPlan:
    """Profile 3 at the least speed *floor* (> 0, at most *vf*) placed
    against *distance* rather than *time*: a full-rate ramp to the least
    cruise ``vc >= floor`` whose ramps fit in the distance, ``vc`` held,
    then the full-rate ramp to *vf* ending at the point.  No profile that
    stays at or above *floor* and arrives at *vf* gets there later, so it
    arrives early exactly when no such profile is on time: its
    :attr:`~ArrivalPlan.floored` is then ``True`` (its error, as every
    plan's, *distance* less what it covers in *time*, *vf* held once
    there).

    The ramps go further the further ``vc`` is below both ``v0`` and ``vf``
    (and as far for any ``vc`` between them), so ``vc`` is *floor* where its
    ramps fit, else found by bisection up to ``min(v0, vf)``; a cruise whose
    ramps leave less than a tick of it to hold is taken at that top, so an
    entity on its last ramp is not slowed for a moment.  Too near even for
    the ramp from ``v0`` to *vf*, it is made now, at the full rate.
    """
    top = max(floor, min(v0, vf))
    if _ramps_length(v0, floor, vf, up, down) <= distance:
        cruise = floor
    elif _ramps_length(v0, top, vf, up, down) <= distance:
        below, above = floor, top
        for _ in range(_BISECTIONS):
            middle = 0.5 * (below + above)
            if _ramps_length(v0, middle, vf, up, down) <= distance:
                above = middle
            else:
                below = middle
        cruise = above
        if distance - _ramps_length(v0, top, vf, up, down) <= top * tick:
            cruise = top
    else:
        rate = _rate(v0, vf, up, down)
        covered = _phases_covered(v0, v0, 0.0, vf, up, down, time)
        return ArrivalPlan(vf, rate, vf, distance - covered, floored=True)
    held = max((distance - _ramps_length(v0, cruise, vf, up, down)) / cruise, 0.0)
    error = distance - _phases_covered(v0, cruise, held, vf, up, down, time)
    if not math.isclose(cruise, v0, abs_tol=1e-6):
        return ArrivalPlan(
            cruise, _rate(v0, cruise, up, down), cruise, error, floored=True
        )
    if math.isclose(v0, vf, abs_tol=1e-9):
        return ArrivalPlan(v0, up, v0, error, floored=True)
    # The cruise held, then the ramp to the final speed at the full rate
    # (possibly between two ticks), as in profile 2.
    return ArrivalPlan(vf, _rate(v0, vf, up, down), vf, error, held, floored=True)


def _edge(profile: _Profile, inside: float, outside: float) -> float:
    """The cruise speed between *inside* (whose ramps fit in the time) and
    *outside* (whose do not) where they just fit."""
    for _ in range(_BISECTIONS):
        middle = 0.5 * (inside + outside)
        if profile.busy(middle) <= 0.0:
            inside = middle
        else:
            outside = middle
    return inside


def _ramp_then_hold(v0: float, target: float, rate: float, time: float) -> float:
    """How far (m) a ramp from *v0* to *target* at *rate*, then *target*
    held, goes in *time*."""
    took = abs(target - v0) / rate
    if took >= time:
        sign = 1.0 if target > v0 else -1.0
        return v0 * time + 0.5 * sign * rate * time * time
    return 0.5 * (v0 + target) * took + target * (time - took)


def trim_rate(
    speed: float, held: float, up: float, down: float, settle: float
) -> float:
    """The rate (m/s²) to change from *speed* to *held* at: over *settle*
    seconds, at most the limit (*up* or *down*); the limit for no
    *settle*."""
    limit = _rate(speed, held, up, down)
    change = abs(held - speed)
    if settle <= 0.0 or change <= 1e-12:
        return limit
    return min(limit, change / settle)


def _held_covered(
    speed: float, held: float, up: float, down: float, settle: float, time: float
) -> float:
    """How far (m) a change from *speed* to *held* (:func:`trim_rate`), then
    *held* kept, goes in *time*."""
    if abs(held - speed) <= 1e-12:
        return held * time
    rate = trim_rate(speed, held, up, down, settle)
    return _ramp_then_hold(speed, held, rate, time)


def trimmed_steady_speed(
    speed: float,
    distance: float,
    time: float,
    final_speed: float,
    max_acceleration: float,
    max_deceleration: float,
    trim: float,
    settle: float = 0.0,
    min_speed: float = 0.0,
) -> float:
    """The speed (m/s) to hold for a steady state: *final_speed* trimmed by
    at most the fraction *trim* so a change to it from *speed* -- over
    *settle* seconds, at most at the limit rate (:func:`trim_rate`) -- then
    it held, covers *distance* in *time* exactly.

    A plan that is kept while it predicts the arrival within a dead band
    enters its steady state up to that band early or late; holding the
    final speed exactly would keep that error to the point.  The covered
    distance rises with the held speed, so the speed is bisected; outside
    the trim it is clamped to the nearer edge (the error then only
    shrinks).  Without time left, or with a final speed of 0, the final
    speed itself.  It is not trimmed below *min_speed*.
    """
    vf = max(0.0, final_speed)
    if time <= 1e-9 or vf <= 0.0 or trim <= 0.0:
        return vf
    up = max_acceleration
    down = max_deceleration
    low = max(vf * (1.0 - trim), min(max(min_speed, 0.0), vf))
    high = vf * (1.0 + trim)
    if _held_covered(speed, low, up, down, settle, time) >= distance:
        return low
    if _held_covered(speed, high, up, down, settle, time) <= distance:
        return high
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        if _held_covered(speed, middle, up, down, settle, time) < distance:
            low = middle
        else:
            high = middle
    found: float = 0.5 * (low + high)
    return found


def latest_ramp_delay(
    speed: float,
    distance: float,
    time: float,
    final_speed: float,
    rate: float,
    overrun: float = 0.0,
) -> Optional[float]:
    """How long (s) to hold *speed* before ramping to *final_speed* at
    *rate* (then holding it) to cover *distance* in *time* exactly, or
    ``None`` when that profile cannot (no change of speed to make, the
    ramp would have to have started already, or it would not end in time).

    The closed form of the module: ``w = (D - vf T) / (v0 - vf) - ta / 2``,
    ``ta = |vf - v0| / rate``, taken when ``0 <= w <= T - ta + overrun`` (to
    within a nanosecond, clamped into it).  *overrun* (s) lets the ramp end
    that much after *time*: where the final speed is then held on to a
    point further on (a steady state), the profile still reaches that point
    on time -- ``vf T + (v0 - vf)(w + ta / 2)`` is the same equation with
    the steady state added to both sides -- only its first moments are not
    yet at the final speed.
    """
    change = final_speed - speed
    if abs(change) <= 1e-9 or rate <= 0.0:
        none: Optional[float] = None
        return none
    took = abs(change) / rate
    wait = (distance - final_speed * time) / (speed - final_speed) - 0.5 * took
    late = max(0.0, overrun)
    if wait < -1e-9 or wait + took > time + late + 1e-9:
        missing: Optional[float] = None
        return missing
    found: float = min(max(wait, 0.0), max(time - took + late, 0.0))
    return found


def final_missed_after(
    missed: float, final_speed: float, rate: float, distance: float
) -> float:
    """How far (m/s) below *final_speed* the entity is at its point (negative:
    above it; 0 once it is there), *missed* below it where a plan ends
    (:attr:`ArrivalPlan.final_missed`) and its ramp to it at *rate* going on
    for the *distance* (m) from there to the point (a steady state that
    follows the plan, which keeps ramping at the limit to the final speed
    before it holds it).  Judged by the distance, not a time: an entity
    short of its speed is also late, so ramps for longer than it was due
    to."""
    if missed == 0.0 or rate <= 0.0:
        return missed
    start = final_speed - missed
    sign = 1.0 if missed > 0.0 else -1.0
    # v^2 = v_s^2 +- 2 a d along the ramp.
    squared = start * start + 2.0 * sign * rate * max(distance, 0.0)
    left = final_speed - math.sqrt(max(squared, 0.0))
    if left * sign <= 0.0:
        return 0.0
    return left


def plan_arrival(
    speed: float,
    distance: float,
    time: float,
    final_speed: Optional[float],
    max_acceleration: float,
    max_deceleration: float,
    max_speed: float,
    tick: float = 0.0,
    hold: bool = False,
    overrun: float = 0.0,
    min_speed: float = 0.0,
) -> ArrivalPlan:
    """The ramp to start now to cover *distance* in *time* (see the module).

    Args:
        speed: The entity's pace now (m/s; below 0 reads as 0).
        distance: Metres left to its point (> 0).
        time: Seconds left until it is to be there (> 0).
        final_speed: The speed (m/s) to arrive at, or ``None`` for any;
            clamped into ``[0, max_speed]``.
        max_acceleration: The most the speed may rise (m/s², > 0).
        max_deceleration: The most it may fall (m/s², > 0).
        max_speed: The most it may be (m/s, > 0).
        tick: How long (s) until the plan is next made: a cruise with less
            than this left before its last ramp starts that ramp within it,
            at the limit (:attr:`ArrivalPlan.delay` from now), rather than a
            tick late at a rate above the limit.
        hold: With a final speed, keep the speed and change to the final
            speed at the full rate at the latest moment
            (:func:`latest_ramp_delay`), whenever that arrives on time,
            rather than ramp at the gentlest rate now.
        overrun: How long (s) past *time* that change at the full rate may
            end (:func:`latest_ramp_delay`): for a final speed held on to a
            point beyond (a steady state), so an entity a little ahead of
            its plan waits a moment longer instead of braking.
        min_speed: The least speed (m/s) to cruise at (see the module):
            clamped into ``[0, max_speed]``; a final speed below it is
            raised to it.

    Returns:
        The plan; its :attr:`~ArrivalPlan.reachable` says whether it arrives
        on time.
    """
    v0 = max(0.0, speed)
    up = max_acceleration
    down = max_deceleration
    cap = max_speed
    has_final = final_speed is not None
    vf = 0.0
    if final_speed is not None:
        wanted: float = final_speed
        vf = min(max(wanted, 0.0), cap)
    floor = min(max(min_speed, 0.0), cap)
    vf = max(vf, floor) if has_final else vf
    if time <= 1e-9:
        # No time left: as fast as allowed (or the final speed), late.
        late = vf if has_final else cap
        return ArrivalPlan(late, _rate(v0, late, up, down), late, distance)
    if has_final and floor > 0.0 and v0 >= floor - 1e-6:
        # Early even at the least speed, measured against the distance (on
        # its last ramp too, where the time left is short): its ramps placed
        # by the distance, so it still arrives at its final speed.  Not
        # early, the plan is made as without this.
        by_distance = _floored_plan(v0, distance, time, vf, floor, up, down, tick)
        if by_distance.floored:
            return by_distance
    latest: Optional[float] = None
    if has_final:
        latest = latest_ramp_delay(
            v0, distance, time, vf, _rate(v0, vf, up, down), overrun
        )
    if hold and latest is not None:
        # Held, then the change at the full rate at the latest moment.
        wait: float = latest
        return ArrivalPlan(vf, _rate(v0, vf, up, down), vf, 0.0, wait)
    if has_final:
        # 1. One ramp to the final speed, then the final speed held.
        if abs(v0 - vf) <= 1e-9:
            if abs(distance - vf * time) <= 1e-6 * max(1.0, distance):
                return ArrivalPlan(vf, up, vf, 0.0)
        else:
            took = 2.0 * (distance - vf * time) / (v0 - vf)
            if 1e-9 < took <= time + 1e-9:
                rate = abs(vf - v0) / took
                if rate <= _rate(v0, vf, up, down) * (1.0 + 1e-9):
                    return ArrivalPlan(vf, rate, vf, 0.0)
    if latest is not None:
        # 2. The speed held, then the change at the full rate at the latest
        # moment (possibly between two ticks): on the plan exactly.
        due: float = latest
        return ArrivalPlan(vf, _rate(v0, vf, up, down), vf, 0.0, due)
    # 3. Ramps at the limits about a cruise speed.
    profile = _Profile(v0, vf, has_final, time, up, down)
    best = min(v0, cap)
    if has_final and profile.busy(vf) < profile.busy(best):
        best = vf
    if profile.busy(best) > 0.0:
        # Not even the change to the final speed fits in the time: made at
        # full rate, late.  Covering the distance in the time or not, it
        # misses the final speed (unless only by the slack: a ramp at the
        # limit started on a tick, or the last tick's remainder).
        target = vf if has_final else best
        rate = _rate(v0, target, up, down)
        covered = _ramp_then_hold(v0, target, rate, time)
        missed = 0.0
        if has_final:
            # The ramp still has *late* seconds to go at the time.
            late = abs(target - v0) / rate - time
            if (
                late > FINAL_SPEED_SLACK_TICKS * tick + max(overrun, 0.0)
                and rate * late > FINAL_SPEED_SLACK_MPS
            ):
                missed = math.copysign(rate * late, target - v0)
        return ArrivalPlan(
            target, rate, target, distance - covered, final_missed=missed
        )
    high = cap if profile.busy(cap) <= 0.0 else _edge(profile, best, cap)
    low = 0.0 if profile.busy(0.0) <= 0.0 else _edge(profile, best, 0.0)
    if floor > low:
        # No cruise below the least speed (the fitting cruises are the
        # interval [low, high], so it fits unless it is above high).
        low = min(floor, high)
    if distance >= profile.covered(high):
        cruise = high
    elif distance <= profile.covered(low):
        cruise = low
    else:
        below, above = low, high
        for _ in range(_BISECTIONS):
            middle = 0.5 * (below + above)
            if profile.covered(middle) < distance:
                below = middle
            else:
                above = middle
        cruise = 0.5 * (below + above)
    error = distance - profile.covered(cruise)
    floored = floor > 0.0 and cruise <= floor + 1e-9 and cruise == low
    if math.isclose(cruise, v0, abs_tol=1e-6):
        if (
            has_final
            and not math.isclose(v0, vf, abs_tol=1e-9)
            and -profile.busy(cruise) <= tick
        ):
            # Cruising, its last ramp due within the tick: started now, over
            # all the time left (within the limit, since the ramp at the
            # limit fits in it), which goes at most the cruise left times
            # half the change of speed too far.
            early = 0.5 * (v0 + vf) * time
            return ArrivalPlan(vf, abs(vf - v0) / time, vf, distance - early)
        # Cruising already: held.
        return ArrivalPlan(v0, up, v0, error, floored=floored)
    return ArrivalPlan(
        cruise, _rate(v0, cruise, up, down), cruise, error, floored=floored
    )
