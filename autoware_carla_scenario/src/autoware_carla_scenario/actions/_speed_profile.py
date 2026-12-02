"""A speed that ramps at a constant rate from one value to another, then holds.

The pace of an untimed path run (:class:`~._trajectory_run.TrajectoryRun`
without a time reference: a ``RoutingAction`` in ``follow`` or ``position``
mode with no waypoint times) when it is given an acceleration
(``RoutingAction(acceleration=...)``), or when a
:class:`~.follow_speed.FollowSpeedAction` changes it mid-run.  What Euro NCAP's
targets do: a lead car braking at -4 m/s² to a standstill (CCRb), a crossing
car pulling away at 2 m/s² to its test speed (CCCscp).

The ramp is exact on the scenario clock: from its start time ``t0`` at speed
``v0`` it changes the speed by ``rate`` m/s every second towards ``v1``,
reached after ``T = |v1 - v0| / rate``, and holds ``v1`` from then on.  The
distance covered ``τ`` seconds in is ``v0 τ ± ½ rate τ²`` during the ramp and
the ramp's ``(v0 + v1) / 2 · T`` plus ``v1 (τ - T)`` after it; the time it
takes to cover a distance is that, solved for ``τ``.  A ramp to 0 covers its
ramp distance and no more: the entity stands there.
"""

from __future__ import annotations

import math
from typing import Optional

__all__ = ["SpeedRamp"]


def _check(name: str, value: float, *, positive: bool) -> float:
    """*value* as a float, refused if not finite, a boolean, or below 0 (at
    or below 0 where it must be *positive*)."""
    if isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, not {value!r}")
    if positive and value <= 0.0:
        raise ValueError(f"{name} must be positive, not {value!r}")
    if value < 0.0:
        raise ValueError(f"{name} must not be negative, not {value!r}")
    return float(value)


class SpeedRamp:
    """A speed ramping at *rate* from *initial* to *target*, from *start* on.

    Before *start* the speed is *initial*: the ramp is the pace from then on,
    and a time before it reads as the constant speed it began from.

    Args:
        start: The scenario time (s) the ramp starts at.
        initial: The speed (m/s) at *start*; not negative.
        target: The speed (m/s) ramped to, and held after; not negative.
            0 stops the entity, which then stands.
        rate: How fast the speed changes, up or down (m/s², > 0).

    Raises:
        ValueError: If a speed is negative, the rate is not positive, or any
            of them is not finite or is a boolean.
    """

    start: float
    initial: float
    target: float
    rate: float
    _duration: float
    _ramp_distance: float

    def __init__(
        self, start: float, initial: float, target: float, rate: float
    ) -> None:
        if isinstance(start, bool) or not math.isfinite(start):
            raise ValueError(f"start must be a finite time, not {start!r}")
        self.start = float(start)
        self.initial = _check("initial speed", initial, positive=False)
        self.target = _check("target speed", target, positive=False)
        self.rate = _check("rate", rate, positive=True)
        self._duration = abs(self.target - self.initial) / self.rate
        self._ramp_distance = 0.5 * (self.initial + self.target) * self._duration

    @property
    def duration(self) -> float:
        """How long the ramp takes (s): 0 when there is nothing to change."""
        return self._duration

    @property
    def ramp_distance(self) -> float:
        """How far the entity goes during the ramp (m)."""
        return self._ramp_distance

    @property
    def end(self) -> float:
        """The scenario time (s) the ramp reaches its target speed."""
        return self.start + self._duration

    @property
    def stops(self) -> bool:
        """Whether the ramp ends at a standstill (its target is 0)."""
        return self.target <= 0.0

    def _sign(self) -> float:
        """+1 for a ramp up, -1 for one down (and for none)."""
        return 1.0 if self.target > self.initial else -1.0

    def speed_at(self, time: float) -> float:
        """The speed (m/s) at scenario time *time*."""
        tau = time - self.start
        if tau <= 0.0:
            return self.initial
        if tau >= self._duration:
            return self.target
        return max(0.0, self.initial + self._sign() * self.rate * tau)

    def distance_at(self, time: float) -> float:
        """How far (m) the entity has gone from *start* by *time*; negative
        before *start*, at the initial speed."""
        tau = time - self.start
        if tau <= 0.0:
            return self.initial * tau
        if tau >= self._duration:
            return self._ramp_distance + self.target * (tau - self._duration)
        return self.initial * tau + 0.5 * self._sign() * self.rate * tau * tau

    def distance_between(self, begin: float, finish: float) -> float:
        """How far (m) the entity goes from scenario time *begin* to *finish*."""
        return self.distance_at(finish) - self.distance_at(begin)

    def time_into(self, distance: float) -> Optional[float]:
        """How long (s) after *start* the entity is *distance* (m, not
        negative) from where it was then; ``None`` if it never gets there."""
        if distance <= 0.0:
            return 0.0
        if distance <= self._ramp_distance:
            # v0 τ ± ½ a τ² = d, the root it reaches first, written as
            # 2d / (v0 + sqrt(v0² ± 2ad)) so that v0 = 0 needs no division
            # by the rate and a stop's last metre loses nothing to rounding.
            square = (
                self.initial * self.initial + 2.0 * self._sign() * self.rate * distance
            )
            below = self.initial + math.sqrt(max(0.0, square))
            if below <= 0.0:
                return 0.0
            return 2.0 * distance / below
        if self.target <= 0.0:
            return None
        return self._duration + (distance - self._ramp_distance) / self.target

    def seconds_to_cover(self, time: float, distance: float) -> Optional[float]:
        """How long (s) the entity takes, from scenario time *time*, to go
        *distance* (m, not negative) further; ``None`` if it stops first."""
        if distance <= 0.0:
            return 0.0
        if time < self.start:
            before = self.initial * (self.start - time)
            if distance <= before:
                return distance / self.initial
            rest = self.time_into(distance - before)
            if rest is None:
                return None
            later: float = rest
            return (self.start - time) + later
        into = self.time_into(self.distance_at(time) + distance)
        if into is None:
            return None
        found: float = into
        return max(0.0, self.start + found - time)

    def left_to_stop(self, time: float) -> Optional[float]:
        """How far (m) a stopping ramp still goes from *time* until it stands;
        ``None`` for one that does not stop."""
        if not self.stops:
            return None
        return max(0.0, self._ramp_distance - self.distance_at(time))

    def at_rest(self, time: float) -> bool:
        """Whether a stopping ramp has stopped by *time*."""
        return self.stops and time >= self.end - 1e-9
