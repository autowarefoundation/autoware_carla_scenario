"""The time of a recording by how far along its drive an ego has come.

Played by the clock, a recording's road users are where they were so many
seconds into it, and an ego slower or faster than the recorded one meets
another scene than it did.  :class:`PlaceClock` plays it by *place* instead:
the time is when the recorded ego was where the ego now is, so a car that
pulled out as the recorded ego reached a junction pulls out as this one does.
That is what Autoware's perception reproducer does, and a T4 devkit's closed
loop in its ``reproducer`` mode.

The time never runs back.  Within :data:`REACH_M` of the recorded place it
runs at the clock's pace, so what the recorded ego waited through (a red light)
takes as long again; outside it, it waits for an ego behind and catches up at
once with one ahead.

An ego that stands still short of where the recorded one drove on would stop
the recording, and with it whatever it is waiting for: a crossing car that
never comes past, a light that never turns.  So once it has stood for
*standstill_s* the clock runs again until it moves.  The reproducer has no such
rule (the devkit puts the ego back on the recording instead).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from ..kinematics.angle import normalize_angle_rad

__all__ = ["EgoPath", "PlaceClock"]

#: How far along the recorded path the recording may be ahead of or behind the
#: ego and still run at the clock's pace (m): the reproducer's search radius.
REACH_M = 1.5
#: How far on from its last place the ego is looked for (m): not so far that a
#: path passing one place twice is taken up at the second pass.
_LOOK_AHEAD_M = 10.0
#: How far the ego may head from the recorded one and still be at its place.
_HEADING_GATE_RAD = math.pi / 4.0
#: The recorded ego has moved once it is this far from where it was last taken
#: to be (m): the jitter of one standing adds up to no distance.
_STEP_M = 0.2
#: An ego slower than this stands (m/s).
_STANDING_MPS = 0.1


@dataclass(frozen=True)
class EgoPath:
    """The recorded ego's drive.

    Attributes:
        times_s: ``(N,)`` sample times, strictly increasing, seconds from the
            recording's first frame.
        places: ``(N, 2)`` its box's centre, ``map`` frame (m).
        yaws: ``(N,)`` its heading, ``map`` frame (rad).
    """

    times_s: npt.NDArray[np.float64]
    places: npt.NDArray[np.float64]
    yaws: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        n = len(self.times_s)
        if n == 0:
            raise ValueError("the recorded ego has no samples")
        if self.places.shape != (n, 2) or self.yaws.shape != (n,):
            raise ValueError(
                f"the recorded ego has {n} times, places {self.places.shape} "
                f"and yaws {self.yaws.shape}"
            )
        if not bool(np.all(np.diff(self.times_s) > 0.0)):
            raise ValueError("the recorded ego's times are not increasing")
        for name, values in (("places", self.places), ("yaws", self.yaws)):
            if not bool(np.all(np.isfinite(values))):
                raise ValueError(f"the recorded ego's {name} are not all finite")


class PlaceClock:
    """The time of a recording by an ego's place along *path*.

    Args:
        path: The recorded ego's drive.
        start_s: The recording's time to start from.
        standstill_s: How long the ego stands before the clock runs on (s).
    """

    def __init__(self, path: EgoPath, start_s: float, standstill_s: float) -> None:
        # Where it was, and when it was last there: it stood in between.
        kept, left = [0], [0]
        for i in range(1, len(path.times_s)):
            if math.dist(path.places[i], path.places[kept[-1]]) >= _STEP_M:
                kept.append(i)
                left.append(i)
            left[-1] = i
        self._came = path.times_s[kept]
        self._left = path.times_s[left]
        self._places = path.places[kept]
        self._yaws = path.yaws[kept]
        steps = np.hypot(*np.diff(self._places, axis=0).T)
        self._along = np.concatenate([[0.0], np.cumsum(steps)])
        self._standstill_s = standstill_s
        self._stood_s = 0.0
        self._time_s = start_s
        self._at_m = float(
            np.interp(
                start_s,
                np.stack([self._came, self._left], axis=1).ravel(),
                np.repeat(self._along, 2),
            )
        )

    @property
    def time_s(self) -> float:
        """The recording's time now (s)."""
        return self._time_s

    def advance(self, x: float, y: float, yaw: float, speed: float, dt: float) -> float:
        """The recording's time *dt* seconds on, with the ego's centre at
        ``(x, y)`` (``map`` frame, m), heading *yaw* (rad), at *speed* (m/s)."""
        self._at_m = self._locate(x, y, yaw)
        self._stood_s = self._stood_s + dt if speed < _STANDING_MPS else 0.0
        due = self._time_s + dt
        if self._stood_s <= self._standstill_s:
            due = min(due, self._time_at(self._at_m + REACH_M))
        # One that is ahead of the recording takes it along.
        self._time_s = max(self._time_s, due, self._time_at(self._at_m - REACH_M))
        return self._time_s

    def run_on(self, dt: float) -> float:
        """The recording's time *dt* seconds on by the clock."""
        self._time_s += dt
        return self._time_s

    def _time_at(self, along: float) -> float:
        """When the recorded ego was last *along* its path: never left its end,
        and was on it from the start."""
        if along >= self._along[-1]:
            return math.inf
        if along < 0.0:
            return -math.inf
        i = int(np.searchsorted(self._along, along, side="right")) - 1
        part = (along - float(self._along[i])) / float(
            self._along[i + 1] - self._along[i]
        )
        left = float(self._left[i])
        return left + part * (float(self._came[i + 1]) - left)

    def _locate(self, x: float, y: float, yaw: float) -> float:
        """How far along the path the ego is: at the place nearest it, from
        where it last was on; there still where it heads another way."""
        first = max(int(np.searchsorted(self._along, self._at_m, side="right")) - 1, 0)
        last = int(np.searchsorted(self._along, self._at_m + _LOOK_AHEAD_M))
        best, at = math.inf, self._at_m
        for i in range(first, min(last, len(self._along) - 1)):
            if abs(normalize_angle_rad(yaw - float(self._yaws[i]))) > _HEADING_GATE_RAD:
                continue
            (x0, y0), (x1, y1) = self._places[i].tolist(), self._places[i + 1].tolist()
            length = float(self._along[i + 1] - self._along[i])
            part = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / length**2
            # Not behind where it last was, on the first segment.
            least = max(self._at_m - float(self._along[i]), 0.0) / length
            part = min(max(part, least), 1.0)
            off = math.hypot(x - x0 - part * (x1 - x0), y - y0 - part * (y1 - y0))
            if off < best - 1e-9:
                best, at = off, float(self._along[i]) + part * length
        return at
