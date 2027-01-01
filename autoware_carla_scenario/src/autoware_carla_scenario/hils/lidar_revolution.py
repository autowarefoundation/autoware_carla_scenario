"""A LiDAR's per-tick arcs, gathered into the whole revolutions a sensor sends.

hilspy's ``lidar:MODEL`` codec encodes one *revolution* into a sensor's
packets, while CARLA measures the arc a LiDAR sweeps in one tick;
:class:`LidarRevolution` adds the arcs up and hands back the points of each
revolution.  It needs only numpy: :mod:`.measurements` re-exports it beside
the other conversions.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import numpy.typing as npt

from ..number_settings import is_finite
from ..value_text import shown

__all__ = ["LidarRevolution"]

#: An arc this close to a whole revolution completes it (float sums of tick
#: lengths fall a hair short).
_REVOLUTION_TOLERANCE_DEG = 1e-3

#: A point this far short of a revolution's start, by its azimuth, is one at
#: the start: float rounding in CARLA's angle and in ``atan2`` must not put
#: the ray that starts a revolution at the end of the one before (a ray is a
#: hundredth of a degree or more from the next).
_START_TOLERANCE_DEG = 1e-3

#: An arc this close to a whole number of world ticks, relative to it, is
#: one (simulated times are doubles: their differences are exact to far
#: less), and one that is not cannot be (the world does not tick at a fixed
#: step).
_WHOLE_TICKS = 1e-6


def _angles(points: npt.NDArray[np.float32], fov: float) -> npt.NDArray[np.float64]:
    """The horizontal angle each of *points* was measured at, in [0, *fov*).

    CARLA's ray-cast LiDAR turns its horizontal angle ``h`` through
    [0, horizontal_fov), from 0 when spawned, and shoots its rays at yaw
    ``h - horizontal_fov / 2``: a point's azimuth (``atan2(y, x)`` in CARLA's
    sensor frame, y right) plus half the field of view is the angle ``h`` it
    was measured at.
    """
    x = points[:, 0].astype(np.float64)
    y = points[:, 1].astype(np.float64)
    return (np.degrees(np.arctan2(y, x)) + 0.5 * fov) % fov


def _arc_start(
    points: npt.NDArray[np.float32],
    arc: float,
    tick: float,
    fov: float,
) -> Tuple[float, float]:
    """Where an arc of *arc* degrees (less than *fov*) started, from its
    points, and how many degrees before that it may have started.

    The arc's points leave out the angle it did not sweep, ``fov - arc``
    degrees or more: the point after the widest gap between them is the
    first of the arc.  -1 when the arc has no points, or no gap that wide
    (missing hits can only widen gaps).

    CARLA measures one world tick, *tick* degrees, per measurement.  An arc
    of two whole ticks or more whose points span no more than one tick is
    one whose measurements before were lost on the way (#1128): its points
    are the last tick's alone, and the first of them is where that tick
    started, ``arc - tick`` degrees after the arc did.  Any other arc swept
    all of its points: one tick, a long one where the world does not tick
    at a fixed step (or ticks longer than *tick* says), or the whole arc
    where a renderer sweeps the time since the last measurement it rendered
    (carla_canvas, after a frame it did not render); its first point is
    where it started.

    Rays that hit nothing leave no point, so the arc may have started before
    its first point by as much as the arc (or the last tick) exceeds the
    span of its points: the second number, 0 or more.
    """
    if points.shape[0] == 0:
        return -1.0, 0.0
    angles = np.sort(_angles(points, fov))
    gaps = np.diff(np.concatenate((angles, angles[:1] + fov)))
    widest = int(np.argmax(gaps))
    if float(gaps[widest]) + _REVOLUTION_TOLERANCE_DEG < fov - arc:
        return -1.0, 0.0
    first = float(angles[(widest + 1) % angles.shape[0]])
    span = (float(angles[widest]) - first) % fov
    ticks = round(arc / tick)
    if (
        ticks >= 2
        and abs(arc - ticks * tick) <= _WHOLE_TICKS * arc
        and span < tick + _START_TOLERANCE_DEG
    ):
        return (first - (arc - tick)) % fov, max(0.0, tick - span)
    return first, max(0.0, arc - span)


class LidarRevolution:
    """Gathers a LiDAR's per-tick arcs into whole revolutions.

    A revolution is one sweep of the field of view, ``horizontal_fov``
    degrees (CARLA turns the LiDAR's horizontal angle through [0, fov), its
    rays covering azimuths [-fov/2, fov/2)).  A measurement sweeps
    ``rotation_frequency * horizontal_fov * dt`` degrees, ``dt`` being the
    simulated time since the previous one: CARLA sweeps one world tick per
    measurement and measures every tick, so that time is the tick's, or the
    ticks' whose measurements were lost.  A ``sensor_tick`` longer than the
    world's tick breaks that (CARLA still sweeps one tick per measurement,
    so the LiDAR no longer turns at ``rotation_frequency``):
    :mod:`.config` refuses a LiDAR with one.  :meth:`add` returns the points
    of a revolution once the arcs add up to one, and keeps the rest for the
    next: the arc that completes a revolution is split at the azimuth where
    the revolution started, so each one covers the field of view once.  A
    LiDAR that turns once a tick yields each measurement as it comes, and
    so does an arc of a whole revolution or more (a slow tick): it covers
    every azimuth already, and the partial revolution gathered before it,
    measured earlier at the same azimuths, is dropped.

    Revolutions start where the first arc with points starts, read off its
    points, and again after a new episode or an arc of a whole revolution
    or more; the angles swept in between are the simulated time's.  Given
    *start_angle*, they start there instead, where a codec dates a
    revolution from: the angle swept before the sweep first reaches it (from
    where the arcs started, as above) belongs to no whole revolution, and its
    points are dropped.  The
    first measurements a sensor takes need not arrive (CARLA turns a LiDAR
    from the tick it is spawned on, listened to or not), so where it
    started, at horizontal angle 0, is not where the first arc that arrives
    does.  Nor need the ones right after an arc of a whole revolution: the
    arc that arrives next spans the lost ticks too but holds the points of
    its own tick alone (#1128).

    A measurement's ``horizontal_angle`` cannot tell instead: CARLA's
    ``sensor.lidar.ray_cast`` sends 0 there, always (ARayCastLidar turns the
    angle of the SemanticLidarData it inherits, and sends a LidarData of its
    own whose angle nothing sets).

    Args:
        rotation_frequency: The blueprint's ``rotation_frequency``, Hz.
        first_dt: The simulated time the first measurement covers (the
            world's tick length).
        horizontal_fov: The blueprint's ``horizontal_fov``, degrees, in
            (0, 360].
        start_angle: The sensor's horizontal angle (CARLA's, from 0 when
            spawned: azimuth plus half the field of view) every revolution
            starts at, in degrees; ``None`` for where the arcs start.
            ``horizontal_fov / 2`` is azimuth 0, where hilspy's rotating
            ``lidar:MODEL`` codecs date a revolution from (#3989).
    """

    _fov: float
    _start_angle: Optional[float]
    _per_second: float
    _first_dt: float
    _time: Optional[float]
    #: Degrees swept since the current revolution started (negative: the
    #: degrees still to sweep before it starts, at :attr:`_start_angle`).
    _swept: float
    #: The sensor's horizontal angle at which the current revolution
    #: started, in degrees, modulo the field of view.
    _start: float
    #: Whether :attr:`_start` was read off the points since the revolutions
    #: last started over.
    _anchored: bool
    #: With :attr:`_start_angle`, how many degrees the sweep believed may
    #: still be ahead of the sensor's (:meth:`_catch_up`).
    _slack: float
    _parts: List[npt.NDArray[np.float32]]
    #: The simulated time the last revolution :meth:`add` returned started.
    _start_time: Optional[float]
    #: With :attr:`_start_angle`, the simulated time the last revolution
    #: :meth:`add` returned ended, since the revolutions last started over.
    _last_end: Optional[float]

    def __init__(
        self,
        rotation_frequency: float,
        first_dt: float,
        horizontal_fov: float = 360.0,
        start_angle: Optional[float] = None,
    ) -> None:
        # NaN compares false with everything, so it passes the check below,
        # and an infinite frequency or tick sweeps an infinite arc.  An int
        # too big for a float (10**400) is refused as an infinity is (#4576).
        if not (is_finite(rotation_frequency) and is_finite(first_dt)):
            raise ValueError(
                "rotation_frequency and first_dt must be finite, "
                f"not {shown(rotation_frequency)} and {shown(first_dt)}"
            )
        if rotation_frequency <= 0.0 or first_dt <= 0.0:
            raise ValueError("rotation_frequency and first_dt must be positive")
        if not 0.0 < horizontal_fov <= 360.0:
            raise ValueError(
                f"horizontal_fov must be in (0, 360] degrees, not {horizontal_fov}"
            )
        if start_angle is not None and not is_finite(start_angle):
            raise ValueError(f"start_angle must be finite, not {shown(start_angle)}")
        self._fov = horizontal_fov
        self._start_angle = (
            None if start_angle is None else start_angle % horizontal_fov
        )
        self._per_second = horizontal_fov * rotation_frequency
        self._first_dt = first_dt
        self._time = None
        self._swept = 0.0
        self._start = 0.0
        self._anchored = False
        self._slack = 0.0
        self._parts = []
        self._start_time = None
        self._last_end = None

    @property
    def start_time(self) -> Optional[float]:
        """The simulated time (the measurements' timestamps' clock) at which
        the last revolution :meth:`add` returned started: a period before it
        ended, which is where the arc completing it crossed the revolution's
        end (that arc's measurement time for an arc of a whole revolution or
        more).  ``None`` before the first."""
        return self._start_time

    @property
    def start_angle(self) -> Optional[float]:
        """The horizontal angle revolutions start at, modulo the field of
        view; ``None`` where the arcs start."""
        return self._start_angle

    @property
    def tick(self) -> float:
        """The world's tick length, seconds (``first_dt``)."""
        return self._first_dt

    @property
    def period(self) -> float:
        """Seconds a revolution takes."""
        return self._fov / self._per_second

    def add(
        self, time: float, points: npt.NDArray[np.float32]
    ) -> Optional[npt.NDArray[np.float32]]:
        """Add the measurement taken at *time*; a whole revolution, or ``None``."""
        previous = self._time
        if previous is None:
            dt = self._first_dt
        else:
            dt = time - previous
        if dt <= 0.0:  # a new episode, its clock restarted: start over
            self._parts.clear()
            self._swept = 0.0
            self._start = 0.0
            self._anchored = False
            self._last_end = None
            dt = self._first_dt
        self._time = time
        arc = self._per_second * dt
        before = self._swept
        swept = before + arc
        fov = self._fov
        if (
            self._anchored
            and self._start_angle is not None
            and self._slack > 0.0
            and arc + _REVOLUTION_TOLERANCE_DEG < fov
            and len(points)
        ):
            # The sweep believed is ahead of the sensor's by the lag.
            lag = self._catch_up(points, before, arc)
            before -= lag
            swept -= lag
        if not self._anchored and arc + _REVOLUTION_TOLERANCE_DEG < fov:
            tick = self._per_second * self._first_dt
            start, slack = _arc_start(points, arc, tick, fov)
            if start >= 0.0:
                self._start = (start - before) % fov
                self._anchored = True
                self._slack = slack
                if self._start_angle is not None:
                    # Move the revolution's start on to start_angle: the
                    # angle swept before the sweep reaches it is part of no
                    # whole revolution (negative degrees swept until it does).
                    # Up to *slack* before the first point read off, the
                    # sweep may have reached it already, its rays hitting
                    # nothing.
                    ahead = (
                        self._start_angle - self._start + _START_TOLERANCE_DEG
                    ) % fov - _START_TOLERANCE_DEG
                    if ahead > fov - slack + before:
                        ahead -= fov
                    self._start = self._start_angle
                    before -= ahead
                    swept -= ahead
                    began = time - swept / self._per_second
                    if (
                        self._last_end is not None
                        and began < self._last_end - _WHOLE_TICKS * self.period
                    ):
                        # Never before the last revolution ended (an arc
                        # of a whole revolution, which the slack reaches
                        # back into): a scan is a period long, and the
                        # next must not start inside it.
                        before -= fov
                        swept -= fov
                    self._parts = [p[self._relative(p) < before] for p in self._parts]
        if before < 0.0:
            if arc + _REVOLUTION_TOLERANCE_DEG < fov:
                # Only the points the sweep took past the revolution's start
                # are its own.
                points = points[self._relative(points) < swept]
            else:
                # An arc of a whole revolution is one, wherever it started.
                swept = arc
        if swept + _REVOLUTION_TOLERANCE_DEG < fov:
            self._parts.append(points)
            self._swept = swept
            return None
        if arc + _REVOLUTION_TOLERANCE_DEG >= fov:
            # The arc alone covers every azimuth: it is the revolution, and
            # the next one starts where it ended.
            self._parts = []
            self._swept = 0.0
            self._start = (self._start + swept) % fov
            # Not every renderer sweeps the whole arc (carla_canvas sweeps
            # one revolution at most): the next arc's points tell.
            self._anchored = False
            self._start_time = time - self.period
            if self._start_angle is not None:
                self._last_end = time
            return points
        leftover = swept - fov
        # Where the arc crossed the revolution's end, in simulated time.
        self._start_time = time - max(leftover, 0.0) / self._per_second - self.period
        if self._start_angle is not None:
            self._last_end = self._start_time + self.period
        if leftover < _REVOLUTION_TOLERANCE_DEG:
            # The arc ends on the revolution's end (a sweep dividing fov).
            # The next one starts where it did end, a hair either side of it
            # (float sums of tick lengths), so that hairs do not add up.
            self._parts.append(points)
            self._swept = 0.0
            self._start = (self._start + leftover) % fov
            if len(self._parts) == 1:
                revolution = self._parts[0]
            else:
                revolution = np.concatenate(self._parts)
            self._parts = []
            return revolution
        # The arc runs past the revolution's end: split it by each point's
        # azimuth, not by its place in the buffer.  CARLA lays the points out
        # channel by channel, each channel's in the order it turned, so the
        # first part of the buffer is the first channels' whole arc, not the
        # first part of the arc.  Relative to the revolution's start, the arc
        # covers [before, fov) then [0, leftover); half way through the angle
        # it did not sweep, [leftover, before), is the cut furthest from both.
        relative = self._relative(points)
        ends = relative >= 0.5 * (leftover + before)
        self._parts.append(points[ends])
        self._swept = leftover
        revolution = np.concatenate(self._parts)
        self._parts = [points[~ends]]
        return revolution

    def _catch_up(
        self, points: npt.NDArray[np.float32], before: float, arc: float
    ) -> float:
        """Degrees the sweep believed is ahead of the sensor's, as an arc
        swept from *before* (relative to the revolution's start) shows; 0 or
        more.

        The sweep is read off the first arc's first point, which is where the
        arc started only if its leading rays hit something: the sweep
        believed may be ahead by as much as the slack :func:`_arc_start`
        gave.  Where a revolution starts at the start angle, not at that
        point, it would put the rays at the seam into two revolutions and
        date them late (#3989).  An arc with points before where the sweep
        believed it started (within the slack left) shows by how much; its
        last point bounds what may be left.
        """
        fov = self._fov
        relative = (
            _angles(points, fov) - (self._start + before) + _START_TOLERANCE_DEG
        ) % fov - _START_TOLERANCE_DEG
        lag = 0.0
        early = relative >= max(arc, fov - self._slack - _START_TOLERANCE_DEG)
        if early.any():
            lag = min(self._slack, fov - float(relative[early].min()))
            self._slack -= lag
            relative = np.where(early, relative - fov, relative) + lag
        self._slack = min(self._slack, max(0.0, arc - float(relative.max())))
        return lag

    def _relative(self, points: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        """Degrees each of *points* was measured after the revolution's start,
        in [-tolerance, fov - tolerance): a point a hair before the start, by
        float rounding, is the one at it."""
        fov = self._fov
        return (
            _angles(points, fov) + (_START_TOLERANCE_DEG - self._start)
        ) % fov - _START_TOLERANCE_DEG
