"""A LiDAR revolution's points dated and re-observed as a spinning sensor's.

CARLA casts each tick's arc at once; a turning sensor fires each ray at a
time of its own.  :func:`ray_times` says when the sensor fires each point's
ray, :func:`steady_revolution_start` when a revolution starts, kept on the
sensor's period, and :func:`spin_lidar_points` moves each point to where the
sensor would have seen it then.  It needs only numpy: :mod:`.measurements`
re-exports it beside the other conversions.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

__all__ = ["ray_times", "spin_lidar_points", "steady_revolution_start"]


def ray_times(
    points: npt.NDArray[np.float32], period: float, seam: float = 0.0
) -> npt.NDArray[np.float64]:
    """Seconds after a revolution's start a turning sensor fires each point's ray.

    hilspy dates the ray of azimuth ``atan2(y, x)`` (CARLA's sensor frame,
    clockwise from forward) ``azimuth / 360`` of *period* after the scan's
    timestamp, as the sensor fires it.

    For a positive, finite *period* every finite time is in
    ``[0, period)``.  hilspy fires a ray at the firing azimuth nearest it,
    and a revolution starts at its first firing: a ray less than *seam*
    degrees counterclockwise of forward is dated 0, as the revolution's
    first, not about a whole *period* late as its last (#4024).  The bridge
    passes the seam it bisected out of the codec (``_codec_seam`` in
    :mod:`.bridge`; about half a firing step past the first firing), to
    which a CARLA point's float32 azimuth and the radians here round.
    Without a seam (0: a codec whose channels fire forward at azimuths of
    their own dates such a ray near the end), a ray whose time the scaling
    rounds up to *period* (its angle a rounding error short of, or
    ``np.mod``'s, 2 pi) is dated just before *period* instead.  Any other
    time is as ``azimuth / 360`` of *period* gives it, and a *period* that
    is not positive and finite dates every ray so.
    """
    y, x = points[:, 1].astype(np.float64), points[:, 0].astype(np.float64)
    angles = np.mod(np.arctan2(y, x), 2.0 * np.pi)
    times = angles * (period / (2.0 * np.pi))
    if 0.0 < period < math.inf:
        late = times >= period
        if seam > 0.0:
            times[late | (angles > 2.0 * np.pi - math.radians(seam))] = 0.0
        else:
            times[late] = np.nextafter(period, 0.0)
    return times


def steady_revolution_start(
    measured: float, previous: float | None, period: float, gain: float = 0.2
) -> float:
    """When a revolution measured to start at *measured* is dated, *previous*
    being the last one's start.

    A turning sensor starts each revolution one *period* after the last, and
    its packets' times never step back.  CARLA's ticks come a few ms early or
    late on the wall clock, so the measured starts jitter; dated as they are,
    a revolution can start before the last one's packets end, which a viewer
    such as PandarView shows as a missing wedge.  The start therefore follows
    the period and only drifts later toward the measured one (*gain* of the
    difference): CARLA ticks no faster than the wall clock, so the measured
    starts do not run ahead for long.  Where one is a whole period off (a
    revolution missed, a stall) the stream restarts on it.  The points are
    re-observed for the start chosen (:func:`spin_lidar_points`), so the
    cloud stays right.

    A *measured* start that is not finite (a revolution without a point
    averages to NaN) is no measurement: the start follows the period from
    *previous*, so that one bad revolution does not date every later one
    NaN (#2742).  A non-finite *previous* counts as none.

    Raises:
        ValueError: *measured* is not finite and there is no *previous* to
            follow.
    """
    if previous is not None and not math.isfinite(previous):
        previous = None
    if not math.isfinite(measured):
        if previous is None:
            raise ValueError(f"a revolution measured to start at {measured}")
        return previous + period
    if previous is None:
        return measured
    expected = previous + period
    error = measured - expected
    if abs(error) >= period:
        return measured
    return expected + max(0.0, gain * error)


def spin_lidar_points(
    points: npt.NDArray[np.float32],
    measured: npt.NDArray[np.float64],
    motion: npt.NDArray[np.float64],
    timestamp: float,
    rays: npt.NDArray[np.float64],
) -> npt.NDArray[np.float32]:
    """Re-observe a revolution's points as a spinning sensor would have seen them.

    CARLA casts each tick's arc at once, from where the sensor was then
    (*measured*, per point); a turning sensor fires each ray at
    ``timestamp + rays`` (:func:`ray_times`).  Each point moves, with the
    sensor's *motion* then held constant (per point ``vx, vy, vz`` in m/s and
    ``wx, wy, wz`` in rad/s, CARLA's sensor frame, whose angular velocity
    follows the left-hand rule: ``wz`` turns x toward y), to where the sensor
    would have seen it at its ray's time -- small angles, first order -- so a
    driver correcting the motion over each point's time gets back a cloud of
    one instant.  *points* holds CARLA's ``x, y, z, intensity`` in its first
    four columns, ``[N, 4]`` or wider (the bridge passes each point's arc as a
    fifth); the result is ``[N, 4]``, those four.
    """
    # Differences first: epoch seconds do not fit a float32 (CARLA's points are).
    dt = (timestamp - np.asarray(measured, np.float64)) + np.asarray(rays, np.float64)
    # One column at a time, in order.
    vx = motion[:, 0] * dt
    vy = motion[:, 1] * dt
    vz = motion[:, 2] * dt
    wx = motion[:, 3] * dt
    wy = motion[:, 4] * dt
    wz = motion[:, 5] * dt
    a = points[:, 0] - vx
    b = points[:, 1] - vy
    c = points[:, 2] - vz
    out = np.empty((len(points), 4), np.float32)
    out[:, 0] = a - wy * c + wz * b
    out[:, 1] = b - wz * a + wx * c
    out[:, 2] = c - wx * b + wy * a
    out[:, 3] = points[:, 3]
    return out
