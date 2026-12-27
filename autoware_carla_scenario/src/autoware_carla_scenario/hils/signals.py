"""The ego's state as named signals, the values a device's message fields are filled from.

:class:`EgoState` is what the bridge reads of the ego on each tick, in CARLA's
terms (Unreal's left-handed world: x forward/east, y right/south, z up;
metres, degrees).  :func:`ego_signals` turns it into :data:`SIGNALS`: speeds
and accelerations in the vehicle frame (x forward, y left, z up, as ROS and
vehicle buses have them), the geodetic position and NED velocities a GNSS
receiver reports, and the driver's controls.  Nothing here imports CARLA, so
a configuration can be checked against the signals where it is not installed.

North is true north.  CARLA's world -y is the map's *grid* north, which a
projected geo-reference (a transverse Mercator away from its central
meridian, say) turns from true north by the meridian convergence; the bridge
measures that turn at the ego from the map's geolocation
(:func:`grid_north_bearing`, :attr:`EgoState.grid_north`), and the heading,
the course and the NED velocities are turned by it, so they agree with the
latitude and longitude the same signals report (#4340).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from ..utils.body_axes import body_axes

__all__ = ["SIGNALS", "EgoState", "ego_signals", "grid_north_bearing"]

Vector = Tuple[float, float, float]

# WGS84, the datum of CARLA's geolocation.
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)

#: Every signal :func:`ego_signals` gives, with its unit and meaning.
SIGNALS: Dict[str, str] = {
    "time": "s; simulation time (the world's elapsed seconds)",
    "frame": "the world's frame number",
    "x": "m; world x (CARLA)",
    "y": "m; world y (CARLA: right-handed y negated)",
    "z": "m; world z",
    "roll": "deg; CARLA rotation",
    "pitch": "deg; CARLA rotation",
    "yaw": "deg; CARLA rotation (clockwise from world x, seen from above)",
    "heading": "deg; clockwise from true north, [0, 360)",
    "latitude": "deg; WGS84, from the map's geo-reference",
    "longitude": "deg",
    "altitude": "m",
    "latitude_rad": "rad",
    "longitude_rad": "rad",
    "velocity_north": "m/s; true north",
    "velocity_east": "m/s; true east",
    "velocity_up": "m/s",
    "course": "deg; course over ground, clockwise from true north, [0, 360); "
    "0 at rest",
    "speed": "m/s; magnitude of the velocity",
    "speed_kmh": "km/h",
    "longitudinal_velocity": "m/s; vehicle frame, forward",
    "lateral_velocity": "m/s; vehicle frame, left",
    "vertical_velocity": "m/s; vehicle frame, up",
    "longitudinal_acceleration": "m/s^2; vehicle frame, forward",
    "lateral_acceleration": "m/s^2; vehicle frame, left",
    "vertical_acceleration": "m/s^2; vehicle frame, up",
    "roll_rate": "deg/s; about the vehicle's x, right-handed",
    "pitch_rate": "deg/s; about the vehicle's y (left), right-handed",
    "yaw_rate": "deg/s; about the vehicle's z, counter-clockwise positive",
    "yaw_rate_rad": "rad/s",
    "throttle": "[0, 1]",
    "brake": "[0, 1]",
    "steer": "[-1, 1]; positive to the right (CARLA)",
    "hand_brake": "0 or 1",
    "reverse": "0 or 1",
    "gear": "CARLA's gear number",
}


@dataclass(frozen=True)
class EgoState:
    """What the bridge reads of the ego on one tick, in CARLA's terms.

    Attributes:
        time: The world's elapsed seconds.
        frame: The world's frame.
        location: World location, metres.
        rotation: ``(pitch, yaw, roll)``, degrees.
        velocity: World velocity, m/s.
        acceleration: World acceleration, m/s^2.
        angular_velocity: World angular velocity, deg/s (CARLA's,
            left-handed: positive yaw turns right).
        geolocation: ``(latitude, longitude, altitude)``: degrees and metres.
        throttle, brake, steer, hand_brake, reverse, gear: The vehicle's
            control as last applied.
        grid_north: The true bearing of world -y (the map's grid north) at
            the ego, degrees clockwise from true north: the meridian
            convergence, with the sign that turns a bearing on the grid into
            a true one (:func:`grid_north_bearing`).  0 where grid north is
            true north, or where the map gives no geolocation to measure it.
    """

    time: float
    frame: int
    location: Vector
    rotation: Vector
    velocity: Vector = (0.0, 0.0, 0.0)
    acceleration: Vector = (0.0, 0.0, 0.0)
    angular_velocity: Vector = (0.0, 0.0, 0.0)
    geolocation: Vector = (0.0, 0.0, 0.0)
    throttle: float = 0.0
    brake: float = 0.0
    steer: float = 0.0
    hand_brake: bool = False
    reverse: bool = False
    gear: int = 0
    grid_north: float = 0.0


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _to_body(v: Vector, axes: Tuple[Vector, Vector, Vector]) -> Vector:
    """*v* (world, left-handed) in the body frame x forward, y left, z up."""
    forward, right, up = axes
    return (_dot(v, forward), -_dot(v, right), _dot(v, up))


def _wrap_degrees(angle: float) -> float:
    """*angle* in ``[0, 360)``.

    ``% 360.0`` rounds a tiny negative angle (``-1e-14``) up to 360.0 itself,
    outside the range; that one result is 0.
    """
    wrapped = angle % 360.0
    return 0.0 if wrapped >= 360.0 else wrapped


def _bearing(east: float, north: float) -> float:
    """Clockwise from north, in ``[0, 360)``; 0 for a zero vector.

    ``atan2`` reads the sign of a zero (``atan2(0.0, -0.0)`` is pi), so a
    zero vector, whose bearing is undefined, is given 0 explicitly rather
    than whatever its zeros' signs make of it.
    """
    if east == 0.0 and north == 0.0:
        return 0.0
    return _wrap_degrees(math.degrees(math.atan2(east, north)))


def grid_north_bearing(here: Tuple[float, float], ahead: Tuple[float, float]) -> float:
    """The true bearing, in degrees in ``(-180, 180]``, of a short step from
    *here* to *ahead*, both ``(latitude, longitude)`` in degrees on WGS84.

    Given the geolocations of the ego and of a point a metre along world -y,
    it is the bearing of the map's grid north: the turn from grid to true
    north (the meridian convergence), whatever projection the map's
    geo-reference uses, and consistent with the latitude and longitude the
    map reports.  The step is taken as straight in the local tangent plane
    at its middle, with the ellipsoid's meridian and prime-vertical radii
    (a spherical bearing would mix the two by the eccentricity, about
    0.004 degrees per degree of convergence).

    A longitude step across the antimeridian is taken the short way.  A step
    that does not move (a map whose geolocation does not depend on y), or
    one that is not finite, gives 0: grid north is taken as true north, as
    it was before (#4340).
    """
    lat_here, lon_here = here
    lat_ahead, lon_ahead = ahead
    d_lat = lat_ahead - lat_here
    d_lon = (lon_ahead - lon_here + 180.0) % 360.0 - 180.0
    latitude = math.radians((lat_here + lat_ahead) / 2.0)
    w2 = 1.0 - _WGS84_E2 * math.sin(latitude) ** 2
    meridian = _WGS84_A * (1.0 - _WGS84_E2) / (w2 * math.sqrt(w2))
    prime_vertical = _WGS84_A / math.sqrt(w2)
    north = math.radians(d_lat) * meridian
    east = math.radians(d_lon) * prime_vertical * math.cos(latitude)
    if not (math.isfinite(north) and math.isfinite(east)):
        return 0.0
    if north == 0.0 and east == 0.0:
        return 0.0
    return math.degrees(math.atan2(east, north))


def ego_signals(state: EgoState) -> Dict[str, float]:
    """Every signal of :data:`SIGNALS` for *state*."""
    pitch, yaw, roll = state.rotation
    axes = body_axes(pitch, yaw, roll)
    lon_v, lat_v, vert_v = _to_body(state.velocity, axes)
    lon_a, lat_a, vert_a = _to_body(state.acceleration, axes)
    # An angular velocity is a pseudo-vector: the reflection into the
    # right-handed body frame (y right -> left) also negates it.
    wx, wy, wz = _to_body(state.angular_velocity, axes)
    roll_rate, pitch_rate, yaw_rate = -wx, -wy, -wz
    vx, vy, vz = state.velocity
    # World x is grid east and y grid south; grid north is turned from true
    # north by the convergence (state.grid_north), and so is every bearing.
    north, east = -vy, vx
    if state.grid_north != 0.0:
        turn = math.radians(state.grid_north)
        cos_turn, sin_turn = math.cos(turn), math.sin(turn)
        north, east = (
            north * cos_turn - east * sin_turn,
            north * sin_turn + east * cos_turn,
        )
    speed = math.sqrt(vx * vx + vy * vy + vz * vz)
    latitude, longitude, altitude = state.geolocation
    signals: Dict[str, float] = {
        "time": state.time,
        "frame": float(state.frame),
        "x": state.location[0],
        "y": state.location[1],
        "z": state.location[2],
        "roll": roll,
        "pitch": pitch,
        "yaw": yaw,
        "heading": _wrap_degrees(yaw + 90.0 + state.grid_north),
        "latitude": latitude,
        "longitude": longitude,
        "altitude": altitude,
        "latitude_rad": math.radians(latitude),
        "longitude_rad": math.radians(longitude),
        "velocity_north": north,
        "velocity_east": east,
        "velocity_up": vz,
        "course": _bearing(east, north),
        "speed": speed,
        "speed_kmh": speed * 3.6,
        "longitudinal_velocity": lon_v,
        "lateral_velocity": lat_v,
        "vertical_velocity": vert_v,
        "longitudinal_acceleration": lon_a,
        "lateral_acceleration": lat_a,
        "vertical_acceleration": vert_a,
        "roll_rate": roll_rate,
        "pitch_rate": pitch_rate,
        "yaw_rate": yaw_rate,
        "yaw_rate_rad": math.radians(yaw_rate),
        "throttle": state.throttle,
        "brake": state.brake,
        "steer": state.steer,
        "hand_brake": 1.0 if state.hand_brake else 0.0,
        "reverse": 1.0 if state.reverse else 0.0,
        "gear": float(state.gear),
    }
    # Negations of CARLA's exact zeros (``-vy``, the left axis, the rates)
    # give -0.0, which a text codec writes as "-0.00"; adding 0.0 turns it
    # into 0.0 and leaves every other value as it is.
    return {name: value + 0.0 for name, value in signals.items()}
