"""The plain-typed half of :mod:`.config`: a device's sensor, and the names a
configuration chooses from.

:class:`SensorSpec` (the CARLA sensor a device carries), the checks of a
LiDAR's blueprint attributes (those at a world's tick too,
:func:`check_lidar_tick`), the resolution of a file relative to the
configuration, the check of a field's signal name (:func:`checked_signal`),
the decimal text of an integer (:func:`_decimal`), :data:`CLOCKS`,
:data:`PHASES` and :class:`HilsConfigError`.
Nothing here reads YAML or a document of any shape; :mod:`.config` uses it
and re-exports it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Tuple

from ..constants import FIXED_DELTA_SECONDS
from ..sensor.carla_lidar import MIN_POINTS_PER_LASER_PER_TICK, min_points_per_second
from ..value_text import huge_integer
from .signals import SIGNALS

__all__ = [
    "CAMERA_BLUEPRINTS",
    "CAMERA_PREFIX",
    "CLOCKS",
    "LIDAR_BLUEPRINT",
    "PHASES",
    "HilsConfigError",
    "SensorSpec",
    "check_lidar_tick",
    "checked_signal",
    "lidar_rpm",
]

#: What the devices' time is:
#:
#: * ``"simulation"`` -- a ``hilspy.Clock`` advanced by the world's ticks:
#:   periodic messages and a LiDAR's packets go out as simulated time passes
#:   them, so a world slower (or faster) than real time stays consistent.
#: * ``"wall"`` -- real time: periodic messages from hilspy's threads.
CLOCKS: Tuple[str, ...] = ("simulation", "wall")

#: The sensors a device can carry: a ray-cast LiDAR (with a ``lidar:``
#: codec) and the cameras whose raw data is a BGRA image, 4 bytes a pixel
#: (CARLA's ``carla.Image``), which is what a camera frame is made of
#: (:func:`~.measurements.camera_frame`).  The other ``sensor.camera.*``
#: blueprints measure something else -- ``optical_flow`` two float32 a
#: pixel, ``dvs`` 13-byte events -- and are refused rather than attached to
#: send nothing (#4159).
LIDAR_BLUEPRINT = "sensor.lidar.ray_cast"
CAMERA_PREFIX = "sensor.camera."
CAMERA_BLUEPRINTS: Tuple[str, ...] = tuple(
    CAMERA_PREFIX + name
    for name in (
        "rgb",
        "depth",
        "semantic_segmentation",
        "instance_segmentation",
        "normals",
    )
)

#: When the bridge runs a lifecycle's steps:
#:
#: * ``"startup"`` -- once, when the bridge starts (its devices just opened).
#: * ``"scenario_start"`` -- when a scenario starts: a run's ``start``, or the
#:   ego appearing.  The run waits for them (the ECUs being initialized).
#: * ``"warmup"`` -- right after, with the sensors attached and the world
#:   followed: the ECUs getting ready to drive on what they measure (an
#:   automated driving stack localizing, routing and engaging).  The run
#:   waits for them too: its warm-up, as an ego's stack's
#:   (:attr:`~autoware_carla_scenario.entity.EgoVehicle.is_initialized`).
#: * ``"scenario_end"`` -- when the scenario ends: a run's ``end``, the run
#:   going away, or the ego disappearing.
#: * ``"shutdown"`` -- once, when the bridge stops (Ctrl-C, SIGTERM).
PHASES: Tuple[str, ...] = (
    "startup",
    "scenario_start",
    "warmup",
    "scenario_end",
    "shutdown",
)


class HilsConfigError(ValueError):
    """The configuration is not one the bridge can run."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


@dataclass(frozen=True)
class SensorSpec:
    """A CARLA sensor the bridge attaches to the ego, forwarding what it measures.

    Attributes:
        blueprint: ``sensor.lidar.ray_cast`` or one of
            :data:`CAMERA_BLUEPRINTS`.
        transform: ``(x, y, z, roll, pitch, yaw)`` relative to the ego, in
            CARLA's convention (metres, degrees; y right).
        attributes: Blueprint attributes, as strings.
        encoding: A camera frame's encoding
            (:data:`~.measurements.CAMERA_ENCODINGS`).
        intensity_scale: A LiDAR's intensity (0 to 1) times this is the
            reflectivity byte sent.
    """

    blueprint: str
    transform: Tuple[float, float, float, float, float, float] = (
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    attributes: Mapping[str, str] = field(default_factory=dict)
    encoding: str = "bgra"
    intensity_scale: float = 255.0

    @property
    def is_lidar(self) -> bool:
        return self.blueprint == LIDAR_BLUEPRINT


def _decimal(value: int, where: str) -> str:
    """The decimal text of the integer *value*, or a :class:`HilsConfigError`
    naming *where* when it has too many digits for ``str()``."""
    try:
        return str(value)
    except ValueError:
        raise HilsConfigError(
            f"{where}: expected an integer of fewer digits, got {huge_integer(value)}"
        ) from None


def _attribute_number(attributes: Mapping[str, str], key: str, where: str) -> float:
    """The blueprint attribute *key* of a sensor as a finite number."""
    text = attributes[key]
    try:
        number = float(text)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise HilsConfigError(f"{where}.{key}: expected a finite number, got {text!r}")
    return number


#: What CARLA's ``sensor.lidar.ray_cast`` blueprint gives the attributes a
#: configuration leaves out, for the checks that combine attributes (#2809).
_LIDAR_DEFAULT_CHANNELS = 32
_LIDAR_DEFAULT_POINTS_PER_SECOND = 56000
_LIDAR_DEFAULT_ROTATION_FREQUENCY = 10.0
_LIDAR_DEFAULT_UPPER_FOV = 10.0
_LIDAR_DEFAULT_LOWER_FOV = -30.0

#: How far past one revolution a tick may sweep (float products of a
#: frequency and a tick length land a hair off).
_REVOLUTION_TOLERANCE = 1e-6


def _lidar_number(
    attributes: Mapping[str, str], key: str, default: float, where: str
) -> float:
    """The LiDAR attribute *key* as a finite number, or CARLA's *default*
    when the configuration leaves it out."""
    if key in attributes:
        return _attribute_number(attributes, key, where)
    return default


def lidar_rpm(attributes: Mapping[str, str], where: str) -> float:
    """The revolutions a minute a LiDAR of *attributes* turns at: its
    ``rotation_frequency`` (CARLA's 10 Hz when left out) times 60.  hilspy's
    ``lidar:MODEL`` codec dates each ray and paces a revolution's packets by
    its own ``rpm`` option, 600 unless given, not by the scan (#2872)."""
    return 60.0 * _lidar_number(
        attributes, "rotation_frequency", _LIDAR_DEFAULT_ROTATION_FREQUENCY, where
    )


#: The largest integer CARLA's ``int`` attributes hold (a C ``int``).
_CARLA_INT_MAX = 2147483647

_DIGITS = "0123456789"


def _decimal_integer(text: str) -> int:
    """The integer CARLA reads from *text*, which must be plain decimal digits
    (a sign, and a ``.`` followed only by zeros, allowed: ``32.0`` is 32), or
    -1 when it is not such text, or it is beyond :data:`_CARLA_INT_MAX`.

    CARLA reads an ``int`` attribute with ``Atoi``, which stops at the first
    character that is not a digit: ``6.4e5`` is 6, ``1_000`` is 1 (#2809).
    """
    body = text.strip()
    negative = False
    if body.startswith("+") or body.startswith("-"):
        negative = body.startswith("-")
        body = body[1:]
    digits, dot, fraction = body.partition(".")
    if not digits or len(digits) > len(str(_CARLA_INT_MAX)):
        return -1
    for c in digits:
        if c not in _DIGITS:
            return -1
    if dot:
        for c in fraction:
            if c != "0":
                return -1
    value = int(digits)
    if value > _CARLA_INT_MAX:
        return -1
    return -value if negative else value


def _positive_whole(attributes: Mapping[str, str], key: str, where: str) -> None:
    """Refuse the integer attribute *key*, when given, unless a positive whole
    number in plain decimal digits (:func:`_decimal_integer`)."""
    if key in attributes:
        if _decimal_integer(attributes[key]) < 1:
            raise HilsConfigError(
                f"{where}.{key}: must be a positive whole number written in "
                f"decimal digits, at most {_CARLA_INT_MAX} (CARLA reads it up "
                f"to the first other character), got {attributes[key]!r}"
            )


def _lidar_whole(
    attributes: Mapping[str, str], key: str, default: int, where: str
) -> int:
    """The integer attribute *key* as CARLA reads it, or CARLA's *default*
    when the configuration leaves it out; refused unless positive."""
    if key not in attributes:
        return default
    _positive_whole(attributes, key, where)
    return _decimal_integer(attributes[key])


def check_lidar_tick(attributes: Mapping[str, str], tick: float, where: str) -> None:
    """Refuse a LiDAR whose *attributes* (CARLA's defaults standing in for the
    ones left out) do not sweep usable revolutions at a world *tick* of that
    many seconds (positive), naming *where* (#2809):

    * ``points_per_second`` too few for its ``channels``: CARLA casts
      ``round(points_per_second * tick / channels)`` points per laser each
      tick, none when that rounds to 0 (as the driver's LiDAR,
      :func:`~autoware_carla_scenario.sensor.carla_lidar.min_points_per_second`),
      so every revolution would be empty and nothing would be sent;
    * ``rotation_frequency * tick`` above 1: CARLA would sweep more than a
      revolution a tick, and the bridge would send each tick as one
      revolution, some azimuths twice, dated at the wrong period.

    :func:`_lidar_attributes` checks the attributes at the runner's
    :data:`~autoware_carla_scenario.constants.FIXED_DELTA_SECONDS`; the bridge
    at the tick of the world it follows when it attaches the sensor.  Call it
    on attributes :func:`_lidar_attributes` accepted.
    """
    channels = _lidar_whole(attributes, "channels", _LIDAR_DEFAULT_CHANNELS, where)
    points = _lidar_whole(
        attributes, "points_per_second", _LIDAR_DEFAULT_POINTS_PER_SECOND, where
    )
    fewest = min_points_per_second(channels, tick)
    if points < fewest:
        raise HilsConfigError(
            f"{where}.points_per_second: {points} over {channels} channels "
            f"casts {points * tick / channels:.3g} points per laser per {tick:g} s "
            f"tick, which CARLA rounds to none (fewer than "
            f"{MIN_POINTS_PER_LASER_PER_TICK:g}): must be at least {fewest} "
            f"for {channels} channels"
        )
    frequency = _lidar_number(
        attributes, "rotation_frequency", _LIDAR_DEFAULT_ROTATION_FREQUENCY, where
    )
    if frequency * tick > 1.0 + _REVOLUTION_TOLERANCE:
        raise HilsConfigError(
            f"{where}.rotation_frequency: {frequency:g} revolutions a second "
            f"sweep {frequency * tick:.3g} revolutions per {tick:g} s world tick; "
            f"must be at most {1.0 / tick:g} (one revolution a tick)"
        )


#: The LiDAR attributes CARLA takes as a proportion of the points, from 0 to
#: 1: ``dropoff_general_rate`` (the share of points dropped at random) and
#: ``dropoff_zero_intensity`` (the probability a point of zero intensity is
#: dropped).  CARLA clamps neither, so 45 empties every sweep and a negative
#: one drops nothing, both without a word (#1770).  ``dropoff_intensity_limit``
#: is a threshold, not a proportion, and is passed as it is.
_LIDAR_PROPORTIONS: Tuple[str, ...] = ("dropoff_general_rate", "dropoff_zero_intensity")


def _lidar_attributes(attributes: Mapping[str, str], where: str) -> None:
    """Refuse the LiDAR attributes the bridge cannot gather revolutions for,
    and the drop-off proportions (:data:`_LIDAR_PROPORTIONS`) outside [0, 1].

    The bridge gathers a LiDAR's per-tick arcs into revolutions
    (:class:`~autoware_carla_scenario.hils.lidar_revolution.LidarRevolution`).
    A revolution is one sweep of ``horizontal_fov`` degrees, which may be
    anything in (0, 360], at ``rotation_frequency`` revolutions a second, a
    finite positive number.  ``sensor_tick`` must be left unset (or 0): CARLA
    sweeps only one world tick per measurement however long the
    ``sensor_tick``, so a LiDAR measured less often than every tick turns
    slower than its ``rotation_frequency``, and no device turns that way.

    Nor can CARLA cast anything with no lasers, a range of 0 or less, or
    points too few per laser, and the bridge would send nothing, without a
    word (#2809): ``channels`` and ``points_per_second`` must be positive
    whole numbers, written in decimal digits as CARLA reads them (``Atoi``:
    ``6.4e5`` would be 6), and ``range`` positive, the lasers' elevations
    ``-90 <= lower_fov < upper_fov <= 90`` degrees (CARLA's defaults, 10 and
    -30, standing in for one left out; as the driver's LiDAR, also with one
    channel, whose laser is at ``upper_fov``), and the points enough for the
    channels, and the rotation at most one revolution, at the runner's tick
    (:func:`check_lidar_tick`).
    """
    if "horizontal_fov" in attributes:
        fov = _attribute_number(attributes, "horizontal_fov", where)
        if not 0.0 < fov <= 360.0:
            raise HilsConfigError(
                f"{where}.horizontal_fov: must be in (0, 360] degrees, "
                f"got {attributes['horizontal_fov']!r}"
            )
    if "rotation_frequency" in attributes:
        frequency = _attribute_number(attributes, "rotation_frequency", where)
        if frequency <= 0.0:
            raise HilsConfigError(
                f"{where}.rotation_frequency: must be positive, "
                f"got {attributes['rotation_frequency']!r}"
            )
    if "sensor_tick" in attributes:
        if _attribute_number(attributes, "sensor_tick", where) != 0.0:
            raise HilsConfigError(
                f"{where}.sensor_tick: a LiDAR measures every world tick; "
                f"leave sensor_tick unset (or 0), got {attributes['sensor_tick']!r} "
                "(CARLA sweeps only one world tick per measurement, so with a "
                "sensor_tick it turns slower than its rotation_frequency)"
            )
    for key in _LIDAR_PROPORTIONS:
        if key in attributes:
            proportion = _attribute_number(attributes, key, where)
            if not 0.0 <= proportion <= 1.0:
                raise HilsConfigError(
                    f"{where}.{key}: must be in [0, 1] (a proportion of the "
                    f"points), got {attributes[key]!r}"
                )
    _positive_whole(attributes, "channels", where)
    _positive_whole(attributes, "points_per_second", where)
    if "range" in attributes:
        if _attribute_number(attributes, "range", where) <= 0.0:
            raise HilsConfigError(
                f"{where}.range: must be positive (metres), "
                f"got {attributes['range']!r}"
            )
    if "upper_fov" in attributes or "lower_fov" in attributes:
        upper = _lidar_number(attributes, "upper_fov", _LIDAR_DEFAULT_UPPER_FOV, where)
        lower = _lidar_number(attributes, "lower_fov", _LIDAR_DEFAULT_LOWER_FOV, where)
        # CARLA takes any pair, but beyond straight up or down a laser folds
        # back over the vertical (as the driver's LiDAR, #2766).
        if not -90.0 <= lower < upper <= 90.0:
            raise HilsConfigError(
                f"{where}: lower_fov must be below upper_fov, both in [-90, 90] "
                f"degrees, got lower_fov={lower:g}, upper_fov={upper:g} "
                f"(CARLA's {_LIDAR_DEFAULT_LOWER_FOV:g} and "
                f"{_LIDAR_DEFAULT_UPPER_FOV:g} for one left out)"
            )
    check_lidar_tick(attributes, FIXED_DELTA_SECONDS, where)


def _relative_file(value: str, base: Path) -> str:
    """*value* with ``~`` expanded, and made absolute when it names a file
    relative to *base*.

    hilspy expands no ``~``, so an expanded path is returned even when it is
    absolute; any other absolute *value* is returned as it is, not normalized
    (a registered codec's argument may not be a path), and so is a relative
    *value* that names no file under *base* (a LiDAR codec's model name).
    One that cannot be looked up (too long a name, a directory it may not
    read) names no file either, as Python 3.14's ``is_file()`` has it; before
    3.14 that can raise an ``OSError`` (#3899).  A ``~user`` no user has
    names no file either: it is kept as it is (#3908).
    """
    try:
        path = Path(value).expanduser()
    except RuntimeError:  # no such user, or no home directory
        return value
    if path.is_absolute():
        return str(path) if value.startswith("~") else value
    try:
        is_file = (base / path).is_file()
    except OSError:
        is_file = False
    if is_file:
        return str((base / path).resolve())
    return value


def checked_signal(name: str, where: str) -> str:
    """*name*, which must be one of :data:`~.signals.SIGNALS` (a field's
    ``$signal`` or ``{signal: name}``), or a :class:`HilsConfigError` naming
    *where* and the signals there are."""
    if name not in SIGNALS:
        raise HilsConfigError(
            f"{where}: unknown signal {name!r}; signals: {', '.join(SIGNALS)}"
        )
    return name
