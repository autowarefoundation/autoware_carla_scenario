"""Probes: functions that read one ODD attribute from the world.

Every probe takes the ``carla.World`` and returns the attribute's value, or
``None`` when there is nothing to read: no ego yet, a simulator that does not
report the weather, no Lanelet2 map loaded.  ``None`` means the value is
missing.  A probe that raises is treated the same way.

Probes run on every tick, so they share what they read:

* per frame: the actors near the ego, its waypoint, its lanelet and the
  weather;
* per run: the ego actor, the CARLA map, whether a Lanelet2 map is loaded,
  the lanelet the ego was last on, its tags and the lane counts already
  worked out.

:func:`reset_probes` forgets both, and the runner calls it at the start of
every run.

The scenery attributes come from the Lanelet2 map when the run has one
loaded: the lanelet the ego is on, its tags (``location``, ``subtype``,
``speed_limit``, ``turn_direction`` for the junction) and its neighbours in
the routing graph (the lane count), read exactly as a planned route reads
them.  Without a Lanelet2 map, the junction and the lane count come from the
CARLA waypoint, and the speed limit from ``get_speed_limit()`` (also the
fallback for a lanelet without a ``speed_limit`` tag).

The conditions the default ODD names are the ones the run was set to: the
rainfall rate (:func:`rainfall_rate_mm_h`), the visibility through the fog
(:func:`fog_visibility_range_m`), the wind speed (:func:`wind_speed_kmh`)
and the cloud cover (:func:`cloud_cover`), which CARLA's weather renders but
does not measure, as the ``environment`` named them (the cloud cover off
CARLA's cloudiness when it named none); the time of day is read off the sun
(:func:`time_of_day`).  CARLA's own 0-100 intensities are not physical
units, so its rain, fog, road water, wind and clouds are named levels
(:func:`rain`, :func:`fog`, ...).  How far drivers see is in metres
(:func:`visibility`), and how well the road grips a share of the dry road's
grip (:func:`tire_friction`).

The probes whose value the Lanelet2 map alone decides also read it off a
lanelet, without a world: ``probe.on_lanelet(lanelet, lanelet_map,
routing_graph)``.  That is what checks a scenario's planned route against an
ODD before it runs (:mod:`~autoware_carla_scenario.odd.route`).  It returns
the value, ``None`` where the run would read none, or
:data:`~autoware_carla_scenario.odd.model.UNDECIDED` where only the run knows
it.  The others (speed, weather, traffic) have no ``on_lanelet``.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Union, cast

from ..entity_role import find_actor_in_world
from ..lanelet_junction import is_junction_lanelet, neighbour
from ..constants import EGO_ROLE_NAME
from ..kinematics import Vector3
from ..visibility import world_visibility

# The levels the weather rules read: weather_inputs's.
from ..weather_inputs import cloud_cover_level as cloud_cover_level
from ..weather_inputs import time_of_day_level as time_of_day_level
from ..world_reset import episode_of
from .model import UNDECIDED

if TYPE_CHECKING:
    import typesafe_carla.carla as carla
    from lanelet2.core import BasicPoint2d, ConstLanelet, LaneletMap
    from lanelet2.routing import RoutingGraph

    from .model import Undecided

__all__ = [
    "CLOUD_COVERS",
    "DRIVABLE_AREA_TYPES",
    "ROAD_SURFACE_CONDITIONS",
    "ILLUMINATION_LEVELS",
    "INTENSITY_LEVELS",
    "NEARBY_RADIUS_M",
    "TRAFFIC_DENSITY_LEVELS",
    "TIMES_OF_DAY",
    "cloud_cover",
    "cloud_cover_level",
    "cloudiness",
    "drivable_area_of_subtype",
    "drivable_area_type",
    "ego_speed_kph",
    "fog",
    "fog_visibility_range_m",
    "illumination",
    "illumination_level",
    "in_junction",
    "intensity_level",
    "JUNCTION_INTERSECTION",
    "junction_type",
    "lane_count",
    "lanelet_in_junction",
    "lanelet_location",
    "lanelet_road_type",
    "lanelet_speed_limit",
    "lanelet_speed_limit_kph",
    "lanelet_subtype",
    "nearby_vehicle_count",
    "pedestrian_nearby",
    "rain",
    "rainfall_rate_mm_h",
    "reset_probes",
    "road_surface_condition",
    "road_surface_level",
    "road_type",
    "road_type_of_subtype",
    "road_wetness",
    "speed_limit_kph",
    "time_of_day",
    "time_of_day_level",
    "tire_friction",
    "traffic_density",
    "traffic_density_level",
    "visibility",
    "wind",
    "wind_speed_kmh",
]

#: Radius around the ego in which other road users count as near it, in metres.
NEARBY_RADIUS_M = 50.0

#: Illumination levels, brightest first.
ILLUMINATION_LEVELS = ["day", "low_sun", "twilight", "night"]

#: The taxonomy's times of day (its ``time_of_day``).
TIMES_OF_DAY = ["day", "dusk", "night", "dawn"]

#: The taxonomy's cloudiness (its ``illumination.cloudiness``).
CLOUD_COVERS = ["clear", "partly_cloudy", "overcast"]

#: What CARLA renders of the taxonomy's road surface conditions (its
#: ``road_surface_condition``): the road's water alone.
ROAD_SURFACE_CONDITIONS = ["dry", "wet", "standing_water"]

#: The taxonomy's drivable area types (its ``drivable_area_type``).
DRIVABLE_AREA_TYPES = [
    "lane",
    "shoulder",
    "parking_space",
    "mixed_pedestrian_and_vehicular_traffic",
]

#: Rain, fog, road water, wind and cloud levels, from CARLA's 0-100 intensity.
INTENSITY_LEVELS = ["none", "light", "moderate", "heavy"]

#: Traffic density levels, from the number of other vehicles near the ego.
TRAFFIC_DENSITY_LEVELS = ["none", "low", "medium", "high"]

_KMH_PER_MS = 3.6


def illumination_level(sun_altitude_deg: float) -> str:
    """The illumination level for a sun at *sun_altitude_deg* above the horizon.

    Day from 15 degrees up; a low sun (glare, long shadows) below that; civil
    twilight down to 6 degrees below the horizon; night under it.
    """
    if sun_altitude_deg >= 15.0:
        return "day"
    if sun_altitude_deg >= 0.0:
        return "low_sun"
    if sun_altitude_deg >= -6.0:
        return "twilight"
    return "night"


def road_surface_level(wetness: float, precipitation_deposits: float) -> str:
    """The taxonomy's road surface condition for CARLA's 0-100 *wetness* and
    standing water: standing water from 50, wet from 10 of either, else dry."""
    if precipitation_deposits >= 50.0:
        return "standing_water"
    if wetness >= 10.0 or precipitation_deposits >= 10.0:
        return "wet"
    return "dry"


def road_type_of_subtype(subtype: Optional[str]) -> Optional[str]:
    """The taxonomy's road type for a Lanelet2 ``subtype``: ``highway`` for a
    highway, else ``None`` -- Lanelet2 has no tag telling a local road from a
    primary one."""
    if subtype == "highway":
        return "highway"
    return None


def drivable_area_of_subtype(subtype: Optional[str]) -> Optional[str]:
    """The taxonomy's drivable area type for a Lanelet2 ``subtype``: a road or
    a highway is a lane, a road shoulder a shoulder, a parking a parking
    space, a play street mixed pedestrian and vehicular traffic; anything
    else ``None``."""
    if subtype == "road" or subtype == "highway":
        return "lane"
    if subtype == "road_shoulder":
        return "shoulder"
    if subtype == "parking":
        return "parking_space"
    if subtype == "play_street":
        return "mixed_pedestrian_and_vehicular_traffic"
    return None


def intensity_level(intensity: float) -> str:
    """The level of a CARLA 0-100 weather intensity (rain, fog)."""
    if intensity < 1.0:
        return "none"
    if intensity < 30.0:
        return "light"
    if intensity < 70.0:
        return "moderate"
    return "heavy"


def traffic_density_level(vehicles_nearby: int) -> str:
    """The traffic density level for *vehicles_nearby* other vehicles."""
    if vehicles_nearby == 0:
        return "none"
    if vehicles_nearby <= 2:
        return "low"
    if vehicles_nearby <= 5:
        return "medium"
    return "high"


# ---------------------------------------------------------------------------
# What the probes share
# ---------------------------------------------------------------------------


@dataclass
class _Frame:
    """What the probes read in one frame.

    A read's name is in :attr:`read` once it has been read, whatever it read:
    a value, or ``None`` (nothing to read, or a read that raised).
    """

    read: set[str] = field(default_factory=set)
    waypoint: Optional[carla.Waypoint] = None
    geolocation: Optional[tuple[float, float]] = None
    weather: Optional[carla.WeatherParameters] = None
    lanelet: Optional[ConstLanelet] = None
    nearby: Optional[tuple[int, int]] = None


@dataclass
class _Run:
    """What stays true for a whole run."""

    ego: Optional[carla.Actor] = None
    carla_map: Optional[carla.Map] = None
    #: ``None`` until asked; then whether a Lanelet2 map is loaded.
    lanelet2: Optional[bool] = None
    lanelet: Optional[ConstLanelet] = None
    tags: dict[int, dict[str, str]] = field(default_factory=dict)
    #: Lane counts read off the CARLA waypoint, by (road, section, lane).
    lane_counts: dict[tuple[int, int, int], int] = field(default_factory=dict)
    #: Lane counts read off the Lanelet2 map, by lanelet id.
    lanelet_lane_counts: dict[int, Optional[int]] = field(default_factory=dict)
    frame: Optional[int] = None
    #: What was read this frame.
    cache: _Frame = field(default_factory=_Frame)


_RUN = _Run()


def reset_probes() -> None:
    """Forget what the probes have read; the runner calls this for every run."""
    global _RUN
    _RUN = _Run()


def _frame(world: carla.World) -> _Frame:
    """This frame's cache: emptied when the world has moved on."""
    try:
        frame: Optional[int] = int(world.get_snapshot().frame)
    except Exception:
        frame = None
    if frame is None or frame != _RUN.frame:
        _RUN.frame = frame
        _RUN.cache = _Frame()
    return _RUN.cache


def _alive(actor: carla.Actor) -> bool:
    """Whether *actor* is still in the world (one that cannot tell is)."""
    return bool(getattr(actor, "is_alive", True))


def _ego(world: carla.World) -> Optional[carla.Actor]:
    """The ego actor, found once per run (again if it is gone)."""
    ego = _RUN.ego
    if ego is None or not _alive(ego):
        try:
            _RUN.ego = find_actor_in_world(world, EGO_ROLE_NAME)
        except Exception:
            _RUN.ego = None
    return _RUN.ego


def _carla_map(world: carla.World) -> carla.Map:
    """The run's CARLA map, fetched once."""
    if _RUN.carla_map is None:
        from ..coordinate.map_manager import run_carla_map  # noqa: PLC0415

        _RUN.carla_map = run_carla_map(world)
    carla_map: carla.Map = _RUN.carla_map
    return carla_map


def _read_waypoint(world: carla.World) -> Optional[carla.Waypoint]:
    ego = _ego(world)
    if ego is None:
        return None
    return _carla_map(world).get_waypoint(ego.get_location())


def _waypoint(world: carla.World) -> Optional[carla.Waypoint]:
    """The ego's CARLA waypoint, read once per frame."""
    cache = _frame(world)
    if "waypoint" not in cache.read:
        try:
            cache.waypoint = _read_waypoint(world)
        except Exception:
            cache.waypoint = None
        cache.read.add("waypoint")
    return cache.waypoint


def _read_geolocation(world: carla.World) -> Optional[tuple[float, float]]:
    ego = _ego(world)
    if ego is None:
        return None
    geo = _carla_map(world).transform_to_geolocation(ego.get_location())
    return (float(geo.latitude), float(geo.longitude))


def ego_geolocation(world: carla.World) -> Optional[tuple[float, float]]:
    """The ego's ``(latitude, longitude)``, from the map's OpenDRIVE geoReference."""
    cache = _frame(world)
    if "geolocation" not in cache.read:
        try:
            cache.geolocation = _read_geolocation(world)
        except Exception:
            cache.geolocation = None
        cache.read.add("geolocation")
    return cache.geolocation


def _weather(world: carla.World) -> Optional[carla.WeatherParameters]:
    """The world's weather, read once per frame."""
    cache = _frame(world)
    if "weather" not in cache.read:
        try:
            cache.weather = world.get_weather()
        except Exception:
            cache.weather = None
        cache.read.add("weather")
    return cache.weather


def _still_on(lanelet: ConstLanelet, here: BasicPoint2d) -> bool:
    """Whether *here* lies on *lanelet*."""
    import lanelet2.geometry  # noqa: PLC0415

    return bool(lanelet2.geometry.inside(lanelet, here))


def _lanelet2_loaded() -> bool:
    """Whether the run has a Lanelet2 map loaded, asked once per run."""
    if _RUN.lanelet2 is None:
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415

        try:
            MapManager.get_instance().lanelet_map
            _RUN.lanelet2 = True
        except RuntimeError:
            _RUN.lanelet2 = False
    loaded: bool = _RUN.lanelet2
    return loaded


def _as_const(lanelet: ConstLanelet) -> ConstLanelet:
    """*lanelet* as a ``ConstLanelet``: what the lane count and the junction
    read take."""
    return lanelet


def _read_lanelet(world: carla.World) -> Optional[ConstLanelet]:
    import lanelet2.core  # noqa: PLC0415

    from ..coordinate import CarlaWorldPose, to_lanelet2  # noqa: PLC0415
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import _carla_to_lanelet2_frame  # noqa: PLC0415

    if not _lanelet2_loaded():
        return None
    ego = _ego(world)
    if ego is None:
        return None
    pose = CarlaWorldPose.from_carla_transform(ego.get_transform())
    x, y, _ = _carla_to_lanelet2_frame(pose)
    here = lanelet2.core.BasicPoint2d(x, y)
    # Still on the lanelet it was on: no map-matching needed.
    if _RUN.lanelet is None or not _still_on(_RUN.lanelet, here):
        lanelet_id = to_lanelet2(pose).lanelet_id
        layer = MapManager.get_instance().lanelet_map.laneletLayer
        _RUN.lanelet = _as_const(layer[lanelet_id])
    lanelet: ConstLanelet = _RUN.lanelet
    return lanelet


def _ego_lanelet(world: carla.World) -> Optional[ConstLanelet]:
    """The lanelet the ego is on, read once per frame; ``None`` without a
    Lanelet2 map."""
    if _RUN.lanelet2 is False:
        return None
    cache = _frame(world)
    if "lanelet" not in cache.read:
        try:
            cache.lanelet = _read_lanelet(world)
        except Exception:
            cache.lanelet = None
        cache.read.add("lanelet")
    return cache.lanelet


def _lanelet_tags(world: carla.World) -> Optional[dict[str, str]]:
    """The tags of the lanelet the ego is on, or ``None`` without a Lanelet2 map."""
    found = _ego_lanelet(world)
    if found is None:
        return None
    lanelet: ConstLanelet = found
    if lanelet.id not in _RUN.tags:
        _RUN.tags[lanelet.id] = {str(k): str(v) for k, v in lanelet.attributes.items()}
    return _RUN.tags[lanelet.id]


def _read_nearby(world: carla.World) -> Optional[tuple[int, int]]:
    ego = _ego(world)
    if ego is None:
        return None
    here = ego.get_location()
    limit = NEARBY_RADIUS_M**2
    actors = world.get_actors()

    def near(pattern: str) -> int:
        # The client filters (the traffic lights and signs, most of a city
        # map's actors, are never made Python objects): a probe read every
        # tick.
        count = 0
        for actor in actors.filter(pattern):
            if actor.id == ego.id:
                continue
            at = actor.get_location()
            if (at.x - here.x) ** 2 + (at.y - here.y) ** 2 + (
                at.z - here.z
            ) ** 2 <= limit:
                count += 1
        return count

    return near("vehicle.*"), near("walker.*")


def _nearby(world: carla.World) -> Optional[tuple[int, int]]:
    """(other vehicles, pedestrians) within :data:`NEARBY_RADIUS_M` of the ego."""
    cache = _frame(world)
    if "nearby" not in cache.read:
        try:
            cache.nearby = _read_nearby(world)
        except Exception:
            cache.nearby = None
        cache.read.add("nearby")
    return cache.nearby


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------


def ego_position(world: carla.World) -> Optional[tuple[float, float, float]]:
    """Where the ego is, in CARLA world coordinates (m); used to measure distance."""
    ego = _ego(world)
    if ego is None:
        return None
    location = ego.get_location()
    return (float(location.x), float(location.y), float(location.z))


def ego_speed_kph(world: carla.World) -> Optional[float]:
    """The ego's speed, in km/h."""
    ego = _ego(world)
    if ego is None:
        return None
    return Vector3.from_carla_vector3d(ego.get_velocity()).magnitude() * _KMH_PER_MS


def in_junction(world: carla.World) -> Optional[bool]:
    """Whether the ego is inside a junction.

    With a Lanelet2 map loaded, whether the ego's lanelet is a junction
    lanelet (:func:`lanelet_in_junction`), as a planned route reads it;
    without one, the CARLA waypoint's ``is_junction``.
    """
    if _lanelet2_loaded():
        lanelet = _ego_lanelet(world)
        if lanelet is None:
            return None
        return lanelet_in_junction(lanelet)
    waypoint = _waypoint(world)
    if waypoint is None:
        return None
    return bool(waypoint.is_junction)


def junction_type(world: carla.World) -> Optional[str]:
    """The kind of junction the ego is in, by tier4/taxonomy's
    ``junction_type`` (the default ODD's): ``intersection`` inside one, as
    :func:`in_junction` reads it (Lanelet2 tells no branch or merge), and
    ``None`` outside one, or where nothing can be read."""
    inside = in_junction(world)
    return _junction_type(inside)


def _junction_type(inside: Optional[bool]) -> Optional[str]:
    return JUNCTION_INTERSECTION if inside else None


#: The ``junction_type`` of a junction lanelet: an intersection.
JUNCTION_INTERSECTION = "intersection"


def lanelet_speed_limit_kph(world: carla.World) -> Optional[float]:
    """The Lanelet2 ``speed_limit`` tag of the ego's lanelet, in km/h."""
    tags = _lanelet_tags(world)
    if tags is None or "speed_limit" not in tags:
        return None
    return _speed_limit_tag(tags["speed_limit"])


#: A number at the start of a tag, as C's ``strtod`` reads it (the C locale):
#: blanks, a sign, then a decimal or hexadecimal number, an infinity or a NaN.
_VELOCITY_NUMBER = re.compile(
    r"[ \t\n\v\f\r]*[+-]?(?:"
    r"0[xX](?:[0-9a-fA-F]+\.?[0-9a-fA-F]*|\.[0-9a-fA-F]+)(?:[pP][+-]?[0-9]+)?"
    r"|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    r"|[iI][nN][fF](?:[iI][nN][iI][tT][yY])?"
    r"|[nN][aA][nN](?:\([0-9A-Za-z_]*\))?"
    r")"
)

#: The units Lanelet2 finds in what follows the number, in the order it looks
#: for them, each with its km/h: m/s (``m/s``, ``mps``), km/h (``km/h``,
#: ``kmh``) and miles per hour (``m/h``, ``mph``; a mile is 1609.344 m).
_VELOCITY_UNITS: tuple[tuple[tuple[str, str], float], ...] = (
    (("m/s", "mps"), 3.6),
    (("km/h", "kmh"), 1.0),
    (("m/h", "mph"), 1.609344),
)


def _lanelet2_velocity_kph(text: str) -> Optional[float]:
    """A velocity-valued Lanelet2 tag in km/h, as Lanelet2 reads it, or None.

    ``Attribute::asVelocity`` in ``lanelet2_core`` (``src/Attribute.cpp``),
    which Lanelet2's traffic rules, and Autoware through them, read a
    ``speed_limit`` tag with: a plain number is km/h; otherwise ``std::stod``
    reads a number off the front (after any blanks: ``strtod``'s decimal and
    hexadecimal numbers, ``inf`` and ``nan``), and the rest names the unit.
    Nothing after the number is km/h; else Lanelet2 searches the rest, case
    sensitively, for ``m/s`` or ``mps`` (m/s), then ``km/h`` or ``kmh``
    (km/h), then ``m/h`` or ``mph`` (miles per hour) -- blanks before the unit
    are optional (``50kmh``, ``50 km/h``) and text around it ignored -- and
    reads no value where it finds none (``50 kph``, ``50 KM/H``, ``50 ``).
    A number that overflows a double reads as none, and so does one that
    underflows below the smallest normal double unless the tag is that
    number alone: ``std::stod`` throws on both, the plain number's
    ``boost::lexical_cast`` only on the first.

    The number comes back as Lanelet2 gives it, ``nan``, ``inf``, ``0`` and
    negative numbers included: :func:`_speed_limit_tag` refuses those.  It
    asks this only of a tag ``float()`` refuses (``50 km/h``, ``0x10``):
    where ``float()`` reads a number (``50 ``, ``1_000``, ``infinity``),
    that number wins.
    """
    number = _VELOCITY_NUMBER.match(text)
    if number is None:
        return None
    digits = number.group().lstrip(" \t\n\v\f\r")
    unsigned = digits.lstrip("+-")
    if unsigned[:1] in ("n", "N"):
        value = math.nan
    elif unsigned[:2] in ("0x", "0X"):
        try:
            value = float.fromhex(digits)
        except OverflowError:
            return None  # out of a double's range: std::stod throws
    else:
        value = float(digits)
    rest = text[number.end() :]
    if unsigned[:1] not in ("i", "I", "n", "N"):
        if math.isinf(value):
            return None  # out of a double's range: both reads fail
        # A subnormal number underflows: std::stod throws, while the plain
        # number's boost::lexical_cast keeps it.
        plain = not rest and digits == text and unsigned[:2] not in ("0x", "0X")
        if not plain and 0.0 < abs(value) < sys.float_info.min:
            return None
    if not rest:
        return value
    for spellings, kph in _VELOCITY_UNITS:
        if any(spelling in rest for spelling in spellings):
            return value * kph
    return None


def _speed_limit_tag(tag: str) -> Optional[float]:
    """A ``speed_limit`` tag's km/h, or None unless a finite number above 0.

    A tag Python's ``float()`` reads is that number of km/h, as it always
    was (``50``, ``50 `` with a trailing blank, ``1_000``).  Only a tag
    ``float()`` refuses reads as Lanelet2 reads it
    (:func:`_lanelet2_velocity_kph`): a unit after the number is converted
    (``50 km/h``, ``50kmh``, ``30 mph``, ``10 m/s``, ``10 mps``).  A tag
    neither reads a velocity off (``fast``, ``50 kph``), or one of ``nan``,
    ``inf``, ``0`` or a negative number (a hand-edited or converted map),
    reads as no tag at all: the run falls back to CARLA's limit and the map
    leaves the lanelet undecided, rather than counting it under a bogus
    bucket or writing NaN to the output.
    """
    limit: Optional[float]
    try:
        limit = float(tag)
    except ValueError:
        limit = _lanelet2_velocity_kph(tag)
    if limit is None or not math.isfinite(limit) or limit <= 0.0:
        return None
    return limit


def speed_limit_kph(world: carla.World) -> Optional[float]:
    """The speed limit for the ego's lane, in km/h.

    The Lanelet2 ``speed_limit`` tag of the ego's lanelet when there is one,
    otherwise CARLA's ``get_speed_limit()``.
    """
    limit = lanelet_speed_limit_kph(world)
    if limit is not None:
        return limit
    ego = _ego(world)
    if ego is None:
        return None
    # The speed limit is a vehicle's: a plain carla.Actor does not have it.
    vehicle = ego.as_vehicle() if hasattr(ego, "as_vehicle") else ego
    carla_limit = float(vehicle.get_speed_limit() or 0.0)
    if carla_limit > 0.0:
        return carla_limit
    return None


def _beside(waypoint: carla.Waypoint, left: bool) -> Optional[carla.Waypoint]:
    """The waypoint of the lane to the left (or right) of *waypoint*'s."""
    if left:
        return waypoint.get_left_lane()
    return waypoint.get_right_lane()


def lane_count(world: carla.World) -> Optional[int]:
    """Driving lanes in the ego's direction of travel, its own included.

    Only outside junctions (as :func:`in_junction` reads them).  With a
    Lanelet2 map loaded, the ego's lanelet and its same-direction neighbours
    in the routing graph, as a planned route reads them
    (``lane_count.on_lanelet``); without one, the driving lanes of the CARLA
    waypoint's OpenDRIVE road, which can differ: a lane-change neighbour on
    the Lanelet2 map may be on another OpenDRIVE road.
    """
    if _lanelet2_loaded():
        lanelet = _ego_lanelet(world)
        if lanelet is None:
            return None
        return _lanelet_lane_count(lanelet)
    waypoint = _waypoint(world)
    if waypoint is None or waypoint.is_junction:
        return None
    key = (waypoint.road_id, waypoint.section_id, waypoint.lane_id)
    if key not in _RUN.lane_counts:
        import typesafe_carla.carla as carla  # noqa: PLC0415

        # typesafe_carla's lane type is an int (an IntEnum on the API side).
        driving = int(carla.LaneType.Driving)
        count = 1
        for left in (True, False):
            lane = _beside(waypoint, left)
            seen = 0
            while (
                lane is not None
                and seen < 16
                and lane.lane_id * waypoint.lane_id > 0
                and int(lane.lane_type) == driving
            ):
                count += 1
                seen += 1
                lane = _beside(lane, left)
        _RUN.lane_counts[key] = count
    return _RUN.lane_counts[key]


def _lanelet_lane_count(lanelet: ConstLanelet) -> Optional[int]:
    """What :func:`lane_count` reads on *lanelet*, worked out once per run."""
    if lanelet.id not in _RUN.lanelet_lane_counts:
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415

        manager = MapManager.get_instance()
        _RUN.lanelet_lane_counts[lanelet.id] = _lane_count_on_lanelet(
            lanelet, manager.lanelet_map, manager.routing_graph
        )
    return _RUN.lanelet_lane_counts[lanelet.id]


def lanelet_location(world: carla.World) -> Optional[str]:
    """The Lanelet2 ``location`` tag of the ego's lanelet (urban, nonurban, ...)."""
    tags = _lanelet_tags(world)
    if tags is None:
        return None
    return tags.get("location")


def lanelet_subtype(world: carla.World) -> Optional[str]:
    """The Lanelet2 ``subtype`` tag of the ego's lanelet (road, highway, ...)."""
    tags = _lanelet_tags(world)
    if tags is None:
        return None
    return tags.get("subtype")


def road_type(world: carla.World) -> Optional[str]:
    """The taxonomy's road type of the ego's lanelet (:func:`road_type_of_subtype`)."""
    return road_type_of_subtype(lanelet_subtype(world))


def drivable_area_type(world: carla.World) -> Optional[str]:
    """The taxonomy's drivable area type of the ego's lanelet
    (:func:`drivable_area_of_subtype`)."""
    return drivable_area_of_subtype(lanelet_subtype(world))


def time_of_day(world: carla.World) -> Optional[str]:
    """The time of day, from the sun's altitude and azimuth (:func:`time_of_day_level`)."""
    weather = _weather(world)
    if weather is None:
        return None
    return time_of_day_level(
        float(weather.sun_altitude_angle), float(weather.sun_azimuth_angle)
    )


def rainfall_rate_mm_h(world: carla.World) -> Optional[float]:
    """The rainfall rate the run was set to, mm/h
    (:func:`~autoware_carla_scenario.actions.environment.world_rainfall_rate`);
    ``None`` when the run named none, or a later action set CARLA's
    precipitation without one (#3662)."""
    # Imported here: the actions package is heavier than a probe module.
    from ..actions.environment import world_rainfall_rate  # noqa: PLC0415

    return world_rainfall_rate(episode_of(world))


def fog_visibility_range_m(world: carla.World) -> Optional[float]:
    """The visibility through the fog the run was set to, metres
    (:func:`~autoware_carla_scenario.actions.environment.world_fog_visibility_range`);
    ``None`` when the run named none, or a later action set CARLA's fog
    density without one (#3662)."""
    from ..actions.environment import world_fog_visibility_range  # noqa: PLC0415

    return world_fog_visibility_range(episode_of(world))


def wind_speed_kmh(world: carla.World) -> Optional[float]:
    """The wind speed the run was set to, km/h
    (:func:`~autoware_carla_scenario.actions.environment.world_wind_speed`);
    ``None`` when the run named none, or a later action set CARLA's wind
    intensity without one (#3662)."""
    from ..actions.environment import world_wind_speed  # noqa: PLC0415

    return world_wind_speed(episode_of(world))


def cloud_cover(world: carla.World) -> Optional[str]:
    """The taxonomy's cloudiness: the cloud cover the run was set to
    (:func:`~autoware_carla_scenario.actions.environment.world_cloud_cover`),
    else CARLA's cloudiness (:func:`cloud_cover_level`).

    The set cover, as the rainfall rate and the wind speed are: CARLA's
    cloudiness renders the sky the run was set to and the clouds its rain
    brings (the weather rules' ``carla_cloudiness``, the cloudier of the
    two), so a clear sky in rain renders cloudier than clear -- and is still
    the clear sky the case was drawn with.  Without a set cover (a run that
    sets CARLA's cloudiness alone, or names no weather), the cloudiness CARLA
    renders is read back.
    """
    from ..actions.environment import world_cloud_cover  # noqa: PLC0415

    recorded = world_cloud_cover(episode_of(world))
    if recorded is not None:
        return recorded
    weather = _weather(world)
    if weather is None:
        return None
    return cloud_cover_level(float(weather.cloudiness))


def road_surface_condition(world: carla.World) -> Optional[str]:
    """The taxonomy's road surface condition, from CARLA's water
    (:func:`road_surface_level`)."""
    weather = _weather(world)
    if weather is None:
        return None
    return road_surface_level(
        float(weather.wetness), float(weather.precipitation_deposits)
    )


def illumination(world: carla.World) -> Optional[str]:
    """The illumination level, from the sun's altitude (:func:`illumination_level`)."""
    weather = _weather(world)
    if weather is None:
        return None
    return illumination_level(float(weather.sun_altitude_angle))


def rain(world: carla.World) -> Optional[str]:
    """The rain level, from CARLA's 0-100 precipitation."""
    weather = _weather(world)
    if weather is None:
        return None
    return intensity_level(float(weather.precipitation))


def fog(world: carla.World) -> Optional[str]:
    """The fog level, from CARLA's 0-100 fog density."""
    weather = _weather(world)
    if weather is None:
        return None
    return intensity_level(float(weather.fog_density))


def visibility(world: carla.World) -> Optional[float]:
    """How far drivers see, metres: what the run's weather left
    (:mod:`autoware_carla_scenario.visibility`); ``None`` when the run set
    none."""
    return world_visibility(episode_of(world))


def tire_friction(world: carla.World) -> Optional[float]:
    """How well the road grips, as a share of the dry road's grip (1.0):
    what the run's weather left the vehicles' wheels
    (:func:`~autoware_carla_scenario.actions.environment.world_tire_friction`);
    ``None`` when nothing set it in this world."""
    # Imported here: the actions package is heavier than a probe module.
    from ..actions.environment import world_tire_friction  # noqa: PLC0415

    return world_tire_friction(episode_of(world))


def road_wetness(world: carla.World) -> Optional[str]:
    """The level of the road's wetness, from CARLA's 0-100 ``wetness``.

    The wetness alone, which its knob sets, so a drawn value reads back as
    its bucket: the standing water ``rain`` brings with it is the rain's
    (the grip follows the larger of the two).
    """
    weather = _weather(world)
    if weather is None:
        return None
    return intensity_level(float(weather.wetness))


def wind(world: carla.World) -> Optional[str]:
    """The wind level, from CARLA's 0-100 wind intensity."""
    weather = _weather(world)
    if weather is None:
        return None
    return intensity_level(float(weather.wind_intensity))


def cloudiness(world: carla.World) -> Optional[str]:
    """The cloud level, from CARLA's 0-100 cloudiness."""
    weather = _weather(world)
    if weather is None:
        return None
    return intensity_level(float(weather.cloudiness))


def traffic_density(world: carla.World) -> Optional[str]:
    """The traffic density level, from other vehicles within :data:`NEARBY_RADIUS_M`."""
    nearby = _nearby(world)
    if nearby is None:
        return None
    return traffic_density_level(nearby[0])


def nearby_vehicle_count(world: carla.World) -> Optional[int]:
    """How many other vehicles are within :data:`NEARBY_RADIUS_M` of the ego."""
    nearby = _nearby(world)
    if nearby is None:
        return None
    return nearby[0]


def pedestrian_nearby(world: carla.World) -> Optional[bool]:
    """Whether a pedestrian is within :data:`NEARBY_RADIUS_M` of the ego."""
    nearby = _nearby(world)
    if nearby is None:
        return None
    return nearby[1] > 0


# ---------------------------------------------------------------------------
# The same probes, read off a lanelet of the map (a planned route)
# ---------------------------------------------------------------------------


#: What :func:`speed_limit_kph` reads off a lanelet: the tag's number, or
#: :data:`~autoware_carla_scenario.odd.model.UNDECIDED`.
_SpeedLimitOnLanelet = Union[float, "Undecided"]


def _tag(lanelet: ConstLanelet, key: str) -> Optional[str]:
    attributes = lanelet.attributes
    if key in attributes:
        return str(attributes[key])
    return None


def lanelet_in_junction(
    lanelet: ConstLanelet, routing_graph: Optional[RoutingGraph] = None
) -> bool:
    """Whether *lanelet* lies in a junction, by *routing_graph* -- by default
    the loaded map's (``MapManager.routing_graph``).

    What ``in_junction`` and ``junction_type`` read off a lanelet (the
    default ODD's ``junction_type``); the adversities' location gate reads
    the same.

    The judgment is :func:`~..lanelet_junction.is_junction_lanelet`, which
    the sweeper's ``is_junction`` constraint asks too: a ``turn_direction``
    tag, on a lanelet neither of whose neighbours lacks one.  A turn pocket
    before an intersection, tagged for the blinker beside an untagged lane,
    is not in the junction (#3083).
    """
    if routing_graph is None:
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415

        routing_graph = MapManager.get_instance().routing_graph
    return is_junction_lanelet(lanelet, routing_graph)


def _in_junction_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[bool]:
    return lanelet_in_junction(lanelet, routing_graph)


def lanelet_speed_limit(lanelet: ConstLanelet) -> Optional[float]:
    """*lanelet*'s ``speed_limit`` tag in km/h, or None untagged or not a speed.

    What ``lanelet_speed_limit_kph`` reads off a lanelet: a number
    ``float()`` reads is km/h; otherwise the tag reads as Lanelet2 reads it,
    a unit after the number converted (``50 km/h``, ``30 mph``, ``10 m/s``;
    :func:`_speed_limit_tag`).  A tag
    Lanelet2 reads no velocity off (``fast``, ``50 kph``), or one that is not
    a finite number above 0 (``nan``, ``inf``, ``0``, ``-30``), reads as
    None, as a missing one does.
    """
    tag = _tag(lanelet, "speed_limit")
    if tag is None:
        return None
    return _speed_limit_tag(tag)


def lanelet_road_type(lanelet: ConstLanelet) -> Optional[str]:
    """*lanelet*'s ``subtype`` tag (road, highway, ...), or None.

    What ``lanelet_subtype`` reads off a lanelet; the default ODD's road
    type and drivable area type follow from it.
    """
    return _tag(lanelet, "subtype")


def _junction_type_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[str]:
    return _junction_type(lanelet_in_junction(lanelet, routing_graph))


def _lanelet_speed_limit_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[float]:
    return lanelet_speed_limit(lanelet)


def _speed_limit_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> _SpeedLimitOnLanelet:
    # Without a tag it can read as a number (none, or one that is not a
    # finite number above 0: _speed_limit_tag), the run reads CARLA's limit,
    # which the map cannot tell.
    limit = _lanelet_speed_limit_on_lanelet(lanelet, lanelet_map, routing_graph)
    if limit is None:
        return UNDECIDED
    return float(limit)


def _lane_count_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[int]:
    # As a run with a Lanelet2 map reads it (lane_count): nothing inside a
    # junction, and every lane in the same direction, whether or not a lane
    # change into it is allowed -- up to a lane in a junction.  A turn pocket
    # is no junction lanelet (lanelet_junction), so it counts, and it counts
    # the lanes beside it as they count it (#3083); a second pocket beyond
    # it, which is one, is left out.
    if lanelet_in_junction(lanelet, routing_graph):
        return None
    seen = {lanelet.id}
    for left in (True, False):
        here = lanelet
        while len(seen) < 64:  # a guard against a malformed map's loops
            there = neighbour(routing_graph, here, left)
            if (
                there is None
                or there.id in seen
                or lanelet_in_junction(there, routing_graph)
            ):
                break
            seen.add(there.id)
            here = there
    return len(seen)


def _location_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[str]:
    return _tag(lanelet, "location")


def _subtype_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[str]:
    return lanelet_road_type(lanelet)


def _road_type_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[str]:
    return road_type_of_subtype(lanelet_road_type(lanelet))


def _drivable_area_on_lanelet(
    lanelet: ConstLanelet, lanelet_map: LaneletMap, routing_graph: RoutingGraph
) -> Optional[str]:
    return drivable_area_of_subtype(lanelet_road_type(lanelet))


# Each probe the map decides has the function reading it off a lanelet as its
# ``on_lanelet`` attribute, which odd.route looks for (set through ``Any``:
# a function has no such attribute to the type checker).
cast(Any, in_junction).on_lanelet = _in_junction_on_lanelet
cast(Any, junction_type).on_lanelet = _junction_type_on_lanelet
cast(Any, lanelet_speed_limit_kph).on_lanelet = _lanelet_speed_limit_on_lanelet
cast(Any, speed_limit_kph).on_lanelet = _speed_limit_on_lanelet
cast(Any, lane_count).on_lanelet = _lane_count_on_lanelet
cast(Any, lanelet_location).on_lanelet = _location_on_lanelet
cast(Any, lanelet_subtype).on_lanelet = _subtype_on_lanelet
cast(Any, road_type).on_lanelet = _road_type_on_lanelet
cast(Any, drivable_area_type).on_lanelet = _drivable_area_on_lanelet
