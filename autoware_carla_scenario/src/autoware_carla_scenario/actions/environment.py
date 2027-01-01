"""Environment action: set the world's weather and sun position, the road's grip
and how far drivers see.

A wet road holds a tyre less well than a dry one, and CARLA does not know it:
its weather is drawn, never driven on.  So the action scales every vehicle's
wheel friction (``friction_force_multiplier``) to the grip the road's water
leaves it (:func:`tire_friction_range`, by the weather rules of
:mod:`autoware_carla_scenario.weather_rules`), and
:func:`follow_tire_friction` gives a vehicle spawned later the same.

Nor is CARLA's weather ever seen through: the action records how far drivers
see (:mod:`autoware_carla_scenario.visibility`), for a traffic backend that
models their sight.

The action applies numbers: the CARLA fields, the visibility and the
conditions they render (the rainfall rate, the visibility through the fog,
the wind speed, the cloud cover), which it records for the ODD's probes
(:func:`world_rainfall_rate`, :func:`world_fog_visibility_range`,
:func:`world_wind_speed`, :func:`world_cloud_cover`).  What follows from the conditions is
worked out before the run, once
(:func:`~autoware_carla_scenario.weather_rules.resolve_environment`); only
the road's water an action that sets the rain and not the water leaves
(:func:`~autoware_carla_scenario.weather_rules.road_water`, as the config's
gets it) and the grip, which may differ by vehicle, are read off the rules
here, from the CARLA weather the action leaves and the conditions the run
was set to.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

from ..conditions.base import BaseCondition
from ..utils.powertrain import note_wheel_friction_change
from ..utils.vehicles import apply_physics_control, as_vehicle
from ..value_text import shown
from ..visibility import set_world_visibility, world_visibility
from ..entity_role import _role_name
from ..weather_inputs import cloud_cover_level, time_of_day_level
from ..weather_rules import (
    custom_rules_in_use,
    merged_visibility,
    relit_visibility,
    road_water,
    vehicle_at,
    vehicle_rules_in_use,
    warn_below_rules,
    weather_at,
    weather_range,
)
from ..world_reset import episode_of, note_lights_switched, switched_light_groups
from .base import BaseAction, TickTiming

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = [
    "LIGHT_SWITCHES",
    "EnvironmentAction",
    "apply_tire_friction",
    "apply_weather_grip",
    "follow_tire_friction",
    "forget_tire_friction",
    "forget_weather_conditions",
    "tire_friction",
    "tire_friction_range",
    "world_cloud_cover",
    "world_fog_visibility_range",
    "world_rainfall_rate",
    "world_wind_speed",
    "world_tire_friction",
]

#: The weather fields given as a share, 0-100: CARLA's own range for them.
_PERCENT_FIELDS: tuple[str, ...] = (
    "cloudiness",
    "precipitation",
    "precipitation_deposits",
    "wetness",
    "wind_intensity",
    "fog_density",
)
#: The arguments that must be greater than 0.
_POSITIVE_ARGUMENTS: tuple[str, ...] = (
    "tire_friction",
    "visibility_m",
    "fog_visibility_range_m",
)
#: The arguments that must not be negative.
_NON_NEGATIVE_ARGUMENTS: tuple[str, ...] = (
    "fog_distance",
    "rainfall_rate_mm_h",
    "wind_speed_kmh",
)
#: The sun's angles, degrees, and the range each takes: CARLA's own
#: (``carla.WeatherParameters``).  Refused outside it, not wrapped: an angle
#: out of range is a typo more often than a sun meant elsewhere (#2063).
_SUN_ANGLE_RANGES: dict[str, tuple[float, float]] = {
    "sun_altitude_angle": (-90.0, 90.0),
    "sun_azimuth_angle": (0.0, 360.0),
}
#: The arguments that are quantiles, 0-1.
_QUANTILE_ARGUMENTS: tuple[str, ...] = ("tire_friction_quantile", "visibility_quantile")
#: The cloud covers *cloud_cover* takes: the taxonomy's cloudiness
#: (``odd.probes.CLOUD_COVERS``, which a test holds this to; not imported, so
#: the action does not load the ODD package).
_CLOUD_COVERS: tuple[str, ...] = ("clear", "partly_cloudy", "overcast")
#: The times of day *time_of_day* takes: the taxonomy's
#: (``odd.probes.TIMES_OF_DAY``, which a test holds this to; not imported,
#: for the same reason).
_TIMES_OF_DAY: tuple[str, ...] = ("day", "dusk", "night", "dawn")
#: What *street_lights* and *building_lights* take: leave the level's lights
#: as they are (CARLA's own day/night cycle switches them with the sun), or
#: switch every light of the group on or off and keep it so.
LIGHT_SWITCHES: tuple[str, ...] = ("unchanged", "on", "off")
#: The sun altitude, degrees, below which CARLA's day/night cycle lights the
#: street and building lights: the horizon (CARLA's "night mode starts when
#: sun_altitude_angle < 0", CARLA's Docs/core_world.md).  Once a switch
#: turned the cycle off, a group left ``unchanged`` follows it here instead.
_NIGHT_SUN_ALTITUDE: float = 0.0


def _refusal(name: str, value: float) -> str:
    """Why :class:`EnvironmentAction` refuses *value* for its argument *name*,
    or ``""`` when it takes it.

    Every value must be a number, not a boolean, and finite (an int too
    large for a float is not); the weather
    fields of :data:`_PERCENT_FIELDS` within [0, 100], *tire_friction*, *visibility_m* and
    *fog_visibility_range_m* positive, *fog_distance*, *rainfall_rate_mm_h*
    and *wind_speed_kmh* not negative, *sun_altitude_angle* within [-90, 90]
    and *sun_azimuth_angle* within [0, 360] (:data:`_SUN_ANGLE_RANGES`), the
    quantiles within [0, 1].
    """
    # True would read as 1 (#2273).
    if isinstance(value, bool):
        return f"must be a number, not {value!r}"
    try:
        finite = math.isfinite(value)
    except OverflowError:
        # An int too large for a float (10**400): not finite, refused with
        # the ValueError the others are, not an OverflowError (#2748).
        return f"must be finite, got {shown(value)}"
    if not finite:
        return f"must be finite, got {value}"
    if name in _PERCENT_FIELDS and not (0.0 <= value <= 100.0):
        return f"must be within [0, 100], got {value}"
    if name in _POSITIVE_ARGUMENTS and not value > 0.0:
        return f"must be positive, got {value}"
    if name in _NON_NEGATIVE_ARGUMENTS and not value >= 0.0:
        return f"must not be negative, got {value}"
    if name in _QUANTILE_ARGUMENTS and not (0.0 <= value <= 1.0):
        return f"must be within [0, 1], got {value}"
    if name in _SUN_ANGLE_RANGES:
        low, high = _SUN_ANGLE_RANGES[name]
        if not (low <= value <= high):
            return f"must be within [{low:g}, {high:g}], got {value}"
    return ""


def tire_friction_range(
    wetness: float, precipitation_deposits: float = 0.0
) -> tuple[float, float]:
    """The ``(low, high)`` share of the dry road's grip a road this wet leaves.

    The weather rules' ``tire_friction``
    (:mod:`autoware_carla_scenario.weather_rules`): by default, by how wet the
    road is -- the wetter of the two holds -- a dry road's around its own
    grip, a wet one's about three quarters of it, a flooded one's about half.

    Args:
        wetness: The weather's ``wetness``, 0-100.
        precipitation_deposits: Its standing water, 0-100.
    """
    return weather_range("tire_friction", _water(wetness, precipitation_deposits))


def tire_friction(
    wetness: float, precipitation_deposits: float = 0.0, quantile: float = 0.5
) -> float:
    """The share of the dry road's grip at *quantile* (0-1) of its
    distribution, which spans :func:`tire_friction_range`.

    0.5, the default, is its median: a dry road's is 1.0.
    """
    return weather_at(
        "tire_friction", _water(wetness, precipitation_deposits), quantile
    )


def _water(wetness: float, precipitation_deposits: float) -> dict[str, float]:
    """What the rules' grip reads: CARLA's wetness and standing water."""
    return {
        "carla_wetness": float(wetness),
        "carla_precipitation_deposits": float(precipitation_deposits),
    }


#: World (episode) id -> the rainfall rate (mm/h), the visibility through the
#: fog (m), the wind speed (km/h) and the cloud cover (a label) the run was
#: set to, where an action named them.
_RAINFALL: dict[int, float] = {}
_FOG_VISIBILITY: dict[int, float] = {}
_WIND_SPEED: dict[int, float] = {}
_CLOUD_COVER: dict[int, str] = {}
#: World (episode) id -> the time of day an action named (``time_of_day``),
#: kept to the light the sun renders when a later action moves it: a cause
#: the run's visibility follows into a new light (#4308).  Not what the ODD's
#: ``time_of_day`` probe reads, which reads the sun.
_TIME_OF_DAY: dict[int, str] = {}

#: The CARLA field that renders each recorded condition, by the condition's
#: ``environment`` key: an action that sets the field and not the condition
#: renders weather the recorded condition no longer names, so the ODD stops
#: measuring it (#3662).  The cloudiness is not among them: the cloud cover is
#: the sky's, whatever the rain's clouds add to CARLA's cloudiness.
_RENDERED_BY: tuple[tuple[str, str, dict[int, float]], ...] = (
    ("rainfall_rate_mm_h", "precipitation", _RAINFALL),
    ("fog_visibility_range_m", "fog_density", _FOG_VISIBILITY),
    ("wind_speed_kmh", "wind_intensity", _WIND_SPEED),
)
#: World (episode) id -> the conditions (by ``environment`` key) the ODD no
#: longer measures there: recorded, and then rendered anew by an action that
#: set their CARLA field alone (#3662).  Only the probes read it
#: (:func:`world_rainfall_rate`, ...); the visibility, the road's water and
#: the grip keep reading the condition recorded, the last one named -- as
#: ``_TIME_OF_DAY`` is kept apart from the ``time_of_day`` probe (#4308).
_UNMEASURED: dict[int, set[str]] = {}


def _measured(store: dict[int, float], key: str, world_id: int) -> bool:
    """Whether the ODD measures the condition *key*, recorded in *store*, in
    the world *world_id*."""
    return world_id in store and key not in _UNMEASURED.get(world_id, ())


def _set_measured(world_id: int, key: str, measured: bool) -> None:
    """Record whether the ODD measures the condition *key* in the world;
    another world's is dropped."""
    for old in [w for w in _UNMEASURED if w != world_id]:
        del _UNMEASURED[old]
    unmeasured = _UNMEASURED.setdefault(world_id, set())
    if measured:
        unmeasured.discard(key)
    else:
        unmeasured.add(key)


def _record_condition(store: dict[int, float], world_id: int, value: float) -> None:
    """Record *value* for the world; another world's is dropped."""
    for old in [w for w in store if w != world_id]:
        del store[old]
    store[world_id] = value


def _record_label(store: dict[int, str], world_id: int, label: str) -> None:
    """Record *label* for the world; another world's is dropped."""
    for old in [w for w in store if w != world_id]:
        del store[old]
    store[world_id] = label


def world_rainfall_rate(world_id: Optional[int]) -> Optional[float]:
    """The rainfall rate, mm/h, an action set the world *world_id* to, or
    ``None``: what the ODD's ``rainfall_rate_mm_h`` probe reads.  A run that
    sets CARLA's precipitation alone names no rainfall rate, and once a later
    action sets the precipitation and names no rainfall rate, the ODD no
    longer measures the one recorded (#3662): the rain CARLA renders is then
    no rate the run named.  The drivers' visibility, the road's water and the
    grip still follow the rate last named."""
    if world_id is None or not _measured(_RAINFALL, "rainfall_rate_mm_h", world_id):
        return None
    return _RAINFALL[world_id]


def world_fog_visibility_range(world_id: Optional[int]) -> Optional[float]:
    """The visibility through the fog, m, an action set the world *world_id*
    to, or ``None``: what the ODD's ``fog_visibility_range_m`` probe reads.
    Once a later action sets CARLA's *fog_density* and names no visibility
    through the fog, the ODD no longer measures the one recorded, which the
    drivers' visibility still follows (#3662)."""
    if world_id is None or not _measured(
        _FOG_VISIBILITY, "fog_visibility_range_m", world_id
    ):
        return None
    return _FOG_VISIBILITY[world_id]


def world_wind_speed(world_id: Optional[int]) -> Optional[float]:
    """The wind speed, km/h, an action set the world *world_id* to, or
    ``None``: what the ODD's ``wind_speed_kmh`` probe reads.  Once a later
    action sets CARLA's *wind_intensity* and names no wind speed, the ODD no
    longer measures the one recorded, which the drivers' visibility still
    follows (#3662)."""
    if world_id is None or not _measured(_WIND_SPEED, "wind_speed_kmh", world_id):
        return None
    return _WIND_SPEED[world_id]


def world_cloud_cover(world_id: Optional[int]) -> Optional[str]:
    """The cloud cover (``clear``, ``partly_cloudy``, ``overcast``) an action
    set the world *world_id* to, or ``None``: what the ODD's ``cloud_cover``
    probe reads.  The cloudiness CARLA renders may be more than it -- rain
    clouds the sky (the weather rules' ``carla_cloudiness``) -- but the
    condition the run was set to is the sky's.  A run that sets CARLA's
    cloudiness alone names no cloud cover, and a later action that sets it
    alone keeps the one recorded: a rain-only ``resolve_environment`` sets
    the rain's clouds (#3662)."""
    if world_id is None or world_id not in _CLOUD_COVER:
        return None
    return _CLOUD_COVER[world_id]


def forget_weather_conditions() -> None:
    """Forget every world's conditions; the runner calls this for every run,
    so a run that names none does not read the last run's."""
    _RAINFALL.clear()
    _FOG_VISIBILITY.clear()
    _WIND_SPEED.clear()
    _CLOUD_COVER.clear()
    _TIME_OF_DAY.clear()
    _UNMEASURED.clear()


#: World (episode) id -> the grip share last applied in it.
_TIRE_FACTORS: dict[int, float] = {}
#: World (episode) id -> vehicle id -> its wheels' friction before any was
#: applied: a later factor scales these, not what an earlier one left.
_TIRE_BASES: dict[int, dict[int, list[float]]] = {}
#: World (episode) id -> the ids of every actor already looked at, vehicle or
#: not, so following the world reads only the actors new since.
_TIRE_SEEN: dict[int, set[int]] = {}
#: World (episode) id -> the weather the grip was read off -- its numbers and
#: its labels -- and the quantile, when it was (:func:`apply_weather_grip`):
#: each vehicle's grip is then its own rules'
#: (:func:`~autoware_carla_scenario.weather_rules.vehicle_at`).
_TIRE_WEATHER: dict[int, tuple[dict[str, float], dict[str, str], float]] = {}
#: World (episode) id -> the grip share the ego was given, where it differs
#: by vehicle: what the ODD's ``tire_friction`` probe reads.
_TIRE_EGO: dict[int, float] = {}


def _tire_state(world_id: int) -> tuple[dict[int, list[float]], set[int]]:
    """The world's base frictions and seen actors; another world's are dropped
    (an episode once left is not come back to)."""
    for old in [w for w in _TIRE_BASES if w != world_id]:
        del _TIRE_BASES[old]
        if old in _TIRE_SEEN:
            del _TIRE_SEEN[old]
        if old in _TIRE_FACTORS:
            del _TIRE_FACTORS[old]
        if old in _TIRE_WEATHER:
            del _TIRE_WEATHER[old]
        if old in _TIRE_EGO:
            del _TIRE_EGO[old]
    return _TIRE_BASES.setdefault(world_id, {}), _TIRE_SEEN.setdefault(world_id, set())


def _scale_wheels(
    bases: dict[int, list[float]], actor: "carla.Actor", factor: float
) -> None:
    """Set *actor*'s wheel friction to *factor* times what it was spawned with."""
    vehicle = as_vehicle(actor)
    physics = vehicle.get_physics_control()
    wheels = list(physics.wheels)
    if actor.id not in bases:
        bases[actor.id] = [float(w.friction_force_multiplier) for w in wheels]
    changed = False
    for wheel, spawned in zip(wheels, bases[actor.id]):
        wanted = spawned * factor
        if abs(float(wheel.friction_force_multiplier) - wanted) > 1e-6:
            wheel.friction_force_multiplier = wanted
            changed = True
    if changed:
        physics.wheels = wheels
        # Not vehicle.apply_physics_control: CARLA 0.10 would put its curves'
        # leading keys in twice and weaken the vehicle's steering.
        apply_physics_control(actor, physics)
        # A follower's powertrain reads its grip again (#2458).
        note_wheel_friction_change()


def _vehicle_factor(world_id: int, actor: "carla.Actor", factor: float) -> float:
    """*actor*'s grip share: its own rules' at the world's weather and
    quantile where the rules differ by vehicle, else the world's *factor*."""
    if world_id not in _TIRE_WEATHER or not vehicle_rules_in_use():
        return factor
    inputs, labels, quantile = _TIRE_WEATHER[world_id]
    role = _role_name(actor)
    return vehicle_at(
        "tire_friction",
        inputs,
        quantile,
        str(actor.type_id),
        "" if role is None else role,
        labels,
    )


def _scale_vehicles(
    world: "carla.World", actors: "carla.ActorList", factor: float
) -> int:
    """Scale the wheels of the vehicles among *actors*, each by its own grip
    share (:func:`_vehicle_factor`); return how many."""
    world_id = world.id
    bases, seen = _tire_state(world_id)
    count = 0
    for actor in actors.filter("vehicle.*"):
        # Looked at once: a vehicle gone since the list was read, or one
        # without wheels, is left as it is rather than tried every tick.
        seen.add(actor.id)
        try:
            share = _vehicle_factor(world_id, actor, factor)
            _scale_wheels(bases, actor, share)
            if share != factor and _role_name(actor) == "Ego":
                _TIRE_EGO[world_id] = share
        except RuntimeError:
            continue
        except AttributeError:
            continue
        count += 1
    return count


def apply_tire_friction(world: "carla.World", factor: float) -> None:
    """Give every vehicle in *world* *factor* times the grip it was spawned with.

    The factor is remembered for the world, so :func:`follow_tire_friction`
    gives the vehicles spawned later the same.  Applied again, a factor
    replaces the last one rather than scaling what it left; the same factor
    again only reaches the vehicles new since.

    Raises:
        ValueError: If *factor* is not positive.
    """
    if not factor > 0.0:
        raise ValueError(f"tire friction must be positive, got {factor}")
    _set_grip(world, factor, None)


def apply_weather_grip(
    world: "carla.World",
    inputs: dict[str, float],
    quantile: float,
    labels: Optional[dict[str, str]] = None,
) -> None:
    """Give every vehicle in *world* the grip the weather *inputs* (and
    *labels*, its categorical inputs: the time of day, the cloud cover)
    leave, at *quantile* (0-1) of its distribution: the run's rules', or,
    where they differ by vehicle (``environment.rules.vehicles``), each
    vehicle's own.

    Remembered for the world, as :func:`apply_tire_friction`'s factor is, so
    :func:`follow_tire_friction` gives a vehicle spawned later its own.
    """
    named: dict[str, str] = {}
    if labels is not None:
        named = dict(labels)
    share = weather_at("tire_friction", inputs, quantile, named)
    _set_grip(world, share, (dict(inputs), named, quantile))


def _set_grip(
    world: "carla.World",
    factor: float,
    weather: Optional[tuple[dict[str, float], dict[str, str], float]],
) -> None:
    """Record the world's grip -- *factor*, and the *weather* each vehicle's
    is read off, if any -- and scale its vehicles; the same again only
    reaches the vehicles new since."""
    world_id = world.id
    _tire_state(world_id)
    same_weather = (weather is None and world_id not in _TIRE_WEATHER) or (
        weather is not None
        and world_id in _TIRE_WEATHER
        and _TIRE_WEATHER[world_id] == weather
    )
    if world_id in _TIRE_FACTORS and _TIRE_FACTORS[world_id] == factor and same_weather:
        follow_tire_friction(world)
        return
    _TIRE_FACTORS[world_id] = factor
    if world_id in _TIRE_EGO:
        del _TIRE_EGO[world_id]
    if weather is None:
        if world_id in _TIRE_WEATHER:
            del _TIRE_WEATHER[world_id]
    else:
        _TIRE_WEATHER[world_id] = weather
    count = _scale_vehicles(world, world.get_actors(), factor)
    if weather is not None and vehicle_rules_in_use():
        logger.info(
            "Tire friction set by each vehicle's rules on %d vehicle(s) "
            "(%.3f of the dry road's by the default rules)",
            count,
            factor,
        )
    else:
        logger.info(
            "Tire friction set to %.3f of the dry road's on %d vehicle(s)",
            factor,
            count,
        )


def world_tire_friction(world_id: Optional[int]) -> Optional[float]:
    """The share of the dry road's grip :func:`apply_tire_friction` (or
    :func:`apply_weather_grip`) last gave the vehicles of the world
    *world_id* -- the ego's, where it differs by vehicle -- or ``None`` where
    it gave none.

    What the ODD's ``tire_friction`` probe reads.  The vehicles' wheels are
    CARLA's physics alone: no traffic backend reads it.
    """
    if world_id is None:
        return None
    # Where it differs by vehicle, the ego's.
    if world_id in _TIRE_EGO:
        return _TIRE_EGO[world_id]
    if world_id in _TIRE_FACTORS:
        return _TIRE_FACTORS[world_id]
    return None


def forget_tire_friction(world: "carla.World") -> None:
    """Put back the grip the vehicles of *world* were spawned with, and forget
    every world's tire friction; the runner calls this for every run.

    A soft world reset keeps the episode, so without this a run that sets no
    grip would read (:func:`world_tire_friction`) and give the vehicles it
    spawns (:func:`follow_tire_friction`) the grip the last run set.  The
    vehicles that grip was applied to mostly went with that run, but not
    every one: an ego that attaches to an actor someone else spawned outlives
    the run, and every vehicle does where the world reset before the next
    run failed (``ScenarioRunner.reset_world`` logs it; a retried attempt is
    reset as any other run is).  Such a vehicle gets its
    spawned grip back before its base is forgotten, so the next run's grip
    scales that rather than what the last one left.  Nothing is asked of the
    server when no grip was ever applied.
    """
    world_id = world.id
    if world_id in _TIRE_BASES and len(_TIRE_BASES[world_id]) > 0:
        bases = _TIRE_BASES[world_id]
        for actor in world.get_actors().filter("vehicle.*"):
            if actor.id not in bases:
                continue
            try:
                _scale_wheels(bases, actor, 1.0)
            except RuntimeError:
                continue
            except AttributeError:
                continue
    _TIRE_FACTORS.clear()
    _TIRE_BASES.clear()
    _TIRE_SEEN.clear()
    # The ego's own grip and the weather each vehicle's was read off too:
    # world_tire_friction() reads the ego's first.
    _TIRE_WEATHER.clear()
    _TIRE_EGO.clear()


def follow_tire_friction(world: "carla.World") -> None:
    """Give the vehicles spawned since the last call the world's tire friction.

    A tick callback, which :class:`~autoware_carla_scenario.BaseScenario`
    registers for a scenario with an action that sets the grip: background
    traffic spawns during the run, after the weather was set.  It reads the
    actors' ids off the world's snapshot and asks the server only for those
    it has not looked at; nothing happens before :func:`apply_tire_friction`
    set a factor for *world*.
    """
    world_id = world.id
    if world_id not in _TIRE_FACTORS:
        return
    _bases, seen = _tire_state(world_id)
    new = [snapshot.id for snapshot in world.get_snapshot() if snapshot.id not in seen]
    if len(new) == 0:
        return
    seen.update(new)
    _scale_vehicles(world, world.get_actors(new), _TIRE_FACTORS[world_id])


def _set_weather_field(
    weather: "carla.WeatherParameters", name: str, value: float
) -> None:
    """Set the ``carla.WeatherParameters`` attribute constructor parameter *name* sets.

    Every parameter sets the attribute of its own name.  Spelled out rather
    than ``setattr(weather, name, value)``, which no type checker sees
    through: a new knob is a parameter, an entry in
    ``EnvironmentAction``'s settings and a branch here.
    """
    if name == "cloudiness":
        weather.cloudiness = value
    elif name == "precipitation":
        weather.precipitation = value
    elif name == "precipitation_deposits":
        weather.precipitation_deposits = value
    elif name == "wetness":
        weather.wetness = value
    elif name == "wind_intensity":
        weather.wind_intensity = value
    elif name == "fog_density":
        weather.fog_density = value
    elif name == "fog_distance":
        weather.fog_distance = value
    elif name == "sun_altitude_angle":
        weather.sun_altitude_angle = value
    elif name == "sun_azimuth_angle":
        weather.sun_azimuth_angle = value
    else:
        raise KeyError(name)


def _switch_lights(world: "carla.World", group: int, on: bool) -> int:
    """Switch every light of the level's light *group* (a
    ``carla.LightGroup``) *on* or off; return how many there are."""
    manager = world.get_lightmanager()
    lights = manager.get_all_lights(group)
    if on:
        manager.turn_on(lights)
    else:
        manager.turn_off(lights)
    return len(lights)


def _light_groups() -> tuple[tuple[str, int], ...]:
    """The light groups an action switches, by name: the street and the
    building lights (``carla.LightGroup``)."""
    import typesafe_carla.carla as carla  # noqa: PLC0415

    return (
        ("street", int(carla.LightGroup.Street)),
        ("building", int(carla.LightGroup.Building)),
    )


def _apply_light_switches(
    world: "carla.World", street_lights: str, building_lights: str
) -> None:
    """Switch the street and the building lights as *street_lights* and
    *building_lights* (:data:`LIGHT_SWITCHES`) say, before the weather is set.

    CARLA's day/night cycle switches the street and building lights with the
    sun whenever the weather changes, which would undo a switch made here;
    so a switch first turns the cycle off, for the rest of the episode
    (every later weather change keeps the lights as switched).  A group left
    ``unchanged`` then follows the sun the way the cycle would
    (:func:`_light_with_the_sun`, after the weather).

    The episode is noted as one whose lights were switched, with the groups
    switched
    (:func:`~autoware_carla_scenario.world_reset.note_lights_switched`): a
    soft reset cannot put the cycle and every light back as the freshly
    loaded world had them, so it refuses that episode and the runner loads
    the map instead (#2849).
    """
    if street_lights == "unchanged" and building_lights == "unchanged":
        return
    switches = (street_lights, building_lights)
    groups = _light_groups()
    switched: list[int] = []
    for i in range(len(groups)):
        if switches[i] != "unchanged":
            switched.append(groups[i][1])
    # Before anything is switched: a switch that fails halfway leaves the
    # lights changed all the same.
    episode = episode_of(world)
    if episode is not None:
        note_lights_switched(episode, switched)
    world.get_lightmanager().set_day_night_cycle(False)
    for i in range(len(groups)):
        name, group = groups[i]
        switch = switches[i]
        if switch != "unchanged":
            count = _switch_lights(world, group, switch == "on")
            logger.info("Switched %d %s lights %s", count, name, switch)


def _light_with_the_sun(
    world: "carla.World",
    street_lights: str,
    building_lights: str,
    weather: "carla.WeatherParameters",
) -> None:
    """Once the day/night cycle is off in the episode (a switch by this
    action or an earlier one, :func:`_apply_light_switches`), light every
    group nothing switched with the sun, as the cycle would have: on while
    the sun of *weather* -- the weather the action leaves -- is below the horizon
    (:data:`_NIGHT_SUN_ALTITUDE`), off otherwise.  A group switched ``on`` or
    ``off`` keeps its switch; with the cycle on, nothing is touched (#3407).
    """
    switches = (street_lights, building_lights)
    switched = switched_light_groups(episode_of(world))
    groups = _light_groups()
    for i in range(len(groups)):
        if switches[i] != "unchanged":
            switched.add(groups[i][1])
    if len(switched) == 0:
        return
    # Read only once the cycle is off: with it on, the weather is the cycle's.
    sun_altitude_angle = float(weather.sun_altitude_angle)
    on = sun_altitude_angle < _NIGHT_SUN_ALTITUDE
    for name, group in groups:
        if group not in switched:
            count = _switch_lights(world, group, on)
            logger.info(
                "Switched %d %s lights %s with the sun (%g deg)",
                count,
                name,
                "on" if on else "off",
                sun_altitude_angle,
            )


def _weather_inputs(
    world_id: int, weather: "carla.WeatherParameters"
) -> dict[str, float]:
    """The numbers the rules' grip reads in the world *world_id*, its weather
    *weather*: every CARLA field (``weather_rules.CARLA_QUANTITIES``), and
    the conditions the run was set to -- the rainfall rate, the visibility
    through the fog, the wind speed -- and how far its drivers see, where
    they were named (a cause not named reads the rules' default, as it does
    before the run, ``resolve_environment``).  So a ``tire_friction`` part
    reading a cause or another quantity reads the run's (#1938)."""
    inputs: dict[str, float] = {
        "carla_precipitation": float(weather.precipitation),
        "carla_cloudiness": float(weather.cloudiness),
        "carla_precipitation_deposits": float(weather.precipitation_deposits),
        "carla_wetness": float(weather.wetness),
        "carla_wind_intensity": float(weather.wind_intensity),
        "carla_fog_density": float(weather.fog_density),
        "carla_sun_altitude": float(weather.sun_altitude_angle),
        "carla_sun_azimuth": float(weather.sun_azimuth_angle),
    }
    if world_id in _RAINFALL:
        inputs["rainfall_rate"] = _RAINFALL[world_id]
    if world_id in _FOG_VISIBILITY:
        inputs["fog_visibility_range"] = _FOG_VISIBILITY[world_id]
    if world_id in _WIND_SPEED:
        inputs["wind_speed"] = _WIND_SPEED[world_id]
    seen = world_visibility(world_id)
    if seen is not None:
        inputs["visibility"] = seen
    return inputs


def _weather_labels(
    world_id: int, weather: "carla.WeatherParameters"
) -> dict[str, str]:
    """The labels the rules' grip reads in the world *world_id*: the time of
    day CARLA's sun renders and the cloud cover the run was set to, else the
    one CARLA's clouds render -- what the ODD's ``time_of_day`` and
    ``cloud_cover`` probes read."""
    sky = (
        _CLOUD_COVER[world_id]
        if world_id in _CLOUD_COVER
        else cloud_cover_level(float(weather.cloudiness))
    )
    return {
        "time_of_day": time_of_day_level(
            float(weather.sun_altitude_angle), float(weather.sun_azimuth_angle)
        ),
        "cloudiness": sky,
    }


class EnvironmentAction(BaseAction):
    """Change the weather and the position of the sun.

    OpenSCENARIO's ``EnvironmentAction``, as far as CARLA models it.  The one
    action here that changes what the **sensors** see rather than how a vehicle
    drives, which is what makes it worth having beyond scenario coverage: a
    perception scenario that cannot set the weather is not testing perception.

    **Every field is optional and means "leave as is".**  The action reads the
    world's current weather and overwrites only what it was given, so a
    scenario that wants rain does not have to restate the sun's position and
    silently reset it to a default.

    **It applies numbers.**  The conditions a run is given -- the rainfall
    rate, the visibility through the fog, the time of day -- are rendered by
    CARLA's fields, and what those are follows from the conditions by the
    weather rules, worked out once before the run
    (:func:`~autoware_carla_scenario.weather_rules.resolve_environment`; the
    runner does it for a config's ``environment``, the sampler for the cases
    it draws)::

        EnvironmentAction(**resolve_environment({"rainfall_rate_mm_h": 5.0}))

    It takes whatever :func:`~autoware_carla_scenario.weather_rules.resolve_environment`
    hands back, the ``time_of_day`` and ``visibility_quantile`` it passes
    through included: those two are checked, and not applied (the sun
    renders the time of day, and the visibility they lead to is already
    worked out).

    *rainfall_rate_mm_h*, *fog_visibility_range_m*, *wind_speed_kmh* and
    *cloud_cover* are recorded as what the run was set to, which the ODD's
    probes read (:func:`world_rainfall_rate`,
    :func:`world_fog_visibility_range`, :func:`world_wind_speed`,
    :func:`world_cloud_cover`); the time of day is read off CARLA's sun, and
    the cloud cover off CARLA's clouds when no action named one.  A
    *time_of_day* named is recorded only as a cause the run's visibility
    follows when a later action moves the sun.  An action that sets the
    CARLA field rendering a recorded condition and names no value for the
    condition -- *precipitation* without *rainfall_rate_mm_h*, *fog_density*
    without *fog_visibility_range_m*, *wind_intensity* without
    *wind_speed_kmh* -- renders weather the recorded one no longer names:
    the ODD stops measuring it, with a warning, so its probe reads nothing
    rather than a stale bucket (#3662).  The condition stays recorded as a
    cause: the drivers' visibility, the road's water and the grip still
    follow the one last named.  One that names the condition with the field
    records the condition named, and the ODD measures it again.  The road's
    water (*wetness*, *precipitation_deposits*) and *fog_distance* render no
    condition, and the *cloudiness* renders the rain's clouds as well as the
    sky: setting them changes nothing the ODD measures.

    Which phase it runs in is where it is registered; the Python API has no
    default (the editor's card defaults to ``init``).  Most scenarios set the
    weather once, in ``init``, before anything moves; registering it on the
    tick loop instead is what makes the weather change *during* a run.

    **How far drivers see** is *visibility_m*, when given: the action records
    it (:func:`~autoware_carla_scenario.visibility.set_world_visibility`), and
    a traffic backend that models drivers' sight (``sumo``) holds its traffic
    to it, and the TrafficManager with ``follow_visibility: true``.  During
    a run -- once an earlier action (the config's ``environment``) recorded
    a condition or a visibility -- an action that names causes of its own
    with *visibility_m* sees through the run's too: its visibility is read
    as the quantile it is of what its own causes leave, and set to that
    quantile of what the merged causes leave -- its own, the rainfall rate,
    the visibility through the fog, the wind speed and the cloud cover the
    run recorded and it does not restate, and the time of day the sun
    renders (:func:`~autoware_carla_scenario.weather_rules.merged_visibility`,
    #2458).  So ``resolve_environment({"rainfall_rate_mm_h": 5.0})`` in a
    foggy night keeps the fog's and the night's sight.  A *visibility_m*
    outside what its causes leave is a visibility given outright, and kept.
    An action that moves the sun and names no *visibility_m* carries the
    run's visibility into the new light: read as the quantile it is of what
    the run's recorded causes leave in the light the sun rendered before,
    and set to that quantile of what they leave in the light it renders now
    (:func:`~autoware_carla_scenario.weather_rules.relit_visibility`,
    #4114), as a mid-run ``time_of_day`` is (#3195).  The time of day an
    earlier action named is such a cause too, so a run whose visibility came
    from ``time_of_day`` alone sees the new light's (#4308).  A sun moved
    within the same light, or a run with no cause recorded (a visibility
    given outright), leaves it as it is.

    **The road's grip follows the water on it.**  An action that sets the
    rain (*precipitation*) and not the road's *wetness* or standing water
    (*precipitation_deposits*) sets those to what the weather rules give the
    rain, at their median
    (:func:`~autoware_carla_scenario.weather_rules.road_water`, as a config's
    ``environment`` does before the run): the same rain leaves the same grip
    however it is set (#2063), and stopping it (``precipitation=0``) dries
    the road at once.  A *wetness* or *precipitation_deposits* given wins:
    give them to keep the road wet after the rain.  An action that sets the rain, the
    ``wetness`` or the standing water, or names a tire friction, scales every
    vehicle's wheel friction to the share of the dry road's grip the
    resulting weather leaves (:func:`tire_friction`): *tire_friction* if
    given, else the value at *tire_friction_quantile* of its distribution,
    which spans :func:`tire_friction_range` -- by default the quantile an
    earlier action in the run read the grip at, else its median, so a dry
    road keeps the dry grip -- read off each vehicle's rules where they
    differ by vehicle.  Under rules other than the default ones (a rule file
    of the run's, or rules by vehicle) every action does, whatever it sets,
    since their grip may differ from CARLA's on any road (#1937) -- but one
    that names no grip, quantile or water keeps a grip named outright
    earlier in the run.  The rules
    read every CARLA field of the weather it leaves and the conditions the
    run was set to -- the rainfall rate, the visibility through the fog, the
    wind speed, the cloud cover, the time of day CARLA's sun renders, how far
    drivers see -- where named (#1938).  Vehicles spawned later get it from
    :func:`follow_tire_friction`.

    Args:
        cloudiness: 0-100.
        precipitation: Rain intensity, 0-100.  Without *rainfall_rate_mm_h*,
            the ODD no longer measures the rainfall rate recorded (#3662).
        precipitation_deposits: Standing water on the road, 0-100.
        wetness: Surface wetness, 0-100.
        wind_intensity: 0-100.  Without *wind_speed_kmh*, the ODD no longer
            measures the wind speed recorded (#3662).
        fog_density: 0-100.  Without *fog_visibility_range_m*, the ODD no
            longer measures the visibility through the fog recorded (#3662).
        fog_distance: Metres before fog starts, not negative.
        sun_altitude_angle: Degrees above the horizon, -90 to 90; negative
            is night.
        sun_azimuth_angle: Degrees, 0 to 360.
        rainfall_rate_mm_h: The rainfall rate the run is set to, mm/h:
            recorded, not applied.  Keyword-only.
        fog_visibility_range_m: The visibility through the fog the run is set
            to, metres: recorded, not applied.  Keyword-only.
        wind_speed_kmh: The wind speed the run is set to, km/h: recorded, not
            applied.  Keyword-only.
        cloud_cover: The cloud cover the run is set to, ``clear``,
            ``partly_cloudy`` or ``overcast``: recorded, not applied (the
            *cloudiness* that renders it may be more: rain clouds the sky).
            Keyword-only.
        tire_friction: The vehicles' grip, as a share of the dry road's
            (1.0): fixed, whatever the weather.  Keyword-only.
        tire_friction_quantile: The quantile of the distribution of grip the
            weather leaves (:func:`tire_friction_range`) the vehicles' is at,
            0 (its low end) to 1 (its high end); when the action sets
            the grip (:attr:`sets_tire_friction`) and this is not given,
            the one an earlier action in the run read it at, else 0.5.  *tire_friction* wins over it.  An ODD sweep
            draws it per case.  Keyword-only.
        visibility_m: How far drivers see, metres.  Keyword-only.
        time_of_day: The time of day the run is set to, ``day``, ``dusk``,
            ``night`` or ``dawn``: checked, and not applied -- the sun
            (*sun_altitude_angle*, *sun_azimuth_angle*) renders it, and the
            ODD reads it off the sun.  Recorded only as a cause of the run's
            visibility, which a later action that moves the sun carries into
            the new light (#4308).  Taken so that what
            ``resolve_environment`` hands back builds the action.
            Keyword-only.
        visibility_quantile: The quantile, 0-1, of how far drivers see that
            ``resolve_environment`` read *visibility_m* at: checked, and not
            applied (*visibility_m* is the visibility).  Keyword-only.
        street_lights: The level's street lights (``carla.LightGroup.Street``):
            ``unchanged`` (the default) leaves them to CARLA, whose day/night
            cycle lights them when the sun sets; ``on`` or ``off`` switches
            every one of them so and keeps it so for the rest of the episode
            (the day/night cycle is turned off; a soft reset then loads the
            map instead, ``world_reset``).  Once the cycle is off, a group
            left ``unchanged`` follows the sun as the cycle would: on when
            this action, or a later one, leaves the sun below the horizon
            (an altitude below 0), off otherwise.  Keyword-only.
        building_lights: The same for the buildings' lights
            (``carla.LightGroup.Building``).  Keyword-only.
        condition: Trigger condition (see :class:`BaseCondition`).
        timing: Tick phase.
        label: Human-readable identifier.
        once: If ``True`` (default) the action fires at most once.

    Raises:
        ValueError: A numeric argument is a boolean or not finite (NaN or
            infinite); a
            weather field given as 0-100 (*cloudiness*, *precipitation*,
            *precipitation_deposits*, *wetness*, *wind_intensity*,
            *fog_density*) is outside it; *tire_friction*, *visibility_m* or
            *fog_visibility_range_m* is not positive; *fog_distance*,
            *rainfall_rate_mm_h* or *wind_speed_kmh* is negative;
            *sun_altitude_angle* is outside [-90, 90] or *sun_azimuth_angle*
            outside [0, 360]; *tire_friction_quantile* or
            *visibility_quantile* is outside [0, 1]; or *cloud_cover* or
            *time_of_day* is none of its labels.  The message names
            the argument.  *street_lights* or *building_lights* is none of
            :data:`LIGHT_SWITCHES`.

    **Night.**  CARLA has no clock: night is the sun more than 6 degrees
    below the horizon, a *sun_altitude_angle* below -6 degrees (the ODD's
    ``night``), -30 in Euro NCAP's night tests.  CARLA then lights the
    street lights; a test run "without street lights" sets *street_lights*
    to ``off`` too::

        EnvironmentAction(sun_altitude_angle=-30.0, street_lights="off")
    """

    _settings: dict[str, float]
    _rainfall_rate_mm_h: Optional[float]
    _fog_visibility_range_m: Optional[float]
    _wind_speed_kmh: Optional[float]
    _cloud_cover: Optional[str]
    _time_of_day: Optional[str]
    _tire_friction: Optional[float]
    _tire_friction_quantile: Optional[float]
    _visibility_m: Optional[float]
    _street_lights: str
    _building_lights: str

    def __init__(
        self,
        cloudiness: Optional[float] = None,
        precipitation: Optional[float] = None,
        precipitation_deposits: Optional[float] = None,
        wetness: Optional[float] = None,
        wind_intensity: Optional[float] = None,
        fog_density: Optional[float] = None,
        fog_distance: Optional[float] = None,
        sun_altitude_angle: Optional[float] = None,
        sun_azimuth_angle: Optional[float] = None,
        condition: Optional[BaseCondition] = None,
        timing: TickTiming = TickTiming.PRE_TICK,
        *,
        rainfall_rate_mm_h: Optional[float] = None,
        fog_visibility_range_m: Optional[float] = None,
        wind_speed_kmh: Optional[float] = None,
        cloud_cover: Optional[str] = None,
        tire_friction: Optional[float] = None,
        tire_friction_quantile: Optional[float] = None,
        visibility_m: Optional[float] = None,
        time_of_day: Optional[str] = None,
        visibility_quantile: Optional[float] = None,
        street_lights: str = "unchanged",
        building_lights: str = "unchanged",
        label: str = "environment",
        once: bool = True,
    ) -> None:
        super().__init__(label=label, condition=condition, timing=timing, once=once)
        for name, value in (
            ("cloudiness", cloudiness),
            ("precipitation", precipitation),
            ("precipitation_deposits", precipitation_deposits),
            ("wetness", wetness),
            ("wind_intensity", wind_intensity),
            ("fog_density", fog_density),
            ("fog_distance", fog_distance),
            ("sun_altitude_angle", sun_altitude_angle),
            ("sun_azimuth_angle", sun_azimuth_angle),
            ("rainfall_rate_mm_h", rainfall_rate_mm_h),
            ("fog_visibility_range_m", fog_visibility_range_m),
            ("wind_speed_kmh", wind_speed_kmh),
            ("tire_friction", tire_friction),
            ("tire_friction_quantile", tire_friction_quantile),
            ("visibility_m", visibility_m),
            ("visibility_quantile", visibility_quantile),
        ):
            if value is not None:
                refusal = _refusal(name, value)
                if refusal != "":
                    raise ValueError(f"EnvironmentAction: {name} {refusal}")
        self._rainfall_rate_mm_h = rainfall_rate_mm_h
        self._fog_visibility_range_m = fog_visibility_range_m
        if cloud_cover is not None and str(cloud_cover) not in _CLOUD_COVERS:
            raise ValueError(
                f"EnvironmentAction: cloud_cover must be one of "
                f"{list(_CLOUD_COVERS)}, got {cloud_cover!r}"
            )
        if time_of_day is not None and str(time_of_day) not in _TIMES_OF_DAY:
            raise ValueError(
                f"EnvironmentAction: time_of_day must be one of "
                f"{list(_TIMES_OF_DAY)}, got {time_of_day!r}"
            )
        self._wind_speed_kmh = wind_speed_kmh
        self._cloud_cover = cloud_cover
        self._time_of_day = time_of_day
        self._tire_friction = tire_friction
        self._tire_friction_quantile = tire_friction_quantile
        self._visibility_m = visibility_m
        if visibility_quantile is not None and visibility_m is None:
            logger.debug(
                "EnvironmentAction '%s': visibility_quantile %s is given without "
                "visibility_m; it is not applied",
                label,
                visibility_quantile,
            )
        for name, switch in (
            ("street_lights", street_lights),
            ("building_lights", building_lights),
        ):
            if switch not in LIGHT_SWITCHES:
                raise ValueError(
                    f"EnvironmentAction: {name} must be one of "
                    f"{list(LIGHT_SWITCHES)}, got {switch!r}"
                )
        self._street_lights = street_lights
        self._building_lights = building_lights
        settings: dict[str, float] = {}
        for name, value in (
            ("cloudiness", cloudiness),
            ("precipitation", precipitation),
            ("precipitation_deposits", precipitation_deposits),
            ("wetness", wetness),
            ("wind_intensity", wind_intensity),
            ("fog_density", fog_density),
            ("fog_distance", fog_distance),
            ("sun_altitude_angle", sun_altitude_angle),
            ("sun_azimuth_angle", sun_azimuth_angle),
        ):
            if value is not None:
                settings[name] = value
        self._settings = settings

    @property
    def settings(self) -> dict[str, float]:
        """The values this action will apply, by attribute name."""
        return dict(self._settings)

    def _names_grip(self) -> bool:
        """Whether the action names a tire friction or its quantile, or sets
        the rain or the road's water."""
        return (
            self._tire_friction is not None
            or self._tire_friction_quantile is not None
            or "precipitation" in self._settings
            or "wetness" in self._settings
            or "precipitation_deposits" in self._settings
        )

    def _applied(
        self, world_id: int, weather: "carla.WeatherParameters"
    ) -> dict[str, float]:
        """The CARLA fields the action applies in the world *world_id*, its
        weather *weather* before it: its settings, and the road's water the
        rules give the rain it sets where it sets none
        (:func:`~autoware_carla_scenario.weather_rules.road_water`).  Worked
        out when it runs, under the rules the run follows then, at the
        conditions the run is set to -- this action's, else the ones an
        earlier action (the config's ``environment``) recorded, and the time
        of day the sun renders once the action has set it (the grip reads
        the config's ``time_of_day`` as the sun it gives,
        :func:`_weather_labels`) -- as the config's are worked out at its
        own."""
        applied = dict(self._settings)
        if "precipitation" not in applied:
            return applied
        conditions: dict[str, float] = {}
        for key, store, own in (
            ("rainfall_rate_mm_h", _RAINFALL, self._rainfall_rate_mm_h),
            ("fog_visibility_range_m", _FOG_VISIBILITY, self._fog_visibility_range_m),
            ("wind_speed_kmh", _WIND_SPEED, self._wind_speed_kmh),
        ):
            if own is not None:
                conditions[key] = own
            elif world_id in store:
                conditions[key] = store[world_id]
        labels: dict[str, str] = {}
        sky = self._cloud_cover
        if sky is not None:
            labels["cloud_cover"] = sky
        elif world_id in _CLOUD_COVER:
            labels["cloud_cover"] = _CLOUD_COVER[world_id]
        altitude = float(weather.sun_altitude_angle)
        if "sun_altitude_angle" in applied:
            altitude = applied["sun_altitude_angle"]
        azimuth = float(weather.sun_azimuth_angle)
        if "sun_azimuth_angle" in applied:
            azimuth = applied["sun_azimuth_angle"]
        labels["time_of_day"] = time_of_day_level(altitude, azimuth)
        for name, value in road_water(self._settings, conditions, labels).items():
            applied[name] = value
        return applied

    def _unnamed(self) -> tuple[str, ...]:
        """The conditions (by ``environment`` key) whose CARLA field the
        action sets and whose value it does not name (:data:`_RENDERED_BY`):
        the ones it renders anew, which the ODD no longer measures (#3662)."""
        own = {
            "rainfall_rate_mm_h": self._rainfall_rate_mm_h,
            "fog_visibility_range_m": self._fog_visibility_range_m,
            "wind_speed_kmh": self._wind_speed_kmh,
        }
        return tuple(
            key
            for key, field, _ in _RENDERED_BY
            if field in self._settings and own[key] is None
        )

    def _visibility(
        self, world_id: int, weather: "carla.WeatherParameters", visibility_m: float
    ) -> float:
        """How far drivers see once the action has run in the world
        *world_id*, its weather *weather* as the action leaves it: the
        action's *visibility_m*, or, during a run (an earlier action recorded
        a condition or a visibility) where the action names causes of its
        own, the visibility the merged causes leave
        (:func:`~autoware_carla_scenario.weather_rules.merged_visibility`):
        this action's, and the ones the run recorded and it does not restate
        -- the rainfall rate, the visibility through the fog, the wind speed,
        the cloud cover -- and the time of day the sun renders, as
        :meth:`_applied` merges them for the road's water (#2458).  An
        action that names only the time of day (nightfall) merges too: the
        run's fog and rain still limit the sight (#3195)."""
        if not self.sets_conditions and self._time_of_day is None:
            return visibility_m
        if (
            world_id not in _RAINFALL
            and world_id not in _FOG_VISIBILITY
            and world_id not in _WIND_SPEED
            and world_id not in _CLOUD_COVER
            and world_visibility(world_id) is None
        ):
            return visibility_m
        conditions: dict[str, float] = {}
        run_conditions: dict[str, float] = {}
        for key, store, own in (
            ("rainfall_rate_mm_h", _RAINFALL, self._rainfall_rate_mm_h),
            ("fog_visibility_range_m", _FOG_VISIBILITY, self._fog_visibility_range_m),
            ("wind_speed_kmh", _WIND_SPEED, self._wind_speed_kmh),
        ):
            if own is not None:
                conditions[key] = own
            if world_id in store:
                run_conditions[key] = store[world_id]
        labels: dict[str, str] = {}
        sky = self._cloud_cover
        if sky is not None:
            labels["cloud_cover"] = sky
        if self._time_of_day is not None:
            labels["time_of_day"] = self._time_of_day
        run_labels: dict[str, str] = {
            "time_of_day": time_of_day_level(
                float(weather.sun_altitude_angle), float(weather.sun_azimuth_angle)
            )
        }
        if world_id in _CLOUD_COVER:
            run_labels["cloud_cover"] = _CLOUD_COVER[world_id]
        return merged_visibility(
            visibility_m, self._settings, conditions, labels, run_conditions, run_labels
        )

    def _relights(self, world_id: int) -> bool:
        """Whether the action carries the run's visibility in the world
        *world_id* into the light of the sun it moves (:meth:`_relit`): it
        moves the sun and names no *visibility_m*, and the run recorded a
        visibility and a cause it may follow: a condition, or the time of day
        an earlier action named (#4308)."""
        return (
            self._visibility_m is None
            and (
                "sun_altitude_angle" in self._settings
                or "sun_azimuth_angle" in self._settings
            )
            and world_visibility(world_id) is not None
            and (
                world_id in _RAINFALL
                or world_id in _FOG_VISIBILITY
                or world_id in _WIND_SPEED
                or world_id in _CLOUD_COVER
                or world_id in _TIME_OF_DAY
            )
        )

    def _relit(
        self, world_id: int, light: str, weather: "carla.WeatherParameters"
    ) -> Optional[float]:
        """How far drivers see once an action that moves the sun and names
        no *visibility_m* has run in the world *world_id*, the sun rendering
        the time of day *light* before it and *weather* as it leaves it: the
        run's visibility seen through the causes the run recorded in the new
        sun's light, at the quantile it was in the old one
        (:func:`~autoware_carla_scenario.weather_rules.relit_visibility`), as
        a mid-run ``time_of_day`` is (#3195).  ``None`` -- the visibility
        left as it is -- where it is unchanged: a sun moved within the same
        light (#4114).  Called only where :meth:`_relights` holds."""
        seen = world_visibility(world_id)
        if seen is None:
            return None
        run_conditions: dict[str, float] = {}
        for key, store in (
            ("rainfall_rate_mm_h", _RAINFALL),
            ("fog_visibility_range_m", _FOG_VISIBILITY),
            ("wind_speed_kmh", _WIND_SPEED),
        ):
            if world_id in store:
                run_conditions[key] = store[world_id]
        run_labels: dict[str, str] = {}
        if world_id in _CLOUD_COVER:
            run_labels["cloud_cover"] = _CLOUD_COVER[world_id]
        if world_id in _TIME_OF_DAY:
            run_labels["time_of_day"] = _TIME_OF_DAY[world_id]
        relit = relit_visibility(
            seen,
            run_conditions,
            run_labels,
            light,
            time_of_day_level(
                float(weather.sun_altitude_angle), float(weather.sun_azimuth_angle)
            ),
        )
        return None if relit == seen else relit

    @property
    def sets_tire_friction(self) -> bool:
        """Whether the action sets the vehicles' grip: it names a tire
        friction or sets the rain or the road's water, or the run follows
        rules other than the default ones
        (:func:`~autoware_carla_scenario.weather_rules.custom_rules_in_use`),
        whose grip may differ from CARLA's whatever the action sets."""
        return self._names_grip() or custom_rules_in_use()

    @property
    def sets_visibility(self) -> bool:
        """Whether the action sets how far drivers see: it names a visibility."""
        return self._visibility_m is not None

    @property
    def sets_lights(self) -> bool:
        """Whether the action switches the street or the building lights."""
        return (
            self._street_lights != "unchanged" or self._building_lights != "unchanged"
        )

    @property
    def sets_conditions(self) -> bool:
        """Whether the action names a condition the run is set to."""
        return (
            self._rainfall_rate_mm_h is not None
            or self._fog_visibility_range_m is not None
            or self._wind_speed_kmh is not None
            or self._cloud_cover is not None
        )

    def execute(self, world: "carla.World") -> None:
        """Apply the settings on top of the world's current weather."""
        if (
            len(self._settings) == 0
            and not self.sets_tire_friction
            and not self.sets_visibility
            and not self.sets_conditions
            and not self.sets_lights
        ):
            logger.warning(
                "EnvironmentAction '%s' sets nothing; the weather is unchanged",
                self.label,
            )
            return

        # Under the rules the run follows now: a condition below their
        # lowest point is read as that point (#4115).
        own: dict[str, float] = {}
        for key, value in (
            ("rainfall_rate_mm_h", self._rainfall_rate_mm_h),
            ("fog_visibility_range_m", self._fog_visibility_range_m),
            ("wind_speed_kmh", self._wind_speed_kmh),
        ):
            if value is not None:
                own[key] = value
        if len(own) > 0:
            warn_below_rules(own, f"EnvironmentAction '{self.label}'")
        # Before the weather: the day/night cycle would switch the lights
        # with the sun this action sets.
        _apply_light_switches(world, self._street_lights, self._building_lights)
        weather = world.get_weather()
        # The light the run's visibility was seen in, before the sun moves.
        light: Optional[str] = None
        if self._relights(world.id):
            light = time_of_day_level(
                float(weather.sun_altitude_angle), float(weather.sun_azimuth_angle)
            )
        applied = self._applied(world.id, weather)
        if len(applied) > 0:
            for name, value in applied.items():
                _set_weather_field(weather, name, value)
            world.set_weather(weather)
            logger.info(
                "EnvironmentAction '%s' applied %s",
                self.label,
                ", ".join(f"{name}={value:g}" for name, value in applied.items()),
            )
        # The cycle no longer switches the lights the action leaves unchanged.
        _light_with_the_sun(
            world,
            self._street_lights,
            self._building_lights,
            weather,
        )
        # Before this action's conditions are recorded: merged with the
        # run's, as it leaves the sun.  An action that moves the sun and
        # names no visibility carries the run's into the new light (#4114).
        seen: Optional[float] = None
        given = self._visibility_m
        if given is not None:
            seen = self._visibility(world.id, weather, given)
        elif light is not None:
            seen = self._relit(world.id, light, weather)
        # A CARLA field set without its condition renders weather the
        # recorded condition no longer names: the ODD stops measuring it
        # rather than count a stale bucket (#3662).  It stays recorded, a
        # cause the visibility, the road's water and the grip still read.
        unnamed = self._unnamed()
        for key, field, store in _RENDERED_BY:
            if key in unnamed and _measured(store, key, world.id):
                logger.warning(
                    "EnvironmentAction '%s' sets %s without %s: the ODD no "
                    "longer measures the run's %s of %g (the drivers' "
                    "visibility still follows it)",
                    self.label,
                    field,
                    key,
                    key,
                    store[world.id],
                )
                _set_measured(world.id, key, False)
        rainfall = self._rainfall_rate_mm_h
        if rainfall is not None:
            _record_condition(_RAINFALL, world.id, rainfall)
        fog = self._fog_visibility_range_m
        if fog is not None:
            _record_condition(_FOG_VISIBILITY, world.id, fog)
        wind = self._wind_speed_kmh
        if wind is not None:
            _record_condition(_WIND_SPEED, world.id, wind)
        # A condition named is measured again.
        for key, named_value in (
            ("rainfall_rate_mm_h", rainfall),
            ("fog_visibility_range_m", fog),
            ("wind_speed_kmh", wind),
        ):
            if named_value is not None:
                _set_measured(world.id, key, True)
        sky = self._cloud_cover
        if sky is not None:
            _record_label(_CLOUD_COVER, world.id, sky)
        # The time of day named, else the light a moved sun renders now: the
        # run's visibility follows the light it came from (#4308).
        named = self._time_of_day
        if named is not None:
            _record_label(_TIME_OF_DAY, world.id, named)
        elif world.id in _TIME_OF_DAY and (
            "sun_altitude_angle" in applied or "sun_azimuth_angle" in applied
        ):
            _record_label(
                _TIME_OF_DAY,
                world.id,
                time_of_day_level(
                    float(weather.sun_altitude_angle),
                    float(weather.sun_azimuth_angle),
                ),
            )
        # Before the grip, which may read it.
        if seen is not None:
            set_world_visibility(world.id, seen)
            logger.info("Drivers see %.0f m", seen)
        if self.sets_tire_friction:
            world_id = world.id
            quantile = self._tire_friction_quantile
            if quantile is None and world_id in _TIRE_WEATHER:
                # The quantile the run's grip is at holds: a later action
                # reads the grip off its weather at it (a case draws one).
                quantile = _TIRE_WEATHER[world_id][2]
            if self._tire_friction is not None:
                apply_tire_friction(world, self._tire_friction)
            elif (
                quantile is None
                and world_id in _TIRE_FACTORS
                and not self._names_grip()
            ):
                # A grip named outright holds against an action that sets
                # the grip only because the run's rules are its own.
                pass
            else:
                apply_weather_grip(
                    world,
                    _weather_inputs(world_id, weather),
                    0.5 if quantile is None else quantile,
                    _weather_labels(world_id, weather),
                )
