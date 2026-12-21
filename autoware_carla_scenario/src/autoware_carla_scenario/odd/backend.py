"""This framework as an openodd backend: what measures an ODD in CARLA.

`openodd <https://github.com/hakuturu583/openodd_py>`_ reads, judges,
versions and samples ODDs; what it leaves to an application is how the
attributes are measured and set. Here:

* **probes** -- the built-in probes a binding file names (``probe:
  speed_limit_kph``), each reading the CARLA world (:mod:`.probes`);
* **readers** -- ``measure: <key>``: the running scenario's measure *key*
  (:func:`~.scenario_measure.scenario_measure`);
* **knobs** -- how a run sets an attribute: the conditions (the rainfall
  rate, the visibility through the fog, the time of day), CARLA's weather
  and how far drivers see, through the ``environment`` config, and the mean and spread
  of each traffic parameter, through the ``traffic`` config
  (:mod:`.traffic_probes`), for the built-in probes that read them
  (:data:`DEFAULT_KNOBS`), and a scenario's ``controls`` for the measures its
  parameters set;
* **where the ego is** -- in the world (the metres a tick stands for in
  coverage) and on Earth (the positions of an exported COD);
* **rules** -- what the conditions do: CARLA's weather, the grip and the
  visibility, a Bayesian network openodd reads
  (:mod:`autoware_carla_scenario.weather_rules`).

:class:`CarlaBackend` derives openodd's :class:`~openodd.Backend` for these;
everything else -- the model, the reader, coverage, the sampler -- is
openodd's.  Importing :mod:`autoware_carla_scenario.odd` makes this openodd's default
backend, so ``openodd.load_odd_binding`` and this package's own read the same.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from openodd import Backend, OddKnob, Rules, set_default_backend
from openodd.model import _missing

from .. import weather_rules
from . import probes
from .scenario_measure import ScenarioMeasure, scenario_measure
from .traffic_probes import TRAFFIC_KNOBS, TRAFFIC_PROBES
from .unit_names import normalize_unit

__all__ = [
    "BUILT_IN_PROBES",
    "CACHE_ENV",
    "CARLA_BACKEND",
    "DEFAULT_KNOBS",
    "UNSUPPORTED_CONCEPTS",
    "CarlaBackend",
    "sync_cache_env",
    "weather_effects",
]

#: Built-in probe name -> the unit it returns.
_PROBE_UNITS: dict[str, str] = {
    "ego_speed_kph": "km/h",
    "speed_limit_kph": "km/h",
    "lanelet_speed_limit_kph": "km/h",
    "visibility": "m",
    "rainfall_rate_mm_h": "mm/h",
    "fog_visibility_range_m": "m",
    "wind_speed_kmh": "km/h",
    **{
        name: ""
        for name in (
            "in_junction",
            "junction_type",
            "lane_count",
            "lanelet_location",
            "lanelet_subtype",
            "road_type",
            "drivable_area_type",
            "time_of_day",
            "cloud_cover",
            "road_surface_condition",
            "nearby_vehicle_count",
            "illumination",
            "rain",
            "fog",
            "tire_friction",
            "road_wetness",
            "wind",
            "cloudiness",
            "traffic_density",
            "pedestrian_nearby",
        )
    },
}


class _BuiltInProbes(Mapping[str, tuple[Callable[[Any], Any], str]]):
    """Built-in probe name -> (probe, unit), the probe looked up in
    :mod:`.probes` when asked for, so a probe replaced there (a test's
    monkeypatch, a plugin) is the one an ODD read afterwards uses."""

    def __getitem__(self, name: str) -> tuple[Callable[[Any], Any], str]:
        if name in TRAFFIC_PROBES:
            return TRAFFIC_PROBES[name]
        if name not in _PROBE_UNITS:
            raise KeyError(name)
        return getattr(probes, name), _PROBE_UNITS[name]

    def __iter__(self) -> Iterator[str]:
        yield from _PROBE_UNITS
        yield from TRAFFIC_PROBES

    def __len__(self) -> int:
        return len(_PROBE_UNITS) + len(TRAFFIC_PROBES)


#: Built-in probe name -> (probe, the unit it returns).
BUILT_IN_PROBES: Mapping[str, tuple[Callable[[Any], Any], str]] = _BuiltInProbes()

#: The value a weather intensity knob draws for each of
#: :func:`~.probes.intensity_level`'s levels, so a drawn value reads back as
#: its bucket.
_INTENSITY_VALUES: dict[str, Any] = {
    "none": 0,
    "light": [1, 30],
    "moderate": [30, 70],
    "heavy": [70, 100],
}

#: Knobs for the built-in probes a run can set, through the ``environment``
#: config (:class:`~autoware_carla_scenario.EnvironmentAction`).
#:
#: * The conditions -- :func:`~.probes.rainfall_rate_mm_h`,
#:   :func:`~.probes.fog_visibility_range_m`, :func:`~.probes.time_of_day`:
#:   the default ODD's -- are written as they are drawn
#:   (``environment.rainfall_rate_mm_h``, ...); CARLA's weather and how far
#:   drivers see follow from them by the weather rules, which the sampler
#:   draws with each case (:func:`weather_effects`) and the runner works out
#:   for anything the case leaves
#:   (:func:`~autoware_carla_scenario.weather_rules.resolve_environment`).
#: * CARLA's own intensities -- :func:`~.probes.rain`, :func:`~.probes.fog`,
#:   :func:`~.probes.road_wetness`, ... -- are written to CARLA's fields, by
#:   level (:func:`~.probes.intensity_level`, read backwards); what follows
#:   from them in the rules (the cloudiness and standing water that come
#:   with the precipitation, the grip that follows the water) is worked out
#:   the same way.  The rain and fog knobs set the LiDARs' noise too
#:   (:mod:`autoware_carla_scenario.sensor.lidar_weather`).
#: * The visibility knob names how far drivers see outright, in metres,
#:   whatever the weather; the tire-friction knob names the grip outright,
#:   whatever the water: the vehicles' wheel friction, which CARLA's physics
#:   alone reads.
_KNOBS_BY_NAME: dict[str, OddKnob] = {
    # The conditions, as the taxonomy names them (the default ODD's).
    "rainfall_rate_mm_h": OddKnob("environment.rainfall_rate_mm_h", range=(0.0, 30.0)),
    "fog_visibility_range_m": OddKnob(
        "environment.fog_visibility_range_m", range=(15.0, 5000.0)
    ),
    "time_of_day": OddKnob(
        "environment.time_of_day",
        values={label: label for label in probes.TIMES_OF_DAY},
    ),
    "wind_speed_kmh": OddKnob("environment.wind_speed_kmh", range=(0.0, 100.0)),
    "cloud_cover": OddKnob(
        "environment.cloud_cover",
        values={label: label for label in probes.CLOUD_COVERS},
    ),
    # CARLA's own fields.
    "rain": OddKnob(
        "environment.precipitation",
        values=_INTENSITY_VALUES,
    ),
    "fog": OddKnob(
        "environment.fog_density",
        values=_INTENSITY_VALUES,
    ),
    "illumination": OddKnob(
        "environment.sun_altitude_angle",
        values={
            "day": [15, 90],
            "low_sun": [0, 15],
            "twilight": [-6, 0],
            "night": [-90, -6],
        },
    ),
    "visibility": OddKnob(
        "environment.visibility_m",
        range=(15.0, 400.0),
    ),
    # The wetness, which the grip follows (with the standing water, the
    # wetter of the two).
    "road_wetness": OddKnob(
        "environment.wetness",
        values=_INTENSITY_VALUES,
    ),
    "tire_friction": OddKnob(
        "environment.tire_friction",
        range=(0.3, 1.1),
    ),
    "wind": OddKnob(
        "environment.wind_intensity",
        values=_INTENSITY_VALUES,
    ),
    "cloudiness": OddKnob(
        "environment.cloudiness",
        values=_INTENSITY_VALUES,
    ),
    # The mean and spread of every traffic parameter (.traffic_probes).
    **{
        name: TRAFFIC_KNOBS[probe]
        for name, (probe, _unit) in TRAFFIC_PROBES.items()
        if probe in TRAFFIC_KNOBS
    },
}

#: Each built-in probe as this module was imported with it -> its name: the
#: name of a probe an ODD bound before a probe was replaced.
_ORIGINAL_NAMES: dict[Any, str] = {
    probe: name for name, (probe, _unit) in _BuiltInProbes().items()
}


def _probe_name(probe: Any) -> Optional[str]:
    """The built-in probe name *probe* is: a name itself, the probe the
    built-in lookup (:data:`BUILT_IN_PROBES`) gives for a name now -- one
    replaced in :mod:`.probes` included -- or the one it gave when this
    module was imported; ``None`` for any other probe."""
    if isinstance(probe, str):
        return probe if probe in _ORIGINAL_NAMES.values() else None
    for name in BUILT_IN_PROBES:
        if BUILT_IN_PROBES[name][0] is probe:
            return name
    try:
        return _ORIGINAL_NAMES.get(probe)
    except TypeError:  # an unhashable probe is none of them
        return None


class _ByProbeName(Mapping[Any, Any]):
    """A table keyed by built-in probe name, looked up by name or by probe
    (:func:`_probe_name`): a probe replaced in :mod:`.probes` (a test's
    monkeypatch, a plugin), which the built-in lookup returns, keeps its
    entry, as keying by the original function object did not (#2226).

    It iterates the probes the built-in lookup gives now, as the table keyed
    by probe it replaces did, not their names: a copy (``dict(...)``,
    ``{**DEFAULT_KNOBS, probe: knob}``) is keyed by probe, so openodd's
    :meth:`Backend.knob`, which looks a knob up by ``attribute.probe``, still
    finds the built-in ones in it."""

    def __init__(self, by_name: Mapping[str, Any]) -> None:
        self._by_name = by_name

    def __getitem__(self, key: Any) -> Any:
        name = _probe_name(key)
        if name is None or name not in self._by_name:
            raise KeyError(key)
        return self._by_name[name]

    def __iter__(self) -> Iterator[Any]:
        for name in self._by_name:
            yield BUILT_IN_PROBES[name][0]

    def __len__(self) -> int:
        return len(self._by_name)


#: The knobs of :data:`_KNOBS_BY_NAME`, looked up by probe or probe name.
DEFAULT_KNOBS: Mapping[Any, OddKnob] = _ByProbeName(_KNOBS_BY_NAME)


#: Rule input (a cause) -> the knob (of :data:`DEFAULT_KNOBS`) that writes it.
_RULE_INPUT_KNOBS: dict[str, str] = {
    cause: f"environment.{setting}"
    for setting, cause in weather_rules.CAUSE_SETTINGS.items()
}

#: CARLA's weather fields given as a share, 0-100: what an effect writing
#: one is held to.
_PERCENT_FIELDS: frozenset[str] = frozenset(
    {
        "precipitation",
        "cloudiness",
        "precipitation_deposits",
        "wetness",
        "wind_intensity",
        "fog_density",
    }
)

_EC = "environment_conditions.environment_conditions"

#: What CARLA cannot bring about or measure: an ODD that measures one, or a
#: module that restricts one (or a concept defined by one, the snow
#: intensity), is refused (openodd's ``Backend.unsupported``).
UNSUPPORTED_CONCEPTS: dict[str, str] = {
    f"{_EC}.weather.snow.snowfall_rate": "CARLA renders no snow",
    f"{_EC}.temperature": "CARLA has no temperature",
}


#: The built-in probes that read a drawn attribute back from CARLA's weather
#: fields -> those fields.  The conditions read the setting the run recorded
#: (the rainfall rate, the cloud cover, ...), not CARLA's fields -- but for the
#: time of day, which the sun renders.
_READ_BACK_FIELDS: Mapping[Any, tuple[str, ...]] = _ByProbeName(
    {
        "time_of_day": ("sun_altitude_angle", "sun_azimuth_angle"),
        "illumination": ("sun_altitude_angle",),
        "rain": ("precipitation",),
        "fog": ("fog_density",),
        "road_wetness": ("wetness",),
        "wind": ("wind_intensity",),
        "cloudiness": ("cloudiness",),
        "road_surface_condition": ("wetness", "precipitation_deposits"),
    }
)


def _attribute_knobs(
    odd: Any,
    knobs: Optional[Mapping[str, OddKnob]],
    controls: Optional[Mapping[str, OddKnob]],
    backend: Optional[Backend],
) -> list[tuple[Any, OddKnob]]:
    """Each attribute of *odd* a case sets, with its knob: one of *knobs* (a
    sweep's, by attribute name), else the backend's for it, which *controls*
    (the scenario's) may give -- as the sampler picks them."""
    backend = backend if backend is not None else CARLA_BACKEND
    given = knobs or {}
    out: list[tuple[Any, OddKnob]] = []
    for attribute in odd.attributes:
        knob = given.get(attribute.name) or backend.knob(attribute, controls or {})
        if knob is not None:
            out.append((attribute, knob))
    return out


def _refuse_unreadable(odd: Any, chosen: Sequence[tuple[Any, OddKnob]]) -> None:
    """Refuse *odd* when a field one of its knobs writes is the one another
    of its drawn attributes is read back from (:data:`_READ_BACK_FIELDS`),
    whose own knob writes something else: that attribute's bucket would not
    read back from the run.  Whatever the attributes are called -- the
    taxonomy's concepts or a binding file's own names -- and whether or not
    the rules draw any effect for the ODD (#2826)."""
    writers = {knob.key: attribute.name for attribute, knob in chosen}
    for attribute, knob in chosen:
        try:
            fields = _READ_BACK_FIELDS.get(attribute.probe, ())
        except TypeError:  # an unhashable probe reads no field back
            fields = ()
        for setting in fields:
            key = f"environment.{setting}"
            if key in writers and knob.key != key:
                raise ValueError(
                    f"ODD {odd.name}: {writers[key]} sets {key} with its knob, "
                    f"which {attribute.name} is read back from (CARLA's "
                    f"{', '.join(fields)}): a run cannot keep the buckets drawn "
                    "for both; the ODD may name one of them, not both"
                )


def weather_effects(
    odd: Any,
    rules: Optional[Rules] = None,
    *,
    knobs: Optional[Mapping[str, OddKnob]] = None,
    controls: Optional[Mapping[str, OddKnob]] = None,
    backend: Optional[Backend] = None,
) -> list[OddKnob]:
    """The CARLA weather fields a case drawn from *odd* sets through the
    weather *rules* (the backend's): an effect (``OddKnob(quantity=...)``) for
    each field that follows from a condition *odd* draws -- an attribute that
    is a cause's concept, whose knob writes that cause's setting (the
    backend's ``rule_input_knobs``: ``environment.rainfall_rate_mm_h``, ...)
    -- so the sampler draws it with the case, at a quantile of its own the
    flaky search can move.  A field nothing *odd* draws leads to is left to
    the world: a condition *odd* only measures (a probe or a measure with no
    knob) sets nothing, so the scenario config's weather stands -- nor is a
    field drawn that reads such a condition, or one *odd* has no attribute
    of, beside a drawn one (CARLA's cloudiness, from the sky and the rain):
    the runner works it out from the config's value (#2826).

    A field one of *odd*'s own attributes sets with its knob (*knobs*, a
    sweep's, else *backend*'s for it, which *controls*, the scenario's, may
    give) is the knob's: no effect writes it, so the bucket drawn for that
    attribute reads back from the run (#2072).  Nor does an effect write a
    field that follows from such a field in the rules (the standing water the
    rain brings): the sampler would draw it from a value the run never
    has.  The runner works those out from the value the knob wrote
    (:func:`~autoware_carla_scenario.weather_rules.resolve_environment`).

    Raises:
        ValueError: When a field a knob of *odd* writes is one another of
            its drawn attributes is read back from (``illumination`` sets the
            sun's altitude, which ``time_of_day`` is read from): the run
            cannot keep the buckets drawn for both.  Checked whatever the
            rules draw.
    """
    backend = backend if backend is not None else CARLA_BACKEND
    chosen = _attribute_knobs(odd, knobs, controls, backend)
    _refuse_unreadable(odd, chosen)
    rules = rules if rules is not None else backend.active_rules
    if rules is None:
        return []
    taken = {knob.key for _attribute, knob in chosen}
    # A cause the sampler reads from the attribute of its concept (openodd's
    # sampler does), which the run writes with that attribute's knob.
    drawn = {(attribute.name, knob.key) for attribute, knob in chosen}
    # The backend's knob for each input, the built-in one for any it leaves.
    input_knobs = {
        **_RULE_INPUT_KNOBS,
        **dict(getattr(backend, "rule_input_knobs", None) or {}),
    }
    causes = {
        name
        for name, (concept, _unit) in rules.input_concepts.items()
        if (concept, input_knobs.get(name)) in drawn
    }
    if not causes:
        return []
    # The inputs the ODD does not draw -- whether it only measures their
    # concept or has no attribute of it at all: the sampler would read them at
    # their default, not at what the run has (the config's), so nothing that
    # reads them is drawn (#2826).
    undrawn = {name for name in rules.input_concepts if name not in causes}
    led: set[str] = set()
    unread: set[str] = set()
    for quantity in rules.order:
        reads = set(rules.inputs(quantity))
        if reads & (causes | led):
            led.add(quantity)
        if reads & (undrawn | unread):
            unread.add(quantity)
    led -= unread
    effects: list[OddKnob] = []
    for setting, quantity in weather_rules.CARLA_QUANTITIES.items():
        if quantity in led and quantity in rules.quantities:
            limits = (0.0, 100.0) if setting in _PERCENT_FIELDS else None
            effects.append(
                OddKnob(f"environment.{setting}", quantity=quantity, limits=limits)
            )
    # The quantities a knob writes -- an effect's or not (the rain's knob
    # writes CARLA's precipitation, which the cloudiness reads: #2895) -- and
    # every one that follows from them.
    dropped = {
        quantity
        for setting, quantity in weather_rules.CARLA_QUANTITIES.items()
        if f"environment.{setting}" in taken
    }
    if not dropped:
        return effects
    for quantity in rules.order:
        if set(rules.inputs(quantity)) & dropped:
            dropped.add(quantity)
    return [e for e in effects if str(e.quantity) not in dropped]


def _binding_unit_problems(
    odd: Any, built_in: Mapping[str, tuple[Callable[[Any], Any], str]]
) -> list[str]:
    """What is wrong with the units *odd* gives the built-in probes
    (*built_in*: name -> (probe, unit)): one line for each attribute bound to
    one (``probe: wind_speed_kmh``, or as ``package.module:function``, whose
    function the knob lookup finds by :func:`_probe_name`: #3424) with a
    ``unit`` the probe does not return (``unit: mph``).  The attribute would
    be read in that unit -- its conditions converted to it -- while the probe
    returns its own, and its knob writes a setting in its own (#2826).

    An ODD written in Python is checked alike: an ``OddAttribute`` whose
    probe is a built-in one (``OddAttribute(name, probes.wind_speed_kmh,
    unit="m/s")``) has that probe's knob too, so a ``unit`` the probe does
    not return is refused as a binding's is (#3874)."""
    problems: list[str] = []
    for attribute in odd.attributes:
        source = getattr(attribute, "source", None)
        if not (isinstance(source, tuple) and len(source) == 2):
            continue
        kind, name = source
        if kind not in ("probe", "code"):
            continue
        given_by = "binding's" if kind == "probe" else "attribute's"
        if kind == "code" or name not in built_in:
            # A built-in function named by its import path, or passed to
            # ``OddAttribute`` in Python (whose source names the attribute,
            # not the probe): openodd takes its unit from the function, which
            # has none, so an attribute that leaves ``unit`` out reads in the
            # probe's own.
            if not getattr(attribute, "unit", None):
                continue
            name = _probe_name(getattr(attribute, "probe", None))
            if name is None or name not in built_in:
                continue
        unit = normalize_unit(str(built_in[name][1] or ""))
        given = normalize_unit(str(getattr(attribute, "unit", "") or ""))
        if not unit and given.lower() == "count":  # a count is no unit
            continue
        if given.lower() != unit.lower():
            problems.append(
                f"{attribute.name}: the built-in probe {name} returns "
                f"{unit or 'no unit'}, not the {given_by} unit {given}; "
                + (
                    "leave unit out"
                    if not unit
                    else f"give unit {unit} or leave it out (conditions may "
                    "still be written in any unit of the same kind)"
                    if kind == "probe"
                    else f"give unit {unit} or leave it out, and write the "
                    f"conditions in {unit}"
                )
            )
    return problems


def _measure(key: str) -> tuple[ScenarioMeasure, str]:
    probe = scenario_measure(key)
    return probe, probe.unit


def _knob_for(attribute: Any, controls: Mapping[str, OddKnob]) -> Optional[OddKnob]:
    """A scenario measure is set by the scenario's control of that measure --
    but for one that writes a node of the rules (``quantity``), which is the
    scenario's effect, drawn with every case whatever the ODD names."""
    probe = getattr(attribute, "probe", None)
    if isinstance(probe, ScenarioMeasure):
        control = controls.get(probe.key)
        if control is not None and control.quantity is None:
            return control
    return None


def _effect_control(
    attribute: Any, controls: Mapping[str, OddKnob]
) -> Optional[OddKnob]:
    """The scenario's control that writes a node of the rules (``quantity``)
    and measures *attribute*: the scenario's effect, which no attribute's
    knob is (``None`` when *attribute* reads no such control)."""
    keys: list[str] = []
    probe = getattr(attribute, "probe", None)
    if isinstance(probe, ScenarioMeasure):
        keys.append(probe.key)
    source = getattr(attribute, "source", None)
    if isinstance(source, tuple) and len(source) == 2 and source[0] == "measure":
        keys.append(str(source[1]))
    for key in keys:
        control = controls.get(key)
        if control is not None and control.quantity is not None:
            return control
    return None


@dataclass
class CarlaBackend(Backend):
    """openodd's backend for a CARLA run (see the module docstring)."""

    name: str = "CARLA"
    probes: Mapping[str, tuple[Callable[[Any], Any], str]] = field(
        default_factory=lambda: BUILT_IN_PROBES
    )
    readers: Mapping[str, Callable[[str], tuple[Any, str]]] = field(
        default_factory=lambda: {"measure": _measure}
    )
    # By probe name, so a built-in probe replaced in .probes keeps its knob.
    knobs: Mapping[Any, OddKnob] = field(default_factory=lambda: DEFAULT_KNOBS)
    knob_for: Optional[Callable[[Any, Mapping[str, OddKnob]], Optional[OddKnob]]] = (
        _knob_for
    )
    # What the conditions do: CARLA's weather, the grip and the visibility
    # (:mod:`..weather_rules`).
    rules: Optional[Rules] = field(default_factory=weather_rules.default_rules)
    rule_inputs: Sequence[str] = weather_rules.WEATHER_INPUTS
    # The knob whose written value each input is, so a tool can follow an
    # ODD attribute through its knob to the rules (Backend.manifest).
    rule_input_knobs: Mapping[str, str] = field(
        default_factory=lambda: dict(_RULE_INPUT_KNOBS)
    )
    # What CARLA cannot bring about (snow, the temperature).
    unsupported: Mapping[str, str] = field(
        default_factory=lambda: dict(UNSUPPORTED_CONCEPTS)
    )

    def knob(
        self, attribute: Any, controls: Mapping[str, OddKnob]
    ) -> Optional[OddKnob]:
        """How a run sets *attribute*, as openodd's ``Backend.knob`` -- but
        none for an attribute that measures a scenario measure whose control
        writes a node of the rules (``quantity``): that control is the
        scenario's effect, drawn with every case at the values drawn for the
        ODD's conditions, and the attribute measures what it drew (#2072).
        openodd's own lookup would fall back to the control by the measure's
        key and make it the attribute's knob, which no rule input stands
        for."""
        if _effect_control(attribute, controls) is not None:
            return None
        return super().knob(attribute, controls)

    def check_supported(self, odd: Any) -> None:
        """Refuse *odd* as openodd's ``Backend.check_supported`` does, and as
        :meth:`check_units` does."""
        super().check_supported(odd)
        self.check_units(odd)

    def check_units(self, odd: Any) -> None:
        """Refuse *odd* when its binding (or its Python ``OddAttribute``)
        gives a built-in probe a ``unit`` other than the one the probe
        returns (:func:`_binding_unit_problems`).  Only that: an ODD with
        concepts the sampler cannot set still judges a run, so
        :func:`~.registry.resolve_odd` checks this alone (#3874)."""
        problems = _binding_unit_problems(odd, self.probes)
        if problems:
            raise ValueError(f"ODD {odd.name}: " + "; ".join(problems))

    def position(self, context: Any) -> Optional[tuple[float, float, float]]:
        """The ego's location in the CARLA world, in metres."""
        return probes.ego_position(context)

    def geolocation(self, context: Any) -> Optional[tuple[float, float]]:
        """The ego's latitude and longitude, from the map's geoReference."""
        return probes.ego_geolocation(context)


#: The CARLA backend.
CARLA_BACKEND = CarlaBackend()

#: Where this framework's git sources were cached before openodd: honoured
#: when set (as ``$OPENODD_CACHE``).
CACHE_ENV = "AUTOWARE_CARLA_SCENARIO_ODD_CACHE"


def sync_cache_env() -> None:
    """Point openodd's cache at ours when ours is the one set."""
    ours = os.environ.get(CACHE_ENV)
    if ours:
        os.environ["OPENODD_CACHE"] = ours


def _missing_on_lanelet(lanelet: Any, lanelet_map: Any, routing_graph: Any) -> None:
    """On a planned route too (:mod:`.route`), a concept nothing measures is missing."""
    return None


# A function attribute openodd reads: set by name.
setattr(_missing, "on_lanelet", _missing_on_lanelet)  # noqa: B010

set_default_backend(CARLA_BACKEND)
