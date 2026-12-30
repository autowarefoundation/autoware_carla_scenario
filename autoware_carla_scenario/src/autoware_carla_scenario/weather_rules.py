"""The rules the weather's effects follow: CARLA's weather, the road's grip and how far drivers see.

A run is given conditions -- the rainfall rate, the visibility through the
fog, the time of day: the causes, concepts of the taxonomy an ODD is written
in.  What they do follows from them, as a distribution a run's quantile picks
the value of: the CARLA weather settings that render them, the road's grip
(:func:`~autoware_carla_scenario.actions.environment.tire_friction`) and how
far drivers see (:func:`~autoware_carla_scenario.visibility.world_visibility`).
Which distribution is written as conditional distributions, a Bayesian
network (``weather_rules.yaml`` next to this module, version 3), which
openodd reads (:mod:`openodd.rules`, its docs/rules.md): they are the CARLA
backend's own (:attr:`~.odd.backend.CarlaBackend.rules`).

* a **quantity** (``carla_precipitation``, ``tire_friction``,
  ``visibility``, ...: :data:`QUANTITIES`) is one or more parts; at a run's
  quantile, each part gives its value and ``combine`` (``min`` or ``max``)
  joins them;
* a **part** reads some causes (:data:`WEATHER_INPUTS`) or other quantities,
  and gives a distribution (``uniform``, ``triangular`` or ``normal``) at
  points of them;
* so the rules chain: the rainfall rate gives CARLA's precipitation, which
  gives its wetness, which gives the grip; the visibility gives
  ``sight_speed``, the speed a driver keeps
  (:func:`~autoware_carla_scenario.visibility.sight_speed_at`).

**The network is worked out once, before a run** (:func:`resolve_environment`):
the causes a config names, and any CARLA field it sets itself, give every
CARLA field and the visibility the run then applies as numbers.  The sampler
does the same for the cases it draws.  Only what depends on a vehicle is
worked out during the run: its grip, from the conditions and the CARLA
weather already set (:func:`vehicle_at`), and the speed each traffic driver
keeps.

A run reads other rules with ``environment.rules`` (:func:`use_weather_rules`):
a file -- a path or an ``https://`` URL -- merged over the default rules (it
need only name what it changes, and may ``extends`` others), or, for rules
that differ by vehicle::

    environment:
      rules:
        default: weather/measured.yaml          # every vehicle no entry names
        vehicles:                               # the first that matches
          ego: weather/ego_measured.yaml        # the ego (role_name "Ego")
          "vehicle.mini.*": weather/mini.yaml   # a blueprint pattern

Each vehicle's file is read over the run's default rules.  The grip is a
vehicle's (:func:`vehicle_range`); everything else is the default rules'.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Union

from openodd import Rules, RulesError

from .weather_inputs import CARLA_QUANTITIES as CARLA_QUANTITIES
from .weather_inputs import CAUSE_SETTINGS as CAUSE_SETTINGS
from .weather_inputs import EGO_KEY as EGO_KEY
from .weather_inputs import QUANTITIES as QUANTITIES
from .weather_inputs import WEATHER_INPUTS as WEATHER_INPUTS
from .weather_inputs import rule_values as rule_values
from .weather_inputs import cloud_cover_level, time_of_day_level, vehicle_entry

if TYPE_CHECKING:
    from .odd.backend import CarlaBackend

logger = logging.getLogger(__name__)

__all__ = [
    "CARLA_QUANTITIES",
    "CAUSE_SETTINGS",
    "DEFAULT_RULES",
    "RESOLVED_QUANTITIES",
    "EGO_KEY",
    "QUANTITIES",
    "VEHICLE_QUANTITIES",
    "WEATHER_INPUTS",
    "RulesError",
    "check_weather_rules",
    "custom_rules_in_use",
    "default_rules",
    "merged_visibility",
    "relit_visibility",
    "resolve_environment",
    "road_water",
    "rule_values",
    "use_weather_rules",
    "vehicle_at",
    "vehicle_range",
    "vehicle_rule_records",
    "vehicle_rules_in_use",
    "warn_below_rules",
    "weather_at",
    "weather_range",
    "weather_rule_files",
]

#: The rules a run follows unless it names others.
DEFAULT_RULES: Path = Path(__file__).resolve().parent / "weather_rules.yaml"

#: The packaged rules, read once.
_DEFAULT: Optional[Rules] = None
#: Blueprint pattern (or :data:`EGO_KEY`) -> its rules, for the run.
_VEHICLE_RULES: list[tuple[str, Rules]] = []
#: The quantities a vehicle's own rules give it (:func:`vehicle_at`): the
#: grip.  Everything else is the default rules'.
VEHICLE_QUANTITIES: tuple[str, ...] = ("tire_friction",)
#: Whether the run follows a rule file of its own over the default rules
#: (``environment.rules``, or its ``default``).
_RULE_FILE: bool = False


def default_rules() -> Rules:
    """The rules :data:`DEFAULT_RULES` holds, read once."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Rules.read(DEFAULT_RULES)
    return _DEFAULT


def _backend() -> "CarlaBackend":
    # Inside a function: odd.backend imports the probes, which import the
    # environment action, which imports this module.
    from .odd.backend import CARLA_BACKEND  # noqa: PLC0415

    return CARLA_BACKEND


def check_weather_rules(
    spec: Any,
) -> tuple[Union[str, Path, None], list[tuple[str, Union[str, Path]]]]:
    """*spec*'s rule files, its form checked but no file read: the default
    rules' (``None``: the packaged ones alone) and every ``vehicles`` entry's
    ``(pattern, file)``, in order.  What :func:`use_weather_rules` reads, and
    what the runner refuses a batch for before it runs.

    *spec* is ``None``, a file (a ``str`` path or ``https://`` URL, or a
    :class:`~pathlib.Path`), or a mapping of ``default`` (``None`` or a
    file) and ``vehicles`` (``None`` or a mapping of pattern to file).

    Raises:
        RulesError: When *spec*, its ``default`` or a ``vehicles`` entry is
            not of that form, or is a blank string or ``Path("")`` (no file:
            it would be read as the directory the run started in), or a
            ``vehicles`` pattern is blank (it would match no vehicle), or it
            names a field other than those two.
    """
    if spec is None:
        return spec, []
    if isinstance(spec, (str, Path)):
        _refuse_blank("environment.rules", spec)
        return spec, []
    if not isinstance(spec, Mapping):
        raise RulesError(
            f"environment.rules: expected a file or {{default, vehicles}}, got {spec!r}"
        )
    unknown = sorted(set(map(str, spec)) - {"default", "vehicles"})
    if unknown:
        raise RulesError(f"environment.rules: unknown fields {unknown}")
    default = spec.get("default")
    if default is not None and not isinstance(default, (str, Path)):
        # Not str() of it: a number, or a pinned {url, sha256} (which only
        # ``extends`` takes), would be read as a path that does not exist.
        raise RulesError(f"environment.rules.default: expected a file, got {default!r}")
    if default is not None:
        _refuse_blank("environment.rules.default", default)
    vehicles = spec.get("vehicles")
    if vehicles is None:
        vehicles = {}
    elif not isinstance(vehicles, Mapping):
        raise RulesError(
            f"environment.rules.vehicles: expected pattern -> file, got {vehicles!r}"
        )
    entries: list[tuple[str, Union[str, Path]]] = []
    for pattern, location in vehicles.items():
        if isinstance(pattern, str) and not pattern.strip():
            # A blank pattern matches no vehicle: its file would be read and
            # recorded, and never followed (#2296).
            raise RulesError(
                f"environment.rules.vehicles: expected a vehicle pattern, got {pattern!r}"
            )
        key = f"environment.rules.vehicles.{pattern}"
        if not isinstance(location, (str, Path)):
            raise RulesError(f"{key}: expected a file, got {location!r}")
        _refuse_blank(key, location)
        entries.append((str(pattern), location))
    return default, entries


def _refuse_blank(key: str, location: Union[str, Path]) -> None:
    """Refuse *location*, the rule file *key* names, when it is blank -- a
    blank string, or ``Path("")`` (which is ``Path(".")``): read as a path it
    is the directory the run started in, which fails only once a run reads
    it, naming no key.

    Raises:
        RulesError: Naming *key* and *location*'s repr.
    """
    blank = location == Path("") if isinstance(location, Path) else not location.strip()
    if blank:
        raise RulesError(f"{key}: expected a file, got {location!r}")


def use_weather_rules(spec: Union[str, Path, Mapping[str, Any], None] = None) -> None:
    """Follow *spec*'s rules from now on: ``None`` the default ones, a file
    (a path or an ``https://`` URL) merged over them, or ``{default,
    vehicles}`` (the module docstring).  The runner calls this at the start
    of every run with the rules its scenario was built with (its config's
    ``environment.rules``, or ``None``), so one run's do not reach the next,
    and a batch, which builds every case before any runs, runs each under
    its own (#1936).

    Raises:
        RulesError: When a file cannot be read, its rules are not well formed,
            or *spec* is neither a file nor ``{default, vehicles}`` of files
            (:func:`check_weather_rules`).
    """
    global _RULE_FILE
    backend = _backend()
    # Its form first, so a malformed spec changes nothing.
    default, vehicles = check_weather_rules(spec)
    _VEHICLE_RULES.clear()
    _RULE_FILE = False
    followed = backend.use_rules(None if default is None else str(default))
    _RULE_FILE = default is not None
    base = followed if followed is not None else default_rules()
    for pattern, location in vehicles:
        rules = base.read_over(str(location))
        rules.check_inputs(list(WEATHER_INPUTS))
        _VEHICLE_RULES.append((pattern, rules))
    if default is not None or _VEHICLE_RULES:
        logger.info(
            "Following the weather rules of %s",
            ", ".join(path for path, _sha in weather_rule_files()),
        )


def vehicle_rules_in_use() -> bool:
    """Whether the run's rules differ by vehicle."""
    return len(_VEHICLE_RULES) > 0


def custom_rules_in_use() -> bool:
    """Whether the run follows rules other than the default ones -- a rule
    file of its own (``environment.rules``), or rules by vehicle -- so its
    grip may differ from the one the default rules give a dry road
    (CARLA's own): an ``EnvironmentAction`` then gives every vehicle its
    rules' grip whatever it sets (#1937)."""
    return _RULE_FILE or len(_VEHICLE_RULES) > 0


def _with_labels(
    inputs: Mapping[str, Any], labels: Optional[Mapping[str, str]]
) -> dict[str, Any]:
    values: dict[str, Any] = dict(inputs)
    if labels is not None:
        values.update(labels)
    return values


def weather_rule_files() -> list[tuple[str, str]]:
    """``(path or URL, sha256)`` of every rule file the run follows, the
    default rules' first, then each vehicle's (the run's log names them).
    A run's coverage file records the default rules' in ``rules.files`` and
    each vehicle's in ``rules.vehicles`` (:func:`vehicle_rule_records`)."""
    seen: list[tuple[str, str]] = []
    active = _backend().active_rules
    for rules in [active, *(r for _p, r in _VEHICLE_RULES)]:
        if rules is None:
            continue
        for entry in rules.files:
            if entry not in seen:
                seen.append(entry)
    return seen


def vehicle_rule_records() -> list[dict[str, Any]]:
    """What a run's coverage file records of its rules by vehicle, as its
    ``rules.vehicles``: one entry per ``vehicles`` entry, in the order a
    vehicle is matched -- its ``pattern`` (a blueprint pattern, or
    :data:`EGO_KEY`), the ``files`` its rules were read from, ``(path or
    URL, sha256)``, the run's default rules' first (it is read over them),
    and the ``parts`` of :data:`VEHICLE_QUANTITIES` it gives, each with its
    ``basis``, as ``rules.parts`` records the default rules'.  Empty when the
    rules do not differ by vehicle."""
    records: list[dict[str, Any]] = []
    for pattern, rules in _VEHICLE_RULES:
        known = set(rules.quantities)
        records.append(
            {
                "pattern": pattern,
                "files": [list(entry) for entry in rules.files],
                "parts": [
                    {"quantity": q, "part": part, "basis": rules.basis(q, part)}
                    for q in VEHICLE_QUANTITIES
                    if q in known
                    for part in rules.parts(q)
                ],
            }
        )
    return records


def weather_range(quantity: str, inputs: Mapping[str, Any]) -> tuple[float, float]:
    """The ``(low, high)`` range of *quantity* at *inputs* -- causes (a number,
    or the time of day's label) and quantities -- by the rules the run follows
    (every vehicle's but those ``vehicles`` names)."""
    return _backend().derived_range(quantity, inputs)


def weather_at(
    quantity: str,
    inputs: Mapping[str, Any],
    quantile: float,
    labels: Optional[Mapping[str, str]] = None,
) -> float:
    """The value of *quantity* at *quantile* (0-1, clamped) of its
    distribution at *inputs* (as :func:`weather_range` reads them), by the
    rules the run follows (every vehicle's but those ``vehicles`` names).

    *labels* are more inputs, the categorical ones (the time of day's
    label): what a caller that keeps numbers and labels apart (the checked
    ``actions.environment``) gives them as.
    """
    return _backend().derived_at(quantity, _with_labels(inputs, labels), quantile)


def _rules_for(type_id: str, role: str) -> Optional[Rules]:
    # Which entry is the checked weather_inputs's (vehicle_entry()).
    index = vehicle_entry([pattern for pattern, _ in _VEHICLE_RULES], type_id, role)
    return None if index < 0 else _VEHICLE_RULES[index][1]


def vehicle_range(
    quantity: str,
    inputs: Mapping[str, Any],
    type_id: str,
    role: str,
    labels: Optional[Mapping[str, str]] = None,
) -> tuple[float, float]:
    """The ``(low, high)`` range of *quantity* in the weather *inputs* (and
    *labels*, as :func:`weather_at` reads them) for the vehicle of blueprint
    *type_id* and ``role_name`` *role* (``""``: none): by the rules of the
    first ``vehicles`` entry it matches, else :func:`weather_range`'s.  The
    range :func:`vehicle_at` draws from."""
    values = _with_labels(inputs, labels)
    rules = _rules_for(type_id, role)
    if rules is None:
        return weather_range(quantity, values)
    # The backend's reading, as vehicle_at's: weather_inputs.rule_values
    # takes numbers alone, and a rule file may read the time of day's label.
    return rules.range(quantity, _backend().rule_values(values))


def vehicle_at(
    quantity: str,
    inputs: Mapping[str, Any],
    quantile: float,
    type_id: str,
    role: str,
    labels: Optional[Mapping[str, str]] = None,
) -> float:
    """The value of *quantity* at *quantile* (0-1, clamped) in the weather
    *inputs* (and *labels*, as :func:`weather_at` reads them) for the
    vehicle of blueprint *type_id* and ``role_name`` *role* (``""``: none):
    by the rules of the first ``vehicles`` entry it matches, else
    :func:`weather_at`'s."""
    rules = _rules_for(type_id, role)
    if rules is None:
        return weather_at(quantity, inputs, quantile, labels)
    values = _backend().rule_values(_with_labels(inputs, labels))
    return rules.quantile(quantity, values, quantile)


#: The quantities worked out before a run (:func:`resolve_environment`):
#: CARLA's weather fields and how far drivers see.  The grip and the speed a
#: driver keeps depend on the vehicle, and are worked out during it.
RESOLVED_QUANTITIES: tuple[str, ...] = (*CARLA_QUANTITIES.values(), "visibility")

_FIELD_OF: dict[str, str] = {q: field for field, q in CARLA_QUANTITIES.items()}

#: The sun's azimuth, degrees, where a run sets its altitude alone: CARLA's
#: default (``carla.WeatherParameters``).  It tells dawn from dusk only.
_DEFAULT_SUN_AZIMUTH: float = 0.0


def resolve_environment(
    settings: Mapping[str, Any],
    quantiles: Optional[Mapping[str, float]] = None,
) -> dict[str, Any]:
    """The ``environment`` *settings* with the weather rules worked out: what
    a run applies, as numbers.

    The causes *settings* names (:data:`CAUSE_SETTINGS`: ``rainfall_rate_mm_h``,
    ``fog_visibility_range_m``, ``time_of_day``, ``wind_speed_kmh``,
    ``cloud_cover``) and the CARLA fields it sets
    itself (``precipitation``, ``fog_density``, ...) are kept; every other
    CARLA field that follows from them, and ``visibility_m``, are added, each
    at its quantile in *quantiles* (by quantity; ``visibility`` also from
    ``visibility_quantile`` in *settings*), the median when none is given.  A
    field nothing given leads to is left out: the world keeps its own.

    The visibility follows the causes alone, so a config that sets CARLA's
    fields but names no cause gets none: its drivers see as they always did
    (a warning says so), and the ODD's weather is not measured.  Where the
    causes give one and *settings* names no ``time_of_day`` but sets the sun
    (``sun_altitude_angle``), the light it is seen in is the time of day that
    sun renders (:func:`~.weather_inputs.time_of_day_level`, at CARLA's
    default azimuth when *settings* sets none): a value the visibility reads,
    not a cause (#2458).

    A cause named together with a CARLA field *settings* sets that renders
    it (``time_of_day`` with ``sun_altitude_angle`` or ``sun_azimuth_angle``,
    ``cloud_cover`` with ``cloudiness``, ``fog_visibility_range_m`` with
    ``fog_density``, ``rainfall_rate_mm_h`` with ``precipitation``,
    ``precipitation_deposits`` or ``wetness``, ``wind_speed_kmh`` with
    ``wind_intensity``) can say otherwise.  Both are kept -- what reads the cause
    (the visibility, the cloud cover, fog visibility, rainfall rate and wind
    speed the run records, any rule that reads it) follows the cause, CARLA
    renders the field (and the grip follows the water set), and the
    ``time_of_day`` probe reads the sun -- and where the field is more than
    0.01 outside the range the rules give it at the causes named and the
    fields set (never a value they worked out; a quantity on the way that is
    neither is spanned over its own range, #3918, as is another field
    rendering the same cause, #3976), a warning names the two (#2748);
    rules that give no range there leave it uncompared.  An ODD-sampled
    case's fields are drawn from the rules, so within it.

    A cause named below the lowest point a part of the rules reads it at
    (a ``fog_visibility_range_m`` under the default rules' 15 m) is kept, and
    the rules hold that point's values there; a warning says so
    (:func:`warn_below_rules`, #4115).

    Raises:
        RulesError: When the rules cannot give a quantity at the values given
            (a cause they do not know, a label they are not written at).
    """
    rules = _backend().active_rules
    if rules is None:
        return dict(settings)
    out, causes = _work_out(settings, quantiles)
    _warn_contradictions(rules, settings)
    warn_below_rules(settings, "environment")
    if (
        not causes
        and any(settings.get(f) is not None for f in CARLA_QUANTITIES)
        and settings.get("visibility_m") is None
    ):
        logger.warning(
            "environment sets CARLA's weather but names no condition (%s): how "
            "far drivers see does not follow it, and the ODD's weather is not "
            "measured",
            ", ".join(CAUSE_SETTINGS),
        )
    return out


def _floors(rules: Rules, cause: str) -> list[tuple[str, str, float]]:
    """``(quantity, part, lowest point)`` of every part of *rules* that reads
    the input *cause* at points: below its lowest point, the part holds the
    values it gives there."""
    floors: list[tuple[str, str, float]] = []
    for quantity in rules.order:
        for part in rules.parts(quantity):
            for name, points in rules.part_axes(quantity, part):
                if name == cause and len(points) > 0:
                    floors.append((quantity, part, float(min(points))))
    return floors


def warn_below_rules(conditions: Mapping[str, Any], who: str) -> None:
    """Warn of every cause in *conditions* (by its ``environment`` key,
    :data:`CAUSE_SETTINGS`) given as a number below the lowest point a part
    of the rules the run follows reads it at: interpolation holds the end
    value, so what follows from it is what follows from that point.  Under
    the default rules, a ``fog_visibility_range_m`` under 15 m gives the
    drivers 12-18 m of sight and CARLA a 15 m fog (#4115).  The value is
    kept: nothing it gives changes.  *who* begins the warning
    (``environment``, an ``EnvironmentAction``'s name)."""
    rules = _backend().active_rules
    if rules is None:
        return
    for key, cause in CAUSE_SETTINGS.items():
        value = conditions.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value):
            continue
        held = [
            f"{quantity}'s {part} part ({floor:g})"
            for quantity, part, floor in _floors(rules, cause)
            if value < floor
        ]
        if held:
            logger.warning(
                "%s: %s %g is below the lowest point the weather rules read "
                "%s at, so they read it as that point: %s",
                who,
                key,
                value,
                cause,
                ", ".join(held),
            )


#: The causes a config can name with a CARLA field that renders them, and
#: those fields (#2748): the rain's falling drops and the water it leaves on
#: the road, which the grip follows, and the wind's intensity too (#3974).
#: A field is compared where the rules read the cause on the way to it.
#: The fields of one cause leave each other out of their comparison
#: (#3976), even under rules where one does not follow the cause: the
#: range only widens, so no false warning, though a disagreement can pass.
_RENDERED_BY: dict[str, tuple[str, ...]] = {
    "time_of_day": ("sun_altitude_angle", "sun_azimuth_angle"),
    "cloud_cover": ("cloudiness",),
    "fog_visibility_range_m": ("fog_density",),
    "rainfall_rate_mm_h": ("precipitation", "precipitation_deposits", "wetness"),
    "wind_speed_kmh": ("wind_intensity",),
}

#: What follows a named cause besides CARLA's rendering of it, for the
#: warning: what reads the cause rather than the field.
_FOLLOWS_CAUSE: dict[str, str] = {
    "time_of_day": ("how far drivers see and any rule that reads the time of day"),
    "cloud_cover": (
        "the cloud cover the run records, which the ODD's cloud_cover probe "
        "and any rule that reads the cloud cover read"
    ),
    "fog_visibility_range_m": (
        "how far drivers see, the ODD's fog_visibility_range_m probe and any "
        "rule that reads the fog visibility"
    ),
    "rainfall_rate_mm_h": (
        "how far drivers see, the ODD's rainfall_rate_mm_h probe and any rule "
        "that reads the rainfall rate"
    ),
    "wind_speed_kmh": (
        "the ODD's wind_speed_kmh probe and any rule that reads the wind speed"
    ),
}


#: How far outside the range the rules give a field it may be set without a
#: warning: the rule files leave 0.01 between neighbouring bands (a clear
#: sky's cloudiness up to 19.99, a partly cloudy one's from 20), which the
#: labels read back from CARLA's fields do not (#2748). Just under 0.01, so
#: the next band's own start (a dusk sun at altitude 0) is still warned of.
_RANGE_SLACK: float = 0.01 - 1e-6

_SETTING_OF_CAUSE: dict[str, str] = {c: k for k, c in CAUSE_SETTINGS.items()}


def _setting_text(name: str, value: Any) -> str:
    """A rules input *name* at *value* as the config sets it: its
    ``environment`` key (``cloud_cover``, ``precipitation``, ...)."""
    key = _SETTING_OF_CAUSE.get(name, _FIELD_OF.get(name, name))
    shown = f"{value:g}" if isinstance(value, float) else repr(value)
    return f"{key} {shown}"


def _ancestors(rules: Rules, quantity: str) -> set[str]:
    """What *quantity* follows from in *rules*: what it reads, and what
    those read in turn."""
    found: set[str] = set()
    pending = list(rules.inputs(quantity))
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        if name in rules.order:
            pending.extend(rules.inputs(name))
    return found


#: The most corners a part's span is bounded at (:func:`_part_reach`): the
#: points of every quantity it reads that is spanned, taken together.  A
#: part beyond it leaves its field uncompared rather than stall the run.
_MAX_CORNERS: int = 4096


def _reach(
    rules: Rules,
    quantity: str,
    inputs: Mapping[str, Any],
    light: Optional[str] = None,
    spanned: Optional[dict[str, Optional[tuple[float, float]]]] = None,
) -> Optional[tuple[float, float]]:
    """``(low, high)`` holding every value *rules* can give *quantity* at
    *inputs* (#3918), ``None`` where it is not bounded here -- rules that
    give no finite range, or a ``combine`` other than ``min`` or ``max``.  A
    quantity it reads that *inputs* does not give -- neither named nor set
    -- is spanned over what the rules can give it there in turn, rather than
    held at its median as :meth:`~openodd.Rules.range` holds it.  The
    visibility is spanned in the *light* the run sees it in as well, where
    it names no time of day but sets the sun (:func:`_sun_light`).

    Each part is bounded on its own (:func:`_part_reach`) and the bounds
    joined as ``combine`` joins the parts: ``max`` gives the greatest of the
    parts' greatest values -- the quantity's -- and the greatest of their
    least, which is never above the quantity's least (parts that cross
    between their points can lift the quantity's least above it); ``min``
    the other way round.  So the range holds every value the rules give,
    and may be wider: as where quantities read through the same cause are
    spanned each on its own, and one draw gives them together.  A wider
    range can miss a disagreement; it never warns of a value the rules
    give."""
    if spanned is None:
        spanned = {}
    free = [u for u in rules.upstream(quantity) if u not in inputs]
    if not free:
        return _finite(rules.range(quantity, inputs))
    spans: dict[str, tuple[float, float]] = {}
    for upstream in free:
        if upstream not in spanned:
            span = _reach(rules, upstream, inputs, light, spanned)
            if upstream == "visibility" and light is not None and span is not None:
                # The run works the visibility out in the light the sun
                # renders (_work_out_seen); what reads it unworked out reads
                # it without.  Its own cache: the inputs differ.
                lit = _reach(rules, upstream, {**inputs, "time_of_day": light})
                span = None if lit is None else _joined(span, lit)
            spanned[upstream] = span
        span = spanned[upstream]
        if span is None:
            return None
        spans[upstream] = span
    join = {"max": max, "min": min}.get(rules.combine(quantity))
    if join is None:
        return None
    lows: list[float] = []
    highs: list[float] = []
    for part in rules.parts(quantity):
        bounds = _part_reach(rules, quantity, part, inputs, spans)
        if bounds is None:
            return None
        lows.append(bounds[0])
        highs.append(bounds[1])
    return _finite((join(lows), join(highs)))


def _finite(bounds: tuple[float, float]) -> Optional[tuple[float, float]]:
    """*bounds*, or ``None`` where they are not finite and ordered (a NaN,
    an unbounded distribution): what cannot be compared with."""
    low, high = bounds
    if math.isfinite(low) and math.isfinite(high) and low <= high:
        return low, high
    return None


def _joined(
    one: tuple[float, float], other: tuple[float, float]
) -> tuple[float, float]:
    """The least range holding both *one* and *other*."""
    return min(one[0], other[0]), max(one[1], other[1])


def _part_reach(
    rules: Rules,
    quantity: str,
    part: str,
    inputs: Mapping[str, Any],
    spans: Mapping[str, tuple[float, float]],
) -> Optional[tuple[float, float]]:
    """The least and greatest value *part* of *quantity* gives at *inputs*,
    the quantities in *spans* each over its span; ``None`` where it is not
    bounded here.  A part's parameters are interpolated linearly between its
    points (multilinearly over several inputs) and held beyond them, so its
    ends -- a distribution's ``low`` and ``high`` -- are least and greatest
    at a corner: each spanned input at its span's ends or at the part's own
    points within it."""
    names: list[str] = []
    choices: list[list[float]] = []
    corners = 1
    for name, points in rules.part_axes(quantity, part):
        if name not in spans:
            continue
        low, high = spans[name]
        values = sorted({low, high, *(p for p in points if low < p < high)})
        names.append(name)
        choices.append(values)
        corners *= len(values)
    if corners > _MAX_CORNERS:
        logger.debug(
            "%s's part %s not bounded: %d corners over %s",
            quantity,
            part,
            corners,
            ", ".join(names),
        )
        return None
    least, greatest = float("inf"), float("-inf")
    for corner in itertools.product(*choices):
        at = {**inputs, **dict(zip(names, corner))}
        for name, _, params in rules.distributions(quantity, at):
            if name != part:
                continue
            end_low, end_high = params.get("low"), params.get("high")
            if end_low is None or end_high is None:
                return None
            ends = _finite((end_low, end_high))
            if ends is None:
                return None
            least, greatest = min(least, ends[0]), max(greatest, ends[1])
    return _finite((least, greatest))


def _warn_contradictions(rules: Rules, settings: Mapping[str, Any]) -> None:
    """Warn where a cause *settings* names and a CARLA field it sets itself
    that renders it disagree: the field is outside the range *rules* give it
    at what *settings* gives of what it follows from -- the causes named and
    the fields set, never a value the rules worked out
    (:func:`resolve_environment`); a quantity on the way that is neither is
    spanned over its own range (:func:`_reach`), and so is another field
    rendering the same cause, which is compared with the cause itself
    (#3976).  A field the rules work out
    follows the cause, and one drawn from them (an ODD-sampled case's
    effects) is within its range, so neither is warned of (#2748)."""
    known: dict[str, Any] = {}
    for key, cause in CAUSE_SETTINGS.items():
        if settings.get(key) is not None:
            known[cause] = settings[key]
    for field, quantity in CARLA_QUANTITIES.items():
        if settings.get(field) is not None:
            known[quantity] = float(settings[field])
    for key, fields in _RENDERED_BY.items():
        named = settings.get(key)
        if named is None:
            continue
        outside: list[str] = []
        group = {CARLA_QUANTITIES[f] for f in fields}
        for field in fields:
            if settings.get(field) is None:
                continue
            quantity = CARLA_QUANTITIES[field]
            # Best effort: rules that do not write the quantity at these
            # values (a custom file's fewer labels) leave the field as set,
            # as _work_out_seen does, and never fail the run.
            try:
                follows = sorted(_ancestors(rules, quantity))
                if CAUSE_SETTINGS[key] not in follows:
                    continue
                # A field that follows the cause through another field of
                # its group (the wetness through the precipitation) is
                # compared at the cause, that field spanned: a set one may
                # itself disagree with the cause, and is named for it on its
                # own, so only what disagrees with the cause is named
                # (#3976).
                inputs = {k: known[k] for k in follows if k in known and k not in group}
                # A quantity on the way neither named nor set is spanned
                # over its own range, not held at its median (#3918).
                light = None if "time_of_day" in known else _sun_light(settings)
                reach = _reach(rules, quantity, inputs, light)
            except RulesError as exc:
                logger.debug("%s not compared with %s: %s", field, key, exc)
                continue
            if reach is None:
                logger.debug("%s not compared with %s: no range bounded", field, key)
                continue
            low, high = reach
            value = float(settings[field])
            if not low - _RANGE_SLACK <= value <= high + _RANGE_SLACK:
                at = ", ".join(_setting_text(k, v) for k, v in inputs.items())
                outside.append(
                    f"{field} {value:g} (the rules give {low:g} to {high:g} at {at})"
                )
        if not outside:
            continue
        rendered = ""
        if key == "time_of_day":
            set_sun = [f for f in fields if settings.get(f) is not None]
            rendered = (
                "the sun set ("
                + ", ".join(f"{f} {float(settings[f]):g}" for f in set_sun)
                + ")"
            )
            if len(set_sun) == len(fields):
                rendered += ", which the ODD's time_of_day probe reads as " + repr(
                    time_of_day_level(
                        float(settings["sun_altitude_angle"]),
                        float(settings["sun_azimuth_angle"]),
                    )
                )
            else:
                rendered += (
                    " and the rest of the sun the rules work out, which the "
                    "ODD's time_of_day probe reads"
                )
        elif key == "cloud_cover":
            cloudiness = float(settings["cloudiness"])
            rendered = f"cloudiness {cloudiness:g} ({cloud_cover_level(cloudiness)!r})"
        else:
            rendered = ", ".join(
                f"{f} {float(settings[f]):g}"
                for f in fields
                if settings.get(f) is not None
            )
        logger.warning(
            "environment names %s %r but sets %s: %s follow the named %r, while "
            "CARLA renders %s",
            key,
            named,
            "; ".join(outside),
            _FOLLOWS_CAUSE[key],
            named,
            rendered,
        )


def _sun_light(settings: Mapping[str, Any]) -> Optional[str]:
    """The time of day the sun *settings* sets renders
    (:func:`~.weather_inputs.time_of_day_level`, at CARLA's default azimuth
    where it sets none), ``None`` where it sets no ``sun_altitude_angle``:
    the light the visibility is seen in where no time of day is named."""
    if settings.get("sun_altitude_angle") is None:
        return None
    azimuth = settings.get("sun_azimuth_angle")
    return time_of_day_level(
        float(settings["sun_altitude_angle"]),
        _DEFAULT_SUN_AZIMUTH if azimuth is None else float(azimuth),
    )


def _work_out(
    settings: Mapping[str, Any],
    quantiles: Optional[Mapping[str, float]] = None,
) -> tuple[dict[str, Any], set[str]]:
    """*settings* with what the weather rules give worked out, as
    :func:`resolve_environment` documents, and the causes it names."""
    out, causes, _ = _work_out_seen(settings, quantiles)
    return out, causes


def _work_out_seen(
    settings: Mapping[str, Any],
    quantiles: Optional[Mapping[str, float]] = None,
) -> tuple[dict[str, Any], set[str], Optional[dict[str, Any]]]:
    """:func:`_work_out`'s, and the values the visibility was read at, where
    the rules gave it (``None`` where they did not)."""
    seen: Optional[dict[str, Any]] = None
    out: dict[str, Any] = dict(settings)
    known: dict[str, Any] = {}
    for key, cause in CAUSE_SETTINGS.items():
        if settings.get(key) is not None:
            known[cause] = settings[key]
    causes = set(known)
    rules = _backend().active_rules
    if rules is None:
        return out, causes, seen
    wanted = dict(quantiles or {})
    if "visibility" not in wanted and settings.get("visibility_quantile") is not None:
        wanted["visibility"] = float(settings["visibility_quantile"])
    # What is known: the causes named, and the CARLA fields set.
    for field, quantity in CARLA_QUANTITIES.items():
        if settings.get(field) is not None:
            known[quantity] = float(settings[field])
    given = set(known)
    if settings.get("visibility_m") is not None:
        given.add("visibility")
    # The time of day the sun renders, where no time of day is named: what
    # the visibility's light reads, as the probes, the grip and the road's
    # water read the time of day off the sun (#2458).  Only a value read,
    # never a cause: the sun alone leads to no visibility, and nothing else
    # (the sun's azimuth) is worked out from it.
    light = None if "time_of_day" in known else _sun_light(settings)
    for quantity in rules.order:
        if quantity not in RESOLVED_QUANTITIES or quantity in given:
            continue
        reads = set(rules.inputs(quantity))
        # A quantity follows what is known: a cause named, or a quantity set
        # or worked out; the visibility follows the causes alone, read
        # directly or through the quantities it reads -- a custom file's
        # visibility bounded by CARLA's fog density follows the fog the
        # density is worked out from (#4465).  The CARLA fields set alone
        # name no cause, so they still lead it nowhere.
        led = (
            _ancestors(rules, quantity) & causes
            if quantity == "visibility"
            else reads & set(known)
        )
        if not led:
            continue
        inputs = known
        if quantity == "visibility" and light is not None:
            inputs = {**known, "time_of_day": light}
        value = rules.quantile(quantity, inputs, wanted.get(quantity, 0.5), wanted)
        known[quantity] = value
        if quantity == "visibility":
            out["visibility_m"] = value
            seen = inputs
        else:
            out[_FIELD_OF[quantity]] = value
    return out, causes, seen


def merged_visibility(
    visibility_m: float,
    fields: Mapping[str, float],
    conditions: Mapping[str, float],
    labels: Mapping[str, str],
    run_conditions: Mapping[str, float],
    run_labels: Mapping[str, str],
) -> float:
    """How far drivers see once an action that gives *visibility_m* with
    causes of its own is merged into the run's: the visibility the merged
    causes leave, at the quantile *visibility_m* is of what the action's own
    leave.

    The action's causes are *conditions* (``rainfall_rate_mm_h``, ...) and
    *labels* (``cloud_cover``, ``time_of_day``), by their ``environment``
    key (:data:`CAUSE_SETTINGS`), beside the CARLA fields it sets (*fields*,
    by field name: its sun is the light it is seen in where it names no time
    of day, as :func:`resolve_environment` reads it).  The run's are
    *run_conditions* and *run_labels*: the conditions an earlier action
    recorded and the time of day the sun renders, each merged in where the
    action does not restate it -- as :func:`road_water` merges them.  So
    ``EnvironmentAction(**resolve_environment({"rainfall_rate_mm_h": 5}))``
    during a run in fog at night leaves its drivers the fog's and the night's
    sight, not the rain's alone (#2458).

    *visibility_m* is kept as it is where the rules give the action's causes
    no visibility, where it is outside the range they give them (a
    visibility given outright), or where the run has nothing to merge.
    """
    rules = _backend().active_rules
    if rules is None:
        return visibility_m
    own: dict[str, Any] = {
        f: float(v) for f, v in fields.items() if f in CARLA_QUANTITIES
    }
    for given in (conditions, labels):
        for key, value in given.items():
            if key in CAUSE_SETTINGS:
                own[key] = value
    merged: dict[str, Any] = dict(own)
    for run in (run_conditions, run_labels):
        for key, value in run.items():
            if key in CAUSE_SETTINGS and key not in merged:
                merged[key] = value
    if merged == own:
        return visibility_m
    return _carried_visibility(rules, visibility_m, own, merged)


def _carried_visibility(
    rules: Rules,
    visibility_m: float,
    own: Mapping[str, Any],
    merged: Mapping[str, Any],
) -> float:
    """The visibility *merged* leaves at the quantile *visibility_m* is of
    what *own* leaves (both settings by their ``environment`` key), under
    *rules*; *visibility_m* where *own* leads to no visibility or it is
    outside the range *own* leaves (a visibility given outright)."""
    _, _, inputs = _work_out_seen(own)
    if inputs is None:
        return visibility_m
    low, high = rules.range("visibility", inputs)
    if not low <= visibility_m <= high:
        return visibility_m
    quantile = rules.cdf("visibility", inputs, visibility_m)
    out, _ = _work_out(merged, {"visibility": quantile})
    if out.get("visibility_m") is None:
        return visibility_m
    return float(out["visibility_m"])


def relit_visibility(
    visibility_m: float,
    run_conditions: Mapping[str, float],
    run_labels: Mapping[str, str],
    light: str,
    new_light: str,
) -> float:
    """How far drivers see once an action that moves the sun, and names no
    visibility, has run: the run's visibility *visibility_m*, seen in the
    time of day *light* the sun rendered before the action, carried to the
    time of day *new_light* it renders after it (#4114).

    The run's causes are *run_conditions* (``rainfall_rate_mm_h``, ...) and
    *run_labels* (``cloud_cover``, ``time_of_day``), by their ``environment``
    key (:data:`CAUSE_SETTINGS`): the conditions an earlier action recorded.
    A ``time_of_day`` among them says the visibility follows the light
    (#4308): it is a cause even alone, and is read in *light* and
    *new_light*, not at its own value.
    *visibility_m* is read as the quantile it is of what they leave in
    *light*, and the drivers get that quantile of what they leave in
    *new_light* -- as :func:`merged_visibility` carries a mid-run
    ``time_of_day`` (#3195), and as :func:`resolve_environment` reads the
    sun as the light where no time of day is named (#2458).  So a day's fog
    seen at night is the fog's night sight.

    *visibility_m* is kept as it is where the light is the same (a sun moved
    within the day), where the run recorded no cause, where the rules give
    the causes no visibility, or where it is outside the range they give
    (a visibility given outright).
    """
    rules = _backend().active_rules
    if rules is None or light == new_light:
        return visibility_m
    causes: dict[str, Any] = {}
    for run in (run_conditions, run_labels):
        for key, value in run.items():
            if key in CAUSE_SETTINGS:
                causes[key] = value
    if not causes:
        return visibility_m
    own = {**causes, "time_of_day": light}
    merged = {**causes, "time_of_day": new_light}
    return _carried_visibility(rules, visibility_m, own, merged)


#: CARLA's fields for the road's water, which the grip reads:
#: :func:`road_water` works them out.
_ROAD_WATER_FIELDS: tuple[str, ...] = ("wetness", "precipitation_deposits")


def road_water(
    fields: Mapping[str, float],
    conditions: Optional[Mapping[str, float]] = None,
    labels: Optional[Mapping[str, str]] = None,
) -> dict[str, float]:
    """The road's water -- CARLA's ``wetness`` and standing water
    (``precipitation_deposits``) -- the weather rules give the CARLA weather
    fields *fields* sets (by default, its ``precipitation``), each at its
    median: the ones *fields* does not set itself and the rules lead to, by
    field name.

    *conditions* and *labels* are the conditions the run is set to, by their
    ``environment`` key (:data:`CAUSE_SETTINGS`): the numbers
    (``rainfall_rate_mm_h``, ...) and the labels (``cloud_cover``,
    ``time_of_day``).  A rule file whose water reads one reads the run's, as
    it does before the run; one not given reads the rules' default.

    What :func:`resolve_environment` gives a config's ``environment`` for the
    same fields and conditions, and so what an
    :class:`~autoware_carla_scenario.EnvironmentAction` that sets the rain
    and not the water applies (#2063): the same rain leaves the same grip
    however it is set.  A field *fields* sets itself wins.
    """
    known: dict[str, Any] = {
        f: float(v) for f, v in fields.items() if f in CARLA_QUANTITIES
    }
    for given in (conditions, labels):
        if given is not None:
            for key, value in given.items():
                if key in CAUSE_SETTINGS:
                    known[key] = value
    worked_out, _ = _work_out(known)
    return {
        field: float(worked_out[field])
        for field in _ROAD_WATER_FIELDS
        if field not in fields and field in worked_out
    }
