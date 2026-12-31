"""Options of the SUMO traffic backend.

Like :mod:`..config`, this module imports nothing heavier than the standard
library, so the config layer and the editor can name the backend's options
without SUMO installed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Union

from ...config_flags import check_flag
from ...constants import (
    CARLA_BICYCLE_BLUEPRINTS,
    DEFAULT_TM_PORT,
)
from ..config import check_port
from ..fidelity import MesoscopicConfig, _number
from ...utils.cache_dir import user_cache_dir
from ...value_text import shown
from ..parameters import BICYCLE_PARAMETER_BACKENDS

__all__ = [
    "AmbientTrafficConfig",
    "BicycleConfig",
    "DEFAULT_BICYCLE_BLUEPRINTS",
    "PedestrianConfig",
    "SumoBackendConfig",
    "check_existing_file",
    "check_file",
    "check_sumo_cache_dir",
    "check_sumo_output_dir",
    "check_sumo_path",
    "check_text",
    "resolve_cache_dir",
]

_LIGHT_AUTHORITIES = ("carla", "sumo", "none")
_SCENARIO_VEHICLE_DRIVERS = ("traffic_manager", "sumo")
_SCENARIO_PEDESTRIAN_DRIVERS = ("traffic_manager", "sumo")
_VEHICLE_CONTROLS = ("physics", "teleport")
#: CARLA's bicycles, any of which a SUMO bicycle is mirrored as.
DEFAULT_BICYCLE_BLUEPRINTS = CARLA_BICYCLE_BLUEPRINTS


def _check_count(key: str, value: Optional[int]) -> None:
    """Refuse a limit on how many that is not a whole number >= 0 or null.

    ``0`` is a limit like any other: none at all.  A negative one would slice
    the farthest off a list, and a float or a bool is not a count.
    """
    if value is not None and (
        isinstance(value, bool) or not isinstance(value, int) or value < 0
    ):
        raise ValueError(f"{key} must be an integer >= 0 or null (got {shown(value)})")


def _check_positive(key: str, value: float) -> float:
    """*value* as a float, refused unless finite and > 0."""
    number = _number(key, value, "positive and finite")
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{key} must be positive and finite (got {shown(value)})")
    return number


def _check_positive_or_null(key: str, value: Optional[float]) -> Optional[float]:
    """*value* as a float, refused unless finite and > 0 (``None`` passes)."""
    if value is None:
        return None
    requirement = "positive and finite or null"
    number = _number(key, value, requirement)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"{key} must be {requirement} (got {shown(value)})")
    return number


def _check_positive_or_inf(key: str, value: float) -> float:
    """*value* as a float, refused unless > 0 (``inf`` passes).

    For a distance where ``inf`` has a meaning -- no bound -- that SUMO's
    tools and the backend read as such: NaN and 0 or below are refused.
    """
    number = _number(key, value, "positive")
    if not number > 0.0:
        raise ValueError(f"{key} must be positive (got {shown(value)})")
    return number


def _check_positive_or_inf_or_null(key: str, value: Optional[float]) -> Optional[float]:
    """As :func:`_check_positive_or_inf`, where ``None`` passes too."""
    if value is None:
        return None
    number = _number(key, value, "positive or null")
    if not number > 0.0:
        raise ValueError(f"{key} must be positive or null (got {shown(value)})")
    return number


def _check_not_negative(key: str, value: float) -> float:
    """*value* as a float, refused unless finite and >= 0."""
    number = _number(key, value, "finite and not negative")
    if not (math.isfinite(number) and number >= 0.0):
        raise ValueError(f"{key} must be finite and not negative (got {shown(value)})")
    return number


def check_text(key: str, value: Optional[str], optional: bool = False) -> None:
    """Refuse a text option -- a path, a blueprint, an executable -- that is
    not a non-empty string; null passes when *optional*, as the default.

    A truthiness check read ``''``, ``false`` or ``0`` as the default, and
    anything else that is no string failed later, naming no key: ``binary:
    false`` once the network was built, ``blueprint: null`` in CARLA's
    blueprint library (#2174).

    Args:
        key: The option's full name, for the error.
        value: The value to check.
        optional: Whether null is the option's default.

    Raises:
        ValueError: naming *key* and the value.
    """
    if value is None:
        if optional:
            return
        raise ValueError(f"{key} must be non-empty text (got None)")
    if not isinstance(value, str) or not value:
        requirement = "non-empty text or null" if optional else "non-empty text"
        raise ValueError(f"{key} must be {requirement} (got {value!r})")


def check_sumo_path(key: str, path: Union[str, Path]) -> None:
    """Refuse a path SUMO is handed -- a file, or a directory it writes or
    reads files in -- that holds a comma.

    SUMO reads every file option as a comma-separated list, even one naming a
    single file (``--log``, ``--fcd-output``) and even quoted, so it splits
    such a path at the comma and opens neither part (#3366).

    Args:
        key: What the path is, for the error: an option's full name, or what
            the framework derived it from.
        path: The path as SUMO would be handed it.

    Raises:
        ValueError: naming *key* and the path.
    """
    text = str(path)
    if "," in text:
        raise ValueError(
            f"{key} must not contain a comma (got {text!r}): SUMO reads its "
            "file options as comma-separated lists, so it would split the "
            "path at the comma and open neither part"
        )


def check_sumo_cache_dir(path: Path) -> None:
    """Refuse a network cache directory (*path*, ``cache_dir`` resolved) with
    a comma: the network converted into it is handed to SUMO as ``-n``
    (:func:`check_sumo_path`, #3366).

    Raises:
        ValueError: naming ``cache_dir`` and the path.
    """
    check_sumo_path(
        "traffic.options.cache_dir (or, when null, its default under the "
        "user's cache directory)",
        path,
    )


def check_sumo_output_dir(output_dir: Path, file_stem: Optional[str] = None) -> None:
    """Refuse a run's output directory, or the run's file stem its SUMO
    directory (``{output_dir}/{file_stem}.sumo``) is named by, with a comma:
    SUMO writes its log and reads the demand generated for it there
    (:func:`check_sumo_path`, #3366).

    Raises:
        ValueError: naming the output directory or the stem.
    """
    check_sumo_path(
        "the run's output directory (Hydra's run directory, or "
        "ScenarioQueue's output_dir)",
        output_dir,
    )
    if file_stem is not None:
        check_sumo_path("the run's file stem", file_stem)


def check_existing_file(key: str, value: Optional[str]) -> None:
    """Refuse a path option that is set but names no existing file, as the
    backend reads it (``Path(value).expanduser()``, a relative one from the
    working directory), after :func:`check_text`; null passes.  Without this
    a missing network or demand was refused only by ``prepare()``, once per
    case, after CARLA was up and the world loaded (#3233).

    Raises:
        ValueError: naming *key* and the path.
    """
    if value is None:
        return
    path = Path(value).expanduser()
    if not path.is_file():
        where = "" if path.is_absolute() else f", resolved to {path.absolute()}"
        raise ValueError(f"{key} must be an existing file (got {value!r}{where})")


def check_file(key: str, value: Optional[str]) -> None:
    """Refuse a file option SUMO is handed: one with a comma, which SUMO can
    never open (:func:`check_sumo_path`), and then one that names no existing
    file (:func:`check_existing_file`); null passes.

    Raises:
        ValueError: naming *key* and the path.
    """
    if value is None:
        return
    check_sumo_path(key, Path(value).expanduser())
    check_existing_file(key, value)


def resolve_cache_dir(cache_dir: Optional[str]) -> Path:
    """The directory converted networks are cached in: *cache_dir*, a
    backend's ``cache_dir`` option, or :func:`default_cache_dir` when null."""
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    return default_cache_dir()


def _demand_period(per_hour: float, period_s: Optional[float]) -> float:
    """Seconds between two generated trips: *period_s*, or one hour over
    *per_hour*.

    A rate of 0 (and no *period_s*) means no trips at all: the backend
    generates none (:func:`_generates_demand`), since ``randomTrips.py``
    departs its first trip at the start of its window whatever the period
    (#4111).  The period it is read as here, one trip in 1e6 hours, only keeps
    the division finite."""
    if period_s is not None:
        return float(period_s)
    return 3600.0 / max(float(per_hour), 1e-6)


def _generates_demand(
    enabled: bool, per_hour: float, period_s: Optional[float]
) -> bool:
    """Whether a demand generates any trips: *enabled*, with a *period_s* or
    a rate above 0.  A rate of 0 without a period generates none, as
    ``enabled: false`` does (#4111)."""
    return enabled and (period_s is not None or per_hour > 0.0)


def _check_demand(
    group: str, rate: str, per_hour: float, period_s: Optional[float], end_s: float
) -> tuple[float, Optional[float], float]:
    """A generated demand's rate, period and end as floats, refused unless
    numbers SUMO's ``randomTrips.py`` can use: a NaN rate would make a NaN
    period."""
    return (
        _check_not_negative(f"{group}.{rate}", per_hour),
        _check_positive_or_null(f"{group}.period_s", period_s),
        _check_positive(f"{group}.end_s", end_s),
    )


@dataclass
class AmbientTrafficConfig:
    """SUMO's own traffic, generated with ``randomTrips.py``.

    Attributes:
        enabled: Generate any at all.  Off (the default), SUMO carries only
            the scenario's vehicles, the background vehicles its traffic
            sources add (``TrafficSourceAction``), and a ``route_path``
            demand, when one is given: nothing joins the run that the run did
            not ask for.
        vehicles_per_hour: Trips generated per hour of simulated time; 0 (without
            ``period_s``) generates no trips, as ``enabled: false``.
        period_s: Seconds between two trips; overrides ``vehicles_per_hour``.
        end_s: Seconds of demand to generate.
        fringe_factor: ``randomTrips.py``'s weight on trips starting and ending
            at the edge of the network; used without ``use_safe_weights``.
        use_safe_weights: Weight sources and sinks with the
            ``network.safe.*`` files roadgen writes beside the network, which
            keep trips off dead ends.
    """

    enabled: bool = False
    vehicles_per_hour: float = 900.0
    period_s: Optional[float] = None
    end_s: float = 3600.0
    fringe_factor: float = 5.0
    use_safe_weights: bool = True

    def __post_init__(self) -> None:
        # A switch read strictly: "false" (a quoted override, an
        # ${oc.env:...}) is false, a typo is refused (#1757).
        self.enabled = check_flag("traffic.options.ambient.enabled", self.enabled)
        self.use_safe_weights = check_flag(
            "traffic.options.ambient.use_safe_weights", self.use_safe_weights
        )
        self.vehicles_per_hour, self.period_s, self.end_s = _check_demand(
            "traffic.options.ambient",
            "vehicles_per_hour",
            self.vehicles_per_hour,
            self.period_s,
            self.end_s,
        )
        self.fringe_factor = _check_not_negative(
            "traffic.options.ambient.fringe_factor", self.fringe_factor
        )

    def period(self) -> float:
        """Seconds between two generated trips."""
        return _demand_period(self.vehicles_per_hour, self.period_s)

    def generates(self) -> bool:
        """Whether any trips are generated: ``enabled``, with a ``period_s``
        or a ``vehicles_per_hour`` above 0 (#4111)."""
        return _generates_demand(self.enabled, self.vehicles_per_hour, self.period_s)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "AmbientTrafficConfig":
        """Return a config built from a plain mapping (e.g. a Hydra node)."""
        from ...utils.config import checked_options, null_as_default  # noqa: PLC0415

        # A null setting that does not take null is its default (#2174).
        return cls(**null_as_default(cls, checked_options(cls, mapping)))


@dataclass
class PedestrianConfig:
    """SUMO's own pedestrians, generated with ``randomTrips.py --pedestrians``
    and mirrored into CARLA as walkers.

    Attributes:
        enabled: Generate any at all.  They walk the network's footways, so a
            network without any has none to walk.
        persons_per_hour: Walks generated per hour of simulated time; 0 (without
            ``period_s``) generates no walks, as ``enabled: false``.
        period_s: Seconds between two walks; overrides ``persons_per_hour``.
        end_s: Seconds of demand to generate.
        max_distance_m: The longest walk generated, metres; ``.inf`` for no
            limit.
        radius_m: Mirror only the pedestrians this close to the ego (or to a
            vehicle CARLA drives) into CARLA, and remove one that walks more
            than 1.25 times as far away; the rest walk on in SUMO only, where
            SUMO's traffic still sees them.  ``None``: the radii of
            ``mesoscopic`` when that is enabled, everywhere otherwise.
        max_persons: Most pedestrians mirrored into CARLA at once, the nearest
            first; ``None`` for no limit, ``0`` for none.
        blueprint: CARLA blueprint of a mirrored pedestrian.
    """

    enabled: bool = False
    persons_per_hour: float = 600.0
    period_s: Optional[float] = None
    end_s: float = 3600.0
    max_distance_m: float = 500.0
    radius_m: Optional[float] = None
    max_persons: Optional[int] = None
    blueprint: str = "walker.pedestrian.0015"

    def __post_init__(self) -> None:
        self.enabled = check_flag("traffic.options.pedestrians.enabled", self.enabled)
        self.persons_per_hour, self.period_s, self.end_s = _check_demand(
            "traffic.options.pedestrians",
            "persons_per_hour",
            self.persons_per_hour,
            self.period_s,
            self.end_s,
        )
        self.max_distance_m = _check_positive_or_inf(
            "traffic.options.pedestrians.max_distance_m", self.max_distance_m
        )
        self.radius_m = _check_positive_or_null(
            "traffic.options.pedestrians.radius_m", self.radius_m
        )
        _check_count("traffic.options.pedestrians.max_persons", self.max_persons)
        check_text("traffic.options.pedestrians.blueprint", self.blueprint)

    def period(self) -> float:
        """Seconds between two generated walks."""
        return _demand_period(self.persons_per_hour, self.period_s)

    def generates(self) -> bool:
        """Whether any walks are generated: ``enabled``, with a ``period_s``
        or a ``persons_per_hour`` above 0 (#4111)."""
        return _generates_demand(self.enabled, self.persons_per_hour, self.period_s)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PedestrianConfig":
        """Return a config built from a plain mapping (e.g. a Hydra node)."""
        from ...utils.config import checked_options, null_as_default  # noqa: PLC0415

        # A null setting that does not take null is its default (#2174).
        return cls(**null_as_default(cls, checked_options(cls, mapping)))


def _default_bicycle_blueprints() -> list[str]:
    return list(DEFAULT_BICYCLE_BLUEPRINTS)


@dataclass
class BicycleConfig:
    """SUMO's own bicycles, generated with ``randomTrips.py`` and mirrored
    into CARLA as bicycles.

    They ride wherever the network lets a bicycle: the carriageway's lanes and
    cycle lanes, and the sidewalks too when the network is built with
    ``cycle_on_sidewalks``.  How they ride is not here but in the parameters
    every backend shares
    (:class:`~autoware_carla_scenario.traffic.parameters.BicycleParameters`,
    ``traffic.bicycles``); ``bicycles`` here is how many SUMO generates, and
    how they reach CARLA.

    Attributes:
        enabled: Generate any at all.
        bicycles_per_hour: Rides generated per hour of simulated time; 0 (without
            ``period_s``) generates no rides, as ``enabled: false``.
        period_s: Seconds between two rides; overrides ``bicycles_per_hour``.
        end_s: Seconds of demand to generate.
        min_distance_m: The shortest ride generated, metres (between where it
            starts and ends).
        max_distance_m: The longest ride generated, metres; ``None`` for no
            limit.  Above ``min_distance_m``: ``randomTrips.py`` keeps a ride
            at least ``min_distance_m`` and under ``max_distance_m`` long.
        radius_m: Mirror only the bicycles this close to the ego into CARLA;
            ``None``: ``spawn_radius_m``, the vehicles' radius.
        max_bicycles: Most bicycles mirrored into CARLA at once, the nearest
            first, apart from ``max_vehicles``; ``None`` for no limit, ``0``
            for none.
        blueprints: The CARLA blueprints a mirrored bicycle is one of, chosen
            per bicycle.  Those the world lacks are left out; with none left,
            bicycles ride in SUMO only, where its traffic still sees them.
        vehicle_control: How a mirrored bicycle follows its SUMO bicycle, as
            ``vehicle_control`` for a car.  ``teleport`` by default: a
            bicycle changing between sidewalk and road crosses the kerb,
            which CARLA's vehicle physics would trip on.
    """

    enabled: bool = False
    bicycles_per_hour: float = 300.0
    period_s: Optional[float] = None
    end_s: float = 3600.0
    min_distance_m: float = 0.0
    max_distance_m: Optional[float] = 2000.0
    radius_m: Optional[float] = None
    max_bicycles: Optional[int] = None
    blueprints: list[str] = field(default_factory=_default_bicycle_blueprints)
    vehicle_control: str = "teleport"

    def __post_init__(self) -> None:
        self.enabled = check_flag("traffic.options.bicycles.enabled", self.enabled)
        if self.vehicle_control not in _VEHICLE_CONTROLS:
            raise ValueError(
                "traffic.options.bicycles.vehicle_control must be one of "
                f"{', '.join(_VEHICLE_CONTROLS)} (got {shown(self.vehicle_control)})"
            )
        self.bicycles_per_hour, self.period_s, self.end_s = _check_demand(
            "traffic.options.bicycles",
            "bicycles_per_hour",
            self.bicycles_per_hour,
            self.period_s,
            self.end_s,
        )
        # The pair as written, for the error below: ``0``, not ``0.0``.
        min_shown = shown(self.min_distance_m)
        max_shown = shown(self.max_distance_m)
        self.min_distance_m = _check_not_negative(
            "traffic.options.bicycles.min_distance_m", self.min_distance_m
        )
        self.max_distance_m = _check_positive_or_inf_or_null(
            "traffic.options.bicycles.max_distance_m", self.max_distance_m
        )
        # randomTrips.py keeps a ride min <= distance < max: an equal or
        # inverted pair keeps none, and generates no ride without a word.
        max_distance = self.max_distance_m
        if max_distance is not None and not self.min_distance_m < max_distance:
            raise ValueError(
                "traffic.options.bicycles.min_distance_m must be less than "
                "traffic.options.bicycles.max_distance_m "
                f"(got {min_shown} and {max_shown})"
            )
        self.radius_m = _check_positive_or_null(
            "traffic.options.bicycles.radius_m", self.radius_m
        )
        _check_count("traffic.options.bicycles.max_bicycles", self.max_bicycles)

    def period(self) -> float:
        """Seconds between two generated rides."""
        return _demand_period(self.bicycles_per_hour, self.period_s)

    def generates(self) -> bool:
        """Whether any rides are generated: ``enabled``, with a ``period_s``
        or a ``bicycles_per_hour`` above 0 (#4111)."""
        return _generates_demand(self.enabled, self.bicycles_per_hour, self.period_s)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "BicycleConfig":
        """Return a config built from a plain mapping (e.g. a Hydra node)."""
        from ...utils.config import (  # noqa: PLC0415
            checked_options,
            checked_str_list,
            null_as_default,
        )

        moved = sorted(set(mapping) & set(BICYCLE_PARAMETER_BACKENDS))
        if moved:
            raise ValueError(
                f"traffic.options.bicycles.{moved[0]} is how bicycles ride: it "
                "is traffic.bicycles now, with the vehicle and pedestrian "
                "parameters every backend shares (BicycleParameters)"
            )
        # A null setting that does not take null is its default (#2174):
        # a null `blueprints` is the default list, not none at all -- an
        # explicit `[]` is how bicycles are kept out of CARLA.
        checked = null_as_default(cls, checked_options(cls, mapping))
        if "blueprints" in checked:
            # A string is refused, not split into characters (#1534).
            checked["blueprints"] = checked_str_list(
                "traffic.options.bicycles.blueprints", checked["blueprints"]
            )
        return cls(**checked)


@dataclass
class SumoBackendConfig:
    """Options of the ``sumo`` traffic backend.

    How SUMO's drivers behave -- their speed, gap, reaction and braking, and
    whether they follow the visibility -- and how its pedestrians walk is not
    here but in the parameters every backend shares
    (:class:`~autoware_carla_scenario.traffic.parameters.VehicleParameters`,
    ``traffic.vehicles``;
    :class:`~autoware_carla_scenario.traffic.parameters.PedestrianParameters`,
    ``traffic.pedestrians``).  ``pedestrians`` here is how many SUMO
    generates, and how its bicycles ride is in
    :class:`~autoware_carla_scenario.traffic.parameters.BicycleParameters`
    (``traffic.bicycles``): ``bicycles`` here is how many it generates.

    Attributes:
        scenario_vehicles: What drives the scenario's own vehicles (its
            authored NPCs, and an ego with ``ego.entity=autopilot``).
            ``traffic_manager`` (the default): CARLA's TrafficManager, as under
            the ``traffic_manager`` backend, so a scenario's NPCs behave the
            same whichever backend fills the road -- they are published into
            SUMO, whose traffic reacts to them.  ``sumo``: SUMO drives them, and
            their manoeuvres become TraCI calls.
        scenario_pedestrians: What walks the scenario's own pedestrians (the
            ``PedestrianEntity`` it registers).  ``traffic_manager`` (the
            default): CARLA's side, as under the ``traffic_manager`` backend
            -- a ``WalkStraightAction`` walks the walker straight ahead with a
            ``carla.WalkerControl`` -- and each is published into SUMO
            (``publish_walkers``).  ``sumo``: each is a SUMO person, and its
            CARLA walker follows it.  A ``WalkStraightAction`` walks the
            person straight on through TraCI (``person.moveToXY`` each step,
            onto the road where the line crosses it, so SUMO's traffic sees
            it there), and the walker follows: the same walk as on CARLA's
            side, with SUMO holding the pedestrian.
        tm_port: TrafficManager port, for ``scenario_vehicles=traffic_manager``.
        vehicle_control: How a CARLA vehicle SUMO drives follows its SUMO
            vehicle.  ``physics`` (the default): with CARLA's vehicle physics,
            steered along SUMO's path (pure pursuit, as TeraSim's
            ``ackermann_physics`` mode does) and driven at SUMO's speed by a PI
            throttle/brake controller.
            ``teleport``: put where SUMO has it every tick, with SUMO's speed as
            a constant velocity.
        feedback_distance_m: With ``physics``, a car further than this from its
            SUMO vehicle moves the SUMO vehicle to where the car really is, so
            the gaps SUMO keeps are kept to the car CARLA has.  ``moveTo``
            takes effect at once and leaves SUMO planning the vehicle's next
            step; inside a junction nothing is corrected.  ``0`` never
            corrects SUMO.
        resync_distance_m: With ``physics``, a car further than this from its
            SUMO vehicle (after a collision, say) is put back on it in CARLA;
            ``.inf`` never puts it back.
        traffic_light_authority: Which simulator's signals the other follows.
            ``carla``: SUMO's signals take the states of CARLA's lights every
            step, so SUMO traffic obeys the lights the ego sees and a scenario
            that sets them (``TrafficSignalAction``) sets them for SUMO too.
            ``sumo``: CARLA's lights follow SUMO's programs: a light matched
            to a SUMO signal is set back to SUMO's state every tick, so a scenario's
            ``TrafficSignalAction`` or ``TrafficSignalControllerAction`` on it
            is undone (with a warning naming the lights set back); a scenario
            that sets or judges traffic lights needs ``carla``.  ``none``:
            each keeps its own.
        pedestrian_crossings: Build the network with a pedestrian crossing
            across each road at a junction where footways meet it, and walking
            areas joining them (netconvert's ``--crossings.guess``), so SUMO's
            pedestrians cross roads on crossings, where SUMO's vehicles yield
            to them.  At a signalised junction, with
            ``traffic_light_authority=carla``, a crossing is green while every
            vehicle movement into or out of a road it crosses is red.
            Ignored with ``net_path``.
        publish_walkers: Put CARLA's pedestrians into SUMO as persons where
            they stand, every step, so SUMO traffic sees them: a SUMO vehicle
            brakes for a pedestrian on its lane -- on a crossing or anywhere
            else on the road -- or changes lanes round it.  Not the scenario's
            pedestrians SUMO walks (``scenario_pedestrians=sumo``): those are
            in SUMO already.
        curve_lateral_acceleration: Lateral acceleration (m/s²) SUMO traffic is
            held to in bends when the world's OpenDRIVE is converted: roadgen
            cuts each edge at its bends and gives every piece, and every path
            across a junction, the speed ``sqrt(a / curvature)`` its sharpest
            point allows, where that is below the limit.  SUMO's models read no
            curvature, so without it traffic takes Town10's bends at up to
            ~10 m/s² sideways, which a car under ``physics`` cannot follow.
            ``None`` converts the map as it is.  Ignored with ``net_path``.
        cycle_on_sidewalks: Build the network with bicycles allowed on the
            sidewalks, both ways, as well as on the carriageway (roadgen's
            ``export_sumo(cycle_on_sidewalks=True)``): each sidewalk gets a
            bicycle edge each way along it, and a bicycle may change between
            sidewalk and road at every junction and every 50 m at most
            between, ride across the road where a crossing is, and turn back
            at a dead end.  At a signalised junction, with
            ``traffic_light_authority=carla``, a bicycle coming onto the
            road goes with the traffic of the road it comes off the sidewalk
            beside, and one getting off the road with the traffic it leaves.
            Off (the default), sidewalks are the pedestrians' and bicycles
            keep to the carriageway.  Ignored with ``net_path``.
        lateral_resolution_m: Width of a sublane, metres
            (``--lateral-resolution``; 0.4 by default): SUMO's sublane model,
            where a vehicle's lateral position is continuous -- it changes
            lanes smoothly, at its own lateral speed and acceleration
            (``traffic.vehicles.max_lateral_speed_mps`` and
            ``max_lateral_accel``), never in one step.  ``None``: SUMO's
            lane-based model, with ``lane_change_duration_s``.
        lane_change_duration_s: With ``lateral_resolution_m: null`` only, how
            long a lane change of SUMO's lane-based model takes, seconds
            (``--lanechange.duration``; 3 s when unset): a vehicle moves
            across continuously over this time, at no more than its
            ``max_lateral_speed_mps``.  SUMO takes only one of the two.
        step_length_s: SUMO's step, seconds (``--step-length``).  ``None``:
            the world's ``fixed_delta_seconds``, one SUMO step per CARLA tick.
            A shorter one must divide the tick in whole milliseconds (SUMO's
            clock counts those): SUMO then makes that many steps per tick, so
            movement within a tick, a lane change above all, is smoother.
        net_path: An existing ``.net.xml`` to run on, instead of converting the
            world's OpenDRIVE.  Its x/y must be OpenDRIVE's plus its
            ``netOffset``, as netconvert writes a network built from it.  One
            that is not an existing file is refused (:func:`check_file`).
        route_path: Explicit SUMO demand (``.rou.xml``), added to the ambient
            traffic; an existing file, as ``net_path``.
        ambient: SUMO's own generated traffic.  Off by default.
        pedestrians: SUMO's own generated pedestrians, mirrored into CARLA
            near the ego.  Off by default.
        bicycles: SUMO's own generated bicycles, mirrored into CARLA as
            bicycles near the ego, and how they ride.  Off by default.
        warmup_s: SUMO seconds simulated when the run starts, before the
            scenario clock, so ambient traffic is already on the road; the
            scenario's vehicles are held still meanwhile.  Run as the
            nearest whole number of CARLA ticks (``0.3`` is six 0.05 s
            ticks).
        spawn_radius_m: Mirror only SUMO vehicles this close to the ego into
            CARLA (positive); ``None`` mirrors them wherever they are.
        max_vehicles: Most ambient vehicles mirrored into CARLA at once, the
            nearest to the ego first; ``None`` for no limit, ``0`` for none
            (they drive in SUMO only, where its traffic still sees them).
        mesoscopic: Simulate SUMO's vehicles far from the ego (and from every
            vehicle CARLA drives) in a mesoscopic model -- SUMO's own
            (``--mesosim``, a second SUMO) or the in-process queue model, as
            its ``engine`` says -- instead of in SUMO, with no actor in CARLA, and put them back into SUMO -- and
            CARLA -- when they come near
            (:class:`~autoware_carla_scenario.traffic.fidelity.MesoscopicConfig`).
            Off by default.
        blueprint: CARLA blueprint of an ambient vehicle.
        binary: SUMO executable, when not in-process (``sumo-gui`` to watch).
        use_libsumo: Run SUMO in-process through libsumo (faster, no GUI);
            otherwise as a TraCI subprocess running ``binary``.
        cache_dir: Where converted networks are kept, keyed by the OpenDRIVE
            they came from; ``autoware_carla_scenario/sumo`` under the user's
            cache directory (``$XDG_CACHE_HOME``, else ``~/.cache``) by
            default.
        fcd_output: Record every SUMO vehicle's state each step (SUMO's
            floating car data) to ``<output_dir>/{stem}.sumo/fcd.xml``, for
            replaying or plotting a run's traffic afterwards, and the SUMO time
            each CARLA tick maps to in ``<output_dir>/{stem}.sumo/clock.csv``;
            ``{stem}`` is the run's file stem, as in ``{stem}_result.json``.
        sumo_args: Extra command-line arguments for SUMO.  Additional and
            route files given here (``-a``/``--additional-files``,
            ``-r``/``--route-files``) join the backend's own, after them, as
            SUMO takes each option only once.
    """

    scenario_vehicles: str = "traffic_manager"
    scenario_pedestrians: str = "traffic_manager"
    tm_port: int = DEFAULT_TM_PORT
    vehicle_control: str = "physics"
    feedback_distance_m: float = 0.0
    resync_distance_m: float = 8.0
    traffic_light_authority: str = "carla"
    publish_walkers: bool = True
    pedestrian_crossings: bool = True
    cycle_on_sidewalks: bool = False
    curve_lateral_acceleration: Optional[float] = 3.0
    lateral_resolution_m: Optional[float] = 0.4
    lane_change_duration_s: Optional[float] = None
    step_length_s: Optional[float] = None
    net_path: Optional[str] = None
    route_path: Optional[str] = None
    ambient: AmbientTrafficConfig = field(default_factory=AmbientTrafficConfig)
    pedestrians: PedestrianConfig = field(default_factory=PedestrianConfig)
    bicycles: BicycleConfig = field(default_factory=BicycleConfig)
    warmup_s: float = 30.0
    spawn_radius_m: Optional[float] = None
    max_vehicles: Optional[int] = None
    mesoscopic: MesoscopicConfig = field(default_factory=MesoscopicConfig)
    blueprint: str = "vehicle.lincoln.mkz"
    binary: str = "sumo"
    use_libsumo: bool = True
    cache_dir: Optional[str] = None
    fcd_output: bool = False
    sumo_args: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # The switches, read strictly as the nested configs' are (#1757).
        self.publish_walkers = check_flag(
            "traffic.options.publish_walkers", self.publish_walkers
        )
        self.pedestrian_crossings = check_flag(
            "traffic.options.pedestrian_crossings", self.pedestrian_crossings
        )
        self.cycle_on_sidewalks = check_flag(
            "traffic.options.cycle_on_sidewalks", self.cycle_on_sidewalks
        )
        self.use_libsumo = check_flag("traffic.options.use_libsumo", self.use_libsumo)
        self.fcd_output = check_flag("traffic.options.fcd_output", self.fcd_output)
        if self.traffic_light_authority not in _LIGHT_AUTHORITIES:
            raise ValueError(
                "traffic.options.traffic_light_authority must be one of "
                f"{', '.join(_LIGHT_AUTHORITIES)} (got {shown(self.traffic_light_authority)})"
            )
        if self.vehicle_control not in _VEHICLE_CONTROLS:
            raise ValueError(
                "traffic.options.vehicle_control must be one of "
                f"{', '.join(_VEHICLE_CONTROLS)} (got {shown(self.vehicle_control)})"
            )
        check_port("traffic.options.tm_port", self.tm_port)
        # A section handed to the constructor directly is not read by
        # from_mapping: a null or a mapping there would fail later, in
        # describe() or prepare(), naming no key (#2174).
        if not isinstance(self.ambient, AmbientTrafficConfig):
            raise ValueError(
                "traffic.options.ambient must be an AmbientTrafficConfig "
                f"(got {self.ambient!r})"
            )
        if not isinstance(self.pedestrians, PedestrianConfig):
            raise ValueError(
                "traffic.options.pedestrians must be a PedestrianConfig "
                f"(got {self.pedestrians!r})"
            )
        if not isinstance(self.bicycles, BicycleConfig):
            raise ValueError(
                "traffic.options.bicycles must be a BicycleConfig "
                f"(got {self.bicycles!r})"
            )
        if not isinstance(self.mesoscopic, MesoscopicConfig):
            raise ValueError(
                "traffic.options.mesoscopic must be a MesoscopicConfig "
                f"(got {self.mesoscopic!r})"
            )
        check_text("traffic.options.net_path", self.net_path, optional=True)
        check_text("traffic.options.route_path", self.route_path, optional=True)
        check_file("traffic.options.net_path", self.net_path)
        check_file("traffic.options.route_path", self.route_path)
        check_text("traffic.options.blueprint", self.blueprint)
        check_text("traffic.options.binary", self.binary)
        check_text("traffic.options.cache_dir", self.cache_dir, optional=True)
        if self.net_path is None:
            # The network is converted into the cache, by netconvert: refused
            # now, not by SUMO's tools once CARLA is up (#3366).
            check_sumo_cache_dir(self.resolved_cache_dir())
        self.feedback_distance_m = _check_not_negative(
            "traffic.options.feedback_distance_m", self.feedback_distance_m
        )
        self.resync_distance_m = _check_positive_or_inf(
            "traffic.options.resync_distance_m", self.resync_distance_m
        )
        self.curve_lateral_acceleration = _check_positive_or_null(
            "traffic.options.curve_lateral_acceleration",
            self.curve_lateral_acceleration,
        )
        self.lateral_resolution_m = _check_positive_or_null(
            "traffic.options.lateral_resolution_m", self.lateral_resolution_m
        )
        self.lane_change_duration_s = _check_positive_or_null(
            "traffic.options.lane_change_duration_s", self.lane_change_duration_s
        )
        self.step_length_s = _check_positive_or_null(
            "traffic.options.step_length_s", self.step_length_s
        )
        # prepare() checks divisibility against the actual world tick.
        self.warmup_s = _check_not_negative("traffic.options.warmup_s", self.warmup_s)
        if not math.isfinite(self.warmup_s * 1e3):  # _warm_up's ticks, >= 1 ms
            raise ValueError(
                "traffic.options.warmup_s must be a finite number of 1 ms ticks "
                f"(got {shown(self.warmup_s)})"
            )
        self.spawn_radius_m = _check_positive_or_null(
            "traffic.options.spawn_radius_m", self.spawn_radius_m
        )
        _check_count("traffic.options.max_vehicles", self.max_vehicles)
        if (
            self.lane_change_duration_s is not None
            and self.lateral_resolution_m is not None
        ):
            raise ValueError(
                "traffic.options.lane_change_duration_s needs "
                "traffic.options.lateral_resolution_m: null: SUMO "
                "changes lanes either over a duration, in its lane-based model, "
                "or in its sublane model (the default), where "
                "max_lateral_speed_mps and max_lateral_accel (traffic.vehicles) "
                "say how fast"
            )
        if self.scenario_vehicles not in _SCENARIO_VEHICLE_DRIVERS:
            raise ValueError(
                "traffic.options.scenario_vehicles must be one of "
                f"{', '.join(_SCENARIO_VEHICLE_DRIVERS)} (got {shown(self.scenario_vehicles)})"
            )
        if self.scenario_pedestrians not in _SCENARIO_PEDESTRIAN_DRIVERS:
            raise ValueError(
                "traffic.options.scenario_pedestrians must be one of "
                f"{', '.join(_SCENARIO_PEDESTRIAN_DRIVERS)} "
                f"(got {shown(self.scenario_pedestrians)})"
            )

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "SumoBackendConfig":
        """Return a config built from a plain mapping (e.g. a Hydra node).

        ``ambient``, ``pedestrians``, ``bicycles`` and ``mesoscopic`` are
        mappings; an absent or null one is the default, while ``false``,
        ``0``, ``""`` or a list is refused, naming the key (#2174).
        """
        from ...utils.config import (  # noqa: PLC0415
            checked_options,
            checked_section,
            checked_str_list,
            null_as_default,
        )

        if "follow_visibility" in mapping:
            raise ValueError(
                "traffic.options.follow_visibility has moved to "
                "traffic.vehicles.follow_visibility, with the other vehicle "
                "parameters every backend shares (VehicleParameters)"
            )
        # A null setting that does not take null -- a section, `blueprint`,
        # `binary`, `tm_port` (`${oc.select:...,null}`) -- is its default.
        checked = null_as_default(cls, checked_options(cls, mapping))
        sections: dict[str, Any] = {
            "ambient": AmbientTrafficConfig.from_mapping,
            "pedestrians": PedestrianConfig.from_mapping,
            "bicycles": BicycleConfig.from_mapping,
            "mesoscopic": MesoscopicConfig.from_mapping,
        }
        for key, build in sections.items():
            section = checked_section(f"traffic.options.{key}", checked.get(key))
            if section is not None:
                checked[key] = build(section)
        if "sumo_args" in checked:
            # A string is refused, not split into characters (#1534).
            checked["sumo_args"] = checked_str_list(
                "traffic.options.sumo_args", checked["sumo_args"]
            )
        return cls(**checked)

    def resolved_cache_dir(self) -> Path:
        """The directory converted networks are cached in."""
        return resolve_cache_dir(self.cache_dir)


def default_cache_dir() -> Path:
    """Where converted networks are cached unless ``cache_dir`` says
    otherwise: one cache for every backend that converts the world's map."""
    return user_cache_dir() / "autoware_carla_scenario" / "sumo"
