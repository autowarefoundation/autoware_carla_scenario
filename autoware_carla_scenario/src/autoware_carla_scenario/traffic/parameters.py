"""How a run's traffic behaves, in words every traffic backend reads.

A backend's own options (:mod:`.config`, :mod:`.sumo.config`) say how the
simulator behind it is set up -- a port, a network, a step.  How its road
users behave is a different question, asked of every backend alike, and it
has three parameter spaces of its own:

* :class:`VehicleParameters`, ``traffic.vehicles``: how fast against the
  limit, how close behind the car ahead, whether drivers change lanes,
  whether they slow for what they cannot see;
* :class:`PedestrianParameters`, ``traffic.pedestrians``: how fast people
  walk, how close they keep, whether they cross on red;
* :class:`BicycleParameters`, ``traffic.bicycles``: how fast riders ride, how
  hard they brake, whether they ride through a red light.

Under ``traffic=sumo``::

    traffic:
      vehicles:
        speed_factor: {mean: 0.9, std: 0.1}
        reaction_time_s: {mean: 1.5, std: 0.3}
      pedestrians:
        walking_speed_mps: {mean: 1.2, std: 0.2}
      bicycles:
        max_speed_mps: {mean: 4.5, std: 0.8}

Every numeric parameter is a :class:`Spread` -- a mean and a standard
deviation -- and each road user draws its own value from it, a normal
distribution cut to the parameter's bounds (:data:`VEHICLE_BOUNDS`,
:data:`PEDESTRIAN_BOUNDS`, :data:`BICYCLE_BOUNDS`): a population of drivers,
not one driver copied.
A plain number -- in a config or a constructor -- is a spread of no width:
every road user takes that value.  An ODD bounds the mean and the
spread of each like any other attribute it samples
(:mod:`autoware_carla_scenario.odd.traffic_probes`).

Not every backend can do everything, and a parameter one cannot honour must not
be dropped in silence: a run that asked for drivers who react in 1.5 s and got
the TrafficManager's, which has no reaction time, is a run that tested
something other than what it says.  So each field names the backends that
support it (:data:`VEHICLE_PARAMETER_BACKENDS`,
:data:`PEDESTRIAN_PARAMETER_BACKENDS`, :data:`BICYCLE_PARAMETER_BACKENDS`),
each backend names the fields it
supports (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.supported_vehicle_parameters`,
:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.supported_pedestrian_parameters`),
and a field set for a backend that does not support it is an error before the
run starts.  A field left at ``None`` is the backend's own default.

========================== ======================== =============================
``traffic.vehicles``       ``traffic_manager``      ``sumo``
========================== ======================== =============================
``speed_factor``           per-vehicle speed diff.  each vehicle's ``speedFactor``
``min_gap_m``              distance to leader       ``minGap``
``lane_changes``           ``auto_lane_change``     lane-change mode
``ignore_lights``          per vehicle              --
``ignore_signs``           per vehicle              --
``ignore_vehicles``        per vehicle              --
``ignore_walkers``         per vehicle              --
``random_lane_changes``    per vehicle              --
``accel``                  --                       ``accel``
``decel``                  --                       ``decel``
``reaction_time_s``        --                       ``tau``
``imperfection``           --                       ``sigma``
``max_lateral_speed_mps``  --                       ``maxSpeedLat``
``max_lateral_accel``      --                       ``lcAccelLat`` (sublane)
``follow_visibility``      held to sight (opt-in)   held to sight
========================== ======================== =============================

========================== ====================== =============================
``traffic.pedestrians``    ``traffic_manager``    ``sumo``
========================== ====================== =============================
``walking_speed_mps``      --                     ``maxSpeed``
``min_gap_m``              --                     ``minGap``
``red_light_violation_s``  --                     ``jmDriveAfterRedTime``
========================== ====================== =============================

The TrafficManager drives no pedestrians: a scenario's own walk as the
scenario steers them, and it has no pedestrian traffic of its own.

========================== ====================== =============================
``traffic.bicycles``       ``traffic_manager``    ``sumo``
========================== ====================== =============================
``max_speed_mps``          --                     ``desiredMaxSpeed``
``accel``                  --                     ``accel``
``decel``                  --                     ``decel``
``min_gap_m``              --                     ``minGap``
``reaction_time_s``        --                     ``tau``
``imperfection``           --                     ``sigma``
``max_lateral_speed_mps``  --                     ``maxSpeedLat``
``red_light_violation_s``  --                     ``jmDriveAfterRedTime``
========================== ====================== =============================

Only SUMO simulates bicycles: the TrafficManager drives a bicycle blueprint
as it drives a car.

The visibility (:mod:`autoware_carla_scenario.visibility`) is a vehicle
parameter: ``follow_visibility`` holds the traffic to the speed it stops from
within what its drivers see, with ``reaction_time_s`` and ``decel`` as the
reaction and the braking that speed is worked out from (SUMO's default car's
for the TrafficManager, which has neither).

Like :mod:`.config`, this module imports nothing heavier than the standard
library, so the config layer and the editor can name it.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Union

from ..config_flags import check_flag
from ..number_settings import is_finite
from ..value_text import shown

__all__ = [
    "BICYCLE_BOUNDS",
    "BICYCLE_PARAMETER_BACKENDS",
    "BicycleParameters",
    "PEDESTRIAN_BOUNDS",
    "PEDESTRIAN_PARAMETER_BACKENDS",
    "Spread",
    "SpreadOrValue",
    "as_spread",
    "VEHICLE_BOUNDS",
    "record_run_parameters",
    "run_bicycle_parameters",
    "run_parameters",
    "PedestrianParameters",
    "TrafficParameterError",
    "VEHICLE_PARAMETER_BACKENDS",
    "VehicleParameters",
]

#: Each vehicle parameter, and the built-in backends that support it.  A
#: built-in backend's support is read off it; a third-party backend states its
#: own (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.supported_vehicle_parameters`).
#: This table is what an error names as the alternatives.
VEHICLE_PARAMETER_BACKENDS: dict[str, list[str]] = {
    "speed_factor": ["traffic_manager", "sumo"],
    "min_gap_m": ["traffic_manager", "sumo"],
    "lane_changes": ["traffic_manager", "sumo"],
    "ignore_lights": ["traffic_manager"],
    "ignore_signs": ["traffic_manager"],
    "ignore_vehicles": ["traffic_manager"],
    "ignore_walkers": ["traffic_manager"],
    "random_lane_changes": ["traffic_manager"],
    "accel": ["sumo"],
    "decel": ["sumo"],
    "reaction_time_s": ["sumo"],
    "imperfection": ["sumo"],
    "max_lateral_speed_mps": ["sumo"],
    "max_lateral_accel": ["sumo"],
    "follow_visibility": ["traffic_manager", "sumo"],
}

#: The same for each pedestrian parameter.  Only SUMO simulates pedestrian
#: traffic: the TrafficManager drives vehicles alone.
PEDESTRIAN_PARAMETER_BACKENDS: dict[str, list[str]] = {
    "walking_speed_mps": ["sumo"],
    "min_gap_m": ["sumo"],
    "red_light_violation_s": ["sumo"],
}

#: The same for each bicycle parameter.  Only SUMO simulates bicycles.
BICYCLE_PARAMETER_BACKENDS: dict[str, list[str]] = {
    "max_speed_mps": ["sumo"],
    "accel": ["sumo"],
    "decel": ["sumo"],
    "min_gap_m": ["sumo"],
    "reaction_time_s": ["sumo"],
    "imperfection": ["sumo"],
    "max_lateral_speed_mps": ["sumo"],
    "red_light_violation_s": ["sumo"],
}


class TrafficParameterError(ValueError):
    """A traffic parameter was set for a backend that cannot honour it."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


def check_supported(
    node: str,
    backend: str,
    set_fields: list[str],
    supported: set[str],
    table: dict[str, list[str]],
    during_run: bool = False,
    before_run: Optional[set[str]] = None,
    requirements: Optional[dict[str, str]] = None,
) -> None:
    """Refuse every field of *set_fields* that *backend* does not support.

    Args:
        node: The config node the fields are under (``traffic.vehicles``).
        backend: The backend's name, for the message.
        set_fields: The fields that are set.
        supported: The fields the backend supports.
        table: Each field and the built-in backends that support it.
        during_run: Whether the fields are to change during a run (a
            :class:`~autoware_carla_scenario.TrafficParametersAction`), which
            the message says, as *supported* is then what the backend can
            change then.
        before_run: With *during_run*, the fields the backend supports in its
            config, before the run: such a field is refused as one to set
            there instead.
        requirements: The fields the backend would support with an option
            set that is not, and what to set
            (:meth:`~autoware_carla_scenario.traffic.base.TrafficBackend.parameter_requirements`).

    Raises:
        TrafficParameterError: Naming each unsupported field and the backends
            it can be used with.
    """
    problems: list[str] = []
    for name in set_fields:
        if name in supported:
            continue
        if before_run is not None and name in before_run:
            problems.append(
                f"{node}.{name} can only be set before the run, in its config"
            )
            continue
        if requirements is not None and name in requirements:
            problems.append(f"{node}.{name} needs {requirements[name]}")
            continue
        others = table.get(name, [])
        if others:
            where = " or ".join(f"'{b}'" for b in others)
            plural = "s" if len(others) > 1 else ""
            problems.append(
                f"{node}.{name} can only be used with the {where} backend{plural}"
            )
        else:
            problems.append(f"{node}.{name} is supported by no built-in backend")
    if problems:
        what = "cannot change during a run:" if during_run else "does not support"
        raise TrafficParameterError(
            f"The '{backend}' traffic backend {what} "
            + "; ".join(problems)
            + ". Leave the field unset (null) or select a backend that "
            "supports it."
        )


#: The values a numeric parameter may take, ``(low, high)``: what a value is
#: checked against, and what each draw from its spread is cut to.
INF = float("inf")
VEHICLE_BOUNDS: dict[str, tuple[float, float]] = {
    "speed_factor": (0.05, INF),
    "min_gap_m": (0.0, INF),
    "ignore_lights": (0.0, 1.0),
    "ignore_signs": (0.0, 1.0),
    "ignore_vehicles": (0.0, 1.0),
    "ignore_walkers": (0.0, 1.0),
    "random_lane_changes": (0.0, 1.0),
    "accel": (0.05, INF),
    "decel": (0.05, INF),
    "reaction_time_s": (0.0, INF),
    "imperfection": (0.0, 1.0),
    "max_lateral_speed_mps": (0.05, INF),
    "max_lateral_accel": (0.05, INF),
}
PEDESTRIAN_BOUNDS: dict[str, tuple[float, float]] = {
    "walking_speed_mps": (0.05, INF),
    "min_gap_m": (0.0, INF),
    "red_light_violation_s": (0.0, INF),
}
BICYCLE_BOUNDS: dict[str, tuple[float, float]] = {
    "max_speed_mps": (0.5, INF),
    "accel": (0.05, INF),
    "decel": (0.05, INF),
    "min_gap_m": (0.0, INF),
    "reaction_time_s": (0.0, INF),
    "imperfection": (0.0, 1.0),
    "max_lateral_speed_mps": (0.05, INF),
    "red_light_violation_s": (0.0, INF),
}

#: How many draws a spread tries for one inside its bounds before it settles
#: for its mean.
_DRAW_TRIES = 32


@dataclass(frozen=True)
class Spread:
    """A numeric parameter as each road user draws it: a normal distribution
    of *mean* and standard deviation *std*, cut to the parameter's bounds.

    ``std`` 0 (the default) gives every road user *mean*.
    """

    mean: float
    std: float = 0.0

    def __post_init__(self) -> None:
        # A bool is no number, though float() reads true as 1: ``{mean: true}``
        # would otherwise be a spread of 1.
        if isinstance(self.mean, bool) or isinstance(self.std, bool):
            raise ValueError(
                f"a spread's mean and std must be numbers, not bools "
                f"(got mean {self.mean!r}, std {self.std!r})"
            )
        # Finite: an infinite std draws infinite values, which an
        # unbounded parameter's bounds would let through; and an int too big
        # for a float (10**400) is refused as an infinity is (#4576).
        if not (is_finite(self.std) and self.std >= 0.0):
            raise ValueError(
                f"a spread's std must be finite and not negative (got {shown(self.std)})"
            )

    def draw(self, rng: random.Random, bounds: tuple[float, float]) -> float:
        """One road user's value: from the normal distribution, cut to
        *bounds* by drawing again (a truncated normal); the mean when the
        bounds keep refusing."""
        low, high = bounds
        if self.std > 0.0:
            for _ in range(_DRAW_TRIES):
                value = rng.gauss(self.mean, self.std)
                # A std near the float maximum draws an infinity now and
                # then, which an unbounded parameter's bounds let through
                # (#3289).
                if math.isfinite(value) and low <= value <= high:
                    return value
        return min(max(self.mean, low), high)

    def describe(self) -> dict[str, float]:
        """``{"mean": ..., "std": ...}``, for a result record."""
        return {"mean": self.mean, "std": self.std}


#: A numeric traffic parameter as given: a :class:`Spread`, or a plain number,
#: which every road user takes as it is (a spread of no width).
SpreadOrValue = Union[Spread, float]


def as_spread(value: Optional[SpreadOrValue]) -> Optional[Spread]:
    """*value* as a :class:`Spread`: a number is a spread of no width.

    Raises:
        ValueError: If *value* is a bool, which ``float()`` would read as 0
            or 1.
    """
    if value is None:
        return None
    if isinstance(value, Spread):
        return value
    if isinstance(value, bool):
        raise ValueError(f"a spread must be a number, not a bool (got {value!r})")
    return Spread(float(value))


def _named_spread(name: str, value: Optional[SpreadOrValue]) -> Optional[Spread]:
    """:func:`as_spread` of the field *name*, whose error names it."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not a bool (got {value!r})")
    return as_spread(value)


def _checked_bool(name: str, value: Optional[bool]) -> Optional[bool]:
    """The bool field *name* as a real bool: ``None`` stays ``None``, and
    anything else is read as every config switch is
    (:func:`~autoware_carla_scenario.config_flags.check_flag`): a bool is
    itself, ``"no"``, ``" Off "`` or ``0`` is false, ``"yes"`` or ``1`` true.

    A backend reads the field as a bool (the TrafficManager by ``bool()`` or
    ``is True``, SUMO by its truth), so ``"no"`` or ``"off"`` kept as a string
    would read as true under one and false under the other.

    Raises:
        ValueError: naming *name*, for anything else (``"enabled"``, ``2``,
            ``0.5``, a list).
    """
    if value is None:
        return None
    return check_flag(name, value)


def _bounds_error(
    key: str, mean: float, bounds: tuple[float, float], written: str
) -> Optional[str]:
    """Why a spread of *mean* cannot be the parameter *key* (its full key,
    ``traffic.vehicles.min_gap_m``), showing it as *written*; ``None`` when
    it can."""
    low, high = bounds
    # Finite as well: an INF high bound means "no upper limit", not that an
    # infinite value is one a backend can use.
    if not math.isfinite(mean):
        return f"{key} must be finite (got {written})"
    if not low <= mean <= high:
        return f"{key} must be within [{low:g}, {high:g}] (got {written})"
    return None


def _check(
    node: str,
    name: str,
    value: Optional[Spread],
    bounds: dict[str, tuple[float, float]],
) -> None:
    """Refuse *value* for the field *name* under *node* (``traffic.vehicles``)
    outside its *bounds*, naming the full key."""
    if value is None:
        return
    problem = _bounds_error(
        f"{node}.{name}", value.mean, bounds[name], f"a mean of {value.mean!r}"
    )
    if problem is not None:
        raise ValueError(problem)


def _number_of(name: str, value: Any) -> float:
    """A config value as a float; a bool (which ``float()`` reads as 0 or 1)
    or anything not a number refused, naming *name*."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not a bool (got {value!r})")
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number (got {value!r})") from None
    except OverflowError:
        # An int too big for a float (10**400), which repr() may refuse (#1652).
        raise ValueError(f"{name} must be a number (got {shown(value)})") from None


def _spread_of(
    name: str, value: Any, bounds: Optional[tuple[float, float]] = None
) -> Optional[Spread]:
    """A config value as a :class:`Spread`: a number is a spread of no width;
    ``{mean, std}`` is one; ``{mean: null}`` (what the Hydra groups declare)
    or ``null`` is none.  A bool is no number, alone or as the mean or std.

    An error names the full key -- *name*, or its ``.mean`` or ``.std`` --
    and shows the value as it was written (``'-1'``, not ``-1.0``), checked
    against *bounds* when given."""
    if value is None or isinstance(value, Spread):
        return value
    if isinstance(value, Mapping):
        unknown = sorted(set(value) - {"mean", "std"})
        if unknown:
            raise ValueError(f"{name}: unknown key(s) {unknown}; expected mean and std")
        mean = value.get("mean")
        std = value.get("std")
        if mean is None:
            if std is not None:
                raise ValueError(f"{name}: a std needs a mean")
            return None
        mean_key = f"{name}.mean"
        number = _number_of(mean_key, mean)
        width = 0.0
        if std is not None:
            width = _number_of(f"{name}.std", std)
            if not (math.isfinite(width) and width >= 0.0):
                raise ValueError(
                    f"{name}.std must be finite and not negative (got {shown(std)})"
                )
        if bounds is not None:
            problem = _bounds_error(mean_key, number, bounds, shown(mean))
            if problem is not None:
                raise ValueError(problem)
        return Spread(number, width)
    number = _number_of(name, value)
    if bounds is not None:
        problem = _bounds_error(name, number, bounds, shown(value))
        if problem is not None:
            raise ValueError(problem)
    return Spread(number)


def _spreads_from(
    cls: type,
    mapping: Mapping[str, Any],
    numeric: dict[str, tuple[float, float]],
    node: str,
) -> dict[str, Any]:
    """*mapping*'s fields for *cls*: each numeric one a :class:`Spread`, the
    rest (a bool field) as given, for the constructor to check; an error
    names the field under *node* (``traffic.vehicles``)."""
    from ..utils.config import checked_options  # noqa: PLC0415

    checked = checked_options(cls, mapping)
    return {
        key: _spread_of(f"{node}.{key}", value, numeric[key])
        if key in numeric
        else value
        for key, value in checked.items()
    }


def _described(value: Any) -> Any:
    return value.describe() if isinstance(value, Spread) else value


@dataclass(init=False)
class VehicleParameters:
    """How the vehicles a traffic backend drives behave (``traffic.vehicles``).

    Every field is optional: ``None`` leaves the backend's own default.  Which
    backend supports which field is :data:`VEHICLE_PARAMETER_BACKENDS`.  Each
    numeric field is a :class:`Spread`: every vehicle draws its own value from
    it (a truncated normal, cut to :data:`VEHICLE_BOUNDS`), so a spread of no
    width gives all of them the same.

    Attributes:
        speed_factor: Desired speed as a multiple of the speed limit (1.0: at
            the limit, 0.8: 20 % under it).  TrafficManager: the vehicle's
            speed difference.  The one given last wins between it and a speed
            a scenario sets (``SetSpeedAction``), but no draw of this lifts or
            replaces a background vehicle's spawn speed: under the
            TrafficManager (and ``hybrid``) that is its exact speed, kept
            whatever is drawn and whatever the road's limit.  SUMO: the
            vehicle's speed factor, under the spawn speed as a cap
            (``setMaxSpeed``).
        min_gap_m: Gap kept to the vehicle ahead when standing, metres.
        lane_changes: Whether vehicles change lanes of their own accord (to
            overtake, to keep right).  ``False`` under SUMO still lets a
            vehicle change to a lane its route needs.
        ignore_lights: Probability (0-1) that a vehicle runs a red light.
        ignore_signs: Probability (0-1) that a vehicle ignores a stop sign.
        ignore_vehicles: Probability (0-1) that a vehicle ignores the vehicles
            in its way.
        ignore_walkers: Probability (0-1) that a vehicle ignores pedestrians.
        random_lane_changes: Probability (0-1), per step, that a vehicle
            changes lane to either side for no reason.
        accel: Acceleration, m/s².
        decel: Braking a driver uses, m/s²; also what ``follow_visibility``
            works the speed out from.
        reaction_time_s: Reaction time, seconds (SUMO's ``tau``, which also
            sets the time headway kept); also what ``follow_visibility`` works
            the speed out from.
        imperfection: Driver imperfection, 0 (perfect) to 1 (SUMO's
            ``sigma``).
        max_lateral_speed_mps: The fastest a vehicle moves sideways, m/s
            (SUMO's ``maxSpeedLat``; 1.0 by default): a lane change takes at
            least a lane's width over this, whatever
            ``traffic.options.lane_change_duration_s`` says.
        max_lateral_accel: The hardest a vehicle accelerates sideways, m/s²
            (SUMO's ``lcAccelLat``; 1.0 by default).  Only SUMO's sublane
            model, its default, has one: it is refused with
            ``traffic.options.lateral_resolution_m: null``.
        follow_visibility: Hold the backend's own traffic to the speed it stops
            from within what its drivers see, once the run's weather says how
            far that is (:mod:`autoware_carla_scenario.visibility`, set by the
            ``EnvironmentAction``), and give it its own speed back when the
            weather lifts.  The SUMO backend does so by
            default; the TrafficManager only when it is ``true``, holding
            each vehicle under its road's speed limit.
    """

    speed_factor: Optional[Spread] = None
    min_gap_m: Optional[Spread] = None
    lane_changes: Optional[bool] = None
    ignore_lights: Optional[Spread] = None
    ignore_signs: Optional[Spread] = None
    ignore_vehicles: Optional[Spread] = None
    ignore_walkers: Optional[Spread] = None
    random_lane_changes: Optional[Spread] = None
    accel: Optional[Spread] = None
    decel: Optional[Spread] = None
    reaction_time_s: Optional[Spread] = None
    imperfection: Optional[Spread] = None
    max_lateral_speed_mps: Optional[Spread] = None
    max_lateral_accel: Optional[Spread] = None
    follow_visibility: Optional[bool] = None

    def __init__(
        self,
        speed_factor: Optional[SpreadOrValue] = None,
        min_gap_m: Optional[SpreadOrValue] = None,
        lane_changes: Optional[bool] = None,
        ignore_lights: Optional[SpreadOrValue] = None,
        ignore_signs: Optional[SpreadOrValue] = None,
        ignore_vehicles: Optional[SpreadOrValue] = None,
        ignore_walkers: Optional[SpreadOrValue] = None,
        random_lane_changes: Optional[SpreadOrValue] = None,
        accel: Optional[SpreadOrValue] = None,
        decel: Optional[SpreadOrValue] = None,
        reaction_time_s: Optional[SpreadOrValue] = None,
        imperfection: Optional[SpreadOrValue] = None,
        max_lateral_speed_mps: Optional[SpreadOrValue] = None,
        max_lateral_accel: Optional[SpreadOrValue] = None,
        follow_visibility: Optional[bool] = None,
    ) -> None:
        # Written out rather than generated, to take a plain number as well as
        # a spread (as_spread) and keep the fields themselves spreads.
        self.speed_factor = _named_spread("traffic.vehicles.speed_factor", speed_factor)
        self.min_gap_m = _named_spread("traffic.vehicles.min_gap_m", min_gap_m)
        self.lane_changes = _checked_bool("traffic.vehicles.lane_changes", lane_changes)
        self.ignore_lights = _named_spread(
            "traffic.vehicles.ignore_lights", ignore_lights
        )
        self.ignore_signs = _named_spread("traffic.vehicles.ignore_signs", ignore_signs)
        self.ignore_vehicles = _named_spread(
            "traffic.vehicles.ignore_vehicles", ignore_vehicles
        )
        self.ignore_walkers = _named_spread(
            "traffic.vehicles.ignore_walkers", ignore_walkers
        )
        self.random_lane_changes = _named_spread(
            "traffic.vehicles.random_lane_changes", random_lane_changes
        )
        self.accel = _named_spread("traffic.vehicles.accel", accel)
        self.decel = _named_spread("traffic.vehicles.decel", decel)
        self.reaction_time_s = _named_spread(
            "traffic.vehicles.reaction_time_s", reaction_time_s
        )
        self.imperfection = _named_spread("traffic.vehicles.imperfection", imperfection)
        self.max_lateral_speed_mps = _named_spread(
            "traffic.vehicles.max_lateral_speed_mps", max_lateral_speed_mps
        )
        self.max_lateral_accel = _named_spread(
            "traffic.vehicles.max_lateral_accel", max_lateral_accel
        )
        self.follow_visibility = _checked_bool(
            "traffic.vehicles.follow_visibility", follow_visibility
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        _check("traffic.vehicles", "speed_factor", self.speed_factor, VEHICLE_BOUNDS)
        _check("traffic.vehicles", "min_gap_m", self.min_gap_m, VEHICLE_BOUNDS)
        _check("traffic.vehicles", "ignore_lights", self.ignore_lights, VEHICLE_BOUNDS)
        _check("traffic.vehicles", "ignore_signs", self.ignore_signs, VEHICLE_BOUNDS)
        _check(
            "traffic.vehicles", "ignore_vehicles", self.ignore_vehicles, VEHICLE_BOUNDS
        )
        _check(
            "traffic.vehicles", "ignore_walkers", self.ignore_walkers, VEHICLE_BOUNDS
        )
        _check(
            "traffic.vehicles",
            "random_lane_changes",
            self.random_lane_changes,
            VEHICLE_BOUNDS,
        )
        _check("traffic.vehicles", "accel", self.accel, VEHICLE_BOUNDS)
        _check("traffic.vehicles", "decel", self.decel, VEHICLE_BOUNDS)
        _check(
            "traffic.vehicles", "reaction_time_s", self.reaction_time_s, VEHICLE_BOUNDS
        )
        _check("traffic.vehicles", "imperfection", self.imperfection, VEHICLE_BOUNDS)
        _check(
            "traffic.vehicles",
            "max_lateral_speed_mps",
            self.max_lateral_speed_mps,
            VEHICLE_BOUNDS,
        )
        _check(
            "traffic.vehicles",
            "max_lateral_accel",
            self.max_lateral_accel,
            VEHICLE_BOUNDS,
        )

    def set_fields(self) -> list[str]:
        """The names of the fields that are not ``None``, in declared order."""
        values: list[tuple[str, bool]] = [
            ("speed_factor", self.speed_factor is not None),
            ("min_gap_m", self.min_gap_m is not None),
            ("lane_changes", self.lane_changes is not None),
            ("ignore_lights", self.ignore_lights is not None),
            ("ignore_signs", self.ignore_signs is not None),
            ("ignore_vehicles", self.ignore_vehicles is not None),
            ("ignore_walkers", self.ignore_walkers is not None),
            ("random_lane_changes", self.random_lane_changes is not None),
            ("accel", self.accel is not None),
            ("decel", self.decel is not None),
            ("reaction_time_s", self.reaction_time_s is not None),
            ("imperfection", self.imperfection is not None),
            ("max_lateral_speed_mps", self.max_lateral_speed_mps is not None),
            ("max_lateral_accel", self.max_lateral_accel is not None),
            ("follow_visibility", self.follow_visibility is not None),
        ]
        return [name for name, is_set in values if is_set]

    def check_supported(
        self,
        backend: str,
        supported: set[str],
        requirements: Optional[dict[str, str]] = None,
    ) -> None:
        """Refuse every field set here that *backend* does not support
        (:func:`check_supported`, under ``traffic.vehicles``)."""
        check_supported(
            "traffic.vehicles",
            backend,
            self.set_fields(),
            supported,
            VEHICLE_PARAMETER_BACKENDS,
            requirements=requirements,
        )

    def restricted_to(self, supported: set[str]) -> "VehicleParameters":
        """These parameters with every field outside *supported* unset.

        For a backend that hands part of its traffic to another (the SUMO
        backend's scenario vehicles, driven by the TrafficManager): what that
        one can honour of them.
        """
        return VehicleParameters(
            speed_factor=self.speed_factor if "speed_factor" in supported else None,
            min_gap_m=self.min_gap_m if "min_gap_m" in supported else None,
            lane_changes=self.lane_changes if "lane_changes" in supported else None,
            ignore_lights=self.ignore_lights if "ignore_lights" in supported else None,
            ignore_signs=self.ignore_signs if "ignore_signs" in supported else None,
            ignore_vehicles=(
                self.ignore_vehicles if "ignore_vehicles" in supported else None
            ),
            ignore_walkers=(
                self.ignore_walkers if "ignore_walkers" in supported else None
            ),
            random_lane_changes=(
                self.random_lane_changes if "random_lane_changes" in supported else None
            ),
            accel=self.accel if "accel" in supported else None,
            decel=self.decel if "decel" in supported else None,
            reaction_time_s=(
                self.reaction_time_s if "reaction_time_s" in supported else None
            ),
            imperfection=self.imperfection if "imperfection" in supported else None,
            max_lateral_speed_mps=(
                self.max_lateral_speed_mps
                if "max_lateral_speed_mps" in supported
                else None
            ),
            max_lateral_accel=(
                self.max_lateral_accel if "max_lateral_accel" in supported else None
            ),
            follow_visibility=(
                self.follow_visibility if "follow_visibility" in supported else None
            ),
        )

    def overridden_by(self, overrides: "VehicleParameters") -> "VehicleParameters":
        """These parameters with every field *overrides* sets replaced by its
        value; the rest kept (a :class:`~autoware_carla_scenario.TrafficParametersAction`)."""
        return VehicleParameters(
            speed_factor=(
                overrides.speed_factor
                if overrides.speed_factor is not None
                else self.speed_factor
            ),
            min_gap_m=(
                overrides.min_gap_m
                if overrides.min_gap_m is not None
                else self.min_gap_m
            ),
            lane_changes=(
                overrides.lane_changes
                if overrides.lane_changes is not None
                else self.lane_changes
            ),
            ignore_lights=(
                overrides.ignore_lights
                if overrides.ignore_lights is not None
                else self.ignore_lights
            ),
            ignore_signs=(
                overrides.ignore_signs
                if overrides.ignore_signs is not None
                else self.ignore_signs
            ),
            ignore_vehicles=(
                overrides.ignore_vehicles
                if overrides.ignore_vehicles is not None
                else self.ignore_vehicles
            ),
            ignore_walkers=(
                overrides.ignore_walkers
                if overrides.ignore_walkers is not None
                else self.ignore_walkers
            ),
            random_lane_changes=(
                overrides.random_lane_changes
                if overrides.random_lane_changes is not None
                else self.random_lane_changes
            ),
            accel=(overrides.accel if overrides.accel is not None else self.accel),
            decel=(overrides.decel if overrides.decel is not None else self.decel),
            reaction_time_s=(
                overrides.reaction_time_s
                if overrides.reaction_time_s is not None
                else self.reaction_time_s
            ),
            imperfection=(
                overrides.imperfection
                if overrides.imperfection is not None
                else self.imperfection
            ),
            max_lateral_speed_mps=(
                overrides.max_lateral_speed_mps
                if overrides.max_lateral_speed_mps is not None
                else self.max_lateral_speed_mps
            ),
            max_lateral_accel=(
                overrides.max_lateral_accel
                if overrides.max_lateral_accel is not None
                else self.max_lateral_accel
            ),
            follow_visibility=(
                overrides.follow_visibility
                if overrides.follow_visibility is not None
                else self.follow_visibility
            ),
        )

    def describe(self) -> dict[str, Any]:
        """The fields that are set, for a run's result record: a spread as
        ``{"mean": ..., "std": ...}``."""
        values: dict[str, Any] = {
            "speed_factor": self.speed_factor,
            "min_gap_m": self.min_gap_m,
            "lane_changes": self.lane_changes,
            "ignore_lights": self.ignore_lights,
            "ignore_signs": self.ignore_signs,
            "ignore_vehicles": self.ignore_vehicles,
            "ignore_walkers": self.ignore_walkers,
            "random_lane_changes": self.random_lane_changes,
            "accel": self.accel,
            "decel": self.decel,
            "reaction_time_s": self.reaction_time_s,
            "imperfection": self.imperfection,
            "max_lateral_speed_mps": self.max_lateral_speed_mps,
            "max_lateral_accel": self.max_lateral_accel,
            "follow_visibility": self.follow_visibility,
        }
        return {
            name: _described(value)
            for name, value in values.items()
            if value is not None
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "VehicleParameters":
        """Return parameters built from a plain mapping (e.g. a Hydra node):
        a numeric field is a number or ``{mean, std}``."""
        return cls(**_spreads_from(cls, mapping, VEHICLE_BOUNDS, "traffic.vehicles"))


@dataclass(init=False)
class PedestrianParameters:
    """How the pedestrians a traffic backend simulates behave
    (``traffic.pedestrians``).

    Every field is optional: ``None`` leaves the backend's own default.  Which
    backend supports which field is :data:`PEDESTRIAN_PARAMETER_BACKENDS`.
    Each field is a :class:`Spread`: every pedestrian draws its own value
    from it (cut to :data:`PEDESTRIAN_BOUNDS`).

    Attributes:
        walking_speed_mps: The speed people walk at, m/s (SUMO's
            ``maxSpeed``; 1.39 by default, with SUMO's own spread of 0.1).
        min_gap_m: Gap kept to the person ahead, metres (SUMO's ``minGap``;
            0.25 by default).
        red_light_violation_s: Walk onto a crossing whose light has been red
            for less than this, seconds (SUMO's ``jmDriveAfterRedTime``): a
            large value has people cross on red whenever the way is free.
            ``None``: they wait for green.
    """

    walking_speed_mps: Optional[Spread] = None
    min_gap_m: Optional[Spread] = None
    red_light_violation_s: Optional[Spread] = None

    def __init__(
        self,
        walking_speed_mps: Optional[SpreadOrValue] = None,
        min_gap_m: Optional[SpreadOrValue] = None,
        red_light_violation_s: Optional[SpreadOrValue] = None,
    ) -> None:
        # Written out rather than generated, to take a plain number as well as
        # a spread (as_spread) and keep the fields themselves spreads.
        self.walking_speed_mps = _named_spread(
            "traffic.pedestrians.walking_speed_mps", walking_speed_mps
        )
        self.min_gap_m = _named_spread("traffic.pedestrians.min_gap_m", min_gap_m)
        self.red_light_violation_s = _named_spread(
            "traffic.pedestrians.red_light_violation_s", red_light_violation_s
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        _check(
            "traffic.pedestrians",
            "walking_speed_mps",
            self.walking_speed_mps,
            PEDESTRIAN_BOUNDS,
        )
        _check("traffic.pedestrians", "min_gap_m", self.min_gap_m, PEDESTRIAN_BOUNDS)
        _check(
            "traffic.pedestrians",
            "red_light_violation_s",
            self.red_light_violation_s,
            PEDESTRIAN_BOUNDS,
        )

    def set_fields(self) -> list[str]:
        """The names of the fields that are not ``None``, in declared order."""
        values: list[tuple[str, bool]] = [
            ("walking_speed_mps", self.walking_speed_mps is not None),
            ("min_gap_m", self.min_gap_m is not None),
            ("red_light_violation_s", self.red_light_violation_s is not None),
        ]
        return [name for name, is_set in values if is_set]

    def check_supported(self, backend: str, supported: set[str]) -> None:
        """Refuse every field set here that *backend* does not support
        (:func:`check_supported`, under ``traffic.pedestrians``)."""
        check_supported(
            "traffic.pedestrians",
            backend,
            self.set_fields(),
            supported,
            PEDESTRIAN_PARAMETER_BACKENDS,
        )

    def overridden_by(
        self, overrides: "PedestrianParameters"
    ) -> "PedestrianParameters":
        """These parameters with every field *overrides* sets replaced by its
        value; the rest kept (a :class:`~autoware_carla_scenario.TrafficParametersAction`)."""
        return PedestrianParameters(
            walking_speed_mps=(
                overrides.walking_speed_mps
                if overrides.walking_speed_mps is not None
                else self.walking_speed_mps
            ),
            min_gap_m=(
                overrides.min_gap_m
                if overrides.min_gap_m is not None
                else self.min_gap_m
            ),
            red_light_violation_s=(
                overrides.red_light_violation_s
                if overrides.red_light_violation_s is not None
                else self.red_light_violation_s
            ),
        )

    def describe(self) -> dict[str, Any]:
        """The fields that are set, for a run's result record."""
        values: list[tuple[str, Optional[Spread]]] = [
            ("walking_speed_mps", self.walking_speed_mps),
            ("min_gap_m", self.min_gap_m),
            ("red_light_violation_s", self.red_light_violation_s),
        ]
        return {name: value.describe() for name, value in values if value is not None}

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PedestrianParameters":
        """Return parameters built from a plain mapping (e.g. a Hydra node):
        each field is a number or ``{mean, std}``."""
        return cls(
            **_spreads_from(cls, mapping, PEDESTRIAN_BOUNDS, "traffic.pedestrians")
        )


@dataclass(init=False)
class BicycleParameters:
    """How the bicycles a traffic backend simulates ride (``traffic.bicycles``).

    Every field is optional: ``None`` leaves the backend's own default.  Which
    backend supports which field is :data:`BICYCLE_PARAMETER_BACKENDS`.  Each
    field is a :class:`Spread`: every rider draws its own value from it (cut
    to :data:`BICYCLE_BOUNDS`).  The vehicle parameters
    (:class:`VehicleParameters`) are a driver's, not a rider's, and do not
    reach a bicycle.

    Attributes:
        max_speed_mps: The speed a rider rides at on a free road, m/s
            (SUMO's ``desiredMaxSpeed``, and ``maxSpeed`` with it; 20 km/h,
            5.56 m/s, with SUMO's own spread of 0.1, by default).
        accel: Acceleration, m/s² (SUMO's ``accel``; 1.2 by default).
        decel: Braking, m/s² (SUMO's ``decel``; 3 by default).
        min_gap_m: Gap kept to the one ahead when standing, metres (SUMO's
            ``minGap``; 0.5 by default).
        reaction_time_s: Reaction time, seconds (SUMO's ``tau``; 1 by
            default).
        imperfection: Rider imperfection, 0-1 (SUMO's ``sigma``; 0.5 by
            default).
        max_lateral_speed_mps: Most lateral speed, m/s (SUMO's
            ``maxSpeedLat``; 1 by default): with the sublane model, how
            quickly a rider moves across its lane and round the one ahead.
        red_light_violation_s: Ride on through a light that has been red for
            less than this, seconds (SUMO's ``jmDriveAfterRedTime``).
            ``None``: riders stop at red.
    """

    max_speed_mps: Optional[Spread] = None
    accel: Optional[Spread] = None
    decel: Optional[Spread] = None
    min_gap_m: Optional[Spread] = None
    reaction_time_s: Optional[Spread] = None
    imperfection: Optional[Spread] = None
    max_lateral_speed_mps: Optional[Spread] = None
    red_light_violation_s: Optional[Spread] = None

    def __init__(
        self,
        max_speed_mps: Optional[SpreadOrValue] = None,
        accel: Optional[SpreadOrValue] = None,
        decel: Optional[SpreadOrValue] = None,
        min_gap_m: Optional[SpreadOrValue] = None,
        reaction_time_s: Optional[SpreadOrValue] = None,
        imperfection: Optional[SpreadOrValue] = None,
        max_lateral_speed_mps: Optional[SpreadOrValue] = None,
        red_light_violation_s: Optional[SpreadOrValue] = None,
    ) -> None:
        # Written out, as PedestrianParameters' is.
        self.max_speed_mps = _named_spread(
            "traffic.bicycles.max_speed_mps", max_speed_mps
        )
        self.accel = _named_spread("traffic.bicycles.accel", accel)
        self.decel = _named_spread("traffic.bicycles.decel", decel)
        self.min_gap_m = _named_spread("traffic.bicycles.min_gap_m", min_gap_m)
        self.reaction_time_s = _named_spread(
            "traffic.bicycles.reaction_time_s", reaction_time_s
        )
        self.imperfection = _named_spread("traffic.bicycles.imperfection", imperfection)
        self.max_lateral_speed_mps = _named_spread(
            "traffic.bicycles.max_lateral_speed_mps", max_lateral_speed_mps
        )
        self.red_light_violation_s = _named_spread(
            "traffic.bicycles.red_light_violation_s", red_light_violation_s
        )
        self.__post_init__()

    def __post_init__(self) -> None:
        for name, value in self._fields():
            _check("traffic.bicycles", name, value, BICYCLE_BOUNDS)

    def _fields(self) -> list[tuple[str, Optional[Spread]]]:
        """Every field and its value, in declared order."""
        return [
            ("max_speed_mps", self.max_speed_mps),
            ("accel", self.accel),
            ("decel", self.decel),
            ("min_gap_m", self.min_gap_m),
            ("reaction_time_s", self.reaction_time_s),
            ("imperfection", self.imperfection),
            ("max_lateral_speed_mps", self.max_lateral_speed_mps),
            ("red_light_violation_s", self.red_light_violation_s),
        ]

    def set_fields(self) -> list[str]:
        """The names of the fields that are not ``None``, in declared order."""
        return [name for name, value in self._fields() if value is not None]

    def spreads(self) -> dict[str, Spread]:
        """Each field that is set, by name, in declared order."""
        out: dict[str, Spread] = {}
        for name, value in self._fields():
            if value is not None:
                out[name] = value
        return out

    def check_supported(self, backend: str, supported: set[str]) -> None:
        """Refuse every field set here that *backend* does not support
        (:func:`check_supported`, under ``traffic.bicycles``)."""
        check_supported(
            "traffic.bicycles",
            backend,
            self.set_fields(),
            supported,
            BICYCLE_PARAMETER_BACKENDS,
        )

    def overridden_by(self, overrides: "BicycleParameters") -> "BicycleParameters":
        """These parameters with every field *overrides* sets replaced by its
        value; the rest kept (a :class:`~autoware_carla_scenario.TrafficParametersAction`)."""
        ours = self.spreads()
        theirs = overrides.spreads()
        merged: dict[str, Spread] = {}
        for name, _value in self._fields():
            if name in theirs:
                merged[name] = theirs[name]
            elif name in ours:
                merged[name] = ours[name]
        return BicycleParameters(
            max_speed_mps=merged.get("max_speed_mps"),
            accel=merged.get("accel"),
            decel=merged.get("decel"),
            min_gap_m=merged.get("min_gap_m"),
            reaction_time_s=merged.get("reaction_time_s"),
            imperfection=merged.get("imperfection"),
            max_lateral_speed_mps=merged.get("max_lateral_speed_mps"),
            red_light_violation_s=merged.get("red_light_violation_s"),
        )

    def describe(self) -> dict[str, Any]:
        """The fields that are set, for a run's result record."""
        return {name: spread.describe() for name, spread in self.spreads().items()}

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "BicycleParameters":
        """Return parameters built from a plain mapping (e.g. a Hydra node):
        each field is a number or ``{mean, std}``."""
        return cls(**_spreads_from(cls, mapping, BICYCLE_BOUNDS, "traffic.bicycles"))


#: The parameters the current run's traffic backend was given, for the ODD's
#: probes to read (:func:`record_run_parameters`).
_RUN_PARAMETERS: list[tuple[VehicleParameters, PedestrianParameters]] = []
_RUN_BICYCLES: list[BicycleParameters] = []


def record_run_parameters(
    vehicles: VehicleParameters,
    pedestrians: PedestrianParameters,
    bicycles: Optional[BicycleParameters] = None,
) -> None:
    """Record the parameters the run's traffic is driven with; the runner
    calls this for every run, after the backend is prepared."""
    _RUN_PARAMETERS.clear()
    _RUN_PARAMETERS.append((vehicles, pedestrians))
    _RUN_BICYCLES.clear()
    if bicycles is not None:
        _RUN_BICYCLES.append(bicycles)


def run_parameters() -> Optional[tuple[VehicleParameters, PedestrianParameters]]:
    """What :func:`record_run_parameters` last recorded, or ``None``."""
    if not _RUN_PARAMETERS:
        return None
    return _RUN_PARAMETERS[0]


def run_bicycle_parameters() -> Optional[BicycleParameters]:
    """The bicycle parameters :func:`record_run_parameters` last recorded,
    or ``None``."""
    if not _RUN_BICYCLES:
        return None
    return _RUN_BICYCLES[0]
