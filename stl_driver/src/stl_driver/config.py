# SPDX-License-Identifier: Apache-2.0
"""Every tunable in one place.

Split into frozen dataclasses so that each part of the policy -- the rules,
the rollout, the search, the signalling and passing decisions -- reads only
what it needs, and so a test can vary one limit without constructing a whole
policy.

**The defaults live in the Rust core** (`core/src/config.rs`), which is what
drives: every field below reads its default from ``stl_driver._core``, and
every dataclass is validated by the core as it is built, so the two cannot
disagree (``tests/test_binding.py`` checks that they have the same fields).
What is written here is the field list, its types and what each setting
means. To change a default, change it in the core.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import Any, Literal

from stl_driver import _core

__all__ = [
    "ACCEL_TRACKING_ERROR_MPS2",
    "EGO_TRACKING_ERROR_M",
    "ACTUATION_LAG_S",
    "Crosswalk",
    "Horizon",
    "Limits",
    "OptimizerConfig",
    "KeepLateral",
    "Passing",
    "RoadUsers",
    "STLDriverConfig",
    "Steering",
    "Signalling",
    "StopSign",
    "Turning",
    "MEASURE_ERRORS",
    "accel_tracking_error_mps2",
    "ego_tracking_error_m",
    "actuation_lag_s",
    "config_from_json",
    "config_from_mapping",
    "config_to_json",
]

#: Settings the core still accepts, so that a settings file written for the
#: torch implementation loads, and ignores: there is nothing to compile, no
#: thread pool and no device. They are not fields here.
IGNORED_SETTINGS = {"optimizer": ("torch_threads", "compile_search", "device")}

_DEFAULTS: dict[str, Any] = json.loads(_core.config_defaults())

#: `Limits.accel_tracking_error_mps2` measured for each vehicle, by its CARLA
#: blueprint, on mini-carla / CARLA 1.0 under the ACS ``time_indexed`` tracker.
#: How far a vehicle's acceleration strays from the plan's is a property of
#: the vehicle (its mass, powertrain and brakes, as the tracker's inverse model
#: meets them), so a run driving a vehicle sets that vehicle's value. The
#: statistic is the one first measured for the mini.cooper (#4293): per run,
#: the most the acceleration CARLA reports, along the heading flattened to the
#: ground, stayed above the plan's ceiling (below its
#: floor) for 0.5 s on end -- the rolling minimum (maximum) over the 11 ticks
#: a 0.5 s persistence spans -- leaving out the windows where a plan in force
#: was the fallback plan or itself broke ``comfort``; the value is the largest
#: over the runs that reached the ceiling or the floor.
#:
#: Each value is the largest any pass measured on this driver, checked by a
#: further pass driven at that value that measured no more (a fixed point:
#: the value bounds the plan the vehicle is then driven by). Each pass is
#: 116 runs of 8 scenario documents (2 samples of each case).
#:
#: * ``vehicle.mini.cooper``: 0.047, two passes (81 of 116 runs at the
#:   ceiling, 3 at the floor, in the last).
#: * ``vehicle.fuso.mitsubishi``: 0.037, the three passes (82 of 116 runs at
#:   the ceiling, 2 at the floor, in the last).
#: * ``vehicle.lincoln.mkz``: 0.032, three passes of its own set of runs
#:   (`EGO_TRACKING_ERROR_M`; 49 of 125 runs at the ceiling, none at the
#:   floor, in the last, which measured 0.031).
#:
#: No vehicle's is another's, so the setting has no default: a session fills
#: it from here by the ego's blueprint (`EgoPolicy.lend_vehicle_type`), and
#: a vehicle not here is driven only with its value given per run
#: (``limits.accel_tracking_error_mps2``, measured with ``MEASURE_ERRORS
#: accel``); `STLDriverConfig.check_ego` refuses it otherwise, and
#: `accel_tracking_error_mps2` refuses it.
ACCEL_TRACKING_ERROR_MPS2: Mapping[str, float] = MappingProxyType(
    {
        "vehicle.mini.cooper": 0.047,
        "vehicle.fuso.mitsubishi": 0.037,
        "vehicle.lincoln.mkz": 0.032,
    }
)


#: The script a vehicle's errors are measured with, named where one is
#: missing.
MEASURE_ERRORS = "stl_driver/tools/measure_errors.py"


def accel_tracking_error_mps2(vehicle_type: str) -> float:
    """`Limits.accel_tracking_error_mps2` measured for the vehicle whose CARLA
    blueprint is *vehicle_type* (`ACCEL_TRACKING_ERROR_MPS2`).

    Raises:
        KeyError: For a vehicle not measured: a plan is held inside a bound
            by the vehicle's own tracking error, which has to be measured
            from its runs (``MEASURE_ERRORS accel``) before it is driven.
    """
    return _measured(ACCEL_TRACKING_ERROR_MPS2, "accel", vehicle_type)


#: How far the box of each vehicle, by its CARLA blueprint, strays outside the
#: box its plan put it in, m (`Limits.ego_tracking_error_m`): on mini-carla /
#: CARLA 1.0 under the ACS ``time_indexed`` tracker, for every tick of a run
#: under a plan, the box as driven -- the rear axle (the actor's
#: origin moved along its heading by the log's ``rear_axle`` offset), its
#: heading and the vehicle's extent -- against the plan's box at the plan's
#: pose and heading interpolated at the tick's time (0 or 0.05 s after the
#: plan was made: one is made every 0.1 s): the most a corner stood outside.
#: The value is the largest over every run, rounded up to the millimetre
#: (``tools/measure_errors.py position``).
#:
#: One number, not one across and one along: ``collision_free`` keeps a
#: signed distance between two boxes, and the box as driven lies inside the
#: plan's box grown by this much (both are convex), so no gap to any other
#: box is ever less than the planned gap less it -- whichever way the box
#: strayed. The heading's share is in it: the rear axle alone strayed at most
#: 0.099 m across (fuso) and 0.251 m along (mkz).
#:
#: Each value is the largest any pass measured on this driver, checked by a
#: further pass driven at that value that measured no more (the value sets the
#: clearance kept, so it shapes the plans it is measured from). Each pass is
#: 116 runs of 8 scenario documents (2 samples of each case).
#:
#: * ``vehicle.mini.cooper``: 0.124, two passes (99 403 ticks in the last).
#: * ``vehicle.fuso.mitsubishi``: 0.187, three passes (109 338 ticks in the
#:   last, which measured 0.180).
#: * ``vehicle.lincoln.mkz``: 0.340, three passes (43 002 ticks in the last)
#:   of another set of runs than the two above: 125 (122 in the first pass),
#:   one sample a case, of a cut-in, a slower lead, a pedestrian darting out,
#:   a red light met and left, a stop sign, turns through a junction and a
#:   vehicle stopped ahead, on CARLA's Town10HD_Opt and on Nishishinjuku.
#:   The largest is on a right turn of Nishishinjuku whose lane's centreline
#:   zigzags: the vehicle swings with it, its heading up to 5 deg off the
#:   plan's. The mini.cooper, driven over the first pass's cases, strayed
#:   0.333 m there -- more than its value here -- and 0.119 m at most on
#:   Town10HD_Opt, where the mkz's first pass measured 0.118 m.
#:
#: A vehicle not here is driven only with its value given per run
#: (``limits.ego_tracking_error_m``, measured with ``MEASURE_ERRORS
#: position``): the setting has no default, a session fills it from here by
#: the ego's blueprint (`EgoPolicy.lend_vehicle_type`), and
#: `STLDriverConfig.check_ego` refuses a vehicle neither gives;
#: `ego_tracking_error_m` refuses it.
EGO_TRACKING_ERROR_M: Mapping[str, float] = MappingProxyType(
    {
        "vehicle.mini.cooper": 0.124,
        "vehicle.fuso.mitsubishi": 0.187,
        "vehicle.lincoln.mkz": 0.340,
    }
)


def ego_tracking_error_m(vehicle_type: str) -> float:
    """`Limits.ego_tracking_error_m` measured for the vehicle whose CARLA
    blueprint is *vehicle_type* (`EGO_TRACKING_ERROR_M`).

    Raises:
        KeyError: For a vehicle not measured: the clearance kept from every
            actor is how far the vehicle strays from its plan, which has to
            be measured from its runs (``MEASURE_ERRORS position``) before
            it is driven.
    """
    return _measured(EGO_TRACKING_ERROR_M, "position", vehicle_type)


#: How far each vehicle's acceleration, by its CARLA blueprint, lags behind
#: the plan's command, s (`Limits.actuation_lag_s`), on mini-carla / CARLA
#: 1.0 under the ACS ``time_indexed`` tracker (``tools/measure_errors.py
#: latency``, its ``lag_s``): the lag that best fits the acceleration along
#: the heading, while under way, to the acceleration the plan in force
#: commands at the time into it. A fit: it may come out below 0, and counts
#: as 0 in the response time (`Limits.rss_response`).
#:
#: The ego's response time RSS reckons with is reckoned from it at run time
#: (`Limits.rss_response`): the longest a plan waits for the next and the
#: tick a hazard waits to be seen, the session's (`EgoPolicy.lend_session_timing`),
#: and this lag.
#:
#: Each value is the largest any pass measured on this driver (116 runs of 8
#: scenario documents a pass), checked by a further pass at that value.
#:
#: * ``vehicle.mini.cooper``: 0.040, two passes (76 901 ticks in the last,
#:   which measured 0.039).
#: * ``vehicle.fuso.mitsubishi``: 0.039, three passes (75 856 ticks in the
#:   last).
#: * ``vehicle.lincoln.mkz``: 0.045, three passes of its own set of runs
#:   (`EGO_TRACKING_ERROR_M`; 25 015 ticks in the last, which measured 0.040).
#:
#: No vehicle's is another's, so the setting has no default: a session fills
#: it from here by the ego's blueprint (`EgoPolicy.lend_vehicle_type`); a
#: vehicle not here is driven only with its value given per run
#: (``limits.actuation_lag_s``, measured with ``MEASURE_ERRORS latency``),
#: or with ``limits.rss_response_s`` given, and is refused otherwise
#: (`STLDriverConfig.check_ego`); `actuation_lag_s` refuses it.
ACTUATION_LAG_S: Mapping[str, float] = MappingProxyType(
    {
        "vehicle.mini.cooper": 0.040,
        "vehicle.fuso.mitsubishi": 0.039,
        "vehicle.lincoln.mkz": 0.045,
    }
)


def actuation_lag_s(vehicle_type: str) -> float:
    """`Limits.actuation_lag_s` measured for the vehicle whose CARLA blueprint
    is *vehicle_type* (`ACTUATION_LAG_S`).

    Raises:
        KeyError: For a vehicle not measured (``MEASURE_ERRORS latency``).
    """
    return _measured(ACTUATION_LAG_S, "latency", vehicle_type)


def _measured(table: Mapping[str, float], what: str, vehicle_type: str) -> float:
    """*vehicle_type*'s entry in *table*, measured by ``MEASURE_ERRORS``'s
    *what* mode.

    Raises:
        KeyError: For a vehicle not in *table*, naming how to measure it.
    """
    try:
        return table[vehicle_type]
    except KeyError:
        raise KeyError(
            f"{vehicle_type} is not measured ({what}; measured: {', '.join(sorted(table))}): "
            f"measure it from its trajectory logs with `{MEASURE_ERRORS} {what}` and add "
            "the entry it prints"
        ) from None


def _default(section: str | None, name: str) -> Any:
    """The core's default for ``name`` (in ``section``, or at the top level)."""
    return (_DEFAULTS if section is None else _DEFAULTS[section])[name]


#: Which part of the config each dataclass is, for validating it alone.
_SECTIONS: dict[str, str | None] = {
    "Horizon": "horizon",
    "Limits": "limits",
    "OptimizerConfig": "optimizer",
    "Signalling": "signalling",
    "Passing": "passing",
    "Turning": "turning",
    "StopSign": "stop_sign",
    "Crosswalk": "crosswalk",
    "RoadUsers": "road_users",
    "KeepLateral": "keep_lateral",
    "Steering": "steering",
    "STLDriverConfig": None,
}


def _jsonable(value: Any) -> Any:
    """``value`` with every number JSON cannot carry written as the core reads
    it: ``"nan"``, ``"inf"``, ``"-inf"``, and ``"int:<digits>"``."""
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0.0 else "-inf")
    # The core reads integers from -2**63 to 2**64 - 1 exactly; one outside
    # that travels as its digits, so it is refused by name, not by the parser.
    if isinstance(value, int) and not isinstance(value, bool) and not -(2**63) <= value < 2**64:
        return f"int:{value}"
    return value


#: The top-level settings that take a text or ``None``: not numbers, though
#: their default is ``None``.
_TEXT_SETTINGS = ("driving_side",)


def _refuse_non_numbers(values: Any, defaults: Any, place: str) -> None:
    """Refuse what is not a number in ``values`` where ``defaults`` holds one.

    The core reads ``"nan"``, ``"inf"``, ``"-inf"`` and ``"int:<digits>"`` as
    numbers (how :func:`_jsonable` writes the ones JSON cannot carry), so a
    string a user wrote there -- YAML 1.1 reads an unquoted ``nan`` or ``inf``
    as one -- would reach it as a number, and so would an object whose
    ``repr`` (what :func:`_dumps` sends for one JSON cannot hold) is such a
    text. A number setting takes an ``int`` or a ``float``, as it did before
    the core: refuse anything else here, by its dotted key. A bool, ``None``,
    a mapping or a list, a key that is no setting are left to the core, which
    words them.

    Raises:
        ValueError: ``<place>.<key> must be a number, got <repr>``.
    """
    if not isinstance(values, Mapping) or not isinstance(defaults, Mapping):
        return
    for key, value in values.items():
        if key not in defaults or (defaults is _DEFAULTS and key in _TEXT_SETTINGS):
            continue
        default = defaults[key]
        where = f"{place}.{key}" if place else str(key)
        if isinstance(default, Mapping):
            _refuse_non_numbers(value, default, where)
        elif (
            # A default of `None` is a float-or-None setting.
            (
                default is None
                or (isinstance(default, int | float) and not isinstance(default, bool))
            )
            and not isinstance(value, int | float | Mapping | list | tuple)
            and value is not None
        ):
            raise ValueError(f"{where} must be a number, got {value!r}")


def _dumps(value: Any) -> str:
    # `default=repr`: an object JSON cannot hold reaches the core as text, which
    # it refuses by name ("must be a number, got ...") as Python used to.
    return json.dumps(_jsonable(value), default=repr, allow_nan=False)


def _validate(settings: Any) -> None:
    """Have the core check ``settings``, one dataclass of the config.

    Raises:
        ValueError: worded as the core words it.
    """
    section = _SECTIONS[type(settings).__name__]
    values = asdict(settings)
    _refuse_non_numbers(values, _DEFAULTS if section is None else _DEFAULTS[section], "")
    _core.validate_config(_dumps(values if section is None else {section: values}))


@dataclass(frozen=True)
class Horizon:
    """The planning grid.

    ``step_s`` matches the runtime's ``policy_timestep_s`` so that consecutive
    plans line up, and ``n_steps`` covers four seconds -- long enough that the
    controller's speed-dependent pure-pursuit lookahead (4-20 m) always falls
    inside the plan.
    """

    n_steps: int = _default("horizon", "n_steps")
    step_s: float = _default("horizon", "step_s")

    def __post_init__(self) -> None:
        _validate(self)

    @property
    def duration_s(self) -> float:
        return self.n_steps * self.step_s

    def index_at(self, seconds: float) -> int:
        """The signal row sampled at ``seconds`` from now, clamped into the horizon.

        Row ``k`` of a plan's signal is the state at ``(k + 1) * step_s``: the
        rollout and the forecast both sample at ``step_s, 2 * step_s, ...,
        n_steps * step_s``, and "now" is not a row. So the row for a time is
        one less than the number of steps to it -- reading ``round(seconds /
        step_s)`` instead started every window one step late.

        STL intervals are indices, not seconds.  Every rule that wants a
        wall-clock window goes through here rather than hardcoding a number,
        so that changing ``step_s`` cannot silently reinterpret a rule.  For
        the number of rows covering the first ``seconds``, use
        :meth:`rows_within`.
        """
        return max(0, min(self.n_steps - 1, int(round(seconds / self.step_s)) - 1))

    def rows_within(self, seconds: float) -> int:
        """How many signal rows fall within the first ``seconds``, clamped to the horizon.

        A count, not an index: ``signal[: rows_within(s)]`` is the plan up to
        and including the row at ``s``.
        """
        return max(0, min(self.n_steps, int(round(seconds / self.step_s))))


@dataclass(frozen=True)
class Limits:
    """The physical and legal envelope the rules assert.

    These are the numbers that give the specification its meaning; a reader
    who wants to know what "comfortable" means should find the answer here.
    """

    # -- legality ----------------------------------------------------------
    #: Allowed overshoot of the target speed -- the lower of the cruise speed
    #: and the posted limit (`STLDriverConfig.target_speed_mps`) -- before
    #: `speed_limit` is violated.
    speed_tolerance_mps: float = _default("limits", "speed_tolerance_mps")
    #: Fallback cap when the runtime reports no speed limit (0 means unknown).
    default_speed_limit_mps: float = _default("limits", "default_speed_limit_mps")
    #: How much room under the limit still counts as more room.
    #:
    #: `speed_headroom` reads exactly above the limit and saturates below it,
    #: over this scale. Without the saturation `speed_limit` paid for every
    #: metre per second given up while `makes_progress` saturated, so on an
    #: empty road under an 8 m/s limit the objective's happiest cruise was
    #: 6.5 m/s and approaching the limit made every plan score worse. That is
    #: what decelerations with nothing within 50 m of the vehicle looked like.
    #:
    #: It sets where the search settles, and both directions cost something --
    #: the narrower it is the closer the vehicle cruises to the limit, and the
    #: less the objective minds a plan crossing it. Swept on that same empty
    #: road, giving the best legal cruise and what a metre per second over the
    #: limit costs, which is what keeps plans off it:
    #:
    #:     scale 0.50   -> cruises at 7.25, overshoot costs 2.33
    #:     scale 0.75   -> cruises at 7.00, overshoot costs 2.46
    #:     scale 1.00   -> cruises at 6.75, overshoot costs 2.53
    #:     unsaturated  -> cruises at 6.75, overshoot costs 2.67
    #:
    #: Past 1.0 it stops buying anything: the cruise is already back where the
    #: unsaturated column put it. And 0.5 is too narrow in the other direction
    #: -- the rule has almost no say until the limit is upon it, and on the
    #: road plans crossed it on 2.5% of steps against 0.2% before. 0.75 keeps
    #: the approach under gradient while refusing to pay for a dawdle.
    speed_headroom_scale_mps: float = _default("limits", "speed_headroom_scale_mps")
    #: A published route shorter than this ends where it ends, and the vehicle
    #: stops there (`stop_at_route_end`). The runtime publishes a fixed length
    #: of road ahead (`route_horizon_m`, 80 m) wherever the road goes on, so a
    #: shorter one is a route that stops: a stop on the way it was sent to (a
    #: bus stop), or the end of the road.  0 turns stopping at a route's end
    #: off: the rule then never applies.
    route_ends_within_m: float = _default("limits", "route_ends_within_m")

    # -- safety ------------------------------------------------------------
    #: A requirement's least gap between the ego's box and every predicted
    #: actor's, m: a floor on the clearance kept (`clearance_m`), which is
    #: otherwise the ego's own tracking error (`ego_tracking_error_m`). 0, the
    #: default, is no requirement. A campaign sets it to a requirement's
    #: lateral gap.
    collision_margin_m: float = _default("limits", "collision_margin_m")
    #: How far the vehicle's box strays outside the box its plan put it in,
    #: m: the clearance ``collision_free`` keeps from every predicted actor
    #: (`clearance_m`), so that the box as driven, not only the one planned,
    #: keeps clear -- it lies inside the planned box grown by this much, so
    #: no gap to another box is less than the planned gap less it. Measured,
    #: not chosen: the vehicle's (`EGO_TRACKING_ERROR_M`,
    #: ``tools/measure_errors.py position``). What other road users may do is
    #: not in it: that is RSS's. No default -- one vehicle's is no other's:
    #: a session fills it by the ego's blueprint (`EgoPolicy.lend_vehicle_type`)
    #: and refuses an ego without it (`STLDriverConfig.check_ego`).
    ego_tracking_error_m: float | None = _default("limits", "ego_tracking_error_m")
    # -- following distance, after RSS ------------------------------------
    #: The longitudinal safe distance follows the Responsibility-Sensitive
    #: Safety model (Shalev-Shwartz, Shammah & Shashua 2017), which asks:
    #: if the vehicle ahead braked as hard as it can, right now, could we
    #: still stop behind it after a response delay?
    #:
    #:   d = v_r*rho + a_accel*rho^2/2 + (v_r + rho*a_accel)^2 / 2*b_min
    #:                                            - v_f^2 / 2*b_max
    #:
    #: The last term is the one a fixed time headway leaves out, and it is the
    #: whole difference: it credits the *lead* for the distance its own
    #: braking takes. Following a car at the same speed, `1.4 s + 4 m` demands
    #: 15.2 m at 8 m/s where RSS asks 10.4 m, and a lead pulling away is given
    #: a gap it does not need at all. Measured before the change: 2.6x the
    #: required gap kept while following, and `safe_headway` reported violated
    #: with the lead 29 m away.
    #:
    #: `b_min`, the braking the ego commits to, is the plans' own bound
    #: (`max_decel_mps2`, a requirement's where a campaign sets it); `b_max`,
    #: the hardest the lead may brake, its kind's ``decel_max_mps2``
    #: (`RoadUsers`), the scenario's -- not given, the lead may stop at once.
    #:
    #: `rho`, the ego's response time, s (`rss_response`). Given, it is taken
    #: as it is; ``None``, the default, it is reckoned at run time: the
    #: longest a plan waits for the next (`replan_period_s`), the tick a
    #: hazard waits to be seen (`tick_s`) -- the session's -- and the lag of
    #: the vehicle's acceleration behind a plan's command (`actuation_lag_s`,
    #: not less than 0).
    rss_response_s: float | None = _default("limits", "rss_response_s")
    #: How long a plan waits for the next, s: the period the runtime asks for
    #: plans at, the session's (`EgoPolicy.lend_session_timing`). No default.
    replan_period_s: float | None = _default("limits", "replan_period_s")
    #: The simulation's tick, s: a hazard that appears between ticks is first
    #: seen at the next. The session's, lent as it starts. No default.
    tick_s: float | None = _default("limits", "tick_s")
    #: How far the vehicle's acceleration lags behind the plan's command, s:
    #: the vehicle's, measured (`ACTUATION_LAG_S`, ``tools/measure_errors.py
    #: latency``); below 0 counts as 0. No default: one vehicle's is no
    #: other's; a session fills it by the ego's blueprint.
    actuation_lag_s: float | None = _default("limits", "actuation_lag_s")
    #: What we might still be doing during that delay.
    rss_response_accel_mps2: float = _default("limits", "rss_response_accel_mps2")
    #: A requirement's least time headway to the vehicle ahead, s: the
    #: centre-to-centre gap along the route over the ego's speed, as the
    #: framework's ``TimeHeadwayCondition`` measures it between the actors'
    #: locations (``time_headway``, docs/RULES.md). Kept where it can be;
    #: out of reach (a cut-in), the ego brakes towards it as hard as the
    #: comfort envelope allows (`plan_accel_envelope`). The scenario's, never
    #: the driver's: ``None``, the default, is no requirement and no rule.
    time_headway_s: float | None = _default("limits", "time_headway_s")
    #: Never ride closer than this, whatever the arithmetic says.
    standstill_gap_m: float = _default("limits", "standstill_gap_m")
    #: Half-width of the corridor `lane_keeping` allows.
    lane_half_width_m: float = _default("limits", "lane_half_width_m")
    #: How wide an unmapped painted area between lanelets, between the road
    #: the ego is on and road beyond it, the road is taken to go on across
    #: when no barrier lies across it (`stl_driver.road`): a map leaves such
    #: an area between two solid lines where a painted median widens towards
    #: a junction, or a turn pocket splits off. Narrower than a lane; 0 takes
    #: the road to end at every such area.
    road_bridge_m: float = _default("limits", "road_bridge_m")

    # -- comfort -----------------------------------------------------------
    #: What `comfort` asserts. These bounds belong to the *specification*: they
    #: say when a ride stops being comfortable. What a *plan* is allowed to
    #: command is tighter -- see `accel_tracking_error_mps2` and the two
    #: accessors below, which is what everything building or anchoring a plan
    #: must ask, rather than reaching for these.
    max_accel_mps2: float = _default("limits", "max_accel_mps2")
    max_decel_mps2: float = _default("limits", "max_decel_mps2")
    max_jerk_mps3: float = _default("limits", "max_jerk_mps3")
    max_lat_accel_mps2: float = _default("limits", "max_lat_accel_mps2")
    #: The tightest the specification lets the ego turn, 1/m: the reciprocal
    #: of the smallest turning radius it gives the ego's vehicle. The
    #: scenario's, never the driver's: ``None`` by default, and a session
    #: refuses an ego without it (`STLDriverConfig.check_ego`). The ego turns
    #: no tighter than this nor than its own wheels let it at the speed
    #: (`Steering`); a pass's move across is laid out within both.
    max_curvature_per_m: float | None = _default("limits", "max_curvature_per_m")
    #: The hardest a plan may brake, beyond `max_decel_mps2`: only a plan the
    #: search turns to when no comfortable one keeps the hard rules, and the
    #: fallback plan.
    emergency_decel_mps2: float = _default("limits", "emergency_decel_mps2")
    #: How far inside the jerk bound a plan keeps itself, as a fraction of it.
    #: (The acceleration bounds are kept inside by `accel_tracking_error_mps2`.)
    #:
    #: Landing exactly on a bound leaves the rule reading exactly zero, where
    #: float error alone decides whether it counts as satisfied, and every
    #: accelerating plan pinned there.
    #:
    #: The gap is small and the arithmetic around it is not, which is why the
    #: envelope is derived here rather than at each use. The plan is anchored
    #: at the measured acceleration and the opening jerk is the difference
    #: between that and the first knot over one 0.1 s tick -- so two callers
    #: insetting differently put ten times their disagreement into the jerk.
    #: Measured, when the ego's acceleration was confined to the comfort bounds
    #: and the first knot to these: 0.8 m/s^3 of opening jerk before the plan
    #: asked for anything, a fifth of the budget, which made `comfort`
    #: unsatisfiable by every candidate on the steps that followed a hard stop.
    #: The vehicle's only relief was to pull away more gently than it meant to.
    plan_bound_inset: float = _default("limits", "plan_bound_inset")
    #: How far the vehicle's acceleration strays from the plan's, m/s^2: a
    #: plan keeps this far inside `max_accel_mps2` and `max_decel_mps2`
    #: (`plan_accel_envelope`), so that the acceleration the vehicle delivers,
    #: not only the one planned, keeps to them.
    #:
    #: A property of the vehicle and of what tracks the plan, not of the
    #: specification: measured, not chosen (`ACCEL_TRACKING_ERROR_MPS2`,
    #: ``tools/measure_errors.py accel``): the most the vehicle's
    #: acceleration, as CARLA reports it, stayed above the plan's ceiling for
    #: 0.5 s on end -- how long a comfort requirement lets a bound be exceeded
    #: for. Positive: with nothing between it and the bound, a plan pinned
    #: there reads exactly zero. No default -- one vehicle's is no other's: a
    #: session fills it by the ego's blueprint (`EgoPolicy.lend_vehicle_type`)
    #: and refuses an ego without it (`STLDriverConfig.check_ego`).
    accel_tracking_error_mps2: float | None = _default("limits", "accel_tracking_error_mps2")

    # -- liveness ----------------------------------------------------------
    #: `makes_progress` asks for this fraction of what free-flow travel over
    #: the horizon would cover. Below 1 so that ordinary caution -- easing off
    #: for a curve, following a slightly slower vehicle -- does not read as a
    #: violation; it is a floor on effort, not a demand to speed.
    progress_fraction: float = _default("limits", "progress_fraction")
    #: Where the runtime sets the ego a velocity limit (a scenario running a
    #: test at a speed), `makes_progress` asks instead for this fraction of
    #: what holding that speed covers -- reached from the current speed at
    #: `pace_accel_mps2`, or straight away from above it -- so that the
    #: vehicle keeps to the speed it was set rather than to half of it. With
    #: `speed_limit` above, it drives between this fraction of the limit and
    #: the limit's tolerance over it, where nothing else binds; when something
    #: does, `makes_progress` gives way as it always does.
    pace_fraction: float = _default("limits", "pace_fraction")
    #: The acceleration that pace is reached at: inside `max_accel_mps2`, so
    #: that a pull-away to the speed set can keep `comfort`.
    pace_accel_mps2: float = _default("limits", "pace_accel_mps2")
    #: The deceleration a comfortable slow-down brakes at, towards a lower
    #: speed ahead -- a speed zone, the turning speed through a junction, a
    #: limit below the speed -- inside `max_decel_mps2`. Apart from
    #: `pace_accel_mps2`: requirements often allow braking well beyond the
    #: acceleration they allow, and braking at the pace instead started a
    #: slow-down too late to keep to.
    pace_decel_mps2: float = _default("limits", "pace_decel_mps2")
    #: Surplus distance beyond the progress target that stops earning reward.
    #: Finite on purpose -- an unbounded liveness reward would eventually
    #: outbid a hard safety rule, which is exactly the trade no specification
    #: should be willing to make.
    progress_margin_m: float = _default("limits", "progress_margin_m")
    #: Below this the vehicle counts as stopped rather than crawling.
    creep_speed_mps: float = _default("limits", "creep_speed_mps")
    #: Clearance below which something counts as obstructing us, for the
    #: purpose of excusing a lack of progress.
    #:
    #: The liveness rules were gated on the traffic light and the *lead
    #: vehicle* only. Measured over 500 steps, that missed most of what
    #: actually stops a car: of 165 steps where `makes_progress` was reported
    #: violated, 90 had no lead vehicle at all but something else within two
    #: metres -- crossing traffic, a vehicle alongside at a junction -- and 60
    #: were clear at that instant but blocked later in the same horizon. Only
    #: 15 were genuine.
    liveness_clearance_m: float = _default("limits", "liveness_clearance_m")
    #: How little room to stop must be left before a red light excuses being
    #: stopped rather than merely slowing.
    #:
    #: `stop_slack` is the distance to the line less what stopping from this
    #: speed takes, so at rest it is simply the distance left -- and this is
    #: therefore how close to the line the vehicle must come before it may
    #: settle. Small, because the stop station is already backed off from the
    #: line by `ego_front_m`, the distance from the rear axle to the front
    #: bumper: at rest within this of the station, the front is within it of
    #: the line.
    #:
    #: Gating on the light alone instead, which is what this replaced, made a
    #: red light anywhere ahead a licence to stand still: standing still
    #: satisfies every other rule, so the vehicle braked for a light 26 m away,
    #: stopped 18.7 m short of it, and stayed there until it went green.
    liveness_stop_gap_m: float = _default("limits", "liveness_stop_gap_m")

    # -- geometry ----------------------------------------------------------
    #: Ego body dimensions, used to build its collision footprint. These and
    #: `ego_rear_axle_to_centre_m` are nominal: a session whose runtime
    #: declares the vehicle's box drives that vehicle instead
    #: (`EgoPolicy.session_config`).
    ego_length_m: float = _default("limits", "ego_length_m")
    ego_width_m: float = _default("limits", "ego_width_m")
    #: Distance from the rig origin to the centre of the body. The rig frame
    #: is anchored at the rear axle, not the vehicle centre, so a footprint
    #: centred on the origin would sit most of a car length too far back and
    #: over-report forward clearance.
    ego_rear_axle_to_centre_m: float = _default("limits", "ego_rear_axle_to_centre_m")

    #: How much wider than the true body a footprint may be.
    #:
    #: Covering a box with discs always inflates it laterally, and the
    #: inflation is what decides whether a vehicle in the *next lane* reads as
    #: a collision. Two discs per car inflate a 2.0 m body to 3.0 m, which
    #: leaves 0.29 m to a vehicle one 3.5 m lane away -- so any slight lane
    #: offset registers as an imminent collision and the policy emergency
    #: brakes on an empty road. Capping the inflation instead, and using
    #: however many discs that takes, keeps the approximation honest where it
    #: matters. See `footprint_discs`.
    footprint_max_inflation_m: float = _default("limits", "footprint_max_inflation_m")
    #: Lateral half-extent within which an actor's *centre* counts as being
    #: in our lane, and so as something to follow.
    #:
    #: Applied to the centre rather than to the near edge. Allowing an edge
    #: to qualify widens the window to +-2.6 m, which reaches into the
    #: neighbouring lane -- and a car passing in the next lane then becomes
    #: the vehicle we are following, a few metres ahead.
    lead_capture_half_width_m: float = _default("limits", "lead_capture_half_width_m")

    # -- prediction --------------------------------------------------------
    #: Predict other vehicles along the road rather than in a straight line.
    #: See `_predict_centres` for what each model gets wrong.
    frenet_prediction: bool = _default("limits", "frenet_prediction")
    #: Time constant on an actor's lateral rate relative to our route. 0
    #: integrates it unchanged over the whole horizon. Not for one seen
    #: setting out across into our lane, whose lateral acceleration is
    #: carried on instead, within its kind's lateral bounds
    #: (``perception::ActorTracks`` in the core, ``docs/RULES.md``).
    prediction_lateral_decay_s: float = _default("limits", "prediction_lateral_decay_s")
    #: How far off the route Frenet coordinates still describe a vehicle
    #: usefully. Beyond it -- or behind the route's start -- the straight
    #: line is the more honest model, and the two are mixed per actor.
    frenet_prediction_half_width_m: float = _default("limits", "frenet_prediction_half_width_m")
    #: How near a predicted disc must come before the rollout is told about it.
    #:
    #: Measured against the disc's *closest approach over the horizon*, which
    #: already includes the other vehicle's predicted motion, so this radius
    #: has only to cover how far the ego itself can get: at
    #: `default_speed_limit_mps` over a four-second horizon, 55.6 m, plus the
    #: front of the car (3.75 m from the rear axle) and the clearance
    #: (`clearance_m`).
    #: Round that up and nothing the ego could touch is outside it.
    #:
    #: A floor, not the radius itself: `STLDriverConfig.actor_reach_m` raises
    #: it to that sum for whatever the config's top speed and horizon are, so
    #: a faster cruise speed or a longer horizon does not leave traffic the
    #: ego could reach out of `collision_free`.
    #:
    #: Worth having because the simulator reports every vehicle on the map and
    #: almost none of them are relevant: 200 steps in traffic of thirty gave 90
    #: discs per step, of which 19 came within 60 m and the 32nd-nearest never
    #: came within 61.3 m on any step. Gating there cuts the search from 59.9
    #: to 48.8 ms and the forecast's own cost with it. See
    #: `_drop_traffic_out_of_reach`.
    actor_reach_m: float = _default("limits", "actor_reach_m")

    # -- numerics ----------------------------------------------------------
    #: How many actor footprint discs the rollout is given, always.
    #:
    #: The forecast produces as many as there are vehicles within
    #: `actor_reach_m`, which on a 400-step drive through thirty cars varied
    #: continuously and peaked at 29 -- and a width that varies is a graph
    #: shape that varies, recompiled mid-drive. Padding to a fixed width
    #: leaves one shape; the rest of this is headroom over that peak.
    #:
    #: Not free, and it was thought to be: the argument was that the time goes
    #: on dispatching operations rather than performing them, so a wider tensor
    #: costs the same. That held while the search ran eagerly and stopped
    #: holding when it was compiled, which is what dispatch overhead is for.
    #: Measured compiled, at 128 discs the search takes 48.8 ms against 41.8 at
    #: 48 -- so the width is worth keeping near what the road actually
    #: produces. Discs beyond it are dropped farthest-first, which is the right
    #: way round: `collision_free` is a minimum, so only the nearest can decide
    #: it.
    max_actor_discs: int = _default("limits", "max_actor_discs")
    #: Distance-like columns saturate here rather than running to infinity.
    #: An unbounded column would collapse the softmax weights inside `And` and
    #: dominate the weighted objective -- the sort of bug that shows up as
    #: "the policy ignores red lights whenever there is no vehicle ahead".
    saturation_m: float = _default("limits", "saturation_m")
    #: Magnitude of the +-gate columns that drive the implications.
    #:
    #: `Implies(a, b)` is `max(-rho_a, rho_b)`, so this one number sets both
    #: the value of a vacuously-true rule (`+gate`) and the floor on an active
    #: violation (`-gate`). It must be large enough that realistic violations
    #: are reported faithfully -- a +-1 gate would clip anything worse than a
    #: 1 m overshoot and starve the optimizer of gradient -- and the per-rule
    #: `margin` in the objective is what stops the vacuous `+gate` from
    #: dominating. 20 m comfortably brackets both.
    gate_magnitude_m: float = _default("limits", "gate_magnitude_m")

    def __post_init__(self) -> None:
        _validate(self)

    def plan_accel_envelope(self) -> tuple[float, float]:
        """Accelerations a plan may command, as ``(lowest, highest)``.

        The single answer to "how hard may we ask the vehicle to speed up or
        slow down". Anything generating a plan, anchoring one at the vehicle's
        measured state, or inverting the parameterisation asks here; only the
        specification in `rules.py` reads the comfort bounds directly, because
        only it is stating the requirement rather than staying inside it.
        """
        error = self.accel_tracking_error_mps2 or 0.0
        return (-(self.max_decel_mps2 - error), self.max_accel_mps2 - error)

    def clearance_m(self) -> float:
        """The clearance kept between the ego's planned box and every
        predicted actor's, m: the ego's tracking error, or a requirement's
        gap (`collision_margin_m`) where that is the larger."""
        return max(self.collision_margin_m, self.tracking_error_m())

    def rss_response(self) -> float:
        """The ego's response time RSS reckons with, s: `rss_response_s` where
        given; else ``replan_period_s + max(actuation_lag_s, 0) + tick_s``.
        A part not given counts as 0, which only a config
        `STLDriverConfig.check_ego` has not passed has."""
        if self.rss_response_s is not None:
            return self.rss_response_s
        return (
            (self.replan_period_s or 0.0)
            + max(self.actuation_lag_s or 0.0, 0.0)
            + (self.tick_s or 0.0)
        )

    def tracking_error_m(self) -> float:
        """`ego_tracking_error_m`, m; 0 where it is not given, which only a
        config `STLDriverConfig.check_ego` has not passed is."""
        return self.ego_tracking_error_m or 0.0

    def ego_front_m(self) -> float:
        """Distance from the rig origin, at the rear axle, to the front bumper.

        3.75 m with the defaults. Anything that measures a gap *ahead* of the
        ego -- the RSS following distance in particular -- has to start from
        here rather than from the origin, or it credits the ego with the
        whole front of the car as free road.
        """
        return self.ego_rear_axle_to_centre_m + self.ego_length_m / 2.0

    def ego_rear_m(self) -> float:
        """Distance from the rig origin back to the rear bumper: the length
        not in front of it (`ego_front_m`)."""
        return self.ego_length_m - self.ego_front_m()

    def plan_jerk_limit(self) -> float:
        """The largest rate of change of acceleration a plan may command."""
        return self.max_jerk_mps3 * self.plan_bound_inset

    def stopping_terms(self) -> tuple[float, float]:
        """``(braking rate, ramp coefficient)`` of a stop a plan can make.

        Stopping from ``v`` takes ``v^2 / 2b + v * b / 2j``, with ``b`` and
        ``j`` the plan's own braking and jerk bounds: the textbook distance
        and what the jerk-limited ramp to full braking costs. The one
        statement of it, so that `stop_on_red`, `makes_progress` and the stop
        station perception sets cannot disagree about what stopping costs.
        """
        lowest, _ = self.plan_accel_envelope()
        brake = -lowest
        return brake, brake / (2.0 * self.plan_jerk_limit())

    def stopping_distance_m(self, speed_mps: float) -> float:
        """Room a plan needs to stop from ``speed_mps``, as `stop_on_red` counts it."""
        brake, ramp = self.stopping_terms()
        speed = max(0.0, float(speed_mps))
        return speed * speed / (2.0 * brake) + speed * ramp

    def stop_room_m(self, speed_mps: float, accel_mps2: float = 0.0) -> float:
        """The most room `stop_on_red` will ask for while a plan stops.

        Not simply `stopping_distance_m`. The rule charges the ramp to full
        braking at *every* instant, as though braking began from nothing --
        it reads speed, not acceleration -- so halfway through that ramp it
        still asks for the whole of it on top of the ground the ramp has
        already covered. Along the hardest stop a plan can make, braking
        harder at the jerk limit from ``accel_mps2`` until it reaches the
        bound, the distance covered plus what the rule then asks for peaks a
        second or so in, not at the start: from cruising, 1.2 m above
        `stopping_distance_m` at 4 m/s and 3.1 m at 8 m/s. A stop station
        nearer than this peak is one every candidate violates -- measured
        against the optimizer, the room it needed was within 0.3 m below it.

        Already braking at the bound, there is no ramp left to pay twice and
        this is `stopping_distance_m` itself; at rest, not pulling away, zero.
        """
        brake, _ = self.stopping_terms()
        jerk = self.plan_jerk_limit()
        speed0 = max(0.0, float(speed_mps))
        accel0 = min(max(float(accel_mps2), -brake), self.plan_accel_envelope()[1])
        ramp_s = (accel0 + brake) / jerk
        peak = self.stopping_distance_m(speed0)
        samples = 64
        for i in range(1, samples + 1):
            t = ramp_s * i / samples
            speed = speed0 + accel0 * t - 0.5 * jerk * t * t
            if speed <= 0.0:
                break
            covered = speed0 * t + 0.5 * accel0 * t * t - jerk * t * t * t / 6.0
            peak = max(peak, covered + self.stopping_distance_m(speed))
        return peak


@dataclass(frozen=True)
class OptimizerConfig:
    """Search budget and shape."""

    #: Quasi-random seeds drawn once at construction and reused every step.
    n_samples: int = _default("optimizer", "n_samples")
    #: Adam steps applied to each seed, all of them taken unless
    #: `time_budget_s` is set.
    #:
    #: Chosen to be what the search used to *reach* under a 70 ms wall-clock
    #: bound -- measured at 3.9 to 4.5 steps -- so that making the count fixed
    #: changes when the work happens rather than how much of it there is. The
    #: ceiling was 8 before, and raising this to it would roughly double the
    #: policy's latency past the 100 ms step it has to fit inside.
    n_refine_steps: int = _default("optimizer", "n_refine_steps")
    #: How many starting points the gradient stage descends from at once.
    #:
    #: Descending from one finds the nearest local optimum, and which one that
    #: is depends on wherever the sampling stage happened to leave off. The
    #: seeds are independent, so a batched pass covers them all -- and the cost
    #: of that pass is per call, not per seed, because the tensors involved are
    #: tiny and the time goes on dispatching operations rather than on
    #: performing them. Measured: 12.41 ms per seed at one, 1.71 at eight, 0.47
    #: at thirty-two, for about the same total each time.
    #:
    #: So breadth is very nearly free, and at a fixed 70 ms budget it buys a
    #: great deal: one seed completes 3.42 refinement steps, eight complete
    #: 2.80 each -- 22.4 gradient steps in total against 3.4, with the median
    #: solve unchanged at 70 ms.
    #:
    #: This was 1 for a long time, and the reason it could not be raised is
    #: worth keeping. `_refine` used to return the highest *robustness* among
    #: its seeds, and robustness -- a minimum over rules -- is maximised by
    #: stopping whenever the safety rules bind. With one seed a braking plan
    #: had to beat a balanced starting point to be returned at all; with
    #: sixteen there was nearly always one that won. It became the warm start,
    #: the continuity margin preferred it next step, and the vehicle braked
    #: itself to a halt it never recovered from: 19.3 m travelled against
    #: 135.8 m, stopped for 87% of steps.
    #:
    #: Selection is lexicographic now -- satisfying first, then the objective,
    #: which unlike robustness does not reward standing still -- so that trap
    #: is gone. Confirmed in closed loop over three runs each on a pinned
    #: route: satisfied 95.2/95.5/95.8% at one seed against 96.2/97.8/98.2% at
    #: eight, with the emergency plan driven 7/7/7 times against 2/4/4. No
    #: collisions either way.
    n_refine_seeds: int = _default("optimizer", "n_refine_seeds")
    learning_rate: float = _default("optimizer", "learning_rate")
    #: Inverse temperature schedule for the smoothed objective: start soft so
    #: every timestep contributes gradient, finish sharp so the last steps
    #: optimize something close to the true min.
    temperature_start: float = _default("optimizer", "temperature_start")
    temperature_end: float = _default("optimizer", "temperature_end")
    #: Wall-clock bound on the whole search, or ``None`` to always take every
    #: refinement step above.
    #:
    #: ``None`` by default, which is a deliberate choice about what the policy
    #: *is*: a fixed amount of work, so that the same situation produces the
    #: same plan. Under a wall-clock bound it does not -- how many steps the
    #: search completes depends on how busy the machine is, and once the ego
    #: acts differently at all the whole scenario diverges from there. Two runs
    #: of the same build on the same pinned route came back 96.0%, 91.0% and
    #: 93.0% satisfied over 340, 238 and 236 metres, which is a wider spread
    #: than most changes worth making, and made the closed loop nearly useless
    #: as something to measure against.
    #:
    #: Set it for a deployment that must hold a deadline more than it must be
    #: reproducible. It is enforced by predicting whether the next step fits
    #: rather than by noticing afterwards that it did not -- a bound that only
    #: checks whether it has already been exceeded lets a step starting at
    #: 59 ms of a 60 ms budget run to 70 -- and overrunning degrades into fewer
    #: refinement steps rather than into a missed deadline.
    #:
    #: It is not a hard cap. The sampling stage always runs, however long it
    #: takes, and so does the first refinement step unless sampling has already
    #: spent the budget: before it there is no measured step cost to predict
    #: with. A budget that leaves less than one step after sampling is overrun
    #: by up to that step; every later step is predicted.
    time_budget_s: float | None = _default("optimizer", "time_budget_s")
    #: Fixed for reproducibility -- the runtime's rollouts are seeded, and a
    #: policy that re-randomised would make them irreproducible.
    seed: int = _default("optimizer", "seed")
    #: How far into the horizon a hard-rule violation must fall to count as
    #: imminent enough for the emergency plan, at the least: the window is
    #: the longer of this and the time a comfortable stop (`max_decel_mps2`)
    #: from the current speed takes, within which comfortable braking cannot
    #: be relied on to prevent the violation. Beyond it the optimizer is
    #: already slowing for it and the next replan -- a tenth of a second
    #: later, with a fresh forecast -- gets another say.
    fallback_window_s: float = _default("optimizer", "fallback_window_s")
    #: How much better a different plan must be, in merit (the exact
    #: weighted objective `solve` selects on, not the robustness), before it
    #: is preferred over continuing last step's.
    #:
    #: Nothing in the specification distinguishes two plans that satisfy it
    #: equally well, so with no tie-breaker the search picks a different one
    #: every step -- measured: the parameter vector jumped clear across its
    #: own box on 48% of steps. The plans are individually fine, yet the
    #: commanded speed jitters by a third of a metre per second every
    #: 100 ms, which the tracking controller faithfully turns into throttle
    #: and brake. From inside the car that is the difference between driving
    #: and being driven.
    #:
    #: Continuity is a property of a *sequence* of plans, so it cannot be
    #: written as a rule about one plan; it belongs here, in how the search
    #: chooses, rather than in what the specification demands.
    continuity_margin: float = _default("optimizer", "continuity_margin")
    #: Candidates echoed back as `DriveResult.sampled_trajectories_in_rig`.
    n_reported_candidates: int = _default("optimizer", "n_reported_candidates")

    def __post_init__(self) -> None:
        _validate(self)


@dataclass(frozen=True)
class Signalling:
    """The constants the signalling rules are written with."""

    #: How far along the route, from the ego, a turn is looked for, m. The
    #: 30 m the law asks for, plus about half a junction turn's arc: the
    #: heading has swung `on_deg` roughly halfway round a right-angle turn.
    lookahead_m: float = _default("signalling", "lookahead_m")
    #: Spacing of the route-ahead signal, m: one sample per this many metres.
    sample_m: float = _default("signalling", "sample_m")
    #: A swing ahead of at least this much is a turn to signal, degrees.
    on_deg: float = _default("signalling", "on_deg")
    #: A lit indicator stays lit while at least this much swing is left
    #: ahead, degrees; below it the turn is done.
    off_deg: float = _default("signalling", "off_deg")
    #: Magnitude of the indicator columns, degrees: large enough that a gate
    #: decides an implication outright rather than trading against a swing.
    gate_deg: float = _default("signalling", "gate_deg")
    #: How far before the start of a turn its indicator is lit, m: the usual
    #: traffic-law 30 m.
    turn_lead_m: float = _default("signalling", "turn_lead_m")
    #: A turn starts where the route has swung this much towards it from its
    #: heading at the ego, degrees: at a junction, about its entry. The route
    #: carries no junctions, so this is where the turn's lane starts to bend.
    turn_start_deg: float = _default("signalling", "turn_start_deg")
    #: How long the indicator of a lane change is lit before the ego starts
    #: to move across, s: the usual traffic-law 3 s.
    lane_change_lead_s: float = _default("signalling", "lane_change_lead_s")
    #: A move across of at least this much, to where the ego is asked to
    #: drive (its route, or the offset off it the runtime asks for), is a lane
    #: change to signal, m.
    lane_change_min_m: float = _default("signalling", "lane_change_min_m")
    #: A lane change is done once the ego is within this of where it is asked
    #: to drive, m; its indicator stays lit until then.
    lane_change_settled_m: float = _default("signalling", "lane_change_settled_m")

    def __post_init__(self) -> None:
        _validate(self)

    @property
    def n_samples(self) -> int:
        """Samples in the route-ahead signal: the ego's point and the lookahead."""
        return int(round(self.lookahead_m / self.sample_m)) + 1

    @property
    def last(self) -> int:
        """Index of the last sample, for a window over the whole lookahead."""
        return self.n_samples - 1


@dataclass(frozen=True)
class Passing:
    """The constants the passing rules and the shift are written with."""

    #: How long a stopped vehicle has to have blocked us before we go round,
    #: s: long enough that one pulling away is not overtaken.
    wait_s: float = _default("passing", "wait_s")
    #: Spacing of the history signal, s.
    sample_s: float = _default("passing", "sample_s")
    #: Below this speed a vehicle counts as stopped, m/s.
    stopped_speed_mps: float = _default("passing", "stopped_speed_mps")
    #: How far ahead of the ego's front a stopped vehicle blocks us, at
    #: least, m: farther at speed, as far as the ego needs to stop where a
    #: pass round it can still take its shift on.
    reach_m: float = _default("passing", "reach_m")
    #: How far off the route's centreline a stopped vehicle's centre must sit
    #: to count as parked rather than queued, m.
    aside_m: float = _default("passing", "aside_m")
    #: Largest angle between a stopped vehicle and the route at which it
    #: still lies along the lane and can be parked, deg.
    aligned_deg: float = _default("passing", "aligned_deg")
    #: A requirement's room between the ego's side and the side of what it
    #: passes, m: the shift keeps more where ``collision_free`` needs more
    #: (`Limits.clearance_m`). 0, the default, is no requirement.
    side_margin_m: float = _default("passing", "side_margin_m")
    #: How near the band a pass sweeps a road user coming the other way
    #: keeps it from setting out, edge to edge, m: about a lane's width, so
    #: that one in the lane the pass moves into holds it up however much
    #: room it would leave abreast. 0 holds it up only for one forecast
    #: within the clearance of the band.
    oncoming_gap_m: float = _default("passing", "oncoming_gap_m")
    #: Magnitude of the gate columns.
    gate: float = _default("passing", "gate")

    def __post_init__(self) -> None:
        _validate(self)

    @property
    def n_samples(self) -> int:
        """Samples in the history signal: now and `wait_s` back."""
        return int(round(self.wait_s / self.sample_s)) + 1

    @property
    def last(self) -> int:
        """Index of the oldest sample, for a window over the whole wait."""
        return self.n_samples - 1


@dataclass(frozen=True)
class Turning:
    """The turn speed cap (``core/src/turning.rs``; ``docs/RULES.md``, ``speed_limit``)."""

    #: The most a turn through a junction is taken at, m/s; ``None`` (the
    #: default) for no cap.
    speed_mps: float | None = _default("turning", "speed_mps")

    def __post_init__(self) -> None:
        _validate(self)


@dataclass(frozen=True)
class StopSign:
    """Stopping at a stop line no traffic light governs (``core/src/stop_sign.rs``;
    ``docs/RULES.md``, ``stop_at_stop_line``)."""

    #: How long the ego stands at the line before it goes on, s.
    dwell_s: float = _default("stop_sign", "dwell_s")
    #: The speed at or under which it stands, m/s: the scenario conditions'
    #: standstill (``STANDSTILL_SPEED_MPS`` in autoware_carla_scenario).
    standstill_mps: float = _default("stop_sign", "standstill_mps")
    #: How far short of where it stops for the line a standstill still counts
    #: as at the line, m: further back -- behind a vehicle queueing there -- it
    #: moves up and stops again.
    at_line_m: float = _default("stop_sign", "at_line_m")

    def __post_init__(self) -> None:
        _validate(self)


@dataclass(frozen=True)
class Crosswalk:
    """Yielding to a pedestrian at a crosswalk (``core/src/crosswalk.rs``;
    ``docs/RULES.md``, ``yield_at_crosswalk``)."""

    #: How far beyond either end of the crosswalk a pedestrian still counts as
    #: at it, m: waiting at the kerb to cross, unless walking away.
    kerb_zone_m: float = _default("crosswalk", "kerb_zone_m")
    #: The speed a pedestrian beyond an end walks away from the crosswalk at,
    #: at least, to no longer count as at it, m/s; slower, it stands.
    walking_mps: float = _default("crosswalk", "walking_mps")
    #: How long the ego stands at the crosswalk for pedestrians that only
    #: stand beyond its ends before it takes them for not crossing and goes
    #: on, s; one that steps onto the crosswalk is given way to again.
    kerb_patience_s: float = _default("crosswalk", "kerb_patience_s")
    #: The speed at or under which the ego stands, m/s.
    standstill_mps: float = _default("crosswalk", "standstill_mps")
    #: How far short of where it stops for the crosswalk a standstill still
    #: counts as at it, m: further back -- queueing behind a vehicle --
    #: ``kerb_patience_s`` does not run.
    at_stop_m: float = _default("crosswalk", "at_stop_m")
    #: Whether the ego, going on a green arrow, gives way to pedestrians only
    #: waiting beyond the ends of the crosswalks it crosses in that junction:
    #: ``"yield"`` (the default) does, as at any crosswalk; ``"proceed"`` goes
    #: on, the arrow's phase holding them at a red. Those on the crosswalk are
    #: given way to either way.
    waiting_on_green_arrow: Literal["yield", "proceed"] = _default(
        "crosswalk", "waiting_on_green_arrow"
    )

    def __post_init__(self) -> None:
        _validate(self)


@dataclass(frozen=True)
class RoadUsers:
    """What other road users may do, by kind: the bounds RSS reckons from
    (``core/src/road_users.rs``; ``docs/RULES.md``, ``collision_free`` and
    ``safe_headway``). The scenario's -- its specification's ODD, overridden
    where its document gives a value -- never the driver's: every one is
    ``None``, not given, by default.

    For each kind (``vehicle``, ``bicycle``, ``motorcycle``, ``pedestrian``):

    * ``<kind>_lateral_speed_max_mps`` -- the fastest it may move sideways
      towards the ego, m/s;
    * ``<kind>_lateral_accel_max_mps2`` -- the hardest it may accelerate
      sideways towards the ego, m/s² (one of the two is needed; given both,
      the speed caps what the acceleration reaches);
    * ``<kind>_lateral_decel_mps2`` -- the least it brakes its sideways
      motion by once it responds, m/s²; not given, it goes on at the speed
      it has reached for as long as the ego takes to brake out its own;
    * ``<kind>_accel_max_mps2`` -- the hardest it may accelerate along its
      way, m/s²;
    * ``<kind>_decel_max_mps2`` -- the hardest it may brake along its way,
      m/s², positive: the lead's ``b_max`` in the RSS following distance.

    A session refuses a road user of a kind with no lateral bound or no
    ``decel_max_mps2`` (`check`, ``EgoPolicy.drive``).
    """

    vehicle_lateral_speed_max_mps: float | None = _default(
        "road_users", "vehicle_lateral_speed_max_mps"
    )
    vehicle_lateral_accel_max_mps2: float | None = _default(
        "road_users", "vehicle_lateral_accel_max_mps2"
    )
    vehicle_lateral_decel_mps2: float | None = _default("road_users", "vehicle_lateral_decel_mps2")
    vehicle_accel_max_mps2: float | None = _default("road_users", "vehicle_accel_max_mps2")
    vehicle_decel_max_mps2: float | None = _default("road_users", "vehicle_decel_max_mps2")
    bicycle_lateral_speed_max_mps: float | None = _default(
        "road_users", "bicycle_lateral_speed_max_mps"
    )
    bicycle_lateral_accel_max_mps2: float | None = _default(
        "road_users", "bicycle_lateral_accel_max_mps2"
    )
    bicycle_lateral_decel_mps2: float | None = _default("road_users", "bicycle_lateral_decel_mps2")
    bicycle_accel_max_mps2: float | None = _default("road_users", "bicycle_accel_max_mps2")
    bicycle_decel_max_mps2: float | None = _default("road_users", "bicycle_decel_max_mps2")
    motorcycle_lateral_speed_max_mps: float | None = _default(
        "road_users", "motorcycle_lateral_speed_max_mps"
    )
    motorcycle_lateral_accel_max_mps2: float | None = _default(
        "road_users", "motorcycle_lateral_accel_max_mps2"
    )
    motorcycle_lateral_decel_mps2: float | None = _default(
        "road_users", "motorcycle_lateral_decel_mps2"
    )
    motorcycle_accel_max_mps2: float | None = _default("road_users", "motorcycle_accel_max_mps2")
    motorcycle_decel_max_mps2: float | None = _default("road_users", "motorcycle_decel_max_mps2")
    pedestrian_lateral_speed_max_mps: float | None = _default(
        "road_users", "pedestrian_lateral_speed_max_mps"
    )
    pedestrian_lateral_accel_max_mps2: float | None = _default(
        "road_users", "pedestrian_lateral_accel_max_mps2"
    )
    pedestrian_lateral_decel_mps2: float | None = _default(
        "road_users", "pedestrian_lateral_decel_mps2"
    )
    pedestrian_accel_max_mps2: float | None = _default("road_users", "pedestrian_accel_max_mps2")
    pedestrian_decel_max_mps2: float | None = _default("road_users", "pedestrian_decel_max_mps2")

    def __post_init__(self) -> None:
        _validate(self)

    def check(self, kind: str) -> None:
        """Refuse a road user of *kind* (``vehicle``, ``bicycle``,
        ``motorcycle``, ``pedestrian``) whose bounds RSS needs and these do
        not give.  A ``static`` obstacle (a prop) is never refused: it does
        not move, and the core bounds it so (``RoadUsers::of``).

        Raises:
            ValueError: Naming the setting not given.
        """
        if kind == "static":
            return
        lateral = (
            getattr(self, f"{kind}_lateral_speed_max_mps"),
            getattr(self, f"{kind}_lateral_accel_max_mps2"),
        )
        if lateral == (None, None):
            raise ValueError(
                f"a {kind} is in view and road_users gives neither "
                f"{kind}_lateral_speed_max_mps nor {kind}_lateral_accel_max_mps2: how it "
                "may move sideways is the scenario's to bound (its ODD, or the document)"
            )
        if getattr(self, f"{kind}_decel_max_mps2") is None:
            raise ValueError(
                f"a {kind} is in view and road_users gives no {kind}_decel_max_mps2: how "
                "hard it may brake is the scenario's to bound (its ODD, or the document)"
            )


@dataclass(frozen=True)
class KeepLateral:
    """A requirement's least sideways gap from each kind of road user abreast
    of the ego, or else the speed the ego keeps under (``core/src/
    keep_lateral.rs``; ``docs/RULES.md``, ``keep_lateral``). The scenario's --
    its specification, as its requirements map them -- never the driver's:
    every one is ``None``, no rule, by default.

    For each kind (``vehicle``, ``bicycle``, ``motorcycle``, ``pedestrian``)
    and each way it comes abreast (``behind``: coming up faster along the
    route than the ego; ``ahead``: caught up by the ego), both or neither:

    * ``<kind>_<from>_gap_m`` -- the least gap, edge to edge across the
      route, m;
    * ``<kind>_<from>_or_speed_mps`` -- the speed the ego keeps under,
      without that gap, while one is abreast of it, m/s.
    """

    vehicle_behind_gap_m: float | None = _default("keep_lateral", "vehicle_behind_gap_m")
    vehicle_behind_or_speed_mps: float | None = _default(
        "keep_lateral", "vehicle_behind_or_speed_mps"
    )
    vehicle_ahead_gap_m: float | None = _default("keep_lateral", "vehicle_ahead_gap_m")
    vehicle_ahead_or_speed_mps: float | None = _default(
        "keep_lateral", "vehicle_ahead_or_speed_mps"
    )
    bicycle_behind_gap_m: float | None = _default("keep_lateral", "bicycle_behind_gap_m")
    bicycle_behind_or_speed_mps: float | None = _default(
        "keep_lateral", "bicycle_behind_or_speed_mps"
    )
    bicycle_ahead_gap_m: float | None = _default("keep_lateral", "bicycle_ahead_gap_m")
    bicycle_ahead_or_speed_mps: float | None = _default(
        "keep_lateral", "bicycle_ahead_or_speed_mps"
    )
    motorcycle_behind_gap_m: float | None = _default("keep_lateral", "motorcycle_behind_gap_m")
    motorcycle_behind_or_speed_mps: float | None = _default(
        "keep_lateral", "motorcycle_behind_or_speed_mps"
    )
    motorcycle_ahead_gap_m: float | None = _default("keep_lateral", "motorcycle_ahead_gap_m")
    motorcycle_ahead_or_speed_mps: float | None = _default(
        "keep_lateral", "motorcycle_ahead_or_speed_mps"
    )
    pedestrian_behind_gap_m: float | None = _default("keep_lateral", "pedestrian_behind_gap_m")
    pedestrian_behind_or_speed_mps: float | None = _default(
        "keep_lateral", "pedestrian_behind_or_speed_mps"
    )
    pedestrian_ahead_gap_m: float | None = _default("keep_lateral", "pedestrian_ahead_gap_m")
    pedestrian_ahead_or_speed_mps: float | None = _default(
        "keep_lateral", "pedestrian_ahead_or_speed_mps"
    )

    def __post_init__(self) -> None:
        _validate(self)


@dataclass(frozen=True)
class Steering:
    """The ego's steering, as its vehicle's physics control gives it
    (``core/src/steering.rs``): never the driver's, every one ``None`` by
    default; given, all of it is. A session refuses an ego without it
    (`STLDriverConfig.check_ego`); the runtime lends it as it starts the
    session (`stl_driver.policy.EgoPolicy.lend_vehicle_steering`, from
    ``autoware_carla_scenario.driver.control.VehicleSteering``).

    The model is mini-carla's, as Chaos steers: the ``[-1, 1]`` steer is
    followed at ``input_rate_rise_per_s`` while its magnitude grows (or from
    0) and at ``input_rate_fall_per_s`` while it falls back; the wheels are
    at that input times ``lock_rad`` times the ``curve`` at the speed; the
    vehicle turns on them as a bicycle of ``wheelbase_m``. So the ego turns
    no tighter than ``tan(lock * curve(v)) / wheelbase`` and its path's
    curvature changes no faster than ``rate * lock * curve(v) / wheelbase``.
    """

    #: The front wheels' ``max_steer_angle``, rad.
    lock_rad: float | None = _default("steering", "lock_rad")
    #: Front axle to rear, m.
    wheelbase_m: float | None = _default("steering", "wheelbase_m")
    #: The ``steering_curve``: ``(km/h, share of the lock)`` pairs in
    #: increasing speed.
    curve: tuple[tuple[float, float], ...] | None = _default("steering", "curve")
    #: How fast the steer input may grow, or leave 0, /s.
    input_rate_rise_per_s: float | None = _default("steering", "input_rate_rise_per_s")
    #: How fast it may fall back towards 0, /s.
    input_rate_fall_per_s: float | None = _default("steering", "input_rate_fall_per_s")

    def __post_init__(self) -> None:
        if self.curve is not None:
            object.__setattr__(self, "curve", tuple((float(x), float(y)) for x, y in self.curve))
        _validate(self)

    def missing(self) -> tuple[str, ...]:
        """The settings not given, by name."""
        return tuple(f.name for f in fields(self) if getattr(self, f.name) is None)


@dataclass(frozen=True)
class STLDriverConfig:
    """Everything :class:`~stl_driver.policy.EgoPolicy` needs."""

    #: Speed the policy aims for when nothing else binds. Capped by the posted
    #: limit when the runtime reports one.
    cruise_speed_mps: float = _default(None, "cruise_speed_mps")
    horizon: Horizon = field(default_factory=Horizon)
    limits: Limits = field(default_factory=Limits)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    #: When the turn indicators are switched on and off (`stl_driver.signalling`).
    signalling: Signalling = field(default_factory=Signalling)
    #: When and how a stopped vehicle is passed (`stl_driver.passing`).
    passing: Passing = field(default_factory=Passing)
    #: How slowly a turn through a junction is taken (off by default).
    turning: Turning = field(default_factory=Turning)
    #: How long the ego stands at a stop line no light governs.
    stop_sign: StopSign = field(default_factory=StopSign)
    #: When the ego gives way to a pedestrian at a crosswalk.
    crosswalk: Crosswalk = field(default_factory=Crosswalk)
    #: What other road users may do sideways (RSS lateral; none by default).
    road_users: RoadUsers = field(default_factory=RoadUsers)
    #: A requirement's least gap beside each kind of road user abreast of
    #: the ego, or the speed kept under without it (none by default).
    keep_lateral: KeepLateral = field(default_factory=KeepLateral)
    #: The ego's steering, as its physics control gives it (none by default).
    steering: Steering = field(default_factory=Steering)
    #: The side of the road traffic keeps to, ``"right"`` or ``"left"``: which
    #: turn crosses the oncoming flow and gives way to it at a junction (a left
    #: turn where traffic keeps right, a right turn where it keeps left;
    #: ``docs/RULES.md``, ``yield_at_crosswalk``). ``None`` (the default) is the
    #: side the map says -- the road ``rule`` of the OpenDRIVE the policy's map
    #: set was converted from -- or the right, CARLA's towns', where nothing
    #: says.
    driving_side: Literal["left", "right"] | None = _default(None, "driving_side")

    #: Spacing of the resampled route table. Uniform on purpose: it turns the
    #: differentiable station lookup into index arithmetic.
    route_table_ds_m: float = _default(None, "route_table_ds_m")
    #: Extra table length beyond what the fastest plan could reach, so the
    #: lookup never clamps and never loses its gradient at the end of a route.
    route_table_margin_m: float = _default(None, "route_table_margin_m")

    def __post_init__(self) -> None:
        _validate(self)

    def check_ego(self) -> None:
        """Refuse to drive an ego whose turning is not given: its steering
        (`Steering`, the vehicle's physics) and the tightest its
        specification lets it turn (`Limits.max_curvature_per_m`); nor one
        whose tracking errors are not (`Limits.ego_tracking_error_m`,
        `Limits.accel_tracking_error_mps2`: the vehicle's, measured). None
        has a default.

        Raises:
            ValueError: Naming what is not given.
        """
        missing = self.steering.missing()
        if missing:
            raise ValueError(
                f"the ego's steering is not given ({', '.join(missing)}): it is the "
                "vehicle's, read off its physics control as the session starts "
                "(EgoPolicy.lend_vehicle_steering)"
            )
        if self.limits.max_curvature_per_m is None:
            raise ValueError(
                "limits.max_curvature_per_m is not given: the tightest the ego may turn "
                "is its specification's (the smallest turning radius it gives the ego)"
            )
        for name, what, mode in (
            (
                "ego_tracking_error_m",
                "how far the vehicle's box strays outside its plan's",
                "position",
            ),
            (
                "accel_tracking_error_mps2",
                "how far the vehicle's acceleration strays from its plan's",
                "accel",
            ),
        ):
            if getattr(self.limits, name) is None:
                raise ValueError(
                    f"limits.{name} is not given: it is {what}, measured for each vehicle "
                    "(stl_driver.config's table, by blueprint); for one not measured, measure "
                    f"it from its runs (stl_driver/tools/measure_errors.py {mode}) and set "
                    f"limits.{name}"
                )
        limits = self.limits
        if limits.rss_response_s is None:
            for name in ("replan_period_s", "tick_s"):
                if getattr(limits, name) is None:
                    raise ValueError(
                        f"limits.{name} is not given: it is the session's timing, which the "
                        "runtime lends as the session starts (EgoPolicy.lend_session_timing); "
                        "the ego's response time (limits.rss_response_s) is reckoned from it"
                    )
            if limits.actuation_lag_s is None:
                raise ValueError(
                    "limits.actuation_lag_s is not given: it is how far the vehicle's "
                    "acceleration lags behind the plan's command, measured for each vehicle "
                    "(stl_driver.config's table, by blueprint); for one not measured, measure "
                    "it from its runs (stl_driver/tools/measure_errors.py latency, its lag_s) "
                    "and set limits.actuation_lag_s"
                )

    def target_speed_mps(
        self, speed_limit_mps: float, velocity_limit_mps: float | None = None
    ) -> float:
        """The speed to aim for, given what the runtime reports as the limits.

        ``velocity_limit_mps`` is the one the runtime sets for the ego (a
        scenario's, as Autoware is given one), ``None`` when it sets none. Set,
        it is the speed to aim for, in place of both the cruise speed and the
        posted limit: the run chose it, and on a test track what is "posted"
        is the simulator's default.
        """
        if velocity_limit_mps is not None:
            return max(0.0, float(velocity_limit_mps))
        limit = (
            float(speed_limit_mps) if speed_limit_mps > 0.0 else self.limits.default_speed_limit_mps
        )
        return min(self.cruise_speed_mps, limit)

    def route_table_length_m(self, velocity_limit_mps: float | None = None) -> float:
        """How far the resampled route must reach to cover any plan."""
        return (
            self._top_speed_mps(velocity_limit_mps) * self.horizon.duration_s
            + self.route_table_margin_m
        )

    def actor_reach_m(self, velocity_limit_mps: float | None = None) -> float:
        """How near a predicted disc must come to be kept for `collision_free`.

        The ego's own reach -- the top speed over the horizon, plus the front
        of the car and `Limits.clearance_m` -- floored at
        `Limits.actor_reach_m`. At a 20 m/s cruise it is 84.35 m plus the
        clearance, where a fixed 60 left out of the check traffic the plan
        could reach within the horizon.
        """
        limits = self.limits
        reach = (
            self._top_speed_mps(velocity_limit_mps) * self.horizon.duration_s
            + limits.ego_front_m()
            + limits.clearance_m()
        )
        return max(limits.actor_reach_m, reach)

    def _top_speed_mps(self, velocity_limit_mps: float | None = None) -> float:
        """The fastest a plan is expected to go: the cruise speed, or the
        fallback speed limit if that is higher, or the velocity limit the
        runtime set if that is higher still."""
        top = max(self.cruise_speed_mps, self.limits.default_speed_limit_mps)
        if velocity_limit_mps is not None:
            top = max(top, float(velocity_limit_mps))
        return top

    def paced_progress_target_m(self, target_speed_mps: float, current_speed_mps: float) -> float:
        """Distance `makes_progress` asks for under a velocity limit the runtime set.

        `Limits.pace_fraction` of the distance covered by speeding up from the
        current speed to the target at `Limits.pace_accel_mps2` and holding it
        to the horizon's end -- so that at the target it is that fraction of
        the target's own distance, and from rest a pull-away `comfort` allows.

        Above the target, that fraction of holding the target: no more than
        `speed_limit` allows. It used to be the distance of slowing down from
        the current speed at the same pace, which lies over the limit, so
        `makes_progress` paid for every metre of it that the vehicle did not
        shed and outbid `speed_limit` -- a velocity limit set below the
        current speed, a stop request (0) included, was driven through.
        """
        limits = self.limits
        target = max(0.0, float(target_speed_mps))
        v0 = min(max(0.0, float(current_speed_mps)), target)
        duration = self.horizon.duration_s
        ramp_s = min(duration, (target - v0) / limits.pace_accel_mps2)
        ramp_m = v0 * ramp_s + 0.5 * limits.pace_accel_mps2 * ramp_s**2
        end_speed = v0 + limits.pace_accel_mps2 * ramp_s
        return limits.pace_fraction * (ramp_m + end_speed * (duration - ramp_s))

    def progress_target_m(self, target_speed_mps: float, current_speed_mps: float) -> float:
        """Distance `makes_progress` asks the plan to cover.

        Scaled by the speed we are *starting* from, not just the one we are
        aiming for.  A target of ``fraction * v_target * duration`` is simply
        unreachable from a standstill -- the acceleration limit caps a
        four-second pull-away well below it -- so the rule would be violated
        by every plan and the specification would be asking for the
        impossible.  Averaging the two speeds is the distance a smooth
        acceleration from one to the other would cover.

        Above the target, the start counts as the target, as in
        :meth:`paced_progress_target_m`: no more than `speed_limit` allows.
        """
        target = max(0.0, float(target_speed_mps))
        average = 0.5 * (min(max(0.0, float(current_speed_mps)), target) + target)
        return self.limits.progress_fraction * average * self.horizon.duration_s


def config_to_json(config: STLDriverConfig) -> str:
    """``config`` as the core reads it (JSON)."""
    return _dumps(asdict(config))


def config_from_json(text: str) -> STLDriverConfig:
    """The config the core wrote as ``text``; the settings it ignores dropped."""
    return _build(STLDriverConfig, json.loads(text), None)


def _number(value: Any) -> Any:
    if isinstance(value, str) and value in ("nan", "inf", "-inf"):
        return float(value)
    return value


def _build(cls: Any, values: Mapping[str, Any], section: str | None) -> Any:
    ignored = IGNORED_SETTINGS.get(section or "", ())
    kwargs: dict[str, Any] = {}
    for item in fields(cls):
        value = values[item.name]
        current = item.default_factory() if callable(item.default_factory) else None
        if is_dataclass(current):
            kwargs[item.name] = _build(type(current), value, item.name)
        else:
            kwargs[item.name] = _number(value)
    unknown = set(values) - set(kwargs) - set(ignored)
    if unknown:
        raise RuntimeError(f"the core has settings {sorted(unknown)} that config.py lacks")
    return cls(**kwargs)


def config_from_mapping(
    mapping: Mapping[str, Any], base: STLDriverConfig | None = None
) -> STLDriverConfig:
    """*base* (the defaults if ``None``) with the settings *mapping* names changed.

    *mapping* is nested the way the dataclasses are -- ``{"cruise_speed_mps":
    11.1, "limits": {"max_accel_mps2": 1.0}}`` -- so a settings file (JSON or
    YAML) written by hand or by a tool sets a few fields and keeps the rest.
    The core merges and validates it (``config_from_value``).

    Raises:
        ValueError: A key that is no setting, a mapping where a value goes (or
            the reverse), a value of the wrong type, or one the checks refuse.
    """
    _refuse_non_numbers(mapping, _DEFAULTS, "config")
    merged = _core.config_from_mapping(
        _dumps(mapping), None if base is None else config_to_json(base)
    )
    return config_from_json(merged)
