# SPDX-License-Identifier: Apache-2.0
"""A settings mapping changes the fields it names and keeps the rest.

The runtime passes a settings file's ``config`` as is (``driver.policy_settings``
in autoware_carla_scenario, ``stl-driver serve --settings``), so a mistake in it
is refused by name rather than ignored.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from typing import Any

import pytest

from stl_driver.config import (
    ACCEL_TRACKING_ERROR_MPS2,
    ACTUATION_LAG_S,
    EGO_TRACKING_ERROR_M,
    Horizon,
    Limits,
    OptimizerConfig,
    RoadUsers,
    Steering,
    STLDriverConfig,
    accel_tracking_error_mps2,
    actuation_lag_s,
    config_from_mapping,
    config_to_json,
    ego_tracking_error_m,
)
from stl_driver.policy import EgoPolicy
from stl_driver.rules import build_rules


def test_the_fields_named_change_and_the_rest_are_kept():
    config = config_from_mapping(
        {"cruise_speed_mps": 11, "limits": {"max_accel_mps2": 1.0, "max_jerk_mps3": 2}}
    )
    default = STLDriverConfig()
    assert config.cruise_speed_mps == 11.0
    assert isinstance(config.cruise_speed_mps, float)
    assert config.limits.max_accel_mps2 == 1.0
    assert config.limits.max_jerk_mps3 == 2.0
    assert config.limits.max_decel_mps2 == default.limits.max_decel_mps2
    assert config.horizon == default.horizon


def test_a_base_is_changed_rather_than_the_defaults():
    base = config_from_mapping({"cruise_speed_mps": 5.0})
    config = config_from_mapping({"optimizer": {"n_samples": 32}}, base)
    assert (config.cruise_speed_mps, config.optimizer.n_samples) == (5.0, 32)


@pytest.mark.parametrize(
    ("mapping", "match"),
    [
        ({"cruise_speed": 5.0}, r"config.cruise_speed is no setting"),
        ({"limits": {"max_acel_mps2": 1.0}}, r"config.limits.max_acel_mps2 is no setting"),
        ({"limits": 1.0}, r"config.limits must be a mapping"),
        ({"cruise_speed_mps": {"x": 1}}, r"config.cruise_speed_mps must be a number"),
        ({"cruise_speed_mps": True}, r"config.cruise_speed_mps must be float"),
        ({"optimizer": {"n_samples": 3.5}}, r"must be a whole number"),
        ({"optimizer": {"compile_search": 1}}, r"compile_search must be bool"),
        ({"limits": {"max_accel_mps2": -1.0}}, r"max_accel_mps2"),
        # A field that defaults to None is typed by its annotation, and a
        # string field by its default -- `device` too, which is still read
        # from a settings file but ignored.
        ({"optimizer": {"time_budget_s": "0.05"}}, r"config.optimizer.time_budget_s must be"),
        ({"optimizer": {"time_budget_s": True}}, r"config.optimizer.time_budget_s must be"),
        ({"optimizer": {"device": 7}}, r"config.optimizer.device must be str"),
        ({"optimizer": {"device": None}}, r"config.optimizer.device must be str"),
        ({"optimizer": {"n_samples": None}}, r"config.optimizer.n_samples must be a number"),
        # A number that does not convert is refused by name, not as OverflowError.
        ({"optimizer": {"seed": float("inf")}}, r"config.optimizer.seed must be a finite"),
        ({"optimizer": {"seed": float("nan")}}, r"config.optimizer.seed must be a finite"),
        ({"optimizer": {"seed": 10**400}}, r"config.optimizer.seed must be from"),
        ({"optimizer": {"seed": 2**64}}, r"config.optimizer.seed must be from"),
        ({"optimizer": {"seed": -(2**63) - 1}}, r"config.optimizer.seed must be from"),
        ({"cruise_speed_mps": 10**400}, r"config.cruise_speed_mps must be a finite"),
        # And `OptimizerConfig` checks its ranges.
        (
            {"optimizer": {"time_budget_s": float("nan")}},
            r"config.optimizer.time_budget_s must be positive",
        ),
        ({"optimizer": {"time_budget_s": 0.0}}, r"config.optimizer.time_budget_s must be positive"),
        (
            {"optimizer": {"torch_threads": -3}},
            r"config.optimizer.torch_threads must be at least 1",
        ),
        ({"optimizer": {"torch_threads": 0}}, r"torch_threads must be at least 1"),
        ({"optimizer": {"n_samples": 0}}, r"n_samples must be at least 1"),
        ({"optimizer": {"n_refine_seeds": 0}}, r"n_refine_seeds must be at least 1"),
        ({"optimizer": {"n_refine_steps": -1}}, r"n_refine_steps must not be negative"),
        ({"optimizer": {"n_reported_candidates": -5}}, r"n_reported_candidates must not be"),
        ({"optimizer": {"learning_rate": -0.1}}, r"learning_rate must be finite"),
        ({"optimizer": {"learning_rate": float("nan")}}, r"learning_rate must be finite"),
        ({"optimizer": {"fallback_window_s": float("inf")}}, r"fallback_window_s must be"),
        ({"optimizer": {"continuity_margin": -0.3}}, r"continuity_margin must be"),
        ({"optimizer": {"temperature_start": 0.0}}, r"temperature_start must be positive"),
        ({"optimizer": {"temperature_end": float("nan")}}, r"temperature_end must be positive"),
        # Range errors name the dotted key, whichever dataclass raises them.
        ({"limits": {"max_accel_mps2": -1.0}}, r"config.limits.max_accel_mps2 must be positive"),
        ({"horizon": {"n_steps": 0}}, r"config.horizon.n_steps must be positive"),
        ({"signalling": {"off_deg": 170.0}}, r"config.signalling: need 0 < off_deg"),
        ({"turning": {"speed_mps": 0.0}}, r"config.turning.speed_mps must be positive or None"),
    ],
)
def test_a_mistake_is_refused_by_name(mapping, match):
    with pytest.raises(ValueError, match=match):
        config_from_mapping(mapping)


# The texts the core reads as numbers (how config.py writes the ones JSON
# cannot carry); YAML 1.1 reads an unquoted nan or inf as one of them.
NUMBER_TEXTS = ["nan", "inf", "-inf", "int:40", "5"]


@pytest.mark.parametrize("text", NUMBER_TEXTS)
@pytest.mark.parametrize(
    "place",
    [
        "cruise_speed_mps",
        "limits.collision_margin_m",
        "limits.max_accel_mps2",
        "limits.time_headway_s",
        "horizon.n_steps",
        "horizon.step_s",
        "optimizer.seed",
        "optimizer.time_budget_s",
        "optimizer.torch_threads",
        "passing.wait_s",
        "signalling.off_deg",
        "turning.speed_mps",
    ],
)
def test_a_string_is_no_number(place, text):
    """A string in a number's place is refused by its dotted key (#3597)."""
    *sections, name = place.split(".")
    mapping: dict = {name: text}
    for section in reversed(sections):
        mapping = {section: mapping}
    message = f"config.{place} must be a number, got '{text}'"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config_from_mapping(mapping)


class _Reprs:
    """An object JSON cannot hold, which therefore reaches the core as its
    ``repr`` -- as numpy 1.x's ``np.float32("nan")`` reaches it as ``nan``."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


@pytest.mark.parametrize("text", NUMBER_TEXTS)
def test_an_object_whose_repr_reads_as_a_number_is_no_number(text):
    message = f"config.limits.collision_margin_m must be a number, got {text}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config_from_mapping({"limits": {"collision_margin_m": _Reprs(text)}})
    message = f"config.horizon.n_steps must be a number, got {text}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config_from_mapping({"horizon": {"n_steps": _Reprs(text)}})
    message = f"n_steps must be a number, got {text}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        Horizon(n_steps=_Reprs(text))  # type: ignore[arg-type]


def test_every_number_setting_refuses_a_string():
    defaults = json.loads(config_to_json(STLDriverConfig()))
    # Every leaf that is no bool and no str is a number (or None, for
    # `optimizer.time_budget_s`, a float or None) -- but `driving_side`, a
    # text or None.
    texts = {"driving_side"}
    expected = sum(
        not isinstance(value, bool | str)
        for section, values in defaults.items()
        if section not in texts
        for value in (values.values() if isinstance(values, dict) else [values])
    )
    checked = 0
    for section, values in defaults.items():
        if section in texts:
            continue
        for name, value in values.items() if isinstance(values, dict) else [(None, values)]:
            if isinstance(value, bool) or isinstance(value, str):
                continue
            place = section if name is None else f"{section}.{name}"
            mapping = {section: "nan"} if name is None else {section: {name: "nan"}}
            with pytest.raises(
                ValueError, match=f"^{re.escape(f'config.{place} must be a number')}"
            ):
                config_from_mapping(mapping)
            checked += 1
    assert checked == expected
    assert expected >= 28


def test_a_dataclass_refuses_a_string_for_a_number():
    with pytest.raises(
        ValueError, match="^" + re.escape("collision_margin_m must be a number, got 'inf'")
    ):
        Limits(collision_margin_m="inf")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="^" + re.escape("n_steps must be a number, got 'int:40'")):
        Horizon(n_steps="int:40")  # type: ignore[arg-type]


def test_a_real_infinity_still_travels():
    """A non-finite float the checks allow is still a number, both ways."""
    config = config_from_mapping({"limits": {"collision_margin_m": math.inf}})
    assert config.limits.collision_margin_m == math.inf
    again = config_from_mapping({"cruise_speed_mps": 6.0}, config)
    assert again.limits.collision_margin_m == math.inf
    assert Limits(collision_margin_m=math.inf).collision_margin_m == math.inf


def test_a_string_setting_still_takes_a_string():
    for text in NUMBER_TEXTS:
        config_from_mapping({"optimizer": {"device": text}})


def test_the_optimizer_takes_what_it_supports():
    optimizer = config_from_mapping(
        {
            "optimizer": {
                "time_budget_s": 0.06,
                "device": "auto",
                "seed": 7.0,
                "n_refine_steps": 0,
                "n_reported_candidates": 0,
                "learning_rate": 0,
                "continuity_margin": 0,
                "fallback_window_s": 0,
            }
        }
    ).optimizer
    assert optimizer.time_budget_s == 0.06
    assert optimizer.seed == 7
    assert isinstance(optimizer.seed, int)
    assert (optimizer.n_refine_steps, optimizer.n_reported_candidates) == (0, 0)
    assert optimizer.learning_rate == 0.0
    # The whole range torch's seeding took, with no detour through float; a
    # negative seed is the unsigned number with its bits, as torch read it.
    assert config_from_mapping({"optimizer": {"seed": 2**64 - 1}}).optimizer.seed == 2**64 - 1
    assert config_from_mapping({"optimizer": {"seed": -(2**63)}}).optimizer.seed == 2**63
    assert config_from_mapping({"optimizer": {"seed": -1}}).optimizer.seed == 2**64 - 1
    # `device` (like `torch_threads` and `compile_search`) is still accepted.
    config_from_mapping({"optimizer": {"device": "cuda:1", "torch_threads": 2}})
    # An integer budget is a number like any other, and null clears one.
    budgeted = config_from_mapping({"optimizer": {"time_budget_s": 1}})
    assert budgeted.optimizer.time_budget_s == 1.0
    assert isinstance(budgeted.optimizer.time_budget_s, float)
    cleared = config_from_mapping({"optimizer": {"time_budget_s": None}}, budgeted)
    assert cleared.optimizer.time_budget_s is None


def test_the_defaults_are_valid():
    assert OptimizerConfig() == STLDriverConfig().optimizer


def test_a_policy_takes_a_settings_mapping_as_its_config():
    policy = EgoPolicy(config={"limits": {"max_accel_mps2": 1.0}}, cruise_speed_mps=6.0)
    assert policy.config.limits.max_accel_mps2 == 1.0
    assert policy.config.cruise_speed_mps == 6.0


@pytest.mark.parametrize("speed", ["5", "nan", "inf", True])
def test_a_cruise_speed_that_is_no_number_is_refused(speed):
    """`float` would read a settings file's "5" or "nan" (and a bool) as one."""
    message = f"cruise_speed_mps must be a number, got {speed!r}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        EgoPolicy(cruise_speed_mps=speed)


def test_the_turn_speed_cap_is_off_unless_set():
    assert STLDriverConfig().turning.speed_mps is None
    config = config_from_mapping({"turning": {"speed_mps": 2.78}})
    assert config.turning.speed_mps == 2.78
    assert config_from_mapping({"turning": {"speed_mps": None}}, config).turning.speed_mps is None


def test_each_vehicle_has_its_own_box_tracking_error():
    """How far a vehicle's box strays outside its plan's is the vehicle's,
    measured at the box's corners (`tools/measure_errors.py position`): no
    default."""
    assert Limits().ego_tracking_error_m is None
    assert ego_tracking_error_m("vehicle.fuso.mitsubishi") == 0.187
    assert ego_tracking_error_m("vehicle.mini.cooper") == 0.124
    assert ego_tracking_error_m("vehicle.lincoln.mkz") == 0.340
    with pytest.raises(KeyError, match=r"vehicle\.tesla\.model3 is not measured.*position"):
        ego_tracking_error_m("vehicle.tesla.model3")
    with pytest.raises(TypeError):
        EGO_TRACKING_ERROR_M["vehicle.tesla.model3"] = 0.1  # type: ignore[index]
    for vehicle, value in EGO_TRACKING_ERROR_M.items():
        assert 0.0 < value < 2.0, vehicle


def test_the_response_time_is_reckoned_from_the_session_and_the_vehicles_lag():
    """The ego's RSS response time has no default: unless given, it is the
    session's longest wait for a plan and its tick, with the vehicle's lag
    measured from its runs (`tools/measure_errors.py latency`) -- a lag
    below 0 counting as 0."""
    limits = Limits()
    assert limits.rss_response_s is None and limits.actuation_lag_s is None
    assert actuation_lag_s("vehicle.fuso.mitsubishi") == ACTUATION_LAG_S["vehicle.fuso.mitsubishi"]
    assert actuation_lag_s("vehicle.lincoln.mkz") == 0.045
    with pytest.raises(KeyError, match=r"vehicle\.tesla\.model3 is not measured.*latency"):
        actuation_lag_s("vehicle.tesla.model3")
    timed = replace(limits, replan_period_s=0.1, tick_s=0.05, actuation_lag_s=0.07)
    assert timed.rss_response() == pytest.approx(0.22)
    assert replace(timed, actuation_lag_s=-0.013).rss_response() == pytest.approx(0.15)
    assert replace(timed, rss_response_s=0.3).rss_response() == 0.3
    with pytest.raises(ValueError, match="tick_s must be positive"):
        Limits(tick_s=0.0)


@pytest.mark.ego_turning_checked
def test_a_session_reckons_its_response_time_from_its_timing_and_vehicle():
    """The runtime lends the session's timing (`EgoPolicy.lend_session_timing`)
    and the ego's blueprint; the lag is the vehicle's as measured. Without
    the timing, or for a vehicle whose lag is not measured, the session is
    refused, naming what is missing; a response time given is kept."""
    from carla_driver_interface.driver import SessionState

    errors = {"ego_tracking_error_m": 0.3, "accel_tracking_error_mps2": 0.05}
    policy = EgoPolicy(config={"limits": {"max_curvature_per_m": 0.2, **errors}})
    session = SessionState(uuid="lent", seed=0, scene_id="t", cameras={})
    policy.lend_vehicle_steering("lent", MADE_UP_STEERING)
    policy.lend_vehicle_type("lent", "vehicle.fuso.mitsubishi")
    with pytest.raises(
        ValueError, match=r"limits\.replan_period_s is not given.*lend_session_timing"
    ):
        policy.on_session_start(session)
    policy.lend_session_timing("lent", 0.1, 0.05)
    limits = policy.session_config(session).limits
    assert (limits.replan_period_s, limits.tick_s) == (0.1, 0.05)
    assert limits.actuation_lag_s == ACTUATION_LAG_S["vehicle.fuso.mitsubishi"]
    assert limits.rss_response() == pytest.approx(
        0.15 + max(ACTUATION_LAG_S["vehicle.fuso.mitsubishi"], 0.0)
    )
    policy.on_session_start(session)
    policy.on_session_close(session)
    policy.lend_vehicle_steering("lent", MADE_UP_STEERING)
    policy.lend_session_timing("lent", 0.1, 0.05)
    policy.lend_vehicle_type("lent", "vehicle.made.up")
    unmeasured = EgoPolicy(config={"limits": {"max_curvature_per_m": 0.2, **errors}})
    unmeasured.lend_vehicle_steering("lent", MADE_UP_STEERING)
    unmeasured.lend_session_timing("lent", 0.1, 0.05)
    unmeasured.lend_vehicle_type("lent", "vehicle.made.up")
    with pytest.raises(
        ValueError, match=r"actuation_lag_s is not given.*latency.*\(the ego is vehicle\.made\.up\)"
    ):
        unmeasured.on_session_start(session)
    given = EgoPolicy(
        config={"limits": {"max_curvature_per_m": 0.2, "rss_response_s": 0.4, **errors}}
    )
    given.lend_vehicle_steering("lent", MADE_UP_STEERING)
    given.lend_vehicle_type("lent", "vehicle.made.up")
    assert given.session_config(session).limits.rss_response() == 0.4
    given.on_session_start(session)
    given.on_session_close(session)
    with pytest.raises(ValueError, match="timing must be positive"):
        given.lend_session_timing("lent", 0.0, 0.05)


#: A made-up vehicle's steering: none of it any real vehicle's.
MADE_UP_STEERING = {
    "lock_rad": math.radians(40.0),
    "wheelbase_m": 3.0,
    "curve": ((0.0, 1.0), (50.0, 0.5)),
    "input_rate_rise_per_s": 2.0,
    "input_rate_fall_per_s": 4.0,
}


@pytest.mark.ego_turning_checked
def test_the_egos_turning_is_the_vehicles_and_the_specifications():
    """How tight and how fast the ego's path may bend has no default: its
    steering is its vehicle's, lent as the session starts, and the tightest
    turn its specification's; a session without either is refused, and
    steering is given all or not at all."""
    assert Steering().missing() == tuple(MADE_UP_STEERING)
    assert Limits().max_curvature_per_m is None
    with pytest.raises(ValueError, match=r"steering.*curve not given"):
        Steering(**{**MADE_UP_STEERING, "curve": None})
    with pytest.raises(ValueError, match=r"increasing speed"):
        Steering(**{**MADE_UP_STEERING, "curve": ((20.0, 1.0), (10.0, 0.5))})
    with pytest.raises(ValueError, match=r"lock_rad must be finite and positive"):
        Steering(**{**MADE_UP_STEERING, "lock_rad": 0.0})
    with pytest.raises(ValueError, match=r"the ego's steering is not given"):
        STLDriverConfig().check_ego()
    steered = STLDriverConfig(steering=Steering(**MADE_UP_STEERING))
    with pytest.raises(ValueError, match=r"limits\.max_curvature_per_m is not given"):
        steered.check_ego()
    from dataclasses import replace

    turned = replace(steered, limits=replace(steered.limits, max_curvature_per_m=0.2))
    with pytest.raises(
        ValueError,
        match=r"limits\.ego_tracking_error_m is not given.*measure_errors\.py position",
    ):
        turned.check_ego()
    tracked = replace(turned, limits=replace(turned.limits, ego_tracking_error_m=0.3))
    with pytest.raises(
        ValueError,
        match=r"limits\.accel_tracking_error_mps2 is not given.*measure_errors\.py accel",
    ):
        tracked.check_ego()
    ready = replace(
        tracked, limits=replace(tracked.limits, accel_tracking_error_mps2=0.05, rss_response_s=0.15)
    )
    ready.check_ego()
    # Through the core and back, as a settings file gives it.
    assert config_from_mapping({"steering": dict(MADE_UP_STEERING)}).steering == Steering(
        **MADE_UP_STEERING
    )

    from carla_driver_interface.driver import SessionState

    policy = EgoPolicy(
        config={
            "limits": {
                "max_curvature_per_m": 0.2,
                "ego_tracking_error_m": 0.3,
                "accel_tracking_error_mps2": 0.05,
                "rss_response_s": 0.15,
            }
        }
    )
    session = SessionState(uuid="lent", seed=0, scene_id="t", cameras={})
    with pytest.raises(ValueError, match=r"the ego's steering is not given"):
        policy.on_session_start(session)
    policy.lend_vehicle_steering("lent", MADE_UP_STEERING)
    assert policy.session_config(session).steering == Steering(**MADE_UP_STEERING)
    policy.on_session_start(session)
    policy.on_session_close(session)
    assert policy.session_config(session).steering == Steering()


@pytest.mark.road_users_checked
def test_road_users_have_no_bounds_but_the_scenarios():
    """Every bound of another road user is the scenario's: none by default,
    and a kind with no lateral bound or no braking bound is refused."""
    users = RoadUsers()
    assert all(v is None for v in vars(users).values())
    with pytest.raises(ValueError, match="vehicle_lateral_speed_max_mps"):
        users.check("vehicle")
    users = RoadUsers(vehicle_lateral_speed_max_mps=1.8)
    with pytest.raises(ValueError, match="vehicle_decel_max_mps2"):
        users.check("vehicle")
    users = RoadUsers(vehicle_lateral_speed_max_mps=1.8, vehicle_decel_max_mps2=6.0)
    users.check("vehicle")
    with pytest.raises(ValueError, match="pedestrian_lateral"):
        users.check("pedestrian")
    RoadUsers(pedestrian_lateral_accel_max_mps2=1.0, pedestrian_decel_max_mps2=2.0).check(
        "pedestrian"
    )
    with pytest.raises(ValueError, match="bicycle_lateral_decel_mps2 must be finite and positive"):
        RoadUsers(bicycle_lateral_decel_mps2=0.0)
    config = config_from_mapping({"road_users": {"vehicle_lateral_speed_max_mps": 1.8}})
    assert config.road_users.vehicle_lateral_speed_max_mps == 1.8
    # The ego's committed braking is the plans' own bound, not a setting.
    with pytest.raises(ValueError, match="rss_brake_mps2 is no setting"):
        config_from_mapping({"limits": {"rss_brake_mps2": 4.0}})


def test_each_vehicle_has_its_own_tracking_error():
    """How far a vehicle's acceleration strays from the plan's is the vehicle's:
    no default, a vehicle measured is looked up by its blueprint; one not
    measured has none (#4321)."""
    assert Limits().accel_tracking_error_mps2 is None
    assert accel_tracking_error_mps2("vehicle.mini.cooper") == 0.047
    assert accel_tracking_error_mps2("vehicle.fuso.mitsubishi") == 0.037
    assert accel_tracking_error_mps2("vehicle.lincoln.mkz") == 0.032
    with pytest.raises(KeyError, match=r"vehicle\.tesla\.model3 is not measured.*accel"):
        accel_tracking_error_mps2("vehicle.tesla.model3")
    with pytest.raises(TypeError):
        ACCEL_TRACKING_ERROR_MPS2["vehicle.tesla.model3"] = 0.1  # type: ignore[index]
    for vehicle, value in ACCEL_TRACKING_ERROR_MPS2.items():
        # A value the settings accept, below every bound a requirement sets here
        limits = config_from_mapping({"limits": {"accel_tracking_error_mps2": value}}).limits
        assert limits.accel_tracking_error_mps2 == value, vehicle


@pytest.mark.ego_turning_checked
def test_a_session_takes_the_tracking_errors_of_its_vehicle():
    """A session's tracking errors not given in the policy's limits are its
    vehicle's as measured, by the blueprint the runtime lends
    (`EgoPolicy.lend_vehicle_type`); one given is kept; a vehicle measured
    for neither, with neither given, is refused, naming it and how to
    measure it."""
    from carla_driver_interface.driver import SessionState

    turning = {"max_curvature_per_m": 0.2, "rss_response_s": 0.15}
    policy = EgoPolicy(config={"limits": turning})
    session = SessionState(uuid="lent", seed=0, scene_id="t", cameras={})
    policy.lend_vehicle_steering("lent", MADE_UP_STEERING)
    with pytest.raises(ValueError, match=r"ego_tracking_error_m is not given"):
        policy.on_session_start(session)
    policy.lend_vehicle_type("lent", "vehicle.made.up")
    with pytest.raises(
        ValueError,
        match=r"ego_tracking_error_m is not given.*position.*\(the ego is vehicle\.made\.up\)",
    ):
        policy.on_session_start(session)
    policy.lend_vehicle_type("lent", "vehicle.fuso.mitsubishi")
    limits = policy.session_config(session).limits
    assert limits.ego_tracking_error_m == EGO_TRACKING_ERROR_M["vehicle.fuso.mitsubishi"]
    assert limits.accel_tracking_error_mps2 == ACCEL_TRACKING_ERROR_MPS2["vehicle.fuso.mitsubishi"]
    policy.on_session_start(session)
    policy.on_session_close(session)
    # Measured for the acceleration only: the box's is refused.
    policy.lend_vehicle_steering("lent", MADE_UP_STEERING)
    policy.lend_vehicle_type("lent", "vehicle.mini.cooper")
    if "vehicle.mini.cooper" not in EGO_TRACKING_ERROR_M:
        with pytest.raises(ValueError, match=r"ego_tracking_error_m.*vehicle\.mini\.cooper"):
            policy.on_session_start(session)
    # One given per run is kept over the table's.
    given = EgoPolicy(config={"limits": {**turning, "ego_tracking_error_m": 0.4}})
    given.lend_vehicle_steering("lent", MADE_UP_STEERING)
    given.lend_vehicle_type("lent", "vehicle.mini.cooper")
    limits = given.session_config(session).limits
    assert limits.ego_tracking_error_m == 0.4
    assert limits.accel_tracking_error_mps2 == ACCEL_TRACKING_ERROR_MPS2["vehicle.mini.cooper"]
    given.on_session_start(session)
    given.on_session_close(session)
    assert given.session_config(session).limits.ego_tracking_error_m == 0.4


def test_traffic_keeps_to_the_side_the_settings_say_else_to_the_maps():
    """`driving_side` is unset by default: the map's side, or the right."""
    assert STLDriverConfig().driving_side is None
    left = config_from_mapping({"driving_side": "left"})
    assert left.driving_side == "left"
    assert json.loads(config_to_json(left))["driving_side"] == "left"
    assert config_from_mapping({"driving_side": "right"}, left).driving_side == "right"
    assert config_from_mapping({"driving_side": None}, left).driving_side is None
    # A settings file's `config` reaches the policy, and the core.
    policy = EgoPolicy(config={"driving_side": "left"})
    assert policy.config.driving_side == "left"
    assert json.loads(policy._driver_args[0])["driving_side"] == "left"


@pytest.mark.parametrize(
    ("mapping", "message"),
    [
        ({"driving_side": "LHT"}, "config.driving_side must be 'left' or 'right', got 'LHT'"),
        ({"driving_side": "nan"}, "config.driving_side must be 'left' or 'right', got 'nan'"),
        ({"driving_side": 1}, "config.driving_side must be str or None, got 1"),
    ],
)
def test_a_driving_side_that_is_neither_side_is_refused(mapping, message):
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        config_from_mapping(mapping)


def test_a_config_refuses_a_driving_side_that_is_neither_side():
    up: Any = "up"
    message = "driving_side must be 'left' or 'right', got 'up'"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        STLDriverConfig(driving_side=up)


def test_a_time_headway_is_no_requirement_unless_given():
    """`limits.time_headway_s` is the scenario's: no rule by default, a
    positive number or ``None`` when given."""
    assert Limits().time_headway_s is None
    assert "time_headway" not in [rule.name for rule in build_rules(STLDriverConfig())]
    config = config_from_mapping({"limits": {"time_headway_s": 2}})
    assert config.limits.time_headway_s == 2.0
    rule = next(rule for rule in build_rules(config) if rule.name == "time_headway")
    assert rule.priority > 0
    assert not rule.hard
    cleared = config_from_mapping({"limits": {"time_headway_s": None}}, config)
    assert cleared.limits.time_headway_s is None
    with pytest.raises(ValueError, match="time_headway_s must be positive"):
        config_from_mapping({"limits": {"time_headway_s": 0.0}})
