# SPDX-License-Identifier: Apache-2.0
"""The Python side and the Rust core agree, and the binding behaves.

- The config: Python's dataclasses have exactly the core's fields (less the
  torch-only settings the core ignores), with the core's defaults, and a
  config survives the round trip through the core unchanged.
- The rules: what `stl_driver.rules` builds in the DSL is, formula for
  formula, the core's built-in specification (`core/src/rules.rs`).
- A step through `_core` reproduces the Rust golden fixtures
  (`core/tests/fixtures/policy.json`) as the Rust golden test does.
- A step releases the GIL, and the core's refusals are Python exceptions.
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from dataclasses import asdict, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from stl_driver import _core
from stl_driver.config import (
    IGNORED_SETTINGS,
    Limits,
    STLDriverConfig,
    config_from_json,
    config_from_mapping,
    config_to_json,
)
from stl_driver.rules import build_passing_rules, build_rules, build_signalling_rules
from stl_driver.stl import (
    SCHEMAS,
    Always,
    And,
    Col,
    Eventually,
    Implies,
    Not,
    Or,
    PCol,
    Rule,
    RuleSet,
    SCol,
    column,
    validate_rules,
)
from tests.conftest import made_up_ego

FIXTURES = Path(__file__).resolve().parents[1] / "core" / "tests" / "fixtures"
#: A config a driver drives by: the default's, with the made-up ego's turning.
EGO = config_to_json(made_up_ego(STLDriverConfig()))

# -- the config ----------------------------------------------------------------


def _field_tree(cls: Any) -> dict[str, Any]:
    tree: dict[str, Any] = {}
    for item in fields(cls):
        default = item.default_factory() if callable(item.default_factory) else None
        tree[item.name] = _field_tree(type(default)) if is_dataclass(default) else None
    return tree


def _key_tree(values: dict[str, Any], section: str | None = None) -> dict[str, Any]:
    ignored = IGNORED_SETTINGS.get(section or "", ())
    return {
        key: _key_tree(value, key) if isinstance(value, dict) else None
        for key, value in values.items()
        if key not in ignored
    }


def test_the_config_has_the_cores_fields():
    defaults = json.loads(_core.config_defaults())
    assert _field_tree(STLDriverConfig) == _key_tree(defaults)


def test_the_config_has_the_cores_defaults():
    defaults = json.loads(_core.config_defaults())
    for section, values in asdict(STLDriverConfig()).items():
        if isinstance(values, dict):
            for name, value in values.items():
                assert value == defaults[section][name], f"{section}.{name}"
        else:
            assert values == defaults[section], section


def test_a_config_round_trips_through_the_core():
    config = config_from_mapping(
        {
            "cruise_speed_mps": 11.1,
            "horizon": {"n_steps": 30},
            "limits": {"route_ends_within_m": 0.0, "max_accel_mps2": 1.5},
            "optimizer": {"time_budget_s": 0.05},
            "signalling": {"lookahead_m": 30.0},
            "passing": {"wait_s": 2.0},
        }
    )
    assert config_from_json(config_to_json(config)) == config
    driver = _core.Driver(config_to_json(made_up_ego(config)))
    assert config_from_json(driver.config()) == made_up_ego(config)


def test_the_torch_settings_load_and_are_ignored():
    config = config_from_mapping(
        {"optimizer": {"torch_threads": 2, "compile_search": False, "device": "cuda"}}
    )
    assert config == STLDriverConfig()


def test_a_config_mistake_is_a_value_error_worded_by_the_core():
    with pytest.raises(ValueError, match="config.limits.max_acel_mps2 is no setting"):
        config_from_mapping({"limits": {"max_acel_mps2": 1.0}})
    with pytest.raises(ValueError, match="gate_magnitude_m must be finite, got nan"):
        Limits(gate_magnitude_m=math.nan)
    with pytest.raises(ValueError, match="cruise_speed_mps must be positive, got -inf"):
        replace(STLDriverConfig(), cruise_speed_mps=-math.inf)
    with pytest.raises(ValueError, match="config"):
        _core.Driver("{not json")


# -- the rules -----------------------------------------------------------------

CONFIGS = {
    "default": {},
    "other": {
        "horizon": {"n_steps": 30, "step_s": 0.2},
        "limits": {"lane_half_width_m": 1.5, "max_decel_mps2": 3.0, "default_speed_limit_mps": 11},
        "signalling": {"lookahead_m": 30.0, "on_deg": 35.0},
        "passing": {"wait_s": 2.0},
    },
    "turn speed cap": {"turning": {"speed_mps": 2.78}},
    "time headway": {"turning": {"speed_mps": 2.78}, "limits": {"time_headway_s": 1.5}},
}


@pytest.mark.parametrize("which", sorted(CONFIGS))
@pytest.mark.parametrize(
    ("python", "rust"),
    [
        (build_rules, _core.build_rules),
        (build_signalling_rules, _core.build_signalling_rules),
        (build_passing_rules, _core.build_passing_rules),
    ],
    ids=["driving", "signalling", "passing"],
)
def test_rules_py_is_the_cores_built_in_specification(which, python, rust):
    """`rules.py` and `core/src/rules.rs` say the same thing. If this fails
    after an edit to `rules.py`, make the same edit to `rules.rs` -- or keep it
    as an experiment: the policy drives by `rules.py` either way."""
    config = config_from_mapping(CONFIGS[which])
    ours = json.loads(RuleSet(python(config)).to_json())
    theirs = json.loads(rust(config_to_json(config)))
    assert [rule["name"] for rule in ours] == [rule["name"] for rule in theirs]
    for mine, core in zip(ours, theirs, strict=True):
        assert mine == core, mine["name"]


def test_the_column_enums_are_the_cores():
    for enum, kind in SCHEMAS.items():
        assert [member.name.lower() for member in enum] == _core.columns(kind)


def test_a_policy_drives_by_the_rules_it_was_given():
    driver = _core.Driver(EGO, RuleSet(build_rules(STLDriverConfig())).to_json())
    assert [rule["name"] for rule in json.loads(driver.rules())] == [
        rule.name for rule in build_rules(STLDriverConfig())
    ]
    names = [rule["name"] for rule in json.loads(driver.rules("signalling"))]
    assert names == [rule.name for rule in build_signalling_rules(STLDriverConfig())]


def _signal(rows: int = 10, **columns: list[float] | float) -> list[list[float]]:
    signal = [[0.0] * len(Col) for _ in range(rows)]
    for name, values in columns.items():
        index = Col[name.upper()]
        for t in range(rows):
            signal[t][index] = values[t] if isinstance(values, list) else values
    return signal


def test_formulas_evaluate_through_the_core():
    speed = column("speed", Col.SPEED)
    signal = _signal(speed=[float(t) for t in range(10)])
    assert (speed > 2.0).robustness(signal) == pytest.approx(-2.0)
    assert (speed < 2.0).robustness(signal) == pytest.approx(2.0)
    assert Always(speed > 2.0).robustness(signal) == pytest.approx(-2.0)
    assert Eventually(speed > 2.0).robustness(signal) == pytest.approx(7.0)
    assert Eventually(speed > 2.0, interval=[0, 3]).robustness(signal) == pytest.approx(1.0)
    assert Always(speed > 2.0, interval=[4, None]).robustness(signal) == pytest.approx(2.0)
    assert Not(speed > 2.0).robustness(signal) == pytest.approx(2.0)
    assert (~(speed > 2.0)).robustness(signal) == pytest.approx(2.0)
    both = (speed > 1.0) & (speed < 5.0)
    assert both == And(speed > 1.0, speed < 5.0)
    assert both.robustness(signal) == pytest.approx(-1.0)
    assert ((speed > 1.0) | (speed < 5.0)).robustness(signal) == pytest.approx(5.0)
    assert Or(speed > 1.0, speed < 5.0) == (speed > 1.0) | (speed < 5.0)
    assert Implies(speed > 1.0, speed > 3.0).robustness(signal) == pytest.approx(1.0)
    assert Always(speed > 2.0).trace(signal) == pytest.approx([t - 2.0 for t in range(10)])
    # Smoothed, it lies between the values it smooths.
    soft = Always(speed > 2.0).robustness(signal, temperature=2.0)
    assert -2.0 < soft < 7.0
    # The other two schemas are signals like any other.
    assert (column("blocked", PCol.BLOCKED) > 0.0).robustness([[1.0] * len(PCol)]) == 1.0
    assert (column("lit_left", SCol.LIT_LEFT) > 0.0).robustness([[2.0] * len(SCol)]) == 2.0


def test_the_ast_chains_conjunctions_as_stlcgpp_did():
    a, b, c = (column(n, i) > 0.0 for n, i in (("a", 0), ("b", 1), ("c", 2)))
    assert (a & b & c).to_ast()["args"] == [x.to_ast() for x in (a, b, c)]
    nested = And(And(a, b), c).to_ast()
    assert nested["args"][0]["op"] == "and"


@pytest.mark.parametrize("operator", [Always, Eventually])
@pytest.mark.parametrize(
    "interval, match",
    [
        ([3, 1], r"interval \[3, 1\] is empty"),
        ([0, 2.5], "timestep indices"),
        ([0, -math.inf], "timestep indices"),
        ([0, math.nan], "timestep indices"),
        ([0.5, 3], "timestep indices"),
    ],
)
def test_a_window_the_core_cannot_reduce_over_is_refused_when_built(operator, interval, match):
    # An empty window used to reach the core and panic indexing it (#4076), an
    # exception `except Exception` does not catch; a fractional upper bound was
    # cut down a step.
    with pytest.raises(ValueError, match=match):
        operator(column("speed", Col.SPEED) > 0.0, interval=interval)


@pytest.mark.parametrize(
    "interval, expected",
    [([0, 2], (0, 2)), ([2, 2], (2, 2)), ([0, 2.0], (0, 2)), ([1, math.inf], (1, None))],
)
def test_a_window_with_integral_bounds_is_accepted(interval, expected):
    speed = column("speed", Col.SPEED)
    formula = Always(speed > 0.0, interval=interval)
    assert formula.interval == expected
    signal = _signal(5, speed=[float(t) for t in range(5)])
    lower = expected[0]
    assert formula.robustness(signal) == pytest.approx(float(lower))


def test_an_empty_window_in_json_is_a_value_error_from_the_core():
    # A formula that bypasses the DSL is refused by the core too, not panicked on.
    ast = {"op": "always", "arg": (column("speed", Col.SPEED) > 0.0).to_ast(), "interval": [3, 1]}
    signal = _signal(5, speed=1.0)
    with pytest.raises(ValueError, match=r"interval \[3, 1\] is empty"):
        _core.robustness(json.dumps(ast), signal)


def test_rule_mistakes_are_value_errors():
    speed = column("speed", Col.SPEED)
    late = Rule("late", Always(speed > 0.0, interval=[0, 400]), 1.0, 1.0)
    with pytest.raises(ValueError, match="late"):
        validate_rules([late], 40)
    hard = Rule("hard", Always(speed > 0.0, interval=[0, 10]), 1.0, 1.0, hard=True)
    with pytest.raises(ValueError, match="hard rules must be unbounded"):
        validate_rules([hard], 40)
    twice = Rule("twice", Always(speed > 0.0), 1.0, 1.0)
    with pytest.raises(ValueError, match="duplicate rule names"):
        validate_rules([twice, twice], 40)
    with pytest.raises(ValueError, match="non-positive weight"):
        validate_rules([Rule("w", Always(speed > 0.0), 0.0, 1.0)], 40)
    # An infinite margin leaves a rule unsaturated, and is allowed.
    validate_rules([Rule("open", Always(speed > 0.0), 1.0, math.inf)], 40)
    with pytest.raises(ValueError):
        (column("nowhere", 99) > 0.0).robustness([[0.0]])
    with pytest.raises(ValueError):
        _core.Driver(EGO, RuleSet([late]).to_json())
    # A config with no vehicle in it is checked the same way (`EgoPolicy`
    # holds one until a session lends it its vehicle).
    with pytest.raises(ValueError, match="late"):
        _core.Driver.check(None, RuleSet([late]).to_json())
    _core.Driver.check(None, RuleSet(build_rules(STLDriverConfig())).to_json())


def test_no_driver_drives_an_ego_whose_turning_is_not_given():
    """The core refuses as a session does (`STLDriverConfig.check_ego`)."""
    with pytest.raises(ValueError, match=r"steering is not given \(lock_rad, wheelbase_m"):
        _core.Driver()
    no_turn = made_up_ego(STLDriverConfig())
    no_turn = replace(no_turn, limits=replace(no_turn.limits, max_curvature_per_m=None))
    with pytest.raises(ValueError, match="limits.max_curvature_per_m is not given"):
        _core.Driver(config_to_json(no_turn))


# -- steps ---------------------------------------------------------------------


def _close(got: float, expected: float, what: str) -> None:
    # The golden test's float32 tolerance: the fixtures came from the torch
    # policy, which ran the rollout in float32.
    assert abs(got - expected) <= 1e-4 + 1e-5 * abs(expected), (what, got, expected)


def _number(value: Any) -> float:
    return float(value)


#: What the fixtures predate: the stop line no light governs and the
#: crosswalk, their rules and whether one is to be stopped at (vacuous in
#: every situation of theirs).
_NEWER_SCALARS = (
    "stl_rule_stop_at_stop_line",
    "stop_line_active",
    "stl_rule_yield_at_crosswalk",
    "crosswalk_active",
)


def _plan_dependent(name: str) -> bool:
    """Which rule summoned the fallback, and whether the plan brakes beyond
    comfort; and the scalars the fixtures predate."""
    return (
        name.startswith("stl_fallback_rule_")
        or name == "stl_beyond_comfort"
        or name in _NEWER_SCALARS
    )


def test_steps_through_the_binding_match_the_golden_fixtures():
    """`core/tests/golden.rs`'s `policy_steps_are_pythons`, through `_core`."""
    fixture = json.loads((FIXTURES / "policy.json").read_text())
    # The config the fixtures were recorded under (golden.rs's `recorded`):
    # 0.6 m kept from every actor and beside a pass, as a requirement's gap,
    # and an offset kept 0.15 m inside the road's edge: the tracking error now,
    # under the 0.6 m floor.
    recorded = config_from_mapping(
        {
            "limits": {"collision_margin_m": 0.6, "ego_tracking_error_m": 0.15},
            "passing": {"side_margin_m": 0.6},
        }
    )
    for sequence in fixture["sequences"]:
        driver = _core.Driver(config_to_json(made_up_ego(recorded)))
        for k, step in enumerate(sequence["steps"]):
            what = f"{sequence['name']} step {k}"
            output = json.loads(driver.step(json.dumps(step["input"])))
            scalars = {name: _number(value) for name, value in output["debug_scalars"].items()}
            for name, expected in step["scalars"].items():
                _close(scalars[name], _number(expected), f"{what} {name}")
            names = sorted(n for n in scalars if not _plan_dependent(n))
            expected_names = sorted(n for n in step["scalar_names"] if not _plan_dependent(n))
            assert names == expected_names, what
            assert output["turn_indicator"] == step["turn_indicator"], what
            assert len(output["trajectory"]) >= 2, what


def _input(speed_mps: float = 6.0, time_now_us: int = 0) -> str:
    route = [[2.0 * k, 0.0, 0.0] for k in range(100)]
    return json.dumps(
        {
            "time_now_us": time_now_us,
            "route": route,
            "anchor": {"position": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "speed_mps": speed_mps,
            "accel_mps2": 0.0,
        }
    )


def test_a_driver_carries_its_memory_and_forgets_it_on_reset():
    driver = _core.Driver(EGO)
    assert json.loads(driver.memory())["warm_start"] is None
    driver.step(_input())
    carried = json.loads(driver.memory())
    assert carried["warm_start"] is not None
    other = _core.Driver(EGO)
    other.set_memory(driver.memory())
    assert json.loads(other.memory()) == carried
    driver.reset()
    assert json.loads(driver.memory())["warm_start"] is None


def test_a_plan_braking_beyond_comfort_is_carried_with_its_envelope():
    """No plan braking at the comfort limit stops short of a stopped car
    18 m ahead at 10 m/s, so the policy brakes harder than comfort allows,
    says so, and carries the plan on in the envelope it was found in."""
    gentle = config_from_mapping({"limits": {"max_decel_mps2": 2.0}})
    driver = _core.Driver(config_to_json(made_up_ego(gentle)))
    step = json.loads(_input(speed_mps=10.0))
    step["actors"] = [
        {
            "pose": {"position": [18.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "velocity_mps": [0.0, 0.0, 0.0],
            "size_m": [4.5, 2.0],
        }
    ]
    scalars = json.loads(driver.step(json.dumps(step)))["debug_scalars"]
    assert scalars["stl_beyond_comfort"] == 1.0
    assert scalars["stl_fallback"] == 0.0
    assert scalars["stl_rule_collision_free"] >= 0.0
    assert scalars["stl_rule_comfort"] < 0.0
    assert json.loads(driver.memory())["warm_start"]["envelope"] == "emergency"
    # On an open road it keeps to comfort, and says nothing about it.
    scalars = json.loads(driver.step(_input(speed_mps=10.0, time_now_us=100_000)))["debug_scalars"]
    assert "stl_beyond_comfort" not in scalars
    assert json.loads(driver.memory())["warm_start"]["envelope"] == "comfort"


def test_bad_step_input_is_a_value_error():
    driver = _core.Driver(EGO)
    with pytest.raises(ValueError, match="step input"):
        driver.step("{}")
    with pytest.raises(ValueError, match="step input"):
        driver.step(json.dumps({"time_now_us": 0, "no_such_field": 1}))
    with pytest.raises(ValueError, match="memory"):
        driver.set_memory("[]")


def test_a_step_releases_the_gil():
    """While one thread steps, another runs Python: with the GIL held for the
    step, the counter could not move until the step was over."""
    # A search a few times the default's (tens of milliseconds a step), so
    # that the counter thread is scheduled during a step even on a busy
    # machine.
    heavy = config_from_mapping({"optimizer": {"n_samples": 1024, "n_refine_steps": 16}})
    driver = _core.Driver(config_to_json(made_up_ego(heavy)))
    driver.step(_input())
    stop = threading.Event()
    ticks = [0]

    def count() -> None:
        while not stop.is_set():
            ticks[0] += 1

    # With the default 5 ms switch interval, longer than a step, Python 3.12
    # and older hand the GIL back and forth on alternate steps whether or not
    # a step releases it. At 50 ms nothing forces a switch inside a step, so
    # the counter runs during one only because the step let go of the GIL.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(0.05)
    counter = threading.Thread(target=count)
    counter.start()
    try:
        time.sleep(0.01)
        moved = []
        for k in range(20):
            before = ticks[0]
            driver.step(_input(6.0 + 0.05 * k, (k + 1) * 100_000))
            moved.append(ticks[0] - before)
    finally:
        stop.set()
        counter.join()
        sys.setswitchinterval(interval)
    # Most steps let the counter run; a few may land on a switch interval.
    assert sum(1 for m in moved if m > 0) >= 15, moved


def test_steps_of_one_driver_from_two_threads_are_serialised():
    driver = _core.Driver(EGO)
    errors: list[BaseException] = []

    def run(offset: int) -> None:
        try:
            for k in range(10):
                driver.step(_input(5.0, (offset + k) * 100_000))
        except BaseException as error:  # noqa: BLE001
            errors.append(error)

    threads = [threading.Thread(target=run, args=(n * 100,)) for n in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors


def test_a_road_callback_that_cannot_say_is_remembered():
    driver = _core.Driver(EGO)
    asked = []

    def road(points, headings, reach_m):
        asked.append(len(points))
        raise ValueError("no Lanelet2 map")

    step = json.loads(_input())
    step["lateral_offset_m"] = 1.0
    for k in range(3):
        step["time_now_us"] = k * 100_000
        driver.step(json.dumps(step), road)
    assert asked == [100]
    assert driver.road_unreadable

    def broken(points, headings, reach_m):
        raise KeyError("boom")

    with pytest.raises(KeyError, match="boom"):
        _core.Driver(EGO).step(json.dumps(step), broken)


def test_the_prediction_alone_is_the_drivers():
    """`_core.predict_actor_boxes` predicts as a step does
    (`tools/measure_errors.py prediction` measures it): a car driving along a
    straight route keeps its speed along it, and one standing stays put."""
    route = [[x, 0.0, 0.0] for x in range(0, 82, 2)]
    identity = {"position": [0.0, 0.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]}
    actors = [
        {
            "pose": {"position": [10.0, 0.5, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "velocity_mps": [5.0, 0.0, 0.0],
            "size_m": [4.0, 2.0],
        },
        {
            "pose": {"position": [20.0, -3.0, 0.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0]},
            "velocity_mps": [0.0, 0.0, 0.0],
            "size_m": [4.0, 2.0],
        },
    ]
    out = json.loads(
        _core.predict_actor_boxes(
            config_to_json(STLDriverConfig()),
            json.dumps(route),
            json.dumps(identity),
            json.dumps(actors),
        )
    )
    assert len(out["centres"]) == STLDriverConfig().horizon.n_steps
    moving, standing = out["centres"][-1]
    assert moving == pytest.approx([30.0, 0.5], abs=1e-9)
    assert standing == pytest.approx([20.0, -3.0], abs=1e-9)
    assert out["headings"][-1][0] == pytest.approx([1.0, 0.0])
