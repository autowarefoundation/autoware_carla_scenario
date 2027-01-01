"""An "=" rule on a continuous card compares within a tolerance it can set (#1091).

Cards measuring a speed, a distance or a time offered "=" with no tolerance
field, so the runtime's 1e-6 applied and "Speed = 10 m/s" practically never
fired.  Each such card now has an optional ``tolerance``, passed through to
the runtime; a document without one keeps the old 1e-6 and is warned about.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock

import pytest

from autoware_carla_scenario.authoring import _builders_generated, codegen, registry
from autoware_carla_scenario.authoring.builders import instantiate_condition
from autoware_carla_scenario.authoring.compiler import (
    EGO_ROLE,
    BuildContext,
    compile_document,
)
from autoware_carla_scenario.authoring.models import ScenarioDocument
from autoware_carla_scenario.authoring.validator import validate_document

#: The cards measuring a continuous quantity whose runtime takes a tolerance.
_TOLERANT = (
    "entity_distance",
    "distance",
    "ttc",
    "ttc_to_position",
    "time_headway",
    "speed",
    "route_progress",
    "acceleration",
    "relative_speed",
    "metric",
    "elapsed_time",
)


def _document(trigger: dict[str, Any]) -> ScenarioDocument:
    timeout = {"type": "timeout", "params": {"timeout_seconds": 30.0}}
    # A metric fails a run, never passes one (#2316): it goes beside the
    # timeout, with the timeout's place among the pass conditions taken by
    # an elapsed time.
    if trigger["type"] == "metric":
        passes = [{"type": "elapsed_time", "params": {"duration_seconds": 5.0}}]
        fails = [timeout, trigger]
    else:
        passes, fails = [trigger], [timeout]
    return ScenarioDocument.model_validate(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
            ],
            "assertions": {"pass": passes, "fail": fails},
        }
    )


def _speed(tolerance: Optional[float] = None, rule: str = "equal_to") -> dict:
    params: dict[str, Any] = {"entity": "ego", "rule": rule, "value": 10.0}
    if tolerance is not None:
        params["tolerance"] = tolerance
    return {"type": "speed", "params": params}


def _world(speed: float) -> MagicMock:
    actor = MagicMock()
    actor.attributes = {"role_name": EGO_ROLE}
    actor.type_id = "vehicle.x"
    location = SimpleNamespace(x=0.0, y=0.0, z=0.5)
    actor.get_location.return_value = location
    actor.get_transform.return_value = SimpleNamespace(
        location=location, rotation=SimpleNamespace(yaw=0.0, pitch=0.0, roll=0.0)
    )
    actor.get_velocity.return_value = SimpleNamespace(x=speed, y=0.0, z=0.0)
    world = MagicMock()
    world.get_actors.return_value = [actor]
    return world


def _built(trigger: dict[str, Any]) -> Any:
    compiled = compile_document(_document(trigger)).pass_conditions[0]
    return instantiate_condition(compiled, BuildContext(scenario=None))


@pytest.mark.parametrize("card", _TOLERANT)
def test_every_continuous_card_has_a_tolerance_it_passes_on(card: str) -> None:
    spec = registry.get_condition_spec(card)
    assert spec is not None
    field = next(f for f in spec.fields if f.name == "tolerance")
    assert not field.required
    assert field.default == registry.EQUAL_TO_DEFAULT_TOLERANCE
    source = inspect.getsource(getattr(_builders_generated, spec.builder))
    assert 'tolerance=params["tolerance"]' in source


def test_the_generated_builders_are_up_to_date() -> None:
    assert codegen.main(["--check"]) == 0


def test_a_speed_equal_to_with_a_tolerance_fires_near_the_value() -> None:
    condition = _built(_speed(tolerance=0.05))
    assert condition.check(_world(9.97), 0.0)
    assert condition.check(_world(10.04), 0.05)
    assert not condition.check(_world(9.9), 0.1)
    assert not condition.check(_world(10.3), 0.15)


def _elapsed(tolerance: Optional[float] = None) -> dict:
    params: dict[str, Any] = {"rule": "equal_to", "duration_seconds": 5.03}
    if tolerance is not None:
        params["tolerance"] = tolerance
    return {"type": "elapsed_time", "params": params}


def test_an_elapsed_time_equal_to_with_a_tolerance_fires_on_a_tick() -> None:
    """#2717: on a 0.05 s tick the clock reads 5.00 and 5.05, never 5.03."""
    report = validate_document(_document(_elapsed(tolerance=0.025)))
    assert report.ok, report.summary()
    condition = _built(_elapsed(tolerance=0.025))
    assert condition.get_details()["tolerance"] == 0.025
    assert not condition.check(None, 5.0)
    assert condition.check(None, 5.05)
    assert not condition.check(None, 5.1)


def test_an_elapsed_time_without_a_tolerance_keeps_1e_6() -> None:
    condition = _built(_elapsed())
    assert condition.get_details()["tolerance"] == registry.EQUAL_TO_DEFAULT_TOLERANCE
    assert not condition.check(None, 5.05)


def _elapsed_warnings(duration: float, tolerance: Optional[float] = None) -> list:
    trigger = _elapsed(tolerance)
    trigger["params"]["duration_seconds"] = duration
    report = validate_document(_document(trigger))
    assert report.ok, report.summary()
    return [i.message for i in report.warnings if i.path.endswith(".tolerance")]


def test_an_elapsed_time_equal_to_on_a_tick_is_not_warned_about() -> None:
    """5.0 s is a whole number of 0.05 s ticks: it fires on that tick."""
    assert _elapsed_warnings(5.0) == []
    condition = _built(_elapsed())
    assert not condition.check(None, 5.05)
    assert _built(
        {
            "type": "elapsed_time",
            "params": {"rule": "equal_to", "duration_seconds": 5.0},
        }
    ).check(None, 5.0)


def test_an_elapsed_time_equal_to_between_ticks_is_warned_about() -> None:
    messages = _elapsed_warnings(5.03)
    assert len(messages) == 1
    assert "between two ticks" in messages[0]
    assert "0.02 s" in messages[0] and "5.05 s" in messages[0]


def test_an_elapsed_time_tolerance_reaching_a_tick_is_not_warned_about() -> None:
    assert _elapsed_warnings(5.03, tolerance=0.025) == []
    assert len(_elapsed_warnings(5.03, tolerance=0.01)) == 1


def test_the_tolerance_an_elapsed_time_warning_names_does_fire() -> None:
    """Rounded up, so the value it names silences it (#2717)."""
    (message,) = _elapsed_warnings(5.0123456)
    assert "at least 0.013 s" in message
    assert _elapsed_warnings(5.0123456, tolerance=0.013) == []


def test_an_elapsed_time_below_the_first_tick_names_no_tick_below_it() -> None:
    """The clock is first checked a tick in: 0 s is no tick beside 0.01 s."""
    (message,) = _elapsed_warnings(0.01)
    assert "0.05 s" in message and "other tick" not in message


@pytest.mark.parametrize("duration", [9e306, 1e307, 1e308, 1.7976931348623157e308])
def test_an_elapsed_time_too_large_to_count_in_ticks_validates(
    duration: float,
) -> None:
    """A finite duration above about 9e306 overflows to infinity when divided
    by the tick: the check must not raise OverflowError on it."""
    assert _elapsed_warnings(duration) == []


def test_a_negative_elapsed_time_tolerance_is_an_error() -> None:
    report = validate_document(_document(_elapsed(tolerance=-0.1)))
    assert any(i.path.endswith(".tolerance") for i in report.errors)


def test_a_document_without_a_tolerance_still_loads_and_keeps_1e_6() -> None:
    document = _document(_speed())
    report = validate_document(document)
    assert report.ok, report.summary()
    condition = _built(_speed())
    assert not condition.check(_world(9.97), 0.0)
    assert condition.check(_world(10.0), 0.05)


def test_an_equal_to_left_at_1e_6_is_warned_about() -> None:
    report = validate_document(_document(_speed()))
    messages = [i.message for i in report.warnings if i.path.endswith(".tolerance")]
    assert len(messages) == 1
    assert "m/s" in messages[0]


@pytest.mark.parametrize(
    "trigger",
    [
        _speed(tolerance=0.1),
        _speed(rule="greater_than"),
        # A metric's tolerance has no unit: a collision "= 1" is exact.
        {"type": "metric", "params": {"rule": "equal_to", "value": 1.0}},
    ],
    ids=["tolerance-given", "not-equal-to", "metric"],
)
def test_no_warning_when_the_rule_can_be_met(trigger: dict[str, Any]) -> None:
    report = validate_document(_document(trigger))
    assert report.ok, report.summary()
    assert not [i for i in report.warnings if i.path.endswith(".tolerance")]


def test_a_negative_tolerance_is_an_error() -> None:
    report = validate_document(_document(_speed(tolerance=-0.1)))
    assert any(i.path.endswith(".tolerance") for i in report.errors)


def test_a_lanelet_length_equal_to_is_warned_about() -> None:
    """The sweeper's length constraint has no tolerance to give it."""
    choice = {
        "mode": "constraint_search",
        "constraints": [
            {"type": "lanelet_length", "params": {"rule": "equal_to", "value": 10.0}}
        ],
    }
    document = _document(
        {
            "type": "distance",
            "params": {"entity": "ego", "lanelet_id": 0},
            "searches": {"lanelet_id": choice},
        }
    )
    report = validate_document(document)
    assert report.ok, report.summary()
    assert any("lanelet length" in i.message for i in report.warnings)


def test_a_distance_to_a_place_off_the_centreline_measures_to_that_point() -> None:
    """The place's ``t`` is part of the point, as a spawn's is."""
    from autoware_carla_scenario.trajectory.authoring import authored_place

    document = _document(
        {
            "type": "distance",
            "params": {"entity": "ego", "lanelet_id": 242, "s": 3.0, "t": 1.5},
        }
    )
    assert validate_document(document).ok
    params = compile_document(document).pass_conditions[0].params
    assert params["t"] == 1.5
    source = inspect.getsource(_builders_generated.build_distance_condition)
    assert 't=params["t"]' in source
    place = authored_place(lanelet_id=242, s=3.0, t=params["t"])
    assert (place.lanelet_id, place.s, place.t) == (242, 3.0, 1.5)
