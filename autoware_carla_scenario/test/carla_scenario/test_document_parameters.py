"""Document parameters, the expressions that read them, and the document's sweep.

A ScenarioDocument declares ``parameters``; any action or condition parameter,
a route vertex, a spawn card's ``route_pose``, the ego's initial speed and the
timeout may be ``${expr}`` over them (:mod:`autoware_carla_scenario.authoring.parameters`).
Its ``sweep`` lays out the grid the sweeper expands, each case a run with
``scenario.params.<name>`` overrides.
"""

from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import FrameType
from typing import Any

import pytest
import typesafe_carla.carla as carla
import yaml
from omegaconf import OmegaConf

from autoware_carla_scenario import EgoConfig, Lanelet2Pose, SpawnTransform
from autoware_carla_scenario.authoring.compiler import (
    CompilationError,
    compile_document,
)
from autoware_carla_scenario.authoring.hydra_config import (
    build_scenario_config,
    document_sweep_dict,
)
from autoware_carla_scenario.authoring.models import JunctionSegment, ScenarioDocument
from autoware_carla_scenario.authoring.parameters import (
    ExpressionError,
    evaluate_expression,
    format_number,
    has_expression,
    is_expression,
    is_hydra_reference,
    parameter_values,
    parse_expression,
    resolve_document,
    substitute,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.declarative import (
    DeclarativeScenario,
    DeclarativeScenarioConfig,
)
from autoware_carla_scenario.sweeper.expand import expand_sweep

from ._exported_config import registered_document

#: A Euro NCAP CCRs-like document: the target stands still ahead, offset
#: across the lane by the impact location, the ego approaches at the VUT
#: speed; the grid is every speed at every location.
CCRS = """
id: ccrs_grid
title: Car-to-Car Rear stationary
timeout_seconds: "${(target_distance_m + 40) / (vut_speed_kmh / 3.6) + 10}"
parameters:
  - {name: vut_speed_kmh, default: 50, unit: km/h, description: VUT speed, min: 10, max: 80}
  - {name: impact_location_pct, default: 0, unit: "%", min: -50, max: 50}
  - {name: vut_width_m, default: 1.8, unit: m}
  - {name: target_distance_m, default: 100, unit: m}
sweep:
  constraints:
    vut_speed_kmh: [{type: values, values: [10, 20, 30, 40, 50, 60, 70, 80]}]
    impact_location_pct: [{type: values, values: [-50, -25, 0, 25, 50]}]
  relations:
    - "vut_speed_kmh >= 20 or impact_location_pct == 0"
  tags:
    standard: "impact_location_pct >= -25 and impact_location_pct <= 25"
    extended: "impact_location_pct < -25 or impact_location_pct > 25"
route:
  segments:
    - {kind: lane, length: {min: 150}, shape: straight}
entities:
  - {id: ego, kind: ego, driven_by: autopilot, initial_speed_kmh: "${vut_speed_kmh}"}
  - id: target
    kind: vehicle
    spawn: {hidden: true}
actions:
  - id: target_enters
    type: spawn
    actor: target
    trigger:
      type: any
      children:
        - type: route_progress
          params: {value: "${-target_distance_m}", anchor: end}
        - type: route_progress
          params: {value: "${-target_distance_m * 2}", anchor: end}
    params:
      speed_ms: 0
      route_pose: "lane ds=${target_distance_m} offset=${impact_location_pct / 100 * vut_width_m}"
  - id: target_rolls
    type: routing
    actor: target
    trigger:
      type: action_state
      params: {action: target_enters, state: completeState}
    params:
      path_source: route
      mode: follow
      time_domain: none
      speed_ms: "${vut_speed_kmh / 36}"
      route_vertices: |
        lane ds=${target_distance_m} offset=${impact_location_pct / 100 * vut_width_m}
        lane ds=${target_distance_m + 20}
    advance_conditions:
      - vertex: 2
        condition:
          type: route_progress
          params: {value: "${-target_distance_m / 2}", anchor: end}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: "${(target_distance_m + 40) / (vut_speed_kmh / 3.6) + 10}"}
"""


def _raw(text: str = CCRS) -> dict[str, Any]:
    return copy.deepcopy(yaml.safe_load(text))


def _document(raw: dict[str, Any] | None = None) -> ScenarioDocument:
    return ScenarioDocument.model_validate(_raw() if raw is None else raw)


def _issues(
    document: ScenarioDocument, severity: str = "error"
) -> list[tuple[str, str]]:
    return [
        (i.path, i.message)
        for i in validate_document(document).issues
        if i.severity == severity
    ]


# -- the expression evaluator -------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1 + 2 * 3", 7.0),
        ("-v / 3.6", -10.0),
        ("2 ** 3 % 5", 3.0),
        ("abs(-v) + min(1, 2) + max(1, 2, 3)", 40.0),
        ("sqrt(16) + round(2.6) + floor(2.6) + ceil(2.1)", 12.0),
        ("round(3.14159, 2)", 3.14),
        ("1 if v > 30 else 2", 1.0),
        ("1 if 0 < v <= 36 and not v == 1 else 2", 1.0),
        # Trigonometry, in radians; radians() and degrees() convert.
        ("sin(radians(30))", 0.5),
        ("cos(pi)", -1.0),
        ("tan(pi / 4)", 1.0),
        ("degrees(asin(0.5))", 30.0),
        ("degrees(acos(0))", 90.0),
        ("degrees(atan(1))", 45.0),
        ("degrees(atan2(1, -1))", 135.0),
        ("hypot(3, 4)", 5.0),
        ("radians(180) - pi", 0.0),
        ("v * sin(radians(90))", 36.0),
    ],
)
def test_an_expression_evaluates(text: str, value: float) -> None:
    assert evaluate_expression(text, {"v": 36.0}) == pytest.approx(value)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("a.b", "attribute access is not allowed"),
        ("__import__('os')", "may be called"),
        ("open('x')", "may be called"),
        ("v[0]", "subscripts are not allowed"),
        ("'text'", "only numbers"),
        ("True", "only numbers"),
        ("abs", "is a function; call it"),
        ("min()", "takes at least 1"),
        ("sqrt(1, 2)", "takes 1 argument"),
        ("atan2(1)", "takes 2 argument"),
        ("hypot(1, 2, 3)", "takes 2 argument"),
        ("sin", "is a function; call it"),
        ("abs(x=1)", "keyword arguments"),
        ("lambda: 1", "not something an expression takes"),
        ("1 +", "does not parse"),
        ("", "empty expression"),
    ],
)
def test_an_expression_refuses_what_it_does_not_take(text: str, message: str) -> None:
    with pytest.raises(ExpressionError, match=message):
        parse_expression(text)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("1 / (v - 36)", "divides by zero"),
        ("v % 0", "divides by zero"),
        ("sqrt(-v)", "sqrt of a negative"),
        ("asin(2)", "asin of a number outside -1..1"),
        ("acos(-v)", "acos of a number outside -1..1"),
        ("10 ** 10 ** 10", "too large"),
        ("nope + 1", "names 'nope', which is no parameter"),
    ],
)
def test_an_expression_with_no_value_is_refused(text: str, message: str) -> None:
    with pytest.raises(ExpressionError, match=message):
        evaluate_expression(text, {"v": 36.0})


@pytest.mark.parametrize(
    "text",
    [
        "+" * 3000 + "1",  # ast parses it; walking it recursed too deep
        "not " * 3000 + "1",
        "1" + " + 1" * 3000,
        "-" * 20000 + "1",  # too deep for ast.parse itself (MemoryError)
    ],
    ids=["unary-plus", "not", "long-sum", "unary-minus"],
)
def test_an_expression_nested_too_deep_is_refused(text: str) -> None:
    # Not a bare RecursionError or MemoryError, which the validator and the
    # editor do not catch.
    with pytest.raises(ExpressionError, match="nested too deep"):
        parse_expression(text)
    with pytest.raises(ExpressionError, match="nested too deep"):
        evaluate_expression(text, {})


def test_an_expression_parsed_shallow_but_evaluated_deep_is_refused() -> None:
    # Parsed with room to spare, then evaluated where the stack is nearly
    # used up: evaluate_expression() refuses it rather than raising a bare
    # RecursionError.
    # Within the explicit limit (MAX_EXPRESSION_DEPTH, #3570).
    parsed = parse_expression("+" * 150 + "1")
    limit = sys.getrecursionlimit()

    def depth() -> int:
        frame: FrameType | None = sys._getframe()
        n = 0
        while frame is not None:
            frame, n = frame.f_back, n + 1
        return n

    sys.setrecursionlimit(depth() + 100)
    try:
        with pytest.raises(ExpressionError, match="nested too deep"):
            evaluate_expression(parsed, {})
    finally:
        sys.setrecursionlimit(limit)


def test_a_document_expression_nested_too_deep_is_an_issue() -> None:
    text = "1" + " + 1" * 3000

    def mutate(raw: dict[str, Any]) -> None:
        raw["actions"][1]["params"]["speed_ms"] = "${" + text + "}"

    errors = _issues(_with(mutate))
    assert any(
        path == "actions[1].speed_ms" and "nested too deep" in m for path, m in errors
    )


def test_pi_is_a_constant_not_a_parameter() -> None:
    assert parse_expression("2 * pi * r").names == frozenset({"r"})
    assert evaluate_expression("pi", {}) == pytest.approx(math.pi)


def test_a_parameter_may_not_be_named_pi() -> None:
    document = _document()
    document.parameters[0].name = "pi"
    assert any(
        e.path == "parameters[0].name" and "expression constant" in e.message
        for e in validate_document(document).errors
    )


@pytest.mark.parametrize("name", ["lambda", "in", "is", "if", "or", "not", "and"])
def test_a_parameter_may_not_be_named_after_a_python_keyword(name: str) -> None:
    # No ${...} can read such a name: the expression would not parse, and
    # the error would blame the expression, not the name.
    document = _document()
    document.parameters[0].name = name
    assert any(
        e.path == "parameters[0].name" and "Python keyword" in e.message
        for e in validate_document(document).errors
    )


def test_soft_keywords_stay_valid_parameter_names() -> None:
    # ``match``, ``case`` and ``type`` are names to an expression.
    assert parse_expression("match + case * type").names == frozenset(
        {"match", "case", "type"}
    )
    document = _document()
    document.parameters[2].name = "match"
    assert not any(
        e.path == "parameters[2].name" for e in validate_document(document).errors
    )


def test_substitution_keeps_hydra_references_and_formats_numbers() -> None:
    values = {"d": 1.5, "o": 0.1}
    assert substitute("${d * 2}", values) == 3 and isinstance(
        substitute("${d * 2}", values), int
    )
    assert substitute("${o + 0.2}", values) == 0.3
    assert substitute("lane ds=${-2*d} offset=${o}", values) == "lane ds=-3 offset=0.1"
    assert substitute("${map.no_3d_model_lanelet_ids}", values) == (
        "${map.no_3d_model_lanelet_ids}"
    )
    assert substitute("${oc.env:HOME}", values) == "${oc.env:HOME}"
    assert substitute([{"ds": "${d}"}, "x"], values) == [{"ds": 1.5}, "x"]
    assert not is_expression("${map.a}") and is_expression(" ${d} ")
    assert format_number(-0.0) == "0" and format_number(1e-7) == "1e-07"


@pytest.mark.parametrize(
    "number",
    [
        1234567890123,
        1234567890124,
        -1234567890123,
        98765432109876,
        999999999999999,
        1234567890123456,
        2**53 - 1,
    ],
)
def test_an_entire_expression_keeps_an_exact_whole_number(number: int) -> None:
    # 12-significant-digit rounding made 1234567890123 1234567890120 and
    # 98765432109876 98765432109900 (#4118): a lanelet id is kept exactly.
    for values in ({"x": float(number)}, {"x": number}):
        value = substitute("${x}", values)
        assert value == number and isinstance(value, int)
    assert substitute(" ${x * 1} ", {"x": float(number)}) == number
    assert substitute({"lanelet_id": "${x}"}, {"x": number}) == {"lanelet_id": number}


def test_an_entire_expression_still_rounds_what_is_not_an_exact_whole_number() -> None:
    assert substitute("${0.1 + 0.2}", {}) == 0.3
    near = substitute("${x}", {"x": 2.9999999999999996})
    assert near == 3 and isinstance(near, int)
    near = substitute("${x}", {"x": -7.000000000000001})
    assert near == -7 and isinstance(near, int)
    assert substitute("${x}", {"x": 1234567.0000001}) == 1234567.0
    # Past 2**53 a float no longer holds every integer: rounded as before.
    assert substitute("${x}", {"x": 2.0**60}) == 1.15292150461e18
    # A ${expr} inside a text is still formatted to 12 significant digits.
    assert substitute("id ${x}", {"x": 1234567890123}) == "id 1.23456789012e+12"


@pytest.mark.parametrize("lane", [1234567890123, 1234567890124])
def test_a_compiled_card_reads_a_13_digit_lanelet_id_exactly(lane: int) -> None:
    from autoware_carla_scenario.authoring.models import (  # noqa: PLC0415
        ConditionNode,
        DocumentParameter,
    )
    from autoware_carla_scenario.authoring.registry import (  # noqa: PLC0415
        default_params,
        get_condition_spec,
    )
    from autoware_carla_scenario.authoring.starter import new_document  # noqa: PLC0415

    document = new_document()
    document.parameters.append(DocumentParameter(name="lane", default=1234567890123))
    spec = get_condition_spec("entity_lane_of")
    assert spec is not None
    params = default_params(spec.fields)
    params.update(entity="npc1", lanelet_id="${lane}")
    document.assertions.fail_conditions.append(
        ConditionNode(type="entity_lane_of", params=params)
    )
    compiled = compile_document(document, params={"lane": lane})
    assert compiled.fail_conditions[-1].params["lanelet_id"] == lane
    default = compile_document(document).fail_conditions[-1].params["lanelet_id"]
    assert default == 1234567890123


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # A decimal literal subtracted without spaces is not the dotted key
        # ``gap-1`` + ``.5`` (#2845).
        ("gap-1.5", 8.5),
        ("gap-0.5e1", 5.0),
        ("gap-1.e1", 0.0),
        ("gap-2.5e-1", 9.75),
        ("gap+.5", 10.5),
    ],
)
def test_subtracting_a_decimal_without_spaces_is_an_expression(
    text: str, value: float
) -> None:
    assert not is_hydra_reference(text)
    placeholder = "${" + text + "}"
    assert is_expression(placeholder) and has_expression(f"d={placeholder}")
    assert substitute(placeholder, {"gap": 10}) == pytest.approx(value)


@pytest.mark.parametrize(
    "text",
    [
        "scenario.params.vut_speed_kmh",
        "ego.spawn_s",
        "map.no_3d_model_lanelet_ids",
        "scenario.spawn_overrides.npc1.lanelet_id",
        "my-group.some_key",
        # OmegaConf list indexes and digit keys.
        "l.1",
        "a.0.b",
        "waypoints.0.x",
        "hydra:runtime.output_dir",
        "oc.env:HOME",
        "oc.env:HOME,/tmp",
        "now:%Y-%m-%d",
        # Not an expression either way: as one, it reads the attribute ``c``
        # of ``b``, which an expression refuses.  It stays a key.
        "a-b.c",
    ],
)
def test_hydra_keys_and_resolver_calls_are_kept(text: str) -> None:
    assert is_hydra_reference(text)
    assert substitute("${" + text + "}", {"a": 1, "b": 2}) == "${" + text + "}"


def test_a_number_field_takes_a_decimal_subtracted_without_spaces() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["entities"][0]["initial_speed_kmh"] = "${vut_speed_kmh-0.5}"

    document = _with(mutate)
    assert _issues(document) == []
    compiled = compile_document(document, params={"vut_speed_kmh": 72})
    assert compiled.document.entities[0].initial_speed_kmh == pytest.approx(71.5)


# -- the document -------------------------------------------------------------------


def test_the_example_is_valid_and_round_trips() -> None:
    document = _document()
    assert validate_document(document).ok, _issues(document)
    assert not _issues(document, "warning")
    assert document.entities[0].initial_speed_kmh == "${vut_speed_kmh}"
    again = ScenarioDocument.model_validate(document.to_yaml_dict())
    assert again == document
    assert document.to_yaml_dict()["sweep"]["tags"]["standard"].startswith("impact")


def test_a_document_with_no_parameters_dumps_as_before() -> None:
    raw = _raw()
    for key in ("parameters", "sweep"):
        raw.pop(key)
    raw["timeout_seconds"] = 30
    raw["entities"][0]["initial_speed_kmh"] = "12.5"
    document = _document(raw)
    dumped = document.to_yaml_dict()
    assert "parameters" not in dumped and "sweep" not in dumped
    assert document.entities[0].initial_speed_kmh == 12.5


def test_a_typed_number_refuses_a_word() -> None:
    raw = _raw()
    raw["entities"][0]["initial_speed_kmh"] = "fast"
    with pytest.raises(ValueError):
        _document(raw)


def test_resolution_reaches_every_place_an_expression_is_written() -> None:
    document = resolve_document(
        _document(), {"vut_speed_kmh": 36, "impact_location_pct": 50}
    )
    assert document.parameters == [] and document.sweep is None
    assert document.entities[0].initial_speed_kmh == 36
    assert document.timeout_seconds == pytest.approx(24.0)
    enters, rolls = document.actions
    assert enters.params["route_pose"] == "lane ds=100 offset=0.9"
    assert enters.trigger is not None
    assert enters.trigger.children[0].params["value"] == -100
    assert rolls.params["speed_ms"] == 1
    assert rolls.params["route_vertices"] == "lane ds=100 offset=0.9\nlane ds=120\n"
    assert rolls.advance_conditions[0].condition.params["value"] == -50
    assert document.assertions.fail_conditions[0].params[
        "timeout_seconds"
    ] == pytest.approx(24.0)


def test_the_original_is_left_as_written() -> None:
    document = _document()
    resolve_document(document)
    assert document.actions[1].params["speed_ms"] == "${vut_speed_kmh / 36}"


def test_parameter_values_take_overrides_and_refuse_bad_ones() -> None:
    document = _document()
    assert (
        parameter_values(document, {"vut_speed_kmh": "30", "vut_width_m": None})[
            "vut_speed_kmh"
        ]
        == 30.0
    )
    cases: list[tuple[dict[str, Any], str]] = [
        ({"nope": 1}, "scenario.params.nope names no parameter"),
        ({"vut_speed_kmh": True}, "not a boolean"),
        ({"vut_speed_kmh": "x"}, "must be a number"),
        ({"vut_speed_kmh": float("inf")}, "finite"),
        ({"vut_speed_kmh": 10**400}, "vut_speed_kmh must be a finite number"),
    ]
    for bad, message in cases:
        with pytest.raises(ValueError, match=message):
            parameter_values(document, bad)


def test_compile_substitutes_before_the_builders() -> None:
    compiled = compile_document(_document(), params={"vut_speed_kmh": 72})
    assert compiled.document.entities[0].initial_speed_kmh == 72
    rolls = compiled.actions[1]
    assert rolls.params["speed_ms"] == 2.0
    assert rolls.params["route_vertices"][0]["ds"] == 100.0
    assert rolls.params["route_vertices"][0]["offset"] == pytest.approx(0.0)
    assert rolls.advance_conditions[0][1].params["value"] == -50.0


def test_compile_refuses_an_override_that_breaks_the_scenario() -> None:
    with pytest.raises(CompilationError, match="a speed is never below zero"):
        compile_document(_document(), params={"vut_speed_kmh": -10})


def test_compile_refuses_an_override_that_breaks_a_field() -> None:
    """A value a constrained field refuses (a size of 0 or less) is a
    CompilationError at the field, not pydantic's error (#3811)."""
    raw = _raw()
    raw["entities"][1]["vehicle_type"] = "auto"
    raw["entities"][1]["size"] = {
        "length": "${vut_width_m * 2.5}",
        "width": "${vut_width_m}",
    }
    document = _document(raw)
    compile_document(document, params={"vut_width_m": 2})
    with pytest.raises(CompilationError) as caught:
        compile_document(document, params={"vut_width_m": -1})
    assert [(i.path, i.message) for i in caught.value.issues] == [
        ("entities[1].size.length", "Input should be greater than 0."),
        ("entities[1].size.width", "Input should be greater than 0."),
    ]
    assert "entities[1].size.length: Input should be greater than 0" in str(
        caught.value
    )


# -- the validator ----------------------------------------------------------------


def _with(mutate: Any) -> ScenarioDocument:
    raw = _raw()
    mutate(raw)
    return _document(raw)


def test_undefined_names_and_syntax_errors_name_their_field() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["actions"][1]["params"]["speed_ms"] = "${nope / 2}"
        raw["actions"][0]["trigger"]["children"][0]["params"]["value"] = "${1 +}"

    errors = _issues(_with(mutate))
    assert (
        "actions[1].speed_ms",
        "Expression ${nope / 2} names 'nope', which is no declared parameter "
        "(declared: impact_location_pct, target_distance_m, vut_speed_kmh, "
        "vut_width_m).",
    ) in errors
    assert any(
        path == "actions[0].trigger.children[0].value" and "does not parse" in m
        for path, m in errors
    )
    # The follow-on "must be a number" is left unsaid: one issue a field,
    # and none at the params path either (#2874).
    assert sum(path == "actions[1].speed_ms" for path, _ in errors) == 1
    assert (
        sum(path == "actions[0].trigger.children[0].value" for path, _ in errors) == 1
    )
    assert not any(".params." in path for path, _ in errors)


def test_a_failing_expression_leaves_its_siblings_substituted() -> None:
    # Only the expression that does not evaluate is kept as written: a valid
    # one beside it in the same params is not reported as a word (#3106).
    # Its route_vertices, an expression text, stays valid beside it.
    def mutate(raw: dict[str, Any]) -> None:
        raw["actions"][1]["params"]["speed_ms"] = "${10 / (vut_speed_kmh - 50)}"

    errors = _issues(_with(mutate))
    assert [path for path, _ in errors] == ["actions[1].speed_ms"], errors
    assert errors[0][1].startswith("At the defaults: ")
    assert "divides by zero" in errors[0][1]


def test_not_strict_substitutes_a_mapping_item_by_item() -> None:
    document = ScenarioDocument.model_validate(yaml.safe_load(ROUTED))
    document.actions = []
    raw = document.model_dump(mode="python", by_alias=True)
    raw["assertions"]["pass"][0]["params"] = {
        "value": "${run_up_s}",
        "nested": {"bad": "${1 / 0}", "good": "${run_up_s * 2}"},
        "listed": ["${nope}", "${run_up_s + 1}", "at ${run_up_s}"],
    }
    document = ScenarioDocument.model_validate(raw)
    params = resolve_document(document, strict=False).assertions.pass_conditions[0]
    assert params.params == {
        "value": 6,
        "nested": {"bad": "${1 / 0}", "good": 12},
        "listed": ["${nope}", 7, "at 6"],
    }
    with pytest.raises(ExpressionError):
        resolve_document(document)


def test_a_division_by_zero_at_a_grid_point_is_named_with_its_values() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["actions"][1]["params"]["speed_ms"] = "${10 / (vut_speed_kmh - 40)}"

    errors = _issues(_with(mutate))
    assert any(
        path == "actions[1].speed_ms"
        and m.startswith("At vut_speed_kmh=40, impact_location_pct=-50:")
        and "divides by zero" in m
        for path, m in errors
    ), errors


def test_a_grid_point_that_makes_an_invalid_scenario_is_named() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["actions"][1]["params"]["speed_ms"] = "${vut_speed_kmh - 15}"

    errors = _issues(_with(mutate))
    assert any(
        path.startswith("actions[1]") and m.startswith("At vut_speed_kmh=10")
        for path, m in errors
    ), errors


def test_parameter_checks() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["parameters"].extend(
            [
                {"name": "Bad", "default": 1},
                {"name": "vut_width_m", "default": 1},
                {"name": "sqrt", "default": 1},
                {"name": "low", "default": 5, "min": 6},
                {"name": "flipped", "default": 5, "min": 6, "max": 1},
            ]
        )

    document = _with(mutate)
    errors = _issues(document)
    assert (
        "parameters[4].name",
        "Parameter name 'Bad' must be lower_snake_case "
        "starting with a letter: expressions read it, and a run sets it with "
        "scenario.params.<name>=<value>.",
    ) in errors
    assert any(p == "parameters[5].name" and "Duplicate" in m for p, m in errors)
    assert any(
        p == "parameters[6].name" and "expression function" in m for p, m in errors
    )
    assert any(p == "parameters[7].default" and "outside" in m for p, m in errors)
    assert any(p == "parameters[8].min" and "above max" in m for p, m in errors)
    warnings = _issues(document, "warning")
    assert (
        "parameters[7]",
        "Parameter 'low' is not read by any expression.",
    ) in warnings


@pytest.mark.parametrize(
    "section",
    [
        {"relations": ["vut_speed_kmh < max_speed_kmh"]},
        {"tags": {"fast": "max_speed_kmh > 50"}},
    ],
    ids=["relation", "tag"],
)
def test_a_parameter_read_by_the_sweep_alone_is_read(
    section: dict[str, Any],
) -> None:
    """#3157: a relation or a tag reads an unswept parameter at its default,
    so it decides which cases expand or carry a tag: no expression need
    name it."""

    def mutate(raw: dict[str, Any]) -> None:
        raw["parameters"].append({"name": "max_speed_kmh", "default": 90})
        raw["sweep"]["relations"] = []
        raw["sweep"]["tags"] = {}
        raw["sweep"].update(section)

    document = _with(mutate)
    assert not _issues(document)
    assert not [(p, m) for p, m in _issues(document, "warning") if "max_speed_kmh" in m]


@pytest.mark.parametrize(
    ("swept", "section"),
    [
        ("constraint", {"relations": ["vut_speed_kmh > w"]}),
        ("constraint", {"tags": {"high_w": "w > 1"}}),
        ("derived", {"relations": ["w < 1000"]}),
        ("derived", {"tags": {"high_w": "w > 50"}}),
    ],
    ids=["constraint-relation", "constraint-tag", "derived-relation", "derived-tag"],
)
def test_a_swept_parameter_read_by_the_sweep_alone_is_unread(
    swept: str, section: dict[str, Any]
) -> None:
    """A swept parameter -- constrained or derived, its value set by each
    case -- that only a relation or a tag reads changes no scenario, so it
    is still warned of."""

    def mutate(raw: dict[str, Any]) -> None:
        raw["parameters"].append({"name": "w", "default": 2.0})
        if swept == "constraint":
            raw["sweep"]["constraints"]["w"] = [
                {"type": "values", "values": [1.0, 2.0]}
            ]
        else:
            raw["sweep"]["derived"] = {"w": "vut_speed_kmh * 2"}
        raw["sweep"]["relations"] = []
        raw["sweep"]["tags"] = {}
        raw["sweep"].update(section)

    document = _with(mutate)
    assert not _issues(document)
    assert (
        "parameters[4]",
        "Parameter 'w' is not read by any expression.",
    ) in _issues(document, "warning")


def test_sweep_checks() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        constraints = raw["sweep"]["constraints"]
        constraints["vut_speed_kmh"][0]["values"].append(90)
        constraints["nope"] = [{"type": "values", "values": [1]}]
        constraints["vut_width_m"] = [{"type": "values", "values": []}]
        raw["sweep"]["relations"].append("ghost > 1")
        raw["sweep"]["tags"]["broken"] = "1 +"
        raw["sweep"]["derived"] = {"target_distance_m": "vut_speed_kmh / zero"}

    errors = dict(_issues(_with(mutate)))
    assert (
        "90 is outside vut_speed_kmh's range [10, 80]"
        in errors["sweep.constraints.vut_speed_kmh"]
    )
    assert "'nope', which is no declared parameter" in errors["sweep.constraints.nope"]
    assert "is empty" in errors["sweep.constraints.vut_width_m"]
    assert "'ghost'" in errors["sweep.relations[1]"]
    assert "does not parse" in errors["sweep.tags.broken"]
    assert "'zero'" in errors["sweep.derived.target_distance_m"]


@pytest.mark.parametrize("kind", [["values"], {"values": 1}, 3, None])
def test_a_distribution_type_that_is_no_name_is_an_error(kind: Any) -> None:
    """Not a TypeError out of the validator (#4067): the constraint is
    refused, naming it."""

    def mutate(raw: dict[str, Any]) -> None:
        raw["sweep"]["constraints"]["vut_speed_kmh"] = [
            {"type": kind, "values": [20, 30]}
        ]

    errors = dict(_issues(_with(mutate)))
    message = errors["sweep.constraints.vut_speed_kmh"]
    if kind is None:
        assert "nothing else; got 1 item(s)" in message, message
    else:
        assert message.startswith(
            "sweep.constraints.vut_speed_kmh.type must name a distribution"
        ), message


@pytest.mark.parametrize("keep_grid", [True, False])
def test_a_document_sweep_seed_without_a_distribution_is_an_error(
    keep_grid: bool,
) -> None:
    # #3125: the export wrote it, and the sweep ignored it (a grid enumerates
    # its values); a document with no other sweep section dropped it unread.
    def mutate(raw: dict[str, Any]) -> None:
        if not keep_grid:
            raw["sweep"] = {}
            del raw["route"]
        raw["sweep"]["seed"] = 7

    errors = _issues(_with(mutate))
    assert any(
        path == "sweep" and "sweep.seed seeds the values drawn" in message
        for path, message in errors
    ), errors


def test_a_document_sweep_seed_with_a_distribution_is_taken() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["sweep"]["constraints"]["target_distance_m"] = [
            {"type": "uniform", "low": 80, "high": 120}
        ]
        raw["sweep"]["seed"] = 7

    assert not [p for p, _ in _issues(_with(mutate)) if p == "sweep"]


def _normal_sweep_errors(
    normal: dict[str, Any], parameter: str = "vut_speed_kmh", **bounds: Any
) -> list[str]:
    """The errors on ``sweep.constraints.<parameter>`` when it draws from
    *normal*, the parameter's ``min``/``max`` replaced by *bounds* (None
    removes one)."""

    def mutate(raw: dict[str, Any]) -> None:
        (declared,) = [p for p in raw["parameters"] if p["name"] == parameter]
        for key, value in bounds.items():
            declared.pop(key, None)
            if value is not None:
                declared[key] = value
        raw["sweep"]["constraints"][parameter] = [{"type": "normal", **normal}]

    path = f"sweep.constraints.{parameter}"
    return [m for p, m in _issues(_with(mutate)) if p == path]


def test_an_untruncated_normal_on_a_ranged_parameter_is_an_error() -> None:
    # A normal of mean 50, std 30 draws -16 or 132 km/h (#3124).
    (message,) = _normal_sweep_errors({"mean": 50, "std": 30})
    assert message == (
        "A normal has no low or high, so it draws values outside "
        "vut_speed_kmh's range [10, 80]; truncate it to that range with low "
        "and high."
    )


def test_a_normal_truncated_on_one_side_is_an_error() -> None:
    (message,) = _normal_sweep_errors({"mean": 50, "std": 30, "low": 10})
    assert message.startswith("A normal has no high, so it draws values outside")
    assert message.endswith("truncate it to that range with high.")
    (message,) = _normal_sweep_errors({"mean": 50, "std": 30, "high": 80})
    assert message.startswith("A normal has no low,")
    # A one-sided range needs only that side.
    assert not _normal_sweep_errors({"mean": 50, "std": 30, "low": 10}, max=None)
    assert _normal_sweep_errors({"mean": 50, "std": 30, "high": 80}, max=None)


def test_a_normal_truncated_to_the_range_is_accepted() -> None:
    assert not _normal_sweep_errors({"mean": 50, "std": 30, "low": 10, "high": 80})
    # A bound outside the range is still refused, as a uniform's is.
    (message,) = _normal_sweep_errors({"mean": 50, "std": 30, "low": 5, "high": 80})
    assert message == "5 is outside vut_speed_kmh's range [10, 80]."


def test_an_untruncated_normal_on_an_unranged_parameter_is_accepted() -> None:
    assert not _normal_sweep_errors({"mean": 1.8, "std": 0.1}, "vut_width_m")
    assert not _normal_sweep_errors({"mean": 50, "std": 30}, min=None, max=None)


def test_relations_that_drop_every_combination_are_an_error() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["sweep"]["relations"] = ["vut_speed_kmh > 100"]

    assert any(p == "sweep.relations" for p, _ in _issues(_with(mutate)))


def test_a_grid_point_the_relations_drop_is_not_checked() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        # 10 km/h runs only at impact location 0, so -50 never divides by 0.
        raw["actions"][1]["params"]["speed_ms"] = (
            "${1 / (impact_location_pct + 50) if vut_speed_kmh == 10 else 1}"
        )

    assert validate_document(_with(mutate)).ok


def test_a_derived_value_outside_its_parameter_range_is_an_error() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["parameters"][3].update({"min": 0, "max": 300})
        # target_distance_m = 4 * vut_speed_kmh: 320 at 80 km/h, and at 90.
        raw["sweep"]["derived"] = {"target_distance_m": "vut_speed_kmh * 4"}

    errors = [(p, m) for p, m in _issues(_with(mutate)) if p.startswith("sweep")]
    # Said once, naming the first point outside the range.
    assert errors == [
        (
            "sweep.derived.target_distance_m",
            "At vut_speed_kmh=80, impact_location_pct=-50: 320 is outside "
            "target_distance_m's range [0, 300].",
        )
    ]


def test_a_derived_value_at_its_bound_after_float_rounding_is_in_range() -> None:
    # 30 / 10 * 1.1 is 3.3000000000000003; the case writes 3.3.
    def mutate(raw: dict[str, Any]) -> None:
        raw["parameters"][2].update({"min": 0, "max": 3.3})
        raw["sweep"]["constraints"]["vut_speed_kmh"][0]["values"] = [10, 20, 30]
        raw["sweep"]["derived"] = {"vut_width_m": "vut_speed_kmh / 10 * 1.1"}

    assert 30 / 10 * 1.1 > 3.3
    assert not any(p.startswith("sweep") for p, _ in _issues(_with(mutate)))


def test_a_derived_value_over_its_bound_by_more_than_rounding_is_an_error() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        raw["parameters"][2].update({"min": 0, "max": 3.3})
        raw["sweep"]["constraints"]["vut_speed_kmh"][0]["values"] = [10, 20, 30]
        raw["sweep"]["derived"] = {"vut_width_m": "vut_speed_kmh / 10 * 1.1 + 1e-8"}

    errors = dict(_issues(_with(mutate)))
    assert errors["sweep.derived.vut_width_m"] == (
        "At vut_speed_kmh=30, impact_location_pct=-50: 3.30000001 is outside "
        "vut_width_m's range [0, 3.3]."
    )


def test_a_derived_value_at_a_point_the_relations_drop_is_not_range_checked() -> None:
    def mutate(raw: dict[str, Any]) -> None:
        # The distance is negative only at 10 km/h with a negative impact
        # location, which the relation drops: 10 km/h runs at 0 alone.
        raw["parameters"][3].update({"min": 0})
        raw["sweep"]["derived"] = {
            "target_distance_m": "impact_location_pct + 50 * min(vut_speed_kmh - 10, 1)"
        }
        raw["sweep"]["relations"] = ["vut_speed_kmh >= 20 or impact_location_pct == 0"]

    assert not any(p.startswith("sweep") for p, _ in _issues(_with(mutate)))


# -- the export, the resolver, the expansion ---------------------------------------


def test_the_export_declares_the_parameters_and_renders_the_sweep() -> None:
    document = _document()
    config = build_scenario_config(document)
    assert config["scenario"]["params"] == {
        "vut_speed_kmh": None,
        "impact_location_pct": None,
        "vut_width_m": None,
        "target_distance_m": None,
    }
    assert config["scenario"]["case_tags"] == []
    assert config["ego"]["initial_speed_kmh"] == (
        "${scenario_document:'ccrs_grid',ego.initial_speed_kmh,${scenario.params}}"
    )
    sweep = config["sweep"]
    assert set(sweep) >= {
        "route",
        "exclude",
        "constraints",
        "relations",
        "tags",
        "defaults",
    }
    assert list(sweep["constraints"]) == [
        "scenario.params.vut_speed_kmh",
        "scenario.params.impact_location_pct",
    ]
    assert sweep["relations"] == [
        "scenario.params.vut_speed_kmh >= 20 or scenario.params.impact_location_pct == 0"
    ]
    assert sweep["defaults"]["scenario.params.vut_width_m"] == 1.8


def test_a_document_without_parameters_exports_as_before() -> None:
    raw = _raw()
    for key in ("parameters", "sweep"):
        raw.pop(key)
    raw["timeout_seconds"] = 30
    raw["entities"][0]["initial_speed_kmh"] = 10
    raw["actions"] = []
    config = build_scenario_config(_document(raw))
    assert "params" not in config["scenario"]
    assert config["ego"]["initial_speed_kmh"] == (
        "${scenario_document:'ccrs_grid',ego.initial_speed_kmh}"
    )
    assert set(config["sweep"]) == {"route", "exclude"}


def test_the_egos_initial_speed_follows_the_runs_parameters() -> None:
    document = _document()
    with registered_document(document):
        cfg = OmegaConf.create(build_scenario_config(document))
        assert cfg.ego.initial_speed_kmh == 50.0
        cfg = OmegaConf.create(build_scenario_config(document))
        cfg.scenario.params.vut_speed_kmh = 30
        assert cfg.ego.initial_speed_kmh == 30.0
        # Not an expression: read as it always was.
        assert cfg.ego.vehicle_type == "vehicle.mini.cooper"


def test_the_rendered_grid_expands_to_its_cases() -> None:
    sweep = document_sweep_dict(_document())
    cases = expand_sweep(sweep, None)
    # 8 speeds x 5 locations, but 10 km/h only at 0 %.
    assert len(cases) == 36
    assert cases[0] == [
        "scenario.params.vut_speed_kmh=10",
        "scenario.params.impact_location_pct=0",
        "scenario.case_tags=[standard]",
    ]
    extended = expand_sweep({**sweep, "case_tags_filter": ["extended"]}, None)
    assert len(extended) == 14


def test_a_derived_parameter_reads_the_defaults_of_the_others() -> None:
    raw = _raw()
    raw["sweep"]["derived"] = {"target_distance_m": "vut_width_m * 10 + vut_speed_kmh"}
    sweep = document_sweep_dict(_document(raw))
    case = expand_sweep(sweep, None)[0]
    assert "scenario.params.target_distance_m=28" in case


# -- the run ----------------------------------------------------------------------


def _scenario(
    config: DeclarativeScenarioConfig, document: ScenarioDocument
) -> DeclarativeScenario:
    return DeclarativeScenario(
        EgoConfig(
            spawn_location=SpawnTransform(
                carla.Transform(carla.Location(x=0.0, y=0.0, z=0.0))
            )
        ),
        spawn_pose=Lanelet2Pose(lanelet_id=0, s=0.0),
        config=config,
        document=document,
    )


def test_a_run_compiles_the_document_at_its_parameters() -> None:
    scenario = _scenario(
        DeclarativeScenarioConfig(
            params={"vut_speed_kmh": 72, "impact_location_pct": None},
            case_tags=["standard"],
        ),
        _document(),
    )
    assert scenario.document.entities[0].initial_speed_kmh == 72
    assert scenario.timeout_seconds == pytest.approx(17.0)
    assert scenario.params["vut_speed_kmh"] == 72
    assert scenario.case_tags == ["standard"]
    assert scenario.compiled.actions[1].params["speed_ms"] == 2.0


def test_a_run_without_parameters_takes_the_defaults() -> None:
    scenario = _scenario(DeclarativeScenarioConfig(), _document())
    assert scenario.document.entities[0].initial_speed_kmh == 50
    assert math.isclose(scenario.timeout_seconds, 140 / (50 / 3.6) + 10)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (DeclarativeScenarioConfig(params={"nope": 1}), "scenario.params.nope"),
        (DeclarativeScenarioConfig(params="x"), "scenario.params must be a mapping"),  # type: ignore[arg-type]
        (DeclarativeScenarioConfig(case_tags="x"), "scenario.case_tags must be a list"),  # type: ignore[arg-type]
    ],
)
def test_a_bad_run_setting_is_refused_naming_its_key(
    config: DeclarativeScenarioConfig, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _scenario(config, _document())


def test_the_docs_example_is_a_valid_document() -> None:
    """docs/logical_scenarios.md's "Parameters and the grid" example."""
    docs = Path(__file__).resolve().parents[2] / "docs" / "logical_scenarios.md"
    text = docs.read_text(encoding="utf-8")
    section = text.split("## Parameters and the grid", 1)[1]
    block = section.split("```yaml\n", 1)[1].split("```", 1)[0]
    document = ScenarioDocument.model_validate(yaml.safe_load(block))
    report = validate_document(document)
    assert report.ok, report.errors
    assert not report.warnings, report.warnings
    cases = expand_sweep({k: v for k, v in document_sweep_dict(document).items()}, None)
    assert cases


# -- expressions in the route search --------------------------------------------------

#: A grid whose route search follows the case: the faster the VUT, the longer
#: the approach it needs before the junction.
ROUTED = """
id: routed_grid
title: Approach length per speed
parameters:
  - {name: vut_speed_kmh, default: 30, unit: km/h, min: 10, max: 120}
  - {name: run_up_s, default: 6, unit: s}
sweep:
  constraints:
    vut_speed_kmh: [{type: values, values: [10, 30, 54, 90]}]
route:
  segments:
    - kind: lane
      length: {min: "${vut_speed_kmh / 3.6 * run_up_s}"}
    - {kind: junction, turn: left}
  ego_spawn_s: "${min(5, vut_speed_kmh / 10)}"
entities:
  - {id: ego, kind: ego, driven_by: autopilot, initial_speed_kmh: "${vut_speed_kmh}"}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


def _routed(**route: Any) -> ScenarioDocument:
    raw = yaml.safe_load(ROUTED)
    raw["route"].update(route)
    return ScenarioDocument.model_validate(raw)


def test_a_route_search_holds_expressions_as_written() -> None:
    document = _routed()
    assert validate_document(document).ok, _issues(document)
    segment = document.route.segments[0]  # type: ignore[union-attr]
    assert segment.length.min == "${vut_speed_kmh / 3.6 * run_up_s}"
    assert document.route.ego_spawn_s == "${min(5, vut_speed_kmh / 10)}"  # type: ignore[union-attr]
    assert "${vut_speed_kmh / 3.6 * run_up_s}" in segment.summary()
    again = ScenarioDocument.model_validate(document.to_yaml_dict())
    assert again == document


def test_a_route_expression_is_resolved_with_the_runs_values() -> None:
    resolved = resolve_document(_routed(), {"vut_speed_kmh": 90})
    assert resolved.route is not None
    assert resolved.route.segments[0].length.min == 150
    assert resolved.route.ego_spawn_s == 5


def test_a_route_value_its_field_refuses_is_named_with_its_grid_point() -> None:
    errors = _issues(_routed(ego_spawn_s="${vut_speed_kmh - 20}"))
    assert (
        "route.ego_spawn_s",
        "At vut_speed_kmh=10: Input should be greater than or equal to 0.",
    ) in errors


def test_a_route_bound_min_above_max_is_named_with_its_grid_point() -> None:
    raw = yaml.safe_load(ROUTED)
    raw["route"]["segments"][0]["length"]["max"] = 60
    errors = _issues(ScenarioDocument.model_validate(raw))
    assert any(m.startswith("At vut_speed_kmh=54") for _, m in errors), errors


def test_a_route_bound_its_field_refuses_is_named_without_the_segment_kind() -> None:
    # Pydantic puts the segment union's tag ("lane", "junction") in the
    # error's loc; the issue names the field as every other check does (#3106).
    raw = yaml.safe_load(ROUTED)
    raw["route"]["segments"][0]["length"]["min"] = "${20 - vut_speed_kmh}"
    raw["route"]["segments"][1] = {
        "kind": "junction",
        "paths": [
            {
                "approach": "left",
                "turn": "straight",
                "before": {"max": "${vut_speed_kmh - 30}"},
            }
        ],
    }
    errors = _issues(ScenarioDocument.model_validate(raw))
    assert (
        "route.segments[0].length.min",
        "At the defaults: Input should be greater than or equal to 0.",
    ) in errors
    assert (
        "route.segments[1].paths[0].before.max",
        "At the defaults: Input should be greater than 0.",
    ) in errors
    assert not any(".lane." in path or ".junction." in path for path, _ in errors)


def test_a_route_expression_naming_no_parameter_is_an_error() -> None:
    raw = yaml.safe_load(ROUTED)
    raw["route"]["segments"][0]["length"]["min"] = "${nope}"
    errors = _issues(ScenarioDocument.model_validate(raw))
    assert any(p == "route.segments[0].length.min" and "'nope'" in m for p, m in errors)


def test_the_export_keeps_the_route_expressions_escaped() -> None:
    document = _routed()
    config = build_scenario_config(document)
    route = config["sweep"]["route"]
    assert (
        route["segments"][0]["length"]["min"] == "\\${vut_speed_kmh / 3.6 * run_up_s}"
    )
    resolved = OmegaConf.to_container(OmegaConf.create({"route": route}), resolve=True)
    assert isinstance(resolved, dict)
    assert resolved["route"]["ego_spawn_s"] == "${min(5, vut_speed_kmh / 10)}"


def _sighted(*cases: int) -> ScenarioDocument:
    """A blind corner by the map's buildings (``view_blocked`` 1), with the
    view clear (0) or left to a placed obstruction (2) in the other cases."""
    raw = yaml.safe_load(ROUTED)
    raw["parameters"] += [
        {"name": "view_blocked", "default": 1},
        {"name": "sight_m", "default": 22.2, "unit": "m"},
    ]
    raw["sweep"]["constraints"] = {
        "view_blocked": [{"type": "values", "values": list(cases)}]
    }
    raw["route"]["segments"][1]["sight_kerb"] = {
        "min": "${sight_m if view_blocked == 0 else 0}",
        "max": "${sight_m if view_blocked == 1 else 100}",
    }
    return ScenarioDocument.model_validate(raw)


def test_a_sight_range_is_resolved_with_the_runs_values() -> None:
    # The sight keys' bounds were copied as written: "must be a number".
    document = _sighted(0, 1, 2)
    assert validate_document(document).ok, _issues(document)
    for blocked, (low, high) in {0: (22.2, 100), 1: (0, 22.2), 2: (0, 100)}.items():
        resolved = resolve_document(document, {"view_blocked": blocked})
        assert resolved.route is not None
        junction = resolved.route.segments[1]
        assert isinstance(junction, JunctionSegment)
        sight = junction.sight_kerb
        assert (sight.min, sight.max) == (pytest.approx(low), pytest.approx(high))


def test_a_sight_min_no_case_can_meet_is_an_error() -> None:
    # #3730: a sight distance is measured 100 m down an approach at most; a
    # case asking for more measured every junction and matched none.
    raw = yaml.safe_load(ROUTED)
    raw["route"]["segments"][1]["sight_left"] = {"min": 150}
    assert (
        "route",
        "Route search: segments[1].sight_left.min 150 m is above the 100 m a "
        "sight distance is measured to.",
    ) in _issues(ScenarioDocument.model_validate(raw))
    raw["route"]["segments"][1]["sight_left"] = {"min": 100}
    assert _issues(ScenarioDocument.model_validate(raw)) == []


def test_a_sight_min_one_case_cannot_meet_is_named_with_its_grid_point() -> None:
    raw = yaml.safe_load(ROUTED)
    raw["parameters"].append({"name": "gap", "default": 40, "unit": "m"})
    raw["sweep"]["constraints"]["gap"] = [{"type": "values", "values": [40, 120]}]
    raw["route"]["segments"][1]["sight_left"] = {"min": "${gap}"}
    errors = _issues(ScenarioDocument.model_validate(raw))
    assert any(
        p == "route"
        and m.startswith("At ")
        and "gap=120" in m
        and "sight_left.min 120 m is above the 100 m" in m
        for p, m in errors
    ), errors
    assert not any("gap=40" in m for _, m in errors), errors


def test_a_sight_bound_naming_no_parameter_is_an_error() -> None:
    raw = yaml.safe_load(ROUTED)
    raw["route"]["segments"][1]["sight_left"] = {"max": "${nope}"}
    errors = _issues(ScenarioDocument.model_validate(raw))
    assert any(
        p == "route.segments[1].sight_left.max" and "'nope'" in m for p, m in errors
    )


def test_only_the_cases_measuring_a_sight_need_a_point_cloud() -> None:
    from . import _route_maps as rm

    def expanded(*cases: int) -> list[list[str]]:
        exported = {
            k: v
            for k, v in build_scenario_config(_sighted(*cases))["sweep"].items()
            if k != "exclude"
        }
        sweep = OmegaConf.to_container(OmegaConf.create(exported), resolve=True)
        assert isinstance(sweep, dict)
        return expand_sweep(sweep, rm.crossroads())

    # The placed obstruction's case asks for no sight distance: it runs on a
    # map with no point cloud map, on the matches it has without the key.
    assert len(expanded(2)) == 4
    with pytest.raises(ValueError, match="point cloud map"):
        expanded(1, 2)


def test_each_combination_runs_on_its_own_routes_matches() -> None:
    from . import _route_maps as rm

    exported = {
        k: v
        for k, v in build_scenario_config(_routed())["sweep"].items()
        if k != "exclude"
    }
    sweep = OmegaConf.to_container(OmegaConf.create(exported), resolve=True)
    assert isinstance(sweep, dict)
    cases = expand_sweep(sweep, rm.crossroads())
    by_speed: dict[str, int] = {}
    for case in cases:
        speed = next(o for o in case if o.startswith("scenario.params.vut_speed_kmh="))
        by_speed[speed] = by_speed.get(speed, 0) + 1
    # 10 and 30 km/h need 17 m and 50 m of approach, 54 km/h 90 m: fewer of
    # the crossroads' approaches are that long; 90 km/h (150 m) none.
    assert by_speed == {
        "scenario.params.vut_speed_kmh=10": 4,
        "scenario.params.vut_speed_kmh=30": 4,
        "scenario.params.vut_speed_kmh=54": 3,
    }
    assert all(f"scenario.route.case_count={len(cases)}" in case for case in cases)
    spawn = {o for o in cases[0] if o.startswith("ego.spawn_s=")}
    assert spawn


def test_a_route_reading_a_drawn_parameter_is_refused() -> None:
    from . import _route_maps as rm

    raw = yaml.safe_load(ROUTED)
    raw["sweep"]["constraints"]["run_up_s"] = [{"type": "uniform", "low": 4, "high": 8}]
    exported = build_scenario_config(ScenarioDocument.model_validate(raw))["sweep"]
    exported.pop("exclude")
    sweep = OmegaConf.to_container(OmegaConf.create(exported), resolve=True)
    assert isinstance(sweep, dict)
    with pytest.raises(ValueError, match="sweep.route reads scenario.params.run_up_s"):
        expand_sweep(sweep, rm.crossroads())


def _routed_sweep(raw: dict[str, Any]) -> dict[Any, Any]:
    """The exported sweep of the document *raw*, its exclusions left out."""
    exported = build_scenario_config(ScenarioDocument.model_validate(raw))["sweep"]
    exported.pop("exclude", None)
    sweep = OmegaConf.to_container(OmegaConf.create(exported), resolve=True)
    assert isinstance(sweep, dict)
    return sweep


def test_a_route_expression_failing_where_the_relations_drop_expands() -> None:
    # #4482: the validator judges the cells the relations keep, so this
    # document is valid; the expansion evaluated the route at 10 km/h too
    # and refused the whole sweep ("divides by zero").
    from . import _route_maps as rm

    raw = yaml.safe_load(ROUTED)
    raw["route"]["segments"][0]["length"]["min"] = "${240 / (vut_speed_kmh - 10)}"
    raw["sweep"]["relations"] = ["vut_speed_kmh > 10"]
    document = ScenarioDocument.model_validate(raw)
    assert _issues(document) == []
    cases = expand_sweep(_routed_sweep(raw), rm.crossroads())
    # As many cases as the cells it keeps make when each is swept alone.
    alone = 0
    for speed in (30, 54, 90):
        one = copy.deepcopy(raw)
        one["sweep"]["constraints"]["vut_speed_kmh"][0]["values"] = [speed]
        alone += len(expand_sweep(_routed_sweep(one), rm.crossroads()))
    assert alone > 0
    assert len(cases) == alone
    assert not any("scenario.params.vut_speed_kmh=10" in case for case in cases)
    assert all(f"scenario.route.case_count={len(cases)}" in case for case in cases)


@pytest.mark.parametrize(
    "relations",
    [
        ["vut_speed_kmh > 10"],
        # A parameter no case sets, read at its default.
        ["vut_speed_kmh > run_up_s * 2"],
        # With a drawn parameter, solved and drawn with it: never early.
        ["vut_speed_kmh > 10", "gap_m < vut_speed_kmh"],
    ],
)
def test_the_cells_the_relations_drop_are_not_searched(
    relations: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # #4482: dropping the cells a relation of grid-level keys rejects before
    # the route search changes nothing a sweep expands to, case_count and
    # the draws included -- only what is searched.
    import autoware_carla_scenario.sweeper.expand as expand_module

    from . import _route_maps as rm

    raw = yaml.safe_load(ROUTED)
    raw["parameters"].append({"name": "gap_m", "default": 20, "min": 0, "max": 100})
    raw["sweep"]["constraints"]["gap_m"] = [{"type": "uniform", "low": 5, "high": 40}]
    raw["sweep"]["samples"] = 2
    raw["sweep"]["relations"] = relations
    raw["entities"][0]["initial_speed_kmh"] = "${vut_speed_kmh + gap_m * 0}"
    sweep = _routed_sweep(raw)
    searched: list[Any] = []
    search = expand_module.expand_route

    def counted(route: Any, *args: Any, **kwargs: Any) -> Any:
        searched.append(route["segments"][0]["length"]["min"])
        return search(route, *args, **kwargs)

    monkeypatch.setattr(expand_module, "expand_route", counted)
    cases = expand_sweep(sweep, rm.crossroads())
    assert len(searched) == 3, searched
    searched.clear()
    # Every cell searched and judged afterwards, as before #4482.
    monkeypatch.setattr(
        expand_module, "_grid_relations_keep", lambda combos, *a, **k: combos
    )
    assert expand_sweep(sweep, rm.crossroads()) == cases
    assert len(searched) == 4, searched
    assert cases
    assert not any("scenario.params.vut_speed_kmh=10" in case for case in cases)


@pytest.mark.parametrize(
    "relations",
    [
        # Every cell dropped before the search.
        ["vut_speed_kmh > 200"],
        # The cells the early filter keeps, dropped on their matches.
        ["vut_speed_kmh > 10", "scenario.route.index < 0"],
    ],
)
def test_relations_holding_for_no_route_case_are_refused_as_before(
    relations: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # #4482: the error counts every route case of the grid, the first
    # dropped named, as when every cell was searched and judged.
    import autoware_carla_scenario.sweeper.expand as expand_module

    from . import _route_maps as rm

    sweep = _routed_sweep(yaml.safe_load(ROUTED))
    sweep["relations"] = [
        relation.replace("vut_speed_kmh", "scenario.params.vut_speed_kmh")
        for relation in relations
    ]
    with pytest.raises(ValueError, match="hold for none") as early:
        expand_sweep(sweep, rm.crossroads())
    monkeypatch.setattr(
        expand_module, "_grid_relations_keep", lambda combos, *a, **k: combos
    )
    with pytest.raises(ValueError, match="hold for none") as searched:
        expand_sweep(sweep, rm.crossroads())
    assert str(early.value) == str(searched.value)
    assert "of the sweep's 11 case(s)" in str(early.value)


@pytest.mark.parametrize(
    "override", ["scenario.params.run_up_s=null", "~scenario.params.run_up_s"]
)
def test_a_route_reads_the_default_of_a_parameter_overridden_to_null(
    override: str,
) -> None:
    from . import _route_maps as rm

    exported = {
        k: v
        for k, v in build_scenario_config(_routed())["sweep"].items()
        if k != "exclude"
    }
    sweep = OmegaConf.to_container(OmegaConf.create(exported), resolve=True)
    assert isinstance(sweep, dict)
    cases = expand_sweep(sweep, rm.crossroads())
    # The document's default, as a null config value reads it.
    assert expand_sweep(sweep, rm.crossroads(), [override]) == [
        [*case, override] for case in cases
    ]


#: A route search reading a parameter, and no sweep of its own: it runs at the
#: defaults (#4459).
GAP_ROUTE = """
id: gap_route
title: An approach as long as the gap
parameters:
  - {name: gap_m, default: 40, unit: m}
route:
  segments:
    - kind: lane
      length: {min: "${gap_m}"}
    - {kind: junction, turn: left}
entities:
  - {id: ego, kind: ego, driven_by: autopilot}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


@pytest.mark.parametrize("sweep", [None, {}], ids=["no_sweep", "empty_sweep"])
def test_a_route_reading_a_parameter_without_a_sweep_expands_at_the_defaults(
    sweep: dict[str, Any] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    import autoware_carla_scenario.sweeper.expand as expand_module
    from autoware_carla_scenario.sweeper.expand import config_lookup

    raw = yaml.safe_load(GAP_ROUTE)
    if sweep is not None:
        raw["sweep"] = sweep
    document = ScenarioDocument.model_validate(raw)
    assert _issues(document) == []
    searched: list[Any] = []

    def one_match(route: Any, lanelet_map: Any, *args: Any, **kwargs: Any) -> Any:
        searched.append(route["segments"][0]["length"]["min"])
        return [["ego.spawn_lanelet_id=1", "ego.spawn_s=0"]]

    monkeypatch.setattr(expand_module, "expand_route", one_match)
    config = build_scenario_config(document)
    assert config["sweep"]["defaults"] == {"scenario.params.gap_m": 40}
    config.setdefault("map", {})["no_3d_model_lanelet_ids"] = []
    cfg = OmegaConf.create(config)
    exported = OmegaConf.to_container(cfg.sweep, resolve=True)
    assert isinstance(exported, dict)
    cases = expand_sweep(exported, None, config_value=config_lookup(cfg))
    # One case, its route searched at the parameter's default.
    assert cases == [
        ["ego.spawn_lanelet_id=1", "ego.spawn_s=0", "scenario.route.case_count=1"]
    ]
    assert searched == [40]


def test_parameters_without_a_search_or_a_sweep_export_no_sweep() -> None:
    raw = yaml.safe_load(GAP_ROUTE)
    del raw["route"]
    config = build_scenario_config(ScenarioDocument.model_validate(raw))
    assert "sweep" not in config


def test_an_unexpanded_run_searches_with_its_parameters() -> None:
    document = _routed()
    scenario = _scenario(
        DeclarativeScenarioConfig(params={"vut_speed_kmh": 54}), document
    )
    assert scenario.document.route is not None
    assert scenario.document.route.segments[0].length.min == 90


def test_a_gate_case_of_the_grid_is_told_apart_by_its_parameters() -> None:
    from autoware_carla_scenario.gate.record import GateCase

    slow = GateCase(map="Town", index=0, lanelet_ids=(1, 2), parameters="v=10")
    fast = GateCase(map="Town", index=0, lanelet_ids=(1, 2), parameters="v=80")
    plain = GateCase(map="Town", index=0, lanelet_ids=(1, 2))
    assert len({slow.key, fast.key, plain.key}) == 3
    assert plain.key[0] == "Town"
    assert GateCase.from_dict(slow.to_dict()) == slow
    assert (
        GateCase.from_dict(
            {k: v for k, v in plain.to_dict().items() if k != "parameters"}
        )
        == plain
    )


# -- a grid section beside the route search (#2813) ---------------------------------


@pytest.mark.parametrize(
    "sweep",
    [
        {"derived": {"impact_location_pct": "vut_speed_kmh / 10"}},
        {"tags": {"fast": "vut_speed_kmh >= 50"}},
        {"relations": ["vut_speed_kmh >= 20"]},
    ],
)
def test_a_grid_section_alone_applies_to_the_route_searchs_cases(
    sweep: dict[str, Any],
) -> None:
    # The document's sweep holds no constraints; the export adds the route
    # search beside it, whose matches the section applies to.
    raw = _raw()
    raw["sweep"] = sweep
    document = _document(raw)
    assert _issues(document) == []
    config = build_scenario_config(document)
    assert {"route", *sweep} <= set(config["sweep"])


def test_a_grid_section_with_no_cases_to_apply_to_is_an_error() -> None:
    from autoware_carla_scenario.sweeper.expand import check_constraint_keys

    sweep = {"derived": {"scenario.params.x": "2 * 3"}}
    with pytest.raises(ValueError, match="sweep.derived apply to the cases"):
        check_constraint_keys(sweep)
    # Judged as the validator judges a document whose export adds cases.
    check_constraint_keys(sweep, expands=True)


#: The ego starts where a parameter puts it along its lanelet, and stops at a
#: stop line measured at its front bumper.
SPAWN_S = """
id: spawn_grid
parameters:
  - {name: spawn_s, default: 39, unit: m, min: 0, max: 54}
sweep:
  constraints:
    spawn_s: [{type: values, values: [29, 39]}]
entities:
  - id: ego
    kind: ego
    driven_by: autoware
    spawn: {lanelet_id: 3095, s: {value: "${spawn_s - 0}"}}
    goal: {lanelet_id: 2924}
assertions:
  pass:
    - type: temporary_stop_at_stop_lines
      params: {entity: ego, from_lanelet: 3095, reference_point: front_bumper}
  fail:
    - type: timeout
      params: {timeout_seconds: 25}
"""


def test_a_spawn_s_may_be_an_expression() -> None:
    document = _document(_raw(SPAWN_S))
    assert document.entities[0].spawn.s.value == "${spawn_s - 0}"
    assert not [i for i in validate_document(document).errors]
    assert resolve_document(document, {"spawn_s": 29}).entities[0].spawn.s.value == 29
    assert resolve_document(document).entities[0].spawn.s.value == 39
    config = build_scenario_config(document)
    assert config["ego"]["spawn_s"] == (
        "${scenario_document:'spawn_grid',ego.spawn.s.value,${scenario.params}}"
    )


def test_a_spawn_s_expression_with_an_unknown_name_names_its_field() -> None:
    raw = _raw(SPAWN_S)
    raw["entities"][0]["spawn"]["s"]["value"] = "${nowhere}"
    paths = [i.path for i in validate_document(_document(raw)).errors]
    assert "entities[0].spawn.s.value" in paths


def test_a_temporary_stop_is_measured_where_the_document_says() -> None:
    compiled = compile_document(_document(_raw(SPAWN_S)))
    (stop,) = compiled.pass_conditions
    assert stop.params["reference_point"] == "front_bumper"
    raw = _raw(SPAWN_S)
    del raw["assertions"]["pass"][0]["params"]["reference_point"]
    (stop,) = compile_document(_document(raw)).pass_conditions
    assert stop.params["reference_point"] == "origin"
