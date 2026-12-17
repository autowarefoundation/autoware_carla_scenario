"""A road user's model in each case of a document.

One logical scenario often runs with road users of several categories --
an adult and a child crossing, a car and a bus oncoming -- the same scenario
in every other respect.  A pedestrian's ``vehicle_type`` is chosen for each
case by a parameter (``{by: ${...}, choices: [...]}``), and a
``vehicle_type: auto`` vehicle's ``size`` may be an expression
(``docs/logical_scenarios.md``, "A road user's model in each case").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import (
    ConditionNode,
    DocumentParameter,
    Entity,
    EntitySize,
    ModelChoice,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.parameters import (
    ExpressionError,
    choose_model,
    resolve_document,
)
from autoware_carla_scenario.authoring.persistence import DraftStore
from autoware_carla_scenario.authoring.validator import (
    _draw_points,
    validate_document,
)
from autoware_carla_scenario.sweeper.distributions import NormalDistribution
from autoware_carla_scenario.editor.app import create_app

#: A pedestrian crossing and a vehicle oncoming, each of a category the
#: sweep enumerates: 0 an adult, 1 a child; 0 a car, 1 a bus.
CATEGORIES = """
id: crossing_categories
title: Crossing and oncoming, by category
parameters:
  - {name: walker_category, default: 0, min: 0, max: 1}
  - {name: vehicle_category, default: 0, min: 0, max: 1}
sweep:
  constraints:
    walker_category: [{type: values, values: [0, 1]}]
    vehicle_category: [{type: values, values: [0, 1]}]
route:
  segments:
    - {kind: lane, length: {min: 100}, shape: straight}
entities:
  - {id: ego, kind: ego, driven_by: autopilot, initial_speed_kmh: 30}
  - id: walker
    kind: pedestrian
    vehicle_type:
      by: "${walker_category}"
      choices: ["auto:adult", "auto:child"]
    spawn: {hidden: true}
  - id: oncoming
    kind: vehicle
    vehicle_type: auto
    size:
      length: "${10.5 if vehicle_category == 1 else 4.5}"
      width: "${2.5 if vehicle_category == 1 else 1.8}"
    spawn: {hidden: true}
actions:
  - id: walker_enters
    type: spawn
    actor: walker
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {speed_ms: 0.0, route_pose: "lane ds=40 offset=3.5"}
  - id: oncoming_enters
    type: spawn
    actor: oncoming
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {speed_ms: 0.0, route_pose: "lane ds=60 offset=-3.5"}
assertions:
  pass:
    - type: route_progress
      params: {value: -1.0, anchor: end}
  fail:
    - type: collision
      params: {}
    - type: timeout
      params: {timeout_seconds: 30}
"""


def _document(raw: str = CATEGORIES) -> ScenarioDocument:
    return ScenarioDocument.model_validate(yaml.safe_load(raw))


def _entity(document: ScenarioDocument, entity_id: str) -> Entity:
    entity = document.entity(entity_id)
    assert entity is not None
    return entity


# -- the model ---------------------------------------------------------------


def test_a_choice_is_read_and_round_trips() -> None:
    document = _document()
    walker = _entity(document, "walker")
    assert walker.vehicle_type == ModelChoice(
        by="${walker_category}", choices=["auto:adult", "auto:child"]
    )
    again = ScenarioDocument.model_validate(document.model_dump(mode="json"))
    assert _entity(again, "walker").vehicle_type == walker.vehicle_type


def test_a_plain_vehicle_type_is_still_a_text() -> None:
    entity = Entity(id="npc", kind="vehicle", vehicle_type="vehicle.audi.tt")
    assert entity.vehicle_type == "vehicle.audi.tt"


@pytest.mark.parametrize(
    ("choice", "words"),
    [
        ({"by": "walker_category", "choices": ["auto:adult"]}, "expression written"),
        ({"by": "${walker_category}", "choices": []}, "at least 1"),
        ({"by": "${walker_category}", "choices": ["auto:adult", " "]}, "blank"),
    ],
)
def test_a_malformed_choice_is_refused(choice: dict[str, Any], words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        Entity.model_validate(
            {"id": "walker", "kind": "pedestrian", "vehicle_type": choice}
        )


@pytest.mark.parametrize("value", [0.0, -1.0, "0"])
def test_a_size_above_zero_is_still_required(value: Any) -> None:
    with pytest.raises(ValidationError, match="greater than 0"):
        EntitySize(length=value, width=1.8)


def test_a_size_takes_an_expression() -> None:
    size = EntitySize(length="${4.5 * scale}", width=1.8)
    assert size.length == "${4.5 * scale}"


# -- resolution and compilation per case -------------------------------------


@pytest.mark.parametrize(("index", "chosen"), [(0, "auto:adult"), (1, "auto:child")])
def test_choose_model_takes_the_choice_at_the_index(index: int, chosen: str) -> None:
    assert (
        choose_model("${c}", ["auto:adult", "auto:child"], {"c": float(index)})
        == chosen
    )


@pytest.mark.parametrize("value", [2.0, -1.0, 0.5])
def test_choose_model_refuses_a_value_that_is_no_index(value: float) -> None:
    with pytest.raises(ExpressionError, match="no index of the choices"):
        choose_model("${c}", ["auto:adult", "auto:child"], {"c": value})


@pytest.mark.parametrize(
    ("params", "walker", "size"),
    [
        ({}, "auto:adult", (4.5, 1.8)),
        ({"walker_category": 1, "vehicle_category": 1}, "auto:child", (10.5, 2.5)),
    ],
)
def test_resolution_makes_the_model_and_the_size_of_each_case(
    params: dict[str, int], walker: str, size: tuple[float, float]
) -> None:
    resolved = resolve_document(_document(), params)
    assert _entity(resolved, "walker").vehicle_type == walker
    oncoming = _entity(resolved, "oncoming").size
    assert oncoming is not None
    assert (oncoming.length, oncoming.width) == size


def test_strict_resolution_refuses_an_index_out_of_the_choices() -> None:
    document = _document()
    document.parameters[0].max = None
    with pytest.raises(ExpressionError, match="no index"):
        resolve_document(document, {"walker_category": 2})


def test_compile_spawns_the_model_of_the_case() -> None:
    compiled = compile_document(_document(), params={"walker_category": 1})
    walker = next(e for e in compiled.npcs if e.id == "walker")
    assert walker.vehicle_type == "auto:child"


# -- the validator -------------------------------------------------------------


def test_the_document_is_valid() -> None:
    assert not validate_document(_document()).errors


def test_an_index_out_of_the_choices_is_an_error_at_its_point() -> None:
    document = _document()
    walker = _entity(document, "walker")
    assert isinstance(walker.vehicle_type, ModelChoice)
    walker.vehicle_type.by = "${walker_category + 1}"
    errors = [e for e in validate_document(document).errors if e.path.endswith(".by")]
    assert len(errors) == 1
    assert errors[0].path == "entities[1].vehicle_type.by"
    assert "walker_category=1" in errors[0].message
    assert "no index" in errors[0].message


def test_a_choice_naming_no_parameter_is_an_error() -> None:
    document = _document()
    walker = _entity(document, "walker")
    assert isinstance(walker.vehicle_type, ModelChoice)
    walker.vehicle_type.by = "${walker_kind}"
    assert any(
        e.path == "entities[1].vehicle_type.by" and "'walker_kind'" in e.message
        for e in validate_document(document).errors
    )


def test_each_choice_is_checked_as_the_model_of_its_case() -> None:
    document = _document()
    walker = _entity(document, "walker")
    assert isinstance(walker.vehicle_type, ModelChoice)
    walker.vehicle_type.choices = ["auto:adult", "vehicle.audi.tt"]
    errors = validate_document(document).errors
    assert any(
        e.path == "entities[1].vehicle_type"
        and "walker_category=1" in e.message
        and "walker.*" in e.message
        for e in errors
    )


def test_a_size_an_expression_makes_zero_is_an_error_at_its_point() -> None:
    document = _document()
    oncoming = _entity(document, "oncoming")
    assert oncoming.size is not None
    oncoming.size.length = "${10.5 * vehicle_category}"
    assert any(
        e.path == "entities[2].size.length" and "greater than 0" in e.message
        for e in validate_document(document).errors
    )


def _drawn(document: ScenarioDocument, name: str, *draws: dict[str, Any]) -> None:
    """Draw *name* with *draws* instead of enumerating it."""
    assert document.sweep is not None
    document.sweep.constraints[name] = list(draws)


def test_an_unrounded_choice_of_a_drawn_parameter_is_an_error() -> None:
    # #3549: a drawn value is no whole number, which no grid point showed.
    document = _document()
    _drawn(document, "walker_category", {"type": "uniform", "low": 0.2, "high": 0.8})
    with pytest.raises(ExpressionError):
        resolve_document(document, {"walker_category": 0.37}, strict=True)
    errors = [
        e
        for e in validate_document(document).errors
        if e.path == "entities[1].vehicle_type.by"
    ]
    assert len(errors) == 1
    assert "walker_category=" in errors[0].message
    assert "(drawn)" in errors[0].message
    assert "no index" in errors[0].message


@pytest.mark.parametrize(
    "by", ["${round(walker_category)}", "${floor(walker_category)}"]
)
def test_a_rounded_choice_of_a_drawn_parameter_is_valid(by: str) -> None:
    document = _document()
    _drawn(document, "walker_category", {"type": "uniform", "low": 0.2, "high": 0.8})
    walker = _entity(document, "walker")
    assert isinstance(walker.vehicle_type, ModelChoice)
    walker.vehicle_type.by = by
    assert not validate_document(document).errors


def test_a_size_a_drawn_parameter_makes_negative_is_an_error() -> None:
    # #3549: valid at the default, refused at every draw.
    document = _document()
    document.parameters[1].default = 2
    document.parameters[1].max = 3
    _drawn(document, "vehicle_category", {"type": "uniform", "low": 0.2, "high": 0.8})
    oncoming = _entity(document, "oncoming")
    assert oncoming.size is not None
    oncoming.size.length = "${vehicle_category - 1}"
    with pytest.raises(ValidationError):
        resolve_document(document, {"vehicle_category": 0.5}, strict=True)
    errors = [
        e
        for e in validate_document(document).errors
        if e.path == "entities[2].size.length"
    ]
    assert len(errors) == 1
    assert "vehicle_category=0.2 (drawn)" in errors[0].message
    assert "greater than 0" in errors[0].message


def test_a_truncated_normal_is_checked_at_its_bounds() -> None:
    document = _document()
    document.parameters[1].max = 3
    _drawn(
        document,
        "vehicle_category",
        {"type": "normal", "mean": 0.5, "std": 1.0, "low": 0.0, "high": 3.0},
    )
    oncoming = _entity(document, "oncoming")
    assert oncoming.size is not None
    oncoming.size.length = "${3 - vehicle_category}"
    errors = [
        e
        for e in validate_document(document).errors
        if e.path == "entities[2].size.length"
    ]
    assert len(errors) == 1
    assert "vehicle_category=3 (drawn)" in errors[0].message


def test_a_relation_keeps_a_draw_point_that_is_no_whole_number() -> None:
    # The midpoint 0.5 fails the relation and the ends are whole numbers: the
    # next interior point the relation keeps is checked.
    document = _document()
    _drawn(document, "walker_category", {"type": "uniform", "low": 0, "high": 1})
    assert document.sweep is not None
    document.sweep.relations.append("walker_category < 0.5")
    errors = [
        e
        for e in validate_document(document).errors
        if e.path == "entities[1].vehicle_type.by"
    ]
    assert len(errors) == 1
    assert "walker_category=0.25 (drawn)" in errors[0].message


def test_an_unbounded_normal_is_checked_around_its_mean() -> None:
    document = _document()
    document.parameters[0].min = None
    document.parameters[0].max = None
    _drawn(document, "walker_category", {"type": "normal", "mean": 0, "std": 1})
    errors = [
        e
        for e in validate_document(document).errors
        if e.path == "entities[1].vehicle_type.by"
    ]
    assert len(errors) == 1
    assert "walker_category=-3 (drawn)" in errors[0].message


def test_a_normal_bounded_on_one_side_is_checked_inside_its_draws() -> None:
    distribution = NormalDistribution(mean=0.0, std=1.0, low=5.0)
    parameter = DocumentParameter(name="p", default=5.0)
    points = _draw_points(distribution, parameter, lambda value: True)
    assert points[0] == 5.0
    assert points[-1] == 8.0
    assert all(5.0 <= v <= 8.0 for v in points)
    assert any(v != int(v) for v in points)


def test_a_warning_at_a_path_hides_no_draw_points_error_there() -> None:
    # At the default the tolerance is only too small (a warning); a draw
    # makes it negative (an error), at the same path.
    document = _document()
    document.parameters.append(
        DocumentParameter(name="tolerance", default=0, min=-1, max=1)
    )
    _drawn(document, "tolerance", {"type": "uniform", "low": -1, "high": 0})
    document.assertions.pass_conditions.append(
        ConditionNode(
            id="at_ten",
            type="route_progress",
            params={
                "value": 10.0,
                "anchor": "start",
                "rule": "equal_to",
                "tolerance": "${tolerance}",
            },
        )
    )
    issues = [
        i
        for i in validate_document(document).issues
        if i.path == "assertions.pass[1].tolerance"
    ]
    assert [i.severity for i in issues] == ["warning", "error"]
    assert "tolerance=-1 (drawn)" in issues[1].message


def test_the_egos_model_is_not_chosen_by_a_parameter() -> None:
    document = _document()
    ego = _entity(document, "ego")
    ego.vehicle_type = ModelChoice(
        by="${vehicle_category}", choices=["vehicle.mini.cooper", "vehicle.audi.tt"]
    )
    assert any(
        e.path == "entities[0].vehicle_type" and "ego.vehicle_type" in e.message
        for e in validate_document(document).errors
    )


# -- the editor ----------------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(draft_dir=tmp_path / "drafts", export_dir=tmp_path / "packages"),
        base_url="http://127.0.0.1",
    )


def test_the_editor_shows_a_choice_and_its_form_leaves_it(
    client: TestClient, tmp_path: Path
) -> None:
    store = DraftStore(tmp_path / "drafts")
    draft = store.create(_document())
    body = client.get(f"/draft/{draft.id}/inspector/walker").text
    assert "auto:adult | auto:child by ${walker_category}" in body
    client.post(f"/draft/{draft.id}/entity/walker", data={"title": "Crossing"})
    stored = store.get(draft.id)
    assert stored is not None
    walker = _entity(stored.document, "walker")
    assert walker.title == "Crossing"
    assert isinstance(walker.vehicle_type, ModelChoice)
