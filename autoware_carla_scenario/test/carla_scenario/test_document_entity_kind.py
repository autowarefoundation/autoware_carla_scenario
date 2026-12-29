"""A road user's kind in each case, and a prop as a named entity.

One logical scenario often asks the same question of whatever stands in the
ego's lane -- a pedestrian, a car, a bicycle, a box.  An entity's ``kind`` is
chosen for each case by a parameter (``{by: ${...}, choices: [{kind, ...}]}``,
each choice with its own model), and a ``prop`` entity is a static obstacle a
condition names by its id as it names a road user
(``docs/logical_scenarios.md``, "A road user's kind in each case").
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import yaml
from pydantic import ValidationError

from autoware_carla_scenario import DespawnAction, SpawnAction
from autoware_carla_scenario.actions import spawn as prop_module
from autoware_carla_scenario.actions.base import check_required_blueprints
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import (
    BuildContext,
    CompilationError,
    compile_document,
)
from autoware_carla_scenario.authoring.models import (
    Entity,
    KindChoice,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.parameters import resolve_document
from autoware_carla_scenario.authoring.persistence import dump_document_yaml
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.carla_release import MINI_CARLA_CLIENT_REF
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose
from autoware_carla_scenario.examples.run import client_environment

REPO = Path(__file__).resolve().parents[3]

#: The ego must stop before whatever stands in its lane: an adult, a car, a
#: bicycle or a box, one per case.
OBSTACLES = """
id: obstacle_in_lane
title: Stop before whatever stands in the lane
parameters:
  - {name: obstacle_kind, default: 0, min: 0, max: 3, description: "0 adult, 1 car, 2 bicycle, 3 box"}
sweep:
  constraints:
    obstacle_kind: [{type: values, values: [0, 1, 2, 3]}]
route:
  segments:
    - {kind: lane, length: {min: 100}, shape: straight}
entities:
  - {id: ego, kind: ego, driven_by: autopilot, initial_speed_kmh: 30}
  - id: obstacle
    kind:
      by: "${obstacle_kind}"
      choices:
        - {kind: pedestrian, vehicle_type: "auto:adult"}
        - {kind: vehicle, vehicle_type: auto, size: {length: 4.5, width: 1.8}, color: dark_grey}
        - {kind: bicycle}
        - {kind: prop, vehicle_type: static.prop.creasedbox01}
    spawn: {hidden: true}
actions:
  - id: obstacle_enters
    type: spawn
    actor: obstacle
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {route_pose: "lane ds=40"}
assertions:
  pass:
    - type: entity_distance
      params: {source: ego, target: obstacle, distance: 5.0, rule: less_than}
  fail:
    - type: collision
      params: {target: obstacle}
    - type: timeout
      params: {timeout_seconds: 30}
"""


def _raw() -> dict[str, Any]:
    raw = yaml.safe_load(OBSTACLES)
    assert isinstance(raw, dict)
    return raw


def _document(raw: Optional[dict[str, Any]] = None) -> ScenarioDocument:
    return ScenarioDocument.model_validate(_raw() if raw is None else raw)


def _entity(document: ScenarioDocument, entity_id: str) -> Entity:
    entity = document.entity(entity_id)
    assert entity is not None
    return entity


def _errors(document: ScenarioDocument) -> list[tuple[str, str]]:
    return [(e.path, e.message) for e in validate_document(document).errors]


# -- the model -----------------------------------------------------------------


def test_compile_refuses_an_override_that_breaks_a_chosen_kinds_size() -> None:
    """A size a parameter override makes 0 or less is a CompilationError at
    the choice that holds it, as written (#3811)."""
    raw = _raw()
    raw["parameters"].append({"name": "car_length_m", "default": 4.5})
    raw["entities"][1]["kind"]["choices"][1]["size"]["length"] = "${car_length_m}"
    document = _document(raw)
    compile_document(document, params={"obstacle_kind": 1})
    with pytest.raises(CompilationError) as caught:
        compile_document(document, params={"obstacle_kind": 1, "car_length_m": -1})
    assert [i.path for i in caught.value.issues] == [
        "entities[1].kind.choices[1].size.length"
    ]


def test_a_kind_choice_is_read_and_round_trips() -> None:
    document = _document()
    obstacle = _entity(document, "obstacle")
    assert isinstance(obstacle.kind, KindChoice)
    assert [c.kind for c in obstacle.kind.choices] == [
        "pedestrian",
        "vehicle",
        "bicycle",
        "prop",
    ]
    with pytest.raises(ValueError, match="resolve the document for a case"):
        _ = obstacle.concrete_kind
    text = dump_document_yaml(document)
    dumped = yaml.safe_load(text)["entities"][1]
    # The model is each choice's: none is written on the entity, and a choice
    # says only what it sets.
    assert "vehicle_type" not in dumped and "size" not in dumped
    assert dumped["kind"]["choices"][2] == {"kind": "bicycle"}
    assert ScenarioDocument.model_validate(yaml.safe_load(text)) == document


@pytest.mark.parametrize(
    ("kind", "words"),
    [
        ({"by": "${k}", "choices": [{"kind": "ego"}]}, "kind"),
        ({"by": "${k}", "choices": []}, "at least 1"),
        ({"by": "1", "choices": [{"kind": "prop"}]}, "expression"),
        ({"by": "${k}", "choices": [{"kind": "prop", "speed": 3}]}, "Extra"),
    ],
)
def test_a_malformed_kind_choice_is_refused(kind: dict[str, Any], words: str) -> None:
    with pytest.raises(ValidationError, match=words):
        Entity.model_validate({"id": "obstacle", "kind": kind})


# -- each case -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("index", "kind", "vehicle_type", "size", "color"),
    [
        (0, "pedestrian", "auto:adult", None, None),
        (1, "vehicle", "auto", (4.5, 1.8), "dark_grey"),
        # A choice that names no model: the kind's default.
        (2, "bicycle", "auto", None, None),
        (3, "prop", "static.prop.creasedbox01", None, None),
    ],
)
def test_each_case_compiles_the_kind_and_the_model_it_chooses(
    index: int,
    kind: str,
    vehicle_type: str,
    size: Optional[tuple[float, float]],
    color: Optional[str],
) -> None:
    compiled = compile_document(_document(), params={"obstacle_kind": index})
    (obstacle,) = compiled.npcs
    assert obstacle.concrete_kind == kind
    assert obstacle.vehicle_type == vehicle_type
    assert (None if obstacle.size is None else obstacle.size.metres) == size
    assert obstacle.color == color
    # Its role is the same in every case, and the conditions name it by it.
    assert compiled.roles == {"ego": "Ego", "obstacle": "npc1"}
    assert compiled.fail_conditions[0].params["target"] == "npc1"
    assert compiled.pass_conditions[0].params["target"] == "npc1"
    assert compiled.actions[0].actor_role == "npc1"


def test_a_choice_size_may_be_an_expression() -> None:
    raw = _raw()
    raw["entities"][1]["kind"]["choices"][1]["size"]["length"] = (
        "${4.5 + obstacle_kind}"
    )
    resolved = resolve_document(_document(raw), {"obstacle_kind": 1})
    size = _entity(resolved, "obstacle").size
    assert size is not None and size.metres == (5.5, 1.8)


# -- the validator ---------------------------------------------------------------


def test_the_document_is_valid() -> None:
    assert _errors(_document()) == []


def test_an_index_out_of_the_choices_is_an_error_at_its_point() -> None:
    raw = _raw()
    raw["entities"][1]["kind"]["by"] = "${obstacle_kind + 1}"
    errors = [e for e in _errors(_document(raw)) if e[0].endswith(".by")]
    assert len(errors) == 1
    path, message = errors[0]
    assert path == "entities[1].kind.by"
    assert "obstacle_kind=3" in message and "no index" in message


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("vehicle_type", "vehicle.audi.tt"),
        ("size", {"length": 4.5, "width": 1.8}),
        ("color", "red"),
    ],
)
def test_a_model_on_an_entity_whose_kind_is_chosen_is_an_error(
    key: str, value: Any
) -> None:
    raw = _raw()
    raw["entities"][1][key] = value
    assert any(
        path == f"entities[1].{key}" and "kind.choices" in message
        for path, message in _errors(_document(raw))
    )


def test_each_choice_is_checked_as_the_model_of_its_case_at_its_path() -> None:
    raw = _raw()
    choices = raw["entities"][1]["kind"]["choices"]
    choices[2]["color"] = "teal"
    choices[3]["vehicle_type"] = "vehicle.audi.tt"
    errors = _errors(_document(raw))
    assert any(
        path == "entities[1].kind.choices[2].color"
        and message.startswith("At obstacle_kind=2:")
        for path, message in errors
    )
    assert any(
        path == "entities[1].kind.choices[3].vehicle_type"
        and message.startswith("At obstacle_kind=3:")
        and "static.prop.*" in message
        for path, message in errors
    )


def test_an_action_is_held_to_the_kind_of_each_case_it_is_built_in() -> None:
    raw = _raw()
    raw["actions"].append(
        {
            "id": "obstacle_walks",
            "type": "walk_straight",
            "actor": "obstacle",
            "trigger": {
                "type": "action_state",
                "params": {"action": "obstacle_enters", "state": "completeState"},
            },
            "params": {"speed_ms": 1.0},
        }
    )
    errors = [e for e in _errors(_document(raw)) if e[0] == "actions[1].actor"]
    # The defaults' case (a pedestrian) walks; every other refuses it, each
    # named by its point.
    assert sorted(message.split(":")[0] for _, message in errors) == [
        "At obstacle_kind=1",
        "At obstacle_kind=2",
        "At obstacle_kind=3",
    ]
    assert any("cannot be performed by a prop" in message for _, message in errors)
    # Enabled only where the obstacle is a pedestrian: no case refuses it.
    raw["actions"][1]["enabled"] = "${obstacle_kind == 0}"
    assert not [e for e in _errors(_document(raw)) if e[0] == "actions[1].actor"]


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_each_case_compiles_a_card_only_some_kinds_take(index: int) -> None:
    """The documented example: a card only the pedestrian's cases have,
    switched off in the others, compiles in every case -- where it is
    disabled, it is not held to the case's kind there either, as the
    validator does not hold it (#3854)."""
    raw = _raw()
    raw["actions"].append(
        {
            "id": "obstacle_walks",
            "type": "walk_straight",
            "actor": "obstacle",
            "enabled": "${obstacle_kind == 0}",
            "trigger": {
                "type": "action_state",
                "params": {"action": "obstacle_enters", "state": "completeState"},
            },
            "params": {"speed_ms": 1.0},
        }
    )
    document = _document(raw)
    assert _errors(document) == []
    compiled = compile_document(document, params={"obstacle_kind": index})
    built = [action.node.id for action in compiled.actions]
    if index == 0:
        assert built == ["obstacle_enters", "obstacle_walks"]
        assert compiled.disabled_actions == ()
    else:
        assert built == ["obstacle_enters"]
        assert compiled.disabled_actions == ("obstacle_walks",)


def test_a_disabled_action_of_an_entity_whose_kind_is_not_chosen_is_held_to_it() -> (
    None
):
    """Only an entity whose kind a case chooses has cards some of its cases
    leave out for their kind: on any other, a card it cannot perform is a
    mistake whether or not it is enabled."""
    raw = _raw()
    raw["entities"][1] = {"id": "obstacle", "kind": "pedestrian", "spawn": {}}
    raw["actions"] = [
        {
            "id": "obstacle_changes_lane",
            "type": "lane_change",
            "actor": "obstacle",
            "enabled": False,
            "trigger": {"type": "elapsed_time", "params": {"value": 1.0}},
            "params": {"direction": "left"},
        }
    ]
    assert (
        "actions[0].actor",
        "Lane Change cannot be performed by a pedestrian; it is for ego or vehicle.",
    ) in _errors(_document(raw))
    # Nor when a parameter leaves it out.
    raw["actions"][0]["enabled"] = "${obstacle_kind == 0}"
    assert any(path == "actions[0].actor" for path, _ in _errors(_document(raw)))


# -- a prop entity -----------------------------------------------------------------


def _prop_document(**obstacle: Any) -> ScenarioDocument:
    raw = _raw()
    raw.pop("parameters")
    raw.pop("sweep")
    raw["entities"][1] = {
        "id": "obstacle",
        "kind": "prop",
        "vehicle_type": "static.prop.creasedbox01",
        "spawn": {"hidden": True},
        **obstacle,
    }
    return _document(raw)


def test_a_prop_entity_is_named_by_the_conditions_as_a_road_user() -> None:
    compiled = compile_document(_prop_document())
    (obstacle,) = compiled.npcs
    assert obstacle.concrete_kind == "prop"
    assert compiled.role_of("obstacle") == "npc1"
    # A collision with it, the distance to it, its Spawn card.
    assert compiled.fail_conditions[0].params["target"] == "npc1"
    assert compiled.pass_conditions[0].params["target"] == "npc1"
    assert compiled.actions[0].actor_role == "npc1"


def test_a_prop_entity_defaults_to_a_cone() -> None:
    raw = {"id": "cone", "kind": "prop"}
    assert Entity.model_validate(raw).vehicle_type == "static.prop.constructioncone"


@pytest.mark.parametrize(
    ("obstacle", "path", "words"),
    [
        ({"vehicle_type": "vehicle.audi.tt"}, "vehicle_type", "static.prop.*"),
        ({"vehicle_type": "static.prop.*"}, "vehicle_type", "no wildcards"),
        ({"vehicle_type": "auto"}, "vehicle_type", "static.prop.*"),
        ({"size": {"length": 1.0, "width": 1.0}}, "size", "ignored"),
        ({"color": "red"}, "color", "no colour"),
        ({"initial_speed_kmh": 10.0}, "initial_speed_kmh", "no initial speed"),
    ],
)
def test_what_a_prop_entity_cannot_be(
    obstacle: dict[str, Any], path: str, words: str
) -> None:
    errors = _errors(_prop_document(**obstacle))
    assert any(
        p == f"entities[1].{path}" and words in message for p, message in errors
    ), errors


def test_a_prop_entity_is_spawned_and_despawned_and_does_nothing_else() -> None:
    raw = yaml.safe_load(dump_document_yaml(_prop_document()))
    raw["actions"].append(
        {
            "id": "obstacle_leaves",
            "type": "despawn",
            "actor": "obstacle",
            "trigger": {"type": "elapsed_time", "params": {"value": 10.0}},
            "params": {},
        }
    )
    assert _errors(_document(raw)) == []
    raw["actions"].append(
        {
            "id": "obstacle_moves",
            "type": "lane_change",
            "actor": "obstacle",
            "trigger": {"type": "elapsed_time", "params": {"value": 1.0}},
            "params": {"direction": "left"},
        }
    )
    assert (
        "actions[2].actor",
        "Lane Change cannot be performed by a prop; it is for ego or vehicle.",
    ) in _errors(_document(raw))
    with pytest.raises(CompilationError):
        compile_document(_document(raw))


def test_a_spawn_and_a_despawn_card_on_a_prop_entity_are_built_for_a_prop() -> None:
    """Whether a card puts in or takes away a prop is decided when it is
    built, from its actor's kind in the case."""
    raw = yaml.safe_load(dump_document_yaml(_document()))
    raw["actions"].append(
        {
            "id": "obstacle_leaves",
            "type": "despawn",
            "actor": "obstacle",
            "trigger": {"type": "elapsed_time", "params": {"value": 10.0}},
            "params": {},
        }
    )
    for index, prop in [(0, None), (3, "static.prop.creasedbox01")]:
        compiled = compile_document(_document(raw), params={"obstacle_kind": index})
        assert [a.actor_prop for a in compiled.actions] == [prop, prop]
        ctx = BuildContext(scenario=None)
        spawn, despawn = (instantiate_action(a, ctx) for a in compiled.actions)
        assert isinstance(spawn, SpawnAction) and isinstance(despawn, DespawnAction)
        assert spawn.entity_name == despawn.entity_name == "npc1"
        assert spawn.required_blueprints() == (
            {} if prop is None else {"spawn:obstacle_enters": frozenset({prop})}
        )


# -- the runtime: a prop under the entity's role ---------------------------------


class _Blueprint:
    """A static.prop.* blueprint: has a ``role_name`` attribute, as CARLA's
    and mini-carla's have."""

    def __init__(self, blueprint_id: str) -> None:
        self.id = blueprint_id
        self.attributes: dict[str, str] = {"role_name": "prop"}

    def has_attribute(self, name: str) -> bool:
        return name in self.attributes

    def set_attribute(self, name: str, value: str) -> None:
        self.attributes[name] = value


class _Prop:
    def __init__(self, blueprint: _Blueprint, transform: Any) -> None:
        self.type_id = blueprint.id
        self.attributes = dict(blueprint.attributes)
        self.transform = transform
        self.destroyed = False

    def destroy(self) -> None:
        self.destroyed = True


class _World:
    id = 1

    def __init__(self) -> None:
        self.spawned: list[_Prop] = []

    def get_blueprint_library(self) -> Any:
        def find(name: str) -> list[_Blueprint]:
            return [_Blueprint(name)] if name.startswith("static.prop.") else []

        return SimpleNamespace(filter=find)

    def get_map(self) -> Any:
        ground = SimpleNamespace(
            transform=SimpleNamespace(location=SimpleNamespace(z=0.0))
        )
        return SimpleNamespace(get_waypoint=lambda *a, **k: ground)

    def get_actors(self) -> list[Any]:
        return []

    def try_spawn_actor(self, blueprint: _Blueprint, transform: Any) -> _Prop:
        prop = _Prop(blueprint, transform)
        self.spawned.append(prop)
        return prop


@pytest.fixture(autouse=True)
def _no_props_standing() -> Iterator[None]:
    prop_module._STANDING.clear()
    yield
    prop_module._STANDING.clear()


_BOX = "static.prop.creasedbox01"


def test_a_prop_entity_is_put_in_under_its_role_and_taken_away() -> None:
    world = _World()
    spawn = SpawnAction(
        "npc1", position=CarlaWorldPose(10.0, -3.0, 0.0, yaw=0.0), actor_prop=_BOX
    )
    assert spawn.entity_name == "npc1"
    assert spawn.required_blueprints() == {
        "spawn": frozenset({"static.prop.creasedbox01"})
    }
    check_required_blueprints([spawn], world)  # type: ignore[arg-type]
    spawn.tick(world, 0.0)  # type: ignore[arg-type]
    (box,) = world.spawned
    # Spawned under the role the conditions find it by.
    assert box.type_id == "static.prop.creasedbox01"
    assert box.attributes["role_name"] == "npc1"
    assert prop_module.standing_props() == ["npc1"]
    # A Despawn card on the entity takes it away.
    DespawnAction("npc1", actor_prop=_BOX).tick(world, 0.1)  # type: ignore[arg-type]
    assert box.destroyed and prop_module.standing_props() == []


def test_a_despawn_of_a_road_user_takes_away_no_prop_of_its_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A Spawn card's prop and a road user's role are two names: a Despawn
    card on the road user ``npc1`` leaves a prop named ``npc1`` standing."""
    world = _World()
    added = SpawnAction(name="npc1", position=CarlaWorldPose(1.0, 1.0, 0.0, 0.0))
    added.tick(world, 0.0)  # type: ignore[arg-type]
    (box,) = world.spawned
    DespawnAction("npc1").tick(world, 0.1)  # type: ignore[arg-type]
    assert not box.destroyed and prop_module.standing_props() == ["npc1"]
    assert "'npc1' is not in the world" in caplog.text


def test_a_prop_entity_with_no_place_of_its_own_stands_where_it_was_declared() -> None:
    world = _World()
    spawn = SpawnAction("npc1", actor_prop=_BOX)
    spawn.declare_spawn(CarlaWorldPose(4.0, 2.0, 0.0, yaw=90.0))
    spawn.tick(world, 0.0)  # type: ignore[arg-type]
    (box,) = world.spawned
    location = box.transform.location
    assert (location.x, location.y) == pytest.approx((4.0, 2.0))
    assert box.transform.rotation.yaw == pytest.approx(90.0)


def test_a_prop_entity_with_no_place_at_all_is_not_put_in(
    caplog: pytest.LogCaptureFixture,
) -> None:
    world = _World()
    spawn = SpawnAction("npc1", actor_prop=_BOX)
    spawn.declare_spawn(None)
    spawn.tick(world, 0.0)  # type: ignore[arg-type]
    assert world.spawned == []
    assert "has no place" in caplog.text


@pytest.mark.parametrize("blueprint", ["vehicle.audi.tt", "static.prop.*"])
def test_a_prop_entity_is_one_prop_blueprint(blueprint: str) -> None:
    with pytest.raises(ValueError, match="static.prop"):
        SpawnAction("npc1", actor_prop=blueprint)


def test_a_prop_entity_is_put_in_and_taken_away_by_its_role() -> None:
    at = CarlaWorldPose(0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="by its role"):
        SpawnAction(name="box", position=at, actor_prop=_BOX)
    with pytest.raises(ValueError, match="by its role"):
        DespawnAction(name="box", actor_prop=_BOX)


# -- on mini-carla -------------------------------------------------------------------


@pytest.mark.slow
def test_the_prop_case_runs_on_mini_carla_and_is_named_by_its_role(
    tmp_path: Path,
) -> None:
    """The box case of the document, run as the editor's preview runs it: the
    Spawn card puts the prop entity in under its role, the distance condition
    finds it by that role, and the trajectory log records it as a prop."""
    pytest.importorskip("stl_driver")
    raw = _raw()
    # Holds as soon as the box stands anywhere near: what is checked is that
    # the condition finds it, not how the ego drives up to it.
    raw["assertions"]["pass"][0]["params"]["distance"] = 200.0
    # The STL driver drives the ego only as a specified vehicle, against the
    # bounds of the road users the document may place: made up, no vehicle's
    # and no one's (the preview refuses a document without them).
    raw["entities"][0]["specified_vehicle"] = {
        "length_m": 3.8,
        "width_m": 1.8,
        "minimum_turning_radius_m": 5.0,
    }
    raw["parameters"] += [
        {"name": f"{kind}_{bound}", "default": 1.0, "min": 0.0, "max": 1.0}
        for kind in ("vehicle", "bicycle", "pedestrian")
        for bound in ("lateral_speed_max_mps", "decel_max_mps2")
    ]
    doc_path = tmp_path / "doc.yaml"
    doc_path.write_text(dump_document_yaml(_document(raw)), encoding="utf-8")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.authoring.preview",
            "-o",
            str(tmp_path / "run"),
            "--xodr",
            str(REPO / "data" / "nishishinjuku_carla.xodr"),
            "--osm",
            str(REPO / "data" / "nishishinjuku.osm"),
            str(doc_path),
            "scenario.params={obstacle_kind:3}",
        ],
        capture_output=True,
        text=True,
        # mini-carla speaks LibCarla ue58-dev's RPC (test_authoring_preview).
        env=client_environment(MINI_CARLA_CLIENT_REF),
        cwd=tmp_path,
        timeout=600,
        check=False,
    )
    result = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["result"] is not None, done.stderr[-4000:]
    assert result["result"]["passed"] is True, result["result"]["message"]
    assert "'npc1'" in result["result"]["message"]
    props = [
        json.loads(line)
        for line in Path(result["trajectory"]).read_text().splitlines()
        if line.startswith('{"type":"prop"')
    ]
    assert props and {p["name"] for p in props} == {"npc1"}
    assert {p["type_id"] for p in props} == {"static.prop.creasedbox01"}
