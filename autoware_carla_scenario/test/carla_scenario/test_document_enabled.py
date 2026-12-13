"""Actions and entities only some cases of a document have: ``enabled``.

Euro NCAP CCCscp runs its Standard Range with three parked obstruction cars
and its Extended Range without them -- one document, a swept parameter, and
an ``enabled`` switch, a bool or an expression resolved per case
(``docs/logical_scenarios.md``, "Actions and entities only some cases
have").
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from pydantic import ValidationError

from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.authoring.compiler import compile_document
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    ConditionNode,
    Entity,
    ScenarioDocument,
    can_be_disabled,
)
from autoware_carla_scenario.authoring.parameters import resolve_document
from autoware_carla_scenario.authoring.persistence import DraftStore
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions import ActionStateCondition
from autoware_carla_scenario.declarative import _NotBuiltAction
from autoware_carla_scenario.editor.app import create_app
from autoware_carla_scenario.editor.service import EditorService

#: A CCCscp-like document: the obstruction car is spawned in the Standard
#: Range only (``obstructed == 1``); the GVT crosses in every case.
CCCSCP = """
id: cccscp_obstruction
title: Car-to-Car Crossing straight path
parameters:
  - {name: obstructed, default: 1, min: 0, max: 1}
sweep:
  constraints:
    obstructed: [{type: values, values: [0, 1]}]
  tags:
    standard: "obstructed == 1"
    extended: "obstructed == 0"
route:
  segments:
    - {kind: lane, length: {min: 100}, shape: straight}
entities:
  - {id: ego, kind: ego, driven_by: autopilot, initial_speed_kmh: 30}
  - {id: gvt, kind: vehicle, spawn: {hidden: true}}
  - id: obstruction_1
    kind: vehicle
    enabled: "${obstructed == 1}"
    spawn: {hidden: true}
actions:
  - id: gvt_enters
    type: spawn
    actor: gvt
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {speed_ms: 0.0, route_pose: "lane ds=40 offset=3.5"}
  - id: obstruction_1_parked
    type: spawn
    actor: obstruction_1
    trigger: {type: route_progress, params: {value: 0.0, anchor: start}}
    params: {speed_ms: 0.0, route_pose: "lane ds=30 offset=3.5"}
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


def _document(raw: str = CCCSCP, **changes: Any) -> ScenarioDocument:
    data = yaml.safe_load(raw)
    data.update(changes)
    return ScenarioDocument.model_validate(data)


# -- the model ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "stored"),
    [
        (True, True),
        (False, False),
        ("false", False),
        ("yes", True),
        (0, False),
        ("${obstructed == 1}", "${obstructed == 1}"),
        (" ${x} ", "${x}"),
    ],
)
def test_enabled_takes_a_bool_or_an_expression(value: Any, stored: Any) -> None:
    assert Entity(id="car", enabled=value).enabled == stored
    assert ActionNode(type="spawn", enabled=value).enabled == stored


def test_enabled_refuses_a_word() -> None:
    with pytest.raises(ValidationError, match="true or false, or an expression"):
        Entity(id="car", enabled="maybe")


def test_only_true_cannot_be_disabled() -> None:
    assert not can_be_disabled(True)
    assert can_be_disabled(False)
    assert can_be_disabled("${obstructed == 1}")


def test_the_switch_round_trips_and_a_default_one_is_not_written() -> None:
    document = _document()
    dumped = document.to_yaml_dict()
    assert dumped["entities"][2]["enabled"] == "${obstructed == 1}"
    assert "enabled" not in dumped["entities"][1]
    assert all("enabled" not in action for action in dumped["actions"])
    assert ScenarioDocument.model_validate(dumped) == document
    document.actions[0].enabled = False
    assert document.to_yaml_dict()["actions"][0]["enabled"] is False


# -- resolution and compilation per case ---------------------------------------


def test_resolution_makes_each_switch_a_bool() -> None:
    document = _document()
    assert resolve_document(document, {"obstructed": 0}).entities[2].enabled is False
    assert resolve_document(document, {"obstructed": 1}).entities[2].enabled is True


@pytest.mark.parametrize(
    ("obstructed", "npcs", "actions", "disabled"),
    [
        (1, ["gvt", "obstruction_1"], ["gvt_enters", "obstruction_1_parked"], ()),
        (0, ["gvt"], ["gvt_enters"], ("obstruction_1_parked",)),
    ],
)
def test_compile_drops_a_disabled_entity_and_its_actions(
    obstructed: int, npcs: list[str], actions: list[str], disabled: tuple[str, ...]
) -> None:
    compiled = compile_document(_document(), params={"obstructed": obstructed})
    assert [e.id for e in compiled.npcs] == npcs
    assert [a.node.id for a in compiled.actions] == actions
    assert compiled.disabled_actions == disabled
    assert compiled.disabled_entities == (() if obstructed else ("obstruction_1",))
    # Each entity keeps its role whatever the case, so the others' are stable.
    assert compiled.roles == {"ego": "Ego", "gvt": "npc1", "obstruction_1": "npc2"}


def test_compile_drops_a_disabled_action() -> None:
    document = _document()
    document.actions[0].enabled = False
    compiled = compile_document(document)
    assert [a.node.id for a in compiled.actions] == ["obstruction_1_parked"]
    assert compiled.disabled_actions == ("gvt_enters",)
    # The entity is still spawned: only its card is switched off.
    assert [e.id for e in compiled.npcs] == ["gvt", "obstruction_1"]


def test_a_disabled_action_stands_as_one_that_never_started() -> None:
    placeholder = _NotBuiltAction("gvt_enters")
    actions: dict[str, Any] = {"gvt_enters": placeholder}
    waits_for_completion = ActionStateCondition(
        "gvt_enters", ActionState.COMPLETE, actions
    )
    waits_in_standby = ActionStateCondition("gvt_enters", ActionState.STANDBY, actions)
    assert waits_for_completion.check(None, 1.0) is None  # type: ignore[arg-type]
    result = waits_in_standby.check(None, 1.0)  # type: ignore[arg-type]
    assert result is not None and result.passed


# -- an environment action names no entity (#3473) ------------------------------


def _with_weather(**changes: Any) -> ScenarioDocument:
    """CCCSCP plus a weather card whose ignored ``actor`` names the obstruction
    car, as hand-written or exported YAML may (the editor clears it)."""
    document = _document(**changes)
    document.actions.append(
        ActionNode(id="weather", type="environment", actor="obstruction_1")
    )
    return document


@pytest.mark.parametrize("obstructed", [0, 1])
def test_an_environment_action_is_built_whatever_entity_it_names(
    obstructed: int,
) -> None:
    compiled = compile_document(_with_weather(), params={"obstructed": obstructed})
    assert "weather" in [a.node.id for a in compiled.actions]
    assert "weather" not in compiled.disabled_actions
    assert compiled.disabled_entities == (() if obstructed else ("obstruction_1",))


def test_an_environment_action_is_built_beside_a_literally_disabled_entity() -> None:
    document = _with_weather(parameters=[], sweep=None)
    document.entities[2].enabled = False
    compiled = compile_document(document)
    assert [a.node.id for a in compiled.actions] == ["gvt_enters", "weather"]
    assert compiled.disabled_actions == ("obstruction_1_parked",)
    # It is the world's: logged on the world, not on the entity it names.
    weather = next(a for a in compiled.actions if a.node.id == "weather")
    assert weather.actor_role is None
    assert compiled.actions[0].actor_role == "npc1"


@pytest.mark.parametrize("obstructed", [0, 1])
def test_is_enabled_does_not_grey_an_environment_action_with_its_actor(
    obstructed: int,
) -> None:
    document = _with_weather()
    params = {"obstructed": obstructed}
    weather = document.action("weather")
    parked = document.action("obstruction_1_parked")
    assert weather is not None and parked is not None
    assert document.is_enabled(weather, params)
    assert document.is_enabled(parked, params) is bool(obstructed)


def test_the_validator_warns_of_an_actor_on_an_environment_action() -> None:
    report = validate_document(_with_weather())
    assert report.ok, report.errors
    warning = next(w for w in report.warnings if w.path == "actions[2].actor")
    assert "'obstruction_1' is ignored" in warning.message
    assert "does not follow that entity's `enabled`" in warning.message
    assert warning.object_id == "weather"


def test_an_environment_action_is_not_switched_off_with_the_entity_it_names() -> None:
    # Its trigger watches the obstruction car: since the card is built in
    # every case, the condition sees no such actor where the car is disabled,
    # which is warned of as for any other card.
    document = _with_weather()
    document.actions[2].trigger = ConditionNode(
        type="collision", params={"target": "obstruction_1"}
    )
    document.actions[0].trigger = _waits_on("weather")
    warnings = validate_document(document).warnings
    assert any(
        w.path == "actions[2].trigger" and "sees no such actor" in w.message
        for w in warnings
    )
    assert not [w for w in warnings if w.path == "actions[0].trigger"]


def test_deleting_the_named_entity_keeps_the_environment_action(
    tmp_path: Path,
) -> None:
    document = _with_weather()
    EditorService(DraftStore(tmp_path / "drafts")).delete_entity(
        document, "obstruction_1"
    )
    assert [a.id for a in document.actions] == ["gvt_enters", "weather"]
    weather = document.action("weather")
    assert weather is not None and weather.actor is None
    assert document.lane_members(None) == [weather]


# -- the validator -------------------------------------------------------------


def test_the_ego_cannot_be_disabled() -> None:
    document = _document()
    document.entities[0].enabled = "${obstructed == 1}"
    assert any(
        e.path == "entities[0].enabled" and "ego cannot be disabled" in e.message
        for e in validate_document(document).errors
    )


def test_an_enabled_expression_naming_no_parameter_is_an_error() -> None:
    document = _document()
    document.entities[2].enabled = "${obstruct == 1}"
    assert any(
        e.path == "entities[2].enabled" and "'obstruct'" in e.message
        for e in validate_document(document).errors
    )


def test_the_entitys_own_actions_draw_no_warning() -> None:
    report = validate_document(_document())
    assert report.ok, report.errors
    assert not [w for w in report.warnings if "disabled in some cases" in w.message]


def test_a_condition_naming_an_entity_that_can_be_disabled_is_warned_of() -> None:
    document = _document()
    document.assertions.fail_conditions[0].params["target"] = "obstruction_1"
    report = validate_document(document)
    assert report.ok
    warning = next(w for w in report.warnings if w.path == "assertions.fail[0]")
    assert "'obstruction_1'" in warning.message
    assert "${obstructed == 1}" in warning.message
    assert "sees no such actor" in warning.message


def _waits_on(action_id: str) -> ConditionNode:
    return ConditionNode(
        type="action_state", params={"action": action_id, "state": "completeState"}
    )


def test_waiting_on_an_action_that_can_be_disabled_is_warned_of() -> None:
    document = _document()
    document.actions[0].trigger = _waits_on("obstruction_1_parked")
    report = validate_document(document)
    warning = next(w for w in report.warnings if w.path == "actions[0].trigger")
    assert "'obstruction_1_parked'" in warning.message
    assert "never started (standbyState)" in warning.message
    assert warning.object_id == "gvt_enters"


def test_a_reference_switched_off_with_its_target_is_not_warned_of() -> None:
    document = _document()
    gvt_enters = document.actions[0]
    gvt_enters.enabled = "${obstructed == 1}"
    gvt_enters.trigger = _waits_on("obstruction_1_parked")
    report = validate_document(document)
    assert not [w for w in report.warnings if w.path == "actions[0].trigger"]


def test_a_literal_false_is_warned_of_too() -> None:
    document = _document(parameters=[], sweep=None)
    document.entities[2].enabled = False
    document.assertions.fail_conditions[0].params["target"] = "obstruction_1"
    warning = next(
        w
        for w in validate_document(document).warnings
        if w.path == "assertions.fail[0]"
    )
    assert "(enabled: false)" in warning.message


# -- the editor ---------------------------------------------------------------


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(draft_dir=tmp_path / "drafts", export_dir=tmp_path / "packages"),
        base_url="http://127.0.0.1",
    )


@pytest.fixture
def draft_id(client: TestClient) -> str:
    response = client.post(
        "/new", data={"kind": "cut_in", "title": "Cut in"}, follow_redirects=False
    )
    return response.headers["location"].rsplit("/", 1)[-1]


def _stored(tmp_path: Path, draft_id: str) -> ScenarioDocument:
    draft = DraftStore(tmp_path / "drafts").get(draft_id)
    assert draft is not None
    return draft.document


def _declare_obstructed(client: TestClient, draft_id: str) -> None:
    client.post(
        f"/draft/{draft_id}/scenario",
        data={
            "parameters_form": "1",
            "parameters.__rows": "1",
            "parameters.0.name": "obstructed",
            "parameters.0.default": "0",
            "parameters.0.min": "0",
            "parameters.0.max": "1",
        },
    )


class TestTheEditorsSwitch:
    def test_the_action_card_unchecks_and_rechecks(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        action = _stored(tmp_path, draft_id).actions[0]
        body = client.get(f"/draft/{draft_id}/inspector/{action.id}").text
        assert 'name="enabled_shown"' in body
        assert 'name="enabled_when"' not in body  # no parameters yet
        client.post(
            f"/draft/{draft_id}/action/{action.id}", data={"enabled_shown": "1"}
        )
        assert _stored(tmp_path, draft_id).actions[0].enabled is False
        canvas = client.get(f"/draft/{draft_id}").text
        assert "is-disabled" in canvas
        client.post(
            f"/draft/{draft_id}/action/{action.id}",
            data={"enabled_shown": "1", "enabled": "on"},
        )
        assert _stored(tmp_path, draft_id).actions[0].enabled is True

    def test_a_form_without_the_switch_leaves_it(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        action = _stored(tmp_path, draft_id).actions[0]
        client.post(f"/draft/{draft_id}/action/{action.id}", data={"title": "x"})
        assert _stored(tmp_path, draft_id).actions[0].enabled is True

    def test_the_entity_card_takes_an_expression(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare_obstructed(client, draft_id)
        client.post(
            f"/draft/{draft_id}/entity/npc1",
            data={
                "enabled_shown": "1",
                "enabled": "on",
                "enabled_when": "${obstructed == 1}",
            },
        )
        document = _stored(tmp_path, draft_id)
        assert document.entity("npc1").enabled == "${obstructed == 1}"  # type: ignore[union-attr]
        body = client.get(f"/draft/{draft_id}/inspector/npc1").text
        assert 'value="${obstructed == 1}"' in body
        # The default (0) leaves it out: its lane is drawn greyed.
        canvas = client.get(f"/draft/{draft_id}").text
        assert 'ed-lane is-disabled" data-entity="npc1"' in canvas
        assert "if ${obstructed == 1}" in canvas

    def test_the_ego_card_offers_no_switch(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        body = client.get(f"/draft/{draft_id}/inspector/ego").text
        assert 'name="enabled_shown"' not in body
        client.post(f"/draft/{draft_id}/entity/ego", data={"enabled_shown": "1"})
        assert _stored(tmp_path, draft_id).entity("ego").enabled is True  # type: ignore[union-attr]

    def test_a_word_in_enabled_when_is_refused(
        self, client: TestClient, draft_id: str, tmp_path: Path
    ) -> None:
        _declare_obstructed(client, draft_id)
        response = client.post(
            f"/draft/{draft_id}/entity/npc1",
            data={"enabled_shown": "1", "enabled_when": "obstructed == 1"},
        )
        assert "is not an expression" in response.text
        assert _stored(tmp_path, draft_id).entity("npc1").enabled is True  # type: ignore[union-attr]
