"""Waypoint conditions on a *Set Goal* card with written-out waypoints: the IR, its checks, its build.

A card's ``advance_conditions`` say what a vertex of its trajectory is
departed on (counted from 1: the Nth vertex, blank and comment lines not
counted).  A time is one of them, a ``trajectory_time`` condition; any other
condition tree is written as a trigger is.  These tests follow one from the
document -- and the editor that writes it -- through the validator to the
runtime action, whose vertex then carries the condition the same builders
make for a trigger.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from autoware_carla_scenario import (
    AndCondition,
    ElapsedTimeCondition,
    EntityDistanceCondition,
    RoutingAction,
    RelativeLanePose,
)
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import (
    BuildContext,
    CompilationError,
    compile_document,
)
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Assertions,
    ConditionNode,
    Entity,
    ScenarioDocument,
    SpawnSpec,
    VertexCondition,
)
from autoware_carla_scenario.authoring.persistence import (
    DraftStore,
    load_document,
    save_document,
)
from autoware_carla_scenario.authoring.validator import validate_document

_ROWS = [[100.0, 200.0, None], [110.0, 200.0, None], [120.0, 200.0, None]]
_RELATIVE_ROWS = [[0.0, 0.0, 0, None], [20.0, 0.0, 1, None], [40.0, 0.0, 1, None]]


def _wait(seconds: float = 5.0) -> ConditionNode:
    return ConditionNode(type="elapsed_time", params={"duration_seconds": seconds})


def _time(seconds: float) -> ConditionNode:
    return ConditionNode(type="trajectory_time", params={"time": seconds})


def _document(
    gates: list[VertexCondition],
    params: dict[str, Any] | None = None,
    action_type: str = "routing",
    *,
    timed: bool = False,
) -> ScenarioDocument:
    """A card with *gates*; untimed unless *timed* (then *gates* hold the times)."""
    base = {"path_source": "vertices", "vertices": _ROWS} if params is None else params
    if action_type == "routing":
        base = {"time_domain": "relative" if timed else "none", **base}
    return ScenarioDocument(
        id="s",
        entities=[
            Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)),
            Entity(id="npc1", kind="vehicle", spawn=SpawnSpec(lanelet_id=2)),
        ],
        actions=[
            ActionNode(
                id="a1",
                type=action_type,
                actor="npc1",
                params=base,
                advance_conditions=gates,
            )
        ],
        assertions=Assertions.model_validate({"pass": [_wait()]}),
    )


def _errors(document: ScenarioDocument) -> list[str]:
    return [issue.message for issue in validate_document(document).errors]


def _built(document: ScenarioDocument, action_id: str = "a1") -> RoutingAction:
    compiled = compile_document(document)
    (card,) = [a for a in compiled.actions if a.node.id == action_id]
    action = instantiate_action(card, BuildContext(scenario=None))
    assert isinstance(action, RoutingAction)
    return action


# ---------------------------------------------------------------------------
# The document
# ---------------------------------------------------------------------------


class TestTheDocument:
    def test_it_round_trips_through_yaml(self, tmp_path: Path) -> None:
        document = _document(
            [
                VertexCondition(vertex=1, condition=_time(0.0)),
                VertexCondition(vertex=2, condition=_wait(3.0)),
                VertexCondition(vertex=3, condition=_time(6.0)),
            ],
            timed=True,
        )
        path = save_document(document, tmp_path / "s.yaml")
        text = path.read_text()
        assert "advance_conditions" in text and "trajectory_time" in text
        loaded = load_document(path)
        assert loaded == document
        assert [g.vertex for g in loaded.actions[0].advance_conditions] == [1, 2, 3]

    def test_an_older_document_without_any_still_loads(self) -> None:
        raw = _document([]).to_yaml_dict()
        del raw["actions"][0]["advance_conditions"]
        assert ScenarioDocument.model_validate(raw).actions[0].advance_conditions == []

    def test_vertices_are_counted_from_one(self) -> None:
        with pytest.raises(ValidationError):
            VertexCondition(vertex=0, condition=_wait())

    def test_the_condition_is_found_like_any_other(self) -> None:
        gate = VertexCondition(vertex=2, condition=_wait())
        document = _document([gate])
        assert document.condition(gate.condition.id) is gate.condition
        owner = document.vertex_condition_of(gate.condition.id)
        assert owner is not None and owner[1] is gate
        assert (
            document.vertex_condition_of(document.assertions.pass_conditions[0].id)
            is None
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_on_any_vertex_the_last_included(self) -> None:
        for vertex in (1, 2, 3):
            gate = VertexCondition(vertex=vertex, condition=_wait())
            assert _errors(_document([gate])) == [], vertex

    def test_not_past_the_last_vertex(self) -> None:
        errors = _errors(_document([VertexCondition(vertex=7, condition=_wait())]))
        assert any("There is no vertex 7: the trajectory has 3" in e for e in errors)

    def test_one_per_vertex_a_time_included(self) -> None:
        errors = _errors(
            _document(
                [
                    VertexCondition(vertex=2, condition=_time(1.0)),
                    VertexCondition(vertex=2, condition=_wait(1.0)),
                ]
            )
        )
        assert any("two waypoint conditions" in e for e in errors)

    def test_times_and_conditions_mix(self) -> None:
        gates = [
            VertexCondition(vertex=1, condition=_time(0.0)),
            VertexCondition(vertex=2, condition=_wait()),
            VertexCondition(vertex=3, condition=_time(4.0)),
        ]
        assert _errors(_document(gates, timed=True)) == []

    def test_once_timed_every_vertex_departs_on_something(self) -> None:
        gates = [
            VertexCondition(vertex=1, condition=_time(0.0)),
            VertexCondition(vertex=3, condition=_time(4.0)),
        ]
        errors = _errors(_document(gates, timed=True))
        assert any(
            "either every vertex has a time" in e.lower() and "vertex 2" in e
            for e in errors
        )

    def test_times_do_not_decrease(self) -> None:
        gates = [
            VertexCondition(vertex=1, condition=_time(3.0)),
            VertexCondition(vertex=2, condition=_wait()),
            VertexCondition(vertex=3, condition=_time(1.0)),
        ]
        assert any("times decrease" in e for e in _errors(_document(gates, timed=True)))

    def test_a_time_reference_needs_times(self) -> None:
        gates = [VertexCondition(vertex=2, condition=_wait())]
        errors = _errors(_document(gates, timed=True))
        assert any("needs a time on every vertex" in e for e in errors)

    def test_a_trajectory_time_goes_on_a_vertex_whole(self) -> None:
        nested = VertexCondition(
            vertex=2,
            condition=ConditionNode(type="all", children=[_time(1.0), _wait()]),
        )
        assert any(
            "only goes on a Set Goal card's waypoint condition" in e
            for e in _errors(_document([nested]))
        )
        trigger = _document([])
        trigger.actions[0].trigger = _time(1.0)
        assert any("departure time" in e for e in _errors(trigger))

    def test_waiting_on_its_own_action_finishing_is_refused(self) -> None:
        for state in ("completeState", "endTransition", "standbyState"):
            gate = VertexCondition(
                vertex=2,
                condition=ConditionNode(
                    type="all",
                    children=[
                        _wait(),
                        ConditionNode(
                            type="action_state", params={"action": "a1", "state": state}
                        ),
                    ],
                ),
            )
            errors = _errors(_document([gate]))
            assert any("its own action" in e for e in errors), state

    def test_its_own_action_running_is_fine(self) -> None:
        gate = VertexCondition(
            vertex=2,
            condition=ConditionNode(
                type="action_state", params={"action": "a1", "state": "runningState"}
            ),
        )
        assert _errors(_document([gate])) == []

    def test_not_on_a_lanelet_path(self) -> None:
        document = _document(
            [VertexCondition(vertex=2, condition=_wait())],
            {"path_source": "lanelets", "lanelet_ids": [1, 2], "speed_kmh": 30.0},
        )
        assert any(
            "lanelet path's vertices are generated" in e for e in _errors(document)
        )

    def test_the_condition_is_checked_as_a_trigger_is(self) -> None:
        unknown = _document(
            [VertexCondition(vertex=2, condition=ConditionNode(type="no_such_thing"))]
        )
        assert any(
            "Unknown condition type 'no_such_thing'" in e for e in _errors(unknown)
        )
        nobody = _document(
            [
                VertexCondition(
                    vertex=2,
                    condition=ConditionNode(
                        type="entity_distance",
                        params={"source": "npc1", "target": "ghost"},
                    ),
                )
            ]
        )
        assert any("ghost" in e for e in _errors(nobody))
        empty_all = _document(
            [VertexCondition(vertex=2, condition=ConditionNode(type="all"))]
        )
        assert any("needs at least" in e for e in _errors(empty_all))

    def test_an_action_without_vertices_takes_none(self) -> None:
        document = _document(
            [VertexCondition(vertex=1, condition=_wait())],
            {"target_speed_kmh": 20.0},
            action_type="set_speed",
        )
        assert any("takes no waypoint conditions" in e for e in _errors(document))

    def test_relative_vertices_are_counted_the_same(self) -> None:
        params = {"path_source": "relative_lane", "relative_vertices": _RELATIVE_ROWS}
        gates = [VertexCondition(vertex=2, condition=_wait())]
        assert _errors(_document(gates, params)) == []
        far = [VertexCondition(vertex=4, condition=_wait())]
        assert any("There is no vertex 4" in e for e in _errors(_document(far, params)))

    def test_an_invalid_gate_blocks_compilation(self) -> None:
        with pytest.raises(CompilationError):
            compile_document(_document([VertexCondition(vertex=7, condition=_wait())]))


# ---------------------------------------------------------------------------
# What it builds
# ---------------------------------------------------------------------------


class TestSpeed:
    def test_a_negative_speed_is_a_document_error(self) -> None:
        document = _document([])
        document.actions[0].params["speed_ms"] = -1.0
        assert any("Speed must not be negative" in e for e in _errors(document))
        document.actions[0].params["speed_ms"] = 0.0
        assert _errors(document) == []


class TestBuild:
    def test_times_and_conditions_become_the_vertices_advance(self) -> None:
        action = _built(
            _document(
                [
                    VertexCondition(vertex=1, condition=_time(0.0)),
                    VertexCondition(vertex=2, condition=_wait(7.0)),
                    VertexCondition(vertex=3, condition=_time(9.0)),
                ],
                timed=True,
            )
        )
        vertices = action.trajectory.vertices
        assert [v.time for v in vertices] == [0.0, None, 9.0]
        advance = vertices[1].advance
        assert isinstance(advance, ElapsedTimeCondition)
        assert advance.duration_seconds == 7.0
        assert action.trajectory.is_gated

    def test_compositions_and_entity_references_build_as_for_a_trigger(self) -> None:
        gate = VertexCondition(
            vertex=1,
            condition=ConditionNode(
                type="all",
                children=[
                    _wait(2.0),
                    ConditionNode(
                        type="entity_distance",
                        params={
                            "source": "npc1",
                            "target": "ego",
                            "rule": "greater_than",
                            "distance": 30.0,
                        },
                    ),
                ],
            ),
        )
        compiled = compile_document(_document([gate]))
        (card,) = [a for a in compiled.actions if a.node.id == "a1"]
        ((index, condition),) = card.advance_conditions
        assert index == 0  # the document's vertex 1
        # Entity ids are resolved to the roles the runtime knows.
        assert condition.children[1].params["target"] == "Ego"
        action = instantiate_action(card, BuildContext(scenario=None))
        assert isinstance(action, RoutingAction)
        advance = action.trajectory.vertices[0].advance
        assert isinstance(advance, AndCondition)
        assert isinstance(advance._conditions[1], EntityDistanceCondition)

    def test_a_relative_card_carries_its_conditions(self) -> None:
        params = {"path_source": "relative_lane", "relative_vertices": _RELATIVE_ROWS}
        action = _built(
            _document([VertexCondition(vertex=2, condition=_wait())], params)
        )
        vertex = action.trajectory.vertices[1]
        assert isinstance(vertex.position, RelativeLanePose)
        assert isinstance(vertex.advance, ElapsedTimeCondition)

    def test_the_card_speed_reaches_the_action(self) -> None:
        document = _document([])
        document.actions[0].params["speed_ms"] = 4.5
        assert _built(document)._given_speed == 4.5

    def test_without_conditions_the_trajectory_is_ungated(self) -> None:
        assert not _built(_document([])).trajectory.is_gated


# ---------------------------------------------------------------------------
# The editor
# ---------------------------------------------------------------------------


def _stored(store: DraftStore, draft_id: str) -> ScenarioDocument:
    draft = store.get(draft_id)
    assert draft is not None
    return draft.document
