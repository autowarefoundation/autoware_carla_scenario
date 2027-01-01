"""What the validator accepts, the builder builds (#1021).

A card the validator passes but whose action or condition refuses its
arguments fails only in ``DeclarativeScenario.setup``, against a live CARLA
world, after the document has saved, compiled and exported.  The checks here
keep the two in step: the Spawn and Despawn cards' actor-or-prop choice, a
prop's place, and -- for every card type in the registry, over a set of
representative field combinations -- "accepted implies builds".
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest

from autoware_carla_scenario.actions import RoutingAction, SpawnAction
from autoware_carla_scenario.authoring import compiler, registry
from autoware_carla_scenario.authoring.builders import (
    instantiate_action,
    instantiate_condition,
)
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import (
    BindingRef,
    ConstraintNode,
    LaneletChoice,
    ScenarioDocument,
)
from autoware_carla_scenario.authoring.registry import FieldSpec
from autoware_carla_scenario.authoring.validator import (
    ValidationReport,
    _check_binding,
    _check_constraint,
    _Collector,
    _traffic_mean_bounds,
    validate_document,
)
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
from autoware_carla_scenario.sweeper.bindings import parse_binding
from autoware_carla_scenario.sweeper.constraints import parse_constraint

from .test_play_motion import _write_motion
from .test_replay_traffic import write_t4_dataset

_DATA = Path(__file__).resolve().parents[3] / "data"
#: A road lanelet of the fixture map.
_LANELET = 243
#: A lanelet of the fixture map with a stop line of its own.
_OWN_STOP_LINE_LANELET = 249
#: Entity ids by the kind a card's actor may be.
_ENTITIES = {"ego": "ego", "vehicle": "car", "pedestrian": "ped"}


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    """Load the fixture map once: conditions resolve their places on it."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


@pytest.fixture(autouse=True)
def _module_map(loaded_map: MapManager) -> None:
    """Keep this module's map in place for each test (conftest restores it)."""
    MapManager._instance = loaded_map


def _document(
    action: Optional[dict[str, Any]] = None,
    trigger: Optional[dict[str, Any]] = None,
) -> ScenarioDocument:
    return ScenarioDocument.model_validate(
        {
            "entities": [
                {"id": "ego", "kind": "ego", "spawn": {"lanelet_id": 242}},
                {
                    "id": "car",
                    "kind": "vehicle",
                    "spawn": {"lanelet_id": _LANELET, "hidden": True},
                },
                {"id": "ped", "kind": "pedestrian", "spawn": {"lanelet_id": _LANELET}},
            ],
            "actions": [action] if action is not None else [],
            "assertions": {
                "pass": [
                    trigger
                    or {"type": "elapsed_time", "params": {"duration_seconds": 5.0}}
                ],
                "fail": [{"type": "timeout", "params": {"timeout_seconds": 30.0}}],
            },
        }
    )


def _card(type_id: str, actor: Optional[str], **params: Any) -> ScenarioDocument:
    spec = registry.get_action_spec(type_id)
    assert spec is not None
    values = registry.default_params(spec.fields)
    values.update(params)
    action: dict[str, Any] = {
        "id": "a",
        "type": type_id,
        "params": values,
        "trigger": {"type": "elapsed_time", "params": {"duration_seconds": 1.0}},
    }
    if actor is not None:
        action["actor"] = actor
    return _document(action=action)


def _errors(report: ValidationReport) -> list[str]:
    return [f"{issue.path}: {issue.message}" for issue in report.errors]


def _build(document: ScenarioDocument) -> object:
    return instantiate_action(
        compile_document(document).actions[0], BuildContext(scenario=None)
    )


@pytest.fixture
def unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile without the validator, which :func:`compile_document` runs
    first: what a refused card does when built is then the action's or the
    condition's own answer, not the validator's again."""
    monkeypatch.setattr(compiler, "validate_document", lambda _: ValidationReport())


# -- Spawn and Despawn: an entity or a prop ----------------------------------

_TARGETS = [
    # (actor, name, accepted)
    ("car", None, True),
    (None, "cone1", True),
    ("car", "cone1", False),
    (None, None, False),
    (None, "  ", False),  # a blank name is no name
    ("car", "  ", True),
]


@pytest.mark.parametrize("type_id", ["spawn", "despawn"])
@pytest.mark.parametrize(("actor", "name", "accepted"), _TARGETS)
def test_spawn_and_despawn_take_an_entity_or_a_prop(
    type_id: str,
    actor: Optional[str],
    name: Optional[str],
    accepted: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    params: dict[str, Any] = {"name": name}
    if type_id == "spawn":
        params["lanelet_id"] = _LANELET
    document = _card(type_id, actor, **params)
    report = validate_document(document)
    assert report.ok is accepted, _errors(report)
    if accepted:
        _build(document)
    else:
        assert any(
            "entity" in issue.message and "prop" in issue.message
            for issue in report.errors
        ), _errors(report)
        monkeypatch.setattr(compiler, "validate_document", lambda _: ValidationReport())
        with pytest.raises(ValueError, match="one of the two"):
            _build(document)


@pytest.mark.parametrize("type_id", ["spawn", "despawn"])
def test_spawn_and_despawn_refuse_the_ego(
    type_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ego is in the scene from the start and stays there: a card that
    may leave its actor out still checks the kind of the one it names
    (#1993), as the action would refuse it only at setup."""
    params: dict[str, Any] = {"lanelet_id": _LANELET} if type_id == "spawn" else {}
    document = _card(type_id, "ego", **params)
    report = validate_document(document)
    spec = registry.get_action_spec(type_id)
    assert spec is not None
    assert [(issue.path, issue.message) for issue in report.errors] == [
        (
            "actions[0].actor",
            f"{spec.title} cannot be performed by a ego; it is for "
            "vehicle or pedestrian or prop.",
        )
    ]
    monkeypatch.setattr(compiler, "validate_document", lambda _: ValidationReport())
    with pytest.raises(ValueError, match="ego"):
        _build(document)


@pytest.mark.parametrize(
    ("target", "ids", "accepted"),
    [
        ("ids", [], False),
        ("ids", None, False),
        ("ids", [1, 2], True),
        ("all", [], True),
    ],
)
def test_a_traffic_signal_card_on_ids_needs_some(
    target: str, ids: Optional[list[int]], accepted: bool
) -> None:
    """Target "Selected Lanelet2 IDs" with none listed would set no light and
    only say so in the run's log (#1993)."""
    spec = registry.get_action_spec("traffic_signal")
    assert spec is not None
    values = registry.default_params(spec.fields)
    values.update(target=target, lanelet2_traffic_light_ids=ids)
    if ids is None:
        del values["lanelet2_traffic_light_ids"]
    document = _document(
        action={
            "id": "a",
            "type": "traffic_signal",
            "params": values,
            "trigger": {"type": "elapsed_time", "params": {"duration_seconds": 1.0}},
        }
    )
    report = validate_document(document)
    assert report.ok is accepted, _errors(report)
    if accepted:
        _build(document)
    else:
        assert [issue.path for issue in report.errors] == [
            "actions[0].lanelet2_traffic_light_ids"
        ]
        assert "lanelet2_traffic_light_ids" in report.errors[0].message


@pytest.mark.parametrize("ids", [[0], [-5], [3, 0], [1, -1]])
def test_a_traffic_signal_card_s_ids_are_positive(ids: list[int]) -> None:
    """An id of 0 or below names no Lanelet2 regulatory element (#2805)."""
    spec = registry.get_action_spec("traffic_signal")
    assert spec is not None
    values = registry.default_params(spec.fields)
    values.update(target="ids", lanelet2_traffic_light_ids=ids)
    document = _document(
        action={
            "id": "a",
            "type": "traffic_signal",
            "params": values,
            "trigger": {"type": "elapsed_time", "params": {"duration_seconds": 1.0}},
        }
    )
    report = validate_document(document)
    assert [issue.path for issue in report.errors] == [
        "actions[0].lanelet2_traffic_light_ids"
    ], _errors(report)
    bad = next(i for i in ids if i <= 0)
    assert report.errors[0].message.endswith(f"must be at least 1, not {bad}.")


@pytest.mark.parametrize(
    ("signal", "message"),
    [
        (None, "is required."),
        (0, "must be at least 1."),
        (-3, "must be at least 1."),
        (7, None),
    ],
)
def test_a_traffic_signal_condition_names_a_positive_id(
    signal: Optional[int], message: Optional[str]
) -> None:
    """Its default used to be 0: a condition that validated, warned once at
    run time and never held (#2805)."""
    spec = registry.get_condition_spec("traffic_signal")
    assert spec is not None
    params = registry.default_params(spec.fields)
    assert params["lanelet2_regulatory_element_id"] is None
    params["lanelet2_regulatory_element_id"] = signal
    document = _document(trigger={"type": "traffic_signal", "params": params})
    errors = [
        issue
        for issue in validate_document(document).errors
        if issue.path.endswith(".lanelet2_regulatory_element_id")
    ]
    if message is None:
        assert errors == []
    else:
        assert len(errors) == 1
        assert errors[0].message.endswith(message)


@pytest.mark.parametrize(
    ("signal_groups", "state", "path"),
    [
        (
            [{"name": "ns", "lanelet2_regulatory_element_ids": [0, -1]}],
            {"group": "ns", "state": "green"},
            "map.signal_groups[0].lanelet2_regulatory_element_ids",
        ),
        (
            [{"name": "ns", "lanelet2_regulatory_element_ids": [4, -2]}],
            {"group": "ns", "state": "green"},
            "map.signal_groups[0].lanelet2_regulatory_element_ids",
        ),
        (
            [],
            {"lanelet2_regulatory_element_id": 0, "state": "green"},
            "map.traffic_signal_controllers[0].phases[0].states[0]"
            ".lanelet2_regulatory_element_id",
        ),
    ],
)
def test_a_signal_table_s_ids_are_positive(
    signal_groups: list[dict[str, Any]], state: dict[str, Any], path: str
) -> None:
    """A signal group's members and a phase state's element are Lanelet2
    regulatory element ids, positive as the cards' are (#2805)."""
    raw = _document().model_dump(mode="json")
    raw["map"]["signal_groups"] = signal_groups
    raw["map"]["traffic_signal_controllers"] = [
        {
            "name": "c",
            "phases": [{"name": "p", "duration_seconds": 5, "states": [state]}],
        }
    ]
    report = validate_document(ScenarioDocument.model_validate(raw))
    errors = [issue for issue in report.errors if issue.path == path]
    assert len(errors) == 1, _errors(report)
    assert "regulatory element ids are positive, not " in errors[0].message


@pytest.mark.parametrize(
    ("lanelet_id", "accepted"),
    [(0, False), (-1, False), (None, False), (_LANELET, True)],
)
def test_a_prop_spawn_card_needs_a_lanelet(
    lanelet_id: Optional[int], accepted: bool
) -> None:
    document = _card("spawn", None, name="cone1", lanelet_id=lanelet_id)
    report = validate_document(document)
    assert report.ok is accepted, _errors(report)
    if not accepted:
        assert [i.path for i in report.errors] == ["actions[0].lanelet_id"]


@pytest.mark.usefixtures("unchecked")
@pytest.mark.parametrize("lanelet_id", [0, -1, None])
def test_a_prop_spawn_card_on_no_lanelet_does_not_build(
    lanelet_id: Optional[int],
) -> None:
    with pytest.raises(ValueError, match="needs a lanelet"):
        _build(_card("spawn", None, name="cone1", lanelet_id=lanelet_id))


@pytest.mark.parametrize("type_id", ["spawn", "distance"])
def test_a_searched_lanelet_is_a_place(type_id: str) -> None:
    """The sweep fills a searched lanelet in: no default is a warning, as for
    every other searched lanelet, not a missing place."""
    choice = {"mode": "constraint_search", "constraints": [{"type": "is_junction"}]}
    search = {"lanelet_id": choice}
    if type_id == "spawn":
        document = _card("spawn", None, name="cone1", lanelet_id=0)
        document.actions[0].searches = {
            "lanelet_id": LaneletChoice.model_validate(choice)
        }
    else:
        document = _document(
            trigger={
                "type": "distance",
                "params": {"entity": "car", "lanelet_id": 0},
                "searches": search,
            }
        )
    report = validate_document(document)
    assert report.ok, _errors(report)
    assert any("No default lanelet" in i.message for i in report.warnings)


def test_a_prop_spawn_card_may_be_placed_by_a_route_pose_instead() -> None:
    document = _card("spawn", None, name="cone1", route_pose="lane offset=10")
    report = validate_document(document)
    assert "actions[0].lanelet_id" not in [i.path for i in report.errors]


def test_an_entity_spawn_card_may_leave_its_lanelet_empty() -> None:
    report = validate_document(_card("spawn", "car"))
    assert report.ok, _errors(report)


@pytest.mark.parametrize("lanelet_id", [0, -3])
def test_a_prop_on_no_lanelet_is_refused_at_construction(lanelet_id: int) -> None:
    with pytest.raises(ValueError, match="needs a lanelet"):
        SpawnAction(name="cone1", position=Lanelet2Pose(lanelet_id, 5.0))


def test_an_entity_on_no_lanelet_is_not_refused_at_construction() -> None:
    # Unlike a prop's, lanelet 0 is a place for an entity: where it was
    # declared to spawn (test_hidden_declared_spawn.py brings it in there).
    SpawnAction("npc1", position=Lanelet2Pose(0, 0.0))


# -- the other mismatches the generic check found -----------------------------


@pytest.mark.usefixtures("unchecked")
@pytest.mark.parametrize(
    ("type_id", "actor", "params", "path"),
    [
        (
            "construction_zone",
            None,
            {"lanelet_id": _LANELET, "start_s": 50.0, "end_s": 50.0},
            "actions[0].end_s",
        ),
        (
            "urban_construction_zone",
            None,
            {"lanelet_id": _LANELET, "start_s": 60.0, "end_s": 10.0},
            "actions[0].end_s",
        ),
        (
            "construction_zone",
            None,
            {"lanelet_id": _LANELET, "start_time": 5.0, "end_time": 5.0},
            "actions[0].end_time",
        ),
        (
            "stalled_object",
            "car",
            {"lanelet_id": _LANELET, "start_time": 3.0, "end_time": 1.0},
            "actions[0].end_time",
        ),
        (
            "stalled_object",
            "car",
            {"lanelet_id": _LANELET, "end_time": 2.0e9},
            "actions[0].end_time",
        ),
        ("traffic_parameters", None, {}, "actions[0]"),
        ("vehicle_parameters", "car", {}, "actions[0]"),
        (
            "traffic_parameters",
            None,
            {"speed_factor_std": 0.1, "lane_changes": True},
            "actions[0].speed_factor_std",
        ),
        (
            "traffic_source",
            None,
            {"constraints": "not a list"},
            "actions[0].constraints",
        ),
        (
            "traffic_sink",
            None,
            {"constraints": "[{type: no_such_constraint}]"},
            "actions[0].constraints",
        ),
    ],
)
def test_validator_refuses_what_the_action_refuses(
    type_id: str, actor: Optional[str], params: dict[str, Any], path: str
) -> None:
    document = _card(type_id, actor, **params)
    report = validate_document(document)
    assert path in [i.path for i in report.errors], _errors(report)
    with pytest.raises(ValueError):
        _build(document)


@pytest.mark.parametrize("type_id", ["traffic_source", "traffic_sink"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[{type: in_set, values: [0123, 0456]}]", (123, 456)),
        (
            "[{type: lanelet_length, rule: greater_than_or_equal, value: 1e1}]",
            10.0,
        ),
    ],
)
def test_traffic_constraints_are_read_as_the_document_is(
    type_id: str, text: str, expected: Any
) -> None:
    """#3344: a source's or sink's constraints text is read with YAML 1.2's
    numbers, by the validator and by the builder alike: 0123 is lanelet 123,
    not octal 83, and 1e1 is 10.0, not a string refused."""
    document = _card(type_id, None, constraints=text)
    assert not _errors(validate_document(document))
    action: Any = _build(document)
    (constraint,) = action._region._constraints
    got = constraint.values if hasattr(constraint, "values") else constraint.value
    assert got == expected


@pytest.mark.parametrize("type_id", ["traffic_source", "traffic_sink"])
@pytest.mark.parametrize(("word", "flag"), [("yes", True), ("off", False)])
@pytest.mark.parametrize("nested", [False, True])
def test_a_traffic_constraint_s_bool_field_takes_yes_and_off(
    type_id: str, word: str, flag: bool, nested: bool
) -> None:
    """#3344: the constraints text's bool fields take ``yes`` / ``no`` /
    ``on`` / ``off`` as the document's own bool fields do (#1946), in the
    validator and in the builder, inside a ``not`` too."""
    from autoware_carla_scenario.sweeper.constraints import (  # noqa: PLC0415
        NotConstraint,
    )

    leaf = f"{{type: has_adjacent, value: left, include_forks: {word}}}"
    text = f"[{{type: not, constraint: {leaf}}}]" if nested else f"[{leaf}]"
    document = _card(type_id, None, constraints=text)
    assert not _errors(validate_document(document))
    action: Any = _build(document)
    (constraint,) = action._region._constraints
    if nested:
        assert isinstance(constraint, NotConstraint)
        constraint = constraint.constraint
    assert constraint.include_forks is flag


@pytest.mark.parametrize("type_id", ["traffic_source", "traffic_sink"])
def test_a_repeated_key_in_traffic_constraints_is_refused(
    type_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3344: refused as the document refuses it, by the validator and by the
    builder, rather than keeping the key's last value."""
    import yaml  # noqa: PLC0415

    document = _card(
        type_id, None, constraints="[{type: has_adjacent, value: left, value: right}]"
    )
    report = validate_document(document)
    assert "duplicate key 'value'" in _errors(report)[0]
    monkeypatch.setattr(compiler, "validate_document", lambda _: ValidationReport())
    with pytest.raises(yaml.YAMLError, match="duplicate key 'value'"):
        _build(document)


@pytest.mark.parametrize(
    ("params", "warned"),
    [
        ({"start_s": 100.0, "end_s": 150.0}, True),
        ({"start_s": 100.0, "end_s": 200.0}, False),
        (
            {
                "start_s": 0.0,
                "end_s": 35.0,
                "taper_length_in": 20.0,
                "buffer_zone_length": None,
                "taper_length_out": 10.0,
            },
            True,
        ),
        (
            {
                "start_s": 0.0,
                "end_s": 35.0,
                "taper_length_in": 20.0,
                "buffer_zone_length": 0.0,
                "taper_length_out": 10.0,
            },
            False,
        ),
    ],
)
def test_validator_warns_of_a_zone_shorter_than_its_tapers_and_buffer(
    params: dict[str, Any], warned: bool
) -> None:
    """Such a zone is laid out with its tapers and buffer shortened to fit
    (#2263): built, and the editor says so."""
    document = _card("construction_zone", None, lanelet_id=_LANELET, **params)
    report = validate_document(document)
    assert report.ok, _errors(report)
    warnings = [i for i in report.warnings if i.path == "actions[0].end_s"]
    assert bool(warnings) == warned, warnings
    if warned:
        assert "taper_length_in" in warnings[0].message
        assert "shortened" in warnings[0].message
    _build(document)
    # The urban layout has no tapers or buffer: never warned.
    urban = _card("urban_construction_zone", None, lanelet_id=_LANELET, **params)
    assert not [
        i for i in validate_document(urban).warnings if i.path == "actions[0].end_s"
    ]


@pytest.mark.parametrize(
    ("type_id", "actor"),
    [
        ("construction_zone", None),
        ("urban_construction_zone", None),
        ("stalled_object", "car"),
    ],
)
def test_validator_refuses_an_action_on_lanelet_0(
    type_id: str, actor: Optional[str], loaded_map: MapManager
) -> None:
    """These build on lanelet 0 and fail only when the run looks it up."""
    report = validate_document(_card(type_id, actor, lanelet_id=0))
    assert "a.lanelet_id" in [i.path for i in report.errors], _errors(report)
    with pytest.raises(Exception, match="InvalId"):
        loaded_map.lanelet_map.laneletLayer[0]


@pytest.mark.parametrize(
    ("condition", "field"),
    [
        (
            {"type": "distance", "params": {"entity": "car", "lanelet_id": 0}},
            "lanelet_id",
        ),
        (
            {
                "type": "entity_distance",
                "params": {
                    "source": "car",
                    "target": "ped",
                    "measure": "entity",
                    "signed": True,
                },
            },
            "signed",
        ),
        (
            {
                "type": "temporary_stop",
                "params": {"entity": "car", "stop_lanelets": []},
            },
            "stop_lanelets",
        ),
        # Along the road is one-dimensional (#1097); a TTC there is between
        # centres.
        (
            {
                "type": "entity_distance",
                "params": {
                    "source": "car",
                    "target": "ped",
                    "measure": "lane",
                    "distance_type": "LATERAL",
                },
            },
            "distance_type",
        ),
        # Along the route there is only along it and across it.
        (
            {
                "type": "entity_distance",
                "params": {
                    "source": "car",
                    "target": "ped",
                    "measure": "route",
                },
            },
            "distance_type",
        ),
        # A bool spelled in text is read as the compiler reads it (#1462).
        (
            {
                "type": "entity_distance",
                "params": {
                    "source": "car",
                    "target": "ped",
                    "measure": "entity",
                    "signed": "yes",
                },
            },
            "signed",
        ),
    ],
)
@pytest.mark.usefixtures("unchecked")
def test_validator_refuses_what_the_condition_refuses(
    condition: dict[str, Any], field: str
) -> None:
    document = _document(trigger=condition)
    report = validate_document(document)
    paths = [i.path for i in report.errors]
    assert any(p.endswith(f".{field}") for p in paths), _errors(report)
    with pytest.raises((ValueError, RuntimeError)):
        compiled = compile_document(document.model_copy(deep=True))
        instantiate_condition(compiled.pass_conditions[0], BuildContext(scenario=None))


@pytest.mark.parametrize("measure", ["entity", "route"])
@pytest.mark.parametrize("distance_type", ["LONGITUDINAL", "LATERAL"])
@pytest.mark.usefixtures("unchecked")
def test_a_signed_component_in_the_entity_or_route_frame_is_accepted_and_builds(
    measure: str, distance_type: str
) -> None:
    # Which side of the subject the target is on, with no road needed: what a
    # road user crossing a junction is measured with.
    document = _document(
        trigger={
            "type": "entity_distance",
            "params": {
                "source": "car",
                "target": "ped",
                "measure": measure,
                "distance_type": distance_type,
                "edge_to_edge": True,
                "signed": True,
                "rule": "greater_than",
                "value": 0.0,
            },
        }
    )
    report = validate_document(document)
    assert not [i for i in report.errors if i.path.endswith(".signed")], _errors(report)
    compiled = compile_document(document.model_copy(deep=True))
    instantiate_condition(compiled.pass_conditions[0], BuildContext(scenario=None))


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.usefixtures("unchecked")
def test_an_entity_distance_between_boxes_along_the_road_is_accepted_and_builds(
    signed: bool,
) -> None:
    # What an ssv2 free-space RelativeDistanceCondition in the lane frame
    # imports as (#4661).
    document = _document(
        trigger={
            "type": "entity_distance",
            "params": {
                "source": "car",
                "target": "ped",
                "measure": "lane",
                "distance_type": "LONGITUDINAL",
                "edge_to_edge": True,
                "signed": signed,
                "rule": "less_than",
                "distance": 5.0,
            },
        }
    )
    assert validate_document(document).errors == ()
    compiled = compile_document(document.model_copy(deep=True))
    instantiate_condition(compiled.pass_conditions[0], BuildContext(scenario=None))


@pytest.mark.parametrize("edge_to_edge", [True, "1"])
@pytest.mark.usefixtures("unchecked")
def test_a_ttc_between_boxes_along_the_road_is_accepted_and_builds(
    edge_to_edge: object,
) -> None:
    # What an ssv2 free-space TimeToCollisionCondition in the lane frame
    # imports as (#4665); a bool spelled in text is read as the compiler
    # reads it (#1462).
    document = _document(
        trigger={
            "type": "ttc",
            "params": {
                "source": "car",
                "target": "ped",
                "measure": "lane",
                "edge_to_edge": edge_to_edge,
                "rule": "less_than",
                "seconds": 3.0,
            },
        }
    )
    assert validate_document(document).errors == ()
    compiled = compile_document(document.model_copy(deep=True))
    built = instantiate_condition(
        compiled.pass_conditions[0], BuildContext(scenario=None)
    )
    assert built.get_details()["edge_to_edge"] is True


# -- accepted implies builds, for every card ---------------------------------

#: A representative value for a field of each kind.
_SAMPLES: dict[str, Any] = {
    "lanelet": _LANELET,
    "lanelet_list": [_LANELET],
    "number": 1.0,
    "int": 1,
    "bool": True,
    "text": "x",
    "entity": "car",
    "int_list": [1],
}


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, str], Any]:
    """Values for fields a generic sample does not suit: files that have to
    exist on disk, which the run reads (relative to its working directory)
    and the validator does not."""
    folder = tmp_path_factory.mktemp("files")
    motion = _write_motion(folder / "m.npz", [{}])
    keyframes = folder / "keyframes.json"
    keyframes.write_text(
        json.dumps(
            {"keyframes": [{"time_s": 0.5, "joints": {"Head": [0.0, 0.0, 1.7]}}]}
        )
    )
    # The replay refuses a start past the recording's end and a gap below its
    # frame interval (#3764), which the validator cannot know: a second long,
    # in frames 0.5 ms apart, it takes the samples and the bounds.
    recording = write_t4_dataset(
        folder / "Run.t4",
        {"car": ("car", [(0, (0.0, 0.0, 0.0), 0.0)])},
        frames=2001,
        step_us=500,
    )
    return {
        ("play_motion", "motion_path"): str(motion),
        ("replay_traffic", "path"): str(recording),
        ("smart_pedestrian", "poses"): str(keyframes),
    }


def _sample(type_id: str, spec: FieldSpec, samples: dict[tuple[str, str], Any]) -> Any:
    if (type_id, spec.name) in samples:
        return samples[(type_id, spec.name)]
    if spec.kind == "record_list":
        record = registry.default_params(spec.item_fields)
        for item in spec.item_fields:
            if item.kind in _SAMPLES and record.get(item.name) in (None, "", []):
                record[item.name] = _SAMPLES[item.kind]
        return [record]
    return _SAMPLES.get(spec.kind)


def _variants(
    type_id: str, fields: tuple[FieldSpec, ...], samples: dict[tuple[str, str], Any]
) -> Iterator[tuple[str, dict[str, Any]]]:
    """The defaults; each field alone set on them; every field filled; and,
    on the filled card, each field sampled and each select option."""
    base = registry.default_params(fields)
    yield "defaults", dict(base)
    for spec in fields:
        value = _sample(type_id, spec, samples)
        if value is not None and base.get(spec.name) != value:
            yield f"only {spec.name}", {**base, spec.name: value}
    filled = dict(base)
    for spec in fields:
        value = _sample(type_id, spec, samples)
        if value is not None and (
            spec.required or filled.get(spec.name) in (None, "", [])
        ):
            filled[spec.name] = value
        elif spec.kind == "select" and spec.options and not filled.get(spec.name):
            filled[spec.name] = spec.options[0].value
    yield "filled", filled
    for spec in fields:
        if spec.kind == "select":
            for option in spec.options:
                yield f"{spec.name}={option.value}", {**filled, spec.name: option.value}
        else:
            value = _sample(type_id, spec, samples)
            if value is not None and base.get(spec.name) != value:
                yield f"{spec.name} sampled", {**filled, spec.name: value}


def _built_or_failure(build: Any) -> Optional[str]:
    try:
        build()
    except Exception as exc:  # noqa: BLE001 -- any refusal is the mismatch
        return f"{type(exc).__name__}: {exc}"
    return None


_ACTIONS = [spec.type_id for spec in registry.action_specs()]
_CONDITIONS = [spec.type_id for spec in registry.condition_specs()]


@pytest.mark.parametrize("card", _ACTIONS)
def test_every_accepted_action_card_builds(
    card: str, samples: dict[tuple[str, str], Any]
) -> None:
    spec = registry.get_action_spec(card)
    assert spec is not None
    actors: list[Optional[str]] = [None]
    if spec.scope != "environment":
        # Every kind, not only those the card is for: the validator is what
        # keeps the others out, so a kind it lets through has to build too
        # (#1993: a Spawn or Despawn card on the ego).
        actors = list(_ENTITIES.values())
        if spec.actor_optional:
            actors.append(None)
    failures = []
    logging.disable(logging.CRITICAL)
    try:
        for actor in actors:
            for label, params in _variants(card, spec.fields, samples):
                document = _card(card, actor, **params)
                if not validate_document(document).ok:
                    continue
                failure = _built_or_failure(lambda: _build(document))
                if failure is not None:
                    failures.append(f"actor={actor} {label}: {failure}")
    finally:
        logging.disable(logging.NOTSET)
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("card", _CONDITIONS)
def test_every_accepted_condition_card_builds(
    card: str, samples: dict[tuple[str, str], Any]
) -> None:
    spec = registry.get_condition_spec(card)
    assert spec is not None
    child = {"type": "elapsed_time", "params": {"duration_seconds": 1.0}}
    failures = []
    logging.disable(logging.CRITICAL)
    try:
        for label, params in _variants(card, spec.fields, samples):
            node: dict[str, Any] = {"type": card, "params": params}
            if spec.min_children:
                node["children"] = [dict(child) for _ in range(spec.min_children)]
            document = _document(trigger=node)
            if not validate_document(document).ok:
                continue
            compiled = compile_document(document).pass_conditions[0]
            failure = _built_or_failure(
                lambda: instantiate_condition(compiled, BuildContext(scenario=None))
            )
            if failure is not None:
                failures.append(f"{label}: {failure}")
    finally:
        logging.disable(logging.NOTSET)
    assert not failures, "\n".join(failures)


# -- a field's bounds are the runtime's (#1111) -------------------------------


def _bounded(fields: tuple[FieldSpec, ...]) -> Iterator[FieldSpec]:
    for spec in fields:
        if spec.kind == "record_list":
            yield from _bounded(spec.item_fields)
        elif (spec.minimum, spec.exclusive_minimum, spec.maximum) != (None,) * 3:
            yield spec


def _outside(spec: FieldSpec) -> list[float]:
    """Values just outside *spec*'s bounds."""
    values: list[float] = []
    if spec.exclusive_minimum is not None:
        values += [spec.exclusive_minimum, spec.exclusive_minimum - 1.0]
    if spec.minimum is not None:
        values.append(spec.minimum - 1.0)
    if spec.maximum is not None:
        values.append(spec.maximum + 1.0)
    return values


def _inside(spec: FieldSpec, value: Any) -> bool:
    if isinstance(value, list):
        # An int_list's bounds hold each item (#2805).
        return all(_inside(spec, item) for item in value)
    return (
        (spec.exclusive_minimum is None or value > spec.exclusive_minimum)
        and (spec.minimum is None or value >= spec.minimum)
        and (spec.maximum is None or value <= spec.maximum)
    )


_ALL_SPECS: list[Any] = [*registry.action_specs(), *registry.condition_specs()]


@pytest.mark.parametrize("card", _ALL_SPECS, ids=lambda s: s.type_id)
def test_a_bounded_fields_default_is_within_its_bounds(card: Any) -> None:
    for spec in _bounded(card.fields):
        assert spec.kind in ("number", "int", "int_list"), spec.name
        if spec.default is not None:
            assert _inside(spec, spec.default), (card.type_id, spec.name)


def _field_value(fields: tuple[FieldSpec, ...], name: str, value: float) -> Any:
    """*value* as field *name* holds it: an int_list's bounds are its items'."""
    for spec in fields:
        if spec.name == name and spec.kind == "int_list":
            return [int(value)]
    return value


def _issue_paths(card: Any, name: str, value: float) -> list[str]:
    type_id, fields = card.type_id, card.fields
    params = registry.default_params(fields)
    for spec in fields:
        if spec.kind == "record_list" and any(i.name == name for i in spec.item_fields):
            params[spec.name] = [
                {**registry.default_params(spec.item_fields), name: value}
            ]
    if name in params:
        params[name] = _field_value(fields, name, value)
    if type_id == "turn" and name in ("speed_ms", "radius_m", "distance_after_m"):
        # Only a U-turn reads (and bounds) these: a left turn ignores them.
        params["direction"] = "u_turn"
    # By the card, not its type id: an action and a condition may share one
    # (``traffic_signal``).
    if isinstance(card, registry.ActionSpec):
        action_spec = card
        actor = None
        if action_spec.scope != "environment":
            actor = _ENTITIES[action_spec.actor_kinds[0]]
        document = _card(type_id, actor, **params)
    else:
        node: dict[str, Any] = {"type": type_id, "params": params}
        condition_spec = registry.get_condition_spec(type_id)
        assert condition_spec is not None
        if condition_spec.min_children:
            node["children"] = [
                {"type": "elapsed_time", "params": {"duration_seconds": 1.0}}
            ] * condition_spec.min_children
        document = _document(trigger=node)
    return [i.path for i in validate_document(document).errors]


@pytest.mark.parametrize(
    ("card", "name", "value"),
    [
        (card, spec.name, value)
        for card in _ALL_SPECS
        for spec in _bounded(card.fields)
        for value in _outside(spec)
    ],
    ids=lambda v: getattr(v, "type_id", str(v)),
)
def test_the_validator_refuses_a_value_outside_a_fields_bounds(
    card: Any, name: str, value: float
) -> None:
    paths = _issue_paths(card, name, value)
    assert any(p.endswith(f".{name}") for p in paths), paths


def test_the_bound_messages_say_what_the_runtime_says() -> None:
    document = _document(
        trigger={
            "type": "standstill",
            "params": {"entity": "car", "duration": 0.0, "speed_threshold": -1.0},
        }
    )
    messages = {i.path.rsplit(".", 1)[-1]: i.message for i in document_errors(document)}
    assert messages["duration"] == "Duration must be positive."
    assert messages["speed_threshold"].endswith("must not be negative.")
    document = _document(
        trigger={"type": "off_road_fraction", "params": {"fraction": 1.5}}
    )
    messages = {i.path.rsplit(".", 1)[-1]: i.message for i in document_errors(document)}
    assert messages["fraction"] == "Fraction must be in (0, 1]."
    # A whole number's bounds in full: MAX_SEED, not 2.14748e+09 (#1576).
    document = _card("traffic_source", None, seed=2**31)
    messages = {i.path.rsplit(".", 1)[-1]: i.message for i in document_errors(document)}
    assert messages["seed"] == "Seed must be in [0, 2147483647]."


@pytest.mark.parametrize("type_id", ["jaywalk", "stop_crossing"])
def test_a_random_adversity_s_seed_reaches_its_action(type_id: str) -> None:
    # The two adversities that draw at random take the Seed field (#2465):
    # the card's seed seeds the trigger, as the constructor's does.
    from autoware_carla_scenario.adversity import AdversityLocation  # noqa: PLC0415
    from autoware_carla_scenario.conditions.adversity_feasible import (  # noqa: PLC0415
        AdversityFeasibleCondition,
    )

    spec = registry.get_action_spec(type_id)
    assert spec is not None
    assert "seed" in {f.name for f in spec.fields}
    action: Any = _build(_card(type_id, "ped", location="any", seed=7))
    feasible = action._feasible
    expected = AdversityFeasibleCondition(
        action._entity_name,
        action.kind,
        AdversityLocation.ANY,
        label=feasible.label,
        seed=7,
    )
    assert feasible._seed == expected._seed
    other: Any = _build(_card(type_id, "ped", location="any", seed=8))
    assert other._feasible._seed != feasible._seed


def document_errors(document: ScenarioDocument) -> list[Any]:
    return list(validate_document(document).errors)


@pytest.mark.usefixtures("unchecked")
@pytest.mark.parametrize(
    ("condition", "field"),
    [
        (
            {"type": "elapsed_time", "params": {"duration_seconds": 0.0}},
            "duration_seconds",
        ),
        (
            {"type": "elapsed_time", "params": {"duration_seconds": -2.0}},
            "duration_seconds",
        ),
        (
            {"type": "standstill", "params": {"entity": "car", "duration": 0.0}},
            "duration",
        ),
        (
            {"type": "standstill", "params": {"entity": "car", "duration": -1.0}},
            "duration",
        ),
        (
            {
                "type": "standstill",
                "params": {"entity": "car", "speed_threshold": -0.1},
            },
            "speed_threshold",
        ),
        (
            {
                "type": "persistent",
                "params": {"duration": 0.0},
                "children": [
                    {"type": "elapsed_time", "params": {"duration_seconds": 1.0}}
                ],
            },
            "duration",
        ),
        (
            {
                "type": "persistent",
                "params": {"duration": -1.0},
                "children": [
                    {"type": "elapsed_time", "params": {"duration_seconds": 1.0}}
                ],
            },
            "duration",
        ),
        (
            {
                "type": "temporary_stop",
                "params": {
                    "entity": "car",
                    "stop_lanelets": [_LANELET],
                    "stop_duration": 0.0,
                },
            },
            "stop_duration",
        ),
        (
            {
                "type": "temporary_stop",
                "params": {
                    "entity": "car",
                    "stop_lanelets": [_LANELET],
                    "stop_duration": -1.0,
                },
            },
            "stop_duration",
        ),
        (
            {
                "type": "temporary_stop",
                "params": {
                    "entity": "car",
                    "stop_lanelets": [_LANELET],
                    "s_margin": 0.0,
                },
            },
            "s_margin",
        ),
        (
            {
                "type": "temporary_stop_at_stop_lines",
                "params": {
                    "entity": "car",
                    "from_lanelet": _OWN_STOP_LINE_LANELET,
                    "depth": -1,
                },
            },
            "depth",
        ),
        ({"type": "timeout", "params": {"timeout_seconds": 0.0}}, "timeout_seconds"),
        (
            {"type": "lane_ends", "params": {"entity": "car", "distance": 0.0}},
            "distance",
        ),
        ({"type": "off_road_fraction", "params": {"fraction": 0.0}}, "fraction"),
        ({"type": "off_road_fraction", "params": {"fraction": 1.5}}, "fraction"),
        (
            {"type": "place_clear", "params": {"lanelet_id": _LANELET, "width": 0.0}},
            "width",
        ),
        (
            {"type": "place_clear", "params": {"lanelet_id": _LANELET, "margin": -1.0}},
            "margin",
        ),
        ({"type": "entity_count", "params": {"count": -1}}, "count"),
        # A negative impulse threshold is refused at construction (#1501).
        ({"type": "collision", "params": {"min_impulse": -1.0}}, "min_impulse"),
        (
            {"type": "collision", "params": {"min_relative_speed_kmh": -1.0}},
            "min_relative_speed_kmh",
        ),
        (
            {"type": "entity_count", "params": {"min_distance_m": -1.0}},
            "min_distance_m",
        ),
        (
            {
                "type": "entity_count",
                "params": {"min_distance_m": 30.0, "max_distance_m": 10.0},
            },
            "min_distance_m",
        ),
        (
            {
                "type": "entity_count",
                "params": {"min_ahead_m": 5.0, "max_ahead_m": -5.0},
            },
            "min_ahead_m",
        ),
    ],
)
def test_validator_refuses_a_bound_the_condition_refuses(
    condition: dict[str, Any], field: str
) -> None:
    spec = registry.get_condition_spec(condition["type"])
    assert spec is not None
    condition = {
        **condition,
        "params": {**registry.default_params(spec.fields), **condition["params"]},
    }
    document = _document(trigger=condition)
    report = validate_document(document)
    paths = [i.path for i in report.errors]
    assert any(p.endswith(f".{field}") for p in paths), _errors(report)
    with pytest.raises(ValueError):
        compiled = compile_document(document.model_copy(deep=True))
        instantiate_condition(compiled.pass_conditions[0], BuildContext(scenario=None))


@pytest.mark.usefixtures("unchecked")
@pytest.mark.parametrize(
    ("type_id", "actor", "params", "field"),
    [
        ("communication_loss", "ego", {"duration": 0.0}, "duration"),
        ("walk_straight", "ped", {"speed_ms": -1.0}, "speed_ms"),
        ("walk_straight", "ped", {"turn_back_within_m": -1.0}, "turn_back_within_m"),
        ("walk_straight", "ped", {"turn_back_ttc_s": -1.0}, "turn_back_ttc_s"),
        ("smart_pedestrian", "ped", {"speed_ms": 0.0}, "speed_ms"),
        ("smart_pedestrian", "ped", {"duration_s": 0.0}, "duration_s"),
        ("smart_pedestrian", "ped", {"prompts": [{"time_s": -1.0}]}, "time_s"),
        ("set_speed", "car", {"target_speed_kmh": -1.0}, "target_speed_kmh"),
        ("set_speed", "car", {"rate_kmh_s": 0.0}, "rate_kmh_s"),
        # #2077: a turn searched for over no distance is refused as it builds.
        ("turn", "car", {"search_distance": 0.0}, "search_distance"),
        ("lane_change", "car", {"start_after_m": -1.0}, "start_after_m"),
        ("spawn", "car", {"length": -1.0}, "length"),
        (
            "stalled_object",
            "car",
            {"lanelet_id": _LANELET, "start_time": -1.0},
            "start_time",
        ),
        # No end time is "never" (FOREVER_S), which it must start before (#4067).
        (
            "stalled_object",
            "car",
            {"lanelet_id": _LANELET, "start_time": 1e9},
            "start_time",
        ),
        (
            "stalled_object",
            "car",
            {"lanelet_id": _LANELET, "start_time": 2e9, "end_time": None},
            "start_time",
        ),
        (
            "construction_zone",
            None,
            {"lanelet_id": _LANELET, "start_time": -1.0},
            "start_time",
        ),
        (
            "urban_construction_zone",
            None,
            {"lanelet_id": _LANELET, "start_time": -1.0},
            "start_time",
        ),
        # ConstructionSettings' bounds (#1479): a negative length or count.
        *[
            ("construction_zone", None, {"lanelet_id": _LANELET, name: -1.0}, name)
            for name in (
                "taper_length_in",
                "taper_length_out",
                "warning_zone_length",
                "buffer_zone_length",
                "termination_zone_length",
            )
        ],
        *[
            ("urban_construction_zone", None, {"lanelet_id": _LANELET, name: v}, name)
            for name, v in (
                ("warning_zone_length", -1.0),
                ("merge_distance", -1.0),
                ("merge_signs", -1),
            )
        ],
        ("traffic_source", None, {"vehicles_per_minute": -1.0}, "vehicles_per_minute"),
        ("traffic_source", None, {"initial_vehicles": -1}, "initial_vehicles"),
        # The seeds' bounds (#1495): a negative seed is refused at construction.
        ("adversarial_traffic", None, {"seed": -1}, "seed"),
        ("smart_pedestrian", "ped", {"seed": -1}, "seed"),
        # ... and so is one above MAX_SEED (#1576), which CARLA and SUMO
        # would refuse once the run had started.
        ("adversarial_traffic", None, {"seed": 2**31}, "seed"),
        ("smart_pedestrian", "ped", {"seed": 2**31}, "seed"),
        ("traffic_source", None, {"seed": 2**31}, "seed"),
        ("traffic_source", None, {"seed": -1}, "seed"),
        # The random adversities' seeds (#2465).
        ("jaywalk", "ped", {"location": "any", "seed": -1}, "seed"),
        ("jaywalk", "ped", {"location": "any", "seed": 2**31}, "seed"),
        ("stop_crossing", "ped", {"location": "any", "seed": -1}, "seed"),
        ("stop_crossing", "ped", {"location": "any", "seed": 2**31}, "seed"),
        (
            "routing",
            "car",
            {"goal_lanelet_id": _LANELET, "walking_speed": 0.0},
            "walking_speed",
        ),
        (
            "routing",
            "car",
            {"goal_lanelet_id": _LANELET, "initial_distance_offset": -1.0},
            "initial_distance_offset",
        ),
        ("traffic_parameters", None, {"speed_factor_mean": 0.0}, "speed_factor_mean"),
        ("traffic_parameters", None, {"ignore_lights_mean": 1.5}, "ignore_lights_mean"),
        (
            "traffic_parameters",
            None,
            {"speed_factor_mean": 1.0, "speed_factor_std": -0.1},
            "speed_factor_std",
        ),
        (
            "traffic_parameters",
            None,
            {"pedestrian_min_gap_m_mean": -1.0},
            "pedestrian_min_gap_m_mean",
        ),
        (
            "traffic_parameters",
            None,
            {"bicycle_max_speed_mps_mean": 0.1},
            "bicycle_max_speed_mps_mean",
        ),
        ("vehicle_parameters", "car", {"decel_mean": 0.0}, "decel_mean"),
        (
            "adversarial_traffic",
            None,
            {"adversities": [{"kind": "brake_check", "probability": 1.5}]},
            "probability",
        ),
        # NadeSettings' bounds (#1458): a q above 1 is sampled every draw.
        *[
            ("adversarial_traffic", None, {name: value}, name)
            for name, value in (
                ("max_is_probability", 3.0),
                ("max_is_probability", -0.1),
                ("fixed_is_probability", 1.5),
                ("fixed_is_probability", -0.5),
                ("cooldown", -2.0),
                ("control_radius", -5.0),
                ("magnitude", -1.0),
                ("max_controlled", -1),
            )
        ],
    ],
)
def test_validator_refuses_a_bound_the_action_refuses(
    type_id: str,
    actor: Optional[str],
    params: dict[str, Any],
    field: str,
    samples: dict[tuple[str, str], Any],
) -> None:
    spec = registry.get_action_spec(type_id)
    assert spec is not None
    for key, value in samples.items():
        if key[0] == type_id:
            params = {key[1]: value, **params}
    for record in spec.fields:
        if record.kind == "record_list" and record.name in params:
            defaults = registry.default_params(record.item_fields)
            params[record.name] = [{**defaults, **row} for row in params[record.name]]
    document = _card(type_id, actor, **params)
    report = validate_document(document)
    paths = [i.path for i in report.errors]
    assert any(p.endswith(f".{field}") for p in paths), _errors(report)
    with pytest.raises(ValueError):
        _build(document)


# -- a Position condition's stretch (#4067) ----------------------------------

#: Each Position condition, with the fields that place it on the fixture map.
_POSITIONS = [
    ("entity_lane_position", {"entity": "car", "lanelet_id": _LANELET}),
    ("entity_road_position", {"entity": "car", "road_id": "1", "lane_id": -1}),
]


def _position(type_id: str, place: dict[str, Any], **bounds: Any) -> dict[str, Any]:
    spec = registry.get_condition_spec(type_id)
    assert spec is not None
    params = {**registry.default_params(spec.fields), **place, **bounds}
    return {"type": type_id, "params": params}


def _stretch_errors(report: ValidationReport) -> list[tuple[str, str]]:
    return [
        (i.path, i.message) for i in report.errors if i.path.endswith(("_min", "_max"))
    ]


@pytest.mark.parametrize(("type_id", "place"), _POSITIONS)
@pytest.mark.parametrize(
    ("bounds", "field", "message"),
    [
        ({"s_min": 20.0, "s_max": 10.0}, "s_min", "s_min (20) is above s_max (10)"),
        ({"t_min": 1.0, "t_max": -1.0}, "t_min", "t_min (1) is above t_max (-1)"),
        ({"s_min": "20", "s_max": 10}, "s_min", "s_min (20) is above s_max (10)"),
    ],
)
def test_validator_refuses_an_inverted_position_stretch(
    type_id: str,
    place: dict[str, Any],
    bounds: dict[str, Any],
    field: str,
    message: str,
) -> None:
    """``s >= s_min AND s <= s_max`` never holds with s_min above s_max: the
    card would never fire, and the run would time out."""
    report = validate_document(_document(trigger=_position(type_id, place, **bounds)))
    ((path, text),) = _stretch_errors(report)
    assert path == f"assertions.pass[0].{field}"
    assert text.startswith(f"{message}:"), text


@pytest.mark.parametrize(("type_id", "place"), _POSITIONS)
@pytest.mark.parametrize(
    "bounds",
    [
        # Equal bounds hold at that one s (>= and <=).
        {"s_min": 10.0, "s_max": 10.0, "t_min": -0.5, "t_max": -0.5},
        {"s_min": 0.0, "s_max": 30.0, "t_min": -1.0, "t_max": 1.0},
        # One side alone is a one-sided rule, with nothing to compare.
        {"s_min": 20.0},
        {"t_max": -5.0},
        {},
    ],
)
def test_validator_accepts_a_position_stretch_that_can_hold(
    type_id: str, place: dict[str, Any], bounds: dict[str, Any]
) -> None:
    report = validate_document(_document(trigger=_position(type_id, place, **bounds)))
    assert not _stretch_errors(report), _errors(report)


def _parameterised_position(
    sweep: Optional[dict[str, Any]], **bounds: Any
) -> ScenarioDocument:
    raw = _document(trigger=_position(*_POSITIONS[0], **bounds)).to_yaml_dict()
    raw["parameters"] = [{"name": "low", "default": 5.0, "min": 0.0, "max": 50.0}]
    if sweep is not None:
        raw["sweep"] = sweep
    return ScenarioDocument.model_validate(raw)


def test_a_parameterised_position_stretch_is_checked_case_by_case() -> None:
    """A ``${...}`` bound is judged at the defaults and at each grid point,
    as every concrete check is, and never crashes the check as written."""
    accepted = _parameterised_position(None, s_min="${low}", s_max=10.0)
    assert not _stretch_errors(validate_document(accepted))
    equal = _parameterised_position(None, s_min="${low}", s_max="${low}")
    assert not _stretch_errors(validate_document(equal))
    at_default = _parameterised_position(None, s_min="${low * 4}", s_max=10.0)
    assert _stretch_errors(validate_document(at_default)) == [
        (
            "assertions.pass[0].s_min",
            "s_min (20) is above s_max (10): the position can never be inside "
            "the stretch.",
        )
    ]
    swept = _parameterised_position(
        {"constraints": {"low": [{"type": "values", "values": [5.0, 20.0]}]}},
        s_min="${low}",
        s_max=10.0,
    )
    ((path, text),) = _stretch_errors(validate_document(swept))
    assert path == "assertions.pass[0].s_min"
    assert "low=20" in text and "s_min (20) is above s_max (10)" in text, text


def test_every_traffic_mean_field_has_the_runtimes_bounds() -> None:
    bounds = _traffic_mean_bounds()
    for type_id in ("traffic_parameters", "vehicle_parameters"):
        spec = registry.get_action_spec(type_id)
        assert spec is not None
        means = {f.name for f in spec.fields if f.name.endswith("_mean")}
        assert means <= set(bounds), means - set(bounds)


def _on_the_bounds(spec: FieldSpec) -> list[float]:
    """Values on or just inside *spec*'s bounds, which the runtime takes."""
    values: list[float] = []
    if spec.exclusive_minimum is not None:
        values.append(spec.exclusive_minimum + 1e-3)
    if spec.minimum is not None:
        values.append(spec.minimum)
    if spec.maximum is not None:
        values.append(spec.maximum)
    return values


#: What a card needs beyond its defaults to build, so a value on a bound is
#: built and not only validated.
_BOUNDS_BASE: dict[str, dict[str, Any]] = {
    # Its points found where the paths cross: none to place on a map.
    "arrive_together": {"meet": "paths_cross"},
    "construction_zone": {"start_s": 0.0, "end_s": 50.0},
    "urban_construction_zone": {"start_s": 0.0, "end_s": 50.0},
    "traffic_source": {"constraints": "[{type: is_junction}]"},
    "routing": {"goal_lanelet_id": _LANELET},
    "spawn": {"name": None},
    # A lanelet with a stop line of its own, so a depth of 0 (the lanelet
    # alone) finds one: the sample lanelet's are a step or more on.
    "temporary_stop_at_stop_lines": {"from_lanelet": _OWN_STOP_LINE_LANELET},
}

#: What one field needs beyond its card's base to be valid at all: a speed
#: profile is followed in Follow mode only, a start speed is where an
#: acceleration ramps from, a steady state holds a final speed, a
#: partner's speed goes with its partner, and an arrival time's acceleration
#: with its top speed.
_FIELD_BASE: dict[tuple[str, str], dict[str, Any]] = {
    ("arrive_together", "steady_state_time_s"): {"final_speed_ms": 5.0},
    ("arrive_together", "steady_state_distance_m"): {"final_speed_ms": 5.0},
    ("routing", "acceleration_mps2"): {"mode": "follow"},
    ("routing", "initial_speed_ms"): {"mode": "follow", "acceleration_mps2": 1.0},
    ("route_arrival_time", "partner_speed_ms"): {"partner": "ped"},
    ("route_arrival_time", "acceleration_mps2"): {"max_speed_ms": 11.0},
    ("route_arrival_time", "max_speed_ms"): {"acceleration_mps2": 1.0},
}


def _with_value(
    type_id: str,
    fields: tuple[FieldSpec, ...],
    name: str,
    value: float,
    samples: dict[tuple[str, str], Any],
) -> dict[str, Any]:
    """The card's defaults, its blank required fields sampled, with *name* (a
    field or a record's) set."""
    params = registry.default_params(fields)
    for spec in fields:
        blank = params.get(spec.name) in (None, "", [], ())
        if spec.kind == "lanelet" and not params.get(spec.name):
            blank = True
        if spec.required and blank:
            params[spec.name] = _sample(type_id, spec, samples)
    params.update(_BOUNDS_BASE.get(type_id, {}))
    params.update(_FIELD_BASE.get((type_id, name), {}))
    if name.endswith("_std"):
        # A std is given with its mean: the least mean the runtime takes.
        mean = name[: -len("_std")] + "_mean"
        params[mean] = _traffic_mean_bounds()[mean][0]
    for spec in fields:
        if spec.kind == "record_list" and any(i.name == name for i in spec.item_fields):
            rows = params.get(spec.name) or [registry.default_params(spec.item_fields)]
            params[spec.name] = [{**row, name: value} for row in rows]
    if name in params:
        params[name] = _field_value(fields, name, value)
    return params


@pytest.mark.parametrize(
    ("card", "name", "value"),
    [
        (card, spec.name, value)
        for card in _ALL_SPECS
        for spec in _bounded(card.fields)
        for value in _on_the_bounds(spec)
    ],
    ids=lambda v: getattr(v, "type_id", str(v)),
)
def test_a_value_on_a_fields_bounds_is_accepted_and_builds(
    card: Any, name: str, value: float, samples: dict[tuple[str, str], Any]
) -> None:
    """The validator is no stricter than the runtime: a value on a bound (or
    just inside an exclusive one) is no error, and the card builds."""
    params = _with_value(card.type_id, card.fields, name, value, samples)
    logging.disable(logging.CRITICAL)
    try:
        report, build = _validated(card, params)
        assert not [i for i in report.errors if i.path.endswith(f".{name}")], _errors(
            report
        )
        if report.ok:
            assert _built_or_failure(build) is None
    finally:
        logging.disable(logging.NOTSET)


def _validated(card: Any, params: dict[str, Any]) -> tuple[ValidationReport, Any]:
    """The report on *card* carrying *params*, and how to build it."""
    # By the card, not its type id: an action and a condition may share one
    # (``traffic_signal``).
    if isinstance(card, registry.ActionSpec):
        action_spec = card
        actor = None
        if action_spec.scope != "environment":
            actor = _ENTITIES[action_spec.actor_kinds[0]]
        document = _card(card.type_id, actor, **params)
        return validate_document(document), lambda: _build(document)
    node: dict[str, Any] = {"type": card.type_id, "params": params}
    if card.min_children:
        node["children"] = [
            {"type": "elapsed_time", "params": {"duration_seconds": 1.0}}
        ] * card.min_children
    document = _document(trigger=node)

    def build() -> object:
        compiled = compile_document(document).pass_conditions[0]
        return instantiate_condition(compiled, BuildContext(scenario=None))

    return validate_document(document), build


# -- a field with no bound takes what the runtime takes (#1381) ---------------

#: Values outside the usual domain of a field: below 0, just below 0, above a
#: percentage, and far too large.  A field with no bound must build with each
#: one the validator lets through, or it is missing the runtime's bound.
_OUT_OF_DOMAIN: tuple[float, ...] = (-1.0, -0.001, 101.0, 1e12)


def _unbounded(fields: tuple[FieldSpec, ...]) -> Iterator[FieldSpec]:
    for spec in fields:
        if spec.kind == "record_list":
            yield from _unbounded(spec.item_fields)
        elif (
            spec.kind in ("number", "int")
            and (
                spec.minimum,
                spec.exclusive_minimum,
                spec.maximum,
            )
            == (None,) * 3
        ):
            yield spec


def _probes(spec: FieldSpec) -> list[float]:
    """The out-of-domain values for *spec*: whole ones for a whole number."""
    if spec.kind == "int":
        return [float(int(v)) for v in _OUT_OF_DOMAIN if v == int(v)]
    return list(_OUT_OF_DOMAIN)


def _typed(spec: FieldSpec, value: float) -> Any:
    return int(value) if spec.kind == "int" else value


@pytest.mark.parametrize("card", _ALL_SPECS, ids=lambda s: s.type_id)
def test_an_accepted_value_of_an_unbounded_field_builds(
    card: Any, samples: dict[tuple[str, str], Any]
) -> None:
    """A field with no bound is one the runtime takes any finite value for:
    a value well outside its usual domain that the validator accepts builds."""
    failures = []
    logging.disable(logging.CRITICAL)
    try:
        for spec in _unbounded(card.fields):
            for value in _probes(spec):
                typed = _typed(spec, value)
                params = _with_value(
                    card.type_id, card.fields, spec.name, typed, samples
                )
                report, build = _validated(card, params)
                if not report.ok:
                    continue
                failure = _built_or_failure(build)
                if failure is not None:
                    failures.append(f"{spec.name}={typed!r}: {failure}")
    finally:
        logging.disable(logging.NOTSET)
    assert not failures, "\n".join(failures)


def _binding_values(spec: FieldSpec) -> list[float]:
    if (spec.minimum, spec.exclusive_minimum, spec.maximum) == (None,) * 3:
        return _probes(spec)
    return [*_on_the_bounds(spec), *_outside(spec)]


@pytest.mark.parametrize(
    ("binding", "name", "value"),
    [
        (binding, spec.name, _typed(spec, value))
        for binding in registry.binding_specs()
        for spec in binding.fields
        if spec.kind in ("number", "int")
        for value in _binding_values(spec)
    ],
    ids=lambda v: getattr(v, "type_id", str(v)),
)
def test_an_accepted_binding_parses(binding: Any, name: str, value: Any) -> None:
    """A binding the validator accepts is one the sweeper can parse, and a
    value outside a binding field's bounds is refused."""
    ref = BindingRef(
        type=binding.type_id,
        params={**registry.default_params(binding.fields), name: value},
    )
    out = _Collector()
    _check_binding(out, "binding", ref, binding.produces, "x")
    errors = [i for i in out.issues if i.severity == "error"]
    spec = next(s for s in binding.fields if s.name == name)
    if not _inside(spec, value):
        assert errors, (name, value)
    if not errors:
        assert (
            _built_or_failure(lambda: parse_binding("x", ref.to_sweep_dict())) is None
        )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (name, value)
        for name, (low, high) in sorted(_traffic_mean_bounds().items())
        for value in ([low] if high == float("inf") else [low, high])
    ],
)
def test_a_traffic_mean_on_its_bounds_is_accepted_and_builds(
    name: str, value: float
) -> None:
    document = _card("traffic_parameters", None, **{name: value})
    report = validate_document(document)
    assert report.ok, _errors(report)
    _build(document)


def test_a_whole_number_too_large_for_a_float_does_not_break_the_validator() -> None:
    document = _document(
        trigger={"type": "entity_count", "params": {"count": "9" * 400}}
    )
    validate_document(document)


@pytest.mark.parametrize("type_id", ["traffic_source", "traffic_sink"])
@pytest.mark.parametrize(
    ("text", "shown"), [("- is_junction", "'is_junction'"), ("- 5", "5")]
)
def test_a_constraint_item_that_is_no_mapping_is_shown_as_no_constraint(
    type_id: str, text: str, shown: str
) -> None:
    """#2191: the validator shows the parser's own message, not dict()'s."""
    messages = [
        i.message
        for i in document_errors(_card(type_id, None, constraints=text))
        if i.path.endswith(".constraints")
    ]
    assert messages == [
        "The constraints do not parse: constraints[0]: A constraint must be a "
        f"mapping with a 'type' (- type: ...), got {shown}"
    ]


# -- #2630: what the validator accepts, the sweep and the builders take -------


@pytest.mark.parametrize(
    ("value", "accepted"),
    [
        ("12", True),
        (12, True),
        ("any", True),
        ("${map.some_lanelet_id}", True),
        (" 12 ", False),
        ("ANY", False),
        ("-3", False),
        ("12.5", False),
    ],
)
def test_an_equals_constraint_takes_what_the_sweeper_takes(
    value: Any, accepted: bool
) -> None:
    """An ``equals`` value is judged by the sweeper's EqualsConstraint, which
    refuses a padded, negative or fractional id and any word but ``any``."""
    node = ConstraintNode(type="equals", params={"value": value})
    out = _Collector()
    _check_constraint(out, "c", node)
    errors = [(i.path, i.message) for i in out.issues if i.severity == "error"]
    if accepted:
        assert errors == []
        parse_constraint(node.to_sweep_dict())
    else:
        assert errors == [
            (
                "c.value",
                "Lanelet ID must be a lanelet ID or 'any': a lanelet id is a whole "
                f"number or a string of digits, got {value!r}.",
            )
        ]
        with pytest.raises(ValueError, match="equals.value"):
            parse_constraint(node.to_sweep_dict())


@pytest.mark.parametrize(
    ("condition", "field"),
    [
        ({"type": "entity_count", "params": {"names": ["car", "ego"]}}, "names"),
        ({"type": "entity_count", "params": {"names": True}}, "names"),
        ({"type": "adversity_active", "params": {"names": {"a": 1}}}, "names"),
        (
            {"type": "area_distance", "params": {"entity": "car", "attributes": ["a"]}},
            "attributes",
        ),
    ],
)
def test_a_text_field_refuses_a_value_that_is_no_text(
    condition: dict[str, Any], field: str
) -> None:
    report = validate_document(_document(trigger=condition))
    assert [i.path for i in report.errors] == [f"assertions.pass[0].{field}"], _errors(
        report
    )
    assert report.errors[0].message.endswith(
        f"must be text, got {condition['params'][field]!r}."
    )


@pytest.mark.parametrize("type_id", ["entity_count", "adversity_active"])
def test_a_number_in_a_text_field_reaches_its_builds_helper_as_text(
    type_id: str,
) -> None:
    """A text field handed to a ``builds`` helper is read through str(), as
    one handed to the constructor is: a name written as a number builds."""
    document = _document(trigger={"type": type_id, "params": {"names": 12}})
    report = validate_document(document)
    assert report.ok, _errors(report)
    compiled = compile_document(document)
    instantiate_condition(compiled.pass_conditions[0], BuildContext(scenario=None))


@pytest.mark.parametrize(
    ("condition", "field", "bad"),
    [
        (
            {
                "type": "temporary_stop",
                "params": {"entity": "car", "stop_lanelets": [-1]},
            },
            "stop_lanelets",
            -1,
        ),
        (
            {"type": "entity_count", "params": {"lanelet_ids": [_LANELET, 0]}},
            "lanelet_ids",
            0,
        ),
        (
            {"type": "adversity_active", "params": {"lanelet_ids": ["-1"]}},
            "lanelet_ids",
            -1,
        ),
    ],
)
def test_a_lanelet_list_refuses_an_id_that_is_not_positive(
    condition: dict[str, Any], field: str, bad: int
) -> None:
    """As a single lanelet field does: such an id names no lanelet."""
    report = validate_document(_document(trigger=condition))
    spec = registry.get_condition_spec(condition["type"])
    assert spec is not None
    label = next(f.label for f in spec.fields if f.name == field)
    assert [(i.path, i.message) for i in report.errors] == [
        (
            f"assertions.pass[0].{field}",
            f"{label}: lanelet ids are positive, not {bad}.",
        )
    ]


def test_a_routing_card_refuses_a_lanelet_path_through_no_lanelet() -> None:
    """Built, lanelet -1 is a primitive the map does not have."""
    paths = [
        i.path
        for i in validate_document(
            _card("routing", "car", path_source="lanelets", lanelet_ids=[-1, _LANELET])
        ).errors
    ]
    assert "actions[0].lanelet_ids" in paths
    report = validate_document(
        _card("routing", "car", path_source="lanelets", lanelet_ids=[_LANELET])
    )
    assert "actions[0].lanelet_ids" not in [i.path for i in report.errors]


@pytest.mark.parametrize("actor", ["car", "ped"])
def test_a_routing_card_refuses_a_lanelet_path_through_a_lane_beside(
    actor: str,
) -> None:
    """#4363: 243 is the lane beside 242, not after it, so the path jumped
    from 242's end back to 243's start.  Built, it is refused naming the
    pair, as a lanelet the map lacks is; a walker's card is checked alike."""
    with pytest.raises(
        ValueError, match="^lanelet 243 does not start where lanelet 242 ends "
    ):
        _build(_card("routing", actor, path_source="lanelets", lanelet_ids=[242, 243]))
    with pytest.raises(ValueError, match="^lanelet 999999 is not on the map$"):
        _build(
            _card("routing", actor, path_source="lanelets", lanelet_ids=[242, 999999])
        )


def test_a_routing_card_builds_a_lanelet_path_through_consecutive_lanelets() -> None:
    """242 and on through the junction along 460, which follows it."""
    built = _build(
        _card("routing", "car", path_source="lanelets", lanelet_ids=[242, 460])
    )
    assert isinstance(built, RoutingAction)
    lanelets = [
        v.position.lanelet_id
        for v in built._trajectory.vertices
        if isinstance(v.position, Lanelet2Pose)
    ]
    assert lanelets[0] == 242
    assert lanelets[-1] == 460


def test_a_walkers_routing_card_builds_a_lanelet_path_across_a_split_crosswalk() -> (
    None
):
    """A crosswalk in two pieces, 124154 then 607, which share no points and
    no routing graph links: the second starts 1.4 m on, so the path joins."""
    built = _build(
        _card("routing", "ped", path_source="lanelets", lanelet_ids=[124154, 607])
    )
    assert isinstance(built, RoutingAction)
    lanelets = {
        v.position.lanelet_id
        for v in built._trajectory.vertices
        if isinstance(v.position, Lanelet2Pose)
    }
    assert lanelets == {124154, 607}
