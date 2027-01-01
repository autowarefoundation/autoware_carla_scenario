"""What the scenario_simulator_v2 importer makes of a catalog entry it cannot
find, a pedestrian's walking speed and performance limits, and a delayed
elapsed-time condition (#4528): each is added to a copy of a parity scenario
and converted on the Nishishinjuku map."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.ssv2 import (
    Conversion,
    MapFiles,
    convert_source,
    read_text,
)
from autoware_carla_scenario.ssv2.values import shifted

_TEST = Path(__file__).resolve().parents[1]
_DATA = _TEST.parents[1] / "data"
_PARITY = _TEST / "data" / "ssv2" / "parity" / "scenarios"

NISHISHINJUKU = MapFiles(
    group="nishishinjuku",
    name="NishishinjukuMap",
    lanelet2=str(_DATA / "nishishinjuku.osm"),
    xodr=str(_DATA / "nishishinjuku_carla.xodr"),
)


def _tree(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((_PARITY / f"{name}.yaml").read_text())
    return loaded


def _convert(tree: dict[str, Any], **kwargs: Any) -> Conversion:
    source = read_text(yaml.safe_dump(tree), "scenario.yaml")
    conversions = convert_source(source, map_files=NISHISHINJUKU, **kwargs)
    assert len(conversions) == 1
    return conversions[0]


def _said(c: Conversion, severity: str) -> list[str]:
    return [str(d) for d in c.diagnostics if d.severity == severity]


def _objects(tree: dict[str, Any]) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"]
    return objects


def _object(tree: dict[str, Any], name: str) -> dict[str, Any]:
    return next(o for o in _objects(tree) if o["name"] == name)


def _parameters(c: Conversion) -> dict[str, Any]:
    return {p.name: p for p in c.document.parameters}


# ------------------------------------------------ the kind of a catalog entry


def _with_reference(catalog: str, entry: str) -> dict[str, Any]:
    """``pedestrian_walk`` with one more entity, from *catalog*'s *entry*."""
    tree = _tree("pedestrian_walk")
    _objects(tree).append(
        {
            "name": "extra",
            "CatalogReference": {"catalogName": catalog, "entryName": entry},
        }
    )
    return tree


def _catalog(directory: Path, name: str, kind: str, entry: str) -> Path:
    walker = copy.deepcopy(_object(_tree("pedestrian_walk"), "walker")["Pedestrian"])
    vehicle = copy.deepcopy(_object(_tree("pedestrian_walk"), "ego")["Vehicle"])
    body = {"Pedestrian": walker, "Vehicle": vehicle}[kind]
    body["name"] = entry
    directory.mkdir(exist_ok=True)
    (directory / f"{name}.yaml").write_text(
        yaml.safe_dump({"OpenSCENARIO": {"Catalog": {"name": name, kind: [body]}}})
    )
    return directory


def _kind(c: Conversion, entity_id: str) -> str:
    return next(str(e.kind) for e in c.document.entities if e.id == entity_id)


def test_an_entry_not_found_takes_the_kind_of_its_catalog_s_entries(
    tmp_path: Path,
) -> None:
    # Nothing in the names says pedestrian: the catalog does.
    tree = _with_reference("people", "someone_else")
    tree["OpenSCENARIO"]["CatalogLocations"] = {
        "PedestrianCatalog": {
            "Directory": {
                "path": str(_catalog(tmp_path / "c", "people", "Pedestrian", "adult"))
            }
        }
    }
    c = _convert(tree)
    assert _kind(c, "extra") == "pedestrian"
    assert any(
        "taken for a Pedestrian: the kind of catalog people's entries" in s
        for s in _said(c, "info")
    )
    assert not any("taken for" in s for s in _said(c, "warning"))


def test_a_catalog_given_as_a_file_gives_the_kind_too(tmp_path: Path) -> None:
    # A catalog named for vehicles, of pedestrians: the entries decide.
    path = _catalog(tmp_path / "c", "vehicles", "Pedestrian", "adult")
    c = _convert(
        _with_reference("vehicles", "child"),
        catalog_files=[path / "vehicles.yaml"],
    )
    assert _kind(c, "extra") == "pedestrian"


def test_an_entry_whose_catalog_is_not_read_is_guessed_with_a_warning() -> None:
    c = _convert(_with_reference("walkers", "adult"))
    assert _kind(c, "extra") == "pedestrian"
    assert any(
        "catalog walkers is not read: taken for a Pedestrian by its catalog "
        "entry's name" in s
        for s in _said(c, "warning")
    )
    assert not any("taken for" in s for s in _said(c, "info"))


def test_a_catalog_of_mixed_kinds_is_guessed_with_a_warning(tmp_path: Path) -> None:
    directory = _catalog(tmp_path / "c", "mixed", "Pedestrian", "adult")
    walker = yaml.safe_load((directory / "mixed.yaml").read_text())
    vehicle = copy.deepcopy(_object(_tree("pedestrian_walk"), "ego")["Vehicle"])
    walker["OpenSCENARIO"]["Catalog"]["Vehicle"] = [{**vehicle, "name": "car"}]
    (directory / "mixed.yaml").write_text(yaml.safe_dump(walker))
    c = _convert(
        _with_reference("mixed", "truck"), catalog_files=[directory / "mixed.yaml"]
    )
    assert _kind(c, "extra") == "vehicle"
    assert any(
        "catalog mixed holds Pedestrian and Vehicle entries: taken for a Vehicle" in s
        for s in _said(c, "warning")
    )


# ------------------------------------------------ a pedestrian's walking speed


def _walk_to(tree: dict[str, Any], speed: float) -> dict[str, Any]:
    """*tree* (``pedestrian_walk``) with an event walking the walker to s 6 of
    its lanelet at *speed*: a speed and a route in one event."""
    story = tree["OpenSCENARIO"]["Storyboard"]["Story"][0]
    start = copy.deepcopy(story["Act"][0]["StartTrigger"])
    position = {"LanePosition": {"roadId": "", "laneId": "627", "s": 6, "offset": 0}}
    story["Act"].append(
        {
            "name": "walk",
            "ManeuverGroup": [
                {
                    "maximumExecutionCount": 1,
                    "name": "walk",
                    "Actors": {
                        "selectTriggeringEntities": False,
                        "EntityRef": [{"entityRef": "walker"}],
                    },
                    "Maneuver": [
                        {
                            "name": "walk",
                            "Event": [
                                {
                                    "name": "walk",
                                    "priority": "parallel",
                                    "maximumExecutionCount": 1,
                                    "StartTrigger": copy.deepcopy(start),
                                    "Action": [
                                        {
                                            "name": "pace",
                                            "PrivateAction": {
                                                "LongitudinalAction": {
                                                    "SpeedAction": {
                                                        "SpeedActionDynamics": {
                                                            "dynamicsDimension": "time",
                                                            "dynamicsShape": "step",
                                                            "value": 0,
                                                        },
                                                        "SpeedActionTarget": {
                                                            "AbsoluteTargetSpeed": {
                                                                "value": speed
                                                            }
                                                        },
                                                    }
                                                }
                                            },
                                        },
                                        {
                                            "name": "goal",
                                            "PrivateAction": {
                                                "RoutingAction": {
                                                    "AcquirePositionAction": {
                                                        "Position": position
                                                    }
                                                }
                                            },
                                        },
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ],
            "StartTrigger": start,
        }
    )
    return tree


def _keys(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _keys(value)
    elif isinstance(node, list):
        for value in node:
            yield from _keys(value)


def test_a_speed_in_a_pedestrian_s_routing_event_is_the_route_s_walking_speed() -> None:
    tree = _walk_to(_tree("pedestrian_walk"), 2.2)
    source = read_text(yaml.safe_dump(tree), "scenario.yaml")
    (c,) = convert_source(source, map_files=NISHISHINJUKU)
    routes = [
        a for a in c.document.actions if a.type == "routing" and a.actor == "walker"
    ]
    assert [a.params["walking_speed"] for a in routes] == [2.2]
    # The speed is carried by the route, not set on its own.
    assert not any(
        a.type in ("set_speed", "walk_straight") and a.trigger is not None
        for a in c.document.actions
        if a.actor == "walker"
    )
    # Nothing rides on the scenario's own tree.
    assert not [k for k in _keys(source.root) if k.startswith("__")]
    assert validate_document(c.document).errors == ()


# ------------------------------------------------ a pedestrian's bounds


def _with_walker_limits(**properties: Any) -> dict[str, Any]:
    tree = _tree("pedestrian_walk")
    controller = _object(tree, "walker")["ObjectController"]["Controller"]
    controller["Properties"] = {
        "Property": [{"name": k, "value": str(v)} for k, v in properties.items()]
    }
    return tree


def test_a_walker_with_no_limits_gets_ssv2_s_defaults() -> None:
    parameters = _parameters(_convert(_tree("pedestrian_walk")))
    assert parameters["pedestrian_decel_max_mps2"].max == pytest.approx(10.0)
    assert parameters["pedestrian_lateral_speed_max_mps"].max == pytest.approx(1.4)
    assert "pedestrian_accel_max_mps2" not in parameters


def test_a_walker_s_controller_limits_are_its_bounds() -> None:
    c = _convert(
        _with_walker_limits(maxDeceleration=3, maxAcceleration=1.5, maxSpeed=1.0)
    )
    parameters = _parameters(c)
    decel = parameters["pedestrian_decel_max_mps2"]
    assert (decel.default, decel.max) == (3.0, 3.0)
    assert "maxDeceleration" in (decel.description or "")
    accel = parameters["pedestrian_accel_max_mps2"]
    assert (accel.default, accel.max) == (1.5, 1.5)
    # ssv2 holds the walker under its maxSpeed, below the 1.4 m/s it is given.
    lateral = parameters["pedestrian_lateral_speed_max_mps"]
    assert lateral.max == pytest.approx(1.0)
    assert "maxSpeed" in (lateral.description or "")
    assert validate_document(c.document).errors == ()


def test_a_max_speed_above_the_fastest_walk_leaves_the_walk_the_bound() -> None:
    parameters = _parameters(_convert(_with_walker_limits(maxSpeed=5)))
    assert parameters["pedestrian_lateral_speed_max_mps"].max == pytest.approx(1.4)


def test_the_hardest_of_the_walkers_limits_bounds_them_all() -> None:
    tree = _with_walker_limits(maxDeceleration=3)
    second = copy.deepcopy(_object(tree, "walker"))
    second["name"] = "walker2"
    second["ObjectController"]["Controller"]["Properties"] = {"Property": []}
    _objects(tree).append(second)
    parameters = _parameters(_convert(tree))
    # The second walker has ssv2's default, 10 m/s^2.
    assert parameters["pedestrian_decel_max_mps2"].max == pytest.approx(10.0)


def test_an_unbounded_walker_limit_bounds_nothing() -> None:
    parameters = _parameters(_convert(_with_walker_limits(maxDeceleration="INF")))
    decel = parameters["pedestrian_decel_max_mps2"]
    assert decel.max == pytest.approx(10.0)
    assert decel.description == "ssv2's default deceleration limit"


# ------------------------------------------------ a delayed elapsed time


@pytest.mark.parametrize(
    ("value", "by", "shifted_value"),
    [
        (10.0, 2.5, 12.5),
        ("${t0}", 2, "${t0 + 2}"),
        ("${(t0 * 2)}", 0.5, "${(t0 * 2) + 0.5}"),
        ("${t0 * 2}", 1, "${(t0 * 2) + 1}"),
        ("${(a) + (b)}", 1, "${((a) + (b)) + 1}"),
        ("${t0}", -1.5, "${t0 - 1.5}"),
        ("${t0}", 0, "${t0}"),
        ("${ t0 }", 3, "${t0 + 3}"),
    ],
)
def test_shifting_an_expression_adds_to_it_as_one_operand(
    value: Any, by: float, shifted_value: Any
) -> None:
    assert shifted(value, by) == shifted_value


def test_only_a_document_expression_is_shifted() -> None:
    with pytest.raises(ValueError):
        shifted("t0 + 1", 1)


def _delayed_time(value: Any, delay: float) -> dict[str, Any]:
    """``stop_behind``, failing *delay* s after the simulation time *value*."""
    tree = _tree("stop_behind")
    tree["OpenSCENARIO"]["ParameterDeclarations"] = {
        "ParameterDeclaration": [
            {"name": "t0", "parameterType": "double", "value": "4"}
        ]
    }
    story = tree["OpenSCENARIO"]["Storyboard"]["Story"][0]
    events = story["Act"][0]["ManeuverGroup"][0]["Maneuver"][0]["Event"]
    events.append(
        {
            "name": "late",
            "priority": "parallel",
            "maximumExecutionCount": 1,
            "StartTrigger": {
                "ConditionGroup": [
                    {
                        "Condition": [
                            {
                                "name": "",
                                "delay": delay,
                                "conditionEdge": "none",
                                "ByValueCondition": {
                                    "SimulationTimeCondition": {
                                        "value": value,
                                        "rule": "greaterThan",
                                    }
                                },
                            }
                        ]
                    }
                ]
            },
            "Action": [
                {
                    "name": "",
                    "UserDefinedAction": {
                        "CustomCommandAction": {"type": "exitFailure"}
                    },
                }
            ],
        }
    )
    return tree


def _walk_nodes(node: Any) -> Iterator[Any]:
    yield node
    for child in node.children:
        yield from _walk_nodes(child)


def _elapsed(c: Conversion) -> list[Any]:
    return sorted(
        (
            n.params["duration_seconds"]
            for root in c.document.assertions.fail_conditions
            for n in _walk_nodes(root)
            if n.type == "elapsed_time"
        ),
        key=str,
    )


def test_a_delay_on_a_parameter_threshold_shifts_the_expression() -> None:
    c = _convert(_delayed_time("$t0", 1.5))
    assert "${t0 + 1.5}" in _elapsed(c)
    assert validate_document(c.document).errors == ()


def test_a_delay_on_an_expression_threshold_adds_to_it_as_one_operand() -> None:
    c = _convert(_delayed_time("${$t0 * 2}", 1))
    assert "${(t0 * 2) + 1}" in _elapsed(c)
    assert validate_document(c.document).errors == ()


def test_a_delay_is_added_as_it_is_written() -> None:
    # Not rounded to six digits.
    c = _convert(_delayed_time("$t0", 0.1234567))
    assert "${t0 + 0.1234567}" in _elapsed(c)


def test_a_delay_on_a_number_threshold_moves_it() -> None:
    c = _convert(_delayed_time(7, 2))
    assert 9.0 in _elapsed(c)


def _controller_catalog(directory: Path) -> Path:
    """A controller catalog ``walkers`` whose entry ``slow_walker`` holds a
    walker to ``$limit`` (0.8 by default) and brakes no harder than 4."""
    directory.mkdir(exist_ok=True)
    path = directory / "walkers.yaml"
    entry = {
        "name": "slow_walker",
        "ParameterDeclarations": {
            "ParameterDeclaration": [
                {"name": "limit", "parameterType": "double", "value": "0.8"}
            ]
        },
        "Properties": {
            "Property": [
                {"name": "maxSpeed", "value": "$limit"},
                {"name": "maxDeceleration", "value": "4"},
            ]
        },
    }
    path.write_text(
        yaml.safe_dump(
            {"OpenSCENARIO": {"Catalog": {"name": "walkers", "Controller": [entry]}}}
        )
    )
    return path


def _with_catalog_controller(assigned: Any = None) -> dict[str, Any]:
    tree = _tree("pedestrian_walk")
    reference: dict[str, Any] = {"catalogName": "walkers", "entryName": "slow_walker"}
    if assigned is not None:
        reference["ParameterAssignments"] = {
            "ParameterAssignment": [{"parameterRef": "limit", "value": str(assigned)}]
        }
    _object(tree, "walker")["ObjectController"] = {"CatalogReference": reference}
    return tree


def _declaring_limit(tree: dict[str, Any], value: str) -> dict[str, Any]:
    tree["OpenSCENARIO"]["ParameterDeclarations"] = {
        "ParameterDeclaration": [
            {"name": "limit", "parameterType": "double", "value": value}
        ]
    }
    return tree


@pytest.mark.parametrize(
    ("assigned", "scenario_limit", "bound"),
    [
        (None, None, 0.8),  # the entry's default
        (0.6, None, 0.6),  # the reference's assignment
        (None, "0.3", 0.8),  # the scenario's own $limit is not the entry's
        (0.6, "0.3", 0.6),
    ],
)
def test_a_catalog_controller_s_limits_are_read_with_its_entry_s_parameters(
    tmp_path: Path, assigned: Any, scenario_limit: Any, bound: float
) -> None:
    tree = _with_catalog_controller(assigned)
    if scenario_limit is not None:
        tree = _declaring_limit(tree, scenario_limit)
    c = _convert(tree, catalog_files=[_controller_catalog(tmp_path / "c")])
    parameters = _parameters(c)
    assert parameters["pedestrian_lateral_speed_max_mps"].max == pytest.approx(bound)
    assert parameters["pedestrian_decel_max_mps2"].max == pytest.approx(4.0)
    assert not [s for s in _said(c, "warning") if "limit" in s]


def test_a_negative_walker_limit_is_warned_of_and_bounds_nothing() -> None:
    c = _convert(_with_walker_limits(maxDeceleration=-3))
    decel = _parameters(c)["pedestrian_decel_max_mps2"]
    assert decel.max == pytest.approx(10.0)
    assert decel.description == "ssv2's default deceleration limit"
    assert any(
        "maxDeceleration -3 is negative: it bounds nothing" in s
        for s in _said(c, "warning")
    )


def test_a_varied_walker_limit_makes_a_document_per_case() -> None:
    tree = _with_walker_limits(maxDeceleration="WALKER_DECEL")
    tree["ScenarioModifiers"] = {
        "ScenarioModifier": [{"name": "WALKER_DECEL", "list": [2, 5]}]
    }
    source = read_text(yaml.safe_dump(tree), "scenario.yaml")
    conversions = convert_source(source, map_files=NISHISHINJUKU)
    decels = [_parameters(c)["pedestrian_decel_max_mps2"].max for c in conversions]
    assert decels == [2.0, 5.0]


def test_a_catalog_with_no_entities_is_said_to_hold_none(tmp_path: Path) -> None:
    c = _convert(
        _with_reference("walkers", "adult"),
        catalog_files=[_controller_catalog(tmp_path / "c")],
    )
    assert _kind(c, "extra") == "pedestrian"
    assert any(
        "catalog walkers holds no entity entries: taken for a Pedestrian" in s
        for s in _said(c, "warning")
    )
