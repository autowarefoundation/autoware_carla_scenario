"""What the scenario_simulator_v2 importer makes of conditions and actions
that the parity scenarios do not use: each is added to a copy of
``stop_behind`` and converted on the Nishishinjuku map."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Iterator

import pytest
import yaml

from autoware_carla_scenario.authoring.preview import preview_policy_settings
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.ssv2 import Conversion, MapFiles, convert_text
from autoware_carla_scenario.ssv2.values import Values

_TEST = Path(__file__).resolve().parents[1]
_DATA = _TEST.parents[1] / "data"
_BASE = _TEST / "data" / "ssv2" / "parity" / "scenarios" / "stop_behind.yaml"

NISHISHINJUKU = MapFiles(
    group="nishishinjuku",
    name="NishishinjukuMap",
    lanelet2=str(_DATA / "nishishinjuku.osm"),
    xodr=str(_DATA / "nishishinjuku_carla.xodr"),
)


def _base() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(_BASE.read_text())
    return loaded


def _story(tree: dict[str, Any]) -> dict[str, Any]:
    story: dict[str, Any] = tree["OpenSCENARIO"]["Storyboard"]["Story"][0]
    return story


def _condition(body: dict[str, Any]) -> dict[str, Any]:
    return {"name": "", "delay": 0, "conditionEdge": "none", **body}


def _event(
    name: str, conditions: list[dict[str, Any]], action: dict[str, Any]
) -> dict[str, Any]:
    return {
        "name": name,
        "priority": "parallel",
        "maximumExecutionCount": 1,
        "StartTrigger": {"ConditionGroup": [{"Condition": conditions}]},
        "Action": [{"name": "", **action}],
    }


def _act(name: str, actor: str, events: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "name": name,
        "ManeuverGroup": [
            {
                "maximumExecutionCount": 1,
                "name": name,
                "Actors": {
                    "selectTriggeringEntities": False,
                    "EntityRef": [{"entityRef": actor}],
                },
                "Maneuver": [{"name": name, "Event": events}],
            }
        ],
        "StartTrigger": {
            "ConditionGroup": [
                {
                    "Condition": [
                        _condition(
                            {
                                "ByValueCondition": {
                                    "SimulationTimeCondition": {
                                        "value": 0,
                                        "rule": "greaterThan",
                                    }
                                }
                            }
                        )
                    ]
                }
            ]
        },
    }


_FAIL = {"UserDefinedAction": {"CustomCommandAction": {"type": "exitFailure"}}}


def _with_failure(condition: dict[str, Any]) -> dict[str, Any]:
    """The base scenario, failing also when *condition* holds."""
    tree = _base()
    end = _story(tree)["Act"][0]["ManeuverGroup"][0]["Maneuver"][0]["Event"]
    end.append(_event("extra", [_condition(condition)], _FAIL))
    return tree


def _convert(tree: dict[str, Any], **kwargs: Any) -> Conversion:
    conversions = convert_text(
        yaml.safe_dump(tree), "scenario.yaml", map_files=NISHISHINJUKU, **kwargs
    )
    assert len(conversions) == 1
    return conversions[0]


def _errors(c: Conversion) -> list[str]:
    return [str(d) for d in c.diagnostics if d.severity == "error"]


def _walk(node: Any) -> Iterator[Any]:
    yield node
    for child in node.children:
        yield from _walk(child)


def _fail_nodes(c: Conversion) -> list[Any]:
    return [n for root in c.document.assertions.fail_conditions for n in _walk(root)]


def _by_type(nodes: list[Any], type_: str) -> list[Any]:
    return [n for n in nodes if n.type == type_]


def _entity_condition(entity: str, condition: dict[str, Any]) -> dict[str, Any]:
    return {
        "ByEntityCondition": {
            "TriggeringEntities": {
                "triggeringEntitiesRule": "any",
                "EntityRef": [{"entityRef": entity}],
            },
            "EntityCondition": condition,
        }
    }


def _user_value(name: str, rule: str, value: Any) -> dict[str, Any]:
    return {
        "ByValueCondition": {
            "UserDefinedValueCondition": {"name": name, "rule": rule, "value": value}
        }
    }


def test_relative_heading_reads_the_entity_s_lane_or_a_lane_position() -> None:
    tree = _with_failure(_user_value("RelativeHeadingCondition(ego)", "greaterThan", 1))
    end = _story(tree)["Act"][0]["ManeuverGroup"][0]["Maneuver"][0]["Event"]
    end.append(
        _event(
            "extra2",
            [
                _condition(
                    _user_value(
                        "RelativeHeadingCondition(npc, 183, 20)", "lessThan", 0.1
                    )
                )
            ],
            _FAIL,
        )
    )
    c = _convert(tree)
    assert _errors(c) == []
    headings = _by_type(_fail_nodes(c), "relative_heading")
    params = sorted((dict(n.params) for n in headings), key=lambda p: p["entity"])
    assert params == [
        {"entity": "ego", "rule": "greater_than", "value": 1.0},
        {
            "entity": "npc",
            "rule": "less_than",
            "value": 0.1,
            "lanelet_id": 183,
            "s": 20.0,
        },
    ]
    assert validate_document(c.document).errors == ()


def test_the_maneuver_state_of_an_ego_autoware_does_not_drive_is_normal() -> None:
    tree = _with_failure(
        _user_value("ego.currentMinimumRiskManeuverState.state", "notEqualTo", "NORMAL")
    )
    c = _convert(tree)
    assert _errors(c) == []
    # Never true: the extra failure is "not always".
    nots = [
        n
        for n in _by_type(_fail_nodes(c), "not")
        if [k.type for k in n.children] == ["always_true"]
    ]
    assert len(nots) == 1


def test_an_acceleration_with_no_direction_is_the_signed_longitudinal_one() -> None:
    c = _convert(
        _with_failure(
            _entity_condition(
                "ego", {"AccelerationCondition": {"rule": "lessThan", "value": -8}}
            )
        )
    )
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "acceleration")
    assert node.params["direction"] == "LONGITUDINAL"


@pytest.mark.parametrize(
    ("rule", "value", "holds"),
    [
        ("equalTo", 3, True),
        ("notEqualTo", 3, False),
        ("greaterThan", 2, True),
        ("lessThan", 2, False),
    ],
)
def test_a_parameter_nothing_sets_is_compared_before_the_run(
    rule: str, value: Any, holds: bool
) -> None:
    tree = _with_failure(
        {
            "ByValueCondition": {
                "ParameterCondition": {
                    "parameterRef": "fixed",
                    "rule": rule,
                    "value": value,
                }
            }
        }
    )
    tree["OpenSCENARIO"]["ParameterDeclarations"]["ParameterDeclaration"] = [
        {"name": "fixed", "parameterType": "integer", "value": "${1 + 2}"}
    ]
    c = _convert(tree)
    assert _errors(c) == []
    nodes = _fail_nodes(c)
    extra = [
        n
        for n in nodes
        if n.type == "not" and [k.type for k in n.children] == ["always_true"]
    ]
    if holds:
        assert extra == [] and _by_type(nodes, "always_true")
    else:
        assert len(extra) == 1


def test_a_speed_threshold_at_a_commanded_speed_gets_the_arrival_band() -> None:
    c = _convert(
        _with_failure(
            _entity_condition(
                "npc", {"SpeedCondition": {"rule": "greaterThan", "value": 10}}
            )
        )
    )
    speeds = [
        n for n in _by_type(_fail_nodes(c), "speed") if n.params["entity"] == "npc"
    ]
    # npc is told 10 m/s in the init phase: 10 + 3 %.
    assert [round(n.params["value"], 3) for n in speeds] == [10.3]


def test_a_teleport_during_the_run_moves_the_entity() -> None:
    tree = _base()
    teleport = {
        "PrivateAction": {
            "TeleportAction": {
                "Position": {
                    "LanePosition": {
                        "roadId": "",
                        "laneId": "183",
                        "s": 90,
                        "offset": 0,
                    }
                }
            }
        }
    }
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 3, "rule": "greaterThan"}
            }
        }
    )
    _story(tree)["Act"].append(_act("warp", "npc", [_event("warp", [when], teleport)]))
    c = _convert(tree)
    assert _errors(c) == []
    (action,) = [a for a in c.document.actions if a.type == "teleport"]
    assert action.actor == "npc"
    # The box centre, 1.4 m ahead of the reference point ssv2 places.
    assert (action.params["lanelet_id"], float(action.params["s"])) == (183, 91.4)
    assert validate_document(c.document).errors == ()


def test_a_maneuver_from_a_catalog_is_read_with_its_assignments(tmp_path: Path) -> None:
    catalog = tmp_path / "maneuvers"
    catalog.mkdir()
    slow = {
        "LongitudinalAction": {
            "SpeedAction": {
                "SpeedActionDynamics": {
                    "dynamicsDimension": "time",
                    "dynamicsShape": "step",
                    "value": 0,
                },
                "SpeedActionTarget": {"AbsoluteTargetSpeed": {"value": "$target"}},
            }
        }
    }
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 2, "rule": "greaterThan"}
            }
        }
    )
    (catalog / "maneuvers.yaml").write_text(
        yaml.safe_dump(
            {
                "OpenSCENARIO": {
                    "FileHeader": {
                        "revMajor": 1,
                        "revMinor": 1,
                        "date": "",
                        "description": "",
                        "author": "",
                    },
                    "Catalog": {
                        "name": "maneuvers",
                        "Maneuver": [
                            {
                                "name": "slow",
                                "Event": [
                                    _event("slow", [when], {"PrivateAction": slow})
                                ],
                            }
                        ],
                    },
                }
            }
        )
    )
    tree = _base()
    tree["OpenSCENARIO"]["CatalogLocations"] = {
        "ManeuverCatalog": {"Directory": {"path": str(catalog)}}
    }
    act = _act("slow", "npc", [])
    group = act["ManeuverGroup"][0]
    del group["Maneuver"]
    group["CatalogReference"] = {
        "catalogName": "maneuvers",
        "entryName": "slow",
        # Not declared by the entry: ssv2 takes it all the same.
        "ParameterAssignments": {
            "ParameterAssignment": [{"parameterRef": "target", "value": 2}]
        },
    }
    _story(tree)["Act"].append(act)
    c = _convert(tree)
    assert _errors(c) == []
    speeds = [
        a
        for a in c.document.actions
        if a.type == "set_speed" and a.actor == "npc" and a.phase != "init"
    ]
    assert [a.params["target_speed_kmh"] for a in speeds] == [pytest.approx(7.2)]


def test_a_signal_controller_with_no_phases_is_left_out() -> None:
    tree = _base()
    tree["OpenSCENARIO"]["RoadNetwork"]["TrafficSignals"] = {
        "TrafficSignalController": [{"name": "empty", "Phase": []}]
    }
    c = _convert(tree)
    assert _errors(c) == []
    assert c.document.map.traffic_signal_controllers == []


def test_an_expression_may_be_spaced_inside_its_braces() -> None:
    values = Values({}).scoped([("a", "double", "1.5"), ("b", "double", "2")])
    assert values.read("${ $a + $b }").value == pytest.approx(3.5)


def test_a_boolean_parameter_reads_in_an_expression() -> None:
    values = Values({}).scoped(
        [
            ("A", "boolean", "true"),
            ("B", "boolean", "false"),
            ("e", "boolean", "${not $A and $B}"),
        ]
    )
    assert values.read("$e").value is False


def test_a_vehicle_with_no_route_is_routed_straight_on_as_ssv2_drives() -> None:
    c = _convert(_base())
    assert _errors(c) == []
    routes = {
        a.actor: dict(a.params) for a in c.document.actions if a.type == "routing"
    }
    # On Nishishinjuku lanelet 183 leads, straight on at the junction after
    # it (371), to a lane that ends (105).
    for actor in ("ego", "npc"):
        assert routes[actor]["goal_lanelet_id"] == 105
        assert routes[actor]["waypoint_lanelet_ids"] == [371]
    assert validate_document(c.document).errors == ()


def test_a_vehicle_that_changes_lanes_is_given_no_route() -> None:
    tree = _base()
    change = {
        "PrivateAction": {
            "LateralAction": {
                "LaneChangeAction": {
                    "LaneChangeActionDynamics": {
                        "dynamicsDimension": "distance",
                        "dynamicsShape": "cubic",
                        "value": 20,
                    },
                    "LaneChangeTarget": {
                        "RelativeTargetLane": {"entityRef": "npc", "value": 1}
                    },
                }
            }
        }
    }
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 3, "rule": "greaterThan"}
            }
        }
    )
    _story(tree)["Act"].append(
        _act("change", "npc", [_event("change", [when], change)])
    )
    c = _convert(tree)
    routed = {a.actor for a in c.document.actions if a.type == "routing"}
    assert "npc" not in routed and "ego" in routed


def test_a_vehicle_added_during_the_run_drives_at_the_limit_once_in() -> None:
    tree = _base()
    privates = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]
    tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"] = [
        p for p in privates if p["entityRef"] != "npc"
    ]
    add = {
        "GlobalAction": {
            "EntityAction": {
                "entityRef": "npc",
                "AddEntityAction": {
                    "Position": {
                        "LanePosition": {
                            "roadId": "",
                            "laneId": "183",
                            "s": 70,
                            "offset": 0,
                        }
                    }
                },
            }
        }
    }
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 5, "rule": "greaterThan"}
            }
        }
    )
    _story(tree)["Act"].append(_act("add", "npc", [_event("add", [when], add)]))
    c = _convert(tree)
    assert _errors(c) == []
    (spawn,) = [a for a in c.document.actions if a.type == "spawn"]
    after = [
        a
        for a in c.document.actions
        if a.actor == "npc"
        and a.trigger is not None
        and a.trigger.type == "action_state"
    ]
    assert {a.type for a in after} == {
        "set_speed",
        "routing",
        "vehicle_parameters",
        "speed_cap",
    }
    for a in after:
        assert a.trigger is not None
        assert a.trigger.params == {"action": spawn.id, "state": "completeState"}
    (speed,) = [a for a in after if a.type == "set_speed"]
    assert speed.params["target_speed_kmh"] > 0
    assert validate_document(c.document).errors == ()


def test_a_lane_change_back_is_beside_the_lane_another_one_goes_to() -> None:
    from autoware_carla_scenario.ssv2.convert import _Geometry

    geometry = _Geometry(NISHISHINJUKU)
    graph = geometry.graph("a test")
    right = graph.right(geometry.lanelet(183, "a test")) or graph.left(
        geometry.lanelet(183, "a test")
    )
    assert right is not None
    side_there = "right" if graph.right(geometry.lanelet(183, "a test")) else "left"
    back = "left" if side_there == "right" else "right"

    def change(lane: int, s: float) -> dict[str, Any]:
        return {
            "PrivateAction": {
                "LateralAction": {
                    "LaneChangeAction": {
                        "LaneChangeActionDynamics": {
                            "dynamicsDimension": "distance",
                            "dynamicsShape": "cubic",
                            "value": 10,
                        },
                        "LaneChangeTarget": {"AbsoluteTargetLane": {"value": lane}},
                    }
                }
            }
        }

    def at(s: float) -> dict[str, Any]:
        return _condition(
            {
                "ByValueCondition": {
                    "SimulationTimeCondition": {"value": s, "rule": "greaterThan"}
                }
            }
        )

    tree = _base()
    _story(tree)["Act"].append(
        _act(
            "changes",
            "npc",
            [
                _event("there", [at(2)], change(int(right.id), 2)),
                _event("back", [at(4)], change(183, 4)),
            ],
        )
    )
    c = _convert(tree)
    assert _errors(c) == []
    directions = [
        a.params["direction"] for a in c.document.actions if a.type == "lane_change"
    ]
    assert directions == [side_there, back]


def _follow_gaps(c: Conversion) -> list[Any]:
    return [a for a in c.document.actions if a.type == "vehicle_parameters"]


def test_every_vehicle_keeps_ssv2_s_distance_to_the_vehicle_ahead() -> None:
    from autoware_carla_scenario.ssv2.convert import SSV2_FOLLOW_GAP_M

    c = _convert(_base())
    (gap,) = _follow_gaps(c)
    assert gap.actor == "npc"
    assert gap.params == {"min_gap_m_mean": SSV2_FOLLOW_GAP_M}
    assert gap.phase == "init" and gap.trigger is None and not gap.overrides
    assert validate_document(c.document).errors == ()


def _lane_change_on_reaching(
    lane: int, s: float, target: int, distance: float = 20.0
) -> dict[str, Any]:
    """A scenario where npc changes to lanelet *target* over *distance* as
    it reaches lanelet *lane* at *s*."""
    change = {
        "PrivateAction": {
            "LateralAction": {
                "LaneChangeAction": {
                    "LaneChangeActionDynamics": {
                        "dynamicsDimension": "distance",
                        "dynamicsShape": "cubic",
                        "value": distance,
                    },
                    "LaneChangeTarget": {"AbsoluteTargetLane": {"value": str(target)}},
                }
            }
        }
    }
    reach = _condition(
        {
            "ByEntityCondition": {
                "TriggeringEntities": {
                    "triggeringEntitiesRule": "any",
                    "EntityRef": [{"entityRef": "npc"}],
                },
                "EntityCondition": {
                    "ReachPositionCondition": {
                        "Position": {
                            "LanePosition": {
                                "roadId": "",
                                "laneId": str(lane),
                                "s": s,
                                "offset": 0,
                            }
                        },
                        "tolerance": 1,
                    }
                },
            }
        }
    )
    tree = _base()
    _story(tree)["Act"].append(
        _act("change", "npc", [_event("change", [reach], change)])
    )
    return tree


def _lane_change_of(c: Conversion) -> Any:
    (action,) = [a for a in c.document.actions if a.type == "lane_change"]
    return action


def test_a_lane_change_to_the_lanelet_reached_keeps_it() -> None:
    c = _convert(_lane_change_on_reaching(183, 20.0, 183))
    assert _errors(c) == []
    action = _lane_change_of(c)
    # On it as it fires: no lane change, one under way taken over.
    assert action.params == {"direction": "keep"}
    assert action.overrides is True
    assert validate_document(c.document).errors == ()


def test_a_lane_change_beside_a_lanelet_ahead_crosses_that_far_on() -> None:
    from autoware_carla_scenario.ssv2.convert import _Geometry, _side_of

    geometry = _Geometry(NISHISHINJUKU)
    graph = geometry.graph("a test")
    for lanelet in geometry.lanelet_map("a test").laneletLayer:
        following = list(graph.following(lanelet, False))
        beside_here = {
            int(n.id)
            for n in (
                graph.left(lanelet),
                graph.adjacentLeft(lanelet),
                graph.right(lanelet),
                graph.adjacentRight(lanelet),
            )
            if n is not None
        }
        if len(following) != 1 or beside_here:
            continue
        nxt = following[0]
        side = next(
            (
                (name, n)
                for name, n in (
                    ("left", graph.left(nxt) or graph.adjacentLeft(nxt)),
                    ("right", graph.right(nxt) or graph.adjacentRight(nxt)),
                )
                if n is not None
            ),
            None,
        )
        if side is not None:
            break
    else:
        raise AssertionError("no lanelet with a lane beside the next one only")
    name, target = side
    assert _side_of(graph, nxt, int(target.id)) == name
    s = min(2.0, geometry.length(lanelet) / 2)
    c = _convert(_lane_change_on_reaching(int(lanelet.id), s, int(target.id)))
    assert _errors(c) == []
    action = _lane_change_of(c)
    assert action.params["direction"] == name
    # To the next lanelet's start, then half ssv2's 20 m.
    assert action.params["start_after_m"] == pytest.approx(
        geometry.length(lanelet) - s + 10.0, abs=1e-3
    )
    assert "lane_change_length_m" not in action.params


def test_every_vehicle_follows_the_vehicle_ahead_as_ssv2_s_do() -> None:
    from autoware_carla_scenario.ssv2.convert import (
        SSV2_CLOSING_KMH,
        SSV2_LOOK_AHEAD_M,
        SSV2_LOOK_AHEAD_S,
    )

    c = _convert(_base())
    (selector,) = c.document.selectors
    assert selector.id == "ahead_of_npc"
    assert selector.pick.type == "nearest_ahead" and selector.pick.of == "npc"
    # ssv2's front entity is any on its way: an object as much as a vehicle.
    assert "prop" in selector.kinds and "vehicle" in selector.kinds
    assert selector.where is not None
    leaves = [n for n in selector.where.walk() if not n.children]
    assert {n.type for n in leaves} == {"entity_distance", "time_headway"}
    assert sorted(
        n.params["distance"] for n in leaves if n.type == "entity_distance"
    ) == list(SSV2_LOOK_AHEAD_M)
    assert [n.params["seconds"] for n in leaves if n.type == "time_headway"] == [
        SSV2_LOOK_AHEAD_S
    ]
    (cap,) = [a for a in c.document.actions if a.type == "speed_cap"]
    assert cap.actor == "npc" and cap.trigger is None
    assert cap.params == {"relative_to": "ahead_of_npc", "delta_kmh": SSV2_CLOSING_KMH}
    assert validate_document(c.document).errors == ()


def test_the_following_converts_the_same_every_time() -> None:
    first = _convert(_base()).document.to_yaml_dict()
    assert _convert(_base()).document.to_yaml_dict() == first


def _element_state(element: str, element_type: str = "act") -> dict[str, Any]:
    return {
        "ByValueCondition": {
            "StoryboardElementStateCondition": {
                "storyboardElementRef": element,
                "storyboardElementType": element_type,
                "state": "completeState",
            }
        }
    }


def _pass_nodes(c: Conversion) -> list[Any]:
    return [n for root in c.document.assertions.pass_conditions for n in _walk(root)]


@pytest.mark.parametrize("command", [":", "true", "echo checked"])
def test_a_check_that_runs_no_command_is_done_once_its_trigger_holds(
    command: str,
) -> None:
    # The way a scenario writes a check: an act whose one event runs a shell
    # command that does nothing, and a success that waits for the act.
    tree = _base()
    reached = _condition(
        _entity_condition(
            "ego", {"SpeedCondition": {"rule": "greaterThan", "value": 5}}
        )
    )
    check = _act(
        "act_check",
        "ego",
        [
            _event(
                "check",
                [reached],
                {"UserDefinedAction": {"CustomCommandAction": {"type": command}}},
            )
        ],
    )
    _story(tree)["Act"].insert(0, check)
    end = _story(tree)["Act"][-1]["ManeuverGroup"][0]["Maneuver"][0]["Event"]
    end.append(
        _event(
            "checked",
            [_condition(_element_state("act_check"))],
            {"UserDefinedAction": {"CustomCommandAction": {"type": "exitSuccess"}}},
        )
    )
    c = _convert(tree)
    assert _errors(c) == []
    stickies = _by_type(_pass_nodes(c), "sticky")
    # Done once ego is over 5 m/s after the act started, and stays done.
    assert any(_by_type(list(_walk(s)), "speed") for s in stickies)
    assert not [a for a in c.document.actions if a.id.endswith("_check")]


def test_a_check_that_runs_a_real_command_is_still_left_out() -> None:
    tree = _base()
    run = _act(
        "act_run",
        "ego",
        [
            _event(
                "run",
                [
                    _condition(
                        {
                            "ByValueCondition": {
                                "SimulationTimeCondition": {
                                    "value": 1,
                                    "rule": "greaterThan",
                                }
                            }
                        }
                    )
                ],
                {"UserDefinedAction": {"CustomCommandAction": {"type": "make all"}}},
            )
        ],
    )
    _story(tree)["Act"].insert(0, run)
    c = _convert(tree)
    assert any("the custom command 'make all'" in e for e in _errors(c))


def test_a_held_signal_phase_is_longer_than_any_run() -> None:
    tree = _base()
    tree["OpenSCENARIO"]["RoadNetwork"]["TrafficSignals"] = {
        "TrafficSignalController": [
            {
                "name": "held",
                "Phase": [
                    {"name": "go", "duration": "INF"},
                    {"name": "stop", "duration": 30},
                ],
            }
        ]
    }
    c = _convert(tree)
    assert _errors(c) == []
    (controller,) = c.document.map.traffic_signal_controllers
    assert [p.duration_seconds for p in controller.phases] == [1.0e7, 30.0]


def test_a_rate_written_negative_is_its_size() -> None:
    # ssv2 takes |rate| as the vehicle's acceleration and deceleration limit.
    tree = _base()
    brake = {
        "PrivateAction": {
            "LongitudinalAction": {
                "SpeedAction": {
                    "SpeedActionDynamics": {
                        "dynamicsDimension": "rate",
                        "dynamicsShape": "linear",
                        "value": -4,
                    },
                    "SpeedActionTarget": {"AbsoluteTargetSpeed": {"value": 0}},
                }
            }
        }
    }
    _story(tree)["Act"].insert(
        0,
        _act(
            "act_brake",
            "npc",
            [
                _event(
                    "brake",
                    [
                        _condition(
                            {
                                "ByValueCondition": {
                                    "SimulationTimeCondition": {
                                        "value": 1,
                                        "rule": "greaterThan",
                                    }
                                }
                            }
                        )
                    ],
                    brake,
                )
            ],
        ),
    )
    c = _convert(tree)
    assert _errors(c) == []
    (action,) = [a for a in c.document.actions if a.id == "npc_brake"]
    assert action.params["rate_kmh_s"] == pytest.approx(14.4)


def test_the_ego_s_max_speed_is_the_limit_its_driver_keeps_under() -> None:
    tree = _base()
    init = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"][0]
    init["PrivateAction"].append(
        {
            "ControllerAction": {
                "AssignControllerAction": {
                    "Controller": {
                        "name": "",
                        "Properties": {
                            "Property": [
                                {"name": "maxSpeed", "value": 8},
                                {"name": "isClairvoyant", "value": "true"},
                            ]
                        },
                    }
                }
            }
        }
    )
    c = _convert(tree)
    assert _errors(c) == []
    limits = [
        a
        for a in c.document.actions
        if a.type == "set_speed"
        and a.actor == "ego"
        and a.params["target_speed_kmh"] == pytest.approx(28.8)
    ]
    assert len(limits) == 1


@pytest.mark.parametrize(
    ("rule", "negated"), [("equalTo", False), ("notEqualTo", True)]
)
def test_the_ego_s_turn_indicators_are_the_turn_indicator_condition(
    rule: str, negated: bool
) -> None:
    c = _convert(
        _with_failure(
            _user_value("ego.currentTurnIndicatorsState", rule, "ENABLE_LEFT")
        )
    )
    assert _errors(c) == []
    (shown,) = _by_type(_fail_nodes(c), "turn_indicator")
    assert shown.params["state"] == "LEFT"
    nots = [n for n in _by_type(_fail_nodes(c), "not") if shown in n.children]
    assert bool(nots) == negated


_PEDESTRIAN_WALK = _BASE.with_name("pedestrian_walk.yaml")


def test_a_pedestrian_s_walk_straight_command_is_how_it_walks_already() -> None:
    tree: dict[str, Any] = yaml.safe_load(_PEDESTRIAN_WALK.read_text())
    walker = next(
        o["name"]
        for o in tree["OpenSCENARIO"]["Entities"]["ScenarioObject"]
        if "Pedestrian" in o
    )
    walk = {
        "UserDefinedAction": {"CustomCommandAction": {"type": "WalkStraightAction"}}
    }
    _story(tree)["Act"].insert(
        0,
        _act(
            "act_walk",
            walker,
            [
                _event(
                    "walk",
                    [
                        _condition(
                            {
                                "ByValueCondition": {
                                    "SimulationTimeCondition": {
                                        "value": 1,
                                        "rule": "greaterThan",
                                    }
                                }
                            }
                        )
                    ],
                    walk,
                )
            ],
        ),
    )
    c = _convert(tree)
    assert _errors(c) == []
    assert any("WalkStraightAction" in str(d) for d in c.diagnostics)


_VEHICLE_INFO = {
    "/**": {
        "ros__parameters": {
            "wheel_base": 4.0,
            "wheel_tread": 1.8,
            "max_steer_angle": 0.5,
            "front_overhang": 1.0,
        }
    }
}


def test_an_autoware_ego_turns_as_the_vehicle_info_given(tmp_path: Path) -> None:
    tree = _base()
    ego = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"][0]
    ego["ObjectController"] = {
        "Controller": {
            "name": "",
            "Properties": {"Property": [{"name": "isEgo", "value": "true"}]},
        }
    }
    info = tmp_path / "vehicle_info.param.yaml"
    info.write_text(yaml.safe_dump(_VEHICLE_INFO))
    c = _convert(tree, vehicle_info=str(info))
    assert c.document.ego is not None
    vehicle = c.document.ego.specified_vehicle
    assert vehicle is not None
    assert vehicle.wheelbase_m == 4.0
    assert vehicle.wheel_tread_m == 1.8
    # The outer front wheel's, the rear axle on Autoware's bicycle model's circle.
    assert vehicle.minimum_turning_radius_m == pytest.approx(
        math.hypot(4.0, 4.0 / math.tan(0.5) + 0.9), abs=1e-3
    )
    # The box stays the scenario's.
    assert vehicle.length_m == 4.5


def test_without_a_vehicle_info_the_ego_turns_as_its_axles() -> None:
    tree = _base()
    ego = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"][0]
    ego["ObjectController"] = {
        "Controller": {
            "name": "",
            "Properties": {"Property": [{"name": "isEgo", "value": "true"}]},
        }
    }
    c = _convert(tree)
    assert c.document.ego is not None
    vehicle = c.document.ego.specified_vehicle
    assert vehicle is not None
    assert vehicle.wheelbase_m == pytest.approx(2.8)


def _with_ego_steering(steering: float) -> dict[str, Any]:
    tree = _base()
    axles = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"][0]["Vehicle"]["Axles"]
    axles["FrontAxle"]["maxSteering"] = steering
    return tree


@pytest.mark.parametrize("steering", [0.2, 0.52, 0.9, 1.3])
def test_a_preview_turns_the_ego_as_tight_as_its_axles_steer(steering: float) -> None:
    # maxSteering is the bicycle model's angle: the rear axle's circle is
    # wheelbase / tan(maxSteering), however tight (#4671).
    c = _convert(_with_ego_steering(steering))
    assert c.document.ego is not None
    vehicle = c.document.ego.specified_vehicle
    assert vehicle is not None
    assert vehicle.wheel_tread_m == pytest.approx(1.6)
    assert vehicle.minimum_turning_radius_m == pytest.approx(
        math.hypot(2.8, 2.8 / math.tan(steering) + 0.8), abs=1e-3
    )
    limits = preview_policy_settings(c.document)["config"]["limits"]
    assert limits["max_curvature_per_m"] == pytest.approx(
        math.tan(steering) / 2.8, rel=1e-3
    )


def test_an_ego_whose_front_axle_has_no_track_is_given_no_turning_radius() -> None:
    tree = _base()
    axles = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"][0]["Vehicle"]["Axles"]
    del axles["FrontAxle"]["trackWidth"]
    c = _convert(tree)
    assert c.document.ego is not None
    vehicle = c.document.ego.specified_vehicle
    # The box and the wheelbase are kept; the outer wheel's circle is unknown.
    assert vehicle is not None
    assert vehicle.wheelbase_m == pytest.approx(2.8)
    assert vehicle.wheel_tread_m is None
    assert vehicle.minimum_turning_radius_m is None
    assert any("trackWidth" in str(d) for d in c.diagnostics)


def _distance_to_a_position(
    freespace: bool,
    along: str = "longitudinal",
    system: str = "lane",
    offset: float = 0.0,
) -> Conversion:
    return _convert(
        _with_failure(
            _entity_condition(
                "npc",
                {
                    "DistanceCondition": {
                        "Position": {
                            "LanePosition": {
                                "roadId": "",
                                "laneId": "183",
                                "s": 30,
                                "offset": offset,
                            }
                        },
                        "coordinateSystem": system,
                        "relativeDistanceType": along,
                        "freespace": freespace,
                        "rule": "greaterThan",
                        "value": 0,
                    }
                },
            )
        )
    )


def test_a_lane_distance_along_to_a_position_is_signed() -> None:
    c = _distance_to_a_position(False)
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "distance")
    assert node.params["distance_type"] == "LONGITUDINAL"
    assert node.params["signed"] is True
    assert "edge_to_edge" not in node.params


@pytest.mark.parametrize(
    ("along", "system"),
    [("longitudinal", "lane"), ("lateral", "lane"), ("euclidianDistance", "entity")],
)
def test_a_free_space_distance_to_a_position_is_measured_from_the_box(
    along: str, system: str
) -> None:
    c = _distance_to_a_position(True, along, system)
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "distance")
    assert node.params["edge_to_edge"] is True
    assert any("free-space" in str(d) for d in c.diagnostics) == (
        system == "entity" and along != "euclidianDistance"
    )


def test_a_free_space_distance_along_in_the_entity_s_frame_is_warned_of() -> None:
    c = _distance_to_a_position(True, "longitudinal", "entity")
    (node,) = _by_type(_fail_nodes(c), "distance")
    assert node.params["edge_to_edge"] is True
    assert any("free-space longitudinal" in str(d) for d in c.diagnostics)


def test_a_distance_to_a_position_off_the_centreline_measures_to_that_point() -> None:
    c = _distance_to_a_position(False, offset=1.0)
    (node,) = _by_type(_fail_nodes(c), "distance")
    assert node.params["t"] == pytest.approx(1.0)


def test_a_sticky_edge_in_an_event_latches_only_once_its_act_started() -> None:
    # A check that the ego stood still, in an act that starts at 3 s: the
    # standstill before then (the ego starts at rest) is not it.
    tree = _base()
    stopped = _condition(
        _entity_condition(
            "ego", {"SpeedCondition": {"rule": "lessThan", "value": 0.0001}}
        )
    )
    stopped["conditionEdge"] = "sticky"
    check = _act(
        "act_stop",
        "ego",
        [
            _event(
                "stop",
                [stopped],
                {"UserDefinedAction": {"CustomCommandAction": {"type": ":"}}},
            )
        ],
    )
    check["StartTrigger"]["ConditionGroup"][0]["Condition"][0]["ByValueCondition"][
        "SimulationTimeCondition"
    ]["value"] = 3
    _story(tree)["Act"].insert(0, check)
    end = _story(tree)["Act"][-1]["ManeuverGroup"][0]["Maneuver"][0]["Event"]
    end.append(
        _event(
            "stopped",
            [_condition(_element_state("act_stop"))],
            {"UserDefinedAction": {"CustomCommandAction": {"type": "exitSuccess"}}},
        )
    )
    c = _convert(tree)
    assert _errors(c) == []
    latches = [
        s
        for s in _by_type(_pass_nodes(c), "sticky")
        if any(n.type == "speed" for n in _walk(s))
        and not any(n.type == "elapsed_time" for n in _walk(s))
    ]
    # Every sticky over the standstill also waits for the act's 3 s.
    assert latches == []


def test_an_autoware_ego_brakes_no_harder_than_autoware_s_limit() -> None:
    tree = _base()
    ego = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"][0]
    ego["ObjectController"] = {
        "Controller": {
            "name": "",
            "Properties": {"Property": [{"name": "isEgo", "value": "true"}]},
        }
    }
    autoware = {p.name: p for p in _convert(tree).document.parameters}
    assert autoware["ego_decel_max_mps2"].max == 2.5
    assert autoware["ego_pace_decel_mps2"].default == 1.0
    autopilot = {p.name for p in _convert(_base()).document.parameters}
    assert not {"ego_decel_max_mps2", "ego_pace_decel_mps2"} & autopilot


@pytest.mark.parametrize(("shape", "spawned_kmh"), [("step", 36.0), ("linear", 0.0)])
def test_an_initial_speed_taken_on_at_a_rate_starts_from_rest(
    shape: str, spawned_kmh: float
) -> None:
    # ssv2 runs an init speed action's change from the entity's speed as the
    # run begins: at a rate, a vehicle pulls away from rest.
    tree = _base()
    npc = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"][1]
    npc["PrivateAction"][1]["LongitudinalAction"]["SpeedAction"] = {
        "SpeedActionDynamics": {
            "dynamicsDimension": "rate",
            "dynamicsShape": shape,
            "value": 1,
        },
        "SpeedActionTarget": {"AbsoluteTargetSpeed": {"value": 10}},
    }
    c = _convert(tree)
    assert _errors(c) == []
    (model,) = [e for e in c.document.entities if e.id == "npc"]
    assert model.initial_speed_kmh == pytest.approx(spawned_kmh)
    (speed,) = [
        a
        for a in c.document.actions
        if a.type == "set_speed" and a.actor == "npc" and a.phase == "init"
    ]
    assert speed.params["target_speed_kmh"] == pytest.approx(36.0)
    if shape == "linear":
        assert speed.params["rate_kmh_s"] == pytest.approx(3.6)


@pytest.mark.parametrize(
    ("heading", "s", "t"), [(0.0, 12.0, 0.5), (math.pi, 8.0, -0.5)]
)
def test_an_entity_spawns_with_its_box_centre_where_ssv2_has_it(
    heading: float, s: float, t: float
) -> None:
    # ssv2 places an entity by its reference point, with its box Center
    # offset from it in the entity's frame; the framework places the centre.
    tree = _base()
    npc = next(
        o
        for o in tree["OpenSCENARIO"]["Entities"]["ScenarioObject"]
        if o["name"] == "npc"
    )
    npc["Vehicle"]["BoundingBox"]["Center"] = {"x": 2.0, "y": 0.5, "z": 0.75}
    init = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"][1]
    lane = init["PrivateAction"][0]["TeleportAction"]["Position"]["LanePosition"]
    lane["s"] = 10
    lane["Orientation"]["h"] = heading
    c = _convert(tree)
    assert _errors(c) == []
    (model,) = [e for e in c.document.entities if e.id == "npc"]
    assert float(model.spawn.s.value) == pytest.approx(s)
    assert model.spawn.t == pytest.approx(t)


def _clearance(**extra: Any) -> dict[str, Any]:
    return {
        "RelativeClearanceCondition": {
            "distanceForward": "INF",
            "distanceBackward": 1,
            "freeSpace": True,
            "oppositeLanes": False,
            **extra,
        }
    }


def test_a_relative_clearance_keeps_every_other_entity_clear() -> None:
    # Without EntityRefs, ssv2 checks every entity but the triggering one.
    c = _convert(_with_failure(_entity_condition("ego", _clearance())))
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "relative_clearance")
    ego = next(e.id for e in c.document.entities if e.kind == "ego")
    others = [e.id for e in c.document.entities if e.id != ego]
    assert node.params["entity"] == ego
    assert node.params["targets"] == others
    assert node.params["forward"] is None  # INF: all the way ahead
    assert node.params["backward"] == pytest.approx(1.0)
    assert node.params["free_space"] is True


def test_a_relative_clearance_leaves_out_every_triggering_entity() -> None:
    condition = _entity_condition("ego", _clearance())
    condition["ByEntityCondition"]["TriggeringEntities"]["EntityRef"].append(
        {"entityRef": "npc"}
    )
    c = _convert(_with_failure(condition))
    assert _errors(c) == []
    # The two are all there is, and neither keeps clear of the other: as
    # ssv2's check of every one of none, it holds.
    assert _by_type(_fail_nodes(c), "relative_clearance") == []
    assert _by_type(_fail_nodes(c), "always_true")


def test_an_infinite_clearance_given_by_a_parameter_is_all_the_way() -> None:
    tree = _with_failure(_entity_condition("ego", _clearance(distanceForward="$far")))
    tree["OpenSCENARIO"].setdefault("ParameterDeclarations", {}).setdefault(
        "ParameterDeclaration", []
    ).append({"name": "far", "parameterType": "double", "value": "INF"})
    c = _convert(tree)
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "relative_clearance")
    assert node.params["forward"] is None


def test_a_relative_clearance_with_a_lane_range_is_left_out() -> None:
    condition = _clearance(
        RelativeLaneRange=[{"from": -1, "to": 1}], EntityRef=[{"entityRef": "npc"}]
    )
    c = _convert(_with_failure(_entity_condition("ego", condition)))
    assert _by_type(_fail_nodes(c), "relative_clearance") == []
    assert any("RelativeLaneRange" in e for e in _errors(c))


def test_a_free_space_distance_along_the_lane_imports_as_a_valid_card() -> None:
    """#4661: a free-space RelativeDistanceCondition in the lane frame is
    measured between the boxes along the road, not refused as an invalid
    card."""
    c = _convert(
        _with_failure(
            _entity_condition(
                "ego",
                {
                    "RelativeDistanceCondition": {
                        "entityRef": "npc",
                        "freespace": True,
                        "relativeDistanceType": "longitudinal",
                        "coordinateSystem": "lane",
                        "rule": "lessThan",
                        "value": 5,
                    }
                },
            )
        )
    )
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "entity_distance")
    assert node.params["measure"] == "lane"
    assert node.params["edge_to_edge"] is True
    assert validate_document(c.document).errors == ()


def test_a_free_space_ttc_along_the_lane_imports_as_a_valid_card() -> None:
    """#4665: a free-space TimeToCollisionCondition in the lane frame is
    measured between the boxes along the road, not refused as an invalid
    card."""
    c = _convert(
        _with_failure(
            _entity_condition(
                "ego",
                {
                    "TimeToCollisionCondition": {
                        "TimeToCollisionConditionTarget": {
                            "EntityRef": {"entityRef": "npc"}
                        },
                        "freespace": True,
                        "coordinateSystem": "lane",
                        "relativeDistanceType": "longitudinal",
                        "rule": "lessThan",
                        "value": 3,
                    }
                },
            )
        )
    )
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "ttc")
    assert node.params["measure"] == "lane"
    assert node.params["edge_to_edge"] is True
    assert validate_document(c.document).errors == ()


@pytest.mark.parametrize("freespace", [False, True])
def test_a_lateral_distance_along_the_lane_is_measured_across_it(
    freespace: bool,
) -> None:
    """#4524: a lateral RelativeDistanceCondition in the lane frame is measured
    across the triggering entity's lane, not left out as unsupported."""
    c = _convert(
        _with_failure(
            _entity_condition(
                "ego",
                {
                    "RelativeDistanceCondition": {
                        "entityRef": "npc",
                        "freespace": freespace,
                        "relativeDistanceType": "lateral",
                        "coordinateSystem": "lane",
                        "rule": "lessThan",
                        "value": 1.75,
                    }
                },
            )
        )
    )
    assert _errors(c) == []
    assert not any("lateral distance" in str(d) for d in c.diagnostics)
    (node,) = _by_type(_fail_nodes(c), "entity_distance")
    assert node.params["measure"] == "lane"
    assert node.params["distance_type"] == "LATERAL"
    assert node.params["edge_to_edge"] is freespace
    assert node.params["distance"] == pytest.approx(1.75)
    # As ssv2 reads it by its default routing, without lane changes: signed,
    # and none to a vehicle in the lane beside, for which it finds no route.
    assert node.params["signed"] is True
    assert node.params["in_its_lane"] is True
    assert validate_document(c.document).errors == ()


@pytest.mark.parametrize("routing", ["shortest", "fastest"])
def test_a_lateral_distance_along_the_lane_routed_otherwise_is_unsigned(
    routing: str,
) -> None:
    """With another routing ssv2 may change lanes to reach the target: it is
    measured unsigned in the lane or a lane beside, warned of, as the
    longitudinal one is."""
    c = _distance_along_the_lane(
        relativeDistanceType="lateral", routingAlgorithm=routing
    )
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "entity_distance")
    assert node.params["distance_type"] == "LATERAL"
    assert "signed" not in node.params
    assert "in_its_lane" not in node.params
    assert any(f"routed {routing!r}" in str(d) for d in c.diagnostics)


def test_the_distance_to_a_misc_object_is_measured() -> None:
    tree = _with_failure(
        _entity_condition(
            "ego",
            {
                "RelativeDistanceCondition": {
                    "entityRef": "cone",
                    "freespace": True,
                    "relativeDistanceType": "euclidianDistance",
                    "coordinateSystem": "entity",
                    "rule": "lessThan",
                    "value": 2,
                }
            },
        )
    )
    objects = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"]
    objects.append(
        {
            "name": "cone",
            "MiscObject": {
                "mass": 1.0,
                "miscObjectCategory": "obstacle",
                "name": "",
                "BoundingBox": {
                    "Center": {"x": 0, "y": 0, "z": 0.075},
                    "Dimensions": {"width": 0.15, "length": 0.15, "height": 0.15},
                },
                "Properties": {"Property": []},
            },
        }
    )
    init = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]
    placed = copy.deepcopy(init[1])
    placed["entityRef"] = "cone"
    placed["PrivateAction"] = [placed["PrivateAction"][0]]
    init.append(placed)
    c = _convert(tree)
    assert _errors(c) == []
    (cone,) = [e for e in c.document.entities if e.kind == "prop"]
    (node,) = _by_type(_fail_nodes(c), "entity_distance")
    assert node.params["target"] == cone.id


_METRICS = "/control/control_evaluator/metrics/"


@pytest.mark.parametrize("side", ["left", "right"])
def test_an_uncrossable_boundary_distance_is_the_distance_to_the_road_borders(
    side: str,
) -> None:
    tree = _with_failure(
        _user_value(f"{_METRICS}{side}_uncrossable_boundary_distance", "equalTo", "0")
    )
    c = _convert(tree)
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "area_distance")
    assert dict(node.params) == {
        "entity": "ego",
        "ground": "LINESTRING",
        "attributes": "type=road_border",
        "side": side,
        "levels": "plan",
        "rule": "equal_to",
        "distance": 0.0,
    }
    assert not [d for d in c.diagnostics if "uncrossable" in d.message]
    assert validate_document(c.document).errors == ()


@pytest.mark.parametrize(
    ("rule", "value", "noted"),
    [("lessThan", 0.3, False), ("lessThan", 5.0, True), ("lessOrEqual", 8.0, True)],
)
def test_a_rule_that_holds_below_the_search_distance_notes_it(
    rule: str, value: float, noted: bool
) -> None:
    # Autoware reads at most its search distance, 5 m at the least.
    c = _convert(
        _with_failure(
            _user_value(f"{_METRICS}right_uncrossable_boundary_distance", rule, value)
        )
    )
    assert _errors(c) == []
    warnings = [
        d
        for d in c.diagnostics
        if d.severity == "warning" and "search distance" in d.message
    ]
    assert bool(warnings) == noted


@pytest.mark.parametrize(
    ("rule", "noted"),
    [
        ("greaterThan", True),
        ("greaterOrEqual", True),
        ("lessThan", False),
        ("lessOrEqual", False),
        ("notEqualTo", False),
    ],
)
def test_a_rule_that_holds_far_off_notes_autoware_s_search_distance(
    rule: str, noted: bool
) -> None:
    c = _convert(
        _with_failure(
            _user_value(f"{_METRICS}left_uncrossable_boundary_distance", rule, 0.3)
        )
    )
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "area_distance")
    assert node.params["distance"] == 0.3
    warnings = [
        str(d)
        for d in c.diagnostics
        if d.severity == "warning" and "search distance" in d.message
    ]
    assert bool(warnings) == noted
    if rule == "notEqualTo":
        assert any(node in n.children for n in _by_type(_fail_nodes(c), "not"))


@pytest.mark.parametrize(
    "metric",
    [
        "left_boundary_distance",
        "lateral_deviation",
        "left_uncrossable_boundary_distance_extra",
    ],
)
def test_any_other_control_evaluator_metric_is_left_out(metric: str) -> None:
    c = _convert(_with_failure(_user_value(f"{_METRICS}{metric}", "lessThan", 1)))
    assert any(f"the control_evaluator metric {metric!r}" in e for e in _errors(c))
    assert _by_type(_fail_nodes(c), "area_distance") == []


def _init_teleport(tree: dict[str, Any], entity: str) -> dict[str, Any]:
    """The LanePosition *entity* spawns at in *tree*'s Init."""
    for private in tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]:
        if private["entityRef"] == entity:
            for action in private["PrivateAction"]:
                if "TeleportAction" in action:
                    lane: dict[str, Any] = action["TeleportAction"]["Position"][
                        "LanePosition"
                    ]
                    return lane
    raise AssertionError(f"no teleport of {entity}")


def _routes(c: Conversion) -> dict[Any, dict[str, Any]]:
    return {a.actor: dict(a.params) for a in c.document.actions if a.type == "routing"}


def test_a_road_user_spawned_off_the_lane_centre_keeps_the_offset_on_its_route() -> (
    None
):
    tree = _base()
    tree["OpenSCENARIO"]["ParameterDeclarations"]["ParameterDeclaration"] = [
        {"name": "npc_offset", "parameterType": "double", "value": "2.5"}
    ]
    # A parameter, read as the spawn's t is.
    _init_teleport(tree, "npc")["offset"] = "$npc_offset"
    _init_teleport(tree, "ego")["offset"] = 0.5
    c = _convert(tree)
    assert _errors(c) == []
    routes = _routes(c)
    # ssv2 drives it along its route 2.5 m left of the lane centre, as it
    # spawns; so it drives the ego no Autoware drives here.
    assert routes["npc"]["mode"] == "driver"
    assert routes["npc"]["lane_offset_m"] == pytest.approx(2.5)
    assert routes["ego"]["lane_offset_m"] == pytest.approx(0.5)
    assert validate_document(c.document).errors == ()


def test_a_road_user_on_the_lane_centre_is_given_no_lane_offset() -> None:
    c = _convert(_base())
    assert all("lane_offset_m" not in p for p in _routes(c).values())


def test_a_route_of_the_scenario_s_keeps_the_spawn_s_lane_offset() -> None:
    tree = _base()
    _init_teleport(tree, "npc")["offset"] = -1.0
    for private in tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]:
        if private["entityRef"] == "npc":
            private["PrivateAction"].append(
                {
                    "RoutingAction": {
                        "AcquirePositionAction": {
                            "Position": {
                                "LanePosition": {
                                    "roadId": "",
                                    "laneId": "105",
                                    "s": 5,
                                    "offset": 0,
                                }
                            }
                        }
                    }
                }
            )
    c = _convert(tree)
    assert _errors(c) == []
    route = _routes(c)["npc"]
    assert route["goal_lanelet_id"] == 105
    # The spawn's offset, right of the centre; the goal's own is not read.
    assert route["lane_offset_m"] == pytest.approx(-1.0)


def _nodes(node: Any) -> list[Any]:
    """*node* and every condition under it."""
    if node is None:
        return []
    found = [node]
    for child in getattr(node, "children", None) or []:
        found.extend(_nodes(child))
    return found


def test_a_position_reached_off_the_lane_centre_is_a_distance_to_that_point() -> None:
    tree = _lane_change_on_reaching(183, 20.0, 183)
    reach = _story(tree)["Act"][-1]["ManeuverGroup"][0]["Maneuver"][0]["Event"][0][
        "StartTrigger"
    ]["ConditionGroup"][0]["Condition"][0]["ByEntityCondition"]["EntityCondition"][
        "ReachPositionCondition"
    ]
    reach["Position"]["LanePosition"]["offset"] = 1.5
    reach["tolerance"] = 5
    c = _convert(tree)
    assert _errors(c) == []
    (reached,) = [n for n in _nodes(_lane_change_of(c).trigger) if n.type == "distance"]
    # ssv2's straight-line distance to the point 1.5 m off the centreline,
    # not whether the entity is matched to that lanelet near it.
    assert reached.params["lanelet_id"] == 183
    assert reached.params["s"] == pytest.approx(20.0)
    assert reached.params["t"] == pytest.approx(1.5)
    assert reached.params["distance"] == pytest.approx(5.0)
    assert validate_document(c.document).errors == ()


def test_an_ego_autoware_drives_keeps_its_own_place_in_the_lane() -> None:
    tree = _base()
    ego = tree["OpenSCENARIO"]["Entities"]["ScenarioObject"][0]
    ego["ObjectController"] = {
        "Controller": {
            "name": "",
            "Properties": {"Property": [{"name": "isEgo", "value": "true"}]},
        }
    }
    _init_teleport(tree, "ego")["offset"] = 0.5
    c = _convert(tree)
    assert "lane_offset_m" not in _routes(c).get("ego", {})
    assert not any("spawns +0.50 m" in str(d) for d in c.diagnostics)


def test_a_spawn_offset_with_no_route_to_keep_it_along_is_kept_from_the_start() -> None:
    """A vehicle that only changes lanes on a straight road is given no
    route: it keeps its spawn offset from the start, and ends its lane change
    on the new lane's centre, as ssv2 ends one at its targetLaneOffset (0)."""
    tree = _lane_change_on_reaching(183, 20.0, 184)
    _init_teleport(tree, "npc")["offset"] = 1.2
    c = _convert(tree)
    assert _errors(c) == []
    assert "npc" not in _routes(c)
    (kept,) = [a for a in c.document.actions if a.type == "lane_offset"]
    assert (kept.actor, kept.phase, kept.params["offset_m"]) == ("npc", "init", 1.2)
    assert _lane_change_of(c).params["target_lane_offset_m"] == 0.0
    assert validate_document(c.document).errors == ()


def test_a_lane_change_s_target_lane_offset_is_kept_after_it() -> None:
    tree = _lane_change_on_reaching(183, 20.0, 184)
    event = _story(tree)["Act"][-1]["ManeuverGroup"][0]["Maneuver"][0]["Event"][0]
    lateral = event["Action"][0]["PrivateAction"]["LateralAction"]
    lateral["LaneChangeAction"]["targetLaneOffset"] = -0.8
    c = _convert(tree)
    assert _lane_change_of(c).params["target_lane_offset_m"] == -0.8
    assert not any("target lane offset" in str(d) for d in c.diagnostics)


def _teleported_npc(offset: float) -> dict[str, Any]:
    tree = _base()
    teleport = {
        "PrivateAction": {
            "TeleportAction": {
                "Position": {
                    "LanePosition": {
                        "roadId": "",
                        "laneId": "183",
                        "s": 90,
                        "offset": offset,
                    }
                }
            }
        }
    }
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 3, "rule": "greaterThan"}
            }
        }
    )
    _story(tree)["Act"].append(_act("warp", "npc", [_event("warp", [when], teleport)]))
    return tree


def test_a_teleport_off_the_lane_centre_keeps_that_offset() -> None:
    c = _convert(_teleported_npc(1.5))
    (warp,) = [a for a in c.document.actions if a.type == "teleport"]
    assert warp.params["lane_offset_m"] == pytest.approx(1.5)


def test_a_teleport_to_the_centre_ends_a_spawn_offset() -> None:
    tree = _teleported_npc(0.0)
    _init_teleport(tree, "npc")["offset"] = 2.0
    c = _convert(tree)
    (warp,) = [a for a in c.document.actions if a.type == "teleport"]
    assert warp.params["lane_offset_m"] == 0.0


def _offset_by_a_lane_change(tree: dict[str, Any]) -> dict[str, Any]:
    """*tree* with npc, spawned on its lane's centre, changing lanes to end
    0.8 m right of the new lane's centre (a targetLaneOffset) first."""
    change = _lane_change_on_reaching(183, 20.0, 184)
    event = _story(change)["Act"][-1]["ManeuverGroup"][0]["Maneuver"][0]["Event"][0]
    lateral = event["Action"][0]["PrivateAction"]["LateralAction"]
    lateral["LaneChangeAction"]["targetLaneOffset"] = -0.8
    _story(tree)["Act"].insert(-1, _story(change)["Act"][-1])
    return tree


def test_a_teleport_to_the_centre_ends_a_lane_change_s_offset() -> None:
    """#4660: the offset a lane change's targetLaneOffset gives is kept by the
    traffic backend until it is given another, as a spawn offset is."""
    c = _convert(_offset_by_a_lane_change(_teleported_npc(0.0)))
    assert _errors(c) == []
    assert _lane_change_of(c).params["target_lane_offset_m"] == -0.8
    (warp,) = [a for a in c.document.actions if a.type == "teleport"]
    assert warp.params["lane_offset_m"] == 0.0
    assert validate_document(c.document).errors == ()


def test_a_lane_change_back_ends_a_lane_change_s_offset() -> None:
    """#4660: a later lane change with no targetLaneOffset ends on the new
    lane's centre, as ssv2 ends it."""
    back = _lane_change_on_reaching(184, 60.0, 183)
    act = _story(back)["Act"][-1]
    act["name"] = act["ManeuverGroup"][0]["name"] = "back"
    tree = _offset_by_a_lane_change(_base())
    _story(tree)["Act"].append(act)
    c = _convert(tree)
    assert _errors(c) == []
    changes = [a for a in c.document.actions if a.type == "lane_change"]
    assert [a.params["target_lane_offset_m"] for a in changes] == [-0.8, 0.0]
    assert changes[1].params["direction"] == "left"
    assert "lane_offset" not in {a.type for a in c.document.actions}
    assert validate_document(c.document).errors == ()


def test_a_teleport_on_the_centre_of_one_that_keeps_none_is_left_as_it_is() -> None:
    c = _convert(_teleported_npc(0.0))
    (warp,) = [a for a in c.document.actions if a.type == "teleport"]
    assert "lane_offset_m" not in warp.params


def test_a_spawn_by_a_relative_lane_position_keeps_its_offset() -> None:
    tree = _base()
    for private in tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]:
        if private["entityRef"] == "npc":
            for action in private["PrivateAction"]:
                if "TeleportAction" in action:
                    action["TeleportAction"]["Position"] = {
                        "RelativeLanePosition": {
                            "entityRef": "ego",
                            "dLane": 0,
                            "ds": 30,
                            "offset": 1.0,
                        }
                    }
    c = _convert(tree)
    assert _errors(c) == []
    assert _routes(c)["npc"]["lane_offset_m"] == pytest.approx(1.0)


def _added_off_centre(tree: dict[str, Any]) -> dict[str, Any]:
    """*tree* with npc added during the run (AddEntityAction) 1.2 m left of
    its lane's centre, rather than spawned in the init phase."""
    privates = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]
    tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"] = [
        p for p in privates if p["entityRef"] != "npc"
    ]
    add = {
        "GlobalAction": {
            "EntityAction": {
                "entityRef": "npc",
                "AddEntityAction": {
                    "Position": {
                        "LanePosition": {
                            "roadId": "",
                            "laneId": "183",
                            "s": 70,
                            "offset": 1.2,
                        }
                    }
                },
            }
        }
    }
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 5, "rule": "greaterThan"}
            }
        }
    )
    _story(tree)["Act"].append(_act("add", "npc", [_event("add", [when], add)]))
    return tree


def _of_npc(c: Conversion, type_: str) -> list[Any]:
    return [a for a in c.document.actions if a.actor == "npc" and a.type == type_]


def test_a_vehicle_added_off_the_lane_centre_keeps_its_offset_on_its_route() -> None:
    """Routed straight on once added (after the pass that keeps offsets saw
    its route), it keeps its offset along that route."""
    c = _convert(_added_off_centre(_base()))
    assert _errors(c) == []
    (route,) = _of_npc(c, "routing")
    assert route.params["lane_offset_m"] == pytest.approx(1.2)
    assert _of_npc(c, "lane_offset") == []


def test_an_unrouted_vehicle_added_off_the_lane_centre_keeps_it_once_added() -> None:
    """Given no route, its lane offset is kept from when it is spawned, not in
    the init phase, when it is not there yet."""
    c = _convert(_added_off_centre(_lane_change_on_reaching(183, 80.0, 184)))
    assert _errors(c) == []
    assert _of_npc(c, "routing") == []
    (spawn,) = _of_npc(c, "spawn")
    (kept,) = _of_npc(c, "lane_offset")
    assert kept.phase == "pre_tick"
    assert kept.trigger is not None
    assert kept.trigger.params == {"action": spawn.id, "state": "completeState"}
    assert validate_document(c.document).errors == ()


def _teleported_relative(position: dict[str, Any]) -> dict[str, Any]:
    """The base scenario with npc teleported 3 s in to *position*."""
    tree = _base()
    teleport = {"PrivateAction": {"TeleportAction": {"Position": position}}}
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 3, "rule": "greaterThan"}
            }
        }
    )
    _story(tree)["Act"].append(_act("warp", "npc", [_event("warp", [when], teleport)]))
    return tree


def _infos(c: Conversion) -> list[str]:
    return [str(d) for d in c.diagnostics if d.severity == "info"]


def test_a_teleport_relative_to_an_entity_is_placed_where_it_is_as_it_fires() -> None:
    """#4525: not from where the reference spawned."""
    c = _convert(
        _teleported_relative(
            {
                "RelativeObjectPosition": {
                    "entityRef": "ego",
                    "dx": 30,
                    "dy": -1,
                    "Orientation": {"type": "relative", "h": 0.1},
                }
            }
        )
    )
    assert _errors(c) == []
    (warp,) = [a for a in c.document.actions if a.type == "teleport"]
    # By the reference points ssv2 places by: npc's box centre 1.4 m ahead
    # of its own (turned 0.1 rad), the ego's origin taken as its box centre,
    # 1.4 m ahead of its reference point.
    assert warp.params == {
        "relative_to": {"entity": "ego", "dx": 29.993, "dy": -0.86, "dyaw": 0.1}
    }
    assert not any("from where ego spawns" in i for i in _infos(c))
    assert any("against where ego is as it fires" in i for i in _infos(c))
    assert validate_document(c.document).errors == ()


def test_a_teleport_along_an_entity_s_lane_keeps_the_offset_it_is_put_at() -> None:
    c = _convert(
        _teleported_relative(
            {
                "RelativeLanePosition": {
                    "entityRef": "ego",
                    "dLane": -1,
                    "ds": 30,
                    "offset": 0.5,
                }
            }
        )
    )
    assert _errors(c) == []
    (warp,) = [a for a in c.document.actions if a.type == "teleport"]
    assert warp.params == {
        "relative_to": {"entity": "ego", "ds": 30.0, "offset": 0.5, "d_lane": -1},
        "lane_offset_m": 0.5,
    }
    assert validate_document(c.document).errors == ()


def test_a_relative_position_with_an_absolute_heading_is_placed_as_it_spawns() -> None:
    """relative_to says no absolute heading: from where the ego spawns, as
    before, and said."""
    c = _convert(
        _teleported_relative(
            {
                "RelativeObjectPosition": {
                    "entityRef": "ego",
                    "dx": 30,
                    "dy": 0,
                    "Orientation": {"type": "absolute", "h": 0.0},
                }
            }
        )
    )
    (warp,) = [a for a in c.document.actions if a.type == "teleport"]
    assert "relative_to" not in warp.params and warp.params["lanelet_id"] > 0
    assert any("from where ego spawns" in i for i in _infos(c))


def test_a_vehicle_added_relative_to_an_entity_is_placed_as_it_is_added() -> None:
    tree = _base()
    privates = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]
    tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"] = [
        p for p in privates if p["entityRef"] != "npc"
    ]
    add = {
        "GlobalAction": {
            "EntityAction": {
                "entityRef": "npc",
                "AddEntityAction": {
                    "Position": {
                        "RelativeLanePosition": {
                            "entityRef": "ego",
                            "dLane": 0,
                            "ds": 40,
                            "offset": 0,
                        }
                    }
                },
            }
        }
    }
    when = _condition(
        {
            "ByValueCondition": {
                "SimulationTimeCondition": {"value": 5, "rule": "greaterThan"}
            }
        }
    )
    _story(tree)["Act"].append(_act("add", "npc", [_event("add", [when], add)]))
    c = _convert(tree)
    assert _errors(c) == []
    (spawn,) = [a for a in c.document.actions if a.type == "spawn"]
    assert spawn.params == {
        "relative_to": {"entity": "ego", "ds": 40.0, "offset": 0.0, "d_lane": 0}
    }
    # Declared where the ego spawned, for a run that cannot place it.
    npc = c.document.entity("npc")
    assert npc is not None and npc.spawn.hidden and npc.spawn.lanelet_id > 0
    (speed,) = [
        a for a in c.document.actions if a.actor == "npc" and a.type == "set_speed"
    ]
    assert speed.params["target_speed_kmh"] > 0
    assert not any("from where ego spawns" in i for i in _infos(c))
    assert validate_document(c.document).errors == ()


def _relative_to_the_ego(lanelet: int, s: float, ds: float, d_lane: int = 0) -> Any:
    """The base scenario with the ego on *lanelet* at *s* and the NPC placed
    ``ds`` on along its lane (``dLane`` lanes across) from it."""
    tree = _base()
    init = tree["OpenSCENARIO"]["Storyboard"]["Init"]["Actions"]["Private"]
    ego = init[0]["PrivateAction"][0]["TeleportAction"]["Position"]["LanePosition"]
    ego["laneId"] = str(lanelet)
    ego["s"] = s
    init[1]["PrivateAction"][0]["TeleportAction"]["Position"] = {
        "RelativeLanePosition": {
            "entityRef": "ego",
            "dLane": d_lane,
            "ds": ds,
            "offset": 0,
            "Orientation": {"type": "relative", "h": 0, "p": 0, "r": 0},
        }
    }
    return _convert(tree)


def test_a_relative_lane_position_past_a_fork_goes_straight_on_as_ssv2() -> None:
    """``ds`` past a fork goes on along the lanelet tagged ``turn_direction:
    straight``, not the first that follows (#4526).  On Nishishinjuku
    lanelet 552 (159.7 m) forks into 406, a left turn listed first, and 408,
    straight on."""
    # The ego's box centre (1.4 m ahead of its rear axle) 50 m before the fork.
    c = _relative_to_the_ego(552, 159.697 - 50.0 - 1.4, 80)
    assert _errors(c) == []
    (npc,) = [e for e in c.document.entities if e.id == "npc"]
    assert npc.spawn.lanelet_id == 408
    # 30 m onto the branch, and the NPC's own box centre 1.4 m ahead of that.
    assert float(npc.spawn.s.value) == pytest.approx(31.4, abs=0.1)
    assert validate_document(c.document).errors == ()


def test_a_relative_lane_position_back_past_a_merge_comes_from_straight_on() -> None:
    """``ds`` back past where lanes merge goes back along the lanelet tagged
    ``turn_direction: straight`` too: on
    Nishishinjuku lanelet 208 follows 400, a right turn listed first, and
    409, straight on (56.8 m)."""
    c = _relative_to_the_ego(208, 10.0 - 1.4, -30)
    assert _errors(c) == []
    (npc,) = [e for e in c.document.entities if e.id == "npc"]
    assert npc.spawn.lanelet_id == 409


def test_a_relative_lane_position_changes_lanes_where_ds_comes_to() -> None:
    """``dLane`` lanes across from the point ``ds`` comes to, as the framework
    resolves a ``RelativeLanePosition`` (``trajectory.relative_lane``)."""
    c = _relative_to_the_ego(183, 10.0 - 1.4, 20, d_lane=1)
    assert _errors(c) == []
    (npc,) = [e for e in c.document.entities if e.id == "npc"]
    (ego,) = [e for e in c.document.entities if e.id == "ego"]
    # Lanelet 182 is the lane left of 183, abreast of it there.
    assert ego.spawn.lanelet_id == 183
    assert npc.spawn.lanelet_id == 182
    assert float(npc.spawn.s.value) == pytest.approx(31.4, abs=0.5)


def test_a_relative_lane_position_changes_lanes_abreast_where_ds_ends() -> None:
    """``dLane`` is taken at the point ``ds`` comes to, abreast of it: from
    Nishishinjuku lanelet 4 (ego box centre at 111 m), 20 m on and one lane
    left is lanelet 3 about 129.2 m along.  Changing lanes first and walking
    ``ds`` along lanelet 3, as the importer did, put it at 131.0 m."""
    c = _relative_to_the_ego(4, 111.0 - 1.4, 20, d_lane=1)
    assert _errors(c) == []
    (npc,) = [e for e in c.document.entities if e.id == "npc"]
    assert npc.spawn.lanelet_id == 3
    # The NPC's own box centre is 1.4 m ahead of the place.
    assert float(npc.spawn.s.value) - 1.4 == pytest.approx(129.2, abs=0.1)


def test_a_relative_lane_position_back_changes_lanes_where_ds_ends() -> None:
    """From the start of lanelet 1, 60 m back and one lane left is lanelet 7
    about 13.55 m along; the lane left of lanelet 1 itself does not go back
    that far, and the importer refused the position."""
    c = _relative_to_the_ego(1, 0.0 - 1.4, -60, d_lane=1)
    assert _errors(c) == []
    (npc,) = [e for e in c.document.entities if e.id == "npc"]
    assert npc.spawn.lanelet_id == 7
    assert float(npc.spawn.s.value) - 1.4 == pytest.approx(13.55, abs=0.1)


def _distance_along_the_lane(**extra: Any) -> Conversion:
    return _convert(
        _with_failure(
            _entity_condition(
                "ego",
                {
                    "RelativeDistanceCondition": {
                        "entityRef": "npc",
                        "freespace": False,
                        "relativeDistanceType": "longitudinal",
                        "coordinateSystem": "lane",
                        "rule": "lessThan",
                        "value": 0,
                        **extra,
                    }
                },
            )
        )
    )


def test_a_distance_along_the_lane_is_signed_and_in_the_subject_s_lane() -> None:
    """ssv2 reads a lane-frame longitudinal distance signed (negative behind
    the subject), routed without lane changes, so none to a vehicle in the
    lane beside: "lessThan 0" is "behind it in its lane"."""
    c = _distance_along_the_lane()
    assert _errors(c) == []
    (node,) = _by_type(_fail_nodes(c), "entity_distance")
    assert node.params["measure"] == "lane"
    assert node.params["signed"] is True
    assert node.params["in_its_lane"] is True
    assert validate_document(c.document).errors == ()


def test_a_distance_along_the_lane_by_the_shortest_route_is_unsigned() -> None:
    """ssv2 measures it unsigned, lane changes allowed: so is it, warned."""
    c = _distance_along_the_lane(routingAlgorithm="shortest")
    (node,) = _by_type(_fail_nodes(c), "entity_distance")
    assert "signed" not in node.params
    assert "in_its_lane" not in node.params
    assert any("routed 'shortest'" in str(d) for d in c.diagnostics)


def test_a_straight_line_distance_in_the_lane_frame_stays_unsigned() -> None:
    """Only the longitudinal one is signed in ssv2 (it has no lane-frame
    euclidean one at all)."""
    c = _distance_along_the_lane(relativeDistanceType="euclidianDistance")
    (node,) = _by_type(_fail_nodes(c), "entity_distance")
    assert "signed" not in node.params
    assert "in_its_lane" not in node.params
