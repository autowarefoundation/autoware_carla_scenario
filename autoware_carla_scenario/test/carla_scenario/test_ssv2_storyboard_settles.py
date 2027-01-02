"""The scenario_simulator_v2 importer's storyboard passes settle on what
they learn (#4527).

A condition may name an action, event, act or story the storyboard comes to
only later, a flag a later event sets, or a check a later event is.  The
importer translates the whole storyboard in passes, each reading what the
pass before learned, until a pass learns what the one before did.  It used
to hold the passes settled once they learned the same ids and the same
flags and checks -- not what the flags' setting events and the checks wait
on -- to carry a speed end an id had in an earlier pass over to the action
that has it now, and to stop after eight passes however long a chain is.

Each storyboard here is a parity scenario's entities with a storyboard of
forward references, converted on the Nishishinjuku map.  Where the passes
settled before, the storyboard converts as it did (the summaries below are
what the old passes made), and so do three shapes that do not settle: a
check waiting on a flag its setter waits on, a check whose running state
comes and goes, an entity added twice.  Four shapes they got wrong now
convert as the storyboard says.
"""

from __future__ import annotations

import copy
import re
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Optional

import pytest
import yaml

from autoware_carla_scenario.authoring.persistence import dump_document_yaml
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.ssv2 import Conversion, MapFiles, convert_source, read_text

_TEST = Path(__file__).resolve().parents[1]
_DATA = _TEST.parents[1] / "data"
_BASE = _TEST / "data" / "ssv2" / "parity" / "scenarios" / "speed_chain.yaml"

NISHISHINJUKU = MapFiles(
    group="nishishinjuku",
    name="NishishinjukuMap",
    lanelet2=str(_DATA / "nishishinjuku.osm"),
    xodr=str(_DATA / "nishishinjuku_carla.xodr"),
)

Tree = dict[str, Any]

# ---------------------------------------------------------------- builders


def _time(value: float) -> Tree:
    return {
        "name": "",
        "delay": 0,
        "conditionEdge": "none",
        "ByValueCondition": {
            "SimulationTimeCondition": {"value": value, "rule": "greaterThan"}
        },
    }


def _state(
    ref: str, kind: str = "action", state: str = "completeState", delay: float = 0
) -> Tree:
    return {
        "name": "",
        "delay": delay,
        "conditionEdge": "none",
        "ByValueCondition": {
            "StoryboardElementStateCondition": {
                "storyboardElementType": kind,
                "storyboardElementRef": ref,
                "state": state,
            }
        },
    }


def _flag(ref: str) -> Tree:
    return {
        "name": "",
        "delay": 0,
        "conditionEdge": "none",
        "ByValueCondition": {
            "ParameterCondition": {
                "parameterRef": ref,
                "value": "true",
                "rule": "equalTo",
            }
        },
    }


def _trigger(*groups: list[Tree]) -> Tree:
    return {"ConditionGroup": [{"Condition": list(g)} for g in groups]}


def _speed(name: str, value: float, shape: str = "linear") -> Tree:
    return {
        "name": name,
        "PrivateAction": {
            "LongitudinalAction": {
                "SpeedAction": {
                    "SpeedActionDynamics": {
                        "dynamicsDimension": "rate",
                        "dynamicsShape": shape,
                        "value": 2,
                    },
                    "SpeedActionTarget": {"AbsoluteTargetSpeed": {"value": value}},
                }
            }
        },
    }


def _set_flag(name: str, ref: str) -> Tree:
    return {
        "name": name,
        "GlobalAction": {
            "ParameterAction": {"parameterRef": ref, "SetAction": {"value": "true"}}
        },
    }


def _check(name: str) -> Tree:
    return {"name": name, "UserDefinedAction": {"CustomCommandAction": {"type": ":"}}}


def _exit(kind: str) -> Tree:
    return {"name": "", "UserDefinedAction": {"CustomCommandAction": {"type": kind}}}


def _add(name: str, entity: str) -> Tree:
    return {
        "name": name,
        "GlobalAction": {
            "EntityAction": {
                "entityRef": entity,
                "AddEntityAction": {
                    "Position": {
                        "LanePosition": {
                            "roadId": "",
                            "laneId": "183",
                            "s": 30,
                            "offset": 0,
                            "Orientation": {"type": "relative", "h": 0, "p": 0, "r": 0},
                        }
                    }
                },
            }
        },
    }


def _teleport_by(name: str, ref: str) -> Tree:
    return {
        "name": name,
        "PrivateAction": {
            "TeleportAction": {
                "Position": {
                    "RelativeLanePosition": {
                        "entityRef": ref,
                        "dLane": 0,
                        "ds": 10,
                        "offset": 0,
                    }
                }
            }
        },
    }


def _event(name: str, actions: list[Tree], trigger: Tree) -> Tree:
    return {
        "name": name,
        "priority": "parallel",
        "maximumExecutionCount": 1,
        "StartTrigger": trigger,
        "Action": actions,
    }


def _group(name: str, actors: list[str], events: list[Tree]) -> Tree:
    return {
        "maximumExecutionCount": 1,
        "name": name,
        "Actors": {
            "selectTriggeringEntities": False,
            "EntityRef": [{"entityRef": a} for a in actors],
        },
        "Maneuver": [{"name": name, "Event": events}],
    }


def _act(name: str, groups: list[Tree], trigger: Optional[Tree] = None) -> Tree:
    return {
        "name": name,
        "ManeuverGroup": groups,
        "StartTrigger": trigger or _trigger([_time(0)]),
    }


def _end() -> Tree:
    return _act(
        "_EndCondition",
        [
            _group(
                "_End",
                ["ego"],
                [
                    _event("success", [_exit("exitSuccess")], _trigger([_time(30)])),
                    _event("failure", [_exit("exitFailure")], _trigger([_time(55)])),
                ],
            )
        ],
    )


def _story(name: str, acts: list[Tree]) -> Tree:
    return {"name": name, "Act": acts}


def _scenario(
    stories: list[Tree],
    parameters: tuple[tuple[str, str, str], ...] = (),
    entities: tuple[str, ...] = (),
) -> Tree:
    tree: Tree = copy.deepcopy(yaml.safe_load(_BASE.read_text()))
    root = tree["OpenSCENARIO"]
    root["ParameterDeclarations"] = {
        "ParameterDeclaration": [
            {"name": n, "parameterType": t, "value": v} for n, t, v in parameters
        ]
    }
    objects = root["Entities"]["ScenarioObject"]
    for name in entities:
        added = copy.deepcopy(objects[1])
        added["name"] = added["Vehicle"]["name"] = name
        objects.append(added)
    root["Storyboard"]["Story"] = stories
    return tree


# ---------------------------------------------------------------- storyboards


def later_action() -> Tree:
    """Conditions on an action, an event, a maneuver and an act that come
    later in the storyboard."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "e1",
                                        [_speed("first", 8)],
                                        _trigger([_state("later")]),
                                    ),
                                    _event(
                                        "e2",
                                        [_speed("second", 9)],
                                        _trigger(
                                            [_state("e3", "event")],
                                            [_state("m2", "maneuver", "endTransition")],
                                        ),
                                    ),
                                    _event(
                                        "e3",
                                        [_speed("later", 12)],
                                        _trigger([_time(3)]),
                                    ),
                                ],
                            )
                        ],
                    ),
                    _act(
                        "a2",
                        [
                            _group(
                                "m2",
                                ["npc"],
                                [
                                    _event(
                                        "e4",
                                        [_speed("fourth", 6)],
                                        _trigger([_state("s::a3", "act")]),
                                    )
                                ],
                            )
                        ],
                    ),
                    _act(
                        "a3",
                        [
                            _group(
                                "g3",
                                ["npc"],
                                [
                                    _event(
                                        "e5",
                                        [_speed("fifth", 7, "step")],
                                        _trigger([_time(9)]),
                                    )
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            )
        ]
    )


def later_act() -> Tree:
    """An act that starts once a later act runs."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "e1", [_speed("first", 8)], _trigger([_time(1)])
                                    )
                                ],
                            )
                        ],
                        _trigger([_state("s::a2", "act", "runningState")]),
                    ),
                    _act(
                        "a2",
                        [
                            _group(
                                "g2",
                                ["npc"],
                                [
                                    _event(
                                        "e2",
                                        [_speed("second", 9, "step")],
                                        _trigger([_time(2)]),
                                    )
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            )
        ]
    )


def later_entity() -> Tree:
    """An entity a later event adds, which events before it wait on and are
    placed against."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "e1",
                                        [_teleport_by("tp", "late")],
                                        _trigger([_state("add_late")]),
                                    )
                                ],
                            ),
                            _group(
                                "g2",
                                ["late"],
                                [
                                    _event(
                                        "e0",
                                        [_speed("late_speed", 10)],
                                        _trigger([_state("add_late")]),
                                    )
                                ],
                            ),
                            _group(
                                "g3",
                                ["ego"],
                                [
                                    _event(
                                        "e2",
                                        [_add("add_late", "late")],
                                        _trigger([_time(2)]),
                                    )
                                ],
                            ),
                            _group(
                                "g4",
                                ["npc"],
                                [
                                    _event(
                                        "e3",
                                        [_teleport_by("tp2", "late")],
                                        _trigger([_state("add_late")]),
                                    )
                                ],
                            ),
                        ],
                    ),
                    _end(),
                ],
            )
        ],
        entities=("late",),
    )


def chained_speeds() -> Tree:
    """SpeedActions waiting on one another, the one each waits on later."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "e3",
                                        [_speed("c", 4)],
                                        _trigger([_state("b", delay=1)]),
                                    ),
                                    _event(
                                        "e2", [_speed("b", 14)], _trigger([_state("a")])
                                    ),
                                    _event(
                                        "e1", [_speed("a", 10)], _trigger([_time(1)])
                                    ),
                                    _event(
                                        "e4",
                                        [_speed("d", 6, "step")],
                                        _trigger([_state("c")]),
                                    ),
                                    _event(
                                        "e5",
                                        [_speed("e", 8)],
                                        _trigger(
                                            [_state("d")],
                                            [_state("c", state="runningState")],
                                        ),
                                    ),
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            )
        ]
    )


def nested() -> Tree:
    """Two stories naming each other's acts, events and checks by path."""
    return _scenario(
        [
            _story(
                "s1",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "e1",
                                        [_speed("x1", 8)],
                                        _trigger(
                                            [_state("s2::a2::g2::g2::e2", "event")]
                                        ),
                                    )
                                ],
                            )
                        ],
                    ),
                    _act(
                        "a1b",
                        [
                            _group(
                                "g1b",
                                ["npc"],
                                [
                                    _event(
                                        "e1b",
                                        [_speed("x1b", 9)],
                                        _trigger([_state("s2::a2", "act")]),
                                    )
                                ],
                            )
                        ],
                        _trigger([_state("s2", "story", "runningState")]),
                    ),
                ],
            ),
            _story(
                "s2",
                [
                    _act(
                        "a2",
                        [
                            _group(
                                "g2",
                                ["npc"],
                                [
                                    _event(
                                        "e2",
                                        [_speed("x2", 11)],
                                        _trigger(
                                            [_state("s1::a1", "act", "endTransition")],
                                            [_time(4)],
                                        ),
                                    ),
                                    _event(
                                        "e2b", [_check("check")], _trigger([_time(5)])
                                    ),
                                ],
                            )
                        ],
                    ),
                    _act(
                        "a3",
                        [
                            _group(
                                "g3",
                                ["npc"],
                                [
                                    _event(
                                        "e3",
                                        [_speed("x3", 7)],
                                        _trigger([_state("e2b", "event")]),
                                    ),
                                    _event(
                                        "e3b",
                                        [_speed("x3b", 6)],
                                        _trigger([_state("g3", "maneuver")]),
                                    ),
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            ),
        ]
    )


def cycles() -> Tree:
    """Events waiting on each other: A and B on nothing else, C and D with
    a time for C, and E on itself or a time."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "A", [_speed("aa", 8)], _trigger([_state("bb")])
                                    ),
                                    _event(
                                        "B", [_speed("bb", 9)], _trigger([_state("aa")])
                                    ),
                                    _event(
                                        "C",
                                        [_speed("cc", 10)],
                                        _trigger([_state("dd")], [_time(2)]),
                                    ),
                                    _event(
                                        "D",
                                        [_speed("dd", 11)],
                                        _trigger([_state("cc")]),
                                    ),
                                    _event(
                                        "E",
                                        [_speed("ee", 12)],
                                        _trigger([_state("ee")], [_time(7)]),
                                    ),
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            )
        ]
    )


def act_that_never_starts() -> Tree:
    """An act that cannot start, whose scope then holds what follows it, and
    a later act that starts on an event of the act before it."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a0",
                        [
                            _group(
                                "g0",
                                ["npc"],
                                [_event("e0", [_speed("z0", 8)], _trigger([_time(1)]))],
                            )
                        ],
                        _trigger([_state("nothing")]),
                    ),
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "e1", [_speed("z1", 9)], _trigger([_time(2)])
                                    ),
                                    _event("c1", [_check("c")], _trigger([_time(3)])),
                                ],
                            )
                        ],
                    ),
                    _act(
                        "a2",
                        [
                            _group(
                                "g2",
                                ["npc"],
                                [
                                    _event(
                                        "e2",
                                        [_speed("z2", 7)],
                                        _trigger([_state("a0", "act")]),
                                    ),
                                    _event(
                                        "e3",
                                        [_speed("z3", 6)],
                                        _trigger([_state("e4", "event")]),
                                    ),
                                ],
                            )
                        ],
                    ),
                    _act(
                        "a3",
                        [
                            _group(
                                "g3",
                                ["npc"],
                                [
                                    _event(
                                        "e4",
                                        [_speed("z4", 5)],
                                        _trigger([_state("a2", "act")], [_time(9)]),
                                    )
                                ],
                            )
                        ],
                        _trigger([_state("e3", "event")], [_time(4)]),
                    ),
                    _end(),
                ],
            )
        ]
    )


def _three(first: Tree, second: Tree, third: Tree) -> Tree:
    """R, S and X in one maneuver (shapes the old passes got
    wrong)."""
    return _scenario(
        [
            _story(
                "s",
                [_act("a1", [_group("g1", ["npc"], [first, second, third])]), _end()],
            )
        ],
        parameters=(("flag", "boolean", "false"),),
    )


def stale_flag() -> Tree:
    """R waits on a flag S sets; S fires on X (later) or at 1 s."""
    return _three(
        _event("R", [_speed("r", 8)], _trigger([_flag("flag")], [_time(2)])),
        _event(
            "S",
            [_set_flag("set_flag", "flag")],
            _trigger([_state("x")], [_time(1)]),
        ),
        _event("X", [_speed("x", 12)], _trigger([_time(0.5)])),
    )


def stale_check() -> Tree:
    """R waits on check C; C is done on X (later) or at 1 s."""
    return _three(
        _event("R", [_speed("r", 8)], _trigger([_state("C", "event")], [_time(2)])),
        _event("C", [_check("check")], _trigger([_state("x")], [_time(1)])),
        _event("X", [_speed("x", 12)], _trigger([_time(0.5)])),
    )


def deep_chain() -> Tree:
    """Thirteen events, each waiting on the next, the last on a time."""
    events = [
        _event(f"k{i}", [_speed(f"k{i}", 5 + i % 7)], _trigger([_state(f"k{i + 1}")]))
        for i in range(12)
    ]
    events.append(_event("k12", [_speed("k12", 9)], _trigger([_time(1)])))
    return _scenario(
        [_story("s", [_act("a1", [_group("g1", ["npc"], events)]), _end()])]
    )


def shifting_ids() -> Tree:
    """Two actions named foo, the first waiting on a later one; E4 waits on
    the first."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "E1",
                                        [_speed("foo", 7, "step")],
                                        _trigger([_state("bar")]),
                                    ),
                                    _event(
                                        "E2", [_speed("foo", 12)], _trigger([_time(1)])
                                    ),
                                    _event(
                                        "E3",
                                        [_speed("bar", 9, "step")],
                                        _trigger([_time(0.5)]),
                                    ),
                                    _event(
                                        "E4",
                                        [_speed("baz", 5, "step")],
                                        _trigger([_state("E1", "event")]),
                                    ),
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            )
        ]
    )


def _one(events: list[Tree]) -> Tree:
    """*events* in one maneuver, with a flag."""
    return _scenario(
        [_story("s", [_act("a1", [_group("g1", ["npc"], events)]), _end()])],
        parameters=(("flag", "boolean", "false"),),
    )


def waits_on_itself() -> Tree:
    """Check C waits on a flag S sets, and S on C or 2 s; R on the flag."""
    return _one(
        [
            _event("C", [_check("check")], _trigger([_flag("flag")])),
            _event(
                "S",
                [_set_flag("set_flag", "flag")],
                _trigger([_state("C", "event")], [_time(2)]),
            ),
            _event("R", [_speed("r", 8)], _trigger([_flag("flag")])),
        ]
    )


def two_setters() -> Tree:
    """As :func:`waits_on_itself`, with a second setter at 5 s."""
    return _one(
        [
            _event("C", [_check("check")], _trigger([_flag("flag")])),
            _event(
                "S1",
                [_set_flag("set_1", "flag")],
                _trigger([_state("C", "event")], [_time(10)]),
            ),
            _event("S2", [_set_flag("set_2", "flag")], _trigger([_time(5)])),
            _event("R", [_speed("r", 8)], _trigger([_flag("flag")])),
        ]
    )


def held_while_learning() -> Tree:
    """R waits on a flag S sets on X (later) or at 1 s, on one T sets at 2 s
    or once it is set, or on 3 s."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "R",
                                        [_speed("r", 8)],
                                        _trigger(
                                            [_flag("flag")],
                                            [_flag("other")],
                                            [_time(3)],
                                        ),
                                    ),
                                    _event(
                                        "S",
                                        [_set_flag("set_flag", "flag")],
                                        _trigger([_state("x")], [_time(1)]),
                                    ),
                                    _event(
                                        "T",
                                        [_set_flag("set_other", "other")],
                                        _trigger([_time(2)], [_flag("other")]),
                                    ),
                                    _event(
                                        "X", [_speed("x", 12)], _trigger([_time(0.5)])
                                    ),
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            )
        ],
        parameters=(("flag", "boolean", "false"), ("other", "boolean", "false")),
    )


def comes_and_goes() -> Tree:
    """X waits on maneuver M running; M ends with check C, which waits on
    X: whether M is running comes and goes from pass to pass."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "X",
                                ["npc"],
                                [
                                    _event(
                                        "ex",
                                        [_speed("x", 8)],
                                        _trigger(
                                            [_state("M", "maneuver", "runningState")]
                                        ),
                                    )
                                ],
                            ),
                            _group(
                                "M",
                                ["npc"],
                                [
                                    _event(
                                        "ea", [_speed("a", 9)], _trigger([_time(1)])
                                    ),
                                    _event(
                                        "ec", [_check("c")], _trigger([_state("x")])
                                    ),
                                ],
                            ),
                        ],
                    ),
                    _end(),
                ],
            )
        ]
    )


def added_twice() -> Tree:
    """An entity added by an event that never starts and by one at 2 s;
    npc placed from it once it is added."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g0",
                                ["ego"],
                                [
                                    _event(
                                        "n0",
                                        [_add("add0", "late")],
                                        _trigger([_state("nothing")]),
                                    )
                                ],
                            ),
                            _group(
                                "g1",
                                ["ego"],
                                [
                                    _event(
                                        "n1",
                                        [_add("add1", "late")],
                                        _trigger([_time(2)]),
                                    )
                                ],
                            ),
                            _group(
                                "g2",
                                ["npc"],
                                [
                                    _event(
                                        "n2",
                                        [_teleport_by("tp", "late")],
                                        _trigger([_state("add1")]),
                                    )
                                ],
                            ),
                        ],
                    ),
                    _end(),
                ],
            )
        ],
        entities=("late",),
    )


def placed_from_one_never_added() -> Tree:
    """npc placed from an entity whose adding event waits on an action
    that waits on that event."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g0",
                                ["ego"],
                                [
                                    _event(
                                        "n0",
                                        [_add("add0", "late")],
                                        _trigger([_state("later_one")]),
                                    )
                                ],
                            ),
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "n1",
                                        [_teleport_by("tp", "late")],
                                        _trigger([_time(3)]),
                                    )
                                ],
                            ),
                            _group(
                                "g2",
                                ["npc"],
                                [
                                    _event(
                                        "n2",
                                        [_speed("later_one", 9)],
                                        _trigger([_state("n0", "event")]),
                                    )
                                ],
                            ),
                        ],
                    ),
                    _end(),
                ],
            )
        ],
        entities=("late",),
    )


def _lane_change(name: str, lane: int) -> Tree:
    return {
        "name": name,
        "PrivateAction": {
            "LateralAction": {
                "LaneChangeAction": {
                    "LaneChangeActionDynamics": {
                        "dynamicsDimension": "time",
                        "dynamicsShape": "cubic",
                        "value": 3,
                    },
                    "LaneChangeTarget": {"AbsoluteTargetLane": {"value": str(lane)}},
                }
            }
        },
    }


def lane_changes() -> Tree:
    """Lane changes to absolute lanes, one on a later action or at 2 s,
    one on nothing or at 6 s."""
    return _scenario(
        [
            _story(
                "s",
                [
                    _act(
                        "a1",
                        [
                            _group(
                                "g1",
                                ["npc"],
                                [
                                    _event(
                                        "lc",
                                        [_lane_change("lc", 182)],
                                        _trigger([_state("later")], [_time(2)]),
                                    ),
                                    _event(
                                        "lc2",
                                        [_lane_change("lc2", 183)],
                                        _trigger([_state("nothing")], [_time(6)]),
                                    ),
                                    _event(
                                        "l", [_speed("later", 9)], _trigger([_time(1)])
                                    ),
                                ],
                            )
                        ],
                    ),
                    _end(),
                ],
            )
        ]
    )


# ---------------------------------------------------------------- reading the result


def _convert(tree: Tree) -> Conversion:
    source = read_text(yaml.safe_dump(tree), "scenario.yaml")
    conversions = convert_source(source, map_files=NISHISHINJUKU)
    assert len(conversions) == 1
    return conversions[0]


def _shape(node: Any) -> str:
    """A condition, short: ``time>2``, ``state(npc_x,completeState)``,
    ``speed(npc>=11.64)``, ``type(children)``."""
    if node is None:
        return "-"
    p = node.params
    if node.type == "elapsed_time":
        return f"time>{p['duration_seconds']:g}"
    if node.type == "action_state":
        return f"state({p['action']},{p['state']})"
    if node.type == "speed":
        rule = {"greater_than_or_equal": ">=", "less_than_or_equal": "<="}[p["rule"]]
        return f"speed({p['entity']}{rule}{p['value']:g})"
    return f"{node.type}({','.join(_shape(c) for c in node.children)})"


def _summary(c: Conversion) -> list[str]:
    """The story's speeds, placements and lane changes and their triggers,
    the assertions, and what is not an info the conversion said."""
    d = c.document
    out = [
        f"{a.id}: {_shape(a.trigger)}"
        if a.type != "lane_change"
        else f"{a.id} ({a.params['direction']}): {_shape(a.trigger)}"
        for a in d.actions
        if a.type == "set_speed"
        and a.phase == "pre_tick"
        or a.type in ("teleport", "spawn", "lane_change")
    ]
    out += [f"pass: {_shape(x)}" for x in d.assertions.pass_conditions]
    out += [f"fail: {_shape(x)}" for x in d.assertions.fail_conditions]
    out += [
        f"{x.severity} {x.path.rsplit('/', 2)[-2:]}: {x.message}"
        for x in c.diagnostics
        if x.severity != "info"
    ]
    return out


def _speed_end(action: str, low: float, high: float) -> str:
    """When SpeedAction *action* of npc is done, as ssv2 holds it."""
    return (
        f"sticky(all(not(state({action},standbyState)),"
        f"speed(npc>={low:g}),speed(npc<={high:g})))"
    )


# ---------------------------------------------------------------- as before

#: What the old passes made of each storyboard (its summary,
#: :func:`_summary`) that converts as it did: the ones they settled on, and
#: three they did not (``waits_on_itself``, ``comes_and_goes``,
#: ``added_twice``), kept as they were.
AS_BEFORE: dict[str, tuple[Callable[[], Tree], list[str]]] = {
    "later_action": (
        later_action,
        [
            "npc_first: sticky(all(not(state(npc_later,standbyState)),speed(npc>=11.64),speed(npc<=12.36)))",
            "npc_second: any(sticky(all(not(state(npc_later,standbyState)),speed(npc>=11.64),speed(npc<=12.36))),state(npc_fourth,endTransition))",
            "npc_later: time>3",
            "npc_fourth: state(npc_fifth,completeState)",
            "npc_fifth: time>9",
            "pass: time>30",
            "fail: time>55",
        ],
    ),
    "later_act": (
        later_act,
        [
            "npc_first: all(sticky(state(npc_second,runningState)),time>1)",
            "npc_second: time>2",
            "pass: time>30",
            "fail: time>55",
        ],
    ),
    "later_entity": (
        later_entity,
        [
            "npc_tp: state(late_add_late,completeState)",
            "late_late_speed: state(late_add_late,completeState)",
            "late_add_late: time>2",
            "npc_tp2: state(late_add_late,completeState)",
            "late_added_speed: state(late_add_late,completeState)",
            "pass: time>30",
            "fail: time>55",
        ],
    ),
    "chained_speeds": (
        chained_speeds,
        [
            "npc_c: persistent(sticky(all(not(state(npc_b,standbyState)),speed(npc>=13.58),speed(npc<=14.42))))",
            "npc_b: sticky(all(not(state(npc_a,standbyState)),speed(npc>=9.7),speed(npc<=10.3)))",
            "npc_a: time>1",
            "npc_d: sticky(all(not(state(npc_c,standbyState)),speed(npc>=3.86111),speed(npc<=4.13889)))",
            "npc_e: any(state(npc_d,completeState),state(npc_c,runningState))",
            "pass: time>30",
            "fail: time>55",
            "warning ['ConditionGroup[0]', 'Condition[]']: delayed 1 s: read as having held for 1 s, which is the same only for a condition that stays true once true",
        ],
    ),
    "nested": (
        nested,
        [
            "npc_x1: sticky(all(not(state(npc_x2,standbyState)),speed(npc>=10.67),speed(npc<=11.33)))",
            "npc_x2: any(state(npc_x1,endTransition),time>4)",
            "npc_x3: sticky(time>5)",
            "npc_x3b: all(sticky(all(not(state(npc_x3,standbyState)),speed(npc>=6.79),speed(npc<=7.21))),sticky(all(not(state(npc_x3b,standbyState)),speed(npc>=5.82),speed(npc<=6.18))))",
            "pass: time>30",
            "fail: time>55",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the runningState of story 's2', a check that runs no command",
            "error ['Story[s1]', 'Act[a1b]']: the act cannot start in the document; left out",
            "error ['document', 'actions[9].trigger.children[1].children[0].children[0].children[0].action']: Action state waits on the action it triggers, which can never fire.",
            "warning ['document', 'actions[6].trigger']: Triggers refer to each other in a cycle: npc_x1 -> npc_x2 -> npc_x1. Not every link is needed -- one sits under an Any with another way to hold, or a Not that holds while its child is pending, or waits for Standby -- so the cycle need not keep 'npc_x1', 'npc_x2' from firing, but none of them can be drawn after everything it waits on.",
        ],
    ),
    "cycles": (
        cycles,
        [
            "npc_cc: any(sticky(all(not(state(npc_dd,standbyState)),speed(npc>=10.67),speed(npc<=11.33))),time>2)",
            "npc_dd: sticky(all(not(state(npc_cc,standbyState)),speed(npc>=9.7),speed(npc<=10.3)))",
            "npc_ee: any(sticky(all(not(state(npc_ee,standbyState)),speed(npc>=11.64),speed(npc<=12.36))),time>7)",
            "pass: time>30",
            "fail: time>55",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the state of action 'bb', which the document has no action for",
            "error ['Maneuver[g1]', 'Event[A]']: the event cannot start in the document; left out",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the state of action 'aa', which the document has no action for",
            "error ['Maneuver[g1]', 'Event[B]']: the event cannot start in the document; left out",
            "error ['document', 'actions[8].trigger.children[0].children[0].children[0].children[0].action']: Action state waits on the action it triggers, which can never fire.",
            "warning ['document', 'actions[6].trigger']: Triggers refer to each other in a cycle: npc_cc -> npc_dd -> npc_cc. Not every link is needed -- one sits under an Any with another way to hold, or a Not that holds while its child is pending, or waits for Standby -- so the cycle need not keep 'npc_cc', 'npc_dd' from firing, but none of them can be drawn after everything it waits on.",
        ],
    ),
    "act_that_never_starts": (
        act_that_never_starts,
        [
            "npc_z1: time>2",
            "npc_z2: all(sticky(all(not(state(npc_z1,standbyState)),speed(npc>=8.73),speed(npc<=9.27))),sticky(all(not(state(npc_z2,standbyState)),speed(npc>=6.79),speed(npc<=7.21))),sticky(all(not(state(npc_z3,standbyState)),speed(npc>=5.82),speed(npc<=6.18))),sticky(all(not(state(npc_z4,standbyState)),speed(npc>=4.85),speed(npc<=5.15))),sticky(time>3))",
            "npc_z3: sticky(all(not(state(npc_z4,standbyState)),speed(npc>=4.85),speed(npc<=5.15)))",
            "npc_z4: all(sticky(any(sticky(all(not(state(npc_z3,standbyState)),speed(npc>=5.82),speed(npc<=6.18))),time>4)),any(all(sticky(all(sticky(any(sticky(all(not(state(npc_z3,standbyState)),speed(npc>=5.82),speed(npc<=6.18))),time>4)),all(not(state(npc_z2,standbyState)),speed(npc>=6.79),speed(npc<=7.21)))),sticky(all(sticky(any(sticky(all(not(state(npc_z3,standbyState)),speed(npc>=5.82),speed(npc<=6.18))),time>4)),all(not(state(npc_z3,standbyState)),speed(npc>=5.82),speed(npc<=6.18))))),time>9))",
            "pass: time>30",
            "fail: time>55",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the state of action 'nothing', which the document has no action for",
            "error ['Story[s]', 'Act[a0]']: the act cannot start in the document; left out",
            "error ['document', 'actions[7].trigger.children[1].children[0].children[0].children[0].action']: Action state waits on the action it triggers, which can never fire.",
            "warning ['document', 'actions[7].trigger']: Triggers refer to each other in a cycle: npc_z2 -> npc_z3 -> npc_z4 -> npc_z2. Not every link is needed -- one sits under an Any with another way to hold, or a Not that holds while its child is pending, or waits for Standby -- so the cycle need not keep 'npc_z2', 'npc_z3', 'npc_z4' from firing, but none of them can be drawn after everything it waits on.",
        ],
    ),
    "two_setters": (
        two_setters,
        [
            "npc_r: any(sticky(any(sticky(any(sticky(time>10),sticky(time>5))),time>10)),sticky(time>5))",
            "pass: time>30",
            "fail: time>55",
        ],
    ),
    "lane_changes": (
        lane_changes,
        [
            "npc_lc (left): any(sticky(all(not(state(npc_later,standbyState)),speed(npc>=8.73),speed(npc<=9.27))),time>2)",
            "npc_lc2 (right): time>6",
            "npc_later: time>1",
            "pass: time>30",
            "fail: time>55",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the state of action 'nothing', which the document has no action for",
        ],
    ),
    "waits_on_itself": (
        waits_on_itself,
        [
            "npc_r: sticky(any(sticky(sticky(time>2)),time>2))",
            "pass: time>30",
            "fail: time>55",
        ],
    ),
    "comes_and_goes": (
        comes_and_goes,
        [
            "npc_a: time>1",
            "pass: time>30",
            "fail: time>55",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the runningState of maneuver 'M', a check that runs no command",
            "error ['Maneuver[X]', 'Event[ex]']: the event cannot start in the document; left out",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the state of action 'x', which the document has no action for",
            "error ['Maneuver[M]', 'Event[ec]']: the event cannot start in the document; left out",
        ],
    ),
    "added_twice": (
        added_twice,
        [
            "late_add1: time>2",
            "npc_tp: state(late_add1,completeState)",
            "late_added_speed: state(late_add1,completeState)",
            "pass: time>30",
            "fail: time>55",
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the state of action 'nothing', which the document has no action for",
            "error ['Maneuver[g0]', 'Event[n0]']: the event cannot start in the document; left out",
        ],
    ),
}


@pytest.mark.parametrize("name", sorted(AS_BEFORE))
def test_a_storyboard_converts_as_it_did(name: str) -> None:
    build, summary = AS_BEFORE[name]
    assert _summary(_convert(build())) == summary


def test_references_that_only_name_each_other_are_left_out() -> None:
    # A and B wait only on each other: neither is made.  C waits on D or a
    # time, D on C: both are, each waiting on the other.
    said = _summary(_convert(cycles()))
    assert not any(line.startswith(("npc_aa", "npc_bb")) for line in said)
    assert (
        "error ['Maneuver[g1]', 'Event[A]']: the event cannot start in the document; left out"
        in said
    )
    assert any(line.startswith("npc_cc: any(") for line in said)


# ---------------------------------------------------------------- corrected


def test_a_flag_reads_the_trigger_of_the_event_that_sets_it_as_it_is() -> None:
    # The old passes settled after two, comparing only which flags are set,
    # so R read S's trigger from the first pass, before X was known:
    # any(sticky(time>1),time>2) -- waiting on S's 1 s alone, while S itself
    # fires on X too.
    said = _summary(_convert(stale_flag()))
    fired = f"sticky(any({_speed_end('npc_x', 11.64, 12.36)},time>1))"
    assert f"npc_r: any({fired},time>2)" in said


def test_a_check_is_done_by_its_trigger_as_it_is() -> None:
    # The same for a check: R read check C's done from the first pass, before
    # X was known, any(sticky(time>1),time>2), where C is done on X too.
    said = _summary(_convert(stale_check()))
    done = f"sticky(any({_speed_end('npc_x', 11.64, 12.36)},time>1))"
    assert f"npc_r: any({done},time>2)" in said


def test_a_chain_longer_than_eight_links_is_made() -> None:
    # Each event waits on the next: the passes learn one link each, and the
    # old ones stopped after eight, so they left k0..k3 out ("the event
    # cannot start in the document") though every one of them can start.
    said = _summary(_convert(deep_chain()))
    assert [line.split(":")[0] for line in said if line.startswith("npc_")] == [
        f"npc_k{i}" for i in range(13)
    ]
    assert "npc_k0: " + _speed_end("npc_k1", 5.82, 6.18) in said
    assert not [line for line in said if line.startswith("error")]


def test_a_speed_end_is_the_action_s_own() -> None:
    # E1's SpeedAction is a step: it is complete once it runs.  The old
    # passes made the first without E1 (it waits on bar, later), so E2's ramp
    # to 12 m/s was npc_foo there, and the speed end kept for that id stayed
    # once E1 took the id: E4 waited for npc_foo (E1, to 7 m/s) to reach
    # 12 m/s, sticky(all(not(state(npc_foo,standbyState)),speed(npc>=11.64),
    # speed(npc<=12.36))).
    said = _summary(_convert(shifting_ids()))
    assert "npc_baz: state(npc_foo,completeState)" in said
    assert "npc_foo_2: time>1" in said


def test_a_flag_that_waits_on_itself_is_held_while_another_is_learned() -> None:
    # $other's setter waits on $other: each pass reads it a level deeper, so
    # it is kept as the pass that learned the ids read it, sticky(time>2), as
    # the old passes made it, while $flag takes the pass more that X needs.
    # The old passes read $flag's setter as sticky(time>1).
    said = _summary(_convert(held_while_learning()))
    fired = f"sticky(any({_speed_end('npc_x', 11.64, 12.36)},time>1))"
    assert said[0] == f"npc_r: any({fired},sticky(time>2),time>3)"


def test_the_passes_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """A storyboard that never settles takes the passes the old ones did,
    and a chain a pass a link."""
    translation = sys.modules["autoware_carla_scenario.ssv2.convert"]._Translation
    passes = [0]
    once = translation._translate_once

    def counted(self: Any) -> None:
        passes[0] += 1
        once(self)

    monkeypatch.setattr(translation, "_translate_once", counted)
    for build, expected in (
        # Two passes learn the ids; the check and the flag wait on each
        # other, so the third is the second again (as before).
        (waits_on_itself, 3),
        # Eight passes, then what the eighth learned again (as before).
        (comes_and_goes, 9),
        # One more than before: the second learns the flag's trigger.
        (stale_flag, 3),
        # A pass a link, then one that learns nothing new (the old passes
        # stopped at eight, and the eighth's learning again).
        (deep_chain, 14),
    ):
        passes[0] = 0
        _convert(build())
        assert passes[0] == expected, build.__name__


# ---------------------------------------------------------------- too deep


def forward_checks(links: int) -> Tree:
    """Checks c0..c<links>, each waiting on the next, the last at 1 s; R on
    c0."""
    events = [
        _event(f"c{i}", [_check(f"c{i}")], _trigger([_state(f"c{i + 1}", "event")]))
        for i in range(links)
    ]
    events.append(_event(f"c{links}", [_check(f"c{links}")], _trigger([_time(1)])))
    events.append(_event("R", [_speed("r", 8)], _trigger([_state("c0", "event")])))
    return _one(events)


def backward_checks(links: int) -> Tree:
    """Checks c0..c<links>, each waiting on the one before, the first at
    1 s; R on the last."""
    events = [_event("c0", [_check("c0")], _trigger([_time(1)]))]
    events += [
        _event(f"c{i}", [_check(f"c{i}")], _trigger([_state(f"c{i - 1}", "event")]))
        for i in range(1, links + 1)
    ]
    events.append(
        _event("R", [_speed("r", 8)], _trigger([_state(f"c{links}", "event")]))
    )
    return _one(events)


@pytest.fixture
def shallow_stack() -> Any:
    """A recursion limit of 500, so that a chain reaches the depth the
    importer carries in fewer links (at the default, 58 links of checks
    nest 121 deep)."""
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(500)
    yield
    sys.setrecursionlimit(limit)


@pytest.mark.parametrize(
    "build, links",
    [(forward_checks, 25), (forward_checks, 30), (backward_checks, 25)],
)
@pytest.mark.usefixtures("shallow_stack")
def test_a_chain_of_checks_too_deep_to_carry_is_cut(
    build: Callable[[int], Tree], links: int
) -> None:
    # Each check's trigger holds the one it waits on, two levels deeper a
    # link: copying it once ran out of stack (RecursionError), for ten links
    # of checks at the default limit -- backward ones, and forward ones once
    # the passes learned the whole chain.  The condition group is left out
    # once it nests deeper than the stack allows (50 at a limit of 500), and
    # the events that wait on it with it.
    said = _summary(_convert(build(links)))
    cut = [line for line in said if "conditions deep" in line]
    assert cut, said
    assert all(
        line.startswith(
            "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the state of event 'c"
        )
        and line.endswith("a check whose trigger nests more than 50 conditions deep")
        for line in cut
    )
    assert (
        "error ['Maneuver[g1]', 'Event[R]']: the event cannot start in the document; left out"
        in said
    )
    assert not any(line.startswith("npc_r:") for line in said)


# ---------------------------------------------------------------- long chains


def _converter() -> Any:
    return sys.modules["autoware_carla_scenario.ssv2.convert"]


def forward_flags(links: int) -> Tree:
    """Flags f0..f<links>, each set once the next is, the last at 1 s; R on
    f0."""
    events = [
        _event(f"S{i}", [_set_flag(f"set{i}", f"f{i}")], _trigger([_flag(f"f{i + 1}")]))
        for i in range(links)
    ]
    events.append(
        _event(
            f"S{links}", [_set_flag(f"set{links}", f"f{links}")], _trigger([_time(1)])
        )
    )
    events.append(_event("R", [_speed("r", 8)], _trigger([_flag("f0")])))
    return _chain(events, links)


def flags_and_checks(links: int) -> Tree:
    """Check c<i> waits on flag f<i>, which is set once check c<i + 1> is
    done; f<links> is set at 1 s; R waits on c0."""
    events = []
    for i in range(links):
        events.append(_event(f"c{i}", [_check(f"c{i}")], _trigger([_flag(f"f{i}")])))
        events.append(
            _event(
                f"S{i}",
                [_set_flag(f"set{i}", f"f{i}")],
                _trigger([_state(f"c{i + 1}", "event")]),
            )
        )
    events.append(
        _event(f"c{links}", [_check(f"c{links}")], _trigger([_flag(f"f{links}")]))
    )
    events.append(
        _event(
            f"S{links}", [_set_flag(f"set{links}", f"f{links}")], _trigger([_time(1)])
        )
    )
    events.append(_event("R", [_speed("r", 8)], _trigger([_state("c0", "event")])))
    return _chain(events, links)


def rising_checks(links: int) -> Tree:
    """:func:`forward_checks`, each waiting on the next's rising edge."""
    tree = forward_checks(links)
    for story in tree["OpenSCENARIO"]["Storyboard"]["Story"]:
        for act in story["Act"]:
            for group in act["ManeuverGroup"]:
                for maneuver in group["Maneuver"]:
                    for event in maneuver["Event"]:
                        for g in event["StartTrigger"]["ConditionGroup"]:
                            for c in g["Condition"]:
                                if "StoryboardElementStateCondition" in c.get(
                                    "ByValueCondition", {}
                                ):
                                    c["conditionEdge"] = "rising"
    return tree


def _chain(events: list[Tree], links: int) -> Tree:
    return _scenario(
        [_story("s", [_act("a1", [_group("g1", ["npc"], events)]), _end()])],
        parameters=tuple((f"f{i}", "boolean", "false") for i in range(links + 1)),
    )


def _timed(tree: Tree) -> tuple[list[str], float]:
    _convert(later_act())  # the map, read once for the process
    start = time.perf_counter()
    said = _summary(_convert(tree))
    return said, time.perf_counter() - start


@pytest.mark.parametrize("build", [forward_checks, forward_flags, flags_and_checks])
def test_a_long_forward_chain_converts_in_time(build: Callable[[int], Tree]) -> None:
    # Each link latches the trigger it waits on after its act's start, which
    # was copied into each sticky there: twice as large a link, and twice as
    # long to convert -- 10 links of flags and checks took 125 s
    # (#4687); an edge copied it twice more, and five links of checks on
    # their rising edges took over a minute.  A condition shared is now read
    # once.
    said, seconds = _timed(build(65))
    assert seconds < 10, seconds
    assert any(line.endswith("nests more than 121 conditions deep") for line in said)
    assert (
        "error ['Maneuver[g1]', 'Event[R]']: the event cannot start in the document; left out"
        in said
    )


def test_a_long_chain_on_edges_is_too_large_to_write() -> None:
    # An edge writes what it is of twice, so size ends this one, not depth.
    said, seconds = _timed(rising_checks(20))
    assert seconds < 10, seconds
    assert any("more than 200000" in line for line in said)


@pytest.mark.parametrize("links", [9, 10, 40])
@pytest.mark.parametrize("build", [forward_checks, backward_checks, forward_flags])
def test_a_chain_the_guard_carries_converts_in_time(
    build: Callable[[int], Tree], links: int
) -> None:
    # Nine links of checks took 50 s (#4687), and ten were cut as too deep,
    # what the written trigger drops counted in (#4702).
    said, seconds = _timed(build(links))
    assert seconds < 10, seconds
    assert "npc_r: " + "sticky(" * (links + 1) + "time>1" + ")" * (links + 1) in said
    assert not [line for line in said if line.startswith("error")]


@pytest.mark.parametrize("act_at", [0, 5])
def test_what_is_kept_simplified_is_written_as_it_was(act_at: int) -> None:
    # A latch of nothing still latches from the start of the act that waits
    # on it: dropped early, the act's start would be lost from it.
    convert = _converter()
    nothing = convert._node("sticky", [convert._node("always_true")])
    late = convert._node("elapsed_time", rule="greater_than", duration_seconds=2.0)
    start = convert._node(
        "elapsed_time", rule="greater_than", duration_seconds=float(act_at)
    )
    started = convert._node("sticky", [start])
    for waited in (
        nothing,
        convert._node("not", [nothing]),
        convert._node("any", [nothing, late]),
        convert._node("sticky", [convert._node("all", [nothing, late])]),
    ):
        kept = convert._simplify(waited, keep_latches=True)
        assert kept is not None
        known: dict[str, int] = {}
        shapes = [
            convert._shape(
                convert._simplify(convert._latched_after(n, started))
                or convert._node("always_true"),
                {},
                known,
            )
            for n in (waited, kept)
        ]
        assert shapes[0] == shapes[1]


def test_a_condition_shared_is_read_once() -> None:
    # all(x, x) a hundred times over: 2**100 leaves as a tree.
    convert = _converter()
    node = convert._node("elapsed_time", rule="greater_than", duration_seconds=1.0)
    for _ in range(100):
        node = convert._node("all", [node, node])
    assert convert._depth(node) == 101
    started = convert._node(
        "sticky",
        [convert._node("elapsed_time", rule="greater_than", duration_seconds=3.0)],
    )
    # Numbers only: a node in an assertion would be written out.
    latched = convert._latched_after(convert._node("sticky", [node]), started)
    assert convert._depth(latched) == 103
    simplified = convert._simplify(latched)
    assert convert._depth(simplified) == 103
    always = convert._node("sticky", [convert._node("always_true")])
    unchanged = convert._latched_after(latched, always)
    assert convert._depth(unchanged) == 103
    known: dict[str, int] = {}
    again = convert._node("elapsed_time", rule="greater_than", duration_seconds=1.0)
    other = convert._node("elapsed_time", rule="greater_than", duration_seconds=2.0)
    for _ in range(100):
        again = convert._node("all", [again, again])
        other = convert._node("all", [other, other])
    shape = convert._shape(node, {}, known)
    assert convert._shape(again, {}, known) == shape
    assert convert._shape(other, {}, known) != shape


@pytest.mark.parametrize(
    "limit, deepest", [(1000, 121), (500, 50), (206, 8), (160, 8), (120, 8)]
)
def test_the_depth_carried_has_a_floor(
    monkeypatch: pytest.MonkeyPatch, limit: int, deepest: int
) -> None:
    # (limit - 150) // 7 was 1 at a recursion limit of 160, and less than
    # none below 150.
    monkeypatch.setattr(sys, "getrecursionlimit", lambda: limit)
    assert _converter()._deepest() == deepest


def test_a_check_is_read_at_a_low_recursion_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A check on a time is four deep: at a limit of 160 it was refused, as
    # nesting more than one condition deep.
    tree = _one(
        [
            _event("C", [_check("check")], _trigger([_time(1)])),
            _event("R", [_speed("r", 8)], _trigger([_state("C", "event")])),
        ]
    )
    _convert(later_act())
    monkeypatch.setattr(sys, "getrecursionlimit", lambda: 160)
    said = _summary(_convert(tree))
    assert "npc_r: sticky(time>1)" in said
    assert not [line for line in said if line.startswith("error")]


def test_the_reads_of_a_check_are_its_element_s(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two maneuvers at one path: the second's checks are not the path's
    # (the first's list is), and what they read is not the path's either.
    # The reads were kept by each list's id(), which a later list can take
    # once the second's is freed.
    tree = _one(
        [_event("C1", [_check("c1")], _trigger([_time(1)]))],
    )
    group = tree["OpenSCENARIO"]["Storyboard"]["Story"][0]["Act"][0]["ManeuverGroup"][0]
    group["Maneuver"].append(
        {
            "name": "g1",
            "Event": [
                _event("C2", [_check("c2")], _trigger([_flag("flag")])),
                _event("S", [_set_flag("set_flag", "flag")], _trigger([_time(2)])),
            ],
        }
    )
    translation = _converter()._Translation
    reads: list[dict[Any, Any]] = []
    content = translation._content

    def kept(self: Any) -> Any:
        reads.append(dict(self._done_reads))
        return content(self)

    monkeypatch.setattr(translation, "_content", kept)
    _convert(tree)
    last = reads[-1]
    assert last[("maneuver", "g1")] == set()
    assert last[("maneuver", "s::a1::g1::g1")] == set()
    assert last[("event", "C2")] == {("flag", "flag")}
    assert all(len(key) == 2 for key in last)


# ---------------------------------------------------------------- too large


def _waits(tree: Tree) -> list[list[Tree]]:
    """The conditions of each condition group of *tree*'s events, in place."""
    out = []
    for story in tree["OpenSCENARIO"]["Storyboard"]["Story"]:
        for act in story["Act"]:
            for group in act["ManeuverGroup"]:
                for maneuver in group["Maneuver"]:
                    for event in maneuver["Event"]:
                        for g in event["StartTrigger"]["ConditionGroup"]:
                            out.append(g["Condition"])
    return out


def _waiting(c: Tree) -> bool:
    value = c.get("ByValueCondition", {})
    return "StoryboardElementStateCondition" in value or "ParameterCondition" in value


def widened(tree: Tree, width: int) -> Tree:
    """*tree*, each condition on a check or a flag *width* times over: the
    trigger that waits on it is *width* times as large written out."""
    for conditions in _waits(tree):
        conditions[:] = [
            copy.deepcopy(c)
            for c in conditions
            for _ in range(width if _waiting(c) else 1)
        ]
    return tree


def on_edge(tree: Tree, edge: str) -> Tree:
    """*tree*, each condition on a check or a flag on its *edge*."""
    for conditions in _waits(tree):
        for c in conditions:
            if _waiting(c):
                c["conditionEdge"] = edge
    return tree


def _then_exit(tree: Tree) -> Tree:
    """*tree* with R ending the run with success instead of setting a speed."""
    for story in tree["OpenSCENARIO"]["Storyboard"]["Story"]:
        for act in story["Act"]:
            for group in act["ManeuverGroup"]:
                for maneuver in group["Maneuver"]:
                    for event in maneuver["Event"]:
                        if event["name"] == "R":
                            event["Action"] = [_exit("exitSuccess")]
    return tree


def _stopped_by_c0(tree: Tree) -> Tree:
    """*tree*, whose storyboard stops once check c0 is done."""
    tree["OpenSCENARIO"]["Storyboard"]["StopTrigger"] = _trigger(
        [_state("c0", "event")]
    )
    return tree


@pytest.mark.parametrize(
    "build, said",
    [
        # Five conditions on each next check: five times as large a link,
        # 4.9 million conditions in R's trigger.
        (
            lambda: widened(forward_checks(8), 5),
            "error ['Event[R]', 'Action[r]']: left out: a trigger written out as "
            "4882811 conditions, more than 200000",
        ),
        # Three conditions on each next check's rising or falling edge:
        # twelve times as large a link.
        (
            lambda: widened(on_edge(forward_checks(5), "risingOrFalling"), 3),
            "error ['Event[R]', 'Action[r]']: left out: a trigger written out as "
            "12215386 conditions, more than 200000",
        ),
        (
            lambda: _then_exit(
                widened(on_edge(forward_checks(5), "risingOrFalling"), 3)
            ),
            "error ['Event[R]', 'Action[]']: left out: a trigger written out as "
            "12215386 conditions, more than 200000",
        ),
        (
            lambda: _stopped_by_c0(widened(forward_checks(8), 5)),
            "error ['Storyboard', 'StopTrigger']: the storyboard's stop trigger is "
            "left out: written out as 2441405 conditions, more than 200000",
        ),
    ],
)
def test_a_trigger_too_large_to_write_is_left_out_in_time(
    build: Callable[[], Tree], said: str
) -> None:
    # The depth guard carries these, but the document writes a shared
    # condition out wherever it is: writing it ran out of memory (a
    # MemoryError, or a PanicException in pydantic's dump), or took the
    # machine's (#4702).
    tree = build()
    _convert(later_act())  # the map, read once for the process
    tracemalloc.start()
    start = time.perf_counter()
    try:
        conversion = _convert(tree)
        seconds = time.perf_counter() - start
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    _names_only_what_it_writes(conversion)
    lines = _summary(conversion)
    assert seconds < 10, seconds
    assert peak < 300e6, peak
    assert said in lines, lines
    assert not any(line.startswith(("npc_r:", "pass: sticky")) for line in lines)


def _written(trigger: Any) -> int:
    return 1 + sum(_written(c) for c in trigger.children)


def test_a_trigger_up_to_the_limit_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    # Two conditions on each next check: R's trigger is 2045 conditions
    # written out.  At that limit it is written as it was; one below, it is
    # left out.
    tree = widened(forward_checks(8), 2)
    before = _convert(tree)
    (r,) = [a for a in before.document.actions if a.id == "npc_r"]
    written = _written(r.trigger)
    assert written == 2045
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST", written)
    at = _convert(tree)
    assert dump_document_yaml(at.document) == dump_document_yaml(before.document)
    assert _summary(at) == _summary(before)
    monkeypatch.setattr(convert, "_LARGEST", written - 1)
    said = _summary(_convert(tree))
    assert not any(line.startswith("npc_r:") for line in said)
    assert any(line.endswith(f"conditions, more than {written - 1}") for line in said)


def test_a_trigger_s_size_counts_what_it_shares_each_time() -> None:
    convert = _converter()
    node = convert._node("elapsed_time", rule="greater_than", duration_seconds=1.0)
    for _ in range(100):
        node = convert._node("all", [node, node])
    # Each node is visited once: 2**101 - 1 of them as a tree.
    assert convert._size(node) == 2**101 - 1


def _names_only_what_it_writes(conversion: Conversion) -> None:
    """Assert that what *conversion*'s document writes -- triggers, waypoint
    conditions, assertions, selectors, action parameters -- names only the
    actions it writes, and that the validator found none it does not."""
    from autoware_carla_scenario.authoring.models import condition_refs
    from autoware_carla_scenario.authoring.registry import (
        field_holders,
        get_action_spec,
    )

    document = conversion.document
    written = {a.id for a in document.actions}
    named: list[str] = []
    stack = list(document.condition_roots())
    stack += [s.where for s in document.selectors if s.where is not None]
    while stack:
        node = stack.pop()
        named += condition_refs(node, "action")
        stack.extend(node.children)
    for action in document.actions:
        spec = get_action_spec(action.type)
        if spec is None:
            continue
        for field_spec, holder in field_holders(spec.fields, action.params):
            if field_spec.kind == "action" and holder.get(field_spec.name):
                named.append(str(holder.get(field_spec.name)))
    assert set(named) <= written, sorted(set(named) - written)
    unknown = [d for d in conversion.diagnostics if "unknown action" in d.message]
    assert not unknown, unknown


def _events_of_r(tree: Tree) -> list[Tree]:
    """The events of the maneuver of *tree* that holds R, in place."""
    for story in tree["OpenSCENARIO"]["Storyboard"]["Story"]:
        for act in story["Act"]:
            for group in act["ManeuverGroup"]:
                for maneuver in group["Maneuver"]:
                    if any(e["name"] == "R" for e in maneuver["Event"]):
                        return maneuver["Event"]
    raise AssertionError("no event R")


def _r_again(tree: Tree, copies: int) -> Tree:
    """*tree* with *copies* more events like R, R1..R<copies>, each setting
    its own speed (r1..r<copies>) on what R waits on."""
    events = _events_of_r(tree)
    (r,) = [e for e in events if e["name"] == "R"]
    for i in range(1, copies + 1):
        again = copy.deepcopy(r)
        again["name"] = f"R{i}"
        again["Action"] = [_speed(f"r{i}", 8)]
        events.append(again)
    return tree


def _r_sets_the_weather(tree: Tree) -> Tree:
    """*tree* with R's action an environment action, which the document has
    none of."""
    (r,) = [e for e in _events_of_r(tree) if e["name"] == "R"]
    r["Action"] = [
        {
            "name": "r",
            "GlobalAction": {"EnvironmentAction": {"Environment": {"name": "env"}}},
        }
    ]
    return tree


def test_a_document_too_large_to_write_leaves_out_its_later_triggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each trigger under the limit, but nine of 196 000 conditions ran out of
    # memory together (#4702).  Forty R triggers of 2045 conditions here, and
    # a document of five and room for the run's ends: the ends are counted
    # first and written, and the rest of the Rs are left out, in the
    # storyboard's order, without being written (31 MB at most, where
    # writing them all takes 240 MB).
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", 5 * 2045 + 10)
    tree = _r_again(widened(forward_checks(8), 2), 39)
    _convert(later_act())  # the map, read once for the process
    start = time.perf_counter()
    conversion = _convert(tree)
    seconds = time.perf_counter() - start
    said = _summary(conversion)
    written = [a.id for a in conversion.document.actions if a.id.startswith("npc_r")]
    assert written == ["npc_r", "npc_r1", "npc_r2", "npc_r3", "npc_r4"]
    assert all(
        _written(a.trigger) == 2045
        for a in conversion.document.actions
        if a.id.startswith("npc_r")
    )
    left_out = [
        f"error ['Event[R{i}]', 'Action[r{i}]']: left out: a trigger of npc written "
        "out as 2045 conditions, which would bring the document's triggers to 12272, "
        "more than 10235"
        for i in range(5, 40)
    ]
    assert [line for line in said if line.startswith("error")] == left_out
    assert "pass: time>30" in said and "fail: time>55" in said
    _names_only_what_it_writes(conversion)
    assert seconds < 10, seconds
    # The same document leaves out the same triggers.
    tracemalloc.start()
    try:
        again = _convert(tree)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 120e6, peak
    assert dump_document_yaml(again.document) == dump_document_yaml(conversion.document)
    assert _summary(again) == said


def test_a_document_up_to_its_limit_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    # At the limit the document is written as it was; a condition below it,
    # the last action, R2, is left out: the run's ends, which come after it,
    # are counted first.
    tree = _r_again(widened(forward_checks(8), 2), 2)
    before = _convert(tree)
    total = sum(_written(a.trigger) for a in before.document.actions if a.trigger)
    total += sum(
        _written(x)
        for x in before.document.assertions.pass_conditions
        + before.document.assertions.fail_conditions
    )
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", total)
    at = _convert(tree)
    assert dump_document_yaml(at.document) == dump_document_yaml(before.document)
    assert _summary(at) == _summary(before)
    _names_only_what_it_writes(at)
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", total - 1)
    below = _convert(tree)
    _names_only_what_it_writes(below)
    said = _summary(below)
    assert [line for line in said if line.startswith("error")] == [
        "error ['Event[R2]', 'Action[r2]']: left out: a trigger of npc written out "
        f"as 2045 conditions, which would bring the document's triggers to {total}, "
        f"more than {total - 1}"
    ]
    assert [line for line in said if line.startswith(("npc_r", "pass:", "fail:"))] == [
        line
        for line in _summary(before)
        if line.startswith(("npc_r", "pass:", "fail:"))
        and not line.startswith("npc_r2:")
    ]


def _waits_on_cc_too(tree: Tree) -> Tree:
    """*tree* with R waiting on cc running as well, and two events after it,
    B and Cc, setting speeds b and cc on what R waits on otherwise."""
    events = _events_of_r(tree)
    (r,) = [e for e in events if e["name"] == "R"]
    waits = r["StartTrigger"]["ConditionGroup"][0]["Condition"]
    again = [copy.deepcopy(c) for c in waits]
    waits.append(_state("cc", "action", "runningState"))
    events.append(
        _event("B", [_speed("b", 9)], {"ConditionGroup": [{"Condition": again}]})
    )
    events.append(
        _event("Cc", [_speed("cc", 10)], {"ConditionGroup": [{"Condition": again}]})
    )
    return tree


def test_a_document_over_its_budget_settles_on_what_it_leaves_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # R waits on cc, B and Cc do not; each is 2045 conditions, and two fit.
    # Counted afresh each pass, the passes went back and forth: with cc
    # written, R and B fit and Cc was left out; with cc left out, R could
    # not start, and B and Cc fit.  The last pass wrote npc_b and npc_cc,
    # said cc had no action, left out R, and said nothing of the budget.
    # What is left out stays out: Cc, and R with it.
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", 2 * 2045 + 100)
    tree = _waits_on_cc_too(widened(forward_checks(8), 2))
    conversion = _convert(tree)
    said = _summary(conversion)
    ids = [a.id for a in conversion.document.actions]
    assert "npc_b" in ids and "npc_cc" not in ids and "npc_r" not in ids, ids
    errors = [line for line in said if line.startswith("error")]
    assert errors == [
        "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the "
        "state of action 'cc', which the document has no action for",
        "error ['Maneuver[g1]', 'Event[R]']: the event cannot start in the "
        "document; left out",
        "error ['Event[Cc]', 'Action[cc]']: left out: a trigger of npc written out as "
        "2045 conditions, which would bring the document's triggers to 6138, more than "
        "4190",
    ], errors
    # No error says an action is missing that the document has.
    for line in errors:
        for name in re.findall(r"action '([^']+)', which the document has no", line):
            assert f"npc_{name}" not in ids, line
    assert "pass: time>30" in said and "fail: time>55" in said
    _names_only_what_it_writes(conversion)
    again = _convert(tree)
    assert dump_document_yaml(again.document) == dump_document_yaml(conversion.document)
    assert _summary(again) == said


@pytest.mark.parametrize(
    "build, said",
    [
        # R's trigger grows past the limit on the ninth pass, when the chain
        # is learned: its id list, missing until then, was empty, which read
        # as ids still changing, and the passes fell back to what the eighth
        # learned, where $f0 was not yet set.
        (
            lambda: widened(forward_flags(8), 5),
            "error ['Event[R]', 'Action[r]']: left out: a trigger written out as "
            "4882811 conditions, more than 200000",
        ),
        (
            lambda: _r_sets_the_weather(forward_flags(8)),
            "error ['Event[R]', 'Action[r]']: left out: an environment action "
            "(ssv2 does not simulate weather)",
        ),
    ],
)
def test_an_action_left_out_once_a_chain_is_learned_says_why(
    build: Callable[[], Tree], said: str
) -> None:
    conversion = _convert(build())
    _names_only_what_it_writes(conversion)
    lines = _summary(conversion)
    assert said in lines, lines
    assert not any("not set as a flag" in line for line in lines), lines
    assert not any(line.startswith("npc_r:") for line in lines)


def _k_chain_on_r2(links: int) -> Tree:
    """R, R1 and R2 of 2045 conditions each, and before them in R's
    maneuver speeds k0..k<links - 1>, each waiting on the next, the last on
    r2."""
    tree = _r_again(widened(forward_checks(8), 2), 2)
    _events_of_r(tree)[:0] = [
        _event(
            f"k{i}",
            [_speed(f"k{i}", 5 + i % 7)],
            _trigger([_state(f"k{i + 1}" if i < links - 1 else "r2")]),
        )
        for i in range(links)
    ]
    return tree


@pytest.mark.parametrize("links", [2, 8, 9, 10, 14])
def test_what_waits_on_a_trigger_left_out_of_the_budget_is_left_out(
    monkeypatch: pytest.MonkeyPatch, links: int
) -> None:
    # R2 is left out of a document of two Rs, and the ks, which wait on it
    # link by link, with it.  The budget's round went on from what the
    # first learned, where every k was written: it unlearned them a link a
    # pass and, past the eighth, fell back on what the eighth learned, which
    # wrote the first links-8 ks, the last waiting on one it did not write
    # (#4702).
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", 2 * 2045 + 100)
    tree = _k_chain_on_r2(links)
    conversion = _convert(tree)
    _names_only_what_it_writes(conversion)
    ids = [a.id for a in conversion.document.actions]
    assert not [i for i in ids if i.startswith("npc_k")], ids
    assert "npc_r" in ids and "npc_r1" in ids and "npc_r2" not in ids, ids
    said = _summary(conversion)
    # Counted before R2 in the first round, the ks add to the total it says.
    assert any(
        line.startswith(
            "error ['Event[R2]', 'Action[r2]']: left out: a trigger of npc written "
            "out as 2045 conditions, which would bring the document's triggers to "
        )
        and line.endswith(", more than 4190")
        for line in said
    ), said
    assert (
        f"error ['Maneuver[g1]', 'Event[k{links - 1}]']: the event cannot start in the document; left out"
        in said
    )
    again = _convert(tree)
    assert dump_document_yaml(again.document) == dump_document_yaml(conversion.document)
    assert _summary(again) == said


def test_a_long_chain_over_the_budget_is_left_out_with_its_link(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Thirteen speeds, each waiting on the next: of 60 conditions, k11's
    # trigger is the one that does not fit, and k0..k10, waiting on it, go
    # with it.  The round fell back on the eighth pass's, which wrote k0 on
    # k1, which it did not write.
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", 60)
    conversion = _convert(deep_chain())
    _names_only_what_it_writes(conversion)
    said = _summary(conversion)
    ids = [a.id for a in conversion.document.actions if a.id.startswith("npc_k")]
    assert ids == ["npc_k12"], ids
    assert (
        "error ['Event[k11]', 'Action[k11]']: left out: a trigger of npc written out "
        "as 6 conditions, which would bring the document's triggers to 62, more "
        "than 60"
    ) in said, said
    assert _summary(_convert(deep_chain())) == said


def test_a_budget_error_says_one_condition(monkeypatch: pytest.MonkeyPatch) -> None:
    # k12 waits on a time: one condition, the one that does not fit.
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", 0)
    said = _summary(_convert(deep_chain()))
    assert (
        "error ['Event[k12]', 'Action[k12]']: left out: a trigger of npc written out "
        "as 1 condition, which would bring the document's triggers to 1, more than 0"
    ) in said, said
    assert not any(line.startswith("npc_k") for line in said), said


def test_a_document_names_only_what_it_writes_whatever_the_passes_end_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The passes of a budget's round made to go on from what the round
    # before learned, as they did: they end on a translation that writes k0
    # on k1, which it does not write.  What names an action the document
    # does not write is left out, and says why, until nothing does.
    convert = _converter()
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", 2 * 2045 + 100)
    learn = convert._Translation._learn

    def from_the_round_before(self: Any, learned: Any) -> None:
        if learned.ids != ({}, {}):
            learn(self, learned)

    monkeypatch.setattr(convert._Translation, "_learn", from_the_round_before)
    conversion = _convert(_k_chain_on_r2(10))
    _names_only_what_it_writes(conversion)
    said = _summary(conversion)
    assert [line for line in said if "does not write" in line] == [
        "error ['Event[k1]', 'Action[k1]']: left out: npc_k1 waits on action "
        "'npc_k2', which the document does not write",
        "error ['Event[k0]', 'Action[k0]']: left out: npc_k0 waits on action "
        "'npc_k1', which the document does not write",
    ], said
    assert not any(line.startswith("npc_k") for line in said), said


def test_an_end_that_pushes_out_what_it_waits_on_is_left_out_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # E ends the run with success once r is done.  Ends are counted first:
    # E's six conditions leave no room for R's 2045, and E, waiting on an
    # action the document does not write, goes with it.
    convert = _converter()
    tree = widened(forward_checks(8), 2)
    _events_of_r(tree).append(
        _event("E", [_exit("exitSuccess")], _trigger([_state("r")]))
    )
    monkeypatch.setattr(convert, "_LARGEST_DOCUMENT", 2045 + 2)
    conversion = _convert(tree)
    _names_only_what_it_writes(conversion)
    said = _summary(conversion)
    assert [line for line in said if line.startswith(("pass", "fail", "npc_r"))] == [
        "pass: time>30",
        "fail: time>55",
    ]
    assert [line for line in said if line.startswith("error")] == [
        "error ['Event[R]', 'Action[r]']: left out: a trigger of npc written out as "
        "2045 conditions, which would bring the document's triggers to 2053, more "
        "than 2047",
        "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the "
        "state of action 'r', which the document has no action for",
        "error ['Maneuver[g1]', 'Event[E]']: the event cannot start in the document; "
        "left out",
    ]


# ---------------------------------------------------------------- a spawn left out


def _delete(name: str, entity: str) -> Tree:
    return {
        "name": name,
        "GlobalAction": {
            "EntityAction": {"entityRef": entity, "DeleteEntityAction": {}}
        },
    }


def _late_added_by_r(tree: Tree) -> Tree:
    """*tree* with R adding entity late instead of setting a speed, and an
    act before it of what names late: late's speed once it is in, late
    teleported at 5 s and deleted at 20 s, npc teleported against late at
    6 s."""
    root = tree["OpenSCENARIO"]
    objects = root["Entities"]["ScenarioObject"]
    late = copy.deepcopy(objects[1])
    late["name"] = late["Vehicle"]["name"] = "late"
    objects.append(late)
    (r,) = [e for e in _events_of_r(tree) if e["name"] == "R"]
    r["Action"] = [_add("r", "late")]
    root["Storyboard"]["Story"][0]["Act"].insert(
        0,
        _act(
            "la",
            [
                _group(
                    "gl",
                    ["late"],
                    [
                        _event(
                            "ls", [_speed("late_speed", 10)], _trigger([_state("r")])
                        ),
                        _event(
                            "lt", [_teleport_by("late_tp", "npc")], _trigger([_time(5)])
                        ),
                        _event(
                            "ld", [_delete("late_del", "late")], _trigger([_time(20)])
                        ),
                    ],
                ),
                _group(
                    "gn",
                    ["npc"],
                    [
                        _event(
                            "nt", [_teleport_by("npc_tp", "late")], _trigger([_time(6)])
                        )
                    ],
                ),
            ],
        ),
    )
    return tree


def _late_waits_on_the_time_of_day(tree: Tree) -> Tree:
    (r,) = [e for e in _events_of_r(tree) if e["name"] == "R"]
    r["StartTrigger"] = _trigger(
        [
            {
                "name": "",
                "delay": 0,
                "conditionEdge": "none",
                "ByValueCondition": {
                    "TimeOfDayCondition": {
                        "rule": "greaterThan",
                        "dateTime": "2020-01-01T00:00:00",
                    }
                },
            }
        ]
    )
    return tree


def _late_added_against_nobody(tree: Tree) -> Tree:
    (r,) = [e for e in _events_of_r(tree) if e["name"] == "R"]
    r["Action"][0]["GlobalAction"]["EntityAction"]["AddEntityAction"]["Position"] = {
        "RelativeObjectPosition": {"entityRef": "nobody", "dx": 1, "dy": 0}
    }
    return tree


#: What each shape of late's spawn left out says of the spawn.
_LATE_LEFT_OUT = {
    # R's trigger 4.9 million conditions written out.
    "too large": (
        lambda: _late_added_by_r(widened(forward_checks(8), 5)),
        None,
        "error ['Event[R]', 'Action[r]']: left out: a trigger written out as "
        "4882811 conditions, more than 200000",
    ),
    # R's trigger of 2045 conditions, in a document of 100.
    "over the budget": (
        lambda: _late_added_by_r(widened(forward_checks(8), 2)),
        100,
        "error ['Event[R]', 'Action[r]']: left out: a trigger of late written out "
        "as 2045 conditions, which would bring the document's triggers to 2051, "
        "more than 100",
    ),
    "waiting on an unsupported condition": (
        lambda: _late_waits_on_the_time_of_day(_late_added_by_r(forward_checks(1))),
        None,
        "error ['Maneuver[g1]', 'Event[R]']: the event cannot start in the "
        "document; left out",
    ),
    "placed where it cannot be": (
        lambda: _late_added_against_nobody(_late_added_by_r(forward_checks(1))),
        None,
        "error ['Event[R]', 'Action[r]']: left out: a position relative to nobody, "
        "whose place is not known",
    ),
}


@pytest.mark.parametrize("shape", sorted(_LATE_LEFT_OUT))
def test_an_entity_whose_spawn_is_left_out_is_left_out_with_what_names_it(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    # late stayed in the document with no place, lanelet 0, and the
    # document failed validation ("A fixed spawn needs a positive lanelet
    # ID"), with its teleport, its delete and npc's teleport against it
    # written (#4702).  It is left out, and what names it with it.
    build, budget, said = _LATE_LEFT_OUT[shape]
    if budget is not None:
        monkeypatch.setattr(_converter(), "_LARGEST_DOCUMENT", budget)
    conversion = _convert(build())
    document = conversion.document
    assert validate_document(document).errors == ()
    _names_only_what_it_writes(conversion)
    assert [e.id for e in document.entities] == ["ego", "npc"]
    assert not [a.id for a in document.actions if "late" in a.id]
    assert not [s.id for s in document.selectors if "late" in s.id]
    lines = _summary(conversion)
    assert said in lines, lines
    gone = lines.index(
        "error ['Entities', 'late']: left out: the storyboard adds it during the "
        "run, but the document writes no action that adds it"
    )
    assert lines[gone + 1 :] == [
        "error ['Event[lt]', 'Action[late_tp]']: left out: late_late_tp names entity "
        "'late', which the document leaves out",
        "error ['Event[ld]', 'Action[late_del]']: left out: late_late_del names "
        "entity 'late', which the document leaves out",
        "error ['Event[nt]', 'Action[npc_tp]']: left out: npc_npc_tp names entity "
        "'late', which the document leaves out",
    ], lines
    # late's speed waits on r: the passes leave it out, as before.
    assert (
        "error ['Maneuver[gl]', 'Event[ls]']: the event cannot start in the "
        "document; left out"
    ) in lines
    assert not any("spawn.lanelet_id" in line for line in lines), lines
    assert _summary(_convert(build())) == lines


def test_an_entity_whose_spawn_is_written_is_kept() -> None:
    conversion = _convert(_late_added_by_r(forward_checks(1)))
    document = conversion.document
    assert validate_document(document).errors == ()
    assert [e.id for e in document.entities] == ["ego", "npc", "late"]
    ids = {a.id for a in document.actions}
    assert {"late_r", "late_late_tp", "late_late_del", "npc_npc_tp"} <= ids, ids
    assert not any("leaves out" in d.message for d in conversion.diagnostics)


def test_what_is_placed_from_an_entity_never_added_is_left_out() -> None:
    # late's adding event waits on an action that waits on it: it is never
    # added.  npc's teleport against it was written, and late left on no
    # lanelet (#4702).
    conversion = _convert(placed_from_one_never_added())
    assert validate_document(conversion.document).errors == ()
    assert _summary(conversion) == [
        "pass: time>30",
        "fail: time>55",
        "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the "
        "state of action 'later_one', which the document has no action for",
        "error ['Maneuver[g0]', 'Event[n0]']: the event cannot start in the "
        "document; left out",
        "error ['StartTrigger', 'ConditionGroup[0]']: condition group left out: the "
        "state of event 'n0', which the document has no action for",
        "error ['Maneuver[g2]', 'Event[n2]']: the event cannot start in the "
        "document; left out",
        "error ['Entities', 'late']: left out: the storyboard adds it during the "
        "run, but the document writes no action that adds it",
        "error ['Event[n1]', 'Action[tp]']: left out: npc_tp names entity 'late', "
        "which the document leaves out",
    ]
