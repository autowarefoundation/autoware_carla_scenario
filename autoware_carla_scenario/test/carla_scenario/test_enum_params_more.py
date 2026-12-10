"""An enum parameter given by its name in the remaining actions and conditions (#3296).

A member's name given as text never equalled a member, so the constructors
stored it as is and the run took another branch (a ``"position"`` routing
mode followed the path instead) or failed mid-run (``.name`` on a string).
Each now reads a name, in any case, as its member, and refuses anything else
naming the parameter (:func:`~autoware_carla_scenario.enum_settings.enum_setting`).
"""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from typing import Any

import pytest

from autoware_carla_scenario import (
    AdversityActiveCondition,
    AdversarialTrafficAction,
    AdversityFeasibleCondition,
    AdversityKind,
    AdversityLocation,
    ArrivalStart,
    ArriveTogetherAction,
    CarlaWorldPose,
    CollisionCondition,
    CollisionTargetType,
    DistanceCoordinateSystem,
    EntityDistanceCondition,
    MeetingPoint,
    RelativeDistanceType,
    RoutingAction,
    RoutingMode,
    TimeHeadwayCondition,
    TimeToCollisionCondition,
    Trajectory,
    TrajectoryFollowingMode,
    TrajectoryVertex,
    WaypointCheckType,
    WaypointCondition,
)
from autoware_carla_scenario.actions.adversarial import (
    AdversarialAction,
    AdversarialCutInAction,
)


def _line() -> Trajectory:
    return Trajectory(
        "line",
        [
            TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
            TrajectoryVertex(CarlaWorldPose(100.0, 0.0, 0.0, yaw=0.0)),
        ],
    )


def _routing(mode: Any) -> RoutingAction:
    return RoutingAction("npc1", trajectory=_line(), mode=mode)


def _adversarial(kind: Any = AdversityKind.CUT_IN, **kwargs: Any) -> Any:
    kwargs.setdefault("location", AdversityLocation.HIGHWAY)
    return AdversarialAction("npc1", kind, label="adv", **kwargs)


#: (parameter, build from the value, read the stored member, a member, its
#: name as text).
CASES: list[tuple[str, Callable[[Any], Any], Callable[[Any], Any], Enum, str]] = [
    ("mode", _routing, lambda a: a.mode, RoutingMode.POSITION, "position"),
    (
        "mode",
        _routing,
        lambda a: a._following_mode,
        RoutingMode.POSITION,
        "POSITION",
    ),
    (
        "meet",
        lambda v: ArriveTogetherAction("npc1", meet=v),
        lambda a: a._meet,
        MeetingPoint.PATHS_CROSS,
        "paths_cross",
    ),
    (
        "start",
        lambda v: ArriveTogetherAction(
            "npc1", meet=MeetingPoint.PATHS_CROSS, final_speed_ms=5.0, start=v
        ),
        lambda a: a._start,
        ArrivalStart.HOLD,
        "Hold",
    ),
    ("kind", _adversarial, lambda a: a.kind, AdversityKind.CUT_IN, "cut_in"),
    (
        "location",
        lambda v: _adversarial(location=v),
        lambda a: a.location,
        AdversityLocation.HIGHWAY,
        "highway",
    ),
    (
        "following_mode",
        lambda v: _adversarial(following_mode=v),
        lambda a: a._following_mode,
        TrajectoryFollowingMode.POSITION,
        "position",
    ),
    (
        "following_mode",
        lambda v: AdversarialCutInAction(
            "npc1", AdversityLocation.ANY, following_mode=v
        ),
        lambda a: a._following_mode,
        TrajectoryFollowingMode.POSITION,
        "POSITION",
    ),
    (
        "location",
        lambda v: AdversarialCutInAction("npc1", v),
        lambda a: a.location,
        AdversityLocation.INTERSECTION,
        "INTERSECTION",
    ),
    (
        "following_mode",
        lambda v: AdversarialTrafficAction([], following_mode=v),
        lambda a: a._following_mode,
        TrajectoryFollowingMode.POSITION,
        "position",
    ),
    (
        "kind",
        lambda v: AdversityFeasibleCondition(
            "npc1", v, AdversityLocation.ANY, label="f"
        ),
        lambda c: c.kind,
        AdversityKind.BRAKE_CHECK,
        "brake_check",
    ),
    (
        "location",
        lambda v: AdversityFeasibleCondition(
            "npc1", AdversityKind.BRAKE_CHECK, v, label="f"
        ),
        lambda c: c.location,
        AdversityLocation.ROUNDABOUT,
        "roundabout",
    ),
    (
        "kinds",
        lambda v: AdversityActiveCondition(kinds=[v], label="k"),
        lambda c: AdversityKind(c._kinds[0]),
        AdversityKind.CUT_IN,
        "CUT_IN",
    ),
    (
        "target_type",
        lambda v: CollisionCondition(target_type=v, label="c"),
        lambda c: c._target_type,
        CollisionTargetType.PEDESTRIAN,
        "pedestrian",
    ),
    (
        "check_type",
        lambda v: WaypointCondition("npc1", 5.0, v, label="w"),
        lambda c: c._check_type,
        WaypointCheckType.IS_EMPTY,
        "is_empty",
    ),
    (
        "distance_type",
        lambda v: EntityDistanceCondition(
            "npc1", "npc2", 10.0, distance_type=v, label="d"
        ),
        lambda c: c._distance_type,
        RelativeDistanceType.LONGITUDINAL,
        "longitudinal",
    ),
    (
        "coordinate_system",
        lambda v: EntityDistanceCondition(
            "npc1", "npc2", 10.0, coordinate_system=v, label="d"
        ),
        lambda c: c._coordinate_system,
        DistanceCoordinateSystem.LANE,
        "lane",
    ),
    (
        "coordinate_system",
        lambda v: TimeHeadwayCondition(
            "npc1", "npc2", 2.0, coordinate_system=v, label="h"
        ),
        lambda c: c._coordinate_system,
        DistanceCoordinateSystem.LANE,
        "LANE",
    ),
    (
        "coordinate_system",
        lambda v: TimeToCollisionCondition(
            "npc1", "npc2", coordinate_system=v, label="t"
        ),
        lambda c: c._coordinate_system,
        DistanceCoordinateSystem.LANE,
        "Lane",
    ),
]

_IDS = [f"{i}-{param}-{name}" for i, (param, _, _, _, name) in enumerate(CASES)]


@pytest.mark.parametrize(
    ("param", "build", "stored", "member", "name"), CASES, ids=_IDS
)
def test_a_name_is_stored_as_its_member(
    param: str,
    build: Callable[[Any], Any],
    stored: Callable[[Any], Any],
    member: Enum,
    name: str,
) -> None:
    expected = stored(build(member))
    assert stored(build(name)) is expected
    assert isinstance(expected, Enum)


@pytest.mark.parametrize(
    ("param", "build", "stored", "member", "name"), CASES, ids=_IDS
)
@pytest.mark.parametrize("value", ["SIDEWAYS", "", 1, None])
def test_what_names_no_member_is_refused_naming_the_parameter(
    param: str,
    build: Callable[[Any], Any],
    stored: Callable[[Any], Any],
    member: Enum,
    name: str,
    value: Any,
) -> None:
    with pytest.raises(ValueError, match=rf"^{param} must be one of"):
        build(value)


def test_a_text_routing_mode_places_the_entity() -> None:
    # "position" was not DRIVER, nor POSITION: the run followed the path.
    action = RoutingAction(
        "npc1",
        trajectory=_line(),
        mode="position",  # type: ignore[arg-type]
    )
    assert action.mode is RoutingMode.POSITION
    assert action._following_mode is TrajectoryFollowingMode.POSITION


def test_adversity_active_kinds_are_read_by_name() -> None:
    # A name as text had no .value: AttributeError when built.
    condition = AdversityActiveCondition(
        kinds=["cut_in", AdversityKind.MERGE],  # type: ignore[list-item]
        label="k",
    )
    assert condition._kinds == [AdversityKind.CUT_IN.value, AdversityKind.MERGE.value]
    with pytest.raises(ValueError, match="^kinds must be one of"):
        AdversityActiveCondition(
            kinds=["SIDEWAYS"],  # type: ignore[list-item]
            label="k",
        )
