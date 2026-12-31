"""The Relative Heading condition and the Teleport action, read off fakes of
the map and the world."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.actions import TeleportAction
from autoware_carla_scenario.conditions import ComparisonRule, RelativeHeadingCondition
from autoware_carla_scenario.conditions.composition import relative_heading as module
from autoware_carla_scenario.coordinate.poses import (
    CarlaWorldPose,
    Lanelet2Pose,
)


def _pose(yaw_deg: float) -> CarlaWorldPose:
    return CarlaWorldPose(x=1.0, y=2.0, z=0.0, yaw=yaw_deg)


def test_on_its_own_lane_the_angle_is_its_heading_off_the_lane_either_side(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    condition = RelativeHeadingCondition(
        "npc1", 0.1, ComparisonRule.LESS_THAN, label="straight"
    )
    for off in (0.3, -0.3):
        monkeypatch.setattr(
            module,
            "to_lanelet2",
            lambda pose, off=off: Lanelet2Pose(lanelet_id=5, s=1.0, heading=off),
        )
        assert condition.relative_heading(_pose(0.0)) == pytest.approx(0.3)


def test_on_a_lane_position_the_angle_is_to_the_lane_s_direction_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    condition = RelativeHeadingCondition(
        "npc1", 0.1, ComparisonRule.LESS_THAN, lanelet_id=7, s=20.0, label="at"
    )
    seen: list[Lanelet2Pose] = []

    def lane(pose: Lanelet2Pose) -> CarlaWorldPose:
        seen.append(pose)
        return CarlaWorldPose(x=0.0, y=0.0, z=0.0, yaw=170.0)

    monkeypatch.setattr(module, "to_carla_world", lane)
    # -170 and 170 are 20 degrees apart across the wrap, not 340.
    assert condition.relative_heading(_pose(-170.0)) == pytest.approx(math.radians(20))
    assert (seen[0].lanelet_id, seen[0].s) == (7, 20.0)
    assert condition.get_details()["lanelet_id"] == 7


def test_the_rule_decides_whether_it_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    actor = SimpleNamespace(
        get_transform=lambda: SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
            rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
        )
    )
    monkeypatch.setattr(module, "find_actor_by_role_name", lambda world, name: actor)
    monkeypatch.setattr(
        module,
        "to_lanelet2",
        lambda pose: Lanelet2Pose(lanelet_id=5, s=1.0, heading=0.05),
    )
    holds = RelativeHeadingCondition("npc1", 0.1, ComparisonRule.LESS_THAN, label="a")
    refused = RelativeHeadingCondition(
        "npc1", 0.01, ComparisonRule.LESS_THAN, label="b"
    )
    assert holds._check(None, 1.0) is not None  # type: ignore[arg-type]
    assert refused._check(None, 1.0) is None  # type: ignore[arg-type]


def test_the_ego_is_not_teleported() -> None:
    with pytest.raises(ValueError):
        TeleportAction("Ego", Lanelet2Pose(lanelet_id=1, s=0.0))


def _patch_place(monkeypatch: pytest.MonkeyPatch) -> None:
    import autoware_carla_scenario.coordinate.transform as transform
    import autoware_carla_scenario.trajectory.resolve as resolve

    monkeypatch.setattr(
        transform,
        "to_carla_world",
        lambda pose: CarlaWorldPose(x=10.0, y=20.0, z=1.0, yaw=90.0),
    )
    monkeypatch.setattr(resolve, "road_height", lambda world: lambda x, y, z: 0.5)


def test_a_road_user_is_put_on_the_place_at_the_speed_it_had(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autoware_carla_scenario.actions._trajectory_run as run
    import autoware_carla_scenario.actions.spawn as spawn

    _patch_place(monkeypatch)
    actor = SimpleNamespace(get_velocity=lambda: SimpleNamespace(x=3.0, y=4.0, z=0.0))
    monkeypatch.setattr(run, "_entity_actor", lambda name: actor)
    put: list[tuple[Any, ...]] = []

    def record(world: Any, a: Any, *rest: Any) -> float:
        put.append((a, *rest))
        return 0.0

    monkeypatch.setattr(spawn, "_put", record)
    TeleportAction("npc1", Lanelet2Pose(lanelet_id=1, s=5.0)).execute(None)  # type: ignore[arg-type]
    assert put == [(actor, 10.0, 20.0, 0.5, 90.0, 5.0)]


def test_a_prop_is_moved_where_it_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    import autoware_carla_scenario.actions._trajectory_run as run
    import autoware_carla_scenario.actions.spawn as spawn

    _patch_place(monkeypatch)
    moved: list[Any] = []
    prop = SimpleNamespace(set_transform=moved.append)
    monkeypatch.setattr(run, "_entity_actor", lambda name: None)
    monkeypatch.setattr(
        spawn, "standing_prop", lambda name: prop if name == "npc3" else None
    )
    TeleportAction("npc3", Lanelet2Pose(lanelet_id=1, s=5.0)).execute(None)  # type: ignore[arg-type]
    (transform,) = moved
    assert (transform.location.x, transform.location.y) == (10.0, 20.0)
    assert transform.location.z == pytest.approx(0.55)
    assert transform.rotation.yaw == pytest.approx(90.0)
