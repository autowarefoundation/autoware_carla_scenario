"""Ahead of or behind an entity along the road: lane_offset and the signed
entity_distance it measures (a despawn behind the ego reads it)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario import (
    ComparisonRule,
    DistanceCoordinateSystem,
    EntityDistanceCondition,
)
from autoware_carla_scenario.coordinate import lane_distance
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose


def test_lane_offset_is_signed_by_the_way_the_source_faces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    def gap(
        source: Any, travel_x: float, travel_y: float, target: Any, **kw: Any
    ) -> float:
        seen.append((travel_x, travel_y))
        return -42.0

    monkeypatch.setattr(lane_distance, "lane_gap", gap)
    standing = CarlaWorldPose(x=0.0, y=0.0, z=0.0, yaw=90.0)
    assert lane_distance.lane_offset(standing, CarlaWorldPose(0.0, -42.0, 0.0)) == -42.0
    ((x, y),) = seen
    assert x == pytest.approx(0.0, abs=1e-9) and y == pytest.approx(1.0)


def test_a_signed_euclidean_distance_is_refused() -> None:
    # A straight line between the two has no side: signed needs the lane
    # frame, or a longitudinal or lateral component.
    with pytest.raises(ValueError, match="lane frame"):
        EntityDistanceCondition("ego", "npc1", -30.0, signed=True, label="behind")


class _Actor:
    def __init__(self, x: float, yaw: float = 0.0) -> None:
        self.x, self.yaw = x, yaw

    def get_location(self) -> Any:
        return SimpleNamespace(x=self.x, y=0.0, z=0.0)

    def get_transform(self) -> Any:
        return SimpleNamespace(rotation=SimpleNamespace(yaw=self.yaw))


def test_a_target_far_enough_behind_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    import autoware_carla_scenario.conditions.composition.entity_distance as module

    actors = {"Ego": _Actor(0.0, yaw=0.0), "npc1": _Actor(-35.0)}
    monkeypatch.setattr(module, "find_actor_by_role_name", lambda w, n: actors[str(n)])
    # The target is looked up as present (not parked under the map, #922).
    monkeypatch.setattr(
        module, "find_present_actor_by_role_name", lambda w, n: actors[str(n)]
    )
    monkeypatch.setattr(
        module,
        "lane_offset",
        lambda source, target: target.x - source.x
        if math.cos(math.radians(source.yaw)) > 0
        else source.x - target.x,
    )
    behind = EntityDistanceCondition(
        "Ego",
        "npc1",
        -30.0,
        ComparisonRule.LESS_THAN_OR_EQUAL,
        coordinate_system=DistanceCoordinateSystem.LANE,
        signed=True,
        label="behind",
    )
    assert behind._measure(None) == -35.0  # type: ignore[arg-type]
    actors["npc1"] = _Actor(35.0)
    assert behind._measure(None) == 35.0  # type: ignore[arg-type]


def _behind_in_a_lane(
    monkeypatch: pytest.MonkeyPatch, joined: bool
) -> EntityDistanceCondition:
    import autoware_carla_scenario.conditions.composition.entity_distance as module

    actors = {"Ego": _Actor(0.0, yaw=0.0), "npc1": _Actor(-35.0)}
    monkeypatch.setattr(module, "find_actor_by_role_name", lambda w, n: actors[str(n)])
    monkeypatch.setattr(
        module, "find_present_actor_by_role_name", lambda w, n: actors[str(n)]
    )
    monkeypatch.setattr(module, "lane_offset", lambda source, target: -35.0)
    monkeypatch.setattr(
        module,
        "to_lanelet2",
        lambda pose: SimpleNamespace(lanelet_id=1 if pose.x == 0.0 else 2),
    )
    asked: list[tuple[int, int]] = []

    def in_one_lane(source_id: int, target_id: int, distance_m: float) -> bool:
        asked.append((source_id, target_id))
        return joined

    monkeypatch.setattr(module, "in_one_lane", in_one_lane)
    condition = EntityDistanceCondition(
        "Ego",
        "npc1",
        0.0,
        ComparisonRule.LESS_THAN,
        coordinate_system=DistanceCoordinateSystem.LANE,
        signed=True,
        in_its_lane=True,
        label="behind in its lane",
    )
    condition.asked = asked  # type: ignore[attr-defined]
    return condition


def test_behind_in_the_subject_s_lane_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    condition = _behind_in_a_lane(monkeypatch, joined=True)
    assert condition._measure(None) == -35.0  # type: ignore[arg-type]
    assert condition.get_details()["in_its_lane"] is True


def test_behind_in_the_lane_beside_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    """ssv2 has no distance along the lane to a vehicle in the lane beside."""
    condition = _behind_in_a_lane(monkeypatch, joined=False)
    assert condition._measure(None) is None  # type: ignore[arg-type]
    # Asked once of the map for the pair of lanelets.
    assert condition._measure(None) is None  # type: ignore[arg-type]
    assert condition.asked == [(1, 2)]  # type: ignore[attr-defined]


def test_in_its_lane_is_only_along_the_road() -> None:
    with pytest.raises(ValueError, match="lane frame"):
        EntityDistanceCondition("ego", "npc1", 5.0, in_its_lane=True, label="x")


def test_the_validator_refuses_in_its_lane_off_the_road() -> None:
    from autoware_carla_scenario.authoring.validator import (
        _check_condition_frame,
        _Collector,
    )
    from autoware_carla_scenario.authoring.models import ConditionNode

    out = _Collector()
    _check_condition_frame(
        out,
        "assertions.fail[0]",
        ConditionNode(
            id="d",
            type="entity_distance",
            params={
                "source": "ego",
                "target": "npc",
                "distance": 0.0,
                "in_its_lane": True,
            },
        ),
    )
    assert any("in_its_lane" in i.path for i in out.issues if i.severity == "error")


def test_in_its_lane_builds_the_routing_graph_before_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    built: list[bool] = []

    class _Manager:
        @property
        def routing_graph(self) -> object:
            built.append(True)
            return object()

    monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: _Manager()))
    condition = EntityDistanceCondition(
        "ego",
        "npc1",
        0.0,
        coordinate_system=DistanceCoordinateSystem.LANE,
        in_its_lane=True,
        label="x",
    )
    condition.prepare(object())  # type: ignore[arg-type]
    assert built == [True]
