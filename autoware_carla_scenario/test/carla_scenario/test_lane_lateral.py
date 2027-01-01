"""How far across its lane an entity is from another (#4524), on the fixture
map: poses are put at known offsets from lanelets' centrelines."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    ComparisonRule,
    DistanceCoordinateSystem,
    EntityDistanceCondition,
    RelativeDistanceType,
)
from autoware_carla_scenario.coordinate import lane_lateral as module
from autoware_carla_scenario.coordinate.lane_lateral import lane_lateral
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, Lanelet2Pose
from autoware_carla_scenario.coordinate.transform import (
    lane_beside,
    lanelet_length,
    to_carla_world,
)

_DATA = Path(__file__).resolve().parents[3] / "data"


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


def _on(lanelet_id: int, s: float, t: float = 0.0) -> CarlaWorldPose:
    return to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=s, t=t))


def _turn_deg(lanelet_id: int) -> float:
    start = _on(lanelet_id, 0.0).yaw
    end = _on(lanelet_id, lanelet_length(lanelet_id)).yaw
    return (end - start + 180.0) % 360.0 - 180.0


@pytest.fixture(scope="module")
def turn(loaded_map: MapManager) -> tuple[int, int, int]:
    """A lanelet that turns by 60 degrees or more, between the one before it
    and the one after it, each the only one that way."""
    graph = loaded_map.routing_graph
    for lanelet in loaded_map.lanelet_map.laneletLayer:
        before, after = graph.previous(lanelet), graph.following(lanelet)
        if len(before) != 1 or len(after) != 1:
            continue
        ids = (int(before[0].id), int(lanelet.id), int(after[0].id))
        if min(lanelet_length(i) for i in ids) > 6.0 and abs(_turn_deg(ids[1])) > 60.0:
            return ids
    raise AssertionError("the fixture map has no such turn")


def _lateral(source: CarlaWorldPose, target: CarlaWorldPose) -> float:
    found = lane_lateral(source, target)
    assert found is not None
    return found.offset


def test_round_a_turn_it_is_the_difference_of_the_offsets(
    turn: tuple[int, int, int],
) -> None:
    before, _, after = turn
    source, target = _on(before, 2.0, 0.5), _on(after, 3.0, -0.7)
    assert _lateral(source, target) == pytest.approx(-1.2, abs=0.05)
    # The same lane, read backwards along it.
    assert _lateral(target, source) == pytest.approx(1.2, abs=0.05)
    # Across the source's heading the two are metres apart.
    heading = math.radians(source.yaw)
    dx, dy = target.x - source.x, target.y - source.y
    assert abs(-math.sin(heading) * dx + math.cos(heading) * dy) > 3.0


def test_the_lane_beside_is_a_lane_s_width_away(loaded_map: MapManager) -> None:
    for lanelet in loaded_map.lanelet_map.laneletLayer:
        beside = lane_beside(int(lanelet.id), "left")
        if beside is not None and lanelet_length(int(lanelet.id)) > 30.0:
            break
    else:
        raise AssertionError("the fixture map has no lane beside another")
    lane = int(lanelet.id)
    left = _lateral(_on(lane, 5.0), _on(beside, 20.0))
    assert 2.5 < left < 4.5
    assert _lateral(_on(beside, 5.0), _on(lane, 20.0)) == pytest.approx(-left, abs=0.3)


def test_a_target_the_lane_does_not_reach_is_not_measured(
    loaded_map: MapManager,
) -> None:
    graph = loaded_map.routing_graph
    end = next(
        ll
        for ll in loaded_map.lanelet_map.laneletLayer
        if not graph.following(ll) and graph.previous(ll)
    )
    length = lanelet_length(int(end.id))
    source, last = _on(int(end.id), length - 1.0), _on(int(end.id), length)
    heading = math.radians(last.yaw)

    def past(metres: float) -> CarlaWorldPose:
        return CarlaWorldPose(
            last.x + metres * math.cos(heading),
            last.y + metres * math.sin(heading),
            last.z,
        )

    assert _lateral(source, past(0.5)) == pytest.approx(0.0, abs=0.1)
    assert lane_lateral(source, past(10.0)) is None


def test_a_target_on_another_level_is_not_measured(
    turn: tuple[int, int, int],
) -> None:
    source, beneath = _on(turn[0], 2.0), _on(turn[0], 5.0)
    above = CarlaWorldPose(beneath.x, beneath.y, beneath.z + 6.0)
    assert lane_lateral(source, above) is None
    # A map drawn off CARLA's height throughout reads as one that is not.
    raised = CarlaWorldPose(source.x, source.y, source.z + 6.0, source.yaw)
    assert _lateral(raised, above) == pytest.approx(0.0, abs=0.05)


def test_without_a_map_there_is_no_measurement(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(MapManager, "_instance", None)
    monkeypatch.setattr(module, "_warned_without_map", False)
    here = CarlaWorldPose(0.0, 0.0, 0.0)
    assert lane_lateral(here, here) is None
    assert lane_lateral(here, here) is None
    assert caplog.text.count("needs a loaded map") == 1


def _actor(role: str, pose: CarlaWorldPose) -> MagicMock:
    """A vehicle 4 m long and 2 m wide, facing along its lane."""
    actor = MagicMock()
    actor.attributes = {"role_name": role}
    location = carla.Location(pose.x, pose.y, pose.z)
    actor.get_location.return_value = location
    actor.get_transform.return_value = carla.Transform(
        location, carla.Rotation(yaw=pose.yaw)
    )
    actor.bounding_box = carla.BoundingBox(
        carla.Location(0.0, 0.0, 0.0), carla.Vector3D(2.0, 1.0, 0.75)
    )
    return actor


@pytest.mark.parametrize(
    ("signed", "edge_to_edge", "expected"),
    [
        (False, False, 3.0),
        (True, False, -3.0),
        (False, True, 1.0),
        (True, True, -1.0),
    ],
)
def test_the_condition_measures_it(
    turn: tuple[int, int, int], signed: bool, edge_to_edge: bool, expected: float
) -> None:
    world = MagicMock()
    world.get_actors.return_value = [
        _actor("Ego", _on(turn[0], 2.0, 1.0)),
        _actor("npc1", _on(turn[2], 3.0, -2.0)),
    ]

    def condition(value: float, rule: ComparisonRule) -> EntityDistanceCondition:
        return EntityDistanceCondition(
            "Ego",
            "npc1",
            value,
            rule,
            distance_type=RelativeDistanceType.LATERAL,
            coordinate_system=DistanceCoordinateSystem.LANE,
            signed=signed,
            edge_to_edge=edge_to_edge,
            label="across",
        )

    measured: Optional[float] = condition(0.0, ComparisonRule.LESS_THAN)._measure(world)
    assert measured == pytest.approx(expected, abs=0.1)
    fired = condition(expected + 0.5, ComparisonRule.LESS_THAN).check(world, 1.0)
    assert fired is not None and "across lane" in fired.message
