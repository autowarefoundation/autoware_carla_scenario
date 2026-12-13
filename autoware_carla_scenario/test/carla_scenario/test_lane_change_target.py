"""Which OpenDRIVE lane a lane change ends on."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from autoware_carla_scenario.conditions import beside_lane_id
from autoware_carla_scenario.coordinate.map_manager import MapManager

#: The nishishinjuku fixture map, kept at the repository root: every road of
#: it is left-hand traffic (``rule="LHT"``).
_DATA = Path(__file__).resolve().parents[3] / "data"
XODR_PATH = _DATA / "nishishinjuku_carla.xodr"
OSM_PATH = _DATA / "nishishinjuku.osm"

#: A straight two-way street whose one road is right-hand traffic.
TWO_WAY = Path(__file__).resolve().parents[1] / "data" / "two_way_street"


@pytest.mark.parametrize(
    ("lane_id", "side", "target"),
    [
        # Right of the reference line, driving along it: the centre is up.
        (-2, "left", -1),
        (-1, "right", -2),
        # Left of it, driving against it: the centre is down.
        (2, "left", 1),
        (1, "right", 2),
        # Left of the innermost lane is across the centre line: lane 0 is
        # stepped over.
        (-1, "left", 1),
        (1, "left", -1),
    ],
)
def test_a_change_ends_one_lane_over_towards_the_side_asked_for(
    lane_id: int, side: str, target: int
) -> None:
    assert beside_lane_id(lane_id, side) == target
    assert beside_lane_id(lane_id, side, "RHT") == target


@pytest.mark.parametrize(
    ("lane_id", "side", "target"),
    [
        # Left of the reference line, driving along it: left is outwards.
        (2, "left", 3),
        (2, "right", 1),
        (1, "left", 2),
        # Right of it, driving against it.
        (-2, "left", -3),
        (-2, "right", -1),
        # Across the centre line, lane 0 stepped over.
        (1, "right", -1),
        (-1, "right", 1),
    ],
)
def test_left_hand_traffic_mirrors_the_sides(
    lane_id: int, side: str, target: int
) -> None:
    assert beside_lane_id(lane_id, side, "LHT") == target


def test_only_left_and_right_are_sides() -> None:
    with pytest.raises(ValueError):
        beside_lane_id(-1, "same")


def test_only_rht_and_lht_are_traffic_rules() -> None:
    with pytest.raises(ValueError):
        beside_lane_id(-1, "left", "rht")


def test_the_centre_lane_has_no_side() -> None:
    with pytest.raises(ValueError):
        beside_lane_id(0, "left")


def _load_map(xodr: Path, osm: Path) -> Generator[None, None, None]:
    MapManager.reset()
    mm = MapManager.get_instance()
    mm.initialize(xodr, osm)
    yield
    # Release lanelet2/pyxodr objects while the C++ runtime is still valid.
    mm._routing_graph = None
    mm._lanelet_map = None
    mm._road_network = None
    mm._geo_origin = None
    mm._mgrs_offset = None
    MapManager.reset()


@pytest.fixture
def two_way_street() -> Generator[None, None, None]:
    yield from _load_map(TWO_WAY / "two_way_street.xodr", TWO_WAY / "lanelet2_map.osm")


def test_a_roads_stated_rule_is_read(two_way_street: None) -> None:
    from autoware_carla_scenario.coordinate import road_traffic_rule

    assert road_traffic_rule("0") == "RHT"
    with pytest.raises(KeyError):
        road_traffic_rule("no such road")


@pytest.mark.parametrize("rule", ["LHT", ""])
def test_a_road_without_a_stated_rule_is_right_hand_traffic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule: str
) -> None:
    """The street's road says LHT, or says nothing, which OpenDRIVE reads as RHT."""
    attribute = ' rule="RHT"'
    from types import SimpleNamespace

    from pyxodr.road_objects.network import RoadNetwork

    from autoware_carla_scenario.coordinate import road_traffic_rule

    text = (TWO_WAY / "two_way_street.xodr").read_text()
    assert text.count(attribute) == 1
    xodr = tmp_path / "street.xodr"
    xodr.write_text(text.replace(attribute, f' rule="{rule}"' if rule else ""))
    network = RoadNetwork(str(xodr))
    network.get_roads()
    monkeypatch.setattr(
        MapManager,
        "get_instance",
        classmethod(lambda cls: SimpleNamespace(road_network=network)),
    )
    assert road_traffic_rule("0") == (rule or "RHT")


@pytest.fixture(scope="module")
def loaded_map() -> Generator[None, None, None]:
    yield from _load_map(XODR_PATH, OSM_PATH)


class TestNishishinjuku:
    """On the fixture map, the lane beside is the routing graph's neighbour."""

    def test_its_roads_are_left_hand_traffic(self, loaded_map: None) -> None:
        from autoware_carla_scenario.coordinate import road_traffic_rule

        roads = MapManager.get_instance().road_network.road_ids_to_object
        assert {road_traffic_rule(road_id) for road_id in roads} == {"LHT"}

    def test_lanelet_183s_neighbours(self, loaded_map: None) -> None:
        """The issue's example: lanelet 183 is road 83 lane 2, 182 left, 184 right."""
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import Lanelet2Pose

        lanes = {
            lane: EntityLaneOfCondition(
                "ego", Lanelet2Pose(lanelet_id=183, s=5.0), lane, label="x"
            ).get_details()
            for lane in ("same", "left", "right")
        }
        assert (lanes["same"]["road_id"], lanes["same"]["lane_id"]) == ("83", 2)
        assert (lanes["left"]["road_id"], lanes["left"]["lane_id"]) == ("83", 3)
        assert (lanes["right"]["road_id"], lanes["right"]["lane_id"]) == ("83", 1)

    def test_every_neighbour_on_the_same_road_is_the_lane_beside(
        self, loaded_map: None
    ) -> None:
        from autoware_carla_scenario.coordinate import (
            Lanelet2Pose,
            OpenDrivePose,
            lanelet_length,
            road_traffic_rule,
            to_opendrive,
        )

        mm = MapManager.get_instance()
        graph = mm.routing_graph
        roads = mm.road_network.road_ids_to_object

        def lane_of(lanelet_id: int) -> OpenDrivePose:
            length = lanelet_length(lanelet_id)
            return to_opendrive(Lanelet2Pose(lanelet_id=lanelet_id, s=length / 2))

        checked = 0
        mismatches = []
        for lanelet in mm.lanelet_map.laneletLayer:
            for side in ("left", "right"):
                neighbour = (
                    graph.left(lanelet) if side == "left" else graph.right(lanelet)
                )
                if neighbour is None:
                    continue
                here = lane_of(lanelet.id)
                there = lane_of(neighbour.id)
                if (
                    here.road_id != there.road_id
                    or here.lane_id == there.lane_id
                    or roads[here.road_id].road_xml.get("junction", "-1") != "-1"
                ):
                    continue
                checked += 1
                beside = beside_lane_id(
                    here.lane_id, side, road_traffic_rule(here.road_id)
                )
                if beside != there.lane_id:
                    mismatches.append(
                        (
                            lanelet.id,
                            side,
                            here.road_id,
                            here.lane_id,
                            beside,
                            there.lane_id,
                        )
                    )
        assert checked > 100
        assert mismatches == []


def _fires_along(condition: Any, lanelet_id: int) -> bool:
    """Whether *condition* holds anywhere along *lanelet_id*'s centreline.

    The ego is put every metre along it (at its middle too, for a lanelet
    shorter than that) and the condition checked each time, as it would be
    every tick of a drive down the lanelet.
    """
    from autoware_carla_scenario.coordinate import (
        Lanelet2Pose,
        lanelet_length,
        to_carla_world,
    )

    length = lanelet_length(lanelet_id)
    stations = [length / 2.0]
    s = 0.5
    while s < length - 0.5:
        stations.append(s)
        s += 1.0
    for station in stations:
        where = to_carla_world(Lanelet2Pose(lanelet_id=lanelet_id, s=station))
        location = MagicMock(x=where.x, y=where.y, z=where.z)
        actor = MagicMock()
        actor.attributes = {"role_name": "ego"}
        actor.get_location.return_value = location
        world = MagicMock()
        world.get_actors.return_value = [actor]
        result = condition.check(world, elapsed=1.0)
        if result is not None and result.passed:
            return True
    return False


class TestLaneOfALaneletIsReadInLanelet2:
    """``entity_lane_of`` beside a lanelet is the lanelet beside it (#1085).

    The fixture map builds most carriageways as one road per lane, so the
    OpenDRIVE lane beside the position's, on the position's road, was often
    no lane at all, or part of the position's own lanelet.
    """

    @staticmethod
    def _lane_of(lanelet_id: int, s: float, lane: str) -> Any:
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import Lanelet2Pose

        return EntityLaneOfCondition(
            "ego", Lanelet2Pose(lanelet_id=lanelet_id, s=s), lane, label="x"
        )

    def test_a_change_onto_another_road_fires(self, loaded_map: None) -> None:
        """37 is road 16, 38 beside it road 17: road 16 has no lane beside."""
        condition = self._lane_of(37, 25.0, "right")
        assert _fires_along(condition, 38)
        assert not _fires_along(condition, 37)
        assert condition.get_details()["lanelet_ids"][0] == 38

    def test_staying_on_the_lanelet_does_not_fire(self, loaded_map: None) -> None:
        """Part of 136's centreline reads as road 65's lane beside it."""
        condition = self._lane_of(136, 24.0, "right")
        assert not _fires_along(condition, 136)
        assert _fires_along(condition, 137)

    def test_a_side_reading_the_centre_lane_builds(self, loaded_map: None) -> None:
        """301024 reads lane 0, which has no side; its left is 301029."""
        from autoware_carla_scenario.coordinate import lanelet_length

        condition = self._lane_of(301024, lanelet_length(301024) / 2.0, "left")
        details = condition.get_details()
        assert details["frame"] == "lanelet2"
        assert details["lanelet_ids"] == [301029]
        assert _fires_along(condition, 301029)
        assert not _fires_along(condition, 301024)

    def test_no_lane_beside_never_holds(self, loaded_map: None) -> None:
        mm = MapManager.get_instance()
        lanelet = mm.lanelet_map.laneletLayer[9]
        assert mm.routing_graph.left(lanelet) is None
        assert mm.routing_graph.adjacentLeft(lanelet) is None
        condition = self._lane_of(9, 5.0, "left")
        details = condition.get_details()
        assert details["lanelet_ids"] == []
        assert details["lanelet_id"] is None
        assert not _fires_along(condition, 9)


class TestNoLaneBesideOnTheRoad:
    """Beside an OpenDRIVE position, a lane the road does not have (#2639).

    Road 722 has lane 1 only: ``left`` stepped to lane 2, ``right`` to -1,
    neither on the road, and the condition could never hold -- a "lane change
    completed" never fired and a "change refused" passed whatever happened.
    (At s = 10: up to about s = 4 it shares its first metres with road 713.)
    """

    @pytest.mark.parametrize("lane", ["left", "right"])
    def test_an_opendrive_position_is_refused(
        self, loaded_map: None, lane: str
    ) -> None:
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import OpenDrivePose

        position = OpenDrivePose(road_id="722", lane_id=1, s=10.0)
        with pytest.raises(ValueError, match="Lanelet2Pose"):
            EntityLaneOfCondition("ego", position, lane, label="x")

    def test_a_world_position_is_refused(self, loaded_map: None) -> None:
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import (
            OpenDrivePose,
            to_carla_world,
            to_opendrive,
        )

        position = to_carla_world(OpenDrivePose(road_id="722", lane_id=1, s=10.0))
        address = to_opendrive(position)
        assert (address.road_id, address.lane_id) == ("722", 1)
        with pytest.raises(ValueError, match="Lanelet2Pose"):
            EntityLaneOfCondition("ego", position, "left", label="x")

    def test_same_and_any_still_build(self, loaded_map: None) -> None:
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import OpenDrivePose

        position = OpenDrivePose(road_id="722", lane_id=1, s=10.0)
        for lane in ("same", "any"):
            EntityLaneOfCondition("ego", position, lane, label="x")

    def test_a_lane_the_road_has_builds(self, loaded_map: None) -> None:
        """Road 83 has lanes 1 to 3: beside lane 2 are 3 and 1."""
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import OpenDrivePose

        position = OpenDrivePose(road_id="83", lane_id=2, s=5.0)
        lanes = {
            lane: EntityLaneOfCondition("ego", position, lane, label="x").get_details()[
                "lane_id"
            ]
            for lane in ("left", "right")
        }
        assert lanes == {"left": 3, "right": 1}

    def test_a_lanelet_with_no_lane_beside_still_builds(self, loaded_map: None) -> None:
        """A Lanelet2Pose keeps naming a side with nothing there (never holds)."""
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import Lanelet2Pose

        condition = EntityLaneOfCondition(
            "ego", Lanelet2Pose(lanelet_id=9, s=5.0), "left", label="x"
        )
        assert condition.get_details()["lanelet_ids"] == []


class TestTargetsWhereLanesAreCutElsewhere:
    """left(146) is 145, which starts 11 m after 146 does: beside 146's start
    is 141, 145's predecessor (#3430).  A position near 146's start takes it
    as a target too."""

    def test_the_lanelet_beside_the_start_is_a_target(self, loaded_map: None) -> None:
        from autoware_carla_scenario.coordinate import lane_change_target_lanelets

        targets = lane_change_target_lanelets(146, "left", s=1.0)
        assert targets[0] == 145
        assert 141 in targets
        # Past where 145 starts, it is beside the position.
        assert 141 not in lane_change_target_lanelets(146, "left", s=15.0)
        # An s a hair before the start reads as the start, not from the end.
        assert 141 in lane_change_target_lanelets(146, "left", s=-1e-7)
        assert 141 in lane_change_target_lanelets(146, "left", s=-0.5)

    def test_a_neighbour_that_starts_abreast_adds_nothing(
        self, loaded_map: None
    ) -> None:
        from autoware_carla_scenario.coordinate import lane_change_target_lanelets

        targets = lane_change_target_lanelets(141, "right", s=1.0)
        assert targets[0] == 142
        assert 349 not in targets and 509 not in targets and 124584 not in targets

    def test_a_change_onto_it_fires(self, loaded_map: None) -> None:
        from autoware_carla_scenario.conditions import EntityLaneOfCondition
        from autoware_carla_scenario.coordinate import Lanelet2Pose

        condition = EntityLaneOfCondition(
            "ego", Lanelet2Pose(lanelet_id=146, s=1.0), "left", label="x"
        )
        assert _fires_along(condition, 141)
