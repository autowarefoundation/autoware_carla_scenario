"""The OpenDRIVE road network the framework reads, behind one API
(maps.road_network, #3876)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from autoware_carla_scenario.maps import road_network_cache
from autoware_carla_scenario.maps.road_network import (
    OpenDriveNetwork,
    OpenDriveRoad,
    open_road_network,
)

_XODR = """<?xml version="1.0"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4"/>
  <road id="1" length="10" junction="-1" rule="LHT">
    <link><successor elementType="road" elementId="2" contactPoint="start"/></link>
    <planView>
      <geometry s="0" x="0" y="0" hdg="0" length="10"><line/></geometry>
    </planView>
    <elevationProfile><elevation s="0" a="2" b="0.1" c="0" d="0"/></elevationProfile>
    <lanes>
      <laneOffset s="0" a="0" b="0" c="0" d="0"/>
      <laneSection s="0">
        <left>
          <lane id="1" type="driving" level="false">
            <width sOffset="0" a="3" b="0" c="0" d="0"/>
          </lane>
        </left>
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0" a="3.5" b="0" c="0" d="0"/>
          </lane>
          <lane id="-2" type="sidewalk" level="false">
            <width sOffset="0" a="2" b="0" c="0" d="0"/>
          </lane>
        </right>
      </laneSection>
      <laneSection s="6">
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0" a="3.5" b="0" c="0" d="0"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <road id="2" junction="-1">
    <link><predecessor elementType="road" elementId="1" contactPoint="end"/></link>
    <planView>
      <geometry s="0" x="10" y="0" hdg="0" length="5"><line/></geometry>
    </planView>
    <lanes>
      <laneSection s="0">
        <center><lane id="0" type="none" level="false"/></center>
        <right>
          <lane id="-1" type="driving" level="false">
            <width sOffset="0" a="3.5" b="0" c="0" d="0"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
  <controller id="7" name="Controller_TL_42"><control signalId="9"/></controller>
</OpenDRIVE>
"""


@pytest.fixture
def network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> OpenDriveNetwork:
    path = tmp_path / "map.xodr"
    path.write_text(_XODR, encoding="utf-8")
    monkeypatch.setattr(road_network_cache, "map_root", lambda: tmp_path / "maps")
    return open_road_network(path)


def test_the_root_is_read_before_the_roads_are_built(
    network: OpenDriveNetwork,
) -> None:
    assert "not built" in repr(network)
    assert [c.get("id") for c in network.root.iter("controller")] == ["7"]
    assert "not built" in repr(network)


def test_the_roads_are_built_once_on_first_use(network: OpenDriveNetwork) -> None:
    roads = network.roads
    assert list(roads) == ["1", "2"]
    assert network.roads is roads
    assert all(isinstance(road, OpenDriveRoad) for road in roads.values())
    assert "2 roads" in repr(network)


def test_a_road_carries_its_xml_reference_line_and_elevations(
    network: OpenDriveNetwork,
) -> None:
    road = network.roads["1"]
    assert road.id == "1"
    assert road.xml.tag == "road" and road.xml.get("rule") == "LHT"
    assert road.length == pytest.approx(10.0)
    line = np.asarray(road.reference_line)
    assert line.ndim == 2 and line.shape[1] == 2 and len(line) >= 2
    assert line[0].tolist() == pytest.approx([0.0, 0.0])
    assert line[-1].tolist() == pytest.approx([10.0, 0.0], abs=0.2)
    assert np.asarray(road.elevations).shape == (len(line),)
    assert float(road.elevations[0]) == pytest.approx(2.0)


def test_a_road_without_a_length_reads_none(network: OpenDriveNetwork) -> None:
    assert network.roads["2"].length is None


def test_lane_sections_hold_their_lanes_innermost_first(
    network: OpenDriveNetwork,
) -> None:
    sections = network.roads["1"].lane_sections
    assert [section.s for section in sections] == [0.0, 6.0]
    first, second = sections
    assert first.xml.tag == "laneSection"
    assert [lane.id for lane in first.left_lanes] == [1]
    assert [lane.id for lane in first.right_lanes] == [-1, -2]
    assert [lane.id for lane in second.right_lanes] == [-1]
    assert second.left_lanes == ()
    assert first.right_lanes[1].xml.get("type") == "sidewalk"
    assert network.roads["1"].lane_sections is sections


def test_the_fixture_map_reads_as_its_backend_builds_it(tmp_path: Path) -> None:
    """Every road's samples are the backend's own, unchanged (behaviour-
    preserving: the adapter only renames)."""
    data = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku_carla.xodr"
    backend = road_network_cache.open_road_network(data)
    road_network_cache.load_roads(backend, root=tmp_path)
    network = OpenDriveNetwork(backend)
    roads = network.roads
    assert list(roads) == [str(i) for i in backend.road_ids_to_object]
    for road_id, built in backend.road_ids_to_object.items():
        road = roads[str(road_id)]
        assert road.reference_line is built.reference_line
        assert road.elevations is built.z_coordinates
        assert road.xml is built.road_xml
