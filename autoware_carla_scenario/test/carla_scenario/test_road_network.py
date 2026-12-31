"""The OpenDRIVE road network the framework reads, behind one API
(maps.road_network, #3876)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from lxml import etree

from autoware_carla_scenario.maps.opendrive_reader import ROAD_LENGTH_LIMIT_M
from autoware_carla_scenario.maps.road_network import (
    OpenDriveLane,
    OpenDriveLaneSection,
    OpenDriveNetwork,
    OpenDriveRoad,
    ReferenceLine,
    RoadLink,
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
  <road id="2" length="0.02" junction="-1">
    <link><predecessor elementType="road" elementId="1" contactPoint="end"/></link>
    <planView>
      <geometry s="0" x="10" y="0" hdg="0" length="0.02"><line/></geometry>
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
def network(tmp_path: Path) -> OpenDriveNetwork:
    path = tmp_path / "map.xodr"
    path.write_text(_XODR, encoding="utf-8")
    return open_road_network(path)


def _straight(length: float = 10.0, z: float = 0.0) -> ReferenceLine:
    xs = np.linspace(0.0, length, 11)
    return ReferenceLine(np.column_stack([xs, np.zeros_like(xs)]), np.full(11, z))


def _road_xml(inner: str = "") -> etree._Element:
    return etree.fromstring(f'<road id="9" length="10">{inner}</road>')


class TestAReferenceLine:
    def test_it_needs_two_vertices(self) -> None:
        with pytest.raises(ValueError, match="two or more vertices"):
            ReferenceLine(np.zeros((1, 2)), np.zeros(1))

    def test_it_needs_one_height_per_vertex(self) -> None:
        with pytest.raises(ValueError, match="height"):
            ReferenceLine(np.zeros((3, 2)), np.zeros(2))

    def test_s_and_headings_are_cached(self) -> None:
        xy = np.array([[0.0, 0.0], [3.0, 4.0], [3.0, 10.0]])
        line = ReferenceLine(xy, np.zeros(3))
        assert line.s.tolist() == pytest.approx([0.0, 5.0, 11.0])
        assert line.s is line.s
        assert line.headings.tolist() == pytest.approx(
            [np.arctan2(4.0, 3.0), np.pi / 2]
        )
        assert line.length == pytest.approx(11.0)

    def test_project_and_position_round_trip(self) -> None:
        line = _straight(z=1.5)
        s, t, heading = line.project(4.0, 2.0)
        assert (s, t, heading) == pytest.approx((4.0, 2.0, 0.0))
        assert line.position(s, t) == pytest.approx((4.0, 2.0, 1.5, 0.0))

    def test_a_straight_line_has_no_curvature(self) -> None:
        assert _straight().curvature_at(5.0) == pytest.approx(0.0)
        two = ReferenceLine(np.array([[0.0, 0.0], [1.0, 0.0]]), np.zeros(2))
        assert two.curvature_at(0.5) == 0.0


class TestARoadFromPlainData:
    def test_its_lanes_and_lane_at(self) -> None:
        left = OpenDriveLane(
            1,
            etree.fromstring(
                '<lane id="1"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane>'
            ),
        )
        right = OpenDriveLane(
            -1,
            etree.fromstring(
                '<lane id="-1"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>'
            ),
        )
        road = OpenDriveRoad(
            _road_xml(), _straight(), (OpenDriveLaneSection(0.0, (left,), (right,)),)
        )
        assert road.length == pytest.approx(10.0)
        assert road.lane_at(5.0, 1.0) == 1
        assert road.lane_at(5.0, -1.0) == -1
        assert road.lane_at(5.0, -9.0) == -1
        assert road.lane_edges(5.0, left=False) == [(-1, pytest.approx(3.5))]
        assert road.side_width(5.0, left=True) == pytest.approx(3.0)

    def test_a_road_without_lanes_is_lane_0(self) -> None:
        road = OpenDriveRoad(_road_xml(), _straight())
        assert road.lane_sections == ()
        assert road.lane_at(5.0, 1.0) == 0

    def test_the_lane_offset_shifts_the_lanes(self) -> None:
        road = OpenDriveRoad(
            _road_xml(
                '<lanes><laneOffset s="0" a="1" b="0" c="0" d="0"/>'
                '<laneSection s="0"><right><lane id="-1">'
                '<width sOffset="0" a="3" b="0" c="0" d="0"/></lane></right>'
                "</laneSection></lanes>"
            ),
            _straight(),
        )
        assert road.lane_offset_at(5.0) == pytest.approx(1.0)
        assert road.lane_at(5.0, 0.5) == -1
        assert road.lane_at(5.0, 1.5) == -1  # the other side has no lanes

    def test_links_keep_missing_attributes_none(self) -> None:
        road = OpenDriveRoad(
            _road_xml(
                '<link><successor elementType="junction" elementId="5"/>'
                '<predecessor elementType="road" elementId="3" contactPoint="end"/></link>'
            ),
            _straight(),
        )
        assert road.links == (
            RoadLink("predecessor", "road", "3", "end"),
            RoadLink("successor", "junction", "5", None),
        )

    def test_no_link_is_no_links(self) -> None:
        assert OpenDriveRoad(_road_xml(), _straight()).links == ()


class TestANetworkFromPlainData:
    def test_a_mapping_of_roads(self) -> None:
        root = etree.fromstring("<OpenDRIVE/>")
        road = OpenDriveRoad(_road_xml(), _straight())
        network = OpenDriveNetwork(root, {"9": road})
        assert network.root is root
        assert network.roads == {"9": road}

    def test_a_builder_is_called_once_on_first_use(self) -> None:
        calls: list[int] = []

        def build() -> dict[str, OpenDriveRoad]:
            calls.append(1)
            return {}

        network = OpenDriveNetwork(etree.fromstring("<OpenDRIVE/>"), build)
        assert "not built" in repr(network) and calls == []
        assert network.roads is network.roads
        assert calls == [1]
        assert "0 roads" in repr(network)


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


def test_a_road_carries_its_xml_and_reference_line(
    network: OpenDriveNetwork,
) -> None:
    road = network.roads["1"]
    assert road.xml.tag == "road" and road.xml.get("rule") == "LHT"
    assert road.length == pytest.approx(10.0)
    line = road.reference_line
    assert line.xy.ndim == 2 and line.xy.shape[1] == 2 and len(line.xy) >= 2
    assert line.xy[0].tolist() == pytest.approx([0.0, 0.0])
    assert line.xy[-1].tolist() == pytest.approx([10.0, 0.0])
    assert len(line.xy) == 101
    assert line.z.shape == (len(line.xy),)
    assert (float(line.z[0]), float(line.z[-1])) == pytest.approx((2.0, 3.0))
    assert road.links == (RoadLink("successor", "road", "2", "start"),)


def test_a_road_too_short_to_sample_has_two_vertices(
    network: OpenDriveNetwork,
) -> None:
    line = network.roads["2"].reference_line
    assert len(line.xy) == 2
    assert line.xy.ravel().tolist() == pytest.approx([10.0, 0.0, 10.02, 0.0])
    assert network.roads["2"].length == pytest.approx(0.02)


def test_a_road_with_no_geometry_names_itself(tmp_path: Path) -> None:
    path = tmp_path / "map.xodr"
    path.write_text('<OpenDRIVE><road id="9" length="0.01"/></OpenDRIVE>')
    network = open_road_network(path)
    with pytest.raises(ValueError, match="'9'"):
        _ = network.roads


def test_lane_sections_hold_their_lanes_innermost_first(
    network: OpenDriveNetwork,
) -> None:
    sections = network.roads["1"].lane_sections
    assert [section.s for section in sections] == [0.0, 6.0]
    first, second = sections
    assert [lane.id for lane in first.left_lanes] == [1]
    assert [lane.id for lane in first.right_lanes] == [-1, -2]
    assert [lane.id for lane in second.right_lanes] == [-1]
    assert second.left_lanes == ()
    assert first.right_lanes[1].xml.get("type") == "sidewalk"
    assert network.roads["1"].lane_sections is sections


def _one_geometry_map(tmp_path: Path, length: str) -> Path:
    path = tmp_path / "map.xodr"
    path.write_text(
        '<OpenDRIVE><road id="5" length="1"><planView>'
        f'<geometry s="0" x="0" y="0" hdg="0" length="{length}"><line/></geometry>'
        "</planView></road></OpenDRIVE>"
    )
    return path


@pytest.mark.parametrize("length", ["inf", "nan", "1e8"])
def test_a_map_with_a_length_not_finite_or_huge_is_refused_at_load(
    tmp_path: Path, length: str
) -> None:
    """Refused by open_road_network itself, not by the first measurement that
    samples the road (#4093)."""
    with pytest.raises(ValueError, match=r"^OpenDRIVE road '5': <geometry> length"):
        open_road_network(_one_geometry_map(tmp_path, length))


@pytest.mark.parametrize("name", ["x", "y", "hdg"])
def test_a_map_with_a_start_not_finite_is_refused_at_load(
    tmp_path: Path, name: str
) -> None:
    path = tmp_path / "map.xodr"
    attributes = {"x": "0", "y": "0", "hdg": "0", name: "nan"}
    written = " ".join(f'{key}="{value}"' for key, value in attributes.items())
    path.write_text(
        f'<OpenDRIVE><road id="5"><planView><geometry s="0" {written} length="1">'
        "<line/></geometry></planView></road></OpenDRIVE>"
    )
    with pytest.raises(ValueError, match=rf"road '5': <geometry> {name}='nan'"):
        open_road_network(path)


def test_a_map_with_a_length_at_the_bound_loads(tmp_path: Path) -> None:
    """Loaded, and not sampled: its roads are still built on first use."""
    network = open_road_network(_one_geometry_map(tmp_path, f"{ROAD_LENGTH_LIMIT_M}"))
    assert "not built" in repr(network)


class TestTheEndALinkJoins:
    """``OpenDriveNetwork.linked_end``: a link's ``contactPoint``, else the end
    of the far road that lies at this road's linked end, else the convention
    (#4595)."""

    @staticmethod
    def _network(far_start: float, far_end: float, link: str) -> OpenDriveNetwork:
        """Road ``1`` runs x 0 -> 10 with *link*; road ``2`` x *far_start* ->
        *far_end*, both on y = 0."""

        def line(x0: float, x1: float) -> ReferenceLine:
            return ReferenceLine(np.array([[x0, 0.0], [x1, 0.0]]), np.zeros(2))

        road_1 = etree.fromstring(f'<road id="1"><link>{link}</link></road>')
        road_2 = etree.fromstring('<road id="2"/>')
        return OpenDriveNetwork(
            etree.fromstring("<OpenDRIVE/>"),
            {
                "1": OpenDriveRoad(road_1, line(0.0, 10.0)),
                "2": OpenDriveRoad(road_2, line(far_start, far_end)),
            },
        )

    def _linked_end(self, far_start: float, far_end: float, link: str) -> str:
        network = self._network(far_start, far_end, link)
        return network.linked_end("1", network.roads["1"].links[0])

    def test_a_written_contact_point_is_taken_as_written(self) -> None:
        link = '<successor elementType="road" elementId="2" contactPoint="end"/>'
        assert self._linked_end(10.0, 20.0, link) == "end"

    def test_a_missing_one_is_the_end_that_touches(self) -> None:
        successor = '<successor elementType="road" elementId="2"/>'
        predecessor = '<predecessor elementType="road" elementId="2"/>'
        assert self._linked_end(10.0, 20.0, successor) == "start"
        assert self._linked_end(20.0, 10.0, successor) == "end"
        assert self._linked_end(-10.0, 0.0, predecessor) == "end"
        assert self._linked_end(0.0, -10.0, predecessor) == "start"

    def test_where_no_end_touches_the_convention_holds(self) -> None:
        # Road 2 lies 50 m away: a predecessor is joined at its end, a
        # successor at its start.
        assert (
            self._linked_end(
                50.0, 60.0, '<successor elementType="road" elementId="2"/>'
            )
            == "start"
        )
        assert (
            self._linked_end(
                50.0, 60.0, '<predecessor elementType="road" elementId="2"/>'
            )
            == "end"
        )

    def test_where_both_ends_touch_the_convention_holds(self) -> None:
        # Road 2 is 0.5 m long: both its ends lie within 1 m of road 1's end.
        link = '<successor elementType="road" elementId="2"/>'
        assert self._linked_end(10.0, 10.5, link) == "start"
        assert self._linked_end(10.5, 10.0, link) == "start"

    def test_a_road_not_in_the_network_gets_the_convention(self) -> None:
        link = '<predecessor elementType="road" elementId="99"/>'
        assert self._linked_end(10.0, 20.0, link) == "end"
