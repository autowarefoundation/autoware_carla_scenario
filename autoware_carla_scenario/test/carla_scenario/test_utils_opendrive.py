"""``sanitize_opendrive`` matches whole tag and attribute names (#1300)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from autoware_carla_scenario.utils.opendrive import sanitize_opendrive

_XODR = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku_carla.xodr"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            '<object id="1" subtype="-1" type="-1" s="0"/>',
            '<object id="1" subtype="-1" type="none" s="0"/>',
            id="subtype-before-type",
        ),
        pytest.param(
            '<object type="-1" subtype="-1"/>',
            '<object type="none" subtype="-1"/>',
            id="type-first-then-subtype",
        ),
        pytest.param(
            '<object id="7" name="pole" s="1.5" t="-2" zOffset="0" type="-1"/>',
            '<object id="7" name="pole" s="1.5" t="-2" zOffset="0" type="none"/>',
            id="multiple-attributes",
        ),
        pytest.param(
            '<object\n    id="1"\n    subtype="-1"\n    type="-1"\n/>',
            '<object\n    id="1"\n    subtype="-1"\n    type="none"\n/>',
            id="multi-line-tag",
        ),
        pytest.param(
            '<object\ttype="-1"/>',
            '<object\ttype="none"/>',
            id="tab-before-type",
        ),
    ],
)
def test_an_object_of_type_minus_one_gets_type_none(text: str, expected: str) -> None:
    assert sanitize_opendrive(text) == expected


def test_other_tags_with_type_or_subtype_minus_one_are_left_alone() -> None:
    text = (
        '<signal id="2" subtype="-1" type="-1" s="0"/>'
        '<objects><objectReference id="3" type="-1"/></objects>'
    )
    assert sanitize_opendrive(text) == text


def test_an_attribute_ending_in_color_or_height_is_not_the_attribute() -> None:
    out = sanitize_opendrive(
        '<roadMark edgecolor="x"/><cornerLocal u="0" lineheight="1"/>'
    )
    assert out == (
        '<roadMark color="standard" edgecolor="x"/>'
        '<cornerLocal height="0" u="0" lineheight="1"/>'
    )


def test_a_tag_whose_name_is_followed_by_a_newline_is_still_patched() -> None:
    out = sanitize_opendrive('<roadMark\n  sOffset="0"/><cornerRoad\n  s="0"/>')
    assert (
        out
        == '<roadMark color="standard"\n  sOffset="0"/><cornerRoad height="0"\n  s="0"/>'
    )


def test_no_object_in_the_fixture_map_keeps_type_minus_one() -> None:
    text = _XODR.read_text(encoding="utf-8")
    out = sanitize_opendrive(text)
    objects = re.findall(r"<object\b[^>]*>", out)
    assert objects
    assert not [o for o in objects if re.search(r'\stype="-1"', o)]
    # Only ``type`` changes: every ``subtype`` survives as it was.
    assert out.count('subtype="-1"') == text.count('subtype="-1"')


# ---------------------------------------------------------------------------
# Chained connecting roads (#2065)
# ---------------------------------------------------------------------------

#: Road 10 runs into junction 1, where connecting road 20 carries on into
#: connecting roads 21 and 22, side by side. Road 20 names 21 as its successor
#: (a road has one), 21 and 22 both name 20 as their predecessor, and the
#: junction lists all three under road 10, as the converter writes them for
#: CARLA, whose parser refuses a connecting road as an ``incomingRoad``.
_CHAINED = """<?xml version="1.0" encoding="UTF-8"?>
<OpenDRIVE>
  <road id="10" junction="-1" length="10">
    <link><successor elementType="junction" elementId="1"/></link>
    <lanes><laneSection s="0"><left>
      <lane id="1" type="driving"/><lane id="2" type="driving"/>
    </left></laneSection></lanes>
  </road>
  <road id="20" junction="1" length="5">
    <link>
      <predecessor elementType="road" elementId="10" contactPoint="end"/>
      <successor elementType="road" elementId="21" contactPoint="start"/>
    </link>
    <lanes><laneSection s="0"><left>
      <lane id="1" type="driving"><link><predecessor id="2"/></link></lane>
    </left></laneSection></lanes>
  </road>
  <road id="21" junction="1" length="5">
    <link><predecessor elementType="road" elementId="20" contactPoint="end"/></link>
    <lanes><laneSection s="0"><left>
      <lane id="1" type="driving"><link><predecessor id="1"/></link></lane>
    </left></laneSection></lanes>
  </road>
  <road id="22" junction="1" length="5">
    <link><predecessor elementType="road" elementId="20" contactPoint="end"/></link>
    <lanes><laneSection s="0"><left>
      <lane id="1" type="driving"><link><predecessor id="1"/></link></lane>
    </left></laneSection></lanes>
  </road>
  <junction id="1">
    <connection id="0" incomingRoad="10" connectingRoad="20" contactPoint="start">
      <laneLink from="2" to="1"/>
    </connection>
    <connection id="1" incomingRoad="10" connectingRoad="21" contactPoint="start">
      <laneLink from="2" to="1"/>
    </connection>
    <connection id="2" incomingRoad="10" connectingRoad="22" contactPoint="start">
      <laneLink from="2" to="1"/>
    </connection>
  </junction>
</OpenDRIVE>
"""


def _connections(text: str) -> dict[str, tuple[str | None, list[tuple[str, str]]]]:
    import xml.etree.ElementTree as ElementTree

    root = ElementTree.fromstring(text)
    return {
        str(c.get("connectingRoad")): (
            c.get("incomingRoad"),
            [(str(ll.get("from")), str(ll.get("to"))) for ll in c.findall("laneLink")],
        )
        for c in root.findall("junction/connection")
    }


def _predecessor(text: str, road_id: str) -> str | None:
    import xml.etree.ElementTree as ElementTree

    root = ElementTree.fromstring(text)
    road = root.find(f"road[@id='{road_id}']")
    assert road is not None
    link = road.find("link/predecessor")
    return None if link is None else link.get("elementId")


def test_a_chained_connecting_road_comes_in_from_the_one_before_it() -> None:
    """roadgen refuses a connection whose incoming road does not touch the
    connecting road; the one a chained connecting road starts at is the
    connecting road before it, so that is its incoming road, and its lane
    link comes from that road's lane its own lane continues."""
    connections = _connections(sanitize_opendrive(_CHAINED))

    assert connections["20"] == ("10", [("2", "1")])
    assert connections["21"] == ("20", [("1", "1")])
    assert connections["22"] == ("20", [("1", "1")])


def test_a_link_the_road_before_does_not_return_is_left_to_the_junction() -> None:
    """Road 20 names one successor, 21, so 22's predecessor link is one way,
    which roadgen refuses; the junction's connection carries it instead."""
    sanitized = sanitize_opendrive(_CHAINED)

    assert _predecessor(sanitized, "21") == "20"
    assert _predecessor(sanitized, "22") is None


def _lane_links(text: str, road_id: str, end: str) -> list[str | None]:
    import xml.etree.ElementTree as ElementTree

    root = ElementTree.fromstring(text)
    road = root.find(f"road[@id='{road_id}']")
    assert road is not None
    return [
        linked.get("id")
        for linked in road.findall(f"lanes/laneSection/*/lane/link/{end}")
    ]


def test_a_dropped_link_takes_its_lane_links_with_it() -> None:
    """#3011: road 22's lane named lane 1 of road 20 as its predecessor, a
    road road 22 no longer links to once the one-way link is dropped; the
    connection carries the lane link instead.  Road 21, still linked, keeps
    its lane's."""
    sanitized = sanitize_opendrive(_CHAINED)

    assert _lane_links(sanitized, "22", "predecessor") == []
    # Nor is the lane's ``<link>`` left behind, empty.
    assert '<lane id="1" type="driving" />' in sanitized.split('<road id="22"')[1]
    assert _lane_links(sanitized, "21", "predecessor") == ["1"]
    assert _connections(sanitized)["22"] == ("20", [("1", "1")])


def test_a_dropped_link_keeps_the_lane_links_at_the_other_end() -> None:
    """Only the lane links at the dropped end go: a lane's successor stays,
    and the links between lane sections stay."""
    two_sections = _CHAINED.replace(
        """  <road id="22" junction="1" length="5">
    <link><predecessor elementType="road" elementId="20" contactPoint="end"/></link>
    <lanes><laneSection s="0"><left>
      <lane id="1" type="driving"><link><predecessor id="1"/></link></lane>
    </left></laneSection></lanes>""",
        """  <road id="22" junction="1" length="5">
    <link><predecessor elementType="road" elementId="20" contactPoint="end"/></link>
    <lanes><laneSection s="0"><left>
      <lane id="1" type="driving"><link><predecessor id="1"/><successor id="3"/></link></lane>
    </left></laneSection><laneSection s="2"><left>
      <lane id="3" type="driving"><link><predecessor id="1"/></link></lane>
    </left></laneSection></lanes>""",
    )
    assert two_sections != _CHAINED

    sanitized = sanitize_opendrive(two_sections)

    assert _predecessor(sanitized, "22") is None
    assert _lane_links(sanitized, "22", "predecessor") == ["1"]
    assert _lane_links(sanitized, "22", "successor") == ["3"]


def test_no_lane_of_the_fixture_map_links_past_its_road() -> None:
    """#3011: four connecting roads of this map lose a one-way predecessor
    link; none of their lanes keeps a predecessor link to a road its road no
    longer names."""
    import xml.etree.ElementTree as ElementTree

    root = ElementTree.fromstring(sanitize_opendrive(_XODR.read_text(encoding="utf-8")))
    for road in root.findall("road"):
        sections = road.findall("lanes/laneSection")
        if not sections:
            continue
        for end, section in (("predecessor", sections[0]), ("successor", sections[-1])):
            if road.find(f"link/{end}") is not None:
                continue
            assert section.findall(f"*/lane/link/{end}") == [], (road.get("id"), end)


#: Road 21 as ``_CHAINED`` has it, lane link and all.
_ROAD_21 = """  <road id="21" junction="1" length="5">
    <link><predecessor elementType="road" elementId="20" contactPoint="end"/></link>
    <lanes><laneSection s="0"><left>
      <lane id="1" type="driving"><link><predecessor id="1"/></link></lane>
    </left></laneSection></lanes>
  </road>
"""


def test_a_lane_that_continues_no_lane_keeps_no_lane_link() -> None:
    """Road 21's lane links to no lane of road 20 (#3011): its lane link
    named lane 2 of road 10, which road 20, its incoming road now, does not
    have, and roadgen refuses a connection naming a lane its road lacks."""
    assert _ROAD_21 in _CHAINED
    unlinked = _CHAINED.replace(
        _ROAD_21, _ROAD_21.replace('<link><predecessor id="1"/></link>', "")
    )

    connections = _connections(sanitize_opendrive(unlinked))

    assert connections["21"] == ("20", [])
    assert connections["22"] == ("20", [("1", "1")])


def test_a_connecting_road_without_a_lane_section_keeps_no_lane_link() -> None:
    """Invalid OpenDRIVE, but no ``IndexError`` (#3011): roadgen is left to
    refuse it, as the callers turn its errors into their own."""
    assert _ROAD_21 in _CHAINED
    sectionless = _CHAINED.replace(
        _ROAD_21, re.sub(r"<lanes>.*</lanes>", "<lanes/>", _ROAD_21, flags=re.S)
    )

    connections = _connections(sanitize_opendrive(sectionless))

    assert connections["21"] == ("20", [])
    assert connections["22"] == ("20", [("1", "1")])


def test_a_map_without_chained_connecting_roads_is_left_as_it_is() -> None:
    """Not re-serialized either: the CommonRoad cache is keyed by the text."""
    unchained = _CHAINED.replace(
        '<connection id="1" incomingRoad="10" connectingRoad="21" contactPoint="start">\n'
        '      <laneLink from="2" to="1"/>\n    </connection>\n',
        "",
    ).replace(
        '<connection id="2" incomingRoad="10" connectingRoad="22" contactPoint="start">\n'
        '      <laneLink from="2" to="1"/>\n    </connection>\n',
        "",
    )
    unchained = re.sub(r'<road id="2[12]".*?</road>\n', "", unchained, flags=re.S)
    unchained = unchained.replace(
        '\n      <successor elementType="road" elementId="21" contactPoint="start"/>',
        "",
    )

    assert sanitize_opendrive(unchained) == unchained


def test_no_connection_of_the_fixture_map_skips_a_connecting_road() -> None:
    """A connecting road that carries on from another connecting road of its
    junction comes in from that road, not from the road before the junction
    (as far as 66 m back on this map)."""
    import xml.etree.ElementTree as ElementTree

    root = ElementTree.fromstring(sanitize_opendrive(_XODR.read_text(encoding="utf-8")))
    roads = {road.get("id"): road for road in root.findall("road")}
    for junction in root.findall("junction"):
        for connection in junction.findall("connection"):
            road = roads[connection.get("connectingRoad")]
            end = (
                "predecessor"
                if connection.get("contactPoint") == "start"
                else "successor"
            )
            linked = road.find(f"link/{end}")
            if linked is None or linked.get("elementType") != "road":
                continue
            if roads[linked.get("elementId")].get("junction") != junction.get("id"):
                continue
            assert connection.get("incomingRoad") == linked.get("elementId"), (
                junction.get("id"),
                connection.attrib,
            )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            '<signal id="1" country="" type="1000001" s="0"/>',
            '<signal id="1" type="1000001" s="0"/>',
            id="empty-country",
        ),
        pytest.param(
            '<signal\n  id="1"\n  country=""\n/>',
            '<signal\n  id="1"\n/>',
            id="multi-line-signal",
        ),
        pytest.param(
            '<signal id="1" country="DEU"/>',
            '<signal id="1" country="DEU"/>',
            id="country-given",
        ),
        pytest.param(
            '<signalReference id="1" country=""/><signals country=""/>',
            '<signalReference id="1" country=""/><signals country=""/>',
            id="other-tags",
        ),
    ],
)
def test_a_signal_with_an_empty_country_loses_it(text: str, expected: str) -> None:
    """Town13's 4431 signals carry ``country=""``, which roadgen's enum
    refuses the whole document for."""
    assert sanitize_opendrive(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param(
            "<parkingSpace><marking/></parkingSpace>",
            '<parkingSpace access="all"><marking/></parkingSpace>',
            id="bare",
        ),
        pytest.param(
            '<parkingSpace restrictions="x"/>',
            '<parkingSpace access="all" restrictions="x"/>',
            id="with-attributes",
        ),
        pytest.param(
            '<parkingSpace access="women"/>',
            '<parkingSpace access="women"/>',
            id="access-given",
        ),
        pytest.param(
            '<parkingSpaces><parkingSpaceX access=""/></parkingSpaces>',
            '<parkingSpaces><parkingSpaceX access=""/></parkingSpaces>',
            id="other-tags",
        ),
    ],
)
def test_a_parking_space_without_access_gets_all(text: str, expected: str) -> None:
    """Town13's 22681 ``<parkingSpace>`` elements have no ``access``, which
    roadgen requires."""
    assert sanitize_opendrive(text) == expected
