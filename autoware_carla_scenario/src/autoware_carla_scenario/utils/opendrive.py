"""CARLA's OpenDRIVE, made acceptable to roadgen.

Shared by the three places that convert a world's map with roadgen: the SUMO
backend (:mod:`..traffic.sumo.network`), the map files written for a driver
policy (:mod:`..driver.hdmap_export`) and the CommonRoad metrics' map
(:mod:`..commonroad.map`).  This module imports nothing but the
standard library.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ElementTree

__all__ = ["sanitize_opendrive"]


def sanitize_opendrive(text: str) -> str:
    """Make CARLA's OpenDRIVE acceptable to roadgen's OpenDRIVE 1.7 parser.

    CARLA's maps (made with RoadRunner) bend the schema in places the strict
    parser refuses the whole document for, none of which carries road geometry:
    ``<userData>`` without a ``code``, ``<roadMark>`` without a ``color``,
    objects of type ``-1``, outline corners (``<cornerLocal>``,
    ``<cornerRoad>``) without a ``height``, and -- in the large towns of
    CARLA 1.0, Town13's 4431 signals and 22681 parking spaces -- a
    ``<signal>`` whose ``country`` is empty and a ``<parkingSpace>`` without
    an ``access``.  Every ``<userData>`` is removed, with a ``code`` or
    without, and so is an empty ``country`` (the attribute is optional); the
    rest are given the attribute they lack (``access="all"``, the schema's
    unrestricted access), or ``type="none"``.

    The converter's maps (autoware_lanelet2_to_opendrive) chain connecting
    roads inside a junction and list each under the road before the
    junction, as CARLA's parser needs; roadgen refuses a connection whose
    incoming road does not touch its connecting road, which they are not
    (:func:`_join_chained_connections`).
    """
    text = _join_chained_connections(text)
    text = re.sub(r"<userData\b[^>]*/>|<userData\b.*?</userData>", "", text, flags=re.S)
    # Tag and attribute names are anchored: ``<object\b`` is not
    # ``<objects>``, and ``\stype=`` is not ``subtype=`` (#1300).  ``[^>]``
    # spans newlines, so a tag split across lines matches too.
    text = re.sub(r'(<object\b[^>]*?\s)type="-1"', r'\1type="none"', text)
    text = re.sub(
        r"<roadMark(?=\s)(?![^>]*\scolor=)", '<roadMark color="standard"', text
    )
    text = re.sub(
        r"<cornerLocal(?=\s)(?![^>]*\sheight=)", '<cornerLocal height="0"', text
    )
    text = re.sub(r'(<signal\b[^>]*?)\s+country=""', r"\1", text)
    text = re.sub(
        r"<parkingSpace(?=[\s/>])(?![^>]*\saccess=)", '<parkingSpace access="all"', text
    )
    return re.sub(
        r"<cornerRoad(?=\s)(?![^>]*\sheight=)", '<cornerRoad height="0"', text
    )


def _join_chained_connections(text: str) -> str:
    """*text* with each chained connecting road coming in from the one
    before it (#2065).

    A connecting road that carries on from another connecting road of its
    junction -- the road its connected end links to -- is listed by the
    converter under the road before the junction, as far as 66 m back,
    because CARLA's parser refuses a connecting road as an ``incomingRoad``
    (autoware_lanelet2_to_opendrive#500).  roadgen refuses the connection,
    as it does the link to the road before when that road links on to
    another connecting road (a road has one successor): the connection is
    given the road before as its incoming road, its lane links that road's
    lanes the connecting road's lanes continue (a lane that links to none, or
    a road without a lane section, keeps no lane link), and the one-way link
    is dropped, the connection carrying it -- its lanes' links at that end
    too, which named the lanes of a road the road no longer links to (#3011).

    Text that is not a document with such a connection or a one-way link
    between two connecting roads of a junction is given back as it is, not
    re-serialized: the CommonRoad map is cached by the text.
    """
    if "<connection" not in text:
        return text
    try:
        root = ElementTree.fromstring(text)
    except Exception:  # not a document: a fragment is sanitized as it is
        return text
    roads = {str(road.get("id")): road for road in root.findall("road")}
    changed = False
    for junction in root.findall("junction"):
        junction_id = junction.get("id")
        for connection in junction.findall("connection"):
            road = roads.get(str(connection.get("connectingRoad")))
            if road is None:
                continue
            at_start = connection.get("contactPoint") != "end"
            end = "predecessor" if at_start else "successor"
            before = _linked_road(road, end, roads)
            if before is None or before.get("junction") != junction_id:
                continue
            if connection.get("incomingRoad") == before.get("id"):
                continue
            connection.set("incomingRoad", str(before.get("id")))
            sections = road.findall("lanes/laneSection")
            for lane_link in connection.findall("laneLink"):
                from_lane = (
                    _linked_lane(
                        sections[0] if at_start else sections[-1],
                        str(lane_link.get("to")),
                        end,
                    )
                    if sections
                    else None
                )
                if from_lane is None:
                    # Its ``from`` names a lane of the road before the
                    # junction, not of *before*: the lane comes from none.
                    connection.remove(lane_link)
                else:
                    lane_link.set("from", from_lane)
            changed = True
    for road in roads.values():
        if road.get("junction") in (None, "-1"):
            continue
        link = road.find("link")
        if link is None:
            continue
        for end in ("predecessor", "successor"):
            linked = link.find(end)
            other = _linked_road(road, end, roads)
            if linked is None or other is None:
                continue
            if other.get("junction") != road.get("junction"):
                continue
            back_end = (
                "successor" if linked.get("contactPoint") == "end" else "predecessor"
            )
            back = other.find(f"link/{back_end}")
            if back is not None and back.get("elementId") == road.get("id"):
                continue
            link.remove(linked)
            _drop_lane_links(road, end)
            changed = True
    if not changed:
        return text
    return ElementTree.tostring(root, encoding="unicode")


def _linked_road(
    road: ElementTree.Element, end: str, roads: dict[str, ElementTree.Element]
) -> ElementTree.Element | None:
    """The road *road*'s *end* (``predecessor`` or ``successor``) links to, if
    a road."""
    linked = road.find(f"link/{end}")
    if linked is None or linked.get("elementType") != "road":
        return None
    return roads.get(str(linked.get("elementId")))


def _drop_lane_links(road: ElementTree.Element, end: str) -> None:
    """Drop the links at *end* (``predecessor`` or ``successor``) of *road*'s
    lanes there: of its first lane section's lanes, or its last's.  A lane's
    ``<link>`` left empty goes too."""
    sections = road.findall("lanes/laneSection")
    if not sections:
        return
    section = sections[0] if end == "predecessor" else sections[-1]
    for side in ("left", "center", "right"):
        for lane in section.findall(f"{side}/lane"):
            link = lane.find("link")
            if link is None:
                continue
            for linked in link.findall(end):
                link.remove(linked)
            if len(link) == 0:
                lane.remove(link)


def _linked_lane(section: ElementTree.Element, lane_id: str, end: str) -> str | None:
    """The id of the lane lane *lane_id* of *section* links to at *end*."""
    for side in ("left", "center", "right"):
        for lane in section.findall(f"{side}/lane"):
            if lane.get("id") != lane_id:
                continue
            linked = lane.find(f"link/{end}")
            return None if linked is None else linked.get("id")
    return None
