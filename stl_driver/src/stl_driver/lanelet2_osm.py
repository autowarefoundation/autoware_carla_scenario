# SPDX-License-Identifier: Apache-2.0
"""A Lanelet2 map's OSM file, read once for every reader of it.

The policy reads several things off the map set's Lanelet2 map -- the
junctions, the barrier lines, the crosswalks, the stop lines no light governs
-- and a large map (Odaiba's: 46 MB, 190k nodes) takes seconds to parse. So
the file is parsed once per path (:func:`read_osm`), into the plain
structure here, and each reader builds what it needs from that.

Coordinates are the ``local`` frame's: a node's ``local_x`` / ``local_y``.
A node without both is left out of :attr:`Osm.xy` (its other tags are kept).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

__all__ = ["Member", "Osm", "Relation", "driving_side", "read_osm"]

#: A relation member: its ``type`` (``node``, ``way``, ``relation``), ``ref``
#: and ``role``.
Member = tuple[str, str, str]


@dataclass(frozen=True)
class Relation:
    id: int
    tags: dict[str, str]
    members: list[Member]


@dataclass(frozen=True)
class Osm:
    """An OSM document's nodes, ways and relations, in file order."""

    #: Node id -> ``(local_x, local_y)``.
    xy: dict[str, tuple[float, float]]
    #: Node id -> its tags other than its coordinates, for a node with any.
    node_tags: dict[str, dict[str, str]]
    #: Way id -> its node refs and its tags.
    ways: dict[str, tuple[list[str], dict[str, str]]]
    relations: list[Relation]


#: A node's coordinate tags, which :attr:`Osm.node_tags` leaves out.
_COORDINATE_TAGS = frozenset({"local_x", "local_y", "ele"})


@lru_cache(maxsize=2)
def read_osm(path: str) -> Osm:
    """The OSM file at ``path``, parsed once (the last two kept).

    Raises:
        OSError, xml.etree.ElementTree.ParseError, ValueError: When it
            cannot be read.
    """
    xy: dict[str, tuple[float, float]] = {}
    node_tags: dict[str, dict[str, str]] = {}
    ways: dict[str, tuple[list[str], dict[str, str]]] = {}
    relations: list[Relation] = []
    for _, element in ET.iterparse(Path(path), events=("end",)):
        tag = element.tag
        if tag == "node":
            tags = {t.get("k", ""): t.get("v", "") for t in element if t.tag == "tag"}
            node = element.get("id", "")
            if "local_x" in tags and "local_y" in tags:
                xy[node] = (float(tags["local_x"]), float(tags["local_y"]))
            if len(tags) > 3 or not tags.keys() <= _COORDINATE_TAGS:
                extra = {k: v for k, v in tags.items() if k not in _COORDINATE_TAGS}
                if extra:
                    node_tags[node] = extra
            element.clear()
        elif tag == "way":
            refs: list[str] = []
            way_tags: dict[str, str] = {}
            for child in element:
                if child.tag == "nd":
                    refs.append(child.get("ref", ""))
                elif child.tag == "tag":
                    way_tags[child.get("k", "")] = child.get("v", "")
            ways[element.get("id", "")] = (refs, way_tags)
            element.clear()
        elif tag == "relation":
            relations.append(
                Relation(
                    int(element.get("id", "0")),
                    {t.get("k", ""): t.get("v", "") for t in element if t.tag == "tag"},
                    [
                        (m.get("type", ""), m.get("ref", ""), m.get("role", ""))
                        for m in element
                        if m.tag == "member"
                    ],
                )
            )
            element.clear()
    return Osm(xy, node_tags, ways, relations)


#: The lanelet subtypes roadgen reads as a road's lanes (roadgen-lanelet2's
#: ``lane_type``): the lanelets :func:`driving_side` counts.
ROAD_LANE_SUBTYPES = frozenset(
    {
        "road",
        "highway",
        "play_street",
        "bus_lane",
        "emergency_lane",
        "exit",
        "road_shoulder",
        "bicycle_lane",
    }
)


def _bound(osm: Osm, relation: Relation, role: str) -> list[str] | None:
    """The nodes of ``relation``'s ``role`` bound, its ways joined end to end
    as roadgen joins them; ``None`` when it has none, or names a way or node
    the file lacks."""
    nodes: list[str] = []
    for kind, ref, member_role in relation.members:
        if kind != "way" or member_role != role:
            continue
        way = osm.ways.get(ref)
        if way is None:
            return None
        following = list(way[0])
        # The ways of one bound follow each other, each drawn either way.
        if nodes and following and following[-1] == nodes[-1]:
            following.reverse()
        elif nodes and following and nodes[0] in (following[0], following[-1]):
            nodes.reverse()
            if nodes[-1] == following[-1]:
                following.reverse()
        nodes.extend(following)
    joined = [node for k, node in enumerate(nodes) if k == 0 or node != nodes[k - 1]]
    return joined if len(joined) >= 2 else None


def driving_side(osm: Osm) -> str | None:
    """The side traffic keeps to on the Lanelet2 map ``osm``: ``"right"`` or
    ``"left"``; ``None`` when no two-way road says, or as many say each side.

    The two lanes of a two-way road with nothing between them share a bound,
    which each keeps on its left where traffic keeps right and on its right
    where it keeps left: a bound (its nodes, either way round) that is the
    left bound of exactly two road lanelets (:data:`ROAD_LANE_SUBTYPES`,
    ``road`` when untagged) says right, the right bound of both says left,
    and the side more bounds say is the map's. This is how roadgen reads a
    Lanelet2 map's handedness (roadgen-lanelet2's ``read::strips::handedness``),
    which the OpenDRIVE it converts the map to writes as each road's ``rule``,
    and how the framework reads it (``route.geometry.shared_bound_traffic_side``).
    """
    users: dict[tuple[str, ...], list[bool]] = {}
    for relation in osm.relations:
        if relation.tags.get("type") != "lanelet":
            continue
        if relation.tags.get("subtype", "road") not in ROAD_LANE_SUBTYPES:
            continue
        left, right = _bound(osm, relation, "left"), _bound(osm, relation, "right")
        if left is None or right is None:
            continue
        for nodes, is_left in ((left, True), (right, False)):
            key = tuple(nodes)
            if _node_key(key[0]) > _node_key(key[-1]):
                key = key[::-1]
            users.setdefault(key, []).append(is_left)
    keep_right = sum(1 for sides in users.values() if sides == [True, True])
    keep_left = sum(1 for sides in users.values() if sides == [False, False])
    if keep_right == keep_left:
        return None
    return "right" if keep_right > keep_left else "left"


def _node_key(node: str) -> tuple[int, str]:
    """A node id, ordered as a number where it is one."""
    try:
        return (int(node), "")
    except ValueError:
        return (0, node)
