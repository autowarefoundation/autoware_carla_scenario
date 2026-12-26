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

__all__ = ["Member", "Osm", "Relation", "read_osm"]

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
