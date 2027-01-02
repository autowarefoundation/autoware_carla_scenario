# SPDX-License-Identifier: Apache-2.0
"""The stop lines no traffic light governs, read off a Lanelet2 map.

The wire carries the light that governs the ego, and nothing of a stop sign
(``carla_driver.v0`` has no field for one). A stop sign is as static as the
map, though, so the policy reads the stop lines off the map set's Lanelet2
map itself, in the map's ``local`` frame (``local_x``/``local_y``), once per
map, as it reads the junctions, the barriers and the crosswalks.

Which lines count is autoware_carla_scenario's stop-line index's answer
(``route/geometry.unsignalled_stop_lines`` and ``route/stop_index.py``
there), ported here because this package cannot depend on the framework (a
test there checks the two agree on its maps):

* the lines a vehicle stops at that no traffic light governs: a stop sign's
  (a ``traffic_sign`` element whose sign type is one of
  :data:`STOP_SIGN_TYPES`) and a road marking's (a ``road_marking``
  referring to a ``stop_line``);
* never a traffic light's (a line one shares with a sign is the light's);
  never a detection area's, which a vehicle stops at only for an obstacle in
  the area; never a ``stop_line`` line string nothing refers to;
* each on the lanelets it lies across: the lanelets naming its element, or,
  for a line before such a lanelet's start or past its end, the lanelets
  before or after it;
* a line on a junction lanelet only at the junction's entry: before the way
  through the junction meets a lanelet of another approach (and always
  within :data:`ENTRY_FALLBACK_M` of its start). A line further in is the
  junction's own.

The map is read as Lanelet2 reads it, as far as these answers depend on it
(simple-lanelet2 1.5, the binding the framework uses): each lanelet's bounds
oriented (``align``), its centreline computed as Lanelet2 computes it unless
the map gives one, the regulatory elements Lanelet2 would refuse to build
left out, and which lanelets follow, precede and conflict with which as a
German routing graph for a vehicle has it.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np

from stl_driver.lanelet2_osm import Osm, read_osm

__all__ = [
    "ROAD_MARKING",
    "STOP_SIGN",
    "STOP_SIGN_TYPES",
    "UNSIGNALISED_KINDS",
    "StopLine",
    "StopLineLanelet",
    "unsignalled_stop_lines",
]

TRAFFIC_LIGHT = "traffic_light"
STOP_SIGN = "stop_sign"
ROAD_MARKING = "road_marking"
DETECTION_AREA = "detection_area"
#: The stop lines no traffic light governs that a vehicle stops at.
UNSIGNALISED_KINDS = frozenset({STOP_SIGN, ROAD_MARKING})
#: Which kind a line two elements share is read as: the first of these.
_RANK = {TRAFFIC_LIGHT: 0, STOP_SIGN: 1, ROAD_MARKING: 2, DETECTION_AREA: 3}
#: The sign types of a stop sign: Autoware's, and Lanelet2's German one.
STOP_SIGN_TYPES = frozenset({"stop_sign", "stop", "de206"})
#: How far (m) into a junction a line lies at its entry, whatever the way
#: through it meets.
ENTRY_FALLBACK_M = 2.0
#: How far apart (m) two junction lanelets may start, heading the same way,
#: and be ways in from one approach.
_ABREAST_M = 12.0
#: How near (m) its own end another way through a junction may cross a
#: junction lanelet and be leaving there rather than crossing it.
_LEAVING_M = 3.0
#: Floating-point slack (m) on where a line lies against a lanelet's ends.
_ON_LINE_M = 0.1
#: A stop line further than this (m) beyond a lanelet's end is not on it.
_ON_STOP_LINE_M = 0.1
#: A vertex belongs to the segment starting there, up to this (m).
_VERTEX_TOLERANCE_M = 1e-9
#: Within this (deg) of the ego's heading, a lanelet is of its approach.
_APPROACH_SAME_MAX_DEG = 45.0
#: The Lanelet2 subtypes that are no road a vehicle drives on.
_NOT_ROADS = frozenset(
    {"crosswalk", "walkway", "stairs", "bicycle_lane", "road_shoulder", "parking"}
)
#: The regulatory element subtypes Lanelet2 builds, with the Autoware
#: extension loaded; an element of another is left out of the map.
_BUILT_SUBTYPES = frozenset(
    {
        "traffic_light",
        "right_of_way",
        "traffic_sign",
        "speed_limit",
        "all_way_stop",
        "regulatory_element",
        "road_marking",
        "speed_bump",
        "no_parking_area",
        "no_stopping_area",
        "detection_area",
        "virtual_traffic_light",
        "crosswalk",
        "bus_stop_area",
        "roundabout",
    }
)
#: The way subtypes a vehicle may use (German rules, ``subtype_allows``).
_VEHICLE_SUBTYPES = frozenset({"", "road", "highway", "play_street", "exit"})

Point2 = tuple[float, float]

#: The size (m) of the grid cells a lanelet's bound segments are found by
#: while its centreline is computed.
_CELL_M = 4.0


def _cell(value: float) -> int:
    return math.floor(value / _CELL_M)


@dataclass(frozen=True)
class StopLineLanelet:
    """A lanelet a stop line lies across (:class:`StopLine`)."""

    lanelet_id: int
    s: float
    """Where on it the line lies (m along its centreline)."""
    outline: tuple[Point2, ...]
    """Its left bound, then its right bound back."""
    heading_rad: float
    """The way it runs there (its centreline's heading at ``s``)."""


@dataclass(frozen=True)
class StopLine:
    """A stop line no traffic light governs (:func:`unsignalled_stop_lines`)."""

    kind: str
    """:data:`STOP_SIGN` or :data:`ROAD_MARKING`."""
    element_id: int
    """The regulatory element it is the stop line of."""
    line_id: int
    """Its line string."""
    points: tuple[Point2, ...]
    lanelets: tuple[StopLineLanelet, ...]
    """The lanelets it lies across, by id."""


def unsignalled_stop_lines(path: str | Path) -> list[StopLine]:
    """Every stop line of the Lanelet2 map at ``path`` a vehicle stops at that
    no traffic light governs, by line id, in the map's ``local`` frame.

    Raises:
        OSError, xml.etree.ElementTree.ParseError, ValueError: When the map
            cannot be read.
    """
    return _Index(_Map(read_osm(str(path)))).unsignalled()


# -- the map -----------------------------------------------------------------


def _as_bool(value: str) -> bool | None:
    if value in ("1", "true", "yes"):
        return True
    if value in ("0", "false", "no"):
        return False
    return None


def _resolve_override(tags: dict[str, str], prefix: str, qualified: str, fallback: bool) -> bool:
    """Lanelet2's hierarchical override: the first key, in key order, that is
    a prefix of ``qualified`` and parses."""
    for key in sorted(tags):
        if len(key) >= len(prefix) and qualified.startswith(key):
            parsed = _as_bool(tags[key])
            if parsed is not None:
                return parsed
    return fallback


class _Bound(NamedTuple):
    """A lanelet bound as a view of its way: oriented, with its points' ids."""

    way: str
    inverted: bool
    nodes: tuple[str, ...]
    points: tuple[Point2, ...]

    def invert(self) -> _Bound:
        return _Bound(self.way, not self.inverted, self.nodes[::-1], self.points[::-1])

    def same(self, other: _Bound) -> bool:
        """Lanelet2's line string equality: the same way, the same way round."""
        return self.way == other.way and self.inverted == other.inverted


@dataclass
class _Element:
    """A regulatory element as Lanelet2 holds it."""

    id: int
    subtype: str | None
    tags: dict[str, str]
    #: role -> its parameters in member order: ``("way", id)``, ``("node",
    #: id)`` or ``("relation", id)``.
    parameters: dict[str, list[tuple[str, str]]]


@dataclass
class _Lanelet:
    id: int
    tags: dict[str, str]
    left: _Bound
    right: _Bound
    custom_centreline: tuple[Point2, ...] | None
    elements: list[_Element | None]
    _centreline: tuple[Point2, ...] | None = field(default=None, repr=False)

    def centreline(self) -> tuple[Point2, ...]:
        if self.custom_centreline is not None:
            return self.custom_centreline
        if self._centreline is None:
            self._centreline = _calculate_centreline(self.left, self.right)
        return self._centreline


class _View:
    """A lanelet, or its inverted view (a vehicle may drive it both ways)."""

    __slots__ = ("base", "inverted", "left", "right")

    def __init__(self, base: _Lanelet, inverted: bool = False) -> None:
        self.base = base
        self.inverted = inverted
        if inverted:
            self.left, self.right = base.right.invert(), base.left.invert()
        else:
            self.left, self.right = base.left, base.right

    @property
    def id(self) -> int:
        return self.base.id

    @property
    def tags(self) -> dict[str, str]:
        return self.base.tags

    def invert(self) -> _View:
        return _View(self.base, not self.inverted)

    def centreline(self) -> tuple[Point2, ...]:
        line = self.base.centreline()
        return line[::-1] if self.inverted else line

    def start(self) -> Point2:
        """Its centreline's first point, without computing the centreline:
        a computed one always starts halfway between its bounds' starts."""
        base = self.base
        if base.custom_centreline is not None or not self.left.points or not self.right.points:
            return self.centreline()[0]
        (lx, ly), (rx, ry) = self.left.points[0], self.right.points[0]
        return (lx + rx) / 2.0, (ly + ry) / 2.0

    def outline(self) -> list[Point2]:
        return list(self.left.points) + list(self.right.points[::-1])

    def box(self) -> tuple[float, float, float, float]:
        points = self.left.points + self.right.points
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return min(xs), min(ys), max(xs), max(ys)


class _Map:
    """A Lanelet2 map's lanelets and regulatory elements, in its ``local`` frame."""

    def __init__(self, osm: Osm) -> None:
        xy = osm.xy
        relations = [(r.id, r.tags, r.members) for r in osm.relations]
        self.xy = xy
        self.node_tags = osm.node_tags
        #: The ways Lanelet2 builds: every point of theirs there, and one at least.
        self.ways = {
            way: (nodes, tags)
            for way, (nodes, tags) in osm.ways.items()
            if nodes and all(n in xy for n in nodes)
        }
        types = {rid: tags.get("type") for rid, tags, _ in relations}
        self.relation_tags = {rid: tags for rid, tags, _ in relations}
        self.lanelets: dict[int, _Lanelet] = {}
        for rid, tags, members in relations:
            if tags.get("type") != "lanelet":
                continue
            left = self._only_way(members, "left")
            right = self._only_way(members, "right")
            if left is None or right is None:
                continue
            left, right = _align(left, right)
            centre = self._only_way(members, "centerline")
            self.lanelets[rid] = _Lanelet(
                rid,
                tags,
                left,
                right,
                None if centre is None else centre.points,
                [],
            )
        areas = {rid for rid, tags, _ in relations if tags.get("type") == "multipolygon"}
        elements: dict[int, _Element] = {}
        for rid, tags, members in relations:
            if tags.get("type") != "regulatory_element" or "subtype" not in tags:
                continue
            subtype = tags["subtype"] or "regulatory_element"
            if subtype not in _BUILT_SUBTYPES:
                continue
            parameters: dict[str, list[tuple[str, str]]] = {}
            for kind, ref, role in members:
                if kind == "node" and ref in xy:
                    parameters.setdefault(role, []).append(("node", ref))
                elif kind == "way" and ref in self.ways:
                    parameters.setdefault(role, []).append(("way", ref))
                elif kind == "relation":
                    target = types.get(_int(ref))
                    if (target == "lanelet" and _int(ref) in self.lanelets) or (
                        target == "multipolygon" and _int(ref) in areas
                    ):
                        parameters.setdefault(role, []).append(("relation", ref))
            if not self._builds(subtype, parameters):
                continue
            elements[rid] = _Element(rid, tags["subtype"], tags, parameters)
        for rid, _tags_of, members in relations:
            lanelet = self.lanelets.get(rid)
            if lanelet is None:
                continue
            for kind, ref, role in members:
                if role == "regulatory_element" and kind == "relation":
                    # One Lanelet2 cannot build is a bare element in its place.
                    lanelet.elements.append(elements.get(_int(ref)))

    def _only_way(self, members: list[tuple[str, str, str]], role: str) -> _Bound | None:
        found = [ref for kind, ref, r in members if r == role and kind == "way"]
        if len(found) != 1 or found[0] not in self.ways:
            return None
        nodes = tuple(self.ways[found[0]][0])
        return _Bound(found[0], False, nodes, tuple(self.xy[n] for n in nodes))

    def _builds(self, subtype: str, parameters: dict[str, list[tuple[str, str]]]) -> bool:
        """Whether Lanelet2 builds an element of ``subtype`` from ``parameters``:
        a traffic sign refers only to signs with a subtype, and a right of way
        names a lanelet that has it."""
        if subtype in ("traffic_sign", "speed_limit"):
            return all(
                "subtype" in self.ways[ref][1]
                for kind, ref in parameters.get("refers", ())
                if kind == "way"
            )
        if subtype == "right_of_way":
            return bool(parameters.get("right_of_way"))
        return True

    def way_tags(self, ref: str) -> dict[str, str]:
        return self.ways[ref][1]

    def parameter_tags(self, kind: str, ref: str) -> dict[str, str]:
        if kind == "way":
            return self.ways[ref][1]
        if kind == "node":
            return self.node_tags.get(ref, {})
        return self.relation_tags.get(_int(ref), {})

    def way_points(self, ref: str) -> tuple[Point2, ...]:
        return tuple(self.xy[n] for n in self.ways[ref][0])


def _int(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        return 0


# -- geometry ------------------------------------------------------------------


def _project_onto_segment(p: Point2, a: Point2, b: Point2) -> Point2:
    vx, vy = b[0] - a[0], b[1] - a[1]
    c1 = (p[0] - a[0]) * vx + (p[1] - a[1]) * vy
    if c1 <= 0.0:
        return a
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return b
    t = c1 / c2
    return a[0] + t * vx, a[1] + t * vy


def _closest_segment(p: Point2, line: Sequence[Point2]) -> tuple[int, Point2] | None:
    if len(line) < 2:
        return None
    best: tuple[int, Point2, float] | None = None
    for i in range(len(line) - 1):
        q = _project_onto_segment(p, line[i], line[i + 1])
        d = math.hypot(p[0] - q[0], p[1] - q[1])
        if best is None or d < best[2]:
            best = (i, q, d)
    assert best is not None
    return best[0], best[1]


def _signed_distance(line: Sequence[Point2], p: Point2) -> float:
    found = _closest_segment(p, line)
    if found is None:
        return math.dist(p, line[0]) if line else math.inf
    i, q = found
    d = math.dist(p, q)
    a, b = line[i], line[i + 1]
    cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    return d if cross > 0.0 else -d


def _middle_point(line: Sequence[Point2]) -> Point2 | None:
    if not line:
        return None
    if len(line) == 1:
        return line[0]
    if len(line) == 2:
        return (line[0][0] + line[1][0]) / 2.0, (line[0][1] + line[1][1]) / 2.0
    return line[len(line) // 2]


def _align(left: _Bound, right: _Bound) -> tuple[_Bound, _Bound]:
    """Lanelet2's ``geometry::align``: each bound turned round when the
    other's middle point is on the wrong side of it."""
    if (len(left.nodes) <= 1 and len(right.nodes) <= 1) or not left.nodes or not right.nodes:
        return left, right
    middle = _middle_point(right.points)
    if middle is not None and not _signed_distance(left.points, middle) < 0.0:
        if len(left.nodes) > 1:
            left = left.invert()
    middle = _middle_point(left.points)
    if middle is not None and not _signed_distance(right.points, middle) > 0.0:
        if len(right.nodes) > 1:
            right = right.invert()
    return left, right


def _orientation(a: Point2, b: Point2, c: Point2) -> int:
    value = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return 1 if value > 0.0 else -1 if value < 0.0 else 0


def _on_segment(a: Point2, b: Point2, q: Point2) -> bool:
    return min(a[0], b[0]) <= q[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= q[1] <= max(a[1], b[1])


def _segments_intersect(s: tuple[Point2, Point2], t: tuple[Point2, Point2]) -> bool:
    """Boost's ``intersects``: any shared point, touching ends included
    (:func:`_orientation` written out, as this is asked very often)."""
    (p1, p2), (q1, q2) = s, t
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    v = dx * (q1[1] - p1[1]) - dy * (q1[0] - p1[0])
    o1 = 1 if v > 0.0 else -1 if v < 0.0 else 0
    v = dx * (q2[1] - p1[1]) - dy * (q2[0] - p1[0])
    o2 = 1 if v > 0.0 else -1 if v < 0.0 else 0
    ex, ey = q2[0] - q1[0], q2[1] - q1[1]
    v = ex * (p1[1] - q1[1]) - ey * (p1[0] - q1[0])
    o3 = 1 if v > 0.0 else -1 if v < 0.0 else 0
    v = ex * (p2[1] - q1[1]) - ey * (p2[0] - q1[0])
    o4 = 1 if v > 0.0 else -1 if v < 0.0 else 0
    if o1 != o2 and o3 != o4:
        return True
    return (
        (o1 == 0 and _on_segment(p1, p2, q1))
        or (o2 == 0 and _on_segment(p1, p2, q2))
        or (o3 == 0 and _on_segment(q1, q2, p1))
        or (o4 == 0 and _on_segment(q1, q2, p2))
    )


def _left_of(p1: Point2, p2: Point2, q: Point2) -> bool:
    return (p2[0] - p1[0]) * (q[1] - p1[1]) - (p2[1] - p1[1]) * (q[0] - p1[0]) > 0.0


class _BoundChecker:
    """The tests ``calculateCenterline`` asks of a lanelet's two bounds.

    Each test reads only the bound segments whose boxes meet the tested
    segments' box, found through a grid of :data:`_CELL_M` cells: no other
    segment can meet them.
    """

    def __init__(self, left: Sequence[Point2], right: Sequence[Point2]) -> None:
        self.points = {True: list(left), False: list(right)}
        self.segments = {
            True: list(zip(left, left[1:], strict=False)),
            False: list(zip(right, right[1:], strict=False)),
        }
        self.entry = (right[0], left[0])
        self.exit = (left[-1], right[-1])
        #: Cell -> the ``(side, segment index, box)`` of the segments in it.
        self._cells: dict[tuple[int, int], list[tuple[bool, int, tuple[float, ...]]]] = {}
        for side in (True, False):
            for k, (p, q) in enumerate(self.segments[side]):
                box = (min(p[0], q[0]), min(p[1], q[1]), max(p[0], q[0]), max(p[1], q[1]))
                for cx in range(_cell(box[0]), _cell(box[2]) + 1):
                    for cy in range(_cell(box[1]), _cell(box[3]) + 1):
                        self._cells.setdefault((cx, cy), []).append((side, k, box))

    def near(
        self, a: Point2, b: Point2, c: Point2, d: Point2
    ) -> dict[bool, list[tuple[Point2, Point2]]]:
        """Each side's segments, in order, whose boxes meet the box of ``a``
        to ``d``."""
        x0 = min(a[0], b[0], c[0], d[0])
        y0 = min(a[1], b[1], c[1], d[1])
        x1 = max(a[0], b[0], c[0], d[0])
        y1 = max(a[1], b[1], c[1], d[1])
        hits: set[tuple[bool, int]] = set()
        cells = self._cells
        for cx in range(_cell(x0), _cell(x1) + 1):
            for cy in range(_cell(y0), _cell(y1) + 1):
                for side, k, box in cells.get((cx, cy), ()):
                    if box[0] <= x1 and x0 <= box[2] and box[1] <= y1 and y0 <= box[3]:
                        hits.add((side, k))
        return {
            side: [self.segments[side][k] for s, k in sorted(hits) if s is side]
            for side in (True, False)
        }

    def intersects(
        self, seg: tuple[Point2, Point2], near: dict[bool, list[tuple[Point2, Point2]]]
    ) -> bool:
        for side in (True, False):
            if any(_segments_intersect(bound, seg) and bound[0] != seg[0] for bound in near[side]):
                return True
        if _segments_intersect(seg, self.entry) and _left_of(*self.entry, seg[1]):
            return True
        return _segments_intersect(seg, self.exit) and _left_of(*self.exit, seg[1])

    @staticmethod
    def second_crosses(seg: tuple[Point2, Point2], near: list[tuple[Point2, Point2]]) -> bool:
        return any(
            _segments_intersect(bound, seg) and bound[0] != seg[1] and bound[1] != seg[1]
            for bound in near
        )


def _closest_nonintersecting(
    bounds: _BoundChecker, left: bool, from_index: int, other: Point2, last: Point2
) -> tuple[int, float] | None:
    points = bounds.points[left]
    # The points at or after ``from_index``, nearest ``other`` first (ties by
    # index); popped one by one, as the search seldom reads more than a few.
    order = [(math.dist(points[i], other), i) for i in range(from_index, len(points))]
    heapq.heapify(order)
    best: tuple[int, float] | None = None
    d_last_other = math.dist(other, last)
    while order:
        apart, index = heapq.heappop(order)
        candidate = points[index]
        distance = apart / 2.0
        if best is not None:
            if distance - d_last_other > best[1]:
                break
            if best[1] <= distance:
                continue
        midpoint = ((other[0] + candidate[0]) / 2.0, (other[1] + candidate[1]) / 2.0)
        near = bounds.near(last, midpoint, other, candidate)
        if (
            not bounds.intersects((last, midpoint), near)
            and not bounds.second_crosses((other, candidate), near[left])
            and not bounds.second_crosses((candidate, other), near[not left])
        ):
            best = (index, distance)
    return best


def _calculate_centreline(left: _Bound, right: _Bound) -> tuple[Point2, ...]:
    """Lanelet2's computed centreline of a lanelet between ``left`` and
    ``right`` (``calculateCenterline``, as simple-lanelet2 ports it: ties in
    distance broken by index)."""
    lp, rp = left.points, right.points
    if not lp or not rp:
        return ()
    bounds = _BoundChecker(lp, rp)

    def mid(a: Point2, b: Point2) -> Point2:
        return (a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0

    centre = [mid(lp[0], rp[0])]
    lc = rc = 0
    if left.nodes[0] == right.nodes[0]:
        lc = 1
    while True:
        last = centre[-1]
        lcand = (
            _closest_nonintersecting(bounds, True, lc + 1, rp[rc], last) if lc < len(lp) else None
        )
        rcand = (
            _closest_nonintersecting(bounds, False, rc + 1, lp[lc], last)
            if rc < len(rp) and lc < len(lp)
            else None
        )
        if lcand is not None and (rcand is None or lcand[1] <= rcand[1]):
            centre.append(mid(lp[lcand[0]], rp[rc]))
            lc = lcand[0]
        elif rcand is not None and (lcand is None or lcand[1] > rcand[1]):
            centre.append(mid(lp[lc], rp[rcand[0]]))
            rc = rcand[0]
        else:
            break
    if not (lc == len(lp) - 1 and rc == len(rp) - 1):
        centre.append(mid(lp[-1], rp[-1]))
    return tuple(centre)


def _length(points: Sequence[Point2]) -> float:
    return sum(math.dist(a, b) for a, b in zip(points, points[1:], strict=False))


def _arc_length(points: Sequence[Point2], p: Point2) -> float:
    """Lanelet2's ``toArcCoordinates(...).length``."""
    found = _closest_segment(p, points)
    if found is None:
        return 0.0
    i, q = found
    return _length(points[: i + 1]) + math.dist(points[i], q)


def _heading_at(points: Sequence[Point2], s: float) -> float:
    """The centreline's direction (rad) at arc length ``s``: a vertex belongs
    to the segment that starts there; past the end, the last real segment's."""
    travelled = 0.0
    last: float | None = None
    for (x0, y0), (x1, y1) in zip(points, points[1:], strict=False):
        span = math.hypot(x1 - x0, y1 - y0)
        if span > 0.0:
            last = math.atan2(y1 - y0, x1 - x0)
            if travelled + span > s + _VERTEX_TOLERANCE_M:
                return last
        travelled += span
    if last is not None:
        return last
    (x0, y0), (x1, y1) = points[-2], points[-1]
    return math.atan2(y1 - y0, x1 - x0)


def _normalize_angle(angle: float) -> float:
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return -math.pi if wrapped >= math.pi else wrapped


def _stations(points: Sequence[Point2]) -> list[float]:
    stations = [0.0]
    for p, q in zip(points, points[1:], strict=False):
        stations.append(stations[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
    return stations


def _polyline_crossings(
    a: Sequence[Point2], b: Sequence[Point2]
) -> Iterator[tuple[int, float, int, float]]:
    """Where the polylines ``a`` and ``b`` cross or touch: ``(i, fa, j, fb)``
    of each crossing of segment ``i`` of ``a`` with segment ``j`` of ``b``,
    by ``i`` and then ``j``: the framework's ``polyline_crossings``, every
    pair whose boxes meet intersected at once."""
    if len(a) < 2 or len(b) < 2:
        return
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    p0, p1 = pa[:-1, None, :], pa[1:, None, :]
    q0, q1 = pb[None, :-1, :], pb[None, 1:, :]
    lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
    apart = (
        (np.maximum(q0[..., 0], q1[..., 0]) < lo[..., 0] - 1e-9)
        | (np.minimum(q0[..., 0], q1[..., 0]) > hi[..., 0] + 1e-9)
        | (np.maximum(q0[..., 1], q1[..., 1]) < lo[..., 1] - 1e-9)
        | (np.minimum(q0[..., 1], q1[..., 1]) > hi[..., 1] + 1e-9)
    )
    rx, ry = p1[..., 0] - p0[..., 0], p1[..., 1] - p0[..., 1]
    sx, sy = q1[..., 0] - q0[..., 0], q1[..., 1] - q0[..., 1]
    denom = rx * sy - ry * sx
    qpx, qpy = q0[..., 0] - p0[..., 0], q0[..., 1] - p0[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        fa = (qpx * sy - qpy * sx) / denom
        fb = (qpx * ry - qpy * rx) / denom
    hit = (
        ~apart
        & (np.abs(denom) >= 1e-12)
        & (fa >= -1e-9)
        & (fa <= 1.0 + 1e-9)
        & (fb >= -1e-9)
        & (fb <= 1.0 + 1e-9)
    )
    for i, j in zip(*np.nonzero(hit), strict=True):
        yield int(i), float(fa[i, j]), int(j), float(fb[i, j])


def _distance_to_segment(p: Point2, a: Point2, b: Point2) -> float:
    return math.dist(p, _project_onto_segment(p, a, b))


def _orientations(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """:func:`_orientation` of each ``(p, q, r)``, broadcast."""
    value = (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
        r[..., 0] - p[..., 0]
    )
    return np.sign(value)


def _strictly_inside(points: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Whether each of ``points`` (``(K, 2)``) lies in ``ring`` and not on its
    boundary (the even-odd rule; within 1e-12 m of an edge is on it)."""
    a = ring[None, :, :]
    b = np.roll(ring, -1, axis=0)[None, :, :]
    p = points[:, None, :]
    v = b - a
    w = p - a
    c1 = w[..., 0] * v[..., 0] + w[..., 1] * v[..., 1]
    c2 = v[..., 0] * v[..., 0] + v[..., 1] * v[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where((c1 <= 0.0) | (c2 <= c1), 0.0, c1 / c2)
    projected = np.where(
        (c1 <= 0.0)[..., None], a, np.where((c2 <= c1)[..., None], b, a + t[..., None] * v)
    )
    on_edge = np.any(np.hypot(*np.moveaxis(p - projected, -1, 0)) < 1e-12, axis=1)
    # Even-odd, each vertex against the one before it.
    e0 = ring[None, :, :]
    e1 = np.roll(ring, 1, axis=0)[None, :, :]
    crosses = (e0[..., 1] > p[..., 1]) != (e1[..., 1] > p[..., 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        x = (e1[..., 0] - e0[..., 0]) * (p[..., 1] - e0[..., 1]) / (e1[..., 1] - e0[..., 1]) + e0[
            ..., 0
        ]
    inside = np.count_nonzero(crosses & (p[..., 0] < x), axis=1) % 2 == 1
    return inside & ~on_edge


class _Ring:
    """A ring (``(N, 2)``) with what :func:`_strictly_inside` asks of it
    worked out once, to ask of one point at a time, as a policy step asks of
    each of its route's points: the same arithmetic on the same numbers, so
    the same answer, without the arrays rebuilt for every point."""

    __slots__ = ("_ax", "_ay", "_bx", "_by", "_c2", "_e1y", "_ex", "_ey", "_vx", "_vy")

    def __init__(self, ring: np.ndarray) -> None:
        ring = np.asarray(ring, dtype=np.float64).reshape(-1, 2)
        a = ring
        b = np.roll(ring, -1, axis=0)
        v = b - a
        e1 = np.roll(ring, 1, axis=0)
        self._ax, self._ay = a[:, 0].copy(), a[:, 1].copy()
        self._bx, self._by = b[:, 0].copy(), b[:, 1].copy()
        self._vx, self._vy = v[:, 0].copy(), v[:, 1].copy()
        self._c2 = self._vx * self._vx + self._vy * self._vy
        self._e1y = e1[:, 1].copy()
        self._ex = e1[:, 0] - a[:, 0]
        self._ey = e1[:, 1] - a[:, 1]

    def strictly_contains(self, x: float, y: float) -> bool:
        """``_strictly_inside([[x, y]], ring)[0]``."""
        ax, ay = self._ax, self._ay
        # Even-odd first: a point outside needs no boundary test.
        crosses = (ay > y) != (self._e1y > y)
        if not crosses.any():
            return False
        with np.errstate(divide="ignore", invalid="ignore"):
            at = self._ex * (y - ay) / self._ey + ax
        if np.count_nonzero(crosses & (x < at)) % 2 != 1:
            return False
        vx, vy, c2 = self._vx, self._vy, self._c2
        c1 = (x - ax) * vx + (y - ay) * vy
        before = c1 <= 0.0
        past = c2 <= c1
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(before | past, 0.0, c1 / c2)
        px = np.where(before, ax, np.where(past, self._bx, ax + t * vx))
        py = np.where(before, ay, np.where(past, self._by, ay + t * vy))
        return not bool(np.any(np.hypot(x - px, y - py) < 1e-12))


#: The side of a :class:`_BoxGrid` cell, m: about a lanelet's length.
_GRID_CELL_M = 32.0
#: A box over more cells than this is tested for every point instead.
_GRID_MAX_CELLS = 4096


class _BoxGrid:
    """Which of a set of boxes (``(N, 4)``: ``x0, y0, x1, y1``) hold a point,
    closed as ``x0 <= x <= x1 and y0 <= y <= y1``: the indices, ascending,
    that testing every box finds, found by testing only the boxes over the
    point's cell of a grid. A box lies over every cell between its corners'
    (division and ``floor`` keep the order of the numbers they are given), so
    no box holding a point is left out of its cell."""

    def __init__(self, boxes: np.ndarray) -> None:
        self._boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        self._cells: dict[tuple[int, int], list[tuple[int, float, float, float, float]]] = {}
        #: The boxes tested for every point: one with a corner not finite
        #: (that holds nothing, unless it is infinite) or over too many cells.
        self._always: list[tuple[int, float, float, float, float]] = []
        for k, (x0, y0, x1, y1) in enumerate(self._boxes.tolist()):
            entry = (k, x0, y0, x1, y1)
            if not all(math.isfinite(c) for c in (x0, y0, x1, y1)):
                self._always.append(entry)
                continue
            i0, i1 = math.floor(x0 / _GRID_CELL_M), math.floor(x1 / _GRID_CELL_M)
            j0, j1 = math.floor(y0 / _GRID_CELL_M), math.floor(y1 / _GRID_CELL_M)
            if (i1 - i0 + 1) * (j1 - j0 + 1) > _GRID_MAX_CELLS:
                self._always.append(entry)
                continue
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    self._cells.setdefault((i, j), []).append(entry)

    def holding(self, x: float, y: float) -> list[int]:
        """The boxes holding ``(x, y)``, ascending."""
        if not (math.isfinite(x) and math.isfinite(y)):
            b = self._boxes
            near = (b[:, 0] <= x) & (x <= b[:, 2]) & (b[:, 1] <= y) & (y <= b[:, 3])
            return [int(k) for k in np.flatnonzero(near)]
        cell = self._cells.get((math.floor(x / _GRID_CELL_M), math.floor(y / _GRID_CELL_M)), [])
        found = [k for k, x0, y0, x1, y1 in cell if x0 <= x <= x1 and y0 <= y <= y1]
        if self._always:
            found.extend(k for k, x0, y0, x1, y1 in self._always if x0 <= x <= x1 and y0 <= y <= y1)
            found.sort()
        return found


def _interiors_intersect(a: Sequence[Point2], b: Sequence[Point2]) -> bool:
    """Whether two rings share interior area (Boost's ``T********``): two
    edges cross at a point inside both, or a vertex of one lies strictly in
    the other."""
    if len(a) < 3 or len(b) < 3:
        return False
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    a0, a1 = pa[:, None, :], np.roll(pa, -1, axis=0)[:, None, :]
    b0, b1 = pb[None, :, :], np.roll(pb, -1, axis=0)[None, :, :]
    o1, o2 = _orientations(a0, a1, b0), _orientations(a0, a1, b1)
    o3, o4 = _orientations(b0, b1, a0), _orientations(b0, b1, a1)
    proper = (o1 != 0) & (o2 != 0) & (o3 != 0) & (o4 != 0) & (o1 != o2) & (o3 != o4)
    if proper.any():
        return True
    return bool(_strictly_inside(pa, pb).any() or _strictly_inside(pb, pa).any())


# -- the routing graph -----------------------------------------------------------

#: ``lanelet_junction.MAX_APPROACH_LANELETS`` of autoware_carla_scenario: how
#: many tagged lanelets the flare rule reads.
MAX_APPROACH_LANELETS = 64


def _can_pass(view: _View) -> bool:
    """Whether a vehicle may use ``view`` (German traffic rules)."""
    tags = view.tags
    if view.inverted:
        if "one_way" in tags:
            one_way = _as_bool(tags["one_way"])
            if one_way is None or one_way:
                return False
        elif any(key.startswith("one_way") for key in tags):
            if _resolve_override(tags, "one_way", "one_way:vehicle", True):
                return False
        else:
            return False
    if any(key.startswith("participant") for key in tags):
        return _resolve_override(tags, "participant", "participant:vehicle", False)
    return tags.get("subtype", "") in _VEHICLE_SUBTYPES


def _follows(prev: _View, nxt: _View) -> bool:
    return (
        bool(prev.left.nodes and prev.right.nodes and nxt.left.nodes and nxt.right.nodes)
        and prev.left.nodes[-1] == nxt.left.nodes[0]
        and prev.right.nodes[-1] == nxt.right.nodes[0]
    )


def _boxes_meet(a: tuple[float, ...], b: tuple[float, ...]) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _overlaps(a: _View, b: _View) -> bool:
    """Lanelet2's ``overlaps2d`` of two different lanelets."""
    if (
        a.right.same(b.left)
        or a.left.same(b.right)
        or a.left.invert().same(b.left)
        or a.right.invert().same(b.right)
        or _follows(a, b)
        or _follows(b, a)
        or _follows(a.invert(), b)
        or _follows(b.invert(), a)
    ):
        return False
    if not _boxes_meet(a.box(), b.box()):
        return False
    return _interiors_intersect(a.outline(), b.outline())


class _Graph:
    """A German routing graph for a vehicle: its successors, predecessors and
    conflicts."""

    def __init__(self, lanelets: dict[int, _Lanelet]) -> None:
        vertices: list[_View] = []
        self.both_ways: set[int] = set()
        for key in sorted(lanelets):
            forward = _View(lanelets[key])
            if not _can_pass(forward):
                continue
            vertices.append(forward)
            if _can_pass(forward.invert()):
                vertices.append(forward.invert())
                self.both_ways.add(key)
        self.vertices = vertices
        self._index = {(v.id, v.inverted): i for i, v in enumerate(vertices)}
        by_front: dict[tuple[str, str], list[int]] = {}
        for i, v in enumerate(vertices):
            if v.left.nodes and v.right.nodes:
                by_front.setdefault((v.left.nodes[0], v.right.nodes[0]), []).append(i)
        self._successors: list[list[int]] = [[] for _ in vertices]
        self._predecessors: list[list[int]] = [[] for _ in vertices]
        for i, v in enumerate(vertices):
            if not (v.left.nodes and v.right.nodes):
                continue
            for j in by_front.get((v.left.nodes[-1], v.right.nodes[-1]), ()):
                if i != j and _follows(v, vertices[j]):
                    self._successors[i].append(j)
                    self._predecessors[j].append(i)
        # A neighbour in the vehicle's direction shares a bound with it, the
        # same way round: Lanelet2's left/right and adjacentLeft/Right.
        by_right: dict[tuple[str, bool], int] = {}
        by_left: dict[tuple[str, bool], int] = {}
        for i, v in enumerate(vertices):
            by_right.setdefault((v.right.way, v.right.inverted), i)
            by_left.setdefault((v.left.way, v.left.inverted), i)
        self._beside: list[tuple[int | None, int | None]] = [
            (
                by_right.get((v.left.way, v.left.inverted)),
                by_left.get((v.right.way, v.right.inverted)),
            )
            for v in vertices
        ]
        self._approach: dict[int, bool] = {}
        self._approach_cut: dict[int, bool] = {}
        forward_ids = [v for v in vertices if not v.inverted]
        self._forward = forward_ids
        self._boxes = np.array([v.box() for v in forward_ids], dtype=np.float64).reshape(-1, 4)

    def _find(self, view: _View) -> int | None:
        return self._index.get((view.id, view.inverted))

    def following(self, view: _View) -> list[_View]:
        i = self._find(view)
        return [] if i is None else [self.vertices[j] for j in self._successors[i]]

    def previous(self, view: _View) -> list[_View]:
        i = self._find(view)
        return [] if i is None else [self.vertices[j] for j in self._predecessors[i]]

    def beside(self, view: _View) -> list[_View]:
        """Its neighbours to the left and the right, in its direction."""
        i = self._find(view)
        if i is None:
            return []
        return [self.vertices[j] for j in self._beside[i] if j is not None]

    def is_junction(self, view: _View) -> bool:
        """``lanelet_junction.is_junction_lanelet`` of autoware_carla_scenario:
        a ``turn_direction`` tag on a lanelet that is no approach lane -- one
        abreast of an untagged lane (a turn pocket), or a flare forking off a
        lane into approach lanes, read as far as
        :data:`MAX_APPROACH_LANELETS` tagged lanelets (#3083)."""
        if "turn_direction" not in view.tags:
            return False
        i = self._find(view)
        return i is None or not self._is_approach(i)

    def _settled(self, i: int) -> bool | None:
        if "turn_direction" not in self.vertices[i].tags:
            return False
        if any(
            j is not None and "turn_direction" not in self.vertices[j].tags for j in self._beside[i]
        ):
            return True
        return None

    def _is_approach(self, i: int) -> bool:
        if i in self._approach:
            return self._approach[i]
        if i in self._approach_cut:
            return self._approach_cut[i]
        settled = self._settled(i)
        if settled is not None:
            self._approach[i] = settled
            return settled
        # The unsettled lanelets joined to it along the following and the
        # previous lanelets, in id order, as the framework walks them.
        key = self._key
        order = [i]
        reached = {i}
        into: dict[int, bool] = {}
        out_of: dict[int, bool] = {}
        truncated = False
        for current in order:  # grows as it is walked
            for links, outside, forward in (
                (self._successors[current], into, True),
                (self._predecessors[current], out_of, False),
            ):
                for other in sorted(links, key=key):
                    if other in reached or other in outside:
                        continue
                    answer = self._settled(other)
                    if answer is None and len(order) < MAX_APPROACH_LANELETS:
                        reached.add(other)
                        order.append(other)
                    elif answer is None:
                        truncated = True
                        outside[other] = False
                    elif forward or answer:
                        outside[other] = answer
                    else:
                        # The lane a flare forks off goes on untagged.
                        outside[other] = any(
                            "turn_direction" not in self.vertices[j].tags
                            for j in self._successors[other]
                        )
        flare = _flares(order, self._successors, self._predecessors, into, out_of)
        if truncated:
            self._approach_cut[i] = flare[i]
        else:
            self._approach.update(flare)
        return flare[i]

    def _key(self, i: int) -> tuple[int, bool]:
        return self.vertices[i].id, self.vertices[i].inverted

    def conflicting(self, view: _View, keep: Callable[[_View], bool]) -> list[_View]:
        """The lanelets conflicting with ``view`` that ``keep`` keeps: asked
        first, as the overlap test is the dear one."""
        if self._find(view) is None:
            return []
        x0, y0, x1, y1 = view.box()
        b = self._boxes
        near = np.flatnonzero((b[:, 0] <= x1) & (x0 <= b[:, 2]) & (b[:, 1] <= y1) & (y0 <= b[:, 3]))
        candidates: set[int] = set()
        for k in near.tolist():
            hit = self._forward[k]
            for other in (hit, hit.invert()):
                index = self._find(other)
                if index is not None:
                    candidates.add(index)
        index = self._find(view.invert())
        if index is not None:
            candidates.add(index)
        found: list[_View] = []
        for index in sorted(candidates):
            other = self.vertices[index]
            if not keep(other):
                continue
            if other.id == view.id:
                if other.inverted != view.inverted and view.id in self.both_ways:
                    found.append(other)
            elif _overlaps(view, other):
                found.append(other)
        return found


# -- the stop-line index -----------------------------------------------------------


class _Record(NamedTuple):
    kind: str
    element_id: int
    line_id: int
    lanelet_id: int
    s: float
    inside_junction: bool
    points: tuple[Point2, ...]


def _least(order: list[int], links: list[list[int]], outside: dict[int, bool]) -> dict[int, bool]:
    """``lanelet_junction._least`` of autoware_carla_scenario."""
    holds = dict.fromkeys(order, False)
    changed = True
    while changed:
        changed = False
        for current in order:
            if holds[current] or not links[current]:
                continue
            if all(holds[o] if o in holds else outside[o] for o in links[current]):
                holds[current] = True
                changed = True
    return holds


def _flares(
    order: list[int],
    ahead: list[list[int]],
    behind: list[list[int]],
    into: dict[int, bool],
    out_of: dict[int, bool],
) -> dict[int, bool]:
    """``lanelet_junction._flares`` of autoware_carla_scenario: leading only
    into approach lanes, and coming only from them or the lane they fork off."""
    downstream = _least(order, ahead, into)
    upstream = _least(order, behind, out_of)
    flare = {k: downstream[k] and upstream[k] for k in order}
    changed = True
    while changed:
        changed = False
        for current in order:
            if flare[current] and not (
                all(flare[o] if o in flare else into[o] for o in ahead[current])
                and all(flare[o] if o in flare else out_of[o] for o in behind[current])
            ):
                flare[current] = False
                changed = True
    return flare


def _is_junction(graph: _Graph, view: _View) -> bool:
    """Whether ``view`` lies in a junction (:meth:`_Graph.is_junction`)."""
    return graph.is_junction(view)


def _is_road(view: _View) -> bool:
    return view.tags.get("subtype") not in _NOT_ROADS


class _Index:
    """``route/stop_index.StopLineIndex`` of autoware_carla_scenario, as far as
    :func:`unsignalled_stop_lines` asks it."""

    def __init__(self, lanelet_map: _Map) -> None:
        self.map = lanelet_map
        self.graph = _Graph(lanelet_map.lanelets)
        self._lengths: dict[int, float] = {}
        self._following: dict[int, list[_View]] = {}
        self._conflict_s: dict[int, float | None] = {}
        self._entry_start: dict[int, float | None] = {}

    # -- the features asked of the map ----------------------------------------

    def length(self, view: _View) -> float:
        found = self._lengths.get(view.id)
        if found is None:
            found = _length(view.centreline())
            self._lengths[view.id] = found
        return found

    def following(self, view: _View) -> list[_View]:
        found = self._following.get(view.id)
        if found is None:
            found = sorted(self.graph.following(view), key=lambda v: v.id)
            self._following[view.id] = found
        return list(found)

    def previous(self, view: _View) -> list[_View]:
        return sorted(self.graph.previous(view), key=lambda v: v.id)

    # -- what an element is ------------------------------------------------------

    def _kind(self, element: _Element | None) -> str | None:
        if element is None:
            return None
        subtype = element.tags.get("subtype", "")
        # MapFeatures.is_traffic_light: the subtype, or a class named for one
        # (Autoware's virtual traffic light).
        if subtype in ("traffic_light", "virtual_traffic_light"):
            return TRAFFIC_LIGHT
        if subtype == "traffic_sign":
            return STOP_SIGN if self._sign_type(element) in STOP_SIGN_TYPES else None
        if subtype == ROAD_MARKING:
            return ROAD_MARKING
        if subtype == DETECTION_AREA:
            return DETECTION_AREA
        return None

    def _sign_type(self, element: _Element) -> str:
        found = element.tags.get("sign_type", "")
        if found:
            return found
        for kind, ref in element.parameters.get("refers", ()):
            subtype = self.map.parameter_tags(kind, ref).get("subtype", "")
            if subtype:
                return subtype
        return ""

    def _lines(self, element: _Element) -> list[tuple[int, tuple[Point2, ...]]]:
        """``regulatory_element_stop_lines``: a light's stop line, a sign's or
        a detection area's ``ref_line`` lines, a road marking's ``stop_line``."""
        subtype = element.tags.get("subtype", "")
        refs: list[str] = []
        if subtype in ("traffic_light", "right_of_way"):
            first = element.parameters.get("ref_line", [])[:1]
            refs += [ref for kind, ref in first if kind == "way"]
        if subtype in ("traffic_sign", "detection_area"):
            refs += [ref for kind, ref in element.parameters.get("ref_line", ()) if kind == "way"]
        if subtype == "road_marking":
            refs += [
                ref
                for kind, ref in element.parameters.get("refers", ())
                if kind == "way" and self.map.way_tags(ref).get("type") == "stop_line"
            ]
        seen: set[str] = set()
        lines = []
        for ref in refs:
            if ref not in seen:
                seen.add(ref)
                lines.append((int(ref), self.map.way_points(ref)))
        return lines

    # -- building ----------------------------------------------------------------

    def _line_s(self, view: _View, line: Sequence[Point2], length: float) -> float:
        mx = sum(p[0] for p in line) / len(line)
        my = sum(p[1] for p in line) / len(line)
        centre = view.centreline()
        s = min(max(_arc_length(centre, (mx, my)), 0.0), _length(centre))
        if s <= 0.0 or s >= length:
            at_start = s <= 0.0
            heading = _heading_at(centre, 0.0 if at_start else math.inf)
            ex, ey = centre[0] if at_start else centre[-1]
            beyond = (mx - ex) * math.cos(heading) + (my - ey) * math.sin(heading)
            if at_start and beyond < -_ON_STOP_LINE_M:
                return -math.inf
            if not at_start and beyond > _ON_STOP_LINE_M:
                return math.inf
        return s

    def records(self) -> list[_Record]:
        placed: dict[tuple[int, int], tuple[str, int, int, _View, float, tuple[Point2, ...]]] = {}
        # Another kind's line only matters where it takes an unsignalised
        # line's place (``_RANK``), and is only placed then: placing a line
        # needs the centrelines about it, the costly part on a large map.
        unsignalised = {
            line_id
            for lanelet in self.map.lanelets.values()
            for element in lanelet.elements
            if element is not None and self._kind(element) in UNSIGNALISED_KINDS
            for line_id, _ in self._lines(element)
        }
        for key in sorted(self.map.lanelets):
            lanelet = _View(self.map.lanelets[key])
            for element in lanelet.base.elements:
                kind = self._kind(element)
                if kind is None or element is None:
                    continue
                for line_id, points in self._lines(element):
                    if len(points) < 2 or line_id not in unsignalised:
                        continue
                    s = self._line_s(lanelet, points, self.length(lanelet))
                    if math.isfinite(s):
                        across = [(lanelet, s)]
                    else:
                        others = self.previous(lanelet) if s < 0 else self.following(lanelet)
                        across = [
                            (other, self._line_s(other, points, self.length(other)))
                            for other in others
                        ]
                    for where, at in across:
                        if not math.isfinite(at):
                            continue
                        pair = (line_id, where.id)
                        held = placed.get(pair)
                        if held is None or _RANK[kind] < _RANK[held[0]]:
                            placed[pair] = (
                                kind,
                                element.id,
                                line_id,
                                where,
                                min(max(at, 0.0), self.length(where)),
                                points,
                            )
        records = []
        for kind, element_id, line_id, where, s, points in placed.values():
            crossed = _View(self.map.lanelets[where.id])
            inside = False
            # Only an unsignalised line's is asked (:meth:`unsignalled`): a
            # light's line is never kept, wherever it lies.
            if kind in UNSIGNALISED_KINDS and _is_junction(self.graph, crossed):
                inside = not math.isfinite(self._entry_m(crossed, s))
            records.append(_Record(kind, element_id, line_id, where.id, s, inside, points))
        return records

    def _entry_m(self, lanelet: _View, s: float) -> float:
        start = self._entry_start_of(lanelet, set())
        if start is None:
            return math.inf
        into = start + s
        if into <= ENTRY_FALLBACK_M + _ON_LINE_M:
            return into
        conflict = self._first_conflict(lanelet)
        if conflict is None or s < conflict:
            return into
        return math.inf

    def _entry_start_of(self, lanelet: _View, seen: set[int]) -> float | None:
        key = lanelet.id
        if key in self._entry_start:
            return self._entry_start[key]
        if key in seen:
            return None
        seen.add(key)
        before = self.previous(lanelet)
        found: float | None
        if not before or any(not _is_junction(self.graph, p) for p in before):
            found = 0.0
        else:
            starts = []
            for previous in before:
                start = self._entry_start_of(previous, seen)
                if start is None:
                    continue
                conflict = self._first_conflict(previous)
                if conflict is None or conflict >= self.length(previous) - _ON_LINE_M:
                    starts.append(start + self.length(previous))
            found = min(starts) if starts else None
        self._entry_start[key] = found
        return found

    def _first_conflict(self, lanelet: _View) -> float | None:
        key = lanelet.id
        if key in self._conflict_s:
            return self._conflict_s[key]
        siblings = {other.id for p in self.previous(lanelet) for other in self.following(p)}
        own = lanelet.centreline()
        stations = _stations(own)
        first: float | None = None
        # The routing graph's conflicts, those of another approach's ways
        # through the junction kept (asked once a lanelet, as this is).
        for other in self.graph.conflicting(
            lanelet,
            lambda other: (
                other.id not in siblings and _is_road(other) and _is_junction(self.graph, other)
            ),
        ):
            if self._same_approach(lanelet, other):
                continue
            theirs = other.centreline()
            along = _stations(theirs)
            for i, fa, j, fb in _polyline_crossings(own, theirs):
                if first is not None and stations[i] >= first:
                    break
                there = along[j] + fb * (along[j + 1] - along[j])
                if there >= along[-1] - _LEAVING_M:
                    continue
                at = stations[i] + fa * (stations[i + 1] - stations[i])
                if first is None or at < first:
                    first = at
        self._conflict_s[key] = first
        return first

    @staticmethod
    def _same_approach(lanelet: _View, other: _View) -> bool:
        a, b = lanelet.start(), other.start()
        if math.hypot(a[0] - b[0], a[1] - b[1]) > _ABREAST_M:
            return False
        delta = math.degrees(
            _normalize_angle(
                _heading_at(other.centreline(), 0.0) - _heading_at(lanelet.centreline(), 0.0)
            )
        )
        return abs(delta) <= _APPROACH_SAME_MAX_DEG

    # -- reading -----------------------------------------------------------------

    def unsignalled(self) -> list[StopLine]:
        by_line: dict[int, list[_Record]] = {}
        for record in sorted(self.records(), key=lambda r: (r.lanelet_id, r.s, r.line_id)):
            if record.kind in UNSIGNALISED_KINDS and not record.inside_junction:
                by_line.setdefault(record.line_id, []).append(record)
        found = []
        for line_id, records in sorted(by_line.items()):
            records.sort(key=lambda r: r.lanelet_id)
            lanelets = []
            for record in records:
                lanelet = _View(self.map.lanelets[record.lanelet_id])
                lanelets.append(
                    StopLineLanelet(
                        lanelet_id=record.lanelet_id,
                        s=record.s,
                        outline=tuple(lanelet.outline()),
                        heading_rad=_heading_at(lanelet.centreline(), record.s),
                    )
                )
            first = records[0]
            found.append(
                StopLine(
                    kind=first.kind,
                    element_id=first.element_id,
                    line_id=line_id,
                    points=first.points,
                    lanelets=tuple(lanelets),
                )
            )
        return found
