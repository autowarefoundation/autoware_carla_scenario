"""The OpenDRIVE road network the framework reads, behind one API.

Everything in the framework that reads an OpenDRIVE map -- the pose
conversions (:mod:`..coordinate.transform`), the along-road distance
(:mod:`..coordinate.lane_distance`), the conditions addressed by road and
lane, the traffic-light lookups and the z offset -- reads it through
:class:`OpenDriveNetwork` and :class:`OpenDriveRoad`, never through the
library that parsed the file (#3876).

A road answers in its own frame, ``(s, t)`` along and across its reference
line:

* :meth:`OpenDriveRoad.project` -- a point to ``(s, t, heading)``;
* :meth:`OpenDriveRoad.position` -- ``(s, t)`` back to a point;
* :meth:`OpenDriveRoad.lane_at` -- the lane at ``(s, t)``;
* :attr:`OpenDriveRoad.length`, :attr:`OpenDriveRoad.links`,
  :attr:`OpenDriveRoad.lane_sections`.

The types here hold plain data: an XML element, a :class:`ReferenceLine` of
numpy arrays, tuples.  The document is parsed with lxml and each road's
reference line and elevation sampled from its XML by
:mod:`.opendrive_reader` (:func:`open_road_network`); everything else is
computed here with numpy.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Optional, Union

import numpy as np
import numpy.typing as npt

from ..kinematics.angle import normalize_angle_rad
from ..utils.polyline import arc_lengths_2d, foot_on_segments, segment_heading
from .opendrive_reader import check_road, cubic_records, evaluate_cubics, sample_road

if TYPE_CHECKING:
    from lxml import etree

__all__ = [
    "LINK_CONTACT_TOLERANCE_M",
    "OpenDriveLane",
    "OpenDriveLaneSection",
    "OpenDriveNetwork",
    "OpenDriveRoad",
    "ReferenceLine",
    "RoadLink",
    "open_road_network",
]

#: How near (m, on the ground plane) two roads' ends must lie to be taken as
#: touching, where their links do not say which ends meet
#: (:meth:`OpenDriveNetwork.ends_meet`, :meth:`OpenDriveNetwork.linked_end`).
LINK_CONTACT_TOLERANCE_M = 1.0

#: Arc length (m) below which a stretch of reference line has no direction to
#: turn through (:meth:`ReferenceLine.curvature_at`).
_NEAR_ZERO = 1e-9


class ReferenceLine:
    """A road's reference line, sampled in the OpenDRIVE frame.

    ``xy`` ``(N, 2)`` and the elevation ``z`` ``(N,)`` at each vertex, with
    ``N >= 2``; ``s`` (the cumulative plan-view arc length every ``s`` of the
    road is measured along) and the heading of each segment are worked out
    once, on first use.

    Raises:
        ValueError: If there are fewer than two vertices, or not one height
            per vertex.
    """

    def __init__(self, xy: npt.NDArray[np.float64], z: npt.NDArray[np.float64]) -> None:
        if len(xy) < 2 or len(z) != len(xy):
            raise ValueError(
                "a reference line needs two or more vertices, each with a "
                f"height: got {len(xy)} vertices and {len(z)} heights"
            )
        #: The vertices, ``(N, 2)``.
        self.xy = xy
        #: The elevation (m) at each vertex, ``(N,)``.
        self.z = z

    @functools.cached_property
    def s(self) -> npt.NDArray[np.float64]:
        """The arc length (m) at each vertex, from 0."""
        return arc_lengths_2d(self.xy)

    @functools.cached_property
    def headings(self) -> npt.NDArray[np.float64]:
        """The direction (rad) of each segment, ``(N - 1,)``; a segment of zero
        length reads its neighbour's (:func:`..utils.polyline.segment_heading`)."""
        xs, ys = self.xy[:, 0], self.xy[:, 1]
        return np.array(
            [segment_heading(xs, ys, i) for i in range(len(self.xy) - 1)],
            dtype=np.float64,
        )

    @functools.cached_property
    def _segments(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Each segment's vector and length."""
        deltas = np.diff(self.xy, axis=0)
        return deltas, np.linalg.norm(deltas, axis=1)

    @property
    def length(self) -> float:
        """The line's plan-view length (m): where ``s`` ends."""
        return float(self.s[-1])

    def heading_at(self, s: float) -> float:
        """The direction (rad) of the segment *s* lies on (held to the line),
        a vertex belonging to the segment that starts there."""
        arcs = self.s
        s_clamped = float(np.clip(s, arcs[0], arcs[-1]))
        idx = int(np.searchsorted(arcs, s_clamped, side="right")) - 1
        return float(self.headings[max(0, min(idx, len(arcs) - 2))])

    def project(self, x: float, y: float) -> tuple[float, float, float]:
        """``(s, t, heading)`` of the plan-view point ``(x, y)``: the foot of
        the perpendicular on the nearest segment
        (:func:`..utils.polyline.foot_on_segments`), ``t`` positive left of
        that segment's line, the segment's direction."""
        deltas, lengths = self._segments
        _segment, _dist, s, heading, t = foot_on_segments(
            self.xy, self.s, deltas, lengths, x, y
        )
        return s, t, heading

    def position(self, s: float, t: float = 0.0) -> tuple[float, float, float, float]:
        """``(x, y, z, heading)`` at ``(s, t)``: *t* laid off square to the line
        at *s*, positive left; *s* held to the line's ends."""
        arcs = self.s
        x_ref = float(np.interp(s, arcs, self.xy[:, 0]))
        y_ref = float(np.interp(s, arcs, self.xy[:, 1]))
        z_ref = float(np.interp(s, arcs, self.z))
        heading = self.heading_at(s)
        return (
            x_ref + t * (-math.sin(heading)),
            y_ref + t * math.cos(heading),
            z_ref,
            heading,
        )

    def curvature_at(self, s: float) -> Optional[float]:
        """The curvature (1/m, positive bending left) at *s*: the turn between
        the segments either side of the one *s* falls on, over the arc length
        between their midpoints, stepping past segments of zero length.  A
        line of two points is straight.  ``None`` where no two segments of
        non-zero length are left to turn between."""
        line = self.xy
        count = len(line)
        if count < 3:
            return 0.0
        arcs = self.s
        last = count - 2  # the last segment, numbered by the vertex it starts at

        # The segment *s* falls on: the last one starting at or before it.
        low = 0
        high = last
        while low < high:
            middle = (low + high + 1) // 2
            if float(arcs[middle]) <= s:
                low = middle
            else:
                high = middle - 1

        # Its neighbours either side, kept on the line at either end and
        # stepping past any segment of zero length, which has no direction.
        before = max(low - 1, 0)
        after = min(low + 1, last)
        while before >= 0 and float(arcs[before + 1] - arcs[before]) < _NEAR_ZERO:
            before -= 1
        while after <= last and float(arcs[after + 1] - arcs[after]) < _NEAR_ZERO:
            after += 1
        if before < 0 or after > last or after <= before:
            return None

        heading_before = math.atan2(
            float(line[before + 1, 1] - line[before, 1]),
            float(line[before + 1, 0] - line[before, 0]),
        )
        heading_after = math.atan2(
            float(line[after + 1, 1] - line[after, 1]),
            float(line[after + 1, 0] - line[after, 0]),
        )
        span = 0.5 * float(
            arcs[after] + arcs[after + 1] - arcs[before] - arcs[before + 1]
        )
        if span < _NEAR_ZERO:
            return None
        return normalize_angle_rad(heading_after - heading_before) / span


class RoadLink(NamedTuple):
    """One ``<predecessor>`` or ``<successor>`` of a road's ``<link>``, as
    written: a missing attribute is ``None``, for the reader to default."""

    #: ``"predecessor"`` or ``"successor"``.
    direction: str
    #: ``elementType``: ``"road"`` or ``"junction"``.
    element_type: Optional[str]
    #: ``elementId``.
    element_id: Optional[str]
    #: ``contactPoint``: ``"start"`` or ``"end"``.
    contact_point: Optional[str]


class OpenDriveLane:
    """One lane of a lane section: its OpenDRIVE id and its ``<lane>`` element."""

    def __init__(self, lane_id: int, xml: etree._Element) -> None:
        #: The OpenDRIVE lane id: positive left of the reference line,
        #: negative right of it.
        self.id = lane_id
        #: The ``<lane>`` element (its ``type``, its ``<width>`` records).
        self.xml = xml

    @functools.cached_property
    def _widths(self) -> npt.NDArray[np.float64]:
        return cubic_records(self.xml.findall("width"), ("sOffset",))

    def width_at(self, ds: float) -> float:
        """The lane's width (m) *ds* past its section's start: the ``<width>``
        record in force there (the first, before any starts), 0 without one."""
        return float(evaluate_cubics(self._widths, ds, hold_first=True)[0])

    def __repr__(self) -> str:
        return f"OpenDriveLane(id={self.id})"


class OpenDriveLaneSection:
    """One ``<laneSection>``: where it starts and its lanes on either side,
    innermost first."""

    def __init__(
        self,
        s: float,
        left_lanes: tuple[OpenDriveLane, ...],
        right_lanes: tuple[OpenDriveLane, ...],
    ) -> None:
        #: Where along its road it starts (m).
        self.s = s
        #: The lanes left of the reference line, innermost first.
        self.left_lanes = left_lanes
        #: The lanes right of the reference line, innermost first.
        self.right_lanes = right_lanes

    @classmethod
    def from_xml(cls, xml: etree._Element) -> OpenDriveLaneSection:
        """The ``<laneSection>`` *xml*, each side's lanes ordered by ``|id|``."""

        def side(name: str) -> tuple[OpenDriveLane, ...]:
            lanes = sorted(
                xml.findall(f"{name}/lane"),
                key=lambda lane: abs(int(lane.attrib["id"])),
            )
            return tuple(OpenDriveLane(int(lane.attrib["id"]), lane) for lane in lanes)

        return cls(float(xml.attrib.get("s", "0.0")), side("left"), side("right"))

    def __repr__(self) -> str:
        left = [lane.id for lane in self.left_lanes]
        right = [lane.id for lane in self.right_lanes]
        return f"OpenDriveLaneSection(s={self.s}, left={left}, right={right})"


class OpenDriveRoad:
    """One ``<road>``: its XML, its reference line and its lanes.

    *lane_sections* default to those *xml* holds; given, they are used as
    they are.
    """

    def __init__(
        self,
        xml: etree._Element,
        reference_line: ReferenceLine,
        lane_sections: Optional[tuple[OpenDriveLaneSection, ...]] = None,
    ) -> None:
        #: The ``<road>`` element (``rule``, ``junction``, ``<planView>``...).
        self.xml = xml
        #: The reference line every ``s`` and ``t`` of the road is measured on.
        self.reference_line = reference_line
        if lane_sections is not None:
            self.lane_sections = lane_sections

    @functools.cached_property
    def lane_sections(self) -> tuple[OpenDriveLaneSection, ...]:
        """The road's lane sections in the document's order; empty when it has
        none."""
        return tuple(
            OpenDriveLaneSection.from_xml(section)
            for section in self.xml.findall("lanes/laneSection")
        )

    @functools.cached_property
    def links(self) -> tuple[RoadLink, ...]:
        """The road's ``<link>``: its predecessors, then its successors, each
        in the document's order."""
        link = self.xml.find("link")
        if link is None:
            return ()
        return tuple(
            RoadLink(
                direction,
                element.attrib.get("elementType"),
                element.attrib.get("elementId"),
                element.attrib.get("contactPoint"),
            )
            for direction in ("predecessor", "successor")
            for element in link.findall(direction)
        )

    @functools.cached_property
    def _lane_offsets(self) -> npt.NDArray[np.float64]:
        return cubic_records(self.xml.findall("lanes/laneOffset"), ("s",))

    @property
    def length(self) -> float:
        """The road's length (m): its reference line's, which ``s`` runs to."""
        return self.reference_line.length

    def project(self, x: float, y: float) -> tuple[float, float, float]:
        """``(s, t, heading)`` of the OpenDRIVE-frame point ``(x, y)`` on this
        road (:meth:`ReferenceLine.project`)."""
        return self.reference_line.project(x, y)

    def position(self, s: float, t: float = 0.0) -> tuple[float, float, float, float]:
        """``(x, y, z, heading)`` of ``(s, t)`` on this road
        (:meth:`ReferenceLine.position`)."""
        return self.reference_line.position(s, t)

    def lane_offset_at(self, s: float) -> float:
        """The road's ``<laneOffset>`` at *s*: how far (m) its lanes sit left of
        the reference line.  Zero when no record is in force."""
        return float(evaluate_cubics(self._lane_offsets, s, hold_first=False)[0])

    def lane_section_at(self, s: float) -> Optional[OpenDriveLaneSection]:
        """The lane section in force at *s* (the first, before any starts);
        ``None`` when the road has none."""
        sections = self.lane_sections
        if not sections:
            return None
        active = sections[0]
        for section in sections:
            if section.s <= s:
                active = section
            else:
                break
        return active

    def lane_edges(self, s: float, left: bool) -> list[tuple[int, float]]:
        """``(lane_id, outer |t|)`` of each lane on one side at *s*, measured
        from the lane offset line, innermost first; empty without lanes."""
        section = self.lane_section_at(s)
        if section is None:
            return []
        ds = s - section.s
        edges: list[tuple[int, float]] = []
        outer = 0.0
        for lane in section.left_lanes if left else section.right_lanes:
            outer += lane.width_at(ds)
            edges.append((lane.id, outer))
        return edges

    def side_width(self, s: float, left: bool) -> float:
        """Total width (m) of the lanes on one side at *s*."""
        edges = self.lane_edges(s, left)
        return edges[-1][1] if edges else 0.0

    def lane_at(self, s: float, t: float) -> int:
        """The lane at ``(s, t)``, *t* measured from the reference line.

        Lanes stack outwards from the lane offset line, each as wide as its
        ``<width>`` says at *s*: positive ``t`` walks the left lanes, negative
        the right ones.  A point beyond the outermost lane is given that lane;
        one on a side with no lanes -- just across the offset line of a
        one-sided road -- the innermost lane of the other side, not the
        centre lane 0, which no vehicle drives on.  0 when neither side has a
        lane.
        """
        t_lane = t - self.lane_offset_at(s)
        edges = self.lane_edges(s, t_lane >= 0.0)
        if not edges:
            other = self.lane_edges(s, t_lane < 0.0)
            return other[0][0] if other else 0
        for lane_id, outer in edges:
            if abs(t_lane) < outer:
                return lane_id
        return edges[-1][0]

    def __repr__(self) -> str:
        return (
            f"OpenDriveRoad(id={self.xml.get('id')!r}, "
            f"vertices={len(self.reference_line.xy)})"
        )


class OpenDriveNetwork:
    """An OpenDRIVE document as the framework reads it: its XML root and its
    roads by id.

    *roads* may be a zero-argument callable, called on first use of
    :attr:`roads`, so a caller that reads only the document (its controllers
    and signals) never samples a reference line.  *root* is the document the
    roads are read from.
    """

    def __init__(
        self,
        root: etree._Element,
        roads: Union[
            Mapping[str, OpenDriveRoad], Callable[[], Mapping[str, OpenDriveRoad]]
        ],
    ) -> None:
        #: The document's ``<OpenDRIVE>`` element: its ``<junction>``s and
        #: ``<controller>``s are read from it.
        self.root = root
        self._roads = roads

    @functools.cached_property
    def roads(self) -> Mapping[str, OpenDriveRoad]:
        """Every road by its OpenDRIVE id, in the document's order."""
        roads = self._roads
        return roads if isinstance(roads, Mapping) else roads()

    def ends_meet(self, road_id: str, end: str, other_id: str, other_end: str) -> bool:
        """Whether the *end* (``"start"`` or ``"end"``) of road *road_id*'s
        reference line lies within :data:`LINK_CONTACT_TOLERANCE_M` of the
        *other_end* of road *other_id*'s."""
        line = self.roads[road_id].reference_line.xy
        other_line = self.roads[other_id].reference_line.xy
        index = 0 if end == "start" else len(line) - 1
        other_index = 0 if other_end == "start" else len(other_line) - 1
        dx = float(line[index, 0]) - float(other_line[other_index, 0])
        dy = float(line[index, 1]) - float(other_line[other_index, 1])
        return math.hypot(dx, dy) <= LINK_CONTACT_TOLERANCE_M

    def linked_end(self, road_id: str, link: RoadLink) -> str:
        """The end (``"start"`` or ``"end"``) of the road *link* names that
        joins road *road_id*, *link* being one of *road_id*'s road links.

        *link* must be a road link (``element_type == "road"``): a junction
        link names no road and has no contact point by design, so leaving
        those out is the caller's job.

        Its ``contactPoint`` where it has one.  Without one (the spec requires
        it on a road link, but a hand-written map may leave it out), the end
        of the far road that lies at the linked end of *road_id* -- its start
        for a predecessor, its end for a successor (:meth:`ends_meet`) --
        and, where geometry does not single one out (neither end or both lie
        there, or a road is missing), the usual convention: a predecessor is
        joined at its end, a successor at its start (#4595).  Reading a
        missing ``contactPoint`` as ``"start"`` either way joined a
        predecessor start to start, so along-road distances across it had the
        wrong sign.
        """
        if link.contact_point is not None:
            return link.contact_point
        predecessor = link.direction == "predecessor"
        conventional = "end" if predecessor else "start"
        other_id = link.element_id
        if other_id is None or road_id not in self.roads or other_id not in self.roads:
            return conventional
        own_end = "start" if predecessor else "end"
        meeting = [
            other_end
            for other_end in ("start", "end")
            if self.ends_meet(road_id, own_end, other_id, other_end)
        ]
        return meeting[0] if len(meeting) == 1 else conventional

    def __repr__(self) -> str:
        if "roads" not in vars(self):
            return "OpenDriveNetwork(not built)"
        return f"OpenDriveNetwork({len(self.roads)} roads)"


def open_road_network(xodr_path: Path) -> OpenDriveNetwork:
    """The OpenDRIVE file at *xodr_path*, parsed, its roads' reference lines
    and elevations sampled from each ``<road>`` on first use of
    :attr:`OpenDriveNetwork.roads` (every
    :data:`.opendrive_reader.RESOLUTION` metres or less, at least twice:
    :func:`.opendrive_reader.sample_road`), each road under its ``id`` in
    the document's order.  The file is read once.

    Every number a road is sampled from is read here, before any is sampled
    (:func:`.opendrive_reader.check_road`), so a broken map is refused when it
    is loaded, not by the first measurement that samples its roads (#4093).

    Raises:
        ValueError: ``OpenDRIVE road ...``, if a road's ``<geometry>`` or
            ``<elevation>`` holds a number that is not finite, or its plan view
            starts, runs or spans beyond
            :data:`.opendrive_reader.ROAD_LENGTH_LIMIT_M`, or a ``<geometry>``
            cannot be read.  A road without ``<geometry>`` is refused only on
            first use of :attr:`OpenDriveNetwork.roads`.
    """
    from lxml import etree  # noqa: PLC0415

    parser = etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=True)
    root = etree.parse(str(xodr_path), parser).getroot()
    for road in root.iterchildren("road"):
        check_road(road)

    def build() -> dict[str, OpenDriveRoad]:
        return {
            str(road.get("id")): OpenDriveRoad(road, ReferenceLine(*sample_road(road)))
            for road in root.iterchildren("road")
        }

    return OpenDriveNetwork(root, build)
