"""What a route search asks of a Lanelet2 map: lanes, junctions, crosswalks.

Everything here works on a lanelet map and its routing graph passed in, in the
Lanelet2 map frame (right-handed, x East, y North), so it is tested on small
synthetic maps.  :class:`MapFeatures` caches the answers per lanelet: a search
asks the same lanelet the same question once per candidate route through it.

The definitions are the ones ``docs/logical_scenarios.md`` states:

* a **junction lanelet** carries a ``turn_direction`` tag;
* the **lanes beside** a lanelet are its same-direction neighbours, counted
  outwards: its routing-graph neighbour (``left()`` / ``adjacentLeft()``,
  lane-changeable or not), else -- on a map whose lanes have bounds of their
  own, unrelated in the graph -- the non-junction road lanelet just beyond
  the outer bound (probed as the opposite lane is) heading within
  :data:`BESIDE_MAX_TURN_DEG` of it;
* the **opposite lane** abreast of a point is a lanelet running the other way
  (heading difference over :data:`OPPOSITE_MIN_TURN_DEG`) next to the
  outermost same-direction lane on either side, there: one sharing that
  lane's outer bound, else one within :data:`OPPOSITE_SEARCH_M` of it -- so a
  map of left-hand traffic (opposite lanes on the right) answers as one of
  right-hand traffic does.  Both lanes are followed along to the lanelet
  actually abreast of the point (:meth:`MapFeatures.abreast`), since the two
  directions of a road are often split into lanelets at different places; a
  lanelet's own opposite lane is the one abreast of its middle;
* the **members** of a junction are the paths through it that are reachable
  from the ego's way through the routing graph's ``conflicting`` relation,
  within :data:`JUNCTION_RADIUS_M`; a member is named by the first junction
  lanelet of its path (where it enters), its **turn** is that of the whole
  path through the junction, and its **approach** is that
  lanelet's heading where it enters, against the ego's (see
  :func:`approach_of`);
* a **crosswalk** (a lanelet of subtype ``crosswalk``) is on the junction's
  **entry** leg when its centreline crosses the ego's path between
  :data:`CROSSWALK_WINDOW_M` before the junction and the middle of the ego's
  way through it, and on the **exit** leg from there to
  :data:`CROSSWALK_WINDOW_M` after it.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterable, Optional, Sequence

# autoware_lanelet2_extension_python must be imported before lanelet2.
from autoware_lanelet2_extension_python.projection import MGRSProjector as _  # noqa: F401
import lanelet2.core
import lanelet2.geometry

from ..kinematics.angle import normalize_angle_rad
from ..lanelet_junction import TURN_DIRECTION_TAG, is_junction_lanelet
from .model import PLACEMENT_SIDES, SIDES, by_traffic, side_by_traffic, side_sign
from ..trajectory.relative_lane import (
    _arc,
    _centreline,
    _end_heading,
    _heading_at,
    _lane_behind,
    _length,
    _neighbour,
    _point_at,
    _start_heading,
    _straightest,
    _turn,
)

if TYPE_CHECKING:
    from lanelet2.core import (
        ConstLanelet,
        ConstLineString3d,
        Lanelet,
        LaneletMap,
        RegulatoryElement,
    )
    from lanelet2.routing import RoutingGraph

    from .sight import Background

__all__ = [
    "APPROACH_OPPOSITE_MIN_DEG",
    "APPROACH_SAME_MAX_DEG",
    "BESIDE_MAX_TURN_DEG",
    "CROSSWALK_WINDOW_M",
    "Crosswalk",
    "JUNCTION_RADIUS_M",
    "JunctionMember",
    "LaneSpan",
    "MERGE_WINDOW_M",
    "MapFeatures",
    "OPPOSITE_MIN_TURN_DEG",
    "OPPOSITE_SEARCH_M",
    "UNSIGNALLED_STOP_SUBTYPES",
    "UnsignalledStopLine",
    "approach_of",
    "junction_turn",
    "paths_from_left",
    "polylines_cross",
    "shared_lead",
    "unsignalled_stop_lines",
]

#: The most lanelets a path through a junction is walked over: the lanelet
#: before it, its junction lanelets, the one after (:meth:`MapFeatures.path_lanelets`).
MAX_PATH_LANELETS = 8

#: A stop line further than this (m) beyond a lanelet's end is not on it.
_ON_STOP_LINE_M = 0.1

#: How far (m) into a junction lanelet a stop line it owns may lie and still
#: be the stop line of the lane leading into it: Autoware maps put the stop
#: line on the junction lanelet, at its entry (:meth:`MapFeatures.approach_stop_lines`).
_ENTRY_STOP_LINE_M = 2.0

#: Entering within this many degrees of the ego's own heading is the ego's
#: approach; ignored.
APPROACH_SAME_MAX_DEG = 45.0
#: Entering at more than this many degrees from it is the opposite approach;
#: between the two is the left (heading clockwise of the ego's, i.e. coming
#: from its left) or the right.
APPROACH_OPPOSITE_MIN_DEG = 135.0
#: Roads meeting a junction whose directions out of it (where its paths enter
#: and leave it) are within this many degrees are one arm of it.
JUNCTION_ARM_MERGE_DEG = 30.0
#: Two arms of a junction less than this many degrees from straight through
#: each other (from 180 deg apart) are in line: the bar of a T.
JUNCTION_ARM_IN_LINE_DEG = 30.0
#: How far (m) from the ego's way through a junction another junction lanelet
#: may start and still be part of the same junction.
JUNCTION_RADIUS_M = 60.0
#: How far (m) before and after a junction a crosswalk still crosses its leg.
CROSSWALK_WINDOW_M = 10.0
#: How far ahead (m) a lane may end into the lane on its left and still be a
#: merging lane where it is: a ramp's acceleration lane, split in lanelets.
MERGE_WINDOW_M = 100.0
#: How far (m) from the outermost lane's outer bound an unconnected
#: opposite-direction lanelet may be found.
OPPOSITE_SEARCH_M = 4.0
#: The least heading difference (deg) of a lanelet running the other way.
OPPOSITE_MIN_TURN_DEG = 150.0
#: The most heading difference (deg) of a lane found beside another by where
#: it is, not through the routing graph.
BESIDE_MAX_TURN_DEG = 30.0
#: How far (m) the centreline of a lane found so must be from the other's, on
#: that side: less is the lane ahead or behind, not one beside.
_BESIDE_MIN_OFFSET_M = 1.0
#: How far (m) beyond a bound it is probed for the lanelet past it.
_PROBE_M = 1.0
#: The linestring types that part a road from what is beyond: a lane found
#: beside another by where it is is not one across one of these.
_BARRIER_TYPES = {"road_border", "curbstone", "fence", "guard_rail", "wall"}
#: How many more of a map's two-way lanelets must have their opposite lane on
#: one side than on the other for that side to be the map's
#: (:meth:`MapFeatures.traffic_side`), before every lanelet is asked.
_TRAFFIC_SIDE_LEAD = 20
#: The most same-direction lanes counted on one side.
_MAX_LANES = 12
#: The most lanelets :meth:`MapFeatures.abreast` walks along a lane.
_MAX_ABREAST_HOPS = 20
#: The most junction lanelets walked back to where another path enters.
_MAX_JUNCTION_HOPS = 4
#: How far (m) a path's road is walked before and after its junction.
PATH_REACH_MAX_M = 500.0
#: Lanelet subtypes that are not for vehicles.
#: Lanelets a pedestrian walks, by subtype.
_WALKABLE = frozenset({"crosswalk", "walkway", "stairs"})
_NOT_ROADS = _WALKABLE | {"bicycle_lane", "road_shoulder", "parking"}


def approach_of(entry_heading: float, other_heading: float) -> str:
    """Where a lanelet entering a junction comes from, seen from the ego.

    ``same``, ``left``, ``right`` or ``opposite``, by the angle from the ego's
    heading where it enters to the other's (both radians, anticlockwise):
    within :data:`APPROACH_SAME_MAX_DEG` is the ego's own approach, beyond
    :data:`APPROACH_OPPOSITE_MIN_DEG` the opposite one.  Traffic from the
    ego's left drives towards its right, a heading clockwise of the ego's.
    """
    delta = math.degrees(normalize_angle_rad(other_heading - entry_heading))
    if abs(delta) <= APPROACH_SAME_MAX_DEG:
        return "same"
    if abs(delta) >= APPROACH_OPPOSITE_MIN_DEG:
        return "opposite"
    return "left" if delta < 0.0 else "right"


def junction_form(arms: Sequence[float]) -> str:
    """The form of a junction with arms pointing *arms* (rad, out of it;
    :meth:`MapFeatures.junction_arms`).

    ``crossroad`` with four arms.  With three, ``t_junction`` when exactly
    one pair of them is in line (less than :data:`JUNCTION_ARM_IN_LINE_DEG`
    from straight through each other): the bar, the stem off it.  Otherwise
    ``y_junction``: no pair in line, or two -- a fork whose two branches both
    run on nearly straight from the stem.  ``other`` for any other count.
    """
    if len(arms) == 4:
        return "crossroad"
    if len(arms) != 3:
        return "other"
    in_line = sum(
        180.0 - abs(math.degrees(normalize_angle_rad(a - b))) < JUNCTION_ARM_IN_LINE_DEG
        for i, a in enumerate(arms)
        for b in arms[i + 1 :]
    )
    return "t_junction" if in_line == 1 else "y_junction"


@dataclass(frozen=True)
class JunctionMember:
    """Another path through a junction the ego drives through.

    Attributes:
        lanelet: The path's first junction lanelet: where it enters.
        approach: ``same``, ``left``, ``right`` or ``opposite``
            (:func:`approach_of`), by that lanelet's heading.
        turn: The turn of the whole path through the junction:
            ``straight``, or the one non-straight ``turn_direction`` of its
            lanelets (``mixed`` for both ways).
        conflicts: Whether any lanelet of the path conflicts with the ego's
            way through.
    """

    lanelet: ConstLanelet
    approach: str
    turn: str
    conflicts: bool


@dataclass(frozen=True)
class Crosswalk:
    """A crosswalk across one leg of a junction.

    Attributes:
        lanelet: The crosswalk lanelet.
        leg: ``entry`` or ``exit``.
        u: Where it crosses the ego's path, in metres from the junction entry
            (negative: before it).
        point: That crossing point ``(x, y)``.
        heading: The ego's path direction there (rad).
    """

    lanelet: ConstLanelet
    leg: str
    u: float
    point: tuple[float, float]
    heading: float


def _is_barrier(line: ConstLineString3d) -> bool:
    """Whether *line* parts a road from what is beyond: its type is one of
    :data:`_BARRIER_TYPES`."""
    return "type" in line.attributes and str(line.attributes["type"]) in _BARRIER_TYPES


def _segment_intersection(
    p0: tuple[float, float],
    p1: tuple[float, float],
    q0: tuple[float, float],
    q1: tuple[float, float],
) -> Optional[tuple[float, float]]:
    """``(a, b)`` fractions where segments p and q cross, or ``None``."""
    rx, ry = p1[0] - p0[0], p1[1] - p0[1]
    sx, sy = q1[0] - q0[0], q1[1] - q0[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return None
    qpx, qpy = q0[0] - p0[0], q0[1] - p0[1]
    a = (qpx * sy - qpy * sx) / denom
    b = (qpx * ry - qpy * rx) / denom
    if -1e-9 <= a <= 1.0 + 1e-9 and -1e-9 <= b <= 1.0 + 1e-9:
        return a, b
    return None


def polylines_cross(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    fork: bool = False,
) -> bool:
    """Whether the polylines *a* and *b* (map frame) cross or touch.

    *fork*: *a* forks off *b* (a path from the lane *b* comes along, left
    out of *a*): the stretch they share from *a*'s start
    (:func:`shared_lead`), where they touch without crossing, is not
    counted (#3179)."""
    lead = shared_lead(a, [p[0] for p in b], [p[1] for p in b]) if fork else -1
    for i in range(len(a) - 1):
        ax0 = min(a[i][0], a[i + 1][0])
        ax1 = max(a[i][0], a[i + 1][0])
        ay0 = min(a[i][1], a[i + 1][1])
        ay1 = max(a[i][1], a[i + 1][1])
        for j in range(len(b) - 1):
            if (
                max(b[j][0], b[j + 1][0]) < ax0 - 1e-9
                or min(b[j][0], b[j + 1][0]) > ax1 + 1e-9
                or max(b[j][1], b[j + 1][1]) < ay0 - 1e-9
                or min(b[j][1], b[j + 1][1]) > ay1 + 1e-9
            ):
                continue
            if _segment_intersection(a[i], a[i + 1], b[j], b[j + 1]) is None:
                continue
            if i <= lead:
                continue  # on the stretch a shares with b, or parts from it
            return True
    return False


#: How near (m) a point of a path that forks off a line is to it to be on
#: it still (:func:`shared_lead`): a lanelet's own centreline runs along the
#: one it forks off a few mm or cm aside, and wobbles across it before they
#: part -- well under half a lane (#3179).
_ON_LINE_M = 0.5


def shared_lead(
    points: Sequence[tuple[float, float]],
    line_xs: Sequence[float],
    line_ys: Sequence[float],
) -> int:
    """The index of the last of the leading points of *points* that lie on
    the polyline through ``(line_xs[k], line_ys[k])`` (within
    :data:`_ON_LINE_M`), or -1 when its first does not: the stretch a path
    that forks off the line shares with it from its start, up to and with
    the segment on which it parts from it (#3179)."""
    last = -1
    for k, (x, y) in enumerate(points):
        if not any(
            _project_on_segment(
                line_xs[m], line_ys[m], line_xs[m + 1], line_ys[m + 1], x, y
            )[3]
            <= _ON_LINE_M
            for m in range(len(line_xs) - 1)
        ):
            break
        last = k
    return last


def _joined_centreline(lanelets: Sequence[ConstLanelet]) -> list[tuple[float, float]]:
    """The centrelines of consecutive *lanelets* joined into one polyline
    (map frame), a point shared by two lanelets kept once."""
    points: list[tuple[float, float]] = []
    for lanelet in lanelets:
        for point in _centreline(lanelet):
            if (
                points
                and math.hypot(point[0] - points[-1][0], point[1] - points[-1][1])
                < 1e-9
            ):
                continue
            points.append(point)
    return points


def _project_on_segment(
    x0: float, y0: float, x1: float, y1: float, x: float, y: float
) -> tuple[float, float, float, float]:
    """``(f, px, py, gap)`` of ``(x, y)`` projected on the segment from
    ``(x0, y0)`` to ``(x1, y1)``.

    *f* is the fraction along it, clamped to ``[0, 1]`` (``0`` on a segment
    of no length), ``(px, py)`` the point there and *gap* the distance (m)
    from ``(x, y)`` to it.
    """
    dx, dy = x1 - x0, y1 - y0
    squared = dx * dx + dy * dy
    f = 0.0 if squared < 1e-12 else ((x - x0) * dx + (y - y0) * dy) / squared
    f = min(max(f, 0.0), 1.0)
    px, py = x0 + f * dx, y0 + f * dy
    return f, px, py, math.hypot(px - x, py - y)


@dataclass(frozen=True)
class LaneSpan:
    """A lanelet of a lane chain, and where it starts relative to an agent.

    Attributes:
        lanelet: The lanelet.
        start: Its start, in metres along the chain from the agent: negative
            for the agent's own lanelet (``-s``) and those behind it.
        length: Its centreline length (m).
    """

    lanelet: ConstLanelet
    start: float
    length: float

    @property
    def end(self) -> float:
        """Its end, in metres along the chain from the agent."""
        return self.start + self.length


def _nearest(frontier: list[LaneSpan], forward: bool) -> LaneSpan:
    # The span nearest the agent: smallest start ahead, largest end behind.
    index = 0
    for i in range(1, len(frontier)):
        if forward:
            if frontier[i].start < frontier[index].start:
                index = i
        elif frontier[i].end > frontier[index].end:
            index = i
    return frontier.pop(index)


#: The regulatory elements whose stop line a vehicle stops at with no traffic
#: light to obey: a stop sign (``traffic_sign``, its ``ref_line``), a stop
#: line painted on the road (``road_marking``, a ``stop_line`` it refers to)
#: and a detection area's (its ``ref_line``) -- what Autoware stops at.
#: :func:`~..utils.stop_line.regulatory_element_stop_lines` reads their lines.
UNSIGNALLED_STOP_SUBTYPES = frozenset(
    {"traffic_sign", "road_marking", "detection_area"}
)


@dataclass(frozen=True)
class UnsignalledStopLine:
    """A stop line no traffic light governs (:func:`unsignalled_stop_lines`)."""

    element_id: int
    """The regulatory element it is the stop line of."""
    line_id: int
    """Its line string."""
    points: tuple[tuple[float, float], ...]
    """Its points, in the Lanelet2 map's frame."""
    heading_rad: float
    """The way its lane runs across it (the centreline's heading there)."""


def unsignalled_stop_lines(lanelet_map: LaneletMap) -> list[UnsignalledStopLine]:
    """Every stop line of *lanelet_map* a vehicle stops at with no traffic
    light to obey, by line id.

    A stop line counts as route search counts one
    (:meth:`MapFeatures.approach_stop_lines`): it is the line of a regulatory
    element a lanelet refers to -- one of :data:`UNSIGNALLED_STOP_SUBTYPES`,
    never a traffic light -- so a ``stop_line`` line string nothing refers to
    does not count, as Autoware does not stop there either; and a junction
    lanelet's counts only at its entry, before its start or at most
    :data:`_ENTRY_STOP_LINE_M` into it, as the stop line of the lane leading
    in.  The heading is the owning lanelet's where the line crosses it.
    """
    from ..utils.stop_line import regulatory_element_stop_lines  # noqa: PLC0415

    found: dict[int, UnsignalledStopLine] = {}
    # Lines read off a lanelet they lie beyond either end of, kept unless a
    # lanelet they cross is found: its heading is the line's.
    off_lanelet: set[int] = set()
    for lanelet in sorted(lanelet_map.laneletLayer, key=lambda ll: int(ll.id)):
        junction = is_junction_lanelet(lanelet)
        length: Optional[float] = None
        for element in lanelet.regulatoryElements:
            attributes = element.attributes
            subtype = str(attributes["subtype"]) if "subtype" in attributes else ""
            if subtype not in UNSIGNALLED_STOP_SUBTYPES or MapFeatures.is_traffic_light(
                element
            ):
                continue
            for line in regulatory_element_stop_lines(element, set()):
                points = tuple((float(p.x), float(p.y)) for p in line)
                line_id = int(line.id)
                if (line_id in found and line_id not in off_lanelet) or len(points) < 2:
                    continue
                if length is None:
                    length = _length(lanelet)
                s = _line_s(lanelet, points, length)
                if junction and s > _ENTRY_STOP_LINE_M + _ON_STOP_LINE_M:
                    continue
                if not math.isfinite(s):
                    if line_id in found:
                        continue
                    off_lanelet.add(line_id)
                else:
                    off_lanelet.discard(line_id)
                along = min(max(s, 0.0), length)
                found[line_id] = UnsignalledStopLine(
                    element_id=int(element.id),
                    line_id=line_id,
                    points=points,
                    heading_rad=_heading_at(_centreline(lanelet), along),
                )
    return [found[key] for key in sorted(found)]


def _line_s(
    lanelet: ConstLanelet, line: Sequence[tuple[float, float]], length: float
) -> float:
    """Where on *lanelet* (of centreline *length*) the stop line *line* is (m
    along it): minus infinity when it lies before *lanelet*, infinity past it
    (:meth:`MapFeatures._stop_line_s`)."""
    mx = sum(p[0] for p in line) / len(line)
    my = sum(p[1] for p in line) / len(line)
    s, _t = _arc(lanelet, mx, my)
    # The arc length is clamped to the lanelet: a stop line before its
    # start reads as 0, one past its end as its length.  Which side of
    # the end it is on is its projection on the end's heading.
    if s <= 0.0 or s >= length:
        centreline = _centreline(lanelet)
        at_start = s <= 0.0
        heading = _start_heading(lanelet) if at_start else _end_heading(lanelet)
        ex, ey = centreline[0] if at_start else centreline[-1]
        beyond = (mx - ex) * math.cos(heading) + (my - ey) * math.sin(heading)
        if at_start and beyond < -_ON_STOP_LINE_M:
            return -math.inf
        if not at_start and beyond > _ON_STOP_LINE_M:
            return math.inf
    return s


def _stop_lines_by(lines: list[tuple[float, bool]], end_s: float) -> tuple[bool, bool]:
    """``(any, a traffic light's)``: whether one of *lines* (``(s, traffic
    light's)``, :meth:`MapFeatures._stop_lines_on`) is no further along its
    lanelet than *end_s* (m, within 0.1 m)."""
    reached = [light for s, light in lines if s <= end_s + _ON_STOP_LINE_M]
    return bool(reached), any(reached)


class MapFeatures:
    """The questions a route search asks of a map, answered once per lanelet."""

    map: LaneletMap
    graph: RoutingGraph
    _lengths: dict[int, float]
    _lanes: dict[tuple[int, str], int]
    _opposite: dict[int, Optional[tuple[ConstLanelet, str]]]
    _crosswalks: Optional[
        list[
            tuple[
                ConstLanelet,
                list[tuple[float, float]],
                tuple[float, float, float, float],
            ]
        ]
    ]
    _conflicting: dict[int, list[ConstLanelet]]
    _junction_paths: dict[tuple[int, ...], dict[int, list[ConstLanelet]]]
    _stops: dict[int, list[tuple[float, int]]]
    _stop_lines: dict[int, list[tuple[float, bool]]]
    _entry_stop_lines: dict[int, tuple[bool, bool]]
    _merges: dict[tuple[int, str], bool]
    _routable: set[int]
    _routable_known: bool
    _barriers: list[tuple[float, float, float, float, list[tuple[float, float]]]]
    _barriers_known: bool
    background: Optional[Background]
    _traffic_side: Optional[str]
    _traffic_side_known: bool

    def __init__(
        self,
        lanelet_map: LaneletMap,
        routing_graph: RoutingGraph,
        background: Optional[Background] = None,
    ) -> None:
        self.map = lanelet_map
        self.graph = routing_graph
        self._lengths = {}
        self._lanes = {}
        self._opposite = {}
        self._crosswalks = None
        self._conflicting = {}
        self._junction_paths = {}
        self._stops = {}
        self._stop_lines = {}
        self._entry_stop_lines = {}
        self._merges = {}
        self._routable = set()
        self._routable_known = False
        self._barriers = []
        self._barriers_known = False
        # The map's static background (route/sight.py), for sight distances.
        self.background = background
        self._traffic_side = None
        self._traffic_side_known = False

    # -- lanelets ------------------------------------------------------------

    def lanelet(self, lanelet_id: int) -> Lanelet:
        """The lanelet with *lanelet_id*."""
        return self.map.laneletLayer[int(lanelet_id)]

    def length(self, lanelet: ConstLanelet) -> float:
        """Its centreline length (m)."""
        found = self._lengths.get(int(lanelet.id))
        if found is None:
            found = _length(lanelet)
            self._lengths[int(lanelet.id)] = found
        return found

    @staticmethod
    def is_junction(lanelet: ConstLanelet) -> bool:
        """Whether it is a junction lanelet (``turn_direction`` tagged,
        :func:`~..lanelet_junction.is_junction_lanelet`)."""
        return is_junction_lanelet(lanelet)

    @staticmethod
    def turn(lanelet: ConstLanelet) -> str:
        """Its ``turn_direction``, or ``""``."""
        if not is_junction_lanelet(lanelet):
            return ""
        return str(lanelet.attributes[TURN_DIRECTION_TAG])

    @staticmethod
    def is_crosswalk(lanelet: ConstLanelet) -> bool:
        """Whether it is a crosswalk (subtype ``crosswalk``)."""
        return (
            "subtype" in lanelet.attributes
            and str(lanelet.attributes["subtype"]) == "crosswalk"
        )

    @staticmethod
    def is_walkable(lanelet: ConstLanelet) -> bool:
        """Whether a pedestrian walks it (a walkway, crosswalk or stairs)."""
        return (
            "subtype" in lanelet.attributes
            and str(lanelet.attributes["subtype"]) in _WALKABLE
        )

    @staticmethod
    def is_road(lanelet: ConstLanelet) -> bool:
        """Whether a vehicle route may use it (not a crosswalk, walkway...)."""
        if "subtype" not in lanelet.attributes:
            return True
        return str(lanelet.attributes["subtype"]) not in _NOT_ROADS

    def routable(self, lanelet: ConstLanelet) -> bool:
        """Whether the routing graph has it: not one its traffic rules refuse
        (``participant:vehicle=no``, say), which has no neighbours at all."""
        if not self._routable_known:
            passable = self.graph.passableLaneletSubmap()
            self._routable = {int(ll.id) for ll in passable.laneletLayer}
            self._routable_known = True
        return int(lanelet.id) in self._routable

    def following(self, lanelet: ConstLanelet) -> list[ConstLanelet]:
        """The lanelets following it, by id."""
        return sorted(self.graph.following(lanelet), key=lambda ll: int(ll.id))

    def previous(self, lanelet: ConstLanelet) -> list[ConstLanelet]:
        """The lanelets preceding it, by id."""
        return sorted(self.graph.previous(lanelet), key=lambda ll: int(ll.id))

    def straightest_previous(self, lanelet: ConstLanelet) -> Optional[ConstLanelet]:
        """The lane that leads into it, or ``None``: of its predecessors, one
        that is no left or right turn, then the one that turns least into
        it, then the lowest id (:func:`_lane_behind`).  At a junction's exit
        the turns end as aligned with it as the straight lanelet does, so
        the turn tag decides there (#3400)."""
        return _lane_behind(self.graph.previous(lanelet), lanelet)

    def path_reach(self, entry: ConstLanelet) -> tuple[float, float]:
        """``(before, after)`` of the path entering a junction on *entry* (its
        first junction lanelet), in metres: the road before it, back to the
        junction before or a dead end; the road after its junction lanelets
        from *entry* on, on to the next junction or a dead end.  Each walked
        as a crossing pose's ``distance`` is -- back through the lane that
        leads in (:meth:`straightest_previous`), on through the straightest
        successor -- and no further than :data:`PATH_REACH_MAX_M`.
        """
        seen = {int(entry.id)}
        before = 0.0
        current: ConstLanelet = entry
        while before < PATH_REACH_MAX_M:
            back = self.straightest_previous(current)
            if back is None:
                break
            previous: ConstLanelet = back
            if self.is_junction(previous) or int(previous.id) in seen:
                break
            seen.add(int(previous.id))
            before += self.length(previous)
            current = previous
        current = entry
        for _hop in range(_MAX_JUNCTION_HOPS):
            on = self.straightest_following(current)
            if on is None:
                break
            following: ConstLanelet = on
            if not self.is_junction(following) or int(following.id) in seen:
                break
            seen.add(int(following.id))
            current = following
        after = 0.0
        while after < PATH_REACH_MAX_M:
            on = self.straightest_following(current)
            if on is None:
                break
            road: ConstLanelet = on
            if self.is_junction(road) or int(road.id) in seen:
                break
            seen.add(int(road.id))
            after += self.length(road)
            current = road
        return before, after

    def straightest_following(self, lanelet: ConstLanelet) -> Optional[ConstLanelet]:
        """The successor that turns least out of it, or ``None``."""
        return _straightest(
            self.graph.following(lanelet), _end_heading(lanelet), ahead=True
        )

    def path_lanelets(
        self, first: ConstLanelet, shared: Sequence[int] = ()
    ) -> tuple[list[ConstLanelet], int]:
        """The lanelets of the path through a junction entered by *first*
        (its first junction lanelet): the lanelet before it (when there is
        one, and its id is not one of *shared*: the ego's own, which the
        path then forks off -- #3179; :meth:`straightest_previous`), its
        junction lanelets, the one after them -- each the straightest; and
        how many come before *first* (0 or 1)."""
        lanelets: list[ConstLanelet] = []
        before = 0
        previous = self.straightest_previous(first)
        if previous is not None and int(previous.id) not in shared:
            entering: ConstLanelet = previous
            lanelets.append(entering)
            before = 1
        lanelets.append(first)
        current = first
        for _hop in range(MAX_PATH_LANELETS):
            following = self.straightest_following(current)
            if following is None:
                break
            nxt: ConstLanelet = following
            lanelets.append(nxt)
            if not self.is_junction(nxt):
                break
            current = nxt
        return lanelets, before

    def path_centreline(
        self, first: ConstLanelet, shared: Sequence[int] = ()
    ) -> list[tuple[float, float]]:
        """The centreline (map frame) of the path through a junction entered
        by *first* (:meth:`path_lanelets`, the lanelet before it left out
        when one of *shared*), joined into one polyline."""
        lanelets, _before = self.path_lanelets(first, shared)
        return _joined_centreline(lanelets)

    def forks_off(self, first: ConstLanelet, shared: Sequence[int]) -> bool:
        """Whether the path through a junction entered by *first* comes along
        a lanelet of *shared* (the ego's own) and forks off it there."""
        previous = self.straightest_previous(first)
        return previous is not None and int(previous.id) in shared

    def _walk(
        self, own: LaneSpan, limit: float, forward: bool, skip: dict[int, LaneSpan]
    ) -> dict[int, LaneSpan]:
        """The spans reached from *own* within *limit*, ahead or behind.

        Dijkstra over the following (or preceding) lanelets: a span is final
        when it is popped, so one replaced by a nearer one is not expanded.
        Lanelets in *skip* are not reached.
        """
        reached: dict[int, LaneSpan] = {int(own.lanelet.id): own}
        frontier = [own]
        while frontier:
            current = _nearest(frontier, forward)
            if reached[int(current.lanelet.id)] is not current:
                continue
            if forward:
                if current.end > limit:
                    continue
                for following in self.following(current.lanelet):
                    key = int(following.id)
                    if key in skip or (
                        key in reached and reached[key].start <= current.end
                    ):
                        continue
                    span = LaneSpan(following, current.end, self.length(following))
                    reached[key] = span
                    frontier.append(span)
            else:
                if -current.start >= limit:
                    continue
                for previous in self.previous(current.lanelet):
                    key = int(previous.id)
                    if key in skip or (
                        key in reached and reached[key].end >= current.start
                    ):
                        continue
                    length = self.length(previous)
                    span = LaneSpan(previous, current.start - length, length)
                    reached[key] = span
                    frontier.append(span)
        return reached

    def lane_chain(
        self, lanelet: ConstLanelet, s: float, ahead: float, behind: float = 0.0
    ) -> dict[int, LaneSpan]:
        """The lanelets around an agent *s* metres along *lanelet*, by id.

        What SUMO's ``getLeader``, ``getFollower`` and ``getNextTLS`` measure
        along: a lanelet ahead is in the chain when it starts within *ahead*
        metres, one behind when it ends less than *behind* metres behind
        (none with the default 0).  Every branch of a fork or a junction is
        followed, each by its shortest chain, without changing lanes; the
        agent's own lanelet is always in it, and a lanelet both ahead and
        behind (a loop) keeps its place ahead.
        """
        own = LaneSpan(lanelet, -s, self.length(lanelet))
        chain = self._walk(own, ahead, True, {})
        if behind > 0.0:
            for key, span in self._walk(own, behind, False, chain).items():
                if key not in chain:
                    chain[key] = span
        return chain

    # -- lanes beside --------------------------------------------------------

    def neighbour(self, lanelet: ConstLanelet, side: str) -> Optional[ConstLanelet]:
        """The same-direction lane on *side* in the routing graph,
        lane-changeable or not."""
        return _neighbour(self.graph, lanelet, side == "left")

    def beside(
        self, lanelet: ConstLanelet, side: str, x: float, y: float
    ) -> Optional[ConstLanelet]:
        """The same-direction lane on *side*, abreast of ``(x, y)``.

        Its routing-graph neighbour (:meth:`neighbour`), else the lanelet
        :meth:`beside_by_position` finds.
        """
        found = self.neighbour(lanelet, side)
        if found is not None:
            return found
        return self.beside_by_position(lanelet, side, x, y)

    def beside_by_position(
        self, lanelet: ConstLanelet, side: str, x: float, y: float
    ) -> Optional[ConstLanelet]:
        """The same-direction lane just beyond *lanelet*'s *side* bound,
        abreast of ``(x, y)``, that the routing graph does not relate to it.

        Probed as :meth:`_opposite_of_edge` probes for the opposite lane:
        :data:`_PROBE_M` past the bound's point nearest the point abreast,
        within :data:`OPPOSITE_SEARCH_M` of that.  The nearest road lanelet
        there that is not a junction lanelet, nor *lanelet*'s own lane ahead
        or behind, is the one -- if it heads within
        :data:`BESIDE_MAX_TURN_DEG` of *lanelet* and no road border (nor
        kerb, fence, guard rail or wall) parts them: neither bound facing
        the other is one, nor does one cross the gap between those bounds; one
        running the other way there means there is none.  ``None`` for a
        junction lanelet.
        """
        if self.is_junction(lanelet):
            return None
        points = _centreline(lanelet)
        along, _t = _arc(lanelet, x, y)
        mx, my = _point_at(points, along)
        heading = _heading_at(points, along)
        hx, hy = math.cos(heading), math.sin(heading)
        sign = side_sign(side)
        bound = lanelet.leftBound if side == "left" else lanelet.rightBound
        px, py = self._probe_beyond(bound, mx, my)
        best: Optional[tuple[float, int, ConstLanelet, bool]] = None
        for distance, near in lanelet2.geometry.findNearest(
            self.map.laneletLayer, lanelet2.core.BasicPoint2d(px, py), 6
        ):
            nearby: ConstLanelet = near
            gap = float(distance)
            if gap > OPPOSITE_SEARCH_M or int(nearby.id) == int(lanelet.id):
                continue
            if not self.is_road(nearby) or self.is_junction(nearby):
                continue
            other_points = _centreline(nearby)
            s, _t = _arc(nearby, mx, my)
            cx, cy = _point_at(other_points, s)
            if sign * (hx * (cy - my) - hy * (cx - mx)) < _BESIDE_MIN_OFFSET_M:
                continue
            turn = math.degrees(_turn(heading, _heading_at(other_points, s)))
            facing = nearby.rightBound if side == "left" else nearby.leftBound
            beside = (
                turn <= BESIDE_MAX_TURN_DEG
                and not _is_barrier(bound)
                and not _is_barrier(facing)
                and not self._parted(
                    self.nearest_on(bound, mx, my), self.nearest_on(facing, mx, my)
                )
            )
            key = (gap, int(nearby.id))
            if best is None or key < best[:2]:
                best = (gap, int(nearby.id), nearby, beside)
        if best is None or not best[3]:
            return None
        return best[2]

    def _parted(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """Whether a linestring of :data:`_BARRIER_TYPES` crosses the
        segment from *a* to *b* (never, when they are one point)."""
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-6:
            return False
        if not self._barriers_known:
            for line in self.map.lineStringLayer:
                if "type" not in line.attributes:
                    continue
                if str(line.attributes["type"]) not in _BARRIER_TYPES:
                    continue
                points = [(float(p.x), float(p.y)) for p in line]
                if len(points) < 2:
                    continue
                xs = [p[0] for p in points]
                ys = [p[1] for p in points]
                self._barriers.append((min(xs), min(ys), max(xs), max(ys), points))
            self._barriers_known = True
        lo_x, hi_x = min(a[0], b[0]), max(a[0], b[0])
        lo_y, hi_y = min(a[1], b[1]), max(a[1], b[1])
        for x0, y0, x1, y1, points in self._barriers:
            if x1 < lo_x or x0 > hi_x or y1 < lo_y or y0 > hi_y:
                continue
            for q0, q1 in zip(points, points[1:]):
                if _segment_intersection(a, b, q0, q1) is not None:
                    return True
        return False

    def lanes_beside(self, lanelet: ConstLanelet, side: str) -> int:
        """How many same-direction lanes lie on its *side*, abreast of its
        middle."""
        key = (int(lanelet.id), side)
        known = self._lanes.get(key)
        if known is not None:
            return known
        x, y = _point_at(_centreline(lanelet), self.length(lanelet) / 2.0)
        found, _outer = self._walk_beside(lanelet, side, x, y)
        self._lanes[key] = found
        return found

    def outermost(
        self, lanelet: ConstLanelet, side: str, x: float, y: float
    ) -> ConstLanelet:
        """The last same-direction lane on its *side*, abreast of ``(x, y)``
        (itself if none)."""
        _found, outer = self._walk_beside(lanelet, side, x, y)
        return outer

    def _walk_beside(
        self, lanelet: ConstLanelet, side: str, x: float, y: float
    ) -> tuple[int, ConstLanelet]:
        """``(count, last)`` of the same-direction lanes on its *side*:
        how many there are (at most :data:`_MAX_LANES`) and the outermost
        (itself if none).

        Each step takes the routing-graph neighbour, else the lane
        :meth:`beside_by_position` finds beyond the current lane's lanelet
        abreast of ``(x, y)``.
        """
        found = 0
        current: ConstLanelet = lanelet
        seen = {int(lanelet.id)}
        for _step in range(_MAX_LANES):
            beside = self.neighbour(current, side)
            if beside is None:
                beside = self.beside_by_position(
                    self.abreast(current, x, y), side, x, y
                )
            if beside is None:
                break
            step: ConstLanelet = beside
            if int(step.id) in seen:
                break
            seen.add(int(step.id))
            found += 1
            current = step
        return found, current

    def _ends_into(self, lanelet: ConstLanelet, side: str) -> bool:
        """Whether it ends, or runs into what follows it, beside a lane on
        its *side* that goes on."""
        neighbour = self.neighbour(lanelet, side)
        if neighbour is None:
            return False
        beside: ConstLanelet = neighbour
        goes_on = {int(ll.id) for ll in self.graph.following(beside)}
        if not goes_on:
            return False
        own = self.graph.following(lanelet)
        return not own or any(int(ll.id) in goes_on for ll in own)

    def merges(self, lanelet: ConstLanelet, side: str = "either") -> bool:
        """Whether it is a merging lane (TeraSim's ramp, without SUMO's names).

        A lane that ends into the lane on its *side* -- ends beside it, or
        shares what follows with it -- there or, along its straightest
        successors, within :data:`MERGE_WINDOW_M`.  *side* is ``"left"``
        (an on-ramp where traffic keeps right), ``"right"`` (one where
        traffic keeps left), or ``"either"`` (the default).
        """
        if side != "left" and side != "right":
            return self.merges(lanelet, "left") or self.merges(lanelet, "right")
        key = (int(lanelet.id), side)
        known = self._merges.get(key)
        if known is not None:
            return known
        found = False
        current: ConstLanelet = lanelet
        travelled = 0.0
        seen = {int(lanelet.id)}
        while True:
            found = self._ends_into(current, side)
            travelled += self.length(current)
            following = self.straightest_following(current)
            if found or following is None or travelled > MERGE_WINDOW_M:
                break
            ahead: ConstLanelet = following
            if int(ahead.id) in seen:
                break
            seen.add(int(ahead.id))
            current = ahead
        self._merges[key] = found
        return found

    # -- the other direction -------------------------------------------------

    def opposite(self, lanelet: ConstLanelet) -> Optional[tuple[ConstLanelet, str]]:
        """``(lanelet, side)`` of the lane running the other way beside it.

        Looked for abreast of *lanelet*'s middle (:meth:`opposite_abreast`);
        *side* is which side of *lanelet* the opposite road is on.  ``None``
        when it has none there (a one-way road).
        """
        key = int(lanelet.id)
        if key not in self._opposite:
            points = _centreline(lanelet)
            x, y = _point_at(points, self.length(lanelet) / 2.0)
            self._opposite[key] = self.opposite_abreast(lanelet, x, y)
        return self._opposite[key]

    def opposite_abreast(
        self, lanelet: ConstLanelet, x: float, y: float
    ) -> Optional[tuple[ConstLanelet, str]]:
        """``(lanelet, side)`` of the opposite-direction lane abreast of ``(x, y)``.

        ``(x, y)`` is a point on *lanelet*.  The outermost same-direction lane
        on each side is taken where it is abreast of the point, the lane
        beyond its outer bound looked for there, and the lanelet of that lane
        abreast of the point returned -- not whichever lanelet of it happens
        to touch the edge lane's middle, which on a road whose two directions
        are split into lanelets at different places is another one.
        """
        best: Optional[tuple[float, int, ConstLanelet, str]] = None
        for side in ("left", "right"):
            edge = self.abreast(self.outermost(lanelet, side, x, y), x, y)
            found = self._opposite_of_edge(edge, side, x, y)
            if found is None:
                continue
            hit: tuple[float, ConstLanelet] = found
            gap, beyond = hit
            other = self.abreast(beyond, x, y)
            key = (gap, int(other.id))
            if best is None or key < best[:2]:
                best = (gap, int(other.id), other, side)
        if best is None:
            return None
        return best[2], best[3]

    def traffic_side(self) -> Optional[str]:
        """The side of a lane its opposite traffic keeps to on this map:
        ``"left"`` in right-hand traffic, ``"right"`` in left-hand traffic.

        Read off the map's two-way roads: the side of each road lanelet
        outside a junction that its :meth:`opposite` is on, in id order,
        until one side leads by :data:`_TRAFFIC_SIDE_LEAD` or every lanelet
        has said; the side more of them say.  ``None`` when no road on the
        map has an opposite lane, or as many say each side.  Asked once.
        """
        if not self._traffic_side_known:
            votes = {"left": 0, "right": 0}
            for each in sorted(self.map.laneletLayer, key=lambda ll: int(ll.id)):
                lanelet: ConstLanelet = each
                if not self.is_road(lanelet) or self.is_junction(lanelet):
                    continue
                found = self.opposite(lanelet)
                if found is None:
                    continue
                votes[found[1]] += 1
                if abs(votes["left"] - votes["right"]) >= _TRAFFIC_SIDE_LEAD:
                    break
            if votes["left"] != votes["right"]:
                self._traffic_side = max(votes, key=lambda side: votes[side])
            self._traffic_side_known = True
        return self._traffic_side

    def by_traffic(self, name: str) -> str:
        """*name* -- a junction approach or turn -- with ``kerb`` and
        ``offside`` as the left and the right by this map's
        :meth:`traffic_side` (:func:`~.model.by_traffic`), asked only for
        them; any other name as it is.

        Raises:
            ValueError: *name* is ``kerb`` or ``offside`` and the map does
                not tell its traffic side.
        """
        return by_traffic(name, self.traffic_side)

    def placement_side(
        self, side: str, lanelet: ConstLanelet, s: Optional[float] = None
    ) -> str:
        """*side* of *lanelet* *s* metres along it (``None``: at its middle)
        as ``"left"`` or ``"right"``.

        ``left`` and ``right`` are themselves.  ``opposite`` is the side the
        opposite road is on there (:meth:`opposite_abreast`) and ``kerb`` the
        other one; where *lanelet* is a junction lanelet or has no opposite
        road beside it (a one-way road), the map's :meth:`traffic_side`
        says.

        Raises:
            ValueError: *side* is none of those, or it is ``kerb`` or
                ``opposite`` and neither the lane nor the map has opposite
                traffic to tell it by.
        """
        if side in SIDES:
            return side
        if side not in PLACEMENT_SIDES:
            raise ValueError(
                f"side must be one of {list(PLACEMENT_SIDES)}, got {side!r}"
            )
        found = None
        if not self.is_junction(lanelet):
            length = self.length(lanelet)
            at = length / 2.0 if s is None else min(max(s, 0.0), length)
            x, y = _point_at(_centreline(lanelet), at)
            found = self.opposite_abreast(lanelet, x, y)
        towards = found[1] if found is not None else self.traffic_side()
        if towards is None:
            raise ValueError(
                f"side {side!r}: lanelet {int(lanelet.id)} has no opposite lane "
                "beside it and no road on the map has one, so nothing tells "
                "which side its kerb is on"
            )
        return side_by_traffic(side, towards)

    @staticmethod
    def placement_side_name(side: str, resolved: str) -> str:
        """How a message names *side* once :meth:`placement_side` has read it
        as *resolved*: ``kerb side (right)``, or ``left`` itself."""
        return resolved if side == resolved else f"{side} side ({resolved})"

    @staticmethod
    def gap_to(lanelet: ConstLanelet, x: float, y: float) -> float:
        """How far ``(x, y)`` is from *lanelet*'s centreline (m)."""
        points = _centreline(lanelet)
        best = math.inf
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            _f, _px, _py, gap = _project_on_segment(x0, y0, x1, y1, x, y)
            best = min(best, gap)
        return best

    def abreast(self, lanelet: ConstLanelet, x: float, y: float) -> ConstLanelet:
        """The lanelet of *lanelet*'s lane that ``(x, y)`` is abreast of.

        Walks the lane forwards and backwards through the routing graph --
        not into or out of a junction -- while that brings its centreline
        nearer the point.
        """
        current: ConstLanelet = lanelet
        best = self.gap_to(lanelet, x, y)
        junction = self.is_junction(lanelet)
        seen = {int(lanelet.id)}
        for _hop in range(_MAX_ABREAST_HOPS):
            nearer: Optional[ConstLanelet] = None
            for other in self.previous(current) + self.following(current):
                if int(other.id) in seen or self.is_junction(other) != junction:
                    continue
                gap = self.gap_to(other, x, y)
                if gap < best - 1e-6:
                    best, nearer = gap, other
            if nearer is None:
                break
            seen.add(int(nearer.id))
            current = nearer
        return current

    def _opposite_of_edge(
        self, edge: ConstLanelet, side: str, px: float, py: float
    ) -> Optional[tuple[float, ConstLanelet]]:
        """The lanelet running the other way beyond *edge*'s *side* bound.

        Looked for abreast of ``(px, py)``.
        """
        points = _centreline(edge)
        along, _t = _arc(edge, px, py)
        mx, my = _point_at(points, along)
        heading = _heading_at(points, along)
        bound = edge.leftBound if side == "left" else edge.rightBound
        candidates: list[tuple[float, ConstLanelet]] = []
        try:
            sharing = list(self.map.laneletLayer.findUsages(bound))
        except Exception:  # noqa: BLE001 -- a binding without the overload
            sharing = []
        for usage in sharing:
            other: ConstLanelet = usage
            if int(other.id) == int(edge.id) or not self.is_road(other):
                continue
            if self._runs_opposite(other, mx, my, heading):
                candidates.append((0.0, other))
        if not candidates:
            # Not connected through a shared bound: look just beyond it.
            px, py = self._probe_beyond(bound, mx, my)
            for distance, near in lanelet2.geometry.findNearest(
                self.map.laneletLayer, lanelet2.core.BasicPoint2d(px, py), 6
            ):
                nearby: ConstLanelet = near
                if float(distance) > OPPOSITE_SEARCH_M:
                    continue
                if int(nearby.id) == int(edge.id) or not self.is_road(nearby):
                    continue
                if self.is_junction(nearby) != self.is_junction(edge):
                    continue
                if self._runs_opposite(nearby, mx, my, heading):
                    candidates.append((float(distance), nearby))
        if not candidates:
            return None
        return min(candidates, key=lambda item: (item[0], int(item[1].id)))

    def _probe_beyond(
        self, bound: ConstLineString3d, x: float, y: float
    ) -> tuple[float, float]:
        """The point :data:`_PROBE_M` beyond *bound*, seen from ``(x, y)``
        on the lane's centreline."""
        bx, by = self.nearest_on(bound, x, y)
        nx, ny = bx - x, by - y
        norm = math.hypot(nx, ny) or 1.0
        return bx + nx / norm * _PROBE_M, by + ny / norm * _PROBE_M

    def _runs_opposite(
        self, other: ConstLanelet, x: float, y: float, heading: float
    ) -> bool:
        s, _t = _arc(other, x, y)
        other_heading = _heading_at(_centreline(other), s)
        return math.degrees(_turn(heading, other_heading)) >= OPPOSITE_MIN_TURN_DEG

    @staticmethod
    def nearest_on(
        linestring: ConstLineString3d, x: float, y: float
    ) -> tuple[float, float]:
        points = [(float(p.x), float(p.y)) for p in linestring]
        best = points[0]
        best_gap = math.inf
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            _f, px, py, gap = _project_on_segment(x0, y0, x1, y1, x, y)
            if gap < best_gap:
                best, best_gap = (px, py), gap
        return best

    # -- regulatory elements -------------------------------------------------

    @staticmethod
    def is_traffic_light(element: RegulatoryElement) -> bool:
        """Whether a regulatory element is a traffic light."""
        attributes = element.attributes
        if "subtype" in attributes and str(attributes["subtype"]) == "traffic_light":
            return True
        return "TrafficLight" in type(element).__name__

    @staticmethod
    def is_private(lanelet: ConstLanelet) -> bool:
        """Whether it lies in a private area (a car park, a site): Lanelet2's
        ``location`` attribute ``private``."""
        attributes = lanelet.attributes
        return "location" in attributes and str(attributes["location"]) == "private"

    @staticmethod
    def has_traffic_light(lanelet: ConstLanelet) -> bool:
        """Whether a traffic light regulates it."""
        for element in lanelet.regulatoryElements:
            if MapFeatures.is_traffic_light(element):
                return True
        return False

    @staticmethod
    def traffic_light_arrows(lanelet: ConstLanelet) -> set[str]:
        """The ``arrow`` attributes of the light bulbs of the traffic lights
        regulating it (an Autoware map's ``light_bulbs``: ``left``, ``right``,
        ``up``, or several joined by ``_``)."""
        arrows: set[str] = set()
        for element in lanelet.regulatoryElements:
            if not MapFeatures.is_traffic_light(element):
                continue
            parameters = element.parameters
            if "light_bulbs" not in parameters:
                continue
            for bulbs in parameters["light_bulbs"]:
                for point in bulbs:
                    if "arrow" in point.attributes:
                        arrows.add(str(point.attributes["arrow"]))
        return arrows

    def approach_stop_lines(
        self,
        last: ConstLanelet,
        end_s: Optional[float] = None,
        ahead: Iterable[ConstLanelet] = (),
    ) -> tuple[bool, bool]:
        """``(stop line, traffic light's stop line)``: whether a stretch of
        road ending *end_s* (m) along *last* (``None``: at its end), then
        going on to any of *ahead*, ends at a stop line, and at one of a
        traffic light.

        Every stop line *last* owns counts when the road runs to its end.
        Cut short part-way into *last*, the road reaches only those no
        further along it than *end_s* (within 0.1 m; #2807), and *ahead* is
        not read.  Run to its end, a stop line a junction lanelet of *ahead*
        owns at its entry counts too: before its start or at most
        :data:`_ENTRY_STOP_LINE_M` into it.  Autoware maps put the stop
        line, a traffic light's included, on the junction lanelet, so the
        lane before it owns none.  Lanelets of *ahead* that are no junction
        are passed over.

        A stop line is any of the three patterns ``has_stop_line`` uses, a
        traffic light's that of an element :meth:`is_traffic_light` names.
        """
        if end_s is None or end_s >= self.length(last) - 1e-9:
            end_s = math.inf
        stop_line, traffic_light = _stop_lines_by(self._stop_lines_on(last), end_s)
        if end_s != math.inf:
            return stop_line, traffic_light
        for nxt in ahead:
            if stop_line and traffic_light:
                break
            if not self.is_junction(nxt):
                continue
            key = int(nxt.id)
            if key not in self._entry_stop_lines:
                self._entry_stop_lines[key] = _stop_lines_by(
                    self._stop_lines_on(nxt), _ENTRY_STOP_LINE_M
                )
            entry_stop, entry_light = self._entry_stop_lines[key]
            stop_line = stop_line or entry_stop
            traffic_light = traffic_light or entry_light
        return stop_line, traffic_light

    def _stop_lines_on(self, lanelet: ConstLanelet) -> list[tuple[float, bool]]:
        """The stop lines *lanelet* owns, one per regulatory element with
        one, as ``(s, traffic light's)``: ``s`` where on *lanelet* it is
        (:meth:`_stop_line_s`), and whether the element is a traffic light."""
        from ..utils.stop_line import regulatory_element_stop_lines  # noqa: PLC0415

        key = int(lanelet.id)
        if key not in self._stop_lines:
            self._stop_lines[key] = [
                (
                    self._stop_line_s(lanelet, element),
                    MapFeatures.is_traffic_light(element),
                )
                for element in lanelet.regulatoryElements
                if regulatory_element_stop_lines(element, set())
            ]
        return self._stop_lines[key]

    def _stop_s(self, lanelet: ConstLanelet, element: RegulatoryElement) -> float:
        """Where on *lanelet* *element*'s stop line is (m along it), or -1.

        -1 when the stop line lies before *lanelet* or past it: the junction
        lanelets after a stop line often carry the same light.  An element
        without a stop line stops at the lanelet's end.
        """
        s = self._stop_line_s(lanelet, element)
        return s if math.isfinite(s) else -1.0

    def _stop_line_s(self, lanelet: ConstLanelet, element: RegulatoryElement) -> float:
        """Where on *lanelet* *element*'s stop line is (m along it): minus
        infinity when it lies before *lanelet*, infinity past it, and the
        lanelet's end for an element without a stop line."""
        from ..utils.stop_line import regulatory_element_stop_lines  # noqa: PLC0415

        length = self.length(lanelet)
        lines = regulatory_element_stop_lines(element, set())
        if not lines:
            return length
        line = [(float(p.x), float(p.y)) for p in lines[0]]
        if not line:
            return length
        return _line_s(lanelet, line, length)

    def traffic_light_stops(self, lanelet: ConstLanelet) -> list[tuple[float, int]]:
        """The traffic lights it stops for, as ``(s, element id)``.

        ``s`` (m along it) is where the light's stop line is; a light whose
        stop line is not on it (on the lane before, say) is left out.
        """
        key = int(lanelet.id)
        if key not in self._stops:
            stops: list[tuple[float, int]] = []
            for element in lanelet.regulatoryElements:
                if MapFeatures.is_traffic_light(element):
                    s = self._stop_s(lanelet, element)
                    if s >= 0.0:
                        stops.append((s, int(element.id)))
            self._stops[key] = stops
        return self._stops[key]

    def traffic_light_ids(self) -> list[int]:
        """The ids of the traffic lights its lanelets name, each once."""
        ids: list[int] = []
        seen: set[int] = set()
        for lanelet in self.map.laneletLayer:
            for element in lanelet.regulatoryElements:
                key = int(element.id)
                if key not in seen and MapFeatures.is_traffic_light(element):
                    seen.add(key)
                    ids.append(key)
        return ids

    # -- junctions -----------------------------------------------------------

    def conflicting(self, lanelet: ConstLanelet) -> list[ConstLanelet]:
        """The lanelets the routing graph says conflict with it."""
        key = int(lanelet.id)
        if key not in self._conflicting:
            found: list[ConstLanelet] = []
            for item in self.graph.conflicting(lanelet):
                # A binding that wraps each in a ConstLaneletOrArea (an area
                # has no lanelet, and is dropped below); simple-lanelet2 hands
                # out the lanelets themselves, which have no `lanelet`.
                conflict = item
                if hasattr(item, "lanelet"):
                    inner = item.lanelet
                    if inner:
                        conflict = inner
                found.append(conflict)
            self._conflicting[key] = [ll for ll in found if hasattr(ll, "centerline")]
        return self._conflicting[key]

    def junction_members(self, way: Sequence[ConstLanelet]) -> list[JunctionMember]:
        """The other lanelets of the junction *way* (the ego's) drives through.

        By id; those of the ego's own approach (``same``: another lane of
        it) included.
        """
        own = {int(ll.id) for ll in way}
        entry_heading = _start_heading(way[0])
        direct = {int(o.id) for ll in way for o in self.conflicting(ll)}
        # A member part-way along another path through the junction is
        # placed by where that path enters (its first junction lanelet), and
        # classified by the whole path: the part of a turn split in two
        # lanelets before the turning one is not a path of its own (#2724).
        paths: dict[tuple[int, str], JunctionMember] = {}
        for path in self._member_paths(way).values():
            first = path[0]
            if int(first.id) in own:
                continue  # a branch off the ego's own way
            approach = approach_of(entry_heading, _start_heading(first))
            turn = junction_turn(self, path)
            key = (int(first.id), turn)
            conflicts = any(int(ll.id) in direct for ll in path)
            known = paths.get(key)
            if known is not None:
                conflicts = conflicts or known.conflicts
            paths[key] = JunctionMember(
                lanelet=first, approach=approach, turn=turn, conflicts=conflicts
            )
        return [paths[key] for key in sorted(paths)]

    def _member_paths(
        self, way: Sequence[ConstLanelet]
    ) -> dict[int, list[ConstLanelet]]:
        """The path through the junction (:meth:`_path_through`) of each
        junction lanelet, by id in order, reachable from *way* through the
        ``conflicting`` relation (transitively) and starting within
        :data:`JUNCTION_RADIUS_M` of the centroid of *way*; not *way*'s own."""
        own = tuple(int(ll.id) for ll in way)
        if own in self._junction_paths:
            return self._junction_paths[own]
        centre_points = [p for ll in way for p in _centreline(ll)]
        cx = sum(p[0] for p in centre_points) / len(centre_points)
        cy = sum(p[1] for p in centre_points) / len(centre_points)
        members: dict[int, ConstLanelet] = {}
        frontier = list(way)
        while frontier:
            current = frontier.pop()
            for other in self.conflicting(current):
                oid = int(other.id)
                if oid in own or oid in members or not self.is_junction(other):
                    continue
                sx, sy = _centreline(other)[0]
                if math.hypot(sx - cx, sy - cy) > JUNCTION_RADIUS_M:
                    continue
                members[oid] = other
                frontier.append(other)
        paths = {oid: self._path_through(members[oid]) for oid in sorted(members)}
        self._junction_paths[own] = paths
        return paths

    def junction_sight(
        self, way: Sequence[ConstLanelet], entry: Optional[ConstLanelet] = None
    ) -> dict[str, float]:
        """The sight distance on each side of the junction *way* drives
        through, from *entry* (:func:`~.sight.junction_sight`), against
        :attr:`background`, which must be given; measured once, kept in its
        :attr:`~.sight.Background.sight_cache`.
        """
        from .sight import junction_sight  # noqa: PLC0415

        if self.background is None:
            raise ValueError("a sight distance needs the map's static background")
        cache = self.background.sight_cache
        key = (-1 if entry is None else int(entry.id), *(int(ll.id) for ll in way))
        known = cache.get(key)
        if known is None:
            known = junction_sight(
                self, self.background.occlusion, way, entry, cache.lanes
            )
            cache.put(key, known)
        return known

    def junction_arms(self, way: Sequence[ConstLanelet]) -> list[float]:
        """The directions (rad) of the roads meeting the junction *way* (the
        ego's) drives through, pointing out of it.

        Each path through it -- the ego's, and that of each lanelet of the
        junction (:meth:`junction_members`) -- enters from one road, opposite
        its heading where it starts, and leaves onto another, along its
        heading where it ends.  A direction within
        :data:`JUNCTION_ARM_MERGE_DEG` of an arm's (the mean of those in it
        so far; in order of angle) is in that arm, so a road only leaving the
        junction (one way) is an arm too.
        """
        paths = {tuple(int(ll.id) for ll in way): list(way)}
        for path in self._member_paths(way).values():
            paths[tuple(int(ll.id) for ll in path)] = path
        directions = sorted(
            normalize_angle_rad(d)
            for path in paths.values()
            for d in (_start_heading(path[0]) + math.pi, _end_heading(path[-1]))
        )
        # Each arm as the sum of its directions' unit vectors: its mean.
        arms: list[complex] = []
        for d in directions:
            unit = cmath.rect(1.0, d)
            near = (
                i
                for i, arm in enumerate(arms)
                if abs(math.degrees(cmath.phase(unit / arm))) <= JUNCTION_ARM_MERGE_DEG
            )
            i = next(near, None)
            if i is None:
                arms.append(unit)
            else:
                arms[i] += unit
        return [cmath.phase(arm) for arm in arms]

    def _path_into(self, lanelet: ConstLanelet) -> list[ConstLanelet]:
        """*lanelet* and the junction lanelets before it, from where they
        enter: back through the junction predecessor that leads in
        (:func:`_lane_behind`)."""
        path: list[ConstLanelet] = [lanelet]
        for _hop in range(_MAX_JUNCTION_HOPS):
            before = [p for p in self.previous(path[0]) if self.is_junction(p)]
            if not before:
                break
            entering = _lane_behind(before, path[0])
            if entering is None or any(int(entering.id) == int(p.id) for p in path):
                break
            enters: ConstLanelet = entering
            path.insert(0, enters)
        return path

    def _path_through(self, lanelet: ConstLanelet) -> list[ConstLanelet]:
        """The path through its junction *lanelet* is on: :meth:`_path_into`
        it, then on through the straightest junction successors (at most
        :data:`_MAX_JUNCTION_HOPS`), to where it leaves the junction."""
        path = self._path_into(lanelet)
        for _hop in range(_MAX_JUNCTION_HOPS):
            after = [p for p in self.following(path[-1]) if self.is_junction(p)]
            if not after:
                break
            leaving = _straightest(after, _end_heading(path[-1]), ahead=True)
            if leaving is None or any(int(leaving.id) == int(p.id) for p in path):
                break
            leaves: ConstLanelet = leaving
            path.append(leaves)
        return path

    # -- crosswalks ----------------------------------------------------------

    def _all_crosswalks(
        self,
    ) -> list[
        tuple[
            ConstLanelet, list[tuple[float, float]], tuple[float, float, float, float]
        ]
    ]:
        """Every crosswalk of the map, its centreline, and its bounding box
        ``(min x, max x, min y, max y)``, which each junction tests first."""
        if self._crosswalks is None:
            crosswalks: list[
                tuple[
                    ConstLanelet,
                    list[tuple[float, float]],
                    tuple[float, float, float, float],
                ]
            ] = []
            for each in self.map.laneletLayer:
                ll: ConstLanelet = each
                if MapFeatures.is_crosswalk(ll):
                    line = _centreline(ll)
                    xs = [p[0] for p in line]
                    ys = [p[1] for p in line]
                    box = (min(xs), max(xs), min(ys), max(ys))
                    crosswalks.append((ll, line, box))
            self._crosswalks = crosswalks
            return crosswalks
        return self._crosswalks

    def junction_crosswalks(
        self,
        way: Sequence[ConstLanelet],
        entry: Optional[ConstLanelet],
        exit_: Optional[ConstLanelet],
    ) -> list[Crosswalk]:
        """The crosswalks across the legs of the junction *way* drives through.

        *entry* is the lanelet the ego comes in on and *exit_* the one it
        leaves on (either may be ``None``); ordered by where they cross.
        """
        path: list[tuple[float, float]] = []
        offsets: list[float] = []
        if entry is not None:
            entering: ConstLanelet = entry
            points = _centreline(entering)
            length = self.length(entering)
            start = max(0.0, length - CROSSWALK_WINDOW_M)
            path.extend(_slice(points, start, length))
            offsets.append(start - length)
        else:
            offsets.append(0.0)
        for ll in way:
            points = _centreline(ll)
            path.extend(points if not path else points[1:])
        if exit_ is not None:
            leaving: ConstLanelet = exit_
            path.extend(_slice(_centreline(leaving), 0.0, CROSSWALK_WINDOW_M)[1:])
        if len(path) < 2:
            return []
        through = sum(self.length(ll) for ll in way)
        u0 = offsets[0]
        arc = [u0]
        for (x0, y0), (x1, y1) in zip(path, path[1:]):
            arc.append(arc[-1] + math.hypot(x1 - x0, y1 - y0))
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        lo_x, hi_x = min(xs) - 1.0, max(xs) + 1.0
        lo_y, hi_y = min(ys) - 1.0, max(ys) + 1.0
        found: dict[int, Crosswalk] = {}
        for crosswalk, line, (min_x, max_x, min_y, max_y) in self._all_crosswalks():
            if max_x < lo_x or min_x > hi_x or max_y < lo_y or min_y > hi_y:
                continue
            for i, (p0, p1) in enumerate(zip(path, path[1:])):
                for q0, q1 in zip(line, line[1:]):
                    hit = _segment_intersection(p0, p1, q0, q1)
                    if hit is None:
                        continue
                    u = arc[i] + hit[0] * (arc[i + 1] - arc[i])
                    if (
                        u < -CROSSWALK_WINDOW_M - 1e-6
                        or u > through + CROSSWALK_WINDOW_M
                    ):
                        continue
                    leg = "entry" if u <= through / 2.0 else "exit"
                    point = (
                        p0[0] + hit[0] * (p1[0] - p0[0]),
                        p0[1] + hit[0] * (p1[1] - p0[1]),
                    )
                    heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                    cid = int(crosswalk.id)
                    if cid not in found:
                        found[cid] = Crosswalk(crosswalk, leg, u, point, heading)
        return sorted(found.values(), key=lambda c: (c.u, int(c.lanelet.id)))


def junction_turn(features: MapFeatures, way: list[ConstLanelet]) -> str:
    """The turn a run of junction lanelets makes.

    ``straight`` when every one is tagged straight, else the one non-straight
    tag they carry; ``mixed`` when they turn both ways (matches only ``any``).
    The ego's way through a junction (route.search) and the other paths
    through it (:meth:`MapFeatures.junction_members`) are told apart by it.
    """
    turns = {features.turn(ll) for ll in way} - {"straight", ""}
    if not turns:
        return "straight"
    return turns.pop() if len(turns) == 1 else "mixed"


def _slice(
    points: list[tuple[float, float]], start: float, end: float
) -> list[tuple[float, float]]:
    """The part of a polyline between arc lengths *start* and *end*."""
    out = [_point_at(points, start)]
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        travelled += math.hypot(x1 - x0, y1 - y0)
        if start < travelled < end:
            out.append((x1, y1))
    out.append(_point_at(points, end))
    return out


def paths_from_left(members: list[JunctionMember]) -> list[JunctionMember]:
    """*members* -- paths entering a junction from one approach -- from the
    left to the right as they enter it: by where each first lanelet starts,
    across the way they come in (their mean heading there)."""
    if len(members) < 2:
        return list(members)
    starts = []
    hx = hy = 0.0
    for member in members:
        points = _centreline(member.lanelet)
        (x0, y0), (x1, y1) = points[0], points[1]
        span = math.hypot(x1 - x0, y1 - y0)
        if span > 1e-9:
            hx += (x1 - x0) / span
            hy += (y1 - y0) / span
        starts.append((x0, y0))
    # Left of the way in, in the map's right-handed frame.
    lx, ly = -hy, hx
    keyed = [
        (-(x * lx + y * ly), int(member.lanelet.id), index)
        for index, (member, (x, y)) in enumerate(zip(members, starts))
    ]
    keyed.sort()
    return [members[index] for _left, _id, index in keyed]
