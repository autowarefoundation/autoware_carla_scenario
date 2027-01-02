"""What a route search asks of a Lanelet2 map: lanes, junctions, crosswalks.

Everything here works on a lanelet map and its routing graph passed in, in the
Lanelet2 map frame (right-handed, x East, y North), so it is tested on small
synthetic maps.  :class:`MapFeatures` caches the answers per lanelet: a search
asks the same lanelet the same question once per candidate route through it.

The definitions are the ones ``docs/logical_scenarios.md`` states:

* a **junction lanelet** carries a ``turn_direction`` tag and is no approach
  lane: a tagged turn pocket beside an untagged lane, and a tagged flare
  leading only into approach lanes, are before the junction
  (:func:`~..lanelet_junction.is_junction_lanelet`, #3083);
* the **lanes beside** a lanelet are its same-direction neighbours, counted
  outwards: its routing-graph neighbour (``left()`` / ``adjacentLeft()``,
  lane-changeable or not), else -- on a map whose lanes have bounds of their
  own, unrelated in the graph -- the non-junction road lanelet just beyond
  the outer bound (probed as the opposite lane is), on its level, heading
  within :data:`BESIDE_MAX_TURN_DEG` of it;
* the **opposite lane** abreast of a point is a lanelet running the other way
  (heading difference over :data:`OPPOSITE_MIN_TURN_DEG`) next to the
  outermost same-direction lane on either side, there: one sharing that
  lane's outer bound, else one within :data:`OPPOSITE_SEARCH_M` of it on its
  level (as a lane beside is: within
  :data:`~..coordinate.stacked.STACKED_HEIGHT_TOLERANCE_M` of its height,
  not a road over or under it) -- so a map of left-hand traffic (opposite
  lanes on the right) answers as one of right-hand traffic does.  Both
  lanes are followed along to the lanelet actually abreast of the point
  (:meth:`MapFeatures.abreast`), since the two directions of a road are
  often split into lanelets at different places; a lanelet's own opposite
  lane is the one abreast of its middle;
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
from typing import (
    TYPE_CHECKING,
    Callable,
    Generic,
    Iterator,
    Optional,
    Sequence,
    TypeVar,
)

# autoware_lanelet2_extension_python must be imported before lanelet2.
from autoware_lanelet2_extension_python.projection import MGRSProjector as _  # noqa: F401
import lanelet2.core
import lanelet2.geometry

from ..coordinate.map_cache import loaded_maps
from ..coordinate.stacked import STACKED_HEIGHT_TOLERANCE_M, height_at
from ..kinematics.angle import normalize_angle_rad
from ..lanelet_junction import TURN_DIRECTION_TAG, is_junction_lanelet, lanelet_key
from ..traffic_side import PLACEMENT_WORDS
from .model import PLACEMENT_SIDES, SIDES, by_traffic, side_sign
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
        LaneletLayer,
        LaneletMap,
        RegulatoryElement,
    )
    from lanelet2.routing import RoutingGraph

    from .sight import Background
    from .stop_index import StopLineIndex, StopLineRecord

__all__ = [
    "APPROACH_OPPOSITE_MIN_DEG",
    "APPROACH_SAME_MAX_DEG",
    "BARRIER_HEIGHT_M",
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
    "StopLineLanelet",
    "U_TURN_ACROSS_MAX_M",
    "U_TURN_EXIT_FACING_DEG",
    "U_TURN_FAR_M",
    "U_TURN_MIN_DEG",
    "U_TURN_NET_TOLERANCE_DEG",
    "path_heading_change",
    "path_net_heading_change",
    "turns_round",
    "UnsignalledStopLine",
    "approach_of",
    "junction_turn",
    "lanelet_outline",
    "map_features",
    "paths_from_left",
    "polyline_crossings",
    "polyline_stations",
    "polylines_cross",
    "shared_lead",
    "unsignalled_stop_lines",
]

#: The most lanelets a path through a junction is walked over: the lanelet
#: before it, its junction lanelets, the one after (:meth:`MapFeatures.path_lanelets`).
MAX_PATH_LANELETS = 8

#: A stop line further than this (m) beyond a lanelet's end is not on it.
_ON_STOP_LINE_M = 0.1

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
#: How far (m) above or below a height a barrier may be and still part a
#: road there (:meth:`MapFeatures.barrier_across`).
BARRIER_HEIGHT_M = 2.0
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
#: The least heading change (deg) through a path through a junction that
#: turns round (:meth:`MapFeatures.u_turn_exit`), from the end of the lane
#: leading into it to the start of the lane it leads onto
#: (:func:`path_heading_change`): a U-turn, whichever road it leads onto.
U_TURN_MIN_DEG = 165.0
#: How far short of :data:`U_TURN_MIN_DEG` (deg) the *net* heading change of
#: a path that turns round may be (:func:`path_net_heading_change`: from the
#: end of the lane into it straight to the start of the lane it leads onto,
#: in [-180, 180]), so that a loop is no U-turn whatever its sum: a 270
#: degree loop ends 90 degrees round, a 360 degree one (or a centreline
#: backtracking along itself) where it began.  The net change is the summed
#: one wrapped into [-180, 180], so beside a summed change of at least
#: :data:`U_TURN_MIN_DEG` this bounds only how far past antiparallel a
#: U-turn may end: within 30 degrees of antiparallel either way, twice the 15
#: :data:`U_TURN_MIN_DEG` leaves short of it, which takes a summed change up
#: to 210 degrees (a U-turn curling back in, onto a lane that starts at an
#: angle) and refuses every loop from there on, 60 degrees clear of a
#: 270-degree one.
U_TURN_NET_TOLERANCE_DEG = 15.0
#: Rounding (deg) a heading change of exactly :data:`U_TURN_MIN_DEG` is
#: allowed, so that one is a U-turn however its sum of chords rounds.
_ANGLE_TOLERANCE_DEG = 1e-6
#: The least heading change (deg) of a path through a junction that a
#: refusal to turn round names as turning back, short of a U-turn.
_TURNING_BACK_DEG = 135.0
#: How far back (m) from the end of a U-turn's approach lane -- along it
#: and the lanes straight before it -- a laid turn's opposite lane must run
#: back beside it (:meth:`MapFeatures.back_beside_problem`).
_U_TURN_PROBES_M = (1.0, 4.0, 7.0, 10.0)
#: How far (m) a lane is followed on, and back, for the points abreast of a
#: U-turn's approach lane: the two directions of a road are not always split
#: into lanelets at the same place.
_U_TURN_EXIT_REACH_M = 30.0
#: How far across (m), centreline to centreline, the lane a laid U-turn
#: turns onto may lie from its approach lane.
U_TURN_ACROSS_MAX_M = 30.0
#: The least angle (deg) between the approach lane and the lane a laid
#: U-turn turns onto, abreast of each other: the other way of the road, not
#: a road forking back at an acute angle.
U_TURN_EXIT_FACING_DEG = 165.0
#: The least distance across (m) between the approach lane and the lane a
#: laid U-turn turns onto: nearer, the two overlap (one lane mapped twice).
_U_TURN_ACROSS_MIN_M = 1.0
#: How far (m) a laid U-turn that finds no lane running back within
#: :data:`U_TURN_ACROSS_MAX_M` looks on, to tell a one-way road from one
#: whose other way is further off.
U_TURN_FAR_M = 60.0
#: Lanelet subtypes that are not for vehicles.
#: Lanelets a pedestrian walks, by subtype.
_WALKABLE = frozenset({"crosswalk", "walkway", "stairs"})
_NOT_ROADS = _WALKABLE | {"bicycle_lane", "road_shoulder", "parking"}


#: The lanelet subtypes roadgen reads as a road's lanes (roadgen-lanelet2's
#: ``lane_type``): the lanelets :func:`shared_bound_traffic_side` counts.
_ROAD_LANE_SUBTYPES = frozenset(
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


def shared_bound_traffic_side(lanelet_map: lanelet2.core.LaneletMap) -> Optional[str]:
    """The side of a lane its opposite traffic keeps to on *lanelet_map*, by
    the bounds opposite lanes share: ``"left"`` in right-hand traffic,
    ``"right"`` in left-hand traffic; ``None`` when no two-way road says, or
    as many say each side.

    The two lanes of a two-way road with nothing between them share a bound.
    Each keeps it on its left where traffic keeps right, and on its right
    where traffic keeps left.  So a bound (its points, either way round) that
    is the left bound of exactly two road lanelets (a subtype in
    :data:`_ROAD_LANE_SUBTYPES`, ``road`` when untagged) votes for
    right-hand traffic, and one that is the right bound of both votes for
    left-hand traffic; the side more bounds vote for is the map's.  This is
    how roadgen reads the handedness of a Lanelet2 map (roadgen-lanelet2's
    ``read::strips::handedness``), which its OpenDRIVE then writes as each
    road's ``rule``: one reading, whichever map a run measures on.
    """
    users: dict[tuple[int, ...], list[bool]] = {}
    for lanelet in lanelet_map.laneletLayer:
        attributes = lanelet.attributes
        subtype = str(attributes["subtype"]) if "subtype" in attributes else "road"
        if subtype not in _ROAD_LANE_SUBTYPES:
            continue
        for bound, is_left in ((lanelet.leftBound, True), (lanelet.rightBound, False)):
            key = tuple(int(point.id) for point in bound)
            if len(key) < 2:
                continue
            if key[0] > key[-1]:
                key = key[::-1]
            users.setdefault(key, []).append(is_left)
    keep_right = sum(1 for sides in users.values() if sides == [True, True])
    keep_left = sum(1 for sides in users.values() if sides == [False, False])
    if keep_right == keep_left:
        return None
    return "left" if keep_right > keep_left else "right"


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
            ``u_turn`` for one that turns round (:meth:`MapFeatures.u_turn_exit`):
            its heading turns by at least :data:`U_TURN_MIN_DEG` from the end
            of the lane leading into it to the start of the lane it leads
            onto, summed along it and net (no loop), whichever road that
            lane is on; else ``straight``, or the one non-straight
            ``turn_direction`` of its lanelets (``mixed`` for both ways) --
            a loop too.
        conflicts: Whether any lanelet of the path conflicts with the ego's
            way through.
    """

    lanelet: ConstLanelet
    approach: str
    turn: str
    conflicts: bool


@dataclass(frozen=True)
class Crosswalk:
    """A crosswalk across one leg of a junction, or across a stretch of road
    between junctions (:meth:`MapFeatures.lane_crosswalks`).

    Attributes:
        lanelet: The crosswalk lanelet.
        leg: ``entry`` or ``exit``; ``lane`` across a stretch of road.
        u: Where it crosses the ego's path, in metres from the junction entry
            (negative: before it); from the stretch's start.
        point: That crossing point ``(x, y)``.
        heading: The ego's path direction there (rad).
    """

    lanelet: ConstLanelet
    leg: str
    u: float
    point: tuple[float, float]
    heading: float


def _height_on(lanelet: ConstLanelet, s: float) -> float:
    """The height (m) of *lanelet*'s centreline *s* metres along it in plan
    (:func:`~..coordinate.stacked.height_at`)."""
    points = [(float(p.x), float(p.y), float(p.z)) for p in lanelet.centerline]
    return height_at(points, s)


def _on_level(lanelet: ConstLanelet, x: float, y: float, z: float) -> bool:
    """Whether *lanelet* is at height *z* where ``(x, y)`` is: its
    centreline's height at the arc position nearest the point is within
    :data:`~..coordinate.stacked.STACKED_HEIGHT_TOLERANCE_M` of *z*.

    A lanelet found near a point in plan only may be on another level -- a
    deck over the road, the street under it (#4322).
    """
    s, _t = _arc(lanelet, x, y)
    return abs(_height_on(lanelet, s) - z) <= STACKED_HEIGHT_TOLERANCE_M


def _nearest_on_level(
    layer: LaneletLayer, x: float, y: float, z: float, count: int, reach: float
) -> list[tuple[float, ConstLanelet]]:
    """``(distance, lanelet)`` of the *count* lanelets of *layer* nearest
    ``(x, y)`` in plan, nearest first, that are within *reach* (m) of it
    and on the level of height *z* there (:func:`_on_level`).

    Lanelets on another level do not take a place: where roads are stacked
    they could take every one of the *count* nearest and leave out the one
    on the level asked about (#4322).  Where none of the *count* nearest is
    off the level, these are the *count* nearest, as they always were.
    """
    query = lanelet2.core.BasicPoint2d(x, y)
    asked = count
    while True:
        found = lanelet2.geometry.findNearest(layer, query, asked)
        within = [(float(d), near) for d, near in found if float(d) <= reach]
        kept = [item for item in within if _on_level(item[1], x, y, z)]
        if len(kept) >= count or len(within) < len(found) or len(found) < asked:
            return kept[:count]
        asked *= 2


def _facing(
    chain: list[tuple[float, float]], x: float, y: float, heading: float
) -> tuple[float, float, float, bool]:
    """``(cx, cy, facing, interior)`` of the point of polyline *chain*
    nearest ``(x, y)``: where it is, how far (deg, 0 to 180) the heading of
    its segment there is off *heading*, and whether it is within the chain:
    not its clamped first or last point (the point lies beyond an end, not
    beside it), nor a chain of no length.  How a U-turn asks which way a lane
    runs beside its approach lane."""
    best: Optional[tuple[float, float, float, float, float]] = None
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(chain, chain[1:]):
        span = math.hypot(x1 - x0, y1 - y0)
        if span <= 1e-9:
            continue
        u = ((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / (span * span)
        u = min(1.0, max(0.0, u))
        cx, cy = x0 + u * (x1 - x0), y0 + u * (y1 - y0)
        gap = math.hypot(cx - x, cy - y)
        if best is None or gap < best[0]:
            best = (gap, travelled + u * span, cx, cy, math.atan2(y1 - y0, x1 - x0))
        travelled += span
    if best is None:
        return x, y, 0.0, False
    facing = abs(math.degrees(normalize_angle_rad(best[4] - heading)))
    return best[2], best[3], facing, 1e-3 < best[1] < travelled - 1e-3


def _chained(lanelets: Sequence[ConstLanelet]) -> list[tuple[float, float]]:
    """The centrelines of consecutive *lanelets* joined into one polyline, a
    point within 1e-6 m of the one before it dropped."""
    joined: list[tuple[float, float]] = []
    for each in lanelets:
        for point in _centreline(each):
            if (
                not joined
                or math.hypot(point[0] - joined[-1][0], point[1] - joined[-1][1]) > 1e-6
            ):
                joined.append(point)
    return joined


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


def polyline_stations(points: Sequence[tuple[float, float]]) -> list[float]:
    """How far along the polyline *points* each point is (m)."""
    stations = [0.0]
    for p, q in zip(points, points[1:]):
        stations.append(stations[-1] + math.hypot(q[0] - p[0], q[1] - p[1]))
    return stations


def polyline_crossings(
    a: Sequence[tuple[float, float]], b: Sequence[tuple[float, float]]
) -> Iterator[tuple[int, float, int, float]]:
    """Where the polylines *a* and *b* (map frame) cross or touch:
    ``(i, fa, j, fb)`` of each crossing of segment *i* of *a* with segment
    *j* of *b*, at fractions *fa* and *fb* along them, by *i* and then *j*.

    Lazily, so a caller asking for the first stops the walk there; a pair of
    segments whose bounding boxes do not meet is not intersected."""
    for i in range(len(a) - 1):
        (ax0, ay0), (ax1, ay1) = a[i], a[i + 1]
        if ax0 > ax1:
            ax0, ax1 = ax1, ax0
        if ay0 > ay1:
            ay0, ay1 = ay1, ay0
        for j in range(len(b) - 1):
            (bx0, by0), (bx1, by1) = b[j], b[j + 1]
            if (
                max(bx0, bx1) < ax0 - 1e-9
                or min(bx0, bx1) > ax1 + 1e-9
                or max(by0, by1) < ay0 - 1e-9
                or min(by0, by1) > ay1 + 1e-9
            ):
                continue
            hit = _segment_intersection(a[i], a[i + 1], b[j], b[j + 1])
            if hit is not None:
                yield i, hit[0], j, hit[1]


def polylines_cross(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
    fork: bool = False,
) -> bool:
    """Whether the polylines *a* and *b* (map frame) cross or touch
    (:func:`polyline_crossings`).

    *fork*: *a* forks off *b* (a path from the lane *b* comes along, left
    out of *a*): the stretch they share from *a*'s start
    (:func:`shared_lead`), where they touch without crossing, is not
    counted (#3179)."""
    lead = shared_lead(a, [p[0] for p in b], [p[1] for p in b]) if fork else -1
    # A crossing at or before segment *lead* is on the stretch a shares with
    # b, or where it parts from it.
    return any(i > lead for i, _fa, _j, _fb in polyline_crossings(a, b))


def lanelet_outline(lanelet: ConstLanelet | Lanelet) -> list[tuple[float, float]]:
    """*lanelet*'s outline in the Lanelet2 map's frame: its left bound, then
    its right bound back."""
    outline = [(float(p.x), float(p.y)) for p in lanelet.leftBound]
    outline += [(float(p.x), float(p.y)) for p in lanelet.rightBound][::-1]
    return outline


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


@dataclass(frozen=True)
class StopLineLanelet:
    """A lanelet a stop line lies across (:class:`UnsignalledStopLine`)."""

    lanelet_id: int
    s: float
    """Where on it the line lies (m along its centreline)."""
    outline: tuple[tuple[float, float], ...]
    """Its left bound, then its right bound back, in the Lanelet2 map's frame."""
    heading_rad: float
    """The way it runs there (its centreline's heading at ``s``)."""


@dataclass(frozen=True)
class UnsignalledStopLine:
    """A stop line no traffic light governs (:func:`unsignalled_stop_lines`)."""

    kind: str
    """What put it there: :data:`~.stop_index.STOP_SIGN` or
    :data:`~.stop_index.ROAD_MARKING`."""
    element_id: int
    """The regulatory element it is the stop line of."""
    line_id: int
    """Its line string."""
    points: tuple[tuple[float, float], ...]
    """Its points, in the Lanelet2 map's frame."""
    lanelets: tuple[StopLineLanelet, ...]
    """The lanelets it lies across, as the map's stop-line index places it."""


def unsignalled_stop_lines(features: MapFeatures) -> list[UnsignalledStopLine]:
    """Every stop line of *features*' map a vehicle stops at that no traffic
    light governs, by line id: a stop sign's or a road marking's
    (:data:`~.stop_index.UNSIGNALISED_KINDS`), each with its kind and the
    lanelets it lies across, as the map's stop-line index reads them
    (:attr:`MapFeatures.stop_lines`) -- a junction's own lines, past its
    entry, left out.  A detection area's line is none: a vehicle stops there
    only for an obstacle in the area."""
    from .stop_index import UNSIGNALISED_KINDS  # noqa: PLC0415

    by_line: dict[int, list[StopLineRecord]] = {}
    for record in features.stop_lines.records(UNSIGNALISED_KINDS):
        by_line.setdefault(record.line_id, []).append(record)
    found = []
    for line_id, records in sorted(by_line.items()):
        records.sort(key=lambda r: r.lanelet_id)
        lanelets = []
        for record in records:
            lanelet = features.lanelet(record.lanelet_id)
            lanelets.append(
                StopLineLanelet(
                    lanelet_id=record.lanelet_id,
                    s=record.s,
                    outline=tuple(lanelet_outline(lanelet)),
                    heading_rad=_heading_at(_centreline(lanelet), record.s),
                )
            )
        first = records[0]
        found.append(
            UnsignalledStopLine(
                kind=first.kind,
                element_id=first.element_id,
                line_id=line_id,
                points=first.points,
                lanelets=tuple(lanelets),
            )
        )
    return found


def _line_s(
    lanelet: ConstLanelet, line: Sequence[tuple[float, float]], length: float
) -> float:
    """Where on *lanelet* (of centreline *length*) the stop line *line* is (m
    along it): minus infinity when it lies before *lanelet*, infinity past it."""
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


_R = TypeVar("_R")


class _ByTheMap(Generic[_R]):
    """A judgment of a lanelet by a map: read on :class:`MapFeatures`, by
    their routing graph; read on the class itself, as the static method it
    was, by the loaded map's (``MapManager``), or by the tag alone while no
    map is loaded."""

    def __init__(
        self, judge: Callable[[Optional[MapFeatures], ConstLanelet], _R]
    ) -> None:
        self._judge = judge
        self.__doc__ = judge.__doc__

    def __get__(
        self, features: Optional[MapFeatures], owner: Optional[type] = None
    ) -> Callable[[ConstLanelet], _R]:
        judge = self._judge

        def judged(lanelet: ConstLanelet) -> _R:
            return judge(features, lanelet)

        judged.__doc__ = judge.__doc__
        return judged


def _in_junction(features: Optional[MapFeatures], lanelet: ConstLanelet) -> bool:
    """Whether *lanelet* is a junction lanelet (``turn_direction`` tagged, and
    no approach lane: :func:`~..lanelet_junction.is_junction_lanelet`), by the
    routing graph of *features*, else of the loaded map."""
    if features is None:
        return is_junction_lanelet(lanelet)
    key = lanelet_key(lanelet)
    found = features._junction.get(key)
    if found is None:
        found = is_junction_lanelet(lanelet, features.graph)
        features._junction[key] = found
    return found


def _turn_of(features: Optional[MapFeatures], lanelet: ConstLanelet) -> str:
    """A junction lanelet's ``turn_direction``, or ``""`` (an approach lane's
    tag too: it turns nowhere)."""
    if not _in_junction(features, lanelet):
        return ""
    return str(lanelet.attributes[TURN_DIRECTION_TAG])


class MapFeatures:
    """The questions a route search asks of a map, answered once per lanelet."""

    map: LaneletMap
    graph: RoutingGraph
    _lengths: dict[int, float]
    _lanes: dict[tuple[int, str], int]
    _opposite: dict[int, Optional[tuple[ConstLanelet, str]]]
    _opposite_gaps: dict[int, Optional[float]]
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
    _following: dict[int, list[ConstLanelet]]
    _junction_paths: dict[tuple[int, ...], dict[int, list[ConstLanelet]]]
    _stops: dict[int, list[tuple[float, int]]]
    _stop_index: Optional[StopLineIndex]
    _merges: dict[tuple[int, str], bool]
    _routable: set[int]
    _routable_known: bool
    _barriers: list[tuple[float, float, float, float, list[tuple[float, float, float]]]]
    _barriers_known: bool
    background: Optional[Background]
    _traffic_side: Optional[str]
    _traffic_side_known: bool
    #: By :func:`~..lanelet_junction.lanelet_key`: a lanelet passable both
    #: ways is judged each way round.
    _junction: dict[tuple[int, bool], bool]

    def __init__(
        self,
        lanelet_map: LaneletMap,
        routing_graph: RoutingGraph,
        background: Optional[Background] = None,
    ) -> None:
        self.map = lanelet_map
        self.graph = routing_graph
        self._lengths = {}
        self._junction = {}
        self._lanes = {}
        self._opposite = {}
        self._opposite_gaps = {}
        self._crosswalks = None
        self._conflicting = {}
        self._following = {}
        self._junction_paths = {}
        self._stops = {}
        self._stop_index = None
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

    #: Whether a lanelet is a junction lanelet (``turn_direction`` tagged,
    #: and no approach lane: :func:`~..lanelet_junction.is_junction_lanelet`),
    #: by these features' routing graph; read on the class, by the loaded
    #: map's, or the tag alone while none is.
    is_junction = _ByTheMap(_in_junction)
    #: A junction lanelet's ``turn_direction``, or ``""`` (an approach lane's
    #: tag too: it turns nowhere); read on the class, by the loaded map, or
    #: the tag alone while none is.
    turn = _ByTheMap(_turn_of)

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
        """The lanelets following it, by id (asked of the routing graph once
        a lanelet: route search and the stop-line index walk them often)."""
        key = int(lanelet.id)
        found = self._following.get(key)
        if found is None:
            found = sorted(self.graph.following(lanelet), key=lambda ll: int(ll.id))
            self._following[key] = found
        return list(found)

    def previous(self, lanelet: ConstLanelet) -> list[ConstLanelet]:
        """The lanelets preceding it, by id."""
        return sorted(self.graph.previous(lanelet), key=lambda ll: int(ll.id))

    def straightest_previous(self, lanelet: ConstLanelet) -> Optional[ConstLanelet]:
        """The lane that leads into it, or ``None``: of its predecessors, one
        that is no left or right turn, then the one that turns least into
        it, then the lowest id (:func:`_lane_behind`).  At a junction's exit
        the turns end as aligned with it as the straight lanelet does, so
        the turn tag decides there (#3400)."""
        return _lane_behind(self.graph.previous(lanelet), lanelet, self.graph)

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
        or behind, nor on another level (:func:`_on_level`: more than
        :data:`~..coordinate.stacked.STACKED_HEIGHT_TOLERANCE_M` off
        *lanelet*'s height abreast of the point, at the probe), is the one --
        if it heads within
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
        level = _height_on(lanelet, along)
        heading = _heading_at(points, along)
        hx, hy = math.cos(heading), math.sin(heading)
        sign = side_sign(side)
        bound = lanelet.leftBound if side == "left" else lanelet.rightBound
        px, py = self._probe_beyond(bound, mx, my)
        best: Optional[tuple[float, int, ConstLanelet, bool]] = None
        for gap, near in _nearest_on_level(
            self.map.laneletLayer, px, py, level, 6, OPPOSITE_SEARCH_M
        ):
            nearby: ConstLanelet = near
            if int(nearby.id) == int(lanelet.id):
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

    def _barred(
        self, bound: ConstLineString3d, other: ConstLanelet, at: tuple[float, float]
    ) -> bool:
        """Whether a barrier lies across the gap from *bound*'s point *at*
        to the lanelet *other* beyond it (:meth:`opposite_gap`): *bound* is
        one, *other*'s bound facing the gap -- the one nearer *at* -- is one,
        or one crosses the line between the two (:meth:`_parted`)."""
        near = [
            (math.hypot(q[0] - at[0], q[1] - at[1]), i, line, q)
            for i, line in enumerate((other.leftBound, other.rightBound))
            for q in [self.nearest_on(line, *at)]
        ]
        _gap, _i, facing, far = min(near, key=lambda item: item[:2])
        return _is_barrier(bound) or _is_barrier(facing) or self._parted(at, far)

    def _parted(self, a: tuple[float, float], b: tuple[float, float]) -> bool:
        """Whether a linestring of :data:`_BARRIER_TYPES` crosses the
        segment from *a* to *b* (never, when they are one point)."""
        return self.barrier_across(a, b) is not None

    def barrier_across(
        self,
        a: tuple[float, float],
        b: tuple[float, float],
        *,
        z: Optional[float] = None,
        within: float = BARRIER_HEIGHT_M,
    ) -> Optional[tuple[float, float]]:
        """Where a linestring of :data:`_BARRIER_TYPES` crosses the segment
        from *a* to *b*, or ``None`` (always, when they are one point).

        With *z* (m, the map frame), only a barrier segment with an end
        within *within* of it counts: one on a road above or below, at a
        grade separation, does not part this one."""
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 1e-6:
            return None
        if not self._barriers_known:
            for line in self.map.lineStringLayer:
                if "type" not in line.attributes:
                    continue
                if str(line.attributes["type"]) not in _BARRIER_TYPES:
                    continue
                points = [(float(p.x), float(p.y), float(p.z)) for p in line]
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
                if z is not None and min(abs(q0[2] - z), abs(q1[2] - z)) > within:
                    continue
                crossing = _segment_intersection(a, b, q0[:2], q1[:2])
                if crossing is not None:
                    fraction = crossing[0]
                    return (
                        a[0] + fraction * (b[0] - a[0]),
                        a[1] + fraction * (b[1] - a[1]),
                    )
        return None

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

    def opposite_gap(self, lanelet: ConstLanelet) -> Optional[float]:
        """How wide the unmapped area between it and its :meth:`opposite`
        lane is (m), abreast of its middle; ``None`` when it has none, or
        when a barrier parts them there.

        From the outer bound of the outermost same-direction lane on the
        opposite road's side -- its point nearest the point abreast on that
        lane's centreline -- to the opposite lanelet: ``0`` where the two
        share that bound (or the opposite lanelet reaches over it), the
        width of a median or of a gap the map leaves unmapped otherwise.

        A gap is open only where no barrier (:data:`_BARRIER_TYPES`: a road
        border, kerb, fence, guard rail or wall) lies across it: neither
        bound facing the gap is one, nor does one cross the line from the
        one bound to the other (:meth:`_parted`, what
        :meth:`beside_by_position` asks too).  A gap a barrier crosses -- a
        kerbed median island -- is no way into the opposite lane, so it
        measures ``None``, as the ego's driver (stl_driver's
        ``bridge_gaps``) carries the road only across a gap no barrier
        crosses.
        """
        key = int(lanelet.id)
        if key not in self._opposite_gaps:
            found = self.opposite(lanelet)
            gap: Optional[float] = None
            if found is not None:
                x, y = _point_at(_centreline(lanelet), self.length(lanelet) / 2.0)
                gap = self.gap_to_opposite(lanelet, found, x, y)
            self._opposite_gaps[key] = gap
        return self._opposite_gaps[key]

    def gap_to_opposite(
        self,
        lanelet: ConstLanelet,
        opposite: tuple[ConstLanelet, str],
        x: float,
        y: float,
        *,
        shared_barrier: bool = False,
    ) -> Optional[float]:
        """How wide the unmapped area between *lanelet* and its *opposite*
        lane -- ``(lanelet, side)``, as :meth:`opposite_abreast` finds it --
        is (m), abreast of ``(x, y)``, a point on *lanelet*; ``None`` when a
        barrier parts them there.

        Measured, and a barrier looked for, as :meth:`opposite_gap` says,
        which asks this at *lanelet*'s middle.  With *shared_barrier*, two
        lanes that touch (no gap) are parted too when either bound where
        they touch is a barrier (:data:`_BARRIER_TYPES`: a kerb down the
        middle of the road): what a vehicle crossing into the opposite lane
        asks.
        """
        other, side = opposite
        edge = self.abreast(self.outermost(lanelet, side, x, y), x, y)
        along, _t = _arc(edge, x, y)
        mx, my = _point_at(_centreline(edge), along)
        bound = edge.leftBound if side == "left" else edge.rightBound
        bx, by = self.nearest_on(bound, mx, my)
        gap = float(
            lanelet2.geometry.distance(other, lanelet2.core.BasicPoint2d(bx, by))
        )
        if gap > 0.0 and self._barred(bound, other, (bx, by)):
            return None
        if shared_barrier and gap <= 0.0 and self._barred(bound, other, (bx, by)):
            return None
        return gap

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

    def lanes_across(
        self, lanelet: ConstLanelet, x: float, y: float
    ) -> list[tuple[ConstLanelet, bool]]:
        """Every lane of the road abreast of ``(x, y)``, a point on *lanelet*:
        ``(lanelet, same)`` of each lane's lanelet abreast of the point,
        *same* whether it runs *lanelet*'s way.

        *lanelet* first, then the same-direction lanes on its left and on its
        right (as :meth:`outermost` walks them), then the opposite road's
        lane abreast of the point (:meth:`opposite_abreast`) and the lanes of
        that road on each side of it.  A one-way road has only its own lanes.
        """
        found: list[tuple[ConstLanelet, bool]] = []
        seen: set[int] = set()

        def walk(start: ConstLanelet, same: bool) -> None:
            first = self.abreast(start, x, y)
            if int(first.id) in seen:
                return
            seen.add(int(first.id))
            found.append((first, same))
            for side in ("left", "right"):
                current: ConstLanelet = first
                for _step in range(_MAX_LANES):
                    beside = self.neighbour(current, side)
                    if beside is None:
                        beside = self.beside_by_position(current, side, x, y)
                    if beside is None:
                        break
                    step: ConstLanelet = self.abreast(beside, x, y)
                    if int(step.id) in seen:
                        break
                    seen.add(int(step.id))
                    found.append((step, same))
                    current = step

        walk(lanelet, True)
        opposite = self.opposite_abreast(lanelet, x, y)
        if opposite is not None:
            walk(opposite[0], False)
        return found

    def traffic_side(self) -> Optional[str]:
        """The side of a lane its opposite traffic keeps to on this map:
        ``"left"`` in right-hand traffic, ``"right"`` in left-hand traffic.

        Read off the bounds the opposite lanes of its two-way roads share
        (:func:`shared_bound_traffic_side`, as roadgen reads it).  Where none
        do, or as many say each side, off where the opposite lanes are: the
        side of each road lanelet outside a junction that its
        :meth:`opposite` is on, in id order, until one side leads by
        :data:`_TRAFFIC_SIDE_LEAD` or every lanelet has said; the side more
        of them say.  ``None`` when neither says.  Asked once.
        """
        if not self._traffic_side_known:
            self._traffic_side = shared_bound_traffic_side(self.map)
            self._traffic_side_known = self._traffic_side is not None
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
        return PLACEMENT_WORDS[side].resolve(towards)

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

        Looked for abreast of ``(px, py)``: one sharing the bound, else one
        within :data:`OPPOSITE_SEARCH_M` of the point :data:`_PROBE_M` past
        it; either way on *edge*'s level there (:func:`_on_level`) -- not a
        road over or under it (#4322).

        A lanelet sharing the bound is one whose left or right bound *is*
        it, by id: ``findUsages`` also returns a lanelet that references a
        regulatory element with the bound's id, anywhere on the map.
        """
        points = _centreline(edge)
        along, _t = _arc(edge, px, py)
        mx, my = _point_at(points, along)
        heading = _heading_at(points, along)
        level = _height_on(edge, along)
        bound = edge.leftBound if side == "left" else edge.rightBound
        candidates: list[tuple[float, ConstLanelet]] = []
        try:
            sharing = list(self.map.laneletLayer.findUsages(bound))
        except Exception:  # noqa: BLE001 -- a binding without the overload
            sharing = []
        bx, by = self.nearest_on(bound, mx, my)
        for usage in sharing:
            other: ConstLanelet = usage
            if int(other.id) == int(edge.id) or not self.is_road(other):
                continue
            # The id of a linestring, inverted or not, is its own.
            if int(bound.id) not in (int(other.leftBound.id), int(other.rightBound.id)):
                continue
            if not _on_level(other, bx, by, level):
                continue
            if self._runs_opposite(other, mx, my, heading):
                candidates.append((0.0, other))
        if not candidates:
            # Not connected through a shared bound: look just beyond it.
            px, py = self._probe_beyond(bound, mx, my)
            for distance, near in _nearest_on_level(
                self.map.laneletLayer, px, py, level, 6, OPPOSITE_SEARCH_M
            ):
                nearby: ConstLanelet = near
                if int(nearby.id) == int(edge.id) or not self.is_road(nearby):
                    continue
                if self.is_junction(nearby) != self.is_junction(edge):
                    continue
                if self._runs_opposite(nearby, mx, my, heading):
                    candidates.append((distance, nearby))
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
    def speed_limit_kmh(lanelet: ConstLanelet) -> Optional[float]:
        """Its speed limit (km/h): Lanelet2's ``speed_limit`` attribute,
        ``None`` when it has none or one that is no finite number."""
        attributes = lanelet.attributes
        if "speed_limit" not in attributes:
            return None
        text = str(attributes["speed_limit"]).strip()
        try:
            value = float(text.removesuffix("km/h").strip())
        except ValueError:
            return None
        return value if math.isfinite(value) else None

    @staticmethod
    def light_arrows(element: RegulatoryElement) -> set[str]:
        """The ``arrow`` attributes of the light bulbs of traffic light
        *element* (an Autoware map's ``light_bulbs``: ``left``, ``right``,
        ``up``, or several joined by ``_``)."""
        arrows: set[str] = set()
        parameters = element.parameters
        if "light_bulbs" not in parameters:
            return arrows
        for bulbs in parameters["light_bulbs"]:
            for point in bulbs:
                if "arrow" in point.attributes:
                    arrows.add(str(point.attributes["arrow"]))
        return arrows

    @property
    def stop_lines(self) -> StopLineIndex:
        """The map's stop lines (:class:`~.stop_index.StopLineIndex`), read
        on first use: what route search, goal placement, the sweeper and
        the measures ask where a stop line is."""
        if self._stop_index is None:
            from .stop_index import StopLineIndex  # noqa: PLC0415

            self._stop_index = StopLineIndex(self)
        return self._stop_index

    def traffic_light_stops(self, lanelet: ConstLanelet) -> list[tuple[float, int]]:
        """The traffic lights it stops for, as ``(s, element id)``.

        ``s`` (m along it) is where the light's stop line lies across it, as
        the stop-line index has it (:attr:`stop_lines`); a light it names
        without any stop line (:meth:`~.stop_index.StopLineIndex.lights_without_line`)
        stops at its end.
        """
        from .stop_index import TRAFFIC_LIGHT  # noqa: PLC0415

        key = int(lanelet.id)
        if key not in self._stops:
            index = self.stop_lines
            stops = [
                (record.s, record.element_id)
                for record in index.on(key, (TRAFFIC_LIGHT,), inside_junction=True)
            ]
            stops += [
                (self.length(lanelet), int(element.id))
                for element in index.lights_without_line(key)
            ]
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
            turn = (
                "u_turn"
                if self.u_turn_exit(path) is not None
                else junction_turn(self, path)
            )
            key = (int(first.id), turn)
            conflicts = any(int(ll.id) in direct for ll in path)
            known = paths.get(key)
            if known is not None:
                conflicts = conflicts or known.conflicts
            paths[key] = JunctionMember(
                lanelet=first, approach=approach, turn=turn, conflicts=conflicts
            )
        return [paths[key] for key in sorted(paths)]

    def u_turn_exit(
        self,
        path: Sequence[ConstLanelet],
        entry: Optional[ConstLanelet] = None,
    ) -> Optional[ConstLanelet]:
        """The lanelet a path through a junction turns round onto, or ``None``
        for a path that does not turn round.

        *path* is a run of junction lanelets, in order.  It turns round onto
        the first successor of its last, by id, that it turns round onto
        (:meth:`turns_round_onto`) from *entry* (by default the lane leading
        into *path*, :meth:`straightest_previous`).  Nothing else counts:
        not its ``turn_direction`` tags, not which road it leads onto -- the
        other way of the approach road across a median of any width, a
        frontage road, a road forking back that sharply -- nor any lane
        beside it.
        """
        if not path:
            return None
        if entry is None:
            entry = self.straightest_previous(path[0])
        for leaving in sorted(self.following(path[-1]), key=lambda ll: int(ll.id)):
            if self.turns_round_onto(path, entry, leaving):
                return leaving
        return None

    def turns_round_onto(
        self,
        path: Sequence[ConstLanelet],
        entry: Optional[ConstLanelet],
        leaving: ConstLanelet,
    ) -> bool:
        """Whether a run of junction lanelets *path*, from *entry* (the lane
        leading into it, if any), turns round onto *leaving*: a road outside
        a junction, with the heading turning by at least
        :data:`U_TURN_MIN_DEG` from the end of *entry* along *path* to the
        start of *leaving*, summed and net (:func:`turns_round`: no loop)."""
        return (
            not self.is_junction(leaving)
            and self.is_road(leaving)
            and turns_round(path, entry, leaving)
        )

    def _straight_run(
        self,
        lanelet: ConstLanelet,
        forward: bool,
        reach: float,
        seen: set[int],
        walked: float = 0.0,
    ) -> list[ConstLanelet]:
        """The lanes straight after *lanelet* (*forward*) or before it,
        outside junctions, nearest first: on while less than *reach* m is
        walked (counted from *walked*), up to one already in *seen*, which
        each one taken joins."""
        step = self.straightest_following if forward else self.straightest_previous
        run: list[ConstLanelet] = []
        current = step(lanelet)
        while (
            current is not None
            and walked < reach
            and int(current.id) not in seen
            and not self.is_junction(current)
        ):
            lane: ConstLanelet = current
            run.append(lane)
            seen.add(int(lane.id))
            walked += self.length(lane)
            current = step(lane)
        return run

    def _probes_back(self, entry: ConstLanelet) -> list[tuple[float, float, float]]:
        """``(x, y, heading)`` at :data:`_U_TURN_PROBES_M` back from the end of
        *entry*, along it and the lanes straight before it outside junctions
        (as far as they go: at least the one nearest its end)."""
        before = self._straight_run(
            entry, False, max(_U_TURN_PROBES_M), {int(entry.id)}, self.length(entry)
        )
        points = _chained([*reversed(before), entry])
        length = math.fsum(
            math.hypot(x1 - x0, y1 - y0)
            for (x0, y0), (x1, y1) in zip(points, points[1:])
        )
        backs = [b for b in _U_TURN_PROBES_M if b < length] or [length / 2.0]
        out = []
        for distance_back in backs:
            along = length - distance_back
            x, y = _point_at(points, along)
            out.append((x, y, _heading_at(points, along)))
        return out

    def _lane_chain(self, lanelet: ConstLanelet) -> list[tuple[float, float]]:
        """The centreline of *lanelet* joined to the lanes straight before
        and after it, outside junctions, as far as
        :data:`_U_TURN_EXIT_REACH_M` each way."""
        seen = {int(lanelet.id)}
        before = self._straight_run(lanelet, False, _U_TURN_EXIT_REACH_M, seen)
        after = self._straight_run(lanelet, True, _U_TURN_EXIT_REACH_M, seen)
        return _chained([*reversed(before), lanelet, *after])

    def _back_beside(
        self,
        probes: Sequence[tuple[float, float, float]],
        chain: list[tuple[float, float]],
        reach: float = U_TURN_ACROSS_MAX_M,
    ) -> tuple[Optional[float], str]:
        """``(across, "")`` -- the mean signed distance across (m, left
        positive) from the *probes* to the lane *chain* -- when it runs back
        beside them, else ``(None, why not)``.

        At every probe the point of *chain* nearest it is within the chain
        (not its clamped first or last point: else the lane is staggered, or
        tapers away, there), facing at least :data:`U_TURN_EXIT_FACING_DEG`
        from the probe's heading (:func:`_facing`; else it is not
        antiparallel), at least :data:`_U_TURN_ACROSS_MIN_M` (else the lanes
        overlap) and at most *reach* across (else too far), on the same side
        at each.
        """
        acrosses: list[float] = []
        for px, py, heading in probes:
            back = math.hypot(px - probes[0][0], py - probes[0][1])
            cx, cy, facing, interior = _facing(chain, px, py, heading)
            if not interior:
                return None, (
                    "does not reach abreast of the approach lane "
                    f"{back + _U_TURN_PROBES_M[0]:.0f} m back from its end "
                    "(staggered, or tapering away)"
                )
            hx, hy = math.cos(heading), math.sin(heading)
            dx, dy = cx - px, cy - py
            if facing < U_TURN_EXIT_FACING_DEG:
                # A road forking back only when it does turn back.
                forking = ": a road forking back" if facing >= _TURNING_BACK_DEG else ""
                return None, (
                    f"is not antiparallel to it ({facing:.0f} degrees off its "
                    f"heading, under {U_TURN_EXIT_FACING_DEG:g}{forking})"
                )
            across = hx * dy - hy * dx
            if abs(across) < _U_TURN_ACROSS_MIN_M:
                return None, (
                    f"overlaps it ({abs(across):.2f} m across: the same lane "
                    "mapped twice)"
                )
            if abs(across) > reach:
                return None, f"is too far across ({abs(across):.1f} m, over {reach:g})"
            acrosses.append(across)
        if not (all(a > 0.0 for a in acrosses) or all(a < 0.0 for a in acrosses)):
            return None, "crosses from one side of it to the other"
        return math.fsum(acrosses) / len(acrosses), ""

    def back_beside_problem(self, entry: ConstLanelet, lanelet: ConstLanelet) -> str:
        """Why *lanelet* does not run back beside the end of *entry*, as a
        laid U-turn's opposite lane must (:meth:`_back_beside`, at
        :data:`_U_TURN_PROBES_M` back along *entry* and the lanes straight
        before it, against *lanelet* joined to the lanes straight before and
        after it); ``""`` when it does."""
        _across, why = self._back_beside(
            self._probes_back(entry), self._lane_chain(lanelet)
        )
        return why

    def across_back_beside(
        self, entry: ConstLanelet, lanelet: ConstLanelet
    ) -> Optional[float]:
        """The mean signed distance across (m, left positive) from the end of
        *entry* to *lanelet* when it runs back beside it
        (:meth:`back_beside_problem` finds nothing wrong), else ``None``."""
        across, _why = self._back_beside(
            self._probes_back(entry), self._lane_chain(lanelet)
        )
        return across

    def lane_back_beside(
        self, entry: ConstLanelet, reach: float = U_TURN_ACROSS_MAX_M
    ) -> Optional[tuple[ConstLanelet, float]]:
        """``(lanelet, across)`` of the nearest road lanelet, outside a
        junction, running back beside the end of *entry* on either side
        (:meth:`_back_beside`), at most *reach* m across (its mean distance
        across); ``None`` for none: what a laid U-turn's refusal names."""
        probes = self._probes_back(entry)
        x, y, _heading = probes[0]
        level = _height_on(entry, _arc(entry, x, y)[0])
        best: Optional[tuple[float, int, ConstLanelet]] = None
        for _distance, near in _nearest_on_level(
            self.map.laneletLayer, x, y, level, 64, reach
        ):
            nearby: ConstLanelet = near
            if int(nearby.id) == int(entry.id):
                continue
            if not self.is_road(nearby) or self.is_junction(nearby):
                continue
            across, _why = self._back_beside(probes, self._lane_chain(nearby), reach)
            if across is None:
                continue
            key = (abs(across), int(nearby.id))
            if best is None or key < best[:2]:
                best = (abs(across), int(nearby.id), nearby)
        if best is None:
            return None
        return best[2], best[0]

    def nearest_other_way(
        self, entry: ConstLanelet, reach: float = U_TURN_FAR_M
    ) -> Optional[tuple[ConstLanelet, str]]:
        """``(lanelet, why)`` of the nearest road lanelet, outside a junction
        and within *reach* m of the end of *entry*, running the other way
        there (more than 90 degrees off it where nearest, measured as
        :meth:`_back_beside` measures it: :func:`_facing`, against the lane
        joined to those straight before and after it), with why it does not
        run back beside *entry* (:meth:`_back_beside`; ``""`` when it does);
        ``None`` when there is none: a one-way road."""
        probes = self._probes_back(entry)
        x, y, heading = probes[0]
        level = _height_on(entry, _arc(entry, x, y)[0])
        for _distance, near in _nearest_on_level(
            self.map.laneletLayer, x, y, level, 64, reach
        ):
            nearby: ConstLanelet = near
            if int(nearby.id) == int(entry.id):
                continue
            if not self.is_road(nearby) or self.is_junction(nearby):
                continue
            chain = self._lane_chain(nearby)
            _cx, _cy, facing, _interior = _facing(chain, x, y, heading)
            if facing <= 90.0:
                continue
            _across, why = self._back_beside(probes, chain, reach)
            return nearby, why
        return None

    def _junction_runs(self, approach: ConstLanelet) -> list[list[ConstLanelet]]:
        """Every run of junction lanelets from a successor of *approach*, at
        most :data:`_MAX_JUNCTION_HOPS` long and visiting none twice,
        shortest first (then by ids)."""
        runs: list[list[ConstLanelet]] = []
        stack: list[list[ConstLanelet]] = [
            [ll] for ll in self.following(approach) if self.is_junction(ll)
        ]
        while stack:
            path = stack.pop()
            stack.extend(
                [*path, ll]
                for ll in self.following(path[-1])
                if self.is_junction(ll)
                and all(int(ll.id) != int(p.id) for p in path)
                and len(path) < _MAX_JUNCTION_HOPS
            )
            runs.append(path)
        runs.sort(
            key=lambda run: (
                math.fsum(self.length(ll) for ll in run),
                [int(ll.id) for ll in run],
            )
        )
        return runs

    def u_turn_paths(
        self, approach: ConstLanelet
    ) -> list[tuple[list[ConstLanelet], ConstLanelet]]:
        """The paths through the junction at the end of *approach* that turn
        round (:meth:`u_turn_exit`), each with the lanelet it leaves onto:
        every run of junction lanelets from a successor of *approach*, at
        most :data:`_MAX_JUNCTION_HOPS` long, shortest first (then by ids;
        :meth:`_junction_runs`).
        """
        return [
            (path, leaving)
            for path in self._junction_runs(approach)
            if (leaving := self.u_turn_exit(path, approach)) is not None
        ]

    def turning_back_paths(
        self, approach: ConstLanelet
    ) -> list[tuple[list[ConstLanelet], float]]:
        """``(path, degrees)`` of each run of junction lanelets from the end
        of *approach* (:meth:`_junction_runs`, as :meth:`u_turn_paths` walks
        them) whose heading turns by at least :data:`_TURNING_BACK_DEG` from
        *approach* to a lane it leads onto (:func:`path_heading_change`;
        *degrees* the most, by size), a U-turn or not: what a refusal to
        turn round names when none turns round (:meth:`u_turn_exit`) -- one
        short of a U-turn, or a loop.  Shortest first."""
        found: list[tuple[list[ConstLanelet], float]] = []
        for path in self._junction_runs(approach):
            turns = [
                abs(path_heading_change(path, approach, leaving))
                for leaving in self.following(path[-1])
                if not self.is_junction(leaving) and self.is_road(leaving)
            ]
            if turns and max(turns) >= _TURNING_BACK_DEG:
                found.append((path, max(turns)))
        return found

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
            entering = _lane_behind(before, path[0], self.graph)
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
        return [
            Crosswalk(
                lanelet, "entry" if u <= through / 2.0 else "exit", u, point, heading
            )
            for lanelet, u, point, heading in self._crossings(
                path, offsets[0], -CROSSWALK_WINDOW_M, through + CROSSWALK_WINDOW_M
            )
        ]

    def lane_crosswalks(
        self,
        lanelets: Sequence[ConstLanelet],
        start_s: float = 0.0,
        stop_s: Optional[float] = None,
    ) -> list[Crosswalk]:
        """The crosswalks across a stretch of road between junctions, away
        from them: those the centreline of *lanelets* (from *start_s* along
        the first to *stop_s* along the last, its end: ``None``) crosses, but
        not within :data:`CROSSWALK_WINDOW_M` of a junction it starts or
        ends at -- those cross the junction's leg
        (:meth:`junction_crosswalks`).  Each with ``leg`` ``"lane"`` and
        ``u`` metres from *start_s*; ordered by where they cross."""
        if not lanelets:
            return []
        last = len(lanelets) - 1
        stop = self.length(lanelets[last]) if stop_s is None else stop_s
        path: list[tuple[float, float]] = []
        for i, ll in enumerate(lanelets):
            lo = start_s if i == 0 else 0.0
            hi = stop if i == last else self.length(ll)
            points = _slice(_centreline(ll), lo, hi)
            path.extend(points if not path else points[1:])
        if len(path) < 2:
            return []
        span = math.fsum(self.length(ll) for ll in lanelets[:last]) + stop - start_s
        lo_u, hi_u = 0.0, span
        if any(self.is_junction(p) for p in self.previous(lanelets[0])):
            lo_u = max(lo_u, CROSSWALK_WINDOW_M - start_s)
        if any(self.is_junction(n) for n in self.following(lanelets[last])):
            # The junction starts where the last lanelet ends.
            junction_u = span + self.length(lanelets[last]) - stop
            hi_u = min(hi_u, junction_u - CROSSWALK_WINDOW_M)
        return [
            Crosswalk(lanelet, "lane", u, point, heading)
            for lanelet, u, point, heading in self._crossings(path, 0.0, lo_u, hi_u)
        ]

    def _crossings(
        self, path: list[tuple[float, float]], u0: float, lo_u: float, hi_u: float
    ) -> list[tuple[ConstLanelet, float, tuple[float, float], float]]:
        """``(crosswalk, u, point, heading)`` of each crosswalk *path*
        crosses between *lo_u* and *hi_u* metres along it (its first point
        at *u0*), the first crossing of each, ordered by *u*."""
        arc = [u0]
        for (x0, y0), (x1, y1) in zip(path, path[1:]):
            arc.append(arc[-1] + math.hypot(x1 - x0, y1 - y0))
        xs = [p[0] for p in path]
        ys = [p[1] for p in path]
        lo_x, hi_x = min(xs) - 1.0, max(xs) + 1.0
        lo_y, hi_y = min(ys) - 1.0, max(ys) + 1.0
        found: dict[int, tuple[ConstLanelet, float, tuple[float, float], float]] = {}
        for crosswalk, line, (min_x, max_x, min_y, max_y) in self._all_crosswalks():
            if max_x < lo_x or min_x > hi_x or max_y < lo_y or min_y > hi_y:
                continue
            for i, (p0, p1) in enumerate(zip(path, path[1:])):
                for q0, q1 in zip(line, line[1:]):
                    hit = _segment_intersection(p0, p1, q0, q1)
                    if hit is None:
                        continue
                    u = arc[i] + hit[0] * (arc[i + 1] - arc[i])
                    if u < lo_u - 1e-6 or u > hi_u + 1e-6:
                        continue
                    point = (
                        p0[0] + hit[0] * (p1[0] - p0[0]),
                        p0[1] + hit[0] * (p1[1] - p0[1]),
                    )
                    heading = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
                    cid = int(crosswalk.id)
                    if cid not in found:
                        found[cid] = (crosswalk, u, point, heading)
        return sorted(found.values(), key=lambda c: (c[1], int(c[0].id)))


#: The :class:`MapFeatures` of the last map that is not a shared one (one
#: slot, keyed by the map): :func:`map_features`.
_FEATURES: list[MapFeatures] = []


def map_features(
    lanelet_map: LaneletMap, routing_graph: Optional[RoutingGraph] = None
) -> MapFeatures:
    """*lanelet_map*'s :class:`MapFeatures`, made once per map and shared by
    whatever reads that map -- route search and its matches' frames (a
    sweep's ``route``), the sweeper's bindings and its stop-line
    constraints, the loaded map's ``MapManager.features`` -- so its stop
    lines, traffic side and per-lanelet caches are read once.

    Kept with a map this process shares
    (:mod:`~..coordinate.map_cache`), for as long as it does.  Of other
    maps, one at a time: asking for another lets the last one's go.  Its
    routing graph is *routing_graph*, or one made only when the features
    are (:func:`~..coordinate.map_manager.create_routing_graph`).
    """

    def build() -> MapFeatures:
        graph = routing_graph
        if graph is None:
            from ..coordinate.map_manager import (  # noqa: PLC0415
                create_routing_graph,
            )

            graph = create_routing_graph(lanelet_map)
        return MapFeatures(lanelet_map, graph)

    shared = loaded_maps.derived(lanelet_map, "features", build)
    if shared is not None:
        return shared
    if _FEATURES and _FEATURES[0].map is lanelet_map:
        return _FEATURES[0]
    held = build()
    _FEATURES[:] = [held]
    return held


def _path_headings(
    path: Sequence[ConstLanelet],
    entry: Optional[ConstLanelet],
    leaving: Optional[ConstLanelet],
) -> list[float]:
    """The headings (rad) along a run of lanelets: the end heading of
    *entry* (when given), each chord of their joined centreline, the start
    heading of *leaving* (when given)."""
    headings: list[float] = []
    if entry is not None:
        headings.append(_end_heading(entry))
    for lanelet in path:
        points = _centreline(lanelet)
        for (x0, y0), (x1, y1) in zip(points, points[1:]):
            if math.hypot(x1 - x0, y1 - y0) > 1e-6:
                headings.append(math.atan2(y1 - y0, x1 - x0))
    if leaving is not None:
        headings.append(_start_heading(leaving))
    return headings


def path_heading_change(
    path: Sequence[ConstLanelet],
    entry: Optional[ConstLanelet] = None,
    leaving: Optional[ConstLanelet] = None,
) -> float:
    """The signed heading change (deg, left positive) through a run of
    lanelets: from the end heading of *entry* (the lane leading into it,
    when given) along every chord of their joined centreline to the start
    heading of *leaving* (the lane it leads onto, when given), each turn
    added up, so a loop of more than half a turn reads as one.

    The lanes on either side give the path's headings where it starts and
    ends: a chord of a coarse centreline alone misses half the turn made
    along it."""
    headings = _path_headings(path, entry, leaving)
    return math.degrees(
        math.fsum(normalize_angle_rad(b - a) for a, b in zip(headings, headings[1:]))
    )


def path_net_heading_change(
    path: Sequence[ConstLanelet],
    entry: Optional[ConstLanelet] = None,
    leaving: Optional[ConstLanelet] = None,
) -> float:
    """The net heading change (deg, left positive, in [-180, 180]) through a
    run of lanelets: from the first heading :func:`path_heading_change`
    reads straight to its last, whatever the path does between -- a loop
    of a whole turn reads 0, one of three quarters -90."""
    headings = _path_headings(path, entry, leaving)
    if len(headings) < 2:
        return 0.0
    return math.degrees(normalize_angle_rad(headings[-1] - headings[0]))


def turns_round(
    path: Sequence[ConstLanelet],
    entry: Optional[ConstLanelet] = None,
    leaving: Optional[ConstLanelet] = None,
) -> bool:
    """Whether a run of lanelets turns round: its heading changes by at
    least :data:`U_TURN_MIN_DEG` either way summed along it
    (:func:`path_heading_change`), and by at least :data:`U_TURN_MIN_DEG`
    less :data:`U_TURN_NET_TOLERANCE_DEG` net (:func:`path_net_heading_change`),
    so a loop of 270 degrees or more -- or a centreline backtracking along
    itself -- does not, whatever its sum."""
    if abs(path_heading_change(path, entry, leaving)) < (
        U_TURN_MIN_DEG - _ANGLE_TOLERANCE_DEG
    ):
        return False
    return abs(path_net_heading_change(path, entry, leaving)) >= (
        U_TURN_MIN_DEG - U_TURN_NET_TOLERANCE_DEG - _ANGLE_TOLERANCE_DEG
    )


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
