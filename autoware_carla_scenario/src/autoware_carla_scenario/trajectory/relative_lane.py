"""Resolve a :class:`~.model.RelativeLanePose` to an absolute lanelet pose.

The arithmetic of OpenSCENARIO's ``RelativeLanePosition`` on a Lanelet2 map:

1. find the lanelet the reference entity is on, and how far along it
   (:func:`reference_lane_pose`);
2. go ``ds`` metres along that lane, from lanelet to following lanelet
   (:func:`advance_along_lane`);
3. go ``d_lane`` lanes across, through the routing graph's neighbours
   (:func:`shift_lanes`);
4. stand ``offset`` metres from that lanelet's centreline
   (:func:`relative_lane_pose`).

Everything works on a lanelet map and its routing graph passed in, in the
Lanelet2 map frame (right-handed, x East, y North), so it is tested on a
synthetic map with no :class:`~autoware_carla_scenario.coordinate.MapManager`;
:func:`reference_lane_pose_of` is the one function that reads the loaded map.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable, Iterable, Optional, Sequence, Union

# autoware_lanelet2_extension_python must be imported before lanelet2.
from autoware_lanelet2_extension_python.projection import MGRSProjector as _  # noqa: F401
import lanelet2.core
import lanelet2.geometry

from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose
from ..coordinate.stacked import choose_lanelet, height_at, lanelets_at
from ..kinematics.angle import normalize_angle_rad
from ..lanelet_junction import TURN_DIRECTION_TAG, is_junction_lanelet
from ..lanelet_junction import neighbour as _neighbour
from .model import RelativeLanePose

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet, Lanelet, LaneletMap
    from lanelet2.routing import RoutingGraph

__all__ = [
    "ABREAST_MARGIN_M",
    "LANE_PATH_MAX_LANELETS",
    "advance_along_lane",
    "lane_between",
    "reference_lane_pose",
    "reference_lane_pose_of",
    "relative_lane_pose",
    "shift_lanes",
    "walk_abreast",
]

#: Arc lengths closer than this (m) to a lanelet's end are at its end.
_EPSILON_M = 1e-9
#: Arc lengths closer than this (m) to a centreline vertex are at the vertex.
#: Lanelet2 sums a centreline's segments in its own order, so the ``s`` that
#: ``toArcCoordinates`` gives for a point snapped to a vertex can fall an ulp
#: or so short of the sum :func:`_heading_at` builds.
_VERTEX_TOLERANCE_M = 1e-9
#: How many lanelets a single ``ds`` may run through before it is taken to be
#: going round a loop with no end.
_MAX_HOPS = 10_000
#: How many lanelets :func:`walk_abreast` walks along a lane, as
#: :meth:`~autoware_carla_scenario.route.geometry.MapFeatures.abreast` does.
_MAX_ABREAST_HOPS = 20
#: How far (m) before a lanelet's start or past its end a point must project
#: for :func:`walk_abreast` to look further along the lane, and how much
#: nearer the point another lanelet must be to be walked to: within it, the
#: point is at a seam, where float noise must not move it on.
ABREAST_MARGIN_M = 0.01


# ---------------------------------------------------------------------------
# Centreline geometry
# ---------------------------------------------------------------------------


def _centreline(lanelet: Union[ConstLanelet, Lanelet]) -> list[tuple[float, float]]:
    return [(float(p.x), float(p.y)) for p in lanelet.centerline]


def _length(lanelet: Union[ConstLanelet, Lanelet]) -> float:
    return float(lanelet2.geometry.length(lanelet2.geometry.to2D(lanelet.centerline)))


def _heading_at(points: list[tuple[float, float]], s: float) -> float:
    """The centreline's direction (rad) at arc length *s*.

    A vertex belongs to the segment that *starts* there, as in
    :mod:`~autoware_carla_scenario.coordinate.transform`'s ``_interpolate_at_s``
    and ``_heading_at_s``, up to :data:`_VERTEX_TOLERANCE_M` (which they do
    not allow); at the last point, or past it, the last segment's heading.
    Zero-length segments have no direction and are skipped -- a centreline
    ending on a repeated point reads its last real segment's heading there,
    as those helpers also do since #2545 (#2367).  A caller after the segment arriving at a
    vertex asks a little before it (``s - 1e-6``).
    """
    travelled = 0.0
    last: Optional[float] = None
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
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


def _point_at(points: list[tuple[float, float]], s: float) -> tuple[float, float]:
    """The centreline point at arc length *s* (clamped to the centreline)."""
    # Kept apart from the other centreline interpolations (#2545): see
    # ``coordinate.stacked.height_at``.
    travelled = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        span = math.hypot(x1 - x0, y1 - y0)
        if span > 0.0 and travelled + span >= s:
            fraction = max(0.0, (s - travelled) / span)
            return x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)
        travelled += span
    return points[-1]


def _start_heading(lanelet: Union[ConstLanelet, Lanelet]) -> float:
    return _heading_at(_centreline(lanelet), 0.0)


def _end_heading(lanelet: Union[ConstLanelet, Lanelet]) -> float:
    """The centreline's direction (rad) at its end: that of its last segment
    with non-zero length, as :func:`_heading_at` reads past the end -- a
    centreline ending on a repeated point is not taken to face East (#2367)."""
    return _heading_at(_centreline(lanelet), math.inf)


def _turn(a: float, b: float) -> float:
    """The absolute angle (rad) between headings *a* and *b*."""
    return abs(normalize_angle_rad(b - a))


def _arc(
    lanelet: Union[ConstLanelet, Lanelet], x: float, y: float
) -> tuple[float, float]:
    """``(s, t)`` of a point against *lanelet*'s centreline; ``s`` clamped."""
    arc = lanelet2.geometry.toArcCoordinates(
        lanelet2.geometry.to2D(lanelet.centerline), lanelet2.core.BasicPoint2d(x, y)
    )
    return min(max(float(arc.length), 0.0), _length(lanelet)), float(arc.distance)


# ---------------------------------------------------------------------------
# 1. Where the reference entity is
# ---------------------------------------------------------------------------


def reference_lane_pose(
    lanelet_map: LaneletMap,
    x: float,
    y: float,
    heading: float,
    z: Optional[float] = None,
) -> Lanelet2Pose:
    """The lanelet pose of an entity at ``(x, y)`` facing *heading*.

    Args:
        lanelet_map: The Lanelet2 map.
        x, y: The entity's position in the map frame (m).
        heading: Its heading in the map frame (rad, counter-clockwise from
            East).
        z: Its elevation in the map frame, to tell stacked lanelets apart;
            ``None`` ignores elevation.

    Of the lanelets it is on -- several where lanelets overlap in a junction,
    meet at a seam, or are stacked over one another -- the elevation picks
    the level, then the one whose direction is nearest its heading wins, then
    the one nearest its elevation, then the lowest id: the rule
    :func:`~autoware_carla_scenario.coordinate.to_lanelet2` follows too
    (:func:`~autoware_carla_scenario.coordinate.stacked.choose_lanelet`).
    The lanelets weighed are gathered as it gathers them as well
    (:func:`~autoware_carla_scenario.coordinate.stacked.lanelets_at`): every
    one as near where more than eight are, and, when none of those is at the
    elevation given, the nearest at it up to 2 m farther in plan -- an entity
    on a deck just past its lanelet's bound is on the deck, not the road
    beneath (#4124).
    ``s`` is exact along the centreline (not snapped to a vertex).

    Raises:
        ValueError: If the map has no lanelets.
    """

    def measure(lanelet: Lanelet) -> tuple[float, tuple[float, float, float]]:
        s, t = _arc(lanelet, x, y)
        turn = _turn(heading, _heading_at(_centreline(lanelet), s))
        dz = 0.0
        if z is not None:
            # The surface where the entity is, not the lanelet's mean height:
            # a lanelet on a ramp is metres off its mean at either end.
            points = [(float(p.x), float(p.y), float(p.z)) for p in lanelet.centerline]
            dz = abs(height_at(points, s) - z)
        return dz, (s, t, turn)

    # Which lanelets are weighed is to_lanelet2's rule too: every one as near
    # where more than eight are (a large junction), and the nearest at the
    # entity's level when none of those is at it (a deck's edge) (#4124).
    found = lanelets_at(lanelet_map.laneletLayer, x, y, measure)
    if not found:
        raise ValueError("the map has no lanelets to place a relative pose on")
    lanelets: list[Lanelet] = []
    arcs: list[tuple[float, float]] = []
    ranks: list[tuple[float, float, int]] = []
    for dz, lanelet, (s, t, turn) in found:
        lanelets.append(lanelet)
        arcs.append((s, t))
        ranks.append((dz, turn, int(lanelet.id)))
    chosen = choose_lanelet(ranks)
    lanelet = lanelets[chosen]
    s, t = arcs[chosen]
    return Lanelet2Pose(
        lanelet_id=int(lanelet.id),
        s=s,
        t=t,
        heading=normalize_angle_rad(heading - _heading_at(_centreline(lanelet), s)),
    )


# ---------------------------------------------------------------------------
# 2. Along the lane
# ---------------------------------------------------------------------------


def _straightest(
    candidates: Iterable[ConstLanelet], heading: float, *, ahead: bool
) -> Optional[ConstLanelet]:
    """Of *candidates*, the one that turns least from *heading*; then lowest id.

    *ahead* compares each candidate's start with *heading* (a lanelet that
    follows), otherwise its end (a lanelet that precedes).  A walk back
    chooses with :func:`_lane_behind`, which asks the turn tag first.
    """
    options = list(candidates)
    if not options:
        return None
    return min(
        options,
        key=lambda lanelet: (
            _turn(heading, _start_heading(lanelet) if ahead else _end_heading(lanelet)),
            int(lanelet.id),
        ),
    )


#: The ``turn_direction`` values of a junction lanelet that turns.
_TURNS = ("left", "right")


def _is_turn(lanelet: ConstLanelet, routing_graph: RoutingGraph) -> bool:
    """Whether *lanelet* is a junction lanelet tagged as a left or right turn
    (:func:`~..lanelet_junction.is_junction_lanelet`: not an approach lane
    tagged for the blinker, #3083)."""
    attributes = lanelet.attributes
    return (
        TURN_DIRECTION_TAG in attributes
        and str(attributes[TURN_DIRECTION_TAG]) in _TURNS
        and is_junction_lanelet(lanelet, routing_graph)
    )


def _lane_behind(
    candidates: Iterable[ConstLanelet],
    lanelet: ConstLanelet,
    routing_graph: RoutingGraph,
) -> Optional[ConstLanelet]:
    """Of *candidates*, predecessors of *lanelet*, the lane that leads into it.

    One that is not a left or right turn first, then the one whose end turns
    least from *lanelet*'s start (as :func:`_straightest`), then the lowest
    id.  The turn tag decides first because every lanelet of a junction ends
    aligned with the road it leads onto: at a junction's exit the straight
    lanelet and the turns all end within a few degrees of it (#3398).
    """
    options = list(candidates)
    if not options:
        return None
    heading = _start_heading(lanelet)
    return min(
        options,
        key=lambda before: (
            _is_turn(before, routing_graph),
            _turn(heading, _end_heading(before)),
            int(before.id),
        ),
    )


def advance_along_lane(
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    lanelet_id: int,
    s: float,
    ds: float,
    *,
    one_way_ahead: bool = False,
    at_branch: Optional[
        Callable[[Sequence[ConstLanelet]], Optional[ConstLanelet]]
    ] = None,
) -> tuple[int, float]:
    """``(lanelet_id, s)`` *ds* metres along the lane from *s* on *lanelet_id*.

    Past a lanelet's end the walk continues on the lanelet that follows it in
    *routing_graph*, before its start on the one that precedes it; where there
    are several, :func:`_straightest` chooses the one ahead and
    :func:`_lane_behind` the one behind (one that is no left or right turn
    first: #3400).  With *one_way_ahead*, a walk ahead that comes to several
    lanelets following is refused instead: which way the lane goes on is not
    known there (a junction's entry, where the straightest start can be a
    turn's).

    *at_branch*, given, chooses instead, ahead and behind alike: of the
    lanelets following (or preceding), in the routing graph's order, the one
    the walk goes on along, ``None`` for none.  The scenario_simulator_v2
    importer passes its straight-on rule, the lanelet tagged
    ``turn_direction: straight``, else the first (``ssv2.convert._straight_on``, #4526).

    Raises:
        ValueError: If the walk runs off a lanelet that nothing follows (or
            precedes), or, with *one_way_ahead*, comes ahead to a lanelet that
            several follow.
    """
    # A Lanelet, then the routing graph's ConstLanelets.
    lanelet: ConstLanelet = lanelet_map.laneletLayer[lanelet_id]
    target = s + ds
    for _hop in range(_MAX_HOPS):
        length = _length(lanelet)
        if -_EPSILON_M <= target <= length + _EPSILON_M:
            return int(lanelet.id), min(max(target, 0.0), length)
        if target > length:
            options = list(routing_graph.following(lanelet))
            if one_way_ahead and len(options) > 1:
                raise ValueError(
                    f"ds={ds:g} m runs {target - length:.2f} m past the end of "
                    f"lanelet {lanelet.id}, which lanelets "
                    f"{sorted(int(o.id) for o in options)} follow: which one "
                    "the lane goes on along is not known"
                )
            following = (
                _straightest(options, _end_heading(lanelet), ahead=True)
                if at_branch is None
                else at_branch(options)
            )
            if following is None:
                raise ValueError(
                    f"ds={ds:g} m runs {target - length:.2f} m past the end of "
                    f"lanelet {lanelet.id}, which no lanelet follows"
                )
            target -= length
            lanelet = following
        else:
            behind = list(routing_graph.previous(lanelet))
            previous = (
                _lane_behind(behind, lanelet, routing_graph)
                if at_branch is None
                else at_branch(behind)
            )
            if previous is None:
                raise ValueError(
                    f"ds={ds:g} m runs {-target:.2f} m before the start of "
                    f"lanelet {lanelet.id}, which no lanelet precedes"
                )
            lanelet = previous
            target += _length(lanelet)
    raise ValueError(f"ds={ds:g} m goes through more than {_MAX_HOPS} lanelets")


# ---------------------------------------------------------------------------
# 3. Across lanes
# ---------------------------------------------------------------------------


def _gap(lanelet: Union[ConstLanelet, Lanelet], x: float, y: float) -> float:
    """How far ``(x, y)`` is from *lanelet*'s centreline (m)."""
    s, _t = _arc(lanelet, x, y)
    px, py = _point_at(_centreline(lanelet), s)
    return math.hypot(px - x, py - y)


def _overrun(lanelet: ConstLanelet, x: float, y: float) -> float:
    """How far (m) ``(x, y)`` projects before *lanelet*'s start or past its
    end, along the centreline's first or last direction; 0 where it projects
    onto the centreline."""
    points = _centreline(lanelet)
    s, _t = _arc(lanelet, x, y)
    if s <= _EPSILON_M:
        heading = _heading_at(points, 0.0)
        x0, y0 = points[0]
        return -((x - x0) * math.cos(heading) + (y - y0) * math.sin(heading))
    if s >= _length(lanelet) - _EPSILON_M:
        heading = _heading_at(points, math.inf)
        x1, y1 = points[-1]
        return (x - x1) * math.cos(heading) + (y - y1) * math.sin(heading)
    return 0.0


def walk_abreast(
    routing_graph: RoutingGraph, lanelet: ConstLanelet, x: float, y: float
) -> list[ConstLanelet]:
    """The lanelets from *lanelet* along its lane to the one ``(x, y)`` is
    abreast of, *lanelet* first and that one last.

    Where two lanes are cut into lanelets at different places, the routing
    graph's neighbour of a lanelet can end before a point on it, or start
    after it (#3430).  Only where the point projects more than
    :data:`ABREAST_MARGIN_M` before *lanelet*'s start or past its end, the
    lane is walked forwards and backwards through the routing graph -- not
    into or out of a junction -- while that brings its centreline at least
    :data:`ABREAST_MARGIN_M` nearer the point, as
    :meth:`~autoware_carla_scenario.route.geometry.MapFeatures.abreast` walks.
    Otherwise -- the point beside *lanelet*, or at its seam with the next --
    it is ``[lanelet]``.
    """
    path: list[ConstLanelet] = [lanelet]
    if _overrun(lanelet, x, y) <= ABREAST_MARGIN_M:
        return path
    current: ConstLanelet = lanelet
    best = _gap(lanelet, x, y)
    junction = is_junction_lanelet(lanelet, routing_graph)
    seen = {int(lanelet.id)}
    for _hop in range(_MAX_ABREAST_HOPS):
        nearer: Optional[ConstLanelet] = None
        others = sorted(routing_graph.previous(current), key=lambda ll: int(ll.id))
        others += sorted(routing_graph.following(current), key=lambda ll: int(ll.id))
        for other in others:
            if (
                int(other.id) in seen
                or is_junction_lanelet(other, routing_graph) != junction
            ):
                continue
            gap = _gap(other, x, y)
            if gap < best - ABREAST_MARGIN_M:
                best, nearer = gap, other
        if nearer is None:
            break
        seen.add(int(nearer.id))
        path.append(nearer)
        current = nearer
    return path


def shift_lanes(
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    lanelet_id: int,
    s: float,
    d_lane: int,
) -> tuple[int, float]:
    """``(lanelet_id, s)`` *d_lane* lanes to the left (negative: right) of a point.

    Each step goes to the routing graph's neighbour of the lanelet, on along
    that lane to its lanelet abreast of the point on the centreline (the
    neighbour's predecessor or successor where the two lanes are cut into
    lanelets at different places, :func:`walk_abreast`), and puts ``s`` where the
    point projects onto that lanelet's centreline, so a lane on the outside of
    a bend -- longer than the inside one -- keeps the point abreast rather than
    at the same distance from its start.

    Raises:
        ValueError: If a lanelet on the way has no neighbour on that side.
    """
    lanelet: ConstLanelet = lanelet_map.laneletLayer[lanelet_id]
    left = d_lane > 0
    side = "left" if left else "right"
    for step in range(abs(d_lane)):
        neighbour = _neighbour(routing_graph, lanelet, left)
        if neighbour is None:
            signed = d_lane.__format__("+d")
            raise ValueError(
                f"d_lane={signed}: lanelet {lanelet.id} has no lane to its "
                f"{side} (after {step} of {abs(d_lane)} lane changes)"
            )
        x, y = _point_at(_centreline(lanelet), s)
        lanelet = walk_abreast(routing_graph, neighbour, x, y)[-1]
        s, _t = _arc(lanelet, x, y)
    return int(lanelet.id), s


# ---------------------------------------------------------------------------
# 4. Altogether
# ---------------------------------------------------------------------------


def relative_lane_pose(
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    reference: Lanelet2Pose,
    position: RelativeLanePose,
) -> Lanelet2Pose:
    """The absolute lanelet pose *position* names, from the *reference* pose.

    The reference's own lateral offset and heading do not carry over:
    ``offset`` is measured from the target lane's centreline and ``yaw`` from
    its direction, as OpenSCENARIO measures them.  An unstated ``yaw`` gives
    ``heading=0`` here; the trajectory then takes its direction from the path.
    """
    lanelet_id, s = advance_along_lane(
        lanelet_map, routing_graph, reference.lanelet_id, reference.s, position.ds
    )
    if position.d_lane:
        lanelet_id, s = shift_lanes(
            lanelet_map, routing_graph, lanelet_id, s, position.d_lane
        )
    return Lanelet2Pose(
        lanelet_id=lanelet_id,
        s=s,
        t=float(position.offset),
        heading=0.0 if position.yaw is None else float(position.yaw),
    )


def reference_lane_pose_of(pose: CarlaWorldPose) -> Lanelet2Pose:
    """:func:`reference_lane_pose` of a CARLA world pose, on the loaded map."""
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415
    from ..coordinate.transform import carla_xy_to_map  # noqa: PLC0415

    manager = MapManager.get_instance()
    x, y = carla_xy_to_map(pose.x, pose.y, manager.mgrs_offset)
    return reference_lane_pose(
        manager.lanelet_map,
        x,
        y,
        -math.radians(pose.yaw),
        pose.z + manager.z_offset,
    )


def lanelet_ahead(
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    at: Lanelet2Pose,
    count: int,
) -> Optional[tuple[int, float]]:
    """The lanelet *count* lanelets on from the one at *at*, and how far it
    is to its start, m: straight on at each fork (the turn least, as
    :func:`advance_along_lane` goes); ``None`` where the lane ends first.
    ``count`` 0 is the lanelet at *at*, 0 m on."""
    lanelet = lanelet_map.laneletLayer[at.lanelet_id]
    ahead = -float(at.s)
    for _step in range(count):
        ahead += _length(lanelet)
        following = _straightest(
            routing_graph.following(lanelet, False), _end_heading(lanelet), ahead=True
        )
        if following is None:
            return None
        lanelet = following
    return int(lanelet.id), max(0.0, ahead)


def lane_end_ahead_m(
    lanelet_map: LaneletMap,
    routing_graph: RoutingGraph,
    at: Lanelet2Pose,
    within: float,
) -> Optional[float]:
    """How far on from *at* its lane ends, m -- straight on at each fork, as
    :func:`lanelet_ahead` goes -- where it ends within *within* metres: a
    lanelet with no successor; ``None`` where it goes on further."""
    lanelet = lanelet_map.laneletLayer[at.lanelet_id]
    ahead = _length(lanelet) - float(at.s)
    while ahead <= within:
        following = _straightest(
            routing_graph.following(lanelet, False), _end_heading(lanelet), ahead=True
        )
        if following is None:
            return max(0.0, ahead)
        lanelet = following
        ahead += _length(lanelet)
    return None


#: The most lanelets :func:`lane_between` walks from one pose to the next.
LANE_PATH_MAX_LANELETS = 16
#: How much longer than the straight line between them (a factor, plus
#: :data:`_LANE_PATH_SLACK_M`) the way along the lanes may be: further, the
#: two poses are not on one drive along them (a lane the other way round a
#: block), and :func:`lane_between` finds none.
_LANE_PATH_MAX_DETOUR = 2.0
_LANE_PATH_SLACK_M = 20.0


def lane_between(
    lanelet_map: LaneletMap,
    graph: RoutingGraph,
    start: Lanelet2Pose,
    end: Lanelet2Pose,
    step: float,
) -> Optional[list[Lanelet2Pose]]:
    """The poses every *step* metres along the lanes from *start* to *end*,
    both left out: the shortest way through following lanelets (no lane
    change) from *start*'s lanelet to *end*'s, along their centrelines, the
    lateral offset ``t`` moving evenly from *start*'s to *end*'s along it.

    ``None`` when there is no such way -- *end* behind *start*, on a lane
    beside it (a lane change), beyond :data:`LANE_PATH_MAX_LANELETS` lanelets
    -- or it is more than twice the straight line between them (plus 20 m)
    long; an empty list when they are nearer than *step* along it.
    """
    layer = lanelet_map.laneletLayer
    first = layer[start.lanelet_id]
    first_length = _length(first)
    from_s = min(max(start.s, 0.0), first_length)
    to_s = end.s
    ax, ay = _point_at(_centreline(first), from_s)
    last = layer[end.lanelet_id]
    to_s = min(max(to_s, 0.0), _length(last))
    bx, by = _point_at(_centreline(last), to_s)
    limit = _LANE_PATH_MAX_DETOUR * math.hypot(bx - ax, by - ay) + _LANE_PATH_SLACK_M
    ids: list[int] = []
    spans: list[tuple[float, float]] = []
    if start.lanelet_id == end.lanelet_id and to_s >= from_s - 1e-9:
        ids = [start.lanelet_id]
        spans = [(from_s, max(to_s, from_s))]
    else:
        if start.lanelet_id == end.lanelet_id:
            # Behind *start* on its own lanelet: a way round, not one drive.
            behind: Optional[list[Lanelet2Pose]] = None
            return behind
        # The routing graph's own shortest path (cost 0: distance), no lane
        # change; how long it may be is judged below.
        path = graph.shortestPath(first, last, 0, False)
        if path is None or len(path) > LANE_PATH_MAX_LANELETS:
            none: Optional[list[Lanelet2Pose]] = None
            return none
        for lanelet in path:
            ids.append(int(lanelet.id))
        for index, lanelet_id in enumerate(ids):
            begin = from_s if index == 0 else 0.0
            stop = to_s if index == len(ids) - 1 else _length(layer[lanelet_id])
            spans.append((begin, stop))
    total = 0.0
    for begin, stop in spans:
        total += stop - begin
    if total > limit:
        too_far: Optional[list[Lanelet2Pose]] = None
        return too_far
    poses: list[Lanelet2Pose] = []
    if step <= 0.0:
        return poses
    along = step
    index = 0
    passed = 0.0
    while along < total - 0.5 * step and index < len(ids):
        begin, stop = spans[index]
        if along > passed + (stop - begin) + 1e-9:
            passed += stop - begin
            index += 1
            continue
        share = along / total
        poses.append(
            Lanelet2Pose(
                ids[index],
                begin + (along - passed),
                start.t + (end.t - start.t) * share,
                0.0,
            )
        )
        along += step
    return poses
