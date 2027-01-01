"""Place a route pose (``RouteLanePose`` and its kin) on the map.

Each function takes the :class:`~.frame.RouteFrame` of the scenario's route
and, for a pose measured from the ego, the ego's route s when the action
starts; it returns a :class:`~autoware_carla_scenario.coordinate.poses.Lanelet2Pose`
for a pose on a lane, or a :class:`~autoware_carla_scenario.trajectory.MapPose`
for one off it (a crosswalk, the roadside).  A pose the map cannot give -- no
opposite lane there, no crosswalk on that leg -- raises a ``ValueError`` that
says which, so the action's error names the vertex and the reason.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional, Union

# autoware_lanelet2_extension_python must be imported before lanelet2.
from autoware_lanelet2_extension_python.projection import MGRSProjector as _MGRS  # noqa: F401

from ..coordinate.poses import Lanelet2Pose
from ..kinematics.angle import normalize_angle_rad
from ..trajectory.model import (
    MapPose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteLanePose,
    RouteOppositePose,
    RouteRoadsidePose,
)
from ..trajectory.relative_lane import (
    _arc,
    _centreline,
    _heading_at,
    _point_at,
    advance_along_lane,
    walk_abreast,
)
from .frame import RouteFrame
from .model import KERB_PASS, KERB_SIDE, SIDES, side_sign, tristate_holds
from .geometry import (
    BESIDE_MAX_TURN_DEG,
    Crosswalk,
    JunctionMember,
    MapFeatures,
    _height_on,
    _is_barrier,
    _joined_centreline,
    _nearest_on_level,
    _segment_intersection,
    lanelet_outline,
    paths_from_left,
)

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet

__all__ = [
    "RoutePose",
    "crossing_path",
    "forks_off_route",
    "junction_centre",
    "junction_traffic_lights",
    "kerb_offset_m",
    "kerb_room",
    "paths_from_left",
    "resolve_route_pose",
    "route_anchor_s",
    "route_base_s",
    "start_speed_limit_kmh",
]

RoutePose = Union[
    RouteLanePose,
    RouteOppositePose,
    RouteCrossingPose,
    RouteCrosswalkPose,
    RouteRoadsidePose,
]


def route_base_s(
    frame: RouteFrame, anchor: Optional[str], ego_s: Optional[float]
) -> float:
    """Route s a pose's ``ds`` counts from: its anchor's, else the ego's.

    Raises:
        ValueError: If there is no anchor and no ego position to count from.
    """
    if anchor:
        return route_anchor_s(frame, anchor)
    if ego_s is None:
        raise ValueError(
            "a route pose without an anchor is measured from the ego, and the "
            "ego's position on the route is not known"
        )
    return ego_s


def route_anchor_s(frame: RouteFrame, anchor: Optional[str]) -> float:
    """Route s of *anchor* on *frame* (``None``: the route's start).

    The match's own anchors (:meth:`~.model.RouteMatch.anchor_s`), and the
    two placed on the map, each found once a frame and kept:

    * ``cross:K:<approach>[:<turn>[:<path>]]`` -- where the route's reference
      line crosses the centreline of the path through junction ``K`` that a
      :class:`~autoware_carla_scenario.trajectory.RouteCrossingPose` with
      that approach, turn and path picks (:func:`crossing_path`), the first
      such point along the route;
    * ``junction:K:centre`` -- the route s nearest junction ``K``'s centre
      (:func:`junction_centre`);
    * ``junction:K:stop`` -- where the route crosses the stop line it stops at
      going into junction ``K`` (:func:`junction_stop_s`): ``junction:K:entry``
      where the line is at the junction's start, further in where the map
      paints it on a junction lanelet ahead of every conflict;
    * ``segment:K:crosswalk`` -- where the route crosses the first crosswalk
      across lane segment ``K`` away from the junctions it meets (a lane
      segment's ``crosswalk``; :meth:`~.frame.RouteFrame.lane_crosswalks`).

    Both are looked for on junction ``K``'s own stretch of the route
    (:meth:`~.frame.RouteFrame.junction_stretch`: from the start of the
    lanelet it is entered from to the end of the one it is left onto), so a
    route that passes the same junction twice finds each on its own pass.

    Raises:
        ValueError: On an anchor the route or the map cannot give, saying
            which (no such junction or path, a path that does not cross the
            route).
    """
    from .model import anchor_needs_map, parse_anchor, parse_cross  # noqa: PLC0415

    if not anchor_needs_map(anchor):
        return frame.match.anchor_s(anchor)
    text = str(anchor).strip()
    if text in frame.anchors:
        return frame.anchors[text]
    kind, index, end = parse_anchor(text)
    if kind == "cross":
        approach, turn, path = parse_cross(end)
        lanelet_id, points, _entry = crossing_path(frame, index, approach, turn, path)
        found = frame.crossing_with(
            points,
            frame.junction_stretch(index),
            fork=forks_off_route(frame, index, lanelet_id),
        )
        if found is None:
            raise ValueError(
                f"anchor {text!r}: that path through junction {index} does not "
                "cross the route's reference line"
            )
        crossing: tuple[float, float] = found
        s = crossing[0]
    elif end == "stop":
        s = junction_stop_s(frame, index)
    elif end == "crosswalk":
        crosswalks = frame.lane_crosswalks(index)
        if not crosswalks:
            raise ValueError(
                f"anchor {text!r}: no crosswalk crosses lane segment {index} of "
                'the route (ask for one with the segment\'s crosswalk: "yes")'
            )
        s = crosswalks[0].u
    else:
        cx, cy = junction_centre(frame, index)
        from_s, to_s = frame.junction_stretch(index)
        s, _gap = frame.project_within(cx, cy, from_s, to_s)
    frame.anchors[text] = s
    return s


def junction_stop_s(frame: RouteFrame, index: int) -> float:
    """Route s where the route crosses the stop line it stops at going into
    junction *index*: the line of the way in
    (:meth:`~.stop_index.StopLineIndex.ending_at`), a traffic light's, a
    stop sign's or a road marking's -- one on a junction lanelet before the
    way through it meets another approach, or one lying across the lane
    leading in whose element that lane or the junction's first lanelet
    holds -- that lanelet read with its twins
    (:meth:`~.stop_index.StopLineIndex.twins`; a twin's line, off the
    route, is placed where it is abreast of it).  Such a line can lie well into the junction (a turn lane the map
    tags with ``turn_direction`` before the junction proper, and no
    approach lane: beside no untagged lane, and leading into a junction
    lanelet): the route
    stops there, not at ``junction:K:entry``.  Of several, the one nearest
    the junction.

    The lines are read as the route search reads a lane segment's
    ``stop_line`` / ``traffic_light_stop_line``
    (:meth:`~.search._Search._stop_lines_hold`): at the end of the route's
    lanelets before the junction's first, summed from the map, and with the
    clearance of the frame's ego (:func:`~.stop_index.light_clearance_m`).
    Not at the match's ``junction:K:entry``, whose segment ends a case
    carries rounded (:meth:`~.model.RouteMatch.to_config`): a rounded end
    past a line at the junction lanelet's start would miss it, on a route
    the search matched for it.

    Raises:
        ValueError: If the route has no such junction, or no stop line there.
    """
    from .stop_index import STOP_KINDS, light_clearance_m  # noqa: PLC0415

    first = frame.match.junction(index).lanelet_ids[0]
    ids = [int(lanelet.id) for lanelet in frame.lanelets]
    split = ids.index(first)
    lane = frame.lanelets[:split]
    # Along the route's lanelets from the first one's start, as the search
    # sums a lane segment's end.
    at = math.fsum(frame.features.length(lanelet) for lanelet in lane)
    found = frame.features.stop_lines.ending_at(
        lane,
        at,
        light_clearance_m(frame.ego_length_m),
        into=frame.lanelets[split:],
        kinds=STOP_KINDS,
    )
    if not found:
        raise ValueError(
            f"anchor 'junction:{index}:stop': the route meets no stop line "
            f"going into junction {index}"
        )
    # Read at the junction's entry; it lies where its record says.
    _short, record = min(found.values(), key=lambda held: held[0])
    return frame.route_s_of(record.lanelet_id, record.s)


def _paths_from(
    features: MapFeatures, way: list[ConstLanelet], approach: str, turn: Optional[str]
) -> tuple[str, Optional[str], list[JunctionMember]]:
    """``(approach, turn, members)``: *approach* and *turn* (``None``: any
    way) with ``kerb`` / ``offside`` as the left and the right
    (:meth:`~.geometry.MapFeatures.by_traffic`), and the paths through the
    junction *way* drives through that enter it from that approach and
    turn so.

    Raises:
        ValueError: *approach* or *turn* is named by the traffic on a map
            that does not tell it.
    """
    approach = features.by_traffic(approach)
    turn = None if turn is None else features.by_traffic(turn)
    members = [
        m
        for m in features.junction_members(way)
        if m.approach == approach and (turn is None or m.turn == turn)
    ]
    return approach, turn, members


def _chosen_member(
    frame: RouteFrame,
    junction: int,
    approach: str,
    turn: Optional[str],
    path: Optional[int],
    private: str = "any",
) -> JunctionMember:
    """The path through junction *junction* a crossing pose with *approach*,
    *turn*, *path* and *private* picks (see :class:`RouteCrossingPose`).

    *approach* and *turn* may name the left and the right by the traffic
    (``kerb``, ``offside``; :meth:`~.geometry.MapFeatures.by_traffic`).

    Raises:
        ValueError: If the junction has no such path, or *approach* or
            *turn* is named by the traffic on a map that does not tell it.
    """
    way, _entry, _exit = frame.junction_way(junction)
    approach, turn, entering = _paths_from(frame.features, way, approach, turn)
    members = [
        m
        for m in entering
        if tristate_holds(private, frame.features.is_private(m.lanelet))
    ]
    if not members:
        turning = "" if turn is None else f" turning {turn}"
        if private != "any":
            turning += (
                " out of a private area" if private == "yes" else " from the road"
            )
        raise ValueError(
            f"junction {junction} of the route has no lanelet entering it "
            f"from the {approach}{turning}"
        )
    if path is not None:
        if turn is None:
            raise ValueError("a path through a junction is counted within a turn")
        ordered = paths_from_left(members)
        if path > len(ordered):
            raise ValueError(
                f"junction {junction} of the route has {len(ordered)} "
                f"path(s) from the {approach} turning {turn}; there "
                f"is no path {path}"
            )
        return ordered[path - 1]
    # Traffic that actually crosses the ego's way first, then by id.
    return min(members, key=lambda m: (not m.conflicts, int(m.lanelet.id)))


def _ego_lanelets(frame: RouteFrame, junction: int) -> list[int]:
    """The ids of the lanelets the route enters junction *junction* from
    and drives through it on."""
    way, entry, _exit = frame.junction_way(junction)
    ids = [int(ll.id) for ll in way]
    if entry is not None:
        entering: ConstLanelet = entry
        ids.append(int(entering.id))
    return ids


def forks_off_route(frame: RouteFrame, junction: int, lanelet_id: int) -> bool:
    """Whether the path through junction *junction* entered by lanelet
    *lanelet_id* comes along the route's own entry lanelet and forks off the
    route's way where the junction starts (#3179)."""
    return frame.features.forks_off(
        frame.map.laneletLayer[lanelet_id], _ego_lanelets(frame, junction)
    )


def crossing_path(
    frame: RouteFrame,
    junction: int,
    approach: str,
    turn: Optional[str],
    path: Optional[int],
    private: str = "any",
) -> tuple[int, list[tuple[float, float]], float]:
    """The path through junction *junction* a crossing pose with *approach*,
    *turn* and *path* picks: ``(its first junction lanelet's id, its
    centreline from the lanelet before the junction to the one after it --
    map frame --, how far along that centreline the junction entry is)``.
    The lanelet before the junction is left out when it is the ego's own
    entry: the path forks off the ego's there (:func:`forks_off_route`), and
    the lane they share is no crossing (#3179).

    Raises:
        ValueError: If the junction has no such path.
    """
    chosen = _chosen_member(frame, junction, approach, turn, path, private)
    lanelets, before = frame.features.path_lanelets(
        chosen.lanelet, _ego_lanelets(frame, junction)
    )
    # The joined lanelets before the junction are a prefix of the whole.
    entry = _polyline_length(_joined_centreline(lanelets[:before]))
    return int(chosen.lanelet.id), _joined_centreline(lanelets), entry


def _polyline_length(points: list[tuple[float, float]]) -> float:
    """How long (m) the polyline *points* is."""
    total = 0.0
    for k in range(1, len(points)):
        total += math.hypot(
            points[k][0] - points[k - 1][0], points[k][1] - points[k - 1][1]
        )
    return total


def junction_centre(frame: RouteFrame, junction: int) -> tuple[float, float]:
    """The centre of junction *junction* of the route, map frame: the
    area-weighted centroid of its lanelets -- the route's own way through it
    and every other path's junction lanelets (each lanelet's outline, its
    left bound out and its right bound back) -- the geometric centre of the
    area the junction's lanes cover.  For a crossroads symmetric about its
    roads' crossing, that crossing.

    Raises:
        ValueError: If the route has no such junction.
    """
    way, _entry, _exit = frame.junction_way(junction)
    features = frame.features
    seen: set[int] = set()
    lanelets: list[ConstLanelet] = []
    for own in way:
        seen.add(int(own.id))
        lanelets.append(own)
    for member in features.junction_members(way):
        through, before = features.path_lanelets(member.lanelet)
        for index, lanelet in enumerate(through):
            if index < before or not features.is_junction(lanelet):
                continue
            if int(lanelet.id) in seen:
                continue
            seen.add(int(lanelet.id))
            lanelets.append(lanelet)
    area = 0.0
    sx = 0.0
    sy = 0.0
    for lanelet in lanelets:
        outline = lanelet_outline(lanelet)
        a, cx, cy = _polygon_centroid(outline)
        area += a
        sx += a * cx
        sy += a * cy
    if area <= 1e-9:
        points = [p for lanelet in way for p in _centreline(lanelet)]
        return (
            sum(p[0] for p in points) / len(points),
            sum(p[1] for p in points) / len(points),
        )
    return sx / area, sy / area


def _polygon_centroid(
    outline: list[tuple[float, float]],
) -> tuple[float, float, float]:
    """``(area, x, y)`` of the polygon *outline* (closed implicitly): its
    unsigned area and centroid, by the shoelace formula."""
    twice = 0.0
    cx = 0.0
    cy = 0.0
    count = len(outline)
    for k in range(count):
        x0, y0 = outline[k]
        x1, y1 = outline[(k + 1) % count]
        cross = x0 * y1 - x1 * y0
        twice += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(twice) <= 1e-12:
        return 0.0, 0.0, 0.0
    return abs(twice) / 2.0, cx / (3.0 * twice), cy / (3.0 * twice)


def resolve_route_pose(
    pose: Union[
        RouteLanePose,
        RouteOppositePose,
        RouteCrossingPose,
        RouteCrosswalkPose,
        RouteRoadsidePose,
    ],
    frame: RouteFrame,
    ego_s: Optional[float] = None,
) -> Union[Lanelet2Pose, MapPose]:
    """Where *pose* is on *frame*'s map.

    *pose* is a :data:`RoutePose`, its union spelled out.

    A pose with a ``gap`` is placed once the gap is settled against the
    boxes of what it places (:func:`~..trajectory.gap.settle_gap`): here it
    is refused.

    Raises:
        ValueError: When the map lacks what the pose names, saying what, or
            for a pose whose ``gap`` is not settled.
    """
    if isinstance(pose, (RouteLanePose, RouteOppositePose, RouteRoadsidePose)):
        if pose.gap is not None:
            raise ValueError(
                "a route pose with a gap is placed against the boxes of the "
                "actors it is measured between, and none were given here"
            )
    if isinstance(pose, RouteLanePose):
        return _lane(pose, frame, ego_s)
    if isinstance(pose, RouteOppositePose):
        return _opposite(pose, frame, ego_s)
    if isinstance(pose, RouteCrossingPose):
        return _crossing(pose, frame)
    if isinstance(pose, RouteCrosswalkPose):
        return _crosswalk(pose, frame)
    if isinstance(pose, RouteRoadsidePose):
        return _roadside(pose, frame, ego_s)
    raise TypeError(f"not a route pose: {type(pose).__name__}")


def _yaw(yaw: Optional[float]) -> float:
    return 0.0 if yaw is None else float(yaw)


def _towards(frame: RouteFrame, side: str, lanelet_id: int, s: float) -> int:
    """``1`` where a pose's *side* (``left``, ``right``, ``kerb`` or
    ``opposite``) is the left of lanelet *lanelet_id* *s* metres along it,
    ``-1`` where it is the right: the sign of the pose's ``offset`` and
    ``d_lane``, which count to the left
    (:meth:`~.geometry.MapFeatures.placement_side`)."""
    if side not in SIDES:
        lanelet = frame.map.laneletLayer[lanelet_id]
        side = frame.features.placement_side(side, lanelet, s)
    return side_sign(side)


def _across(
    frame: RouteFrame,
    lanelet_id: int,
    along: float,
    pose: "RouteLanePose | RouteCrossingPose",
) -> Lanelet2Pose:
    """*pose* ``d_lane`` lanes across from ``(lanelet_id, along)`` and
    ``offset`` metres from that lane's centreline, both towards its
    ``side``.  An ``offset`` of ``kerb_pass`` is the middle of the room the
    ego leaves on the lane's side the route search's ``kerb_pass`` names
    (:func:`_kerb_pass_offset`)."""
    if pose.offset == KERB_PASS:
        offset, side = _kerb_pass_offset(frame, lanelet_id, along, pose.side)
        return Lanelet2Pose(
            lanelet_id=lanelet_id,
            s=along,
            t=_towards(frame, side, lanelet_id, along) * offset,
            heading=_yaw(pose.yaw),
        )
    sign = _towards(frame, pose.side, lanelet_id, along)
    if pose.d_lane:
        lanelet_id, along = _shift(frame, lanelet_id, along, sign * pose.d_lane)
    return Lanelet2Pose(
        lanelet_id=lanelet_id,
        s=along,
        t=sign * float(pose.offset),
        heading=_yaw(pose.yaw),
    )


def _kerb_pass_offset(
    frame: RouteFrame, lanelet_id: int, along: float, side: str
) -> tuple[float, str]:
    """``(offset, side)``: how far (m) from lanelet *lanelet_id*'s
    centreline, *along* metres along it, towards the route search's
    ``kerb_pass`` side (``kerb`` or ``opposite``) a road user passing the
    ego there rides: the middle of the room the ego and the clearance leave
    it (:meth:`~.model.KerbPassSpec.offset_m`, at the room :func:`kerb_room`
    measures there).  *side* is the pose's, which must be that side.

    Raises:
        ValueError: If the route search has no ``kerb_pass``, or it passes on
            the other side.
    """
    kerb_pass = frame.kerb_pass
    if kerb_pass is None:
        raise ValueError(
            "offset=kerb_pass rides in the room the route search's kerb_pass "
            "asks for, and this scenario's route search has none"
        )
    if side != kerb_pass.side:
        raise ValueError(
            f"offset=kerb_pass side={side}: the route search's kerb_pass passes "
            f"on the {kerb_pass.side} side"
        )
    lanelet = frame.map.laneletLayer[lanelet_id]
    room = kerb_room(frame.features, lanelet, along, kerb_pass.side)
    return kerb_pass.offset_m(room), kerb_pass.side


#: Lanelet subtypes beside a lane that a road user passing the ego on its
#: kerb side rides as well as the lane: a road shoulder and a bicycle lane.
#: On the opposite side it rides the same-direction lanes beside instead
#: (:func:`kerb_room`).
#: Neither is a road a vehicle route uses (:meth:`~.geometry.MapFeatures.is_road`);
#: Autoware plans on both (``ACCEPTABLE_LANE_SUBTYPES``), and a cyclist may
#: ride either (a road shoulder on the left in Japan, 道路交通法 17条の2).
KERB_PASS_SUBTYPES = frozenset({"road_shoulder", "bicycle_lane"})


def kerb_room(
    features: MapFeatures,
    lanelet: ConstLanelet,
    along: float,
    pass_side: str = KERB_SIDE,
) -> Optional[float]:
    """The room (m) a road user passing the ego may ride on *pass_side*
    (``kerb``, or ``opposite``) of *lanelet*'s centreline, *along* metres
    along it; ``None`` for a junction lanelet, which the junction's open
    area, not its bounds, holds.

    From the centreline point out to the lane's bound on that side (as
    :meth:`~.geometry.MapFeatures.placement_side` reads it), at its point
    nearest; then on along that line, across each lanelet just past the
    edge reached (at the level of the last one) that the road user may ride
    there, to where the line leaves it:

    * on the kerb side, a lanelet of :data:`KERB_PASS_SUBTYPES` running
      along the road within ``BESIDE_MAX_TURN_DEG`` either way (a road
      shoulder may be drawn either way);
    * on the opposite side, a road lanelet (not a junction's) running the
      ego's way within ``BESIDE_MAX_TURN_DEG``: a lane beside the ego's of
      its own direction, which one overtaking the ego on that side rides.
      A lane of oncoming traffic is not, nor a shoulder there: it would
      ride against the traffic, or keep to the wrong side of the road.

    A bound of a barrier's type (a road border, a kerb, a fence, a guard
    rail, a wall) ends it.

    Raises:
        ValueError: If nothing tells which side the kerb is on
            (:meth:`~.geometry.MapFeatures.placement_side`).
    """
    if features.is_junction(lanelet):
        return None
    points = _centreline(lanelet)
    x, y = _point_at(points, along)
    heading = _heading_at(points, along)
    kerb = pass_side == KERB_SIDE
    side = features.placement_side(pass_side, lanelet, along)
    facing = lanelet.leftBound if side == "left" else lanelet.rightBound
    kx, ky = features.nearest_on(facing, x, y)
    room = math.hypot(kx - x, ky - y)
    if room < 1e-9:
        return 0.0
    nx, ny = (kx - x) / room, (ky - y) / room
    seen = {int(lanelet.id)}
    level = _height_on(lanelet, along)
    for _hop in range(_MAX_KERB_HOPS):
        if _is_barrier(facing):
            break
        px, py = kx + nx * _KERB_PROBE_M, ky + ny * _KERB_PROBE_M
        found: Optional[tuple[ConstLanelet, float]] = None
        for _gap, near in _nearest_on_level(
            features.map.laneletLayer, px, py, level, 4, 0.0
        ):
            beside: ConstLanelet = near
            if int(beside.id) in seen:
                continue
            if kerb and _subtype(beside) not in KERB_PASS_SUBTYPES:
                continue
            if not kerb and (
                not features.is_road(beside) or features.is_junction(beside)
            ):
                continue
            beside_s, _t = _arc(beside, px, py)
            turn = _heading_at(_centreline(beside), beside_s) - heading
            if abs(math.sin(turn)) > math.sin(math.radians(BESIDE_MAX_TURN_DEG)):
                continue
            if not kerb and math.cos(turn) < 0.0:
                continue  # oncoming
            found = (beside, beside_s)
            break
        if found is None:
            break
        shoulder, shoulder_s = found
        seen.add(int(shoulder.id))
        level = _height_on(shoulder, shoulder_s)
        out = _exit_along(shoulder, kx, ky, nx, ny)
        kx, ky = kx + nx * out, ky + ny * out
        room += out
        # The bound the line left it by: the one nearer where it left.
        gaps = []
        for bound in (shoulder.leftBound, shoulder.rightBound):
            bx, by = features.nearest_on(bound, kx, ky)
            gaps.append((math.hypot(bx - kx, by - ky), bound))
        facing = min(gaps, key=lambda item: item[0])[1]
    return room


def _subtype(lanelet: ConstLanelet) -> Optional[str]:
    """*lanelet*'s ``subtype``, or ``None`` without one."""
    if "subtype" not in lanelet.attributes:
        return None
    return str(lanelet.attributes["subtype"])


def _past_end_one_way(frame: RouteFrame, s: float) -> tuple[int, float]:
    """``(lanelet_id, s)`` of a lane, opposite or roadside pose at route s *s*.

    Past the route's end the lane is followed only while one lanelet follows:
    at a junction's entry the straightest start can be a turn's, and a pose
    placed there would land off the ego's way (a stub of the turn, metres
    beside the road).  There the pose is refused, saying how far past the end
    it is, so that the route is made long enough to hold it.

    Raises:
        ValueError: If the map cannot give the place, or it is past the route's
            end beyond a lanelet that several follow.
    """
    try:
        return frame.locate(s, one_way_ahead=True)
    except ValueError as exc:
        if s <= frame.length:
            raise
        raise ValueError(
            f"route s={s:.2f} m is {s - frame.length:.2f} m past the route's end "
            f"(its length is {frame.length:.2f} m): {exc}. Make the route long "
            "enough to hold the pose (its last segment's length.min), or bound "
            "the pose's ds"
        ) from exc


def _lane(
    pose: RouteLanePose, frame: RouteFrame, ego_s: Optional[float]
) -> Lanelet2Pose:
    s = route_base_s(frame, pose.anchor, ego_s) + pose.ds
    lanelet_id, along = _past_end_one_way(frame, s)
    return _across(frame, lanelet_id, along, pose)


def _opposite(
    pose: RouteOppositePose, frame: RouteFrame, ego_s: Optional[float]
) -> Lanelet2Pose:
    s = route_base_s(frame, pose.anchor, ego_s) + pose.ds
    lanelet_id, along = _past_end_one_way(frame, s)
    lanelet = frame.map.laneletLayer[lanelet_id]
    x, y = _point_at(_centreline(lanelet), along)
    found = frame.features.opposite_abreast(lanelet, x, y)
    if found is None:
        raise ValueError(
            f"there is no opposite-direction lane abreast of route s={s:.1f} m "
            f"(lanelet {lanelet_id})"
        )
    opposite: tuple[ConstLanelet, str] = found
    current, _side = opposite
    for step in range(1, pose.lane):
        outward = _outward(frame, current, x, y)
        if outward is None:
            raise ValueError(
                f"the opposite road abreast of route s={s:.1f} m has {step} "
                f"lane(s); there is no lane {pose.lane}"
            )
        farther: ConstLanelet = outward
        current = farther
    on, _t = _arc(current, x, y)
    sign = _towards(frame, pose.side, int(current.id), on)
    return Lanelet2Pose(
        lanelet_id=int(current.id),
        s=on,
        t=sign * float(pose.offset),
        heading=_yaw(pose.yaw),
    )


def _outward(
    frame: RouteFrame, lanelet: ConstLanelet, x: float, y: float
) -> Optional[ConstLanelet]:
    """*lanelet*'s same-direction neighbour farther from ``(x, y)``, or ``None``.

    The neighbour's lanelet abreast of the point, as *lanelet* is: its
    routing-graph neighbour, else the lane found beside it by where it is
    (:meth:`~.geometry.MapFeatures.beside`).
    """
    best: Optional[tuple[float, ConstLanelet]] = None
    for side in ("left", "right"):
        neighbour = frame.features.beside(lanelet, side, x, y)
        if neighbour is None:
            continue
        beside = frame.features.abreast(neighbour, x, y)
        s, _t = _arc(beside, x, y)
        bx, by = _point_at(_centreline(beside), s)
        own_s, _ = _arc(lanelet, x, y)
        ox, oy = _point_at(_centreline(lanelet), own_s)
        if math.hypot(bx - x, by - y) > math.hypot(ox - x, oy - y):
            gap = math.hypot(bx - x, by - y)
            if best is None or gap < best[0]:
                best = (gap, beside)
    if best is None:
        return None
    return best[1]


def _shift(
    frame: RouteFrame, lanelet_id: int, s: float, d_lane: int
) -> tuple[int, float]:
    """``(lanelet_id, s)`` *d_lane* lanes to the left (negative: right) of a
    point, as :func:`~autoware_carla_scenario.trajectory.relative_lane.shift_lanes`
    steps but walking out as a route search counts lanes beside
    (``lanes_left``/``lanes_right``): each step takes the routing-graph
    neighbour, else the lane :meth:`~.geometry.MapFeatures.beside_by_position`
    finds beyond the current lane's lanelet abreast of the point, walks on
    along that lane to its lanelet abreast of the point (the neighbour's
    predecessor or successor where the lanes are cut into lanelets at
    different places, #3430:
    :func:`~autoware_carla_scenario.trajectory.relative_lane.walk_abreast`;
    :meth:`~.geometry.MapFeatures.abreast` for a lane found by position), and
    puts ``s`` where the point projects onto it. Where the graph relates
    every lane, this is ``shift_lanes``.

    Raises:
        ValueError: If a lane on the way has no lane beside it on that side.
    """
    features = frame.features
    lanelet: ConstLanelet = frame.map.laneletLayer[lanelet_id]
    side = "left" if d_lane > 0 else "right"
    along = s
    for step in range(abs(d_lane)):
        x, y = _point_at(_centreline(lanelet), along)
        found = features.neighbour(lanelet, side)
        if found is not None:
            # As shift_lanes() steps: on along the neighbour's lane only
            # where the point projects off its ends, not at a seam.
            neighbour: ConstLanelet = found
            found = walk_abreast(frame.graph, neighbour, x, y)[-1]
        else:
            # (x, y) is on *lanelet*'s centreline, so *lanelet* is the one of
            # its own lane abreast of it.
            found = features.beside_by_position(lanelet, side, x, y)
            if found is not None:
                by_position: ConstLanelet = found
                found = features.abreast(by_position, x, y)
        if found is None:
            signed = d_lane.__format__("+d")
            raise ValueError(
                f"d_lane={signed}: lanelet {lanelet.id} has no lane to its "
                f"{side} (after {step} of {abs(d_lane)} lane changes)"
            )
        beside: ConstLanelet = found
        along, _t = _arc(beside, x, y)
        lanelet = beside
    return int(lanelet.id), along


def _crossing(pose: RouteCrossingPose, frame: RouteFrame) -> Lanelet2Pose:
    lanelet_id, points, entry = crossing_path(
        frame, pose.junction, pose.approach, pose.turn, pose.path, pose.private
    )
    base = 0.0
    if pose.origin == "cross":
        found = frame.crossing_with(
            points,
            frame.junction_stretch(pose.junction),
            fork=forks_off_route(frame, pose.junction, lanelet_id),
        )
        if found is None:
            raise ValueError(
                f"the path from the {pose.approach} through junction "
                f"{pose.junction} does not cross the route's reference line"
            )
        crossing: tuple[float, float] = found
        base = crossing[1] - entry
    elif pose.origin == "centre":
        cx, cy = junction_centre(frame, pose.junction)
        base = _nearest_along(points, cx, cy) - entry
    lanelet_id, along = advance_along_lane(
        frame.map, frame.graph, lanelet_id, 0.0, base + float(pose.distance)
    )
    return _across(frame, lanelet_id, along, pose)


def _nearest_along(points: list[tuple[float, float]], x: float, y: float) -> float:
    """How far (m) along the polyline *points* its point nearest ``(x, y)`` is."""
    best_gap = math.inf
    best = 0.0
    travelled = 0.0
    for k in range(len(points) - 1):
        x0, y0 = points[k]
        x1, y1 = points[k + 1]
        span = math.hypot(x1 - x0, y1 - y0)
        f = 0.0
        if span > 1e-12:
            f = min(
                max(((x - x0) * (x1 - x0) + (y - y0) * (y1 - y0)) / span**2, 0.0), 1.0
            )
        gap = math.hypot(x0 + f * (x1 - x0) - x, y0 + f * (y1 - y0) - y)
        if gap < best_gap:
            best_gap = gap
            best = travelled + f * span
        travelled += span
    return best


def junction_traffic_lights(
    frame: RouteFrame, junction: int, approach: str, turn: Optional[str]
) -> list[int]:
    """The traffic lights (regulatory element ids) of the paths through
    junction *junction* of the route that enter it from *approach* and turn
    *turn* (``None``: any way) -- on their first junction lanelet and on the
    lanelet entering it; for ``same``, the ego's own way too when it turns
    so.  In order found, each once.

    Raises:
        ValueError: If the route has no such junction.
    """
    from .search import junction_turn  # noqa: PLC0415

    way, entry, _exit = frame.junction_way(junction)
    features = frame.features
    approach, turn, members = _paths_from(features, way, approach, turn)
    lanelets: list[ConstLanelet] = []
    if approach == "same" and (turn is None or junction_turn(features, way) == turn):
        for own in way:
            lanelets.append(own)
        if entry is not None:
            entering: ConstLanelet = entry
            lanelets.append(entering)
    for member in members:
        lanelets.append(member.lanelet)
        before = features.straightest_previous(member.lanelet)
        if before is not None:
            previous: ConstLanelet = before
            lanelets.append(previous)
    ids: list[int] = []
    for lanelet in lanelets:
        for element in lanelet.regulatoryElements:
            key = int(element.id)
            if MapFeatures.is_traffic_light(element) and key not in ids:
                ids.append(key)
    return ids


def _crosswalk(pose: RouteCrosswalkPose, frame: RouteFrame) -> MapPose:
    if pose.segment is not None:
        return _lane_crosswalk(pose, frame, pose.segment)
    way, entry, exit_ = frame.junction_way(pose.junction)
    crosswalks = [
        c
        for c in frame.features.junction_crosswalks(way, entry, exit_)
        if c.leg == pose.leg
    ]
    if not crosswalks:
        raise ValueError(
            f"junction {pose.junction} of the route has no crosswalk across its "
            f"{pose.leg} leg"
        )
    through = sum(frame.features.length(ll) for ll in way)
    # The one nearest the junction on that leg.
    boundary = 0.0 if pose.leg == "entry" else through
    crosswalk = min(crosswalks, key=lambda c: (abs(c.u - boundary), int(c.lanelet.id)))
    # A kerb or opposite side is read on the leg's road lanelet, at the
    # junction's end of it.
    leg = entry if pose.leg == "entry" else exit_
    on: ConstLanelet = leg if leg is not None else way[0]
    at = frame.features.length(on) if pose.leg == "entry" else 0.0
    return _on_crosswalk(pose, frame, crosswalk, on, at)


def _lane_crosswalk(pose: RouteCrosswalkPose, frame: RouteFrame, index: int) -> MapPose:
    """A pose on the first crosswalk across lane segment *index*
    (:meth:`~.frame.RouteFrame.lane_crosswalks`), its kerb or opposite side
    read on the route's lanelet where it crosses."""
    crosswalks = frame.lane_crosswalks(index)
    if not crosswalks:
        raise ValueError(
            f"no crosswalk crosses lane segment {index} of the route away from "
            "its junctions"
        )
    crosswalk = crosswalks[0]
    lanelet_id, along = frame.locate(crosswalk.u)
    on: ConstLanelet = frame.map.laneletLayer[lanelet_id]
    return _on_crosswalk(pose, frame, crosswalk, on, along)


def _on_crosswalk(
    pose: RouteCrosswalkPose,
    frame: RouteFrame,
    crosswalk: Crosswalk,
    on: ConstLanelet,
    at: float,
) -> MapPose:
    """*pose* on *crosswalk*, its kerb or opposite side read on lanelet *on*
    *at* metres along it."""
    line = _centreline(crosswalk.lanelet)
    px, py = crosswalk.point
    hx, hy = math.cos(crosswalk.heading), math.sin(crosswalk.heading)

    def left_of_path(point: tuple[float, float]) -> bool:
        return hx * (point[1] - py) - hy * (point[0] - px) > 0.0

    side = frame.features.placement_side(pose.side, on, at)
    first_left = left_of_path(line[0])
    if (side == "left") != first_left:
        line = list(reversed(line))
    total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(line, line[1:]))
    if pose.along >= 0.0:
        x, y = _point_at(line, min(pose.along, total))
        heading = _heading_at(line, min(pose.along, total))
        if pose.along > total:
            x += math.cos(heading) * (pose.along - total)
            y += math.sin(heading) * (pose.along - total)
    else:
        heading = _heading_at(line, 0.0)
        x = line[0][0] + math.cos(heading) * pose.along
        y = line[0][1] + math.sin(heading) * pose.along
    return MapPose(x, y, None if pose.yaw is None else heading + float(pose.yaw))


def _roadside(
    pose: RouteRoadsidePose, frame: RouteFrame, ego_s: Optional[float]
) -> MapPose:
    s = route_base_s(frame, pose.anchor, ego_s) + pose.ds
    lanelet_id, along = _past_end_one_way(frame, s)
    lanelet = frame.map.laneletLayer[lanelet_id]
    heading = _heading_at(_centreline(lanelet), along)
    kerb = _kerb(frame, lanelet, along, pose.side, s)
    kx, ky, nx, ny = kerb[2], kerb[3], kerb[4], kerb[5]
    distance = float(pose.kerb_distance)
    return MapPose(
        kx + nx * distance,
        ky + ny * distance,
        None if pose.yaw is None else heading + float(pose.yaw),
    )


def kerb_offset_m(
    frame: RouteFrame, start_s: float, end_s: float, side: str = KERB_SIDE
) -> Optional[float]:
    """The largest distance (m) from the route's centreline to the kerb on
    *side*, as a roadside pose finds the kerb (:func:`_kerb`), over route s
    *start_s* to *end_s*: at each point of the centreline of a lanelet of
    the route there (the map's own points, as :func:`~.frame.kerb_pass_fits`
    walks them), outside junctions.  ``None`` when the stretch holds no such
    point.

    A roadside pose ``kerb_distance`` from the kerb stands this far less
    that distance from the route's centreline, or nearer: what a sweep's
    relations read as ``scenario.route.kerb_offset_m``
    (:attr:`~.model.RouteSearchSpec.kerb_offset`).

    Raises:
        ValueError: As :func:`_kerb` does, at a point where the map shows no
            kerb on *side*.
    """
    features = frame.features
    widest: Optional[float] = None
    for index, lanelet in enumerate(frame.lanelets):
        if features.is_junction(lanelet):
            continue
        points = _centreline(lanelet)
        along = 0.0
        for i, (x, y) in enumerate(points):
            if i:
                along += math.hypot(x - points[i - 1][0], y - points[i - 1][1])
            s = frame._offsets[index] + along
            if s < start_s - 1e-9 or s > end_s + 1e-9:
                continue
            px, py, kx, ky, _nx, _ny = _kerb(frame, lanelet, along, side, s)
            offset = math.hypot(kx - px, ky - py)
            widest = offset if widest is None else max(widest, offset)
    return widest


def start_speed_limit_kmh(
    frame: RouteFrame,
    start_s: float,
    end_s: float,
    spawn_lanelet_id: Optional[int] = None,
) -> Optional[float]:
    """The lowest posted speed limit (km/h) on the stretch of road the ego
    starts on. This is what a sweep's relations read as
    ``scenario.route.speed_limit_kmh``
    (:attr:`~.model.RouteSearchSpec.speed_limit`).

    The stretch starts at route s *start_s* (the ego's spawn) and runs to
    *end_s* (the end of the route's first segment). It stops early at the
    first junction lanelet that starts past *start_s*. It takes every
    lanelet of the route that overlaps it: the one the ego spawns on, even
    if that is a junction lanelet. It also takes *spawn_lanelet_id*, the
    lanelet the ego actually spawns on when that is a lane beside the route.
    A spawn past *end_s* takes its own lanelet alone.

    Why this stretch: an ego that starts faster than the limit where it
    starts has to brake at once, as hard as it can, and fails a
    deceleration requirement whatever it does. A lower limit further on
    (a junction's turn, the street after it) it reaches with room to slow
    down, as any driver does, so it bounds nothing at the start.

    A lanelet's limit is read as the route search reads it for a segment's
    ``speed_limit`` (:meth:`~.geometry.MapFeatures.speed_limit_kmh`). A
    lanelet without one sets no bound, as it holds any ``speed_limit``
    range there. ``None`` when no lanelet on the stretch has one.
    """
    features = frame.features
    limits: list[Optional[float]] = []
    if spawn_lanelet_id is not None:
        limits.append(
            features.speed_limit_kmh(frame.map.laneletLayer[int(spawn_lanelet_id)])
        )
    offsets = frame._offsets
    for index, lanelet in enumerate(frame.lanelets):
        begin = offsets[index]
        last = index + 1 == len(frame.lanelets)
        finish = math.inf if last else offsets[index + 1]
        if finish <= start_s + 1e-9 and not last:
            # Behind the spawn (a spawn on a lanelet's end is on the next).
            continue
        if begin > start_s + 1e-9 and (
            begin >= end_s - 1e-9 or features.is_junction(lanelet)
        ):
            break
        limits.append(features.speed_limit_kmh(lanelet))
    posted = [limit for limit in limits if limit is not None]
    return min(posted) if posted else None


def _kerb(
    frame: RouteFrame, lanelet: ConstLanelet, along: float, pose_side: str, s: float
) -> tuple[float, float, float, float, float, float]:
    """``(x, y, kx, ky, nx, ny)``: the point *along* metres along *lanelet*'s
    centreline (route s *s*), the kerb on *pose_side* abreast of it, and the
    unit normal from the point out to the kerb.

    Raises:
        ValueError: If the map shows no road edge on that side there.
    """
    points = _centreline(lanelet)
    x, y = _point_at(points, along)
    heading = _heading_at(points, along)
    side = frame.features.placement_side(pose_side, lanelet, along)
    edge = frame.features.abreast(frame.features.outermost(lanelet, side, x, y), x, y)
    opposite = frame.features.opposite_abreast(lanelet, x, y)
    if opposite is not None and opposite[1] == side:
        # The opposite road is on this side: its outermost lane is the edge.
        edge = opposite[0]
        while True:
            outward = _outward(frame, edge, x, y)
            if outward is None:
                break
            edge = outward
    sign = side_sign(side)
    best = _outer_bound(frame, edge, x, y, heading, sign)
    if best is None:
        raise ValueError(
            f"no road edge found on the {side} abreast of route s={s:.1f} m"
        )
    gap, (kx, ky) = best
    nx, ny = (kx - x) / gap, (ky - y) / gap
    # Still on a road lanelet just past that bound -- one the walks did not
    # reach, or the edge lanelet itself where it is not abreast of the point
    # -- the kerb is where the line out of the route point leaves it, until
    # it is on none.  Only a lanelet running along the road there is stepped
    # past: one running across it (a crossing road at a junction's mouth)
    # would carry the kerb along that road, far from the route.  Nor is one
    # on another level (a deck over the kerb): only a lanelet at the height
    # of the last one stepped from -- the route's lanelet first -- is (#4322).
    seen: set[int] = set()
    level = _height_on(lanelet, along)
    for _hop in range(_MAX_KERB_HOPS):
        px, py = kx + nx * _KERB_PROBE_M, ky + ny * _KERB_PROBE_M
        on = _road_at(frame, px, py, level, seen)
        if on is None:
            break
        road: ConstLanelet = on
        seen.add(int(road.id))
        road_s, _t = _arc(road, px, py)
        level = _height_on(road, road_s)
        across = abs(math.sin(_heading_at(_centreline(road), road_s) - heading))
        if across > math.sin(math.radians(BESIDE_MAX_TURN_DEG)):
            break
        out = _exit_along(road, kx, ky, nx, ny)
        kx, ky = kx + nx * out, ky + ny * out
    return x, y, kx, ky, nx, ny


#: How far (m) past the kerb a roadside pose looks for a road lanelet it is
#: still on.
_KERB_PROBE_M = 0.05
#: The most road lanelets a roadside pose's kerb steps past so.
_MAX_KERB_HOPS = 12
#: How far (m) out from the kerb a road lanelet's outline is looked for.
_KERB_REACH_M = 50.0


def _outer_bound(
    frame: RouteFrame,
    lanelet: ConstLanelet,
    x: float,
    y: float,
    heading: float,
    sign: float,
) -> Optional[tuple[float, tuple[float, float]]]:
    """``(gap, point)`` of *lanelet*'s outer bound on the side *sign* picks
    (1 left, -1 right) of *heading* at ``(x, y)``: its point nearest
    ``(x, y)``, or ``None`` when neither bound is on that side.

    The outer bound is the one on that side of a lanelet running the route's
    way, the other of one running against it; where that one's nearest point
    is not on the side (a lanelet not abreast of the point), the bound
    farther from the point.
    """
    hx, hy = math.cos(heading), math.sin(heading)
    along, _t = _arc(lanelet, x, y)
    own = _heading_at(_centreline(lanelet), along)
    same = abs(normalize_angle_rad(own - heading)) < math.pi / 2.0
    outer = lanelet.leftBound if (sign > 0.0) == same else lanelet.rightBound
    ox, oy = frame.features.nearest_on(outer, x, y)
    if sign * (hx * (oy - y) - hy * (ox - x)) > 1e-6:
        return math.hypot(ox - x, oy - y), (ox, oy)
    best: Optional[tuple[float, tuple[float, float]]] = None
    for bound in (lanelet.leftBound, lanelet.rightBound):
        bx, by = frame.features.nearest_on(bound, x, y)
        if sign * (hx * (by - y) - hy * (bx - x)) <= 1e-6:
            continue
        gap = math.hypot(bx - x, by - y)
        if best is None or gap > best[0]:
            best = (gap, (bx, by))
    return best


def _road_at(
    frame: RouteFrame, x: float, y: float, z: float, seen: set[int]
) -> Optional[ConstLanelet]:
    """A road lanelet not in *seen* that ``(x, y)`` is on at height *z*
    (:func:`~.geometry._on_level`), or ``None``: of the four nearest on that
    level (:func:`~.geometry._nearest_on_level`), a deck over the point
    taking no place among them.
    """
    for _distance, near in _nearest_on_level(frame.map.laneletLayer, x, y, z, 4, 0.0):
        lanelet: ConstLanelet = near
        if int(lanelet.id) not in seen and frame.features.is_road(lanelet):
            return lanelet
    return None


def _exit_along(
    lanelet: ConstLanelet, x: float, y: float, nx: float, ny: float
) -> float:
    """How far (m) from ``(x, y)`` along ``(nx, ny)`` the line leaves
    *lanelet*: its farthest crossing of the lanelet's outline (its bounds and
    ends), at least :data:`_KERB_PROBE_M`."""
    outline = lanelet_outline(lanelet)
    outline.append(outline[0])
    far = (x + nx * _KERB_REACH_M, y + ny * _KERB_REACH_M)
    out = _KERB_PROBE_M
    for a, b in zip(outline, outline[1:]):
        crossing = _segment_intersection((x, y), far, a, b)
        if crossing is not None:
            fractions: tuple[float, float] = crossing
            out = max(out, fractions[0] * _KERB_REACH_M)
    return out
