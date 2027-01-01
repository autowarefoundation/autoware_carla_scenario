"""6-direction mutual conversion between Lanelet2, OpenDRIVE, and CARLA world coordinates.

Lanelet2 and OpenDRIVE are treated as two independent coordinate systems that
share nothing but the world they describe: a pose moves between them through
CARLA world coordinates, so no lanelet-to-road correspondence -- and nothing
from the converter that produced the OpenDRIVE -- is needed.

Coordinate systems
------------------
Lanelet2 (MGRS absolute, right-hand):  x=East, y=North, z=Up
OpenDRIVE / CARLA (XODR-relative):     origin = geoReference (lat_0, lon_0)
CARLA world (left-hand):               x≈East, y≈South, z=Up  (y flipped from XODR)
Autoware ``map`` (right-hand):         the Lanelet2 frame -- Autoware's own
                                       map_loader reads the same file with the
                                       same projector (see :func:`to_map_frame`)

Key relationships
-----------------
  mgrs_xy  = xodr_xy + mgrs_offset
  carla_x  = xodr_x                     (same origin as XODR)
  carla_y  = −xodr_y                    (flip North→South)
  carla_z  = xodr_z

  carla_x  = ll2_x − mgrs_offset_x     (MGRS absolute → XODR relative)
  carla_y  = −(ll2_y − mgrs_offset_y)   (MGRS absolute → XODR relative, then flip)
  carla_yaw_deg = −degrees(heading_rad)  (right-hand → left-hand)
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional, Union, overload

import typesafe_carla.carla as carla
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from ..maps.road_network import OpenDriveNetwork, OpenDriveRoad

    from ..autoware_bridge.base import BridgePose

# autoware_lanelet2_extension_python must be imported before lanelet2
from autoware_lanelet2_extension_python.projection import MGRSProjector as _  # noqa: F401
import lanelet2.core
import lanelet2.geometry

from ..kinematics.angle import normalize_angle_rad
from ..lanelet_junction import TURN_DIRECTION_TAG
from .map_manager import MapManager
from .poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from ..utils.polyline import arc_lengths_2d as _compute_arc_lengths_2d
from ..utils.polyline import foot_on_polyline as _foot_on_polyline
from ..utils.polyline import segment_heading as _segment_heading
from .stacked import (
    STACKED_CANDIDATES,
    STACKED_HEIGHT_TOLERANCE_M,
    STACKED_REACH_M,
    choose_lanelet,
    lanelets_at,
)

logger = logging.getLogger(__name__)

#: How much nearer than the best road so far (m) another one has to be to win.
#: Within it the two are the same distance away -- the seam between connected
#: roads -- and the tie is broken by which road the point starts.
_SEAM_TOLERANCE = 1e-3

#: How many lanelets nearest in plan view are weighed against the pose's
#: elevation (:data:`.stacked.STACKED_CANDIDATES`, #2909).
_STACKED_CANDIDATES = STACKED_CANDIDATES

#: How much farther (m) in plan view than the nearest lanelet or road one at
#: the pose's level may be and still be read before one off it
#: (:data:`.stacked.STACKED_REACH_M`, #2678).
_STACKED_REACH_M = STACKED_REACH_M

#: How far (m) a :class:`Lanelet2Pose`'s ``s`` may be before its lanelet's
#: start or past its end and still be read as on it: float error only, such as
#: an ``s`` of exactly the lanelet's length summed another way.  Beyond it the
#: pose is clamped onto the nearer end with a warning (#2469).
_S_TOLERANCE_M: float = 1e-6

#: The ``(lanelet id, s in millimetres)`` of every off-lanelet ``s`` already
#: warned about (:func:`_lanelet2_to_carla`), so a pose converted on every
#: tick says so once rather than on every frame.  Cleared at the start of
#: each run (:func:`_clear_clamped_s_warnings`), and when it holds
#: :data:`_CLAMPED_S_WARNINGS_MAX` of them, so it never grows without bound.
_clamped_s_warned: set[tuple[int, int]] = set()

#: How many off-lanelet ``s`` :data:`_clamped_s_warned` remembers before it
#: forgets them all and warns afresh.
_CLAMPED_S_WARNINGS_MAX: int = 1024


#: The ``(road id, s in millimetres)`` of every off-road ``s`` already warned
#: about (:func:`_opendrive_to_carla`): the OpenDRIVE counterpart of
#: :data:`_clamped_s_warned`, kept and cleared the same way.
_clamped_road_s_warned: set[tuple[str, int]] = set()


def _clear_clamped_s_warnings() -> None:
    """Forget which off-lanelet and off-road ``s`` were warned about, for the
    runner at the start of a run: each run's log says so again."""
    _clamped_s_warned.clear()
    _clamped_road_s_warned.clear()


def _require_finite(what: str, name: str, value: float) -> None:
    """Raise ``ValueError`` unless *value*, *what*'s *name*, is finite.

    A NaN or infinite coordinate names no point on any map: converted, it came
    back as a NaN world pose, or as a real lanelet or road id for a point
    nowhere (#2835).
    """
    if not math.isfinite(value):
        raise ValueError(f"{name} is {value} in {what}: a coordinate has to be finite")


def _require_finite_xy_yaw(pose: CarlaWorldPose, what: str) -> None:
    """Raise ``ValueError`` unless *pose*'s x, y and yaw are finite.

    A NaN yaw came back as a NaN heading, which :func:`to_carla_world` then
    refuses: the same pose taken one way and not the other (#2909).
    """
    _require_finite(what, "x", pose.x)
    _require_finite(what, "y", pose.y)
    _require_finite(what, "yaw", pose.yaw)


def _require_finite_frenet(s: float, t: float, heading: float, what: str) -> None:
    """Raise ``ValueError`` unless *s*, *t* and *heading* are finite."""
    _require_finite(what, "s", s)
    _require_finite(what, "t", t)
    _require_finite(what, "heading", heading)


# ---------------------------------------------------------------------------
# Public API (overloaded)
# ---------------------------------------------------------------------------


def project_onto_road(pose: CarlaWorldPose, road_id: str) -> OpenDrivePose:
    """Project a CARLA world position onto a specific OpenDRIVE road.

    Unlike :func:`to_opendrive` which finds the nearest road, this projects
    directly onto the specified road regardless of distance
    (:meth:`~..maps.road_network.OpenDriveRoad.project`).

    Args:
        pose: The CARLA world pose to project.
        road_id: The OpenDRIVE road ID to project onto.

    Returns:
        An :class:`OpenDrivePose` with ``road_id`` set to *road_id*.

    Raises:
        ValueError: If the pose's x, y or yaw is not finite (#2835,
            #2909).
    """
    _require_finite_xy_yaw(pose, f"the CARLA pose projected onto road {road_id!r}")
    road = MapManager.get_instance().road_network.roads[road_id]
    s, t, heading_ref = road.project(pose.x, -pose.y)
    return OpenDrivePose(
        road_id=road_id,
        lane_id=road.lane_at(s, t),
        s=s,
        t=t,
        heading=normalize_angle_rad(-math.radians(pose.yaw) - heading_ref),
    )


def road_traffic_rule(road_id: str) -> str:
    """The traffic rule of an OpenDRIVE road: ``"RHT"`` or ``"LHT"``.

    The road's ``rule`` attribute, ``"RHT"`` (right-hand traffic) where the
    road does not set one, as the OpenDRIVE standard defaults it.  It says
    which side of the reference line drives along it: the right (negative
    lane ids) in right-hand traffic, the left (positive ids) in left-hand.

    Raises:
        KeyError: If the loaded road network has no road *road_id*.
        RuntimeError: If :class:`MapManager` is not initialized.
    """
    road = MapManager.get_instance().road_network.roads[road_id]
    return road.xml.get("rule", "RHT")


def project_onto_lanelet(pose: CarlaWorldPose, lanelet_id: int) -> Lanelet2Pose:
    """Project a CARLA world position onto a specific lanelet's centerline.

    The Lanelet2 counterpart of :func:`project_onto_road`: where
    :func:`to_lanelet2` finds the *nearest* lanelet, this measures against the
    one named, so a condition that addresses a lanelet reads ``s`` and ``t`` in
    that lanelet's own frame -- ``s`` from its start along its direction of
    travel, ``t`` positive to the left of it -- whichever way the OpenDRIVE road
    it lies on is drawn.  ``s`` is exact along the centerline (not snapped to a
    vertex) and clamped to the lanelet.  Both are measured as
    :func:`to_lanelet2` measures them (:func:`_project_to_centerline`), so a
    point reads the same ``s``, ``t`` and heading whichever of the two asks:
    ``t`` is the signed offset from the line of the nearest centerline
    segment -- past either end, the end segment's line extended -- not the
    distance to the nearest point of the centerline.  The two differ outside
    a convex vertex (a bend, or a skewed or tapered end), where the nearest
    point is the vertex itself; there ``t`` reads smaller than lanelet2's
    ``toArcCoordinates()`` distance, which this used before (#1974), and an
    :class:`~...conditions.composition.entity_lane_position.EntityLanePositionCondition`
    rule on ``t`` near a corner or an end of the lanelet can hold where it did
    not.

    Args:
        pose: The CARLA world pose to project.
        lanelet_id: The lanelet to project onto.

    Returns:
        A :class:`Lanelet2Pose` on *lanelet_id*.

    Raises:
        ValueError: If the pose's x, y or yaw is not finite (#2835, #2909).
    """
    _require_finite_xy_yaw(pose, f"the CARLA pose projected onto lanelet {lanelet_id}")
    mm = MapManager.get_instance()
    lanelet = mm.lanelet_map.laneletLayer[lanelet_id]
    x, y, heading = _carla_to_lanelet2_frame(pose)
    # Not lanelet2.geometry.toArcCoordinates: past either end of the line its
    # ``distance`` is the distance to the end point, which read a point beside
    # a skewed or tapered end metres farther out than to_lanelet2 does (#1974).
    points = [(p.x, p.y, p.z) for p in lanelet.centerline]
    s, t, heading_cl = _project_to_centerline(points, x, y)
    return Lanelet2Pose(
        lanelet_id=lanelet_id,
        s=s,
        t=t,
        heading=normalize_angle_rad(heading - heading_cl),
    )


def on_lanelet(
    pose: CarlaWorldPose, lanelet_id: int, *, by_height: bool = True
) -> bool:
    """Whether a CARLA world position lies within a lanelet's bounds.

    The membership test for an address given as a lanelet.  It is asked of the
    lanelet itself rather than answered by "the nearest lanelet is this one",
    which a point in a junction -- where lanelets overlap -- would answer for
    only one of them.

    The bounds are a lanelet's in plan view, and its height: where lanelets
    are stacked over one another -- an overpass and the road beneath it -- the
    point is on the one its elevation (``pose.z``) is at, as
    :func:`to_lanelet2` reads it.  A lanelet holds the point unless another
    lanelet that holds it in plan view, or is within :data:`_STACKED_REACH_M`
    of it, has a surface nearer the point's elevation by more than
    :data:`.stacked.STACKED_HEIGHT_TOLERANCE_M`, so lanelets overlapping on one
    level all hold it, a point on a deck just past its lanelet's bound is not
    on the road beneath (#2678), and a map whose elevation is off where
    nothing is stacked still reads as it does in plan view.

    Args:
        pose: The CARLA world position.
        lanelet_id: The lanelet asked about.
        by_height: ``False`` when the position's elevation is not known: the
            test is then the plan-view one alone, and a point under an
            overpass is on both roads.
    """
    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    lanelet = layer[lanelet_id]
    x, y, _heading = _carla_to_lanelet2_frame(pose)
    point = lanelet2.core.BasicPoint2d(x, y)
    if not lanelet2.geometry.inside(lanelet, point):
        return False
    if not by_height:
        return True
    z = pose.z + mm.z_offset
    # How far the point is from this lanelet's surface: worked out only once
    # another lanelet is near the point too.  A lanelet that does not hold the
    # point counts as well, if it is within _STACKED_REACH_M of it: a point on
    # a deck just past its lanelet's bound is not on the road beneath (#2678),
    # as to_lanelet2 reads it.
    own = -1.0
    for _distance, other in lanelet2.geometry.findWithin2d(
        layer, point, _STACKED_REACH_M
    ):
        if other.id == lanelet_id:
            continue
        if own < 0.0:
            own = _project_with_height(lanelet, x, y, z)[0]
            if own <= STACKED_HEIGHT_TOLERANCE_M:
                # No lanelet can be nearer the point's elevation by more.
                return True
        if _project_with_height(other, x, y, z)[0] + STACKED_HEIGHT_TOLERANCE_M < own:
            return False
    return True


def lanelet_length(lanelet_id: int) -> float:
    """The length of a lanelet's centerline, in metres.

    Raises:
        ValueError: A lanelet the loaded map does not have (lanelet2 would
            raise its own RuntimeError, #3186).
    """
    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    if not layer.exists(lanelet_id):
        raise ValueError(f"lanelet {lanelet_id} is not on the map")
    lanelet = layer[lanelet_id]
    return float(lanelet2.geometry.length(lanelet2.geometry.to2D(lanelet.centerline)))


#: How far (m) the next lanelet of a route of lanelets may start from where
#: the one before it ends (:func:`check_lanelet_follows`): enough for a walker
#: turning a corner from one crosswalk to the next (3.8 m on the fixture map),
#: not for the lane beside, which starts back where the previous one started
#: (#4363: 30 m back).
LANELET_JOIN_MAX_GAP_M = 8.0


def check_lanelet_follows(previous_id: int, lanelet_id: int) -> float:
    """Refuse lanelet *lanelet_id* as the next one after *previous_id* on a
    route of lanelets where the path would jump: unless it starts within
    :data:`LANELET_JOIN_MAX_GAP_M` of where that one ends (#4363).

    Returns the gap: how far (m) its centreline starts from where
    *previous_id*'s ends, in plan in the Lanelet2 frame, as
    :func:`lanelet_length` measures a centreline -- ``0`` for lanelets that
    follow.  A path along the route runs straight on across it, and is timed
    with it (``trajectory.authored._lanelet_path``, #4594).

    A path along their centrelines runs straight on from the previous one's
    end to the next one's start.  Lanelets that share the points where one
    ends and the other begins (:func:`lanelet2.geometry.follows`) join at
    once; otherwise the next one's centreline must start within the gap of
    the previous one's end.  It is geometry, not a routing graph: it does
    not depend on who goes along the path -- a walker's crosswalks, which no
    graph links, join round a corner -- and a step to the side, a short
    lanelet left out or a turn onto the lane the other way is a continuous
    path, not refused.  The lane beside that starts back where the previous
    one started is a jump, and refused.

    Raises:
        ValueError: A lanelet the loaded map does not have, or one that does
            not start within the gap of where *previous_id* ends (or whose
            distance from it is no finite number), naming the pair.
    """
    layer = MapManager.get_instance().lanelet_map.laneletLayer
    for checked in (previous_id, lanelet_id):
        if not layer.exists(checked):
            raise ValueError(f"lanelet {checked} is not on the map")
    previous = layer[previous_id]
    lanelet = layer[lanelet_id]
    if lanelet2.geometry.follows(previous, lanelet):
        return 0.0
    end = previous.centerline[len(previous.centerline) - 1]
    start = lanelet.centerline[0]
    gap = math.hypot(float(start.x) - float(end.x), float(start.y) - float(end.y))
    # Not "gap > max": a NaN gap compares false, and is refused too.
    if not gap <= LANELET_JOIN_MAX_GAP_M:
        raise ValueError(
            f"lanelet {lanelet_id} does not start where lanelet {previous_id} "
            f"ends ({gap:.1f} m away, more than {LANELET_JOIN_MAX_GAP_M:g} m)"
        )
    return gap


def route_road_ids(lanelet_ids: list[int]) -> list[str]:
    """The OpenDRIVE roads a route of lanelets runs on, each once, in order.

    Each lanelet's road is read halfway along it: a lanelet begins where the
    one before it ends, and the point there reads as the road before.  A
    junction's lanelets are left out: its roads overlap, and a point on one
    reads as another -- a left turn's as the road straight on.  The roads
    before and after it say which way it is crossed.  A route of junction
    lanelets alone is read as it is.

    Left out here is every lanelet tagged ``turn_direction``, the turn
    pockets and their flares before a junction too, though they are no
    junction lanelets (:func:`~..lanelet_junction.is_junction_lanelet`,
    #3083): the OpenDRIVE map was converted with the tag alone as the
    junction, so it draws them as the junction's overlapping connecting roads
    (a pocket's midpoint reads as one of them), and the road before them is
    the one they are driven from.
    """
    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    plain = [
        i for i in lanelet_ids if TURN_DIRECTION_TAG not in layer[i].attributes
    ] or lanelet_ids
    roads: list[str] = []
    for lanelet_id in plain:
        pose = Lanelet2Pose(lanelet_id=lanelet_id, s=lanelet_length(lanelet_id) / 2.0)
        road = str(to_opendrive(pose).road_id)
        logger.debug("Lanelet %d -> OpenDRIVE road '%s'", lanelet_id, road)
        if road not in roads:
            roads.append(road)
    return roads


def lanelets_ahead(lanelet_id: int, distance_m: float) -> list[int]:
    """A lanelet and the lanelets that continue ahead of it, within a distance.

    The lanes a vehicle on *lanelet_id* can follow without changing lanes:
    the lanelet itself, then the routing graph's following lanelets
    (``following(lanelet, withLaneChanges=False)``), transitively -- every
    branch of a fork or a junction, no lane beside them.  A successor is
    included when it begins less than *distance_m* from the start of
    *lanelet_id*, along centerlines by the shortest chain.

    The set an "ego stays on its lanes ahead" fail condition tests the ego's
    position against: not on any of them is a lane change, a turn off the
    road ahead, or leaving the road (see :class:`NotCondition`'s
    ``holds_when_pending``).

    Requires :class:`MapManager` to be initialised.

    Args:
        lanelet_id: The lanelet to start from.
        distance_m: How far ahead to follow it (m), from its start.

    Returns:
        The lanelet ids, *lanelet_id* first, then by distance.
    """
    mm = MapManager.get_instance()
    graph = mm.routing_graph
    layer = mm.lanelet_map.laneletLayer
    # The shortest distance from the start of lanelet_id to each lanelet's
    # start: Dijkstra, on a frontier small enough to scan for its nearest.
    begins: dict[int, float] = {lanelet_id: 0.0}
    done: list[int] = []
    frontier: list[int] = [lanelet_id]
    while frontier:
        index = 0
        for i in range(1, len(frontier)):
            if begins[frontier[i]] < begins[frontier[index]]:
                index = i
        current = frontier.pop(index)
        if current in done:
            continue
        done.append(current)
        lanelet = layer[current]
        ends_at = begins[current] + float(
            lanelet2.geometry.length(lanelet2.geometry.to2D(lanelet.centerline))
        )
        if ends_at >= distance_m:
            continue
        for successor in graph.following(lanelet, False):
            successor_id = int(successor.id)
            if successor_id not in begins or ends_at < begins[successor_id]:
                begins[successor_id] = ends_at
                frontier.append(successor_id)
    return done


def in_one_lane(source_id: int, target_id: int, distance_m: float) -> bool:
    """Whether a vehicle on one lanelet can reach the other without changing
    lanes, either way, within *distance_m* (m) of the end of the one it
    leaves from: :func:`lanelets_ahead` from each, so a target behind in the
    same lane is in it too, and one in the lane beside is not.  Counted from
    the lanelet's end, so a vehicle anywhere on a long lanelet reaches as far
    past it as one at its start does.

    The test scenario_simulator_v2 makes before it measures a distance along
    the lane (a relative lanelet pose, routed without lane changes): two
    entities no such chain joins have no distance between them there.

    Requires :class:`MapManager` to be initialised.
    """
    if source_id == target_id:
        return True
    return target_id in lanelets_ahead(
        source_id, distance_m + lanelet_length(source_id)
    ) or source_id in lanelets_ahead(target_id, distance_m + lanelet_length(target_id))


def lanes_ahead_before_junction(lanelet_id: int, distance_m: float) -> list[int]:
    """*lanelet_id* and the lanelets ahead of it up to the first junction.

    :func:`lanelets_ahead` reaches through junctions and down every branch, and
    in a junction lanelets overlap: a vehicle crossing straight on in the lane
    beside is inside the ego lane's left or right turn.  So only the lanelets
    reached from *lanelet_id* through no junction lanelet are kept -- the lane
    the ego is on until the next intersection, where a lane change ends.  In
    the order :func:`lanelets_ahead` gives, *lanelet_id* first.

    A junction lanelet is one with a ``turn_direction`` tag that is no
    approach lane, so a turn pocket before the junction, tagged beside an
    untagged lane, and the flare leading only into it, are kept
    (:func:`~autoware_carla_scenario.odd.probes.lanelet_in_junction`).
    Requires :class:`MapManager` to be initialised.
    """
    # Imported here, as in route_road_ids(): odd.probes is outside coordinate.
    from ..odd.probes import lanelet_in_junction  # noqa: PLC0415

    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    graph = mm.routing_graph
    ahead = lanelets_ahead(lanelet_id, distance_m)
    kept: list[int] = [lanelet_id]
    # Until nothing more is added: a lanelet may be listed before the
    # predecessor that reaches it without a junction.
    grew = True
    while grew:
        grew = False
        for candidate in ahead:
            if candidate in kept:
                continue
            lanelet = layer[candidate]
            if lanelet_in_junction(lanelet, graph):
                continue
            for previous in graph.previous(lanelet, False):
                if int(previous.id) in kept:
                    kept.append(candidate)
                    grew = True
                    break
    ordered: list[int] = []
    for candidate in ahead:
        if candidate in kept:
            ordered.append(candidate)
    return ordered


def lane_beside(lanelet_id: int, direction: str) -> Optional[int]:
    """The lanelet beside *lanelet_id* on *direction*'s side, or ``None``.

    The lane a vehicle may change into from it: the routing graph's ``left``
    / ``right``, as the sweep's ``has_adjacent`` and ``adjacent`` binding pick
    it.  Failing that, its ``adjacentLeft`` / ``adjacentRight``: a lane beside
    it in the same direction that a lane change into crosses a line it may not
    cross -- where a scenario asserting the change is refused must still
    notice the vehicle.

    Requires :class:`MapManager` to be initialised.

    Raises:
        ValueError: If *direction* is not ``"left"`` or ``"right"``.
    """
    if direction != "left" and direction != "right":
        raise ValueError(f"direction must be 'left' or 'right', got {direction!r}")
    mm = MapManager.get_instance()
    lanelet = mm.lanelet_map.laneletLayer[lanelet_id]
    graph = mm.routing_graph
    if direction == "left":
        beside = graph.left(lanelet)
        if beside is None:
            beside = graph.adjacentLeft(lanelet)
    else:
        beside = graph.right(lanelet)
        if beside is None:
            beside = graph.adjacentRight(lanelet)
    if beside is None:
        return None
    return int(beside.id)


def lanelets_beside(lanelet_id: int) -> list[int]:
    """The lanelets beside *lanelet_id*, either side, a lane change allowed
    across the line between or not (the routing graph's neighbours).

    Its ``left``, ``right``, ``adjacentLeft`` and ``adjacentRight``, in that
    order, those it has; empty where it has none.

    Requires :class:`MapManager` to be initialised.
    """
    mm = MapManager.get_instance()
    graph = mm.routing_graph
    lanelet = mm.lanelet_map.laneletLayer[lanelet_id]
    found: list[int] = []
    left = graph.left(lanelet)
    if left is not None:
        found.append(int(left.id))
    right = graph.right(lanelet)
    if right is not None:
        found.append(int(right.id))
    adjacent_left = graph.adjacentLeft(lanelet)
    if adjacent_left is not None:
        found.append(int(adjacent_left.id))
    adjacent_right = graph.adjacentRight(lanelet)
    if adjacent_right is not None:
        found.append(int(adjacent_right.id))
    return found


#: How far ahead (m) :func:`lane_change_target_lanelets` looks for the
#: lanelets that also count as the lane beside;
#: :func:`lanes_ahead_before_junction` stops at the next junction well before.
LANE_CHANGE_TARGET_AHEAD_M = 1000.0


def lane_change_target_lanelets(
    lanelet_id: int,
    direction: str,
    distance_m: float = LANE_CHANGE_TARGET_AHEAD_M,
    s: Optional[float] = None,
) -> list[int]:
    """The lanelets a lane change from *lanelet_id* to *direction*'s side ends on.

    The lanelet :func:`lane_beside` gives, and the lanelets ahead of it before
    the next junction (:func:`lanes_ahead_before_junction`), less any that
    *lanelet_id*'s own lane also reaches before its junction -- a lane beside
    that merges into it.  Given *s*, a position along *lanelet_id*, and where
    the lanelet beside starts after it (the two lanes are cut into lanelets at
    different places), the lanelets of its lane before it, back to the one
    beside the position
    (:func:`~autoware_carla_scenario.trajectory.relative_lane.walk_abreast`),
    follow, nearest first (#3430): the first is still :func:`lane_beside`'s.  Empty
    when there is no lane beside on that side: a lane change there has
    nowhere to end.

    Matched in the Lanelet2 frame, not as an OpenDRIVE road and a lane ID
    shifted by one: where a carriageway is built as one road per lane, the
    lane beside is on another road, and matched through the nearest road, part
    of a lanelet's centreline can read as the lane beside it (#1081, #1085).

    Requires :class:`MapManager` to be initialised.

    Raises:
        ValueError: If *direction* is not ``"left"`` or ``"right"``.
    """
    beside = lane_beside(lanelet_id, direction)
    targets: list[int] = []
    if beside is None:
        return targets
    found: int = beside
    own = lanes_ahead_before_junction(lanelet_id, distance_m)
    for lanelet in lanes_ahead_before_junction(found, distance_m):
        if lanelet not in own:
            targets.append(lanelet)
    if s is not None:
        # Imported here, as in lanes_ahead_before_junction(): trajectory is
        # outside coordinate.
        from ..trajectory.relative_lane import walk_abreast  # noqa: PLC0415

        mm = MapManager.get_instance()
        layer = mm.lanelet_map.laneletLayer
        centerline = lanelet2.geometry.to2D(layer[lanelet_id].centerline)
        # Clamped, as a Lanelet2Pose's s is: a negative distance would count
        # from the line's end.
        along = min(max(float(s), 0.0), float(lanelet2.geometry.length(centerline)))
        point = lanelet2.geometry.interpolatedPointAtDistance(centerline, along)
        walked = walk_abreast(
            mm.routing_graph, layer[found], float(point.x), float(point.y)
        )
        for walked_to in walked[1:]:
            lanelet = int(walked_to.id)
            if lanelet not in own and lanelet not in targets:
                targets.append(lanelet)
    return targets


def carla_xy_to_map(
    x: float, y: float, mgrs_offset: tuple[float, float]
) -> tuple[float, float]:
    """CARLA world point ``(x, y)`` in the Lanelet2 map's frame.

    Add the projector offset (*mgrs_offset*, :attr:`.MapManager.mgrs_offset`)
    and flip y: CARLA's frame is the OpenDRIVE origin's and left-handed, the
    map's MGRS and right-handed.  The inverse of :func:`map_xy_to_carla`.
    """
    offset_x, offset_y = mgrs_offset
    return x + offset_x, -y + offset_y


def map_xy_to_carla(
    x: float, y: float, mgrs_offset: tuple[float, float]
) -> tuple[float, float]:
    """Lanelet2 map point ``(x, y)`` in CARLA world coordinates.

    Subtract the projector offset (*mgrs_offset*,
    :attr:`.MapManager.mgrs_offset`) and flip y.  The inverse of
    :func:`carla_xy_to_map`.
    """
    offset_x, offset_y = mgrs_offset
    return x - offset_x, -(y - offset_y)


def _carla_to_lanelet2_frame(pose: CarlaWorldPose) -> tuple[float, float, float]:
    """A CARLA pose's ``(x, y, heading)`` in the Lanelet2 map's frame."""
    mm = MapManager.get_instance()
    x, y = carla_xy_to_map(pose.x, pose.y, mm.mgrs_offset)
    return x, y, -math.radians(pose.yaw)


def to_carla_location(
    pose: Union[Lanelet2Pose, OpenDrivePose, CarlaWorldPose, "carla.Location"],
) -> "carla.Location":
    """Convert any pose type to a ``carla.Location``.

    Accepts ``Lanelet2Pose``, ``OpenDrivePose``, ``CarlaWorldPose``, or a raw
    ``carla.Location``.  Lanelet2/OpenDRIVE poses are first converted to CARLA
    world coordinates via :func:`to_carla_world`.

    Args:
        pose: The source pose or location.

    Returns:
        A ``carla.Location`` instance.
    """
    if isinstance(pose, (Lanelet2Pose, OpenDrivePose)):
        world = to_carla_world(pose)
        return carla.Location(x=world.x, y=world.y, z=world.z)
    elif isinstance(pose, CarlaWorldPose):
        return carla.Location(x=pose.x, y=pose.y, z=pose.z)
    else:
        # Assume carla.Location
        return pose


@overload
def to_carla_world(pose: Lanelet2Pose) -> CarlaWorldPose: ...


@overload
def to_carla_world(pose: OpenDrivePose) -> CarlaWorldPose: ...


def to_carla_world(pose: Union[Lanelet2Pose, OpenDrivePose]) -> CarlaWorldPose:
    """Convert a Lanelet2Pose or OpenDrivePose to a CARLA world pose."""
    if isinstance(pose, Lanelet2Pose):
        return _lanelet2_to_carla(pose)
    if isinstance(pose, OpenDrivePose):
        return _opendrive_to_carla(pose)
    raise TypeError(f"Unsupported pose type: {type(pose)}")


def to_opendrive(
    pose: Union[Lanelet2Pose, OpenDrivePose, CarlaWorldPose],
) -> OpenDrivePose:
    """Convert any pose to an OpenDrivePose.

    OpenDRIVE is the frame the runtime works in, so this is the normalisation
    every caller that accepts an author's address runs first.  An
    :class:`OpenDrivePose` is returned unchanged: it is already in frame, and
    saying so here means a caller does not have to special-case it and, more
    to the point, does not need a loaded map to pass one through.

    A :class:`Lanelet2Pose` goes through CARLA world coordinates.
    """
    if isinstance(pose, OpenDrivePose):
        return pose
    if isinstance(pose, CarlaWorldPose):
        return _carla_to_opendrive(pose)
    if isinstance(pose, Lanelet2Pose):
        return _carla_to_opendrive(_lanelet2_to_carla(pose))
    raise TypeError(f"Unsupported pose type: {type(pose)}")


@overload
def to_lanelet2(pose: OpenDrivePose) -> Lanelet2Pose: ...


@overload
def to_lanelet2(pose: CarlaWorldPose) -> Lanelet2Pose: ...


def to_lanelet2(pose: Union[OpenDrivePose, CarlaWorldPose]) -> Lanelet2Pose:
    """Convert an OpenDrivePose or CarlaWorldPose to a Lanelet2Pose.

    An :class:`OpenDrivePose` goes through CARLA world coordinates.  The pose
    is read on the nearest lanelet: ``s`` is the arc length to the foot of the
    perpendicular on its centerline (not the nearest centerline vertex), and
    ``t`` and ``heading`` are measured against the segment that foot lies on.
    Where several lanelets are as near -- overlapping in a junction, meeting
    at a seam, or stacked over one another -- the pose's elevation picks the
    level and its heading the lanelet on it
    (:func:`.stacked.choose_lanelet`).  Height decides first: where none of
    the nearest is at the pose's level, a lanelet that is, up to
    :data:`_STACKED_REACH_M` farther in plan view, is read instead -- a pose
    on a deck just past its lanelet's bound is on the deck, not on the road
    beneath whose outline it is inside (#2678).
    """
    if isinstance(pose, CarlaWorldPose):
        return _carla_to_lanelet2(pose)
    if isinstance(pose, OpenDrivePose):
        return _carla_to_lanelet2(_opendrive_to_carla(pose))
    raise TypeError(f"Unsupported pose type: {type(pose)}")


def to_map_frame(
    pose: Union[Lanelet2Pose, OpenDrivePose, CarlaWorldPose],
) -> "BridgePose":
    """Convert any pose to a 6-DoF pose in Autoware's ``map`` frame.

    Autoware's ``map`` frame is the frame its own ``map_loader`` produces: the
    Lanelet2 file read with the projector named in ``map_projector_info.yaml``.
    That is exactly the frame this module calls "Lanelet2 absolute" -- so the
    conversion from CARLA world coordinates is the inverse of
    :func:`_lanelet2_to_carla`: undo the y-flip, add the projector offset back,
    and restore the absolute elevation.

    Orientation follows the CARLA (left-handed, degrees) to ROS (right-handed,
    radians) convention: ``roll`` keeps its sign, ``pitch`` and ``yaw`` flip.
    A pose that carries pitch/roll -- one snapped onto a ramp or a banked
    segment, say -- keeps them, so what Autoware initializes localization at is
    the pose the vehicle actually stands in.

    Args:
        pose: A Lanelet2, OpenDRIVE or CARLA world pose.  The first two are
            converted through :func:`to_carla_world` first, which leaves
            pitch/roll at zero.

    Returns:
        The map-frame :class:`~autoware_carla_scenario.autoware_bridge.base.BridgePose`
        to hand Autoware as an initial pose or a goal.
    """
    from ..autoware_bridge.base import BridgePose  # noqa: PLC0415

    if isinstance(pose, (Lanelet2Pose, OpenDrivePose)):
        carla_pose = to_carla_world(pose)
    else:
        carla_pose = pose

    mm = MapManager.get_instance()
    map_x, map_y = carla_xy_to_map(carla_pose.x, carla_pose.y, mm.mgrs_offset)
    return BridgePose.from_rpy(
        x=map_x,
        y=map_y,
        z=carla_pose.z + mm.z_offset,
        roll=math.radians(carla_pose.roll),
        pitch=-math.radians(carla_pose.pitch),
        yaw=-math.radians(carla_pose.yaw),
    )


# ---------------------------------------------------------------------------
# Forward: Lanelet2Pose → CarlaWorldPose
# ---------------------------------------------------------------------------


def _lanelet2_to_carla(pose: Lanelet2Pose) -> CarlaWorldPose:
    """Convert a Lanelet2 Frenet pose to CARLA world coordinates.

    An ``s`` before 0 or past the lanelet's length by more than
    :data:`_S_TOLERANCE_M` is clamped onto the nearer end, as it always was,
    but no longer without a word (#2469): a WARNING names the lanelet, ``s``
    and the length -- once per lanelet and ``s`` (to the millimetre) a run,
    so a pose converted on every tick does not flood the log.  A point
    further on belongs on the lanelet that follows.

    Raises:
        ValueError: If ``s`` is NaN, which names no point on any lanelet, or
            ``s``, ``t`` or ``heading`` is not finite (#2835).
    """
    mm = MapManager.get_instance()
    lanelet = mm.lanelet_map.laneletLayer[pose.lanelet_id]
    points = [(p.x, p.y, p.z) for p in lanelet.centerline]

    if math.isnan(pose.s):
        raise ValueError(
            f"s is NaN on lanelet {pose.lanelet_id}: a Lanelet2Pose's s runs "
            "from 0 to its lanelet's length"
        )
    _require_finite_frenet(
        pose.s, pose.t, pose.heading, f"a Lanelet2Pose on lanelet {pose.lanelet_id}"
    )
    length = _polyline_length_2d(points)
    if not -_S_TOLERANCE_M <= pose.s <= length + _S_TOLERANCE_M:
        _warn_clamped_s(int(pose.lanelet_id), float(pose.s), length)
    x_cl, y_cl, z_cl, heading_cl = _interpolate_at_s(points, pose.s)
    total_heading = heading_cl + pose.heading

    # Positive t is left of the CENTRELINE, not of the pose: see the note in
    # _opendrive_to_carla.
    x = x_cl + pose.t * (-math.sin(heading_cl))
    y = y_cl + pose.t * math.cos(heading_cl)

    # Lanelet2 centerline uses MGRS absolute coords; CARLA world uses
    # XODR-relative coords.  Subtract the MGRS offset for x/y, and the
    # vertical offset for z (Lanelet2 stores absolute elevation).
    carla_x, carla_y = map_xy_to_carla(x, y, mm.mgrs_offset)
    carla_yaw_deg = -math.degrees(total_heading)
    return CarlaWorldPose(
        x=carla_x,
        y=carla_y,
        z=z_cl - mm.z_offset,
        yaw=carla_yaw_deg,
    )


# ---------------------------------------------------------------------------
# Forward: OpenDrivePose → CarlaWorldPose
# ---------------------------------------------------------------------------


def _opendrive_to_carla(pose: OpenDrivePose) -> CarlaWorldPose:
    """Convert an OpenDRIVE (s, t) pose to CARLA world coordinates
    (:meth:`~..maps.road_network.OpenDriveRoad.position`).

    An ``s`` before 0 or past the road's length by more than
    :data:`_S_TOLERANCE_M` is clamped onto the nearer end, as it always was,
    with a WARNING naming the road, ``s`` and the length, once per road and
    ``s`` (to the millimetre) a run, as :func:`_lanelet2_to_carla` warns about
    a lanelet's (#2835).

    OpenDRIVE defines ``t`` as the offset perpendicular to the REFERENCE LINE,
    positive to its left, and that is how it is measured on the way in. The
    pose's own heading says which way the thing at (s, t) faces; it does not
    move it. Laying t off the pose's heading instead is the same thing only
    while the pose points along the reference line -- and a left-hand traffic
    map converted from Lanelet2 is full of lanelets that do not, where the
    reference line commonly runs against the lane: the point landed on the
    wrong side of the line by twice t (measured on lanelet 176640: 2|t| every
    time, which for a goal pose is a whole lane).

    Raises:
        ValueError: If ``s``, ``t`` or ``heading`` is not finite (#2835).
    """
    _require_finite_frenet(
        pose.s, pose.t, pose.heading, f"an OpenDrivePose on road {pose.road_id!r}"
    )
    road = MapManager.get_instance().road_network.roads[pose.road_id]
    length = road.length
    if not -_S_TOLERANCE_M <= pose.s <= length + _S_TOLERANCE_M:
        _warn_clamped_road_s(pose.road_id, float(pose.s), length)
    x, y, z, heading_ref = road.position(pose.s, pose.t)

    # XODR coords are already in CARLA's coordinate frame (same origin);
    # just flip y for CARLA's left-hand system (South=+y).
    carla_yaw_deg = -math.degrees(heading_ref + pose.heading)
    return CarlaWorldPose(x=x, y=-y, z=z, yaw=carla_yaw_deg)


# ---------------------------------------------------------------------------
# Inverse: CarlaWorldPose → OpenDrivePose
# ---------------------------------------------------------------------------


#: The reference lines of the road network last read, for the brute-force
#: search, which measures every vertex of the map on every call: the network
#: itself (held, so that no other network can take its ``id`` while it is
#: here), each road in the network's order as ``(road_id, road, begin)`` --
#: where its vertices begin in the stack -- and all their vertices stacked.
_REF_LINES: "Optional[tuple[OpenDriveNetwork, list[tuple[str, OpenDriveRoad, int]], npt.NDArray[np.float64]]]" = None


def _ref_lines(
    network: "OpenDriveNetwork",
) -> "tuple[OpenDriveNetwork, list[tuple[str, OpenDriveRoad, int]], npt.NDArray[np.float64]]":
    """What :data:`_REF_LINES` keeps of *network*, read on first use."""
    global _REF_LINES

    kept = _REF_LINES
    if kept is not None and kept[0] is network:
        return kept
    roads: "list[tuple[str, OpenDriveRoad, int]]" = []
    count = 0
    for road_id, road in network.roads.items():
        roads.append((road_id, road, count))
        count += len(road.reference_line.xy)
    stacked = (
        np.concatenate([road.reference_line.xy for _id, road, _begin in roads])
        if roads
        else np.zeros((0, 2))
    )
    read = (network, roads, stacked)
    _REF_LINES = read
    return read


def _carla_to_opendrive(pose: CarlaWorldPose) -> OpenDrivePose:
    """Convert a CARLA world pose to the nearest OpenDRIVE (s, t) pose.

    Uses ``carla.Map.get_waypoint()`` when available for accurate road/lane
    identification; falls back to brute-force reference-line search otherwise.

    Raises:
        ValueError: If the pose's x, y or yaw is not finite (#2835, #2909).
    """
    _require_finite_xy_yaw(pose, "the CARLA pose converted to OpenDRIVE")
    mm = MapManager.get_instance()
    carla_map = mm.carla_map

    if carla_map is not None:
        result = _carla_to_opendrive_via_waypoint(pose, carla_map, mm)
        if result is not None:
            return result
        logger.warning(
            "Waypoint lookup failed for (%.2f, %.2f); "
            "falling back to brute-force search",
            pose.x,
            pose.y,
        )

    return _carla_to_opendrive_bruteforce(pose, mm)


def _carla_to_opendrive_via_waypoint(
    pose: CarlaWorldPose,
    carla_map: carla.Map,
    mm: MapManager,
) -> Optional[OpenDrivePose]:
    """Use ``carla.Map.get_waypoint()`` for accurate road/lane identification.

    Returns ``None`` when the waypoint cannot be obtained or the road is not
    present in the loaded OpenDRIVE road network.
    """
    try:
        wp = carla_map.get_waypoint(
            carla.Location(x=pose.x, y=pose.y, z=pose.z),
        )
    except Exception:
        return None

    if wp is None:
        return None

    road_id = str(wp.road_id)
    road = mm.road_network.roads.get(road_id)
    if road is None:
        return None

    # CARLA world coords share the same origin as XODR; just flip y back.
    s, t, heading_ref = road.project(pose.x, -pose.y)
    return OpenDrivePose(
        road_id=road_id,
        lane_id=wp.lane_id,
        s=s,
        t=t,
        heading=normalize_angle_rad(-math.radians(pose.yaw) - heading_ref),
    )


#: A road measured against a point, as the brute-force search reads it:
#: ``(outside, dist, at_end, road_id, road, s, t, heading_ref)`` -- how far (m)
#: the point is outside the road's lanes, how far from its nearest
#: reference-line vertex, whether that vertex is the road's last, and the
#: point's ``s``, ``t`` and the reference line's heading there.
_RoadCandidate = tuple[float, float, bool, str, "OpenDriveRoad", float, float, float]


def _measure_roads(
    pose: CarlaWorldPose,
    mm: MapManager,
    only: "Optional[list[int]]" = None,
) -> "tuple[list[tuple[_RoadCandidate, float]], float]":
    """Measure every road that could hold *pose*, in the network's order.

    Returns each road measured with how far (m) the pose's elevation is from
    the road's at its nearest reference-line vertex, and how far the pose is
    outside the lanes of the road it is nearest to.  A road whose end the
    point overshoots by more than :data:`_STACKED_REACH_M` beyond the nearest
    so far is not measured: the lane widths are the costly part, and it could
    not be read on the pose's level or off it.  Given *only* -- positions in
    :func:`_ref_lines`' order -- no other road is measured at all.
    """
    # CARLA world coords share the same origin as XODR; just flip y back.
    point = np.array([pose.x, -pose.y])

    _network, roads, stacked = _ref_lines(mm.road_network)
    if only is None:
        # Every vertex of the map measured at once; each road then reads its
        # own.
        all_dists = np.linalg.norm(stacked - point, axis=1)
    else:
        roads = [roads[index] for index in only]
        all_dists = np.zeros(len(stacked))
        for _road_id, road, begin in roads:
            end = begin + len(road.reference_line.xy)
            all_dists[begin:end] = np.linalg.norm(stacked[begin:end] - point, axis=1)

    measured: "list[tuple[_RoadCandidate, float]]" = []
    closest = math.inf
    for road_id, road, begin in roads:
        line = road.reference_line
        dists = all_dists[begin : begin + len(line.xy)]
        nearest_idx = int(np.argmin(dists))
        dist = float(dists[nearest_idx])
        overshoot = _overshoot_along(line.xy, nearest_idx, point)
        # The lane widths are the costly part, and overshooting the road's end
        # alone already puts a point further out than any road that could be
        # read, on the pose's level or off it.
        if overshoot > closest + _STACKED_REACH_M:
            continue
        # s and t at the foot of the perpendicular, not at the nearest vertex
        # (#2835); which road holds the point is still told by that vertex.
        s, t, heading_ref = road.project(float(point[0]), float(point[1]))
        # The lanes stack from the lane offset line, not the reference line.
        t_lane = t - road.lane_offset_at(s)
        outside = math.hypot(
            overshoot,
            max(0.0, abs(t_lane) - road.side_width(s, t_lane >= 0.0)),
        )
        candidate: _RoadCandidate = (
            outside,
            dist,
            nearest_idx == len(line.xy) - 1,
            road_id,
            road,
            s,
            t,
            heading_ref,
        )
        # One height per reference-line vertex.
        measured.append((candidate, abs(float(line.z[nearest_idx]) - pose.z)))
        closest = min(closest, outside)
    return measured, closest


#: Where each road of the network could hold a point on its level or near
#: it: its reference line's bounding box grown by its widest side of lanes,
#: the lane offset, :data:`_STACKED_REACH_M` and a metre of slack, as
#: ``(min_x, min_y, max_x, max_y)`` rows in :func:`_ref_lines`' order -- and
#: the network itself (held, as :data:`_REF_LINES` is).
_HOLDING_BOXES: "Optional[tuple[OpenDriveNetwork, npt.NDArray[np.float64]]]" = None

#: The step (m) the lane widths are sampled at for :data:`_HOLDING_BOXES`.
#: A width is a cubic in ``s`` and changes by far less than the metre of
#: slack over a step.
_HOLDING_SAMPLE_M = 1.0


def _holding_boxes(network: "OpenDriveNetwork") -> "npt.NDArray[np.float64]":
    """What :data:`_HOLDING_BOXES` keeps of *network*, read on first use."""
    global _HOLDING_BOXES

    kept = _HOLDING_BOXES
    if kept is not None and kept[0] is network:
        return kept[1]
    _network, roads, _stacked = _ref_lines(network)
    boxes = np.full((len(roads), 4), np.nan)
    for index, (_road_id, road, _begin) in enumerate(roads):
        xy = road.reference_line.xy
        if len(xy) == 0:
            continue
        samples = [
            *np.arange(0.0, road.length, _HOLDING_SAMPLE_M),
            road.length,
            *(section.s for section in road.lane_sections),
        ]
        grow = (
            max(
                abs(road.lane_offset_at(s))
                + max(road.side_width(s, True), road.side_width(s, False))
                for s in samples
            )
            + _STACKED_REACH_M
            + 1.0
        )
        boxes[index] = (*(xy.min(axis=0) - grow), *(xy.max(axis=0) + grow))
    _HOLDING_BOXES = (network, boxes)
    return boxes


def roads_holding(pose: CarlaWorldPose) -> list[str]:
    """Return the ids of every road whose lanes hold *pose*, on its level.

    :func:`to_opendrive` picks one road; this lists all of them, in the
    network's order, for a caller that can tell them apart by something the
    point alone does not carry.  Outside a junction that is one road (two on
    the seam between connected roads); inside one, the connecting roads that
    overlap there -- which of them a vehicle is on is a route, not a geometric
    fact (#2908).

    A road holds the point when the point is within :data:`_SEAM_TOLERANCE`
    of its lanes.  Where roads are stacked, only those on the pose's level
    are listed, as :func:`to_opendrive` reads the level (#2678).  Empty when
    no road's lanes hold the point.

    Raises:
        RuntimeError: If no map is loaded.
        ValueError: If the pose's x, y or yaw is not finite.
    """
    _require_finite_xy_yaw(pose, "the CARLA pose placed on its roads")
    mm = MapManager.get_instance()
    # Only the roads near enough to hold the point, or to be on its level
    # within reach of one that does, are measured: every one that bears on
    # the answer, at a fraction of the cost of them all.
    boxes = _holding_boxes(mm.road_network)
    x, y = pose.x, -pose.y
    near = (
        (boxes[:, 0] <= x)
        & (x <= boxes[:, 2])
        & (boxes[:, 1] <= y)
        & (y <= boxes[:, 3])
    )
    measured, closest = _measure_roads(
        pose, mm, only=[int(index) for index in np.flatnonzero(near)]
    )
    reach = closest + _STACKED_REACH_M
    level = min(
        (dz + STACKED_HEIGHT_TOLERANCE_M for c, dz in measured if c[0] <= reach),
        default=math.inf,
    )
    return [
        candidate[3]
        for candidate, dz in measured
        if candidate[0] <= _SEAM_TOLERANCE and dz <= level
    ]


def _carla_to_opendrive_bruteforce(
    pose: CarlaWorldPose,
    mm: MapManager,
) -> OpenDrivePose:
    """Brute-force road search across all roads in the network.

    Used as a fallback when ``carla.Map`` is unavailable or waypoint lookup
    fails.  The road whose lanes hold the point wins over one whose reference
    line merely passes closer: a lane two lanes out from its own reference
    line is still nearer the end of the road before it than to that line.
    Among roads that hold it (or none that do), the one whose lanes it is
    nearest to wins, then the one whose reference line is nearest.

    Where roads are stacked -- an overpass and the road beneath it -- the
    pose's elevation decides first: of the roads within
    :data:`_STACKED_REACH_M` of the nearest's lanes in plan view, those whose
    elevation at the point is more than
    :data:`.stacked.STACKED_HEIGHT_TOLERANCE_M` farther from ``pose.z`` than
    the nearest one's are read only after those on its level (#2678).

    Raises:
        ValueError: If the pose's x, y or yaw is not finite: at a
            non-finite x or y every road was as far from it, and the first
            one read was returned (#2835); a non-finite yaw came back as a
            NaN heading (#2909).
    """
    _require_finite_xy_yaw(pose, "the CARLA pose converted to OpenDRIVE")
    measured, closest = _measure_roads(pose, mm)
    best: Optional[_RoadCandidate] = None
    best_dz = 0.0
    for candidate, dz in measured:
        if best is None or _beats(candidate, best):
            best = candidate
            best_dz = dz

    # Height first (#2678): of the roads about as near as the best in plan
    # view -- within _STACKED_REACH_M of the nearest's lanes -- those off the
    # pose's level, more than STACKED_HEIGHT_TOLERANCE_M farther from its
    # elevation than the road nearest it, read after those on it.  On a map
    # without stacked roads the best is on the level, and is read as before.
    if best is not None:
        reach = closest + _STACKED_REACH_M
        level = math.inf
        for candidate, dz in measured:
            if candidate[0] <= reach:
                level = min(level, dz + STACKED_HEIGHT_TOLERANCE_M)
        if best_dz > level:
            best = None
            for candidate, dz in measured:
                if candidate[0] <= reach and dz <= level:
                    if best is None or _beats(candidate, best):
                        best = candidate

    if best is None:
        return OpenDrivePose(road_id="", lane_id=0, s=0.0, t=0.0, heading=0.0)
    _outside, _dist, _at_end, road_id, road, s, t, heading_ref = best
    return OpenDrivePose(
        road_id=road_id,
        lane_id=road.lane_at(s, t),
        s=s,
        t=t,
        heading=normalize_angle_rad(-math.radians(pose.yaw) - heading_ref),
    )


def _beats(candidate: _RoadCandidate, best: _RoadCandidate) -> bool:
    """Whether road *candidate* holds the point better than road *best*.

    Both are ``(outside, dist, at_end, ...)``.  A point on the seam between two
    connected roads is as near to the end of one as to the start of the next.
    A road covers [0, length), so the seam belongs to the road that starts
    there -- otherwise which one won would depend on the order the roads were
    read in.
    """
    outside, dist, at_end = candidate[:3]
    best_outside, best_dist, best_at_end = best[:3]
    if abs(outside - best_outside) > _SEAM_TOLERANCE:
        return outside < best_outside
    if abs(dist - best_dist) > _SEAM_TOLERANCE:
        return dist < best_dist
    return best_at_end and not at_end


def _overshoot_along(
    ref_line: npt.NDArray[np.float64],
    nearest_idx: int,
    point: npt.NDArray[np.float64],
) -> float:
    """How far (m) *point* lies past the start or end of *ref_line*.

    Zero unless the nearest vertex is an endpoint and the point projects
    beyond it, along the first or last segment.
    """
    if nearest_idx == 0:
        direction = ref_line[1] - ref_line[0]
        offset = point - ref_line[0]
        sign = -1.0
    elif nearest_idx == len(ref_line) - 1:
        direction = ref_line[-1] - ref_line[-2]
        offset = point - ref_line[-1]
        sign = 1.0
    else:
        return 0.0
    length = float(np.linalg.norm(direction))
    if length == 0.0:
        return 0.0
    return max(0.0, sign * float(np.dot(offset, direction)) / length)


# ---------------------------------------------------------------------------
# Inverse: CarlaWorldPose → Lanelet2Pose
# ---------------------------------------------------------------------------


def _carla_to_lanelet2(pose: CarlaWorldPose) -> Lanelet2Pose:
    """Convert a CARLA world pose to the nearest Lanelet2 Frenet pose.

    Raises:
        ValueError: If the pose's x, y or yaw is not finite: at a
            non-finite x or y it was read on a real lanelet, at a NaN ``s``
            and ``t`` (#2835); a non-finite yaw came back as a NaN heading
            (#2909).
    """
    _require_finite_xy_yaw(pose, "the CARLA pose converted to Lanelet2")
    mm = MapManager.get_instance()

    # CARLA world uses XODR-relative coords; Lanelet2 uses MGRS absolute.
    # Add the MGRS offset for x/y, and the vertical offset for z.
    ll2_x, ll2_y = carla_xy_to_map(pose.x, pose.y, mm.mgrs_offset)
    ll2_heading = -math.radians(pose.yaw)

    # Lanelets stacked over one another -- an overpass and the road beneath
    # it -- and lanelets overlapping on one level -- a junction's -- are all
    # as near in plan view: the pose's elevation picks the level, and its
    # heading the lanelet on it (stacked.choose_lanelet, #2221).  Which are
    # weighed is stacked.lanelets_at's rule (#2678, #2909), shared with
    # reference_lane_pose (#4124).
    ll2_z = pose.z + mm.z_offset

    def measure(
        candidate: lanelet2.core.Lanelet,
    ) -> tuple[float, tuple[float, float, float]]:
        dz, s, t, heading_cl = _project_with_height(candidate, ll2_x, ll2_y, ll2_z)
        return dz, (s, t, heading_cl)

    pool = lanelets_at(mm.lanelet_map.laneletLayer, ll2_x, ll2_y, measure)
    lanelets: list[lanelet2.core.Lanelet] = []
    frenet: list[tuple[float, float, float]] = []
    ranks: list[tuple[float, float, int]] = []
    for dz, candidate, (s, t, heading_cl) in pool:
        lanelets.append(candidate)
        frenet.append((s, t, heading_cl))
        ranks.append(
            (dz, abs(normalize_angle_rad(ll2_heading - heading_cl)), int(candidate.id))
        )
    chosen = choose_lanelet(ranks)
    lanelet = lanelets[chosen]
    s, t, heading_cl = frenet[chosen]
    heading_diff = normalize_angle_rad(ll2_heading - heading_cl)

    return Lanelet2Pose(lanelet_id=lanelet.id, s=s, t=t, heading=heading_diff)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _project_with_height(
    lanelet: lanelet2.core.Lanelet, x: float, y: float, z: float
) -> tuple[float, float, float, float]:
    """``(dz, s, t, heading)``: the Lanelet2-frame point ``(x, y, z)`` projected
    onto *lanelet*'s centerline in plan view (:func:`_project_to_centerline`),
    and how far ``z`` is from the centerline's elevation there."""
    points = [(p.x, p.y, p.z) for p in lanelet.centerline]
    s, t, heading_cl = _project_to_centerline(points, x, y)
    dz = abs(_interpolate_at_s(points, s)[2] - z)
    return dz, s, t, heading_cl


def _warn_clamped_s(lanelet_id: int, s: float, length: float) -> None:
    """Warn that *s* is off lanelet *lanelet_id*, *length* m long, and is
    clamped onto its nearer end -- unless already said this run."""
    # Millimetres, and held to what an int takes: s = 1e300 is still one key.
    key = (lanelet_id, int(round(min(max(s, -1e15), 1e15) * 1000.0)))
    if key in _clamped_s_warned:
        return
    if len(_clamped_s_warned) >= _CLAMPED_S_WARNINGS_MAX:
        _clamped_s_warned.clear()
    _clamped_s_warned.add(key)
    end = "start (s=0)" if s < 0.0 else f"end (s={length:.3f})"
    logger.warning(
        "s=%.3f m is not on lanelet %d, which is %.3f m long: clamped onto "
        "its %s. A Lanelet2Pose's s runs from 0 to its lanelet's length; a "
        "point further on belongs on the lanelet that follows.",
        s,
        lanelet_id,
        length,
        end,
    )


def _warn_clamped_road_s(road_id: str, s: float, length: float) -> None:
    """Warn that *s* is off OpenDRIVE road *road_id*, *length* m long, and is
    clamped onto its nearer end -- unless already said this run (#2835)."""
    key = (road_id, int(round(min(max(s, -1e15), 1e15) * 1000.0)))
    if key in _clamped_road_s_warned:
        return
    if len(_clamped_road_s_warned) >= _CLAMPED_S_WARNINGS_MAX:
        _clamped_road_s_warned.clear()
    _clamped_road_s_warned.add(key)
    end = "start (s=0)" if s < 0.0 else f"end (s={length:.3f})"
    logger.warning(
        "s=%.3f m is not on OpenDRIVE road %s, which is %.3f m long: clamped "
        "onto its %s. An OpenDrivePose's s runs from 0 to its road's length; "
        "a point further on belongs on the road that follows.",
        s,
        road_id,
        length,
        end,
    )


def _polyline_length_2d(points: list[tuple[float, float, float]]) -> float:
    """The plan-view length of a 3D polyline: the arc length
    :func:`_interpolate_at_s` measures ``s`` along."""
    length = 0.0
    for i in range(1, len(points)):
        length += math.hypot(
            points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]
        )
    return length


def _interpolate_at_s(
    points: list[tuple[float, float, float]], s: float
) -> tuple[float, float, float, float]:
    """Interpolate position and heading at arc length s along a 3D polyline.

    The heading is that of the segment *s* lies on, a vertex belonging to the
    segment that starts there; at the end, that of the last segment of
    non-zero length (:func:`_segment_heading`).

    Returns
    -------
    (x, y, z, heading)  where heading is the tangent direction in radians.
    """
    # Kept apart from the other centreline interpolations (#2545): see
    # ``coordinate.stacked.height_at``.
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])
    zs = np.array([p[2] for p in points])

    arc = _compute_arc_lengths_2d(np.column_stack([xs, ys]))
    s_clamped = float(np.clip(s, arc[0], arc[-1]))

    x = float(np.interp(s_clamped, arc, xs))
    y = float(np.interp(s_clamped, arc, ys))
    z = float(np.interp(s_clamped, arc, zs))

    idx = int(np.searchsorted(arc, s_clamped, side="right")) - 1
    return x, y, z, _segment_heading(xs, ys, idx)


def _heading_at_s(
    ref_line: npt.NDArray[np.float64],
    arc_lengths: npt.NDArray[np.float64],
    s: float,
) -> float:
    """Return the tangent heading (radians) at arc length s along a 2D polyline.

    The segment *s* lies on, as :func:`_interpolate_at_s` reads it
    (:func:`_segment_heading`).
    """
    s_clamped = float(np.clip(s, arc_lengths[0], arc_lengths[-1]))
    idx = int(np.searchsorted(arc_lengths, s_clamped, side="right")) - 1
    return _segment_heading(ref_line[:, 0], ref_line[:, 1], idx)


def _project_to_centerline(
    points: list[tuple[float, float, float]], x: float, y: float
) -> tuple[float, float, float]:
    """Project (x, y) onto a 3D polyline centerline, in plan view.

    The point is projected onto every segment at once (the foot of the
    perpendicular, clamped to the segment) and the nearest foot wins, so ``s``
    is exact along the centerline rather than snapped to a vertex.

    A foot that falls exactly on an interior vertex belongs to the segment
    that *starts* there -- the same segment :func:`_interpolate_at_s` and
    :func:`_heading_at_s` read at that arc length -- so a point projecting onto
    a vertex reads the same ``s``, ``t`` and heading as it did when this took
    the nearest vertex.  Zero-length segments (repeated points) are skipped;
    a centerline of one distinct point reads ``s = 0`` and heading 0.

    Returns
    -------
    (s, t, heading)
        s       – arc length to the foot of the perpendicular, in
                  [0, centerline length]
        t       – signed lateral offset from that segment's line
                  (positive=left); past either end, from the end segment's
                  line extended
        heading – direction of that segment (radians)
    """
    xy = np.array([(p[0], p[1]) for p in points], dtype=np.float64)
    _segment, _dist, s, heading, t = _foot_on_polyline(
        xy, _compute_arc_lengths_2d(xy), x, y
    )
    return s, t, heading
