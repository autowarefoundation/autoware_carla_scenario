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
    import lxml.etree
    from lanelet2.core import ConstLanelet
    from pyxodr.road_objects.lane import Lane
    from pyxodr.road_objects.lane_section import LaneSection
    from pyxodr.road_objects.network import RoadNetwork
    from pyxodr.road_objects.road import Road

    from ..autoware_bridge.base import BridgePose

# autoware_lanelet2_extension_python must be imported before lanelet2
from autoware_lanelet2_extension_python.projection import MGRSProjector as _  # noqa: F401
import lanelet2.core
import lanelet2.geometry

from ..kinematics.angle import normalize_angle_rad
from .map_manager import MapManager
from .poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
from .stacked import STACKED_HEIGHT_TOLERANCE_M, choose_lanelet

logger = logging.getLogger(__name__)

#: How much nearer than the best road so far (m) another one has to be to win.
#: Within it the two are the same distance away -- the seam between connected
#: roads -- and the tie is broken by which road the point starts.
_SEAM_TOLERANCE = 1e-3

#: How many lanelets nearest in plan view are weighed against the pose's
#: elevation, to tell stacked lanelets apart; where all of them are within
#: _STACKED_REACH_M of the nearest, every lanelet within that reach is read
#: (#2909).
_STACKED_CANDIDATES = 8

#: How much farther (m) in plan view than the nearest lanelet or road a
#: lanelet or road at the pose's level may be and still be read before one
#: off it (#2678).  Height decides first among stacked roads: a pose on a
#: deck, just past its lanelet's bound, lies inside the outline of the road
#: metres below -- nearer in plan -- yet is on the deck.  Bounded, so that a
#: pose whose elevation is off is never read on a road some way off that
#: happens to be at that height.
_STACKED_REACH_M = 2.0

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
    directly onto the specified road regardless of distance.

    A road too short for its reference line to be sampled at two points --
    pyxodr samples none for some of a junction's connecting roads, a few
    centimetres long -- is measured along the straight line its first
    ``<geometry>`` starts (:func:`_unsampled_road_start`).

    Args:
        pose: The CARLA world pose to project.
        road_id: The OpenDRIVE road ID to project onto.

    Returns:
        An :class:`OpenDrivePose` with ``road_id`` set to *road_id*.

    Raises:
        ValueError: If the pose's x, y or yaw is not finite (#2835,
            #2909), or the road has fewer than two reference-line samples
            and no ``<geometry>`` to place it by.
    """
    _require_finite_xy_yaw(pose, f"the CARLA pose projected onto road {road_id!r}")
    mm = MapManager.get_instance()
    road = mm.road_network.road_ids_to_object[road_id]
    ref_line: np.ndarray = road.reference_line

    od_heading = -math.radians(pose.yaw)
    if len(ref_line) < 2:
        # Too short for pyxodr to sample (#2545): measured along the line its
        # <geometry> starts, as _opendrive_to_carla places it.
        x0, y0, _z0, heading_ref = _unsampled_road_start(road, road_id)
        dx = pose.x - x0
        dy = -pose.y - y0
        along = dx * math.cos(heading_ref) + dy * math.sin(heading_ref)
        s = min(max(along, 0.0), _xml_length(road))
        t = math.cos(heading_ref) * dy - math.sin(heading_ref) * dx
    else:
        _idx, _dist, s, heading_ref, t = _project_onto_ref_line(
            ref_line,
            np.array([pose.x, -pose.y]),
            _road_arc_lengths(mm.road_network, road_id),
        )

    return OpenDrivePose(
        road_id=road_id,
        lane_id=_find_lane_at_t(road, s, t),
        s=s,
        t=t,
        heading=normalize_angle_rad(od_heading - heading_ref),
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
    road = MapManager.get_instance().road_network.road_ids_to_object[road_id]
    return road.road_xml.get("rule", "RHT")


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


def route_road_ids(lanelet_ids: list[int]) -> list[str]:
    """The OpenDRIVE roads a route of lanelets runs on, each once, in order.

    Each lanelet's road is read halfway along it: a lanelet begins where the
    one before it ends, and the point there reads as the road before.  A
    junction's lanelets are left out: its roads overlap, and a point on one
    reads as another -- a left turn's as the road straight on.  The roads
    before and after it say which way it is crossed.  A route of junction
    lanelets alone is read as it is.
    """
    # Imported here: the ODD's probes import the coordinate package.
    from ..odd.probes import lanelet_in_junction  # noqa: PLC0415

    layer = MapManager.get_instance().lanelet_map.laneletLayer
    plain = [i for i in lanelet_ids if not lanelet_in_junction(layer[i])] or lanelet_ids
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


def lanes_ahead_before_junction(lanelet_id: int, distance_m: float) -> list[int]:
    """*lanelet_id* and the lanelets ahead of it up to the first junction.

    :func:`lanelets_ahead` reaches through junctions and down every branch, and
    in a junction lanelets overlap: a vehicle crossing straight on in the lane
    beside is inside the ego lane's left or right turn.  So only the lanelets
    reached from *lanelet_id* through no junction lanelet are kept -- the lane
    the ego is on until the next intersection, where a lane change ends.  In
    the order :func:`lanelets_ahead` gives, *lanelet_id* first.

    A junction lanelet is one with a ``turn_direction`` tag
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
            if lanelet_in_junction(lanelet):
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


def _behind_beside(lanelet_id: int, s: float, beside: int) -> list[int]:
    """The lanelets of *beside*'s lane before it that lie beside *lanelet_id*
    at *s*, in driving order; empty where *beside* starts abreast of that
    point or before.

    Walked back through the routing graph -- not into or out of a junction --
    while that brings the lane's centreline nearer the point, as
    :func:`~autoware_carla_scenario.trajectory.relative_lane.shift_lanes`
    walks to the lanelet abreast of a point (#3430).
    """
    # Imported here, as in lanes_ahead_before_junction(): trajectory is
    # outside coordinate.
    from ..lanelet_junction import is_junction_lanelet  # noqa: PLC0415
    from ..trajectory.relative_lane import (  # noqa: PLC0415
        _MAX_ABREAST_HOPS,
        _centreline,
        _gap,
        _point_at,
    )

    mm = MapManager.get_instance()
    layer = mm.lanelet_map.laneletLayer
    graph = mm.routing_graph
    x, y = _point_at(_centreline(layer[lanelet_id]), s)
    current = layer[beside]
    best = _gap(current, x, y)
    junction = is_junction_lanelet(current)
    found: list[int] = []
    for _hop in range(_MAX_ABREAST_HOPS):
        nearer: Optional[ConstLanelet] = None
        for previous in sorted(graph.previous(current), key=lambda ll: int(ll.id)):
            if int(previous.id) in found or is_junction_lanelet(previous) != junction:
                continue
            gap = _gap(previous, x, y)
            if gap < best - 1e-6:
                best, nearer = gap, previous
        if nearer is None:
            break
        found.insert(0, int(nearer.id))
        current = nearer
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
    different places), the lanelets of its lane before it that lie beside the
    position follow (#3430): the first is still :func:`lane_beside`'s.  Empty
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
        for lanelet in _behind_beside(lanelet_id, s, found):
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
    """Convert an OpenDRIVE (s, t) pose to CARLA world coordinates.

    A road too short for its reference line to be sampled at two points
    (pyxodr samples none for some of a junction's connecting roads, a few
    centimetres long) is placed along the straight line its first
    ``<geometry>`` starts: ``s`` along its ``hdg`` from its ``x``/``y``,
    clamped to the road's length (:func:`_unsampled_road_start`).

    An ``s`` before 0 or past the road's length (its ``length``, or its
    sampled reference line's where that is longer) by more than
    :data:`_S_TOLERANCE_M` is clamped onto the nearer end, as it always was,
    with a WARNING naming the road, ``s`` and the length, once per road and
    ``s`` (to the millimetre) a run, as :func:`_lanelet2_to_carla` warns about
    a lanelet's (#2835).

    Raises:
        ValueError: If ``s``, ``t`` or ``heading`` is not finite (#2835), or
            the road has fewer than two reference-line samples and no
            ``<geometry>`` to place it by.
    """
    _require_finite_frenet(
        pose.s, pose.t, pose.heading, f"an OpenDrivePose on road {pose.road_id!r}"
    )
    mm = MapManager.get_instance()
    road = mm.road_network.road_ids_to_object[pose.road_id]
    ref_line: np.ndarray = road.reference_line  # shape (N, 2)

    if len(ref_line) < 2:
        x0, y0, z_ref, heading_ref = _unsampled_road_start(road, pose.road_id)
        length = _xml_length(road)
        if not -_S_TOLERANCE_M <= pose.s <= length + _S_TOLERANCE_M:
            _warn_clamped_road_s(pose.road_id, float(pose.s), length)
        along = min(max(pose.s, 0.0), length)
        x_ref = x0 + along * math.cos(heading_ref)
        y_ref = y0 + along * math.sin(heading_ref)
    else:
        z_coords: np.ndarray = road.z_coordinates  # shape (N,)
        arc_lengths = _road_arc_lengths(mm.road_network, pose.road_id)
        # The road's own length, which s runs to, or the samples' (what
        # np.interp holds the end values beyond, and the farthest s
        # to_opendrive reads), whichever is longer: the two differ by up to a
        # centimetre or two on the fixture map.
        length = max(_xml_length(road), float(arc_lengths[-1]))
        if not -_S_TOLERANCE_M <= pose.s <= length + _S_TOLERANCE_M:
            _warn_clamped_road_s(pose.road_id, float(pose.s), length)

        x_ref = float(np.interp(pose.s, arc_lengths, ref_line[:, 0]))
        y_ref = float(np.interp(pose.s, arc_lengths, ref_line[:, 1]))
        z_ref = float(np.interp(pose.s, arc_lengths, z_coords))

        heading_ref = _heading_at_s(ref_line, arc_lengths, pose.s)
    total_heading = heading_ref + pose.heading

    # OpenDRIVE defines t as the offset perpendicular to the REFERENCE LINE,
    # positive to its left, and that is how it was measured on the way in (see
    # _foot_on_polyline, which measures it from the foot's segment). The pose's
    # own heading says which way the thing at (s, t) faces; it does not move it. Laying t off
    # `total_heading` instead is the same thing only while the pose happens to
    # point along the reference line -- and this map is full of lanelets that do
    # not, because it is left-hand traffic converted from Lanelet2, where the
    # reference line commonly runs against the lane. For those, pose.heading is
    # about pi, the (-sin, cos) pair flips, and the point lands on the wrong side
    # of the line by twice t. Measured on lanelet 176640: t = -1.55 m came back
    # 3.09 m away, t = -1.71 m came back 3.43 m away -- 2|t| every time, which for
    # a goal pose is a whole lane.
    x = x_ref + pose.t * (-math.sin(heading_ref))
    y = y_ref + pose.t * math.cos(heading_ref)

    # XODR coords are already in CARLA's coordinate frame (same origin);
    # just flip y for CARLA's left-hand system (South=+y).
    carla_yaw_deg = -math.degrees(total_heading)
    return CarlaWorldPose(x=x, y=-y, z=z_ref, yaw=carla_yaw_deg)


def _unsampled_road_start(
    road: Road, road_id: str
) -> tuple[float, float, float, float]:
    """``(x, y, z, hdg)`` of *road* at ``s = 0``, from its XML, in the
    OpenDRIVE frame: for a road whose reference line pyxodr sampled at fewer
    than two points (#2545).

    ``x``, ``y`` and ``hdg`` are its first ``<geometry>``'s; ``z`` is the
    first height pyxodr sampled, else its first ``<elevation>`` record's
    ``a``, else 0.

    Raises:
        ValueError: If the road has no ``<planView>/<geometry>``.
    """
    plan_view = road.road_xml.find("planView")
    geometries = [] if plan_view is None else plan_view.findall("geometry")
    if not geometries:
        raise ValueError(
            f"OpenDRIVE road {road_id!r} has fewer than two reference-line "
            "samples and no <planView>/<geometry> to place it by"
        )
    first = geometries[0]
    x0 = float(first.attrib["x"])
    y0 = float(first.attrib["y"])
    heading = float(first.attrib["hdg"])
    zs: np.ndarray = road.z_coordinates
    if len(zs) > 0:
        return x0, y0, float(zs[0]), heading
    z0 = 0.0
    profile = road.road_xml.find("elevationProfile")
    if profile is not None:
        elevations = profile.findall("elevation")
        if elevations:
            z0 = float(elevations[0].attrib.get("a", "0.0"))
    return x0, y0, z0, heading


def _xml_length(road: Road) -> float:
    """The road's ``length`` attribute (m), 0 where it has none."""
    return float(road.road_xml.get("length", "0.0"))


# ---------------------------------------------------------------------------
# Inverse: CarlaWorldPose → OpenDrivePose
# ---------------------------------------------------------------------------


#: The reference lines of the road network last read: the network itself
#: (held, so that no other network can take its ``id`` while it is here), each
#: road with two or more vertices in the network's order as ``(road_id, road,
#: ref_line, arc_lengths)``, all their vertices stacked, where each road's
#: begin in that stack, and each road's arc lengths by its id. A road's arc
#: lengths never change, and the brute-force search measures every vertex of
#: the map on every call.
_REF_LINES: "Optional[tuple[RoadNetwork, list[tuple[str, Road, npt.NDArray[np.float64], npt.NDArray[np.float64]]], npt.NDArray[np.float64], list[int], dict[str, npt.NDArray[np.float64]]]]" = None


def _ref_lines(
    network: "RoadNetwork",
) -> "tuple[RoadNetwork, list[tuple[str, Road, npt.NDArray[np.float64], npt.NDArray[np.float64]]], npt.NDArray[np.float64], list[int], dict[str, npt.NDArray[np.float64]]]":
    """What :data:`_REF_LINES` keeps of *network*, read on first use."""
    global _REF_LINES

    kept = _REF_LINES
    if kept is not None and kept[0] is network:
        return kept
    roads: "list[tuple[str, Road, npt.NDArray[np.float64], npt.NDArray[np.float64]]]" = []
    starts: list[int] = []
    arcs: "dict[str, npt.NDArray[np.float64]]" = {}
    count = 0
    for road_id, road in network.road_ids_to_object.items():
        ref_line = road.reference_line
        if len(ref_line) < 2:
            continue
        arc = _compute_arc_lengths_2d(ref_line)
        roads.append((road_id, road, ref_line, arc))
        arcs[road_id] = arc
        starts.append(count)
        count += len(ref_line)
    stacked = np.concatenate([r[2] for r in roads]) if roads else np.zeros((0, 2))
    read = (network, roads, stacked, starts, arcs)
    _REF_LINES = read
    return read


def _road_arc_lengths(
    network: "RoadNetwork", road_id: str
) -> "npt.NDArray[np.float64]":
    """The arc lengths of road *road_id*'s reference line, kept with
    *network*'s reference lines (computed for one of fewer than two vertices,
    which they leave out)."""
    arcs = _ref_lines(network)[4]
    if road_id in arcs:
        return arcs[road_id]
    return _compute_arc_lengths_2d(network.road_ids_to_object[road_id].reference_line)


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
    present in the pyxodr ``RoadNetwork``.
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
    lane_id: int = wp.lane_id

    if road_id not in mm.road_network.road_ids_to_object:
        return None

    road = mm.road_network.road_ids_to_object[road_id]
    ref_line: np.ndarray = road.reference_line
    if len(ref_line) < 2:
        return None

    # CARLA world coords share the same origin as XODR; just flip y back.
    od_x = pose.x
    od_y = -pose.y
    od_heading = -math.radians(pose.yaw)

    arc_lengths = _road_arc_lengths(mm.road_network, road_id)
    _idx, _dist, s, heading_ref, t = _project_onto_ref_line(
        ref_line, np.array([od_x, od_y]), arc_lengths
    )
    heading_diff = normalize_angle_rad(od_heading - heading_ref)

    return OpenDrivePose(
        road_id=road_id,
        lane_id=lane_id,
        s=s,
        t=t,
        heading=heading_diff,
    )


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
    # CARLA world coords share the same origin as XODR; just flip y back.
    point = np.array([pose.x, -pose.y])

    # Every vertex of the map measured at once; each road then reads its own.
    _network, roads, stacked, starts, _arcs = _ref_lines(mm.road_network)
    all_dists = np.linalg.norm(stacked - point, axis=1)
    deltas, lengths = _segments(stacked)

    # (outside, dist, at_end, road_id, road, s, t, heading_ref) of the best so
    # far, and of every road measured, with how far (m) the pose's elevation
    # is from the road's at s.
    best: Optional[tuple[float, float, bool, str, Road, float, float, float]] = None
    measured: list[
        tuple[tuple[float, float, bool, str, Road, float, float, float], float]
    ] = []
    closest = math.inf
    best_dz = 0.0
    for (road_id, road, ref_line, arc_lengths), begin in zip(roads, starts):
        dists = all_dists[begin : begin + len(ref_line)]
        nearest_idx = int(np.argmin(dists))
        dist = float(dists[nearest_idx])
        overshoot = _overshoot_along(ref_line, nearest_idx, point)
        # The lane widths are the costly part, and overshooting the road's end
        # alone already puts a point further out than any road that could be
        # read, on the pose's level or off it.
        if overshoot > closest + _STACKED_REACH_M:
            continue
        # s and t at the foot of the perpendicular, not at the nearest vertex
        # (#2835); which road holds the point is still told by that vertex.
        end = begin + len(ref_line)
        _segment, _foot, s, heading_ref, t = _foot_on_segments(
            ref_line,
            arc_lengths,
            deltas[begin : end - 1],
            lengths[begin : end - 1],
            float(point[0]),
            float(point[1]),
        )
        # The lanes stack from the lane offset line, not the reference line.
        t_lane = t - _lane_offset_at_s(road, s)
        outside = math.hypot(
            overshoot,
            max(0.0, abs(t_lane) - _side_width(road, s, t_lane >= 0.0)),
        )
        candidate = (
            outside,
            dist,
            nearest_idx == len(ref_line) - 1,
            road_id,
            road,
            s,
            t,
            heading_ref,
        )
        # pyxodr samples one height per reference-line vertex.
        z_coords: np.ndarray = road.z_coordinates
        measured.append((candidate, abs(float(z_coords[nearest_idx]) - pose.z)))
        closest = min(closest, outside)
        if best is None or _beats(candidate, best):
            best = candidate
            best_dz = measured[-1][1]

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
        lane_id=_find_lane_at_t(road, s, t),
        s=s,
        t=t,
        heading=normalize_angle_rad(-math.radians(pose.yaw) - heading_ref),
    )


def _beats(
    candidate: tuple[float, float, bool, str, Road, float, float, float],
    best: tuple[float, float, bool, str, Road, float, float, float],
) -> bool:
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


def _project_onto_ref_line(
    ref_line: npt.NDArray[np.float64],
    point: npt.NDArray[np.float64],
    arc_lengths: npt.NDArray[np.float64],
) -> tuple[int, float, float, float, float]:
    """Project *point* onto *ref_line* at the foot of the perpendicular.

    The OpenDRIVE counterpart of :func:`_project_to_centerline`, and the same
    projection (:func:`_foot_on_polyline`): ``s`` is exact along the reference
    line, not snapped to its nearest vertex, and ``t`` is measured from the
    line of the segment the foot lies on -- past either end, the end
    segment's line extended -- which is how :func:`_opendrive_to_carla` lays
    it off.  Snapped to a vertex, a point read the outgoing segment's heading
    and came back up to 1 m off on a short road (#2835).

    Returns ``(segment, dist, s, heading_ref, t)``: the index of the vertex
    the foot's segment starts at, the distance to the foot, the arc length
    there, the segment's heading and the signed lateral offset from it.
    """
    return _foot_on_polyline(ref_line, arc_lengths, float(point[0]), float(point[1]))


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


def _by_distance(result: tuple[float, lanelet2.core.Lanelet]) -> float:
    """The sort key of a ``(distance, lanelet)`` result: its distance."""
    return result[0]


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

    query = lanelet2.core.BasicPoint2d(ll2_x, ll2_y)
    layer = mm.lanelet_map.laneletLayer
    results = lanelet2.geometry.findNearest(layer, query, _STACKED_CANDIDATES)
    if (
        len(results) == _STACKED_CANDIDATES
        and results[-1][0] <= results[0][0] + _STACKED_REACH_M
    ):
        # More lanelets than that may be as near -- a junction's, all at
        # distance 0 -- and which of them come back is arbitrary: the one the
        # pose's heading picks may not (#2909).  Read every one within reach.
        results = lanelet2.geometry.findWithin2d(
            layer, query, results[0][0] + _STACKED_REACH_M
        )
        results.sort(key=_by_distance)
    # Lanelets stacked over one another -- an overpass and the road beneath
    # it -- and lanelets overlapping on one level -- a junction's -- are all
    # as near in plan view: the pose's elevation picks the level, and its
    # heading the lanelet on it (stacked.choose_lanelet, #2221).
    nearest = results[0][0]
    ll2_z = pose.z + mm.z_offset
    # (distance, dz, lanelet, s, t, heading) of the lanelets nearest in plan
    # view, then of those a little farther (see below).
    measured: list[tuple[float, float, lanelet2.core.Lanelet, float, float, float]] = []
    in_nearest = 0
    lowest = math.inf
    for distance, candidate in results:
        in_plan = distance <= nearest + _SEAM_TOLERANCE
        # Height first (#2678): while none of the nearest is at the pose's
        # level, a lanelet a little farther in plan that is wins -- a pose on
        # a deck just past its lanelet's bound, over the road beneath it.  On
        # the nearest one's level, nothing farther is measured.
        if not in_plan and (
            lowest <= STACKED_HEIGHT_TOLERANCE_M
            or distance > nearest + _STACKED_REACH_M
        ):
            break
        dz, s, t, heading_cl = _project_with_height(candidate, ll2_x, ll2_y, ll2_z)
        measured.append((distance, dz, candidate, s, t, heading_cl))
        if in_plan:
            in_nearest += 1
            lowest = min(lowest, dz)
    pool = measured[:in_nearest]
    farther = measured[in_nearest:]
    if farther:
        farther_lowest = min(m[1] for m in farther)
        if farther_lowest + STACKED_HEIGHT_TOLERANCE_M < lowest:
            # The nearest are all off the pose's level: read the nearest of
            # those at it, and those as near as it.
            level = farther_lowest + STACKED_HEIGHT_TOLERANCE_M
            at_level = [m for m in farther if m[1] <= level]
            nearest_at_level = min(m[0] for m in at_level)
            pool = [m for m in at_level if m[0] <= nearest_at_level + _SEAM_TOLERANCE]
    lanelets: list[lanelet2.core.Lanelet] = []
    frenet: list[tuple[float, float, float]] = []
    ranks: list[tuple[float, float, int]] = []
    for _distance, dz, candidate, s, t, heading_cl in pool:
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


def _compute_arc_lengths_2d(
    points: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute cumulative arc lengths along a 2D polyline (shape N×2)."""
    deltas = np.diff(points, axis=0)
    seg_lengths = np.linalg.norm(deltas, axis=1)
    arc_lengths = np.zeros(len(points))
    arc_lengths[1:] = np.cumsum(seg_lengths)
    return arc_lengths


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


def _segment_heading(
    xs: npt.NDArray[np.float64],
    ys: npt.NDArray[np.float64],
    idx: int,
) -> float:
    """The direction (rad) of segment *idx* of the polyline ``(xs, ys)``,
    clamped to its segments.

    A segment of zero length -- a repeated point, which a centreline often
    ends on -- has no direction: the last one of non-zero length before it is
    read instead, else the first after it (#2545, as
    :func:`~autoware_carla_scenario.trajectory.relative_lane._heading_at` does
    since #2367), else 0 (a polyline of one distinct point).  Read off the
    repeated point itself, the heading was ``atan2(0, 0)``: East, whichever
    way the polyline ran.
    """
    count = len(xs) - 1
    if count < 1:
        return 0.0
    idx = max(0, min(idx, count - 1))
    for i in range(idx, -1, -1):
        dx = float(xs[i + 1] - xs[i])
        dy = float(ys[i + 1] - ys[i])
        if dx != 0.0 or dy != 0.0:
            return math.atan2(dy, dx)
    for i in range(idx + 1, count):
        dx = float(xs[i + 1] - xs[i])
        dy = float(ys[i + 1] - ys[i])
        if dx != 0.0 or dy != 0.0:
            return math.atan2(dy, dx)
    return 0.0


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


def _foot_on_polyline(
    xy: npt.NDArray[np.float64],
    arc_lengths: npt.NDArray[np.float64],
    x: float,
    y: float,
) -> tuple[int, float, float, float, float]:
    """Project (x, y) onto the plan-view polyline *xy* (N x 2), whose
    cumulative arc lengths are *arc_lengths* (:func:`_compute_arc_lengths_2d`).

    What :func:`_project_to_centerline` and :func:`_project_onto_ref_line`
    both measure with: the foot of the perpendicular on every segment at once,
    clamped to the segment, the nearest winning; a foot exactly on an interior
    vertex belongs to the segment that starts there.  Zero-length segments are
    skipped; a polyline of one distinct point reads ``s = 0``, heading 0 and
    ``t`` the offset north of it.

    Returns ``(segment, dist, s, heading, t)``: the index of the vertex the
    foot's segment starts at, the distance to the foot, the arc length there,
    the segment's direction (rad) and the signed offset from its line
    (positive = left).
    """
    deltas = np.diff(xy, axis=0)
    return _foot_on_segments(
        xy, arc_lengths, deltas, np.linalg.norm(deltas, axis=1), x, y
    )


def _foot_on_segments(
    xy: npt.NDArray[np.float64],
    arc_lengths: npt.NDArray[np.float64],
    deltas: npt.NDArray[np.float64],
    lengths: npt.NDArray[np.float64],
    x: float,
    y: float,
) -> tuple[int, float, float, float, float]:
    """:func:`_foot_on_polyline`, given the polyline's segment vectors
    (``np.diff(xy, axis=0)``) and their lengths: what the brute-force road
    search keeps for every road of the map (:func:`_segments`)."""
    point = np.array([x, y], dtype=np.float64)
    has_length = lengths > 0.0
    if not has_length.any():
        # One distinct point: no direction to measure along.
        gap = float(np.linalg.norm(point - xy[0]))
        return 0, gap, 0.0, 0.0, float(point[1] - xy[0, 1])

    offsets = point - xy[:-1]
    # Fraction of each segment at the foot of the perpendicular, clamped.
    # (Row-wise dot products written out.)
    dot = offsets[:, 0] * deltas[:, 0] + offsets[:, 1] * deltas[:, 1]
    u = np.clip(dot / np.where(has_length, lengths**2, 1.0), 0.0, 1.0)
    gap_x = offsets[:, 0] - u * deltas[:, 0]
    gap_y = offsets[:, 1] - u * deltas[:, 1]
    # A segment of zero length has no foot.
    dists = np.where(has_length, gap_x * gap_x + gap_y * gap_y, np.inf)
    idx = int(np.argmin(dists))
    if float(u[idx]) == 1.0:
        # The foot is the end vertex, which the next segment of any length
        # starts at: it is at least as near there, and a vertex belongs to
        # the segment it starts.
        following = idx + 1
        while following < len(lengths) and float(lengths[following]) == 0.0:
            following += 1
        if following < len(lengths):
            idx = following

    dx, dy = float(deltas[idx, 0]), float(deltas[idx, 1])
    length = float(lengths[idx])
    s = float(arc_lengths[idx] + u[idx] * length)
    # 2D cross product of the unit direction with the offset: positive = left.
    ox, oy = float(offsets[idx, 0]), float(offsets[idx, 1])
    t = (dx * oy - dy * ox) / length
    return idx, math.sqrt(float(dists[idx])), s, math.atan2(dy, dx), t


#: The segment vectors and lengths of every reference line in
#: :data:`_REF_LINES`'s stack of vertices (that stack, held, then both): the
#: brute-force road search projects onto the reference lines of every road
#: near enough on every call (#2835).  The segment from one road's last
#: vertex to the next road's first is in them too, outside every road's slice.
_SEGMENTS: Optional[
    tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]
] = None


def _segments(
    stacked: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """What :data:`_SEGMENTS` keeps of *stacked*, computed on first use."""
    global _SEGMENTS

    kept = _SEGMENTS
    if kept is not None and kept[0] is stacked:
        return kept[1], kept[2]
    deltas = np.diff(stacked, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    _SEGMENTS = (stacked, deltas, lengths)
    return deltas, lengths


def _lane_width_at_ds(lane: Lane, ds: float) -> float:
    """Return the width of *lane* at offset *ds* from the lane-section start.

    Lane widths in OpenDRIVE are cubic polynomials:
    ``width(ds) = a + b·ds + c·ds² + d·ds³``.
    Multiple ``<width>`` elements may define piece-wise polynomials; this
    function selects the active segment for the given *ds*.
    """
    width_elements = lane.lane_xml.findall("width")
    if not width_elements:
        return 0.0

    active = width_elements[0]
    for elem in width_elements:
        s_offset = float(elem.attrib.get("sOffset", "0.0"))
        if s_offset <= ds:
            active = elem
        else:
            break

    return _cubic(active, ds - float(active.attrib.get("sOffset", "0.0")))


def _cubic(elem: lxml.etree._Element, ds: float) -> float:
    """Evaluate an OpenDRIVE ``a + b·ds + c·ds² + d·ds³`` record at *ds*."""
    a = float(elem.attrib["a"])
    b = float(elem.attrib["b"])
    c = float(elem.attrib["c"])
    d = float(elem.attrib["d"])
    return a + b * ds + c * ds**2 + d * ds**3


def _lane_offset_at_s(road: Road, s: float) -> float:
    """The road's ``<laneOffset>`` at *s*: how far (m) its lanes sit left of
    the reference line.  Zero when the road declares none.
    """
    lanes_xml = road.road_xml.find("lanes")
    if lanes_xml is None:
        return 0.0
    # The last record starting at or before s, if any, found by counting.
    offsets = lanes_xml.findall("laneOffset")
    started = 0
    for elem in offsets:
        if float(elem.attrib.get("s", "0.0")) <= s:
            started += 1
        else:
            break
    if started == 0:
        return 0.0
    active = offsets[started - 1]
    return _cubic(active, s - float(active.attrib.get("s", "0.0")))


def _find_lane_section_at_s(road: Road, s: float) -> Optional[LaneSection]:
    """Return the active lane section covering arc length *s*.

    Returns ``None`` when the road has no lane sections.
    """
    lane_sections = road.lane_sections
    if not lane_sections:
        return None

    active_section = lane_sections[0]
    for section in lane_sections:
        s_start = float(section.lane_section_xml.attrib.get("s", "0.0"))
        if s_start <= s:
            active_section = section
        else:
            break
    return active_section


def _find_lane_at_t(road: Road, s: float, t: float) -> int:
    """Find the lane ID at lateral offset t for a given s on a road.

    Lanes are stacked outwards from the reference line, each as wide as its
    ``<width>`` polynomial says at *s*: positive t walks the left lanes
    (positive IDs), negative t the right ones (negative IDs).  The lane whose
    band holds ``|t|`` is the answer; a point beyond the outermost lane is
    given that lane.  With Lanelet2 and OpenDRIVE kept as separate frames this
    is what tells two neighbouring lanes of one road apart.

    *t* is measured from the reference line; the lanes stack from the lane
    offset line, ``<laneOffset>`` to its left.  A point on a side with no
    lanes -- just across the offset line of a one-sided road -- is given the
    innermost lane of the other side, the lane it is beside, rather than the
    centre lane 0, which no vehicle drives on.

    Returns 0 if no lane sections are found, or neither side has a lane.
    """
    t_lane = t - _lane_offset_at_s(road, s)
    edges = _lane_edges(road, s, t_lane >= 0.0)
    if not edges:
        # Nothing on this side: the lane across the offset line.
        other = _lane_edges(road, s, t_lane < 0.0)
        return other[0][0] if other else 0
    for lane_id, outer in edges:
        if abs(t_lane) < outer:
            return lane_id
    return edges[-1][0]


def _side_width(road: Road, s: float, is_left: bool) -> float:
    """Total width (m) of the lanes on one side of *road* at *s*."""
    edges = _lane_edges(road, s, is_left)
    return edges[-1][1] if edges else 0.0


def _lane_edges(road: Road, s: float, is_left: bool) -> list[tuple[int, float]]:
    """``(lane_id, outer |t|)`` of each lane on one side of *road* at *s*.

    Innermost first, as pyxodr orders a section's ``left_lanes`` and
    ``right_lanes``; empty when the road has no lane sections.
    """
    active_section = _find_lane_section_at_s(road, s)
    if active_section is None:
        return []
    ds = s - float(active_section.lane_section_xml.attrib.get("s", "0.0"))
    lanes = active_section.left_lanes if is_left else active_section.right_lanes
    edges: list[tuple[int, float]] = []
    outer = 0.0
    for lane in lanes:
        outer += _lane_width_at_ds(lane, ds)
        edges.append((lane.id, outer))
    return edges
