"""The route the running scenario is about.

A logical scenario's poses and its ``route_progress`` conditions are measured
along one route -- the match its route search found on the map the run is on.
The scenario names it here once (:func:`set_scenario_route`) and every action
and condition built from the document reads it back, the way signal controllers
are registered for the conditions that watch them.

The route is cleared with :func:`clear_scenario_route`, which a scenario calls
first so a route left behind by the previous run in the same process is never
read as this one's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Union

from .model import RouteMatch
from ..traffic_side import TrafficSide

if TYPE_CHECKING:
    from lanelet2.core import LaneletMap

    from ..coordinate.poses import CarlaWorldPose, Lanelet2Pose, OpenDrivePose
    from ..trajectory.model import (
        MapPose,
        RelativeLanePose,
        RouteCrossingPose,
        RouteCrosswalkPose,
        RouteLanePose,
        RouteOppositePose,
        RouteRoadsidePose,
    )

    from lanelet2.routing import RoutingGraph

    from .frame import RouteFrame
    from .geometry import MapFeatures
    from .model import KerbPassSpec

__all__ = [
    "clear_scenario_route",
    "is_ego_stop",
    "lane_place",
    "scenario_anchor_s",
    "scenario_route",
    "scenario_route_frame",
    "set_ego_stops",
    "set_scenario_route",
    "map_features",
    "map_traffic_side",
]

_ROUTE: Optional[RouteMatch] = None
_FRAME: Optional["RouteFrame"] = None
#: The route search's road user passing the ego on its kerb side
#: (``route.kerb_pass``), which every frame of the route is laid with.
_KERB_PASS: Optional["KerbPassSpec"] = None
#: The route search's ``ego_length_m``, which every frame of the route is
#: laid with (:attr:`~.frame.RouteFrame.ego_length_m`).
_EGO_LENGTH: Optional[float] = None
#: Where the ego stops on its way (``route.ego_stops``), as lane poses.
_EGO_STOPS: tuple["Lanelet2Pose", ...] = ()

#: How near (m, along the lanelet) a goal is to an ego stop to be it.
_SAME_STOP_M = 0.5


def set_scenario_route(
    match: RouteMatch,
    lanelet_map: Optional[LaneletMap] = None,
    routing_graph: Optional[RoutingGraph] = None,
    *,
    frame: Optional["RouteFrame"] = None,
    kerb_pass: Optional["KerbPassSpec"] = None,
    ego_length_m: Optional[float] = None,
) -> None:
    """Make *match* the scenario's route.

    *lanelet_map* and *routing_graph* lay it on a given map; left out, it is
    laid on the loaded one (:class:`~autoware_carla_scenario.coordinate.MapManager`)
    when first asked for.  *frame*, *match* already laid on a map (a
    :class:`~.frame.RouteFrame` of it), is taken as the route's frame instead
    of building it again (#2266).  *kerb_pass*, the route search's
    ``kerb_pass``, is the route's frame's: what a pose's
    ``offset=kerb_pass`` reads.  *ego_length_m*, the route search's
    ``ego_length_m``, is too: the clearance its ``junction:K:stop`` is read
    with, as the search reads it
    (:func:`~.positions.junction_stop_s`).

    Raises:
        ValueError: If *frame* is of another match than *match*.
    """
    global _ROUTE, _FRAME, _KERB_PASS, _EGO_LENGTH
    if frame is not None and frame.match is not match:
        raise ValueError("set_scenario_route: the frame is of another route match")
    _ROUTE = match
    _FRAME = None
    _KERB_PASS = kerb_pass
    _EGO_LENGTH = ego_length_m
    if frame is not None:
        frame.kerb_pass = kerb_pass
        frame.ego_length_m = ego_length_m
        _FRAME = frame
    elif lanelet_map is not None:
        from .frame import RouteFrame  # noqa: PLC0415

        if routing_graph is None:
            from ..coordinate.map_manager import create_routing_graph  # noqa: PLC0415

            routing_graph = create_routing_graph(lanelet_map)
        _FRAME = RouteFrame(
            match,
            lanelet_map,
            routing_graph,
            kerb_pass=kerb_pass,
            ego_length_m=ego_length_m,
        )


def clear_scenario_route() -> None:
    """Forget the scenario's route, and the routes its entities were
    assigned (:mod:`~..coordinate.assigned_route`)."""
    global _ROUTE, _FRAME, _EGO_STOPS, _KERB_PASS, _EGO_LENGTH
    from ..coordinate.assigned_route import clear_assigned_routes  # noqa: PLC0415

    clear_assigned_routes()
    _ROUTE = None
    _FRAME = None
    _EGO_STOPS = ()
    _KERB_PASS = None
    _EGO_LENGTH = None


def set_ego_stops(stops: "Sequence[Lanelet2Pose]") -> None:
    """Name the places the ego stops on its way (``route.ego_stops``): a goal
    it is routed to there is a place to stop, not one to drive on from
    (:func:`is_ego_stop`).  Cleared with the route."""
    global _EGO_STOPS
    _EGO_STOPS = tuple(stops)


def is_ego_stop(goal: "Lanelet2Pose") -> bool:
    """Whether *goal* is one of the places the ego stops on its way: a driver
    shown the road ahead (``carla_driver``) is shown it ending there."""
    return any(
        int(stop.lanelet_id) == int(goal.lanelet_id)
        and abs(float(stop.s) - float(goal.s)) <= _SAME_STOP_M
        for stop in _EGO_STOPS
    )


def scenario_route() -> Optional[RouteMatch]:
    """The scenario's route, or ``None``."""
    return _ROUTE


def scenario_route_frame() -> "RouteFrame":
    """The scenario's route laid on its map.

    Raises:
        ValueError: If the scenario has no route.
    """
    global _FRAME
    if _ROUTE is None:
        raise ValueError(
            "this scenario has no route: a route pose or a route_progress "
            "condition needs the document's route search (or "
            "set_scenario_route) to have chosen one"
        )
    if _FRAME is None:
        from ..coordinate.map_manager import MapManager  # noqa: PLC0415
        from .frame import RouteFrame  # noqa: PLC0415

        manager = MapManager.get_instance()
        features = manager.features
        _FRAME = RouteFrame(
            _ROUTE,
            features.map,
            features.graph,
            features=features,
            kerb_pass=_KERB_PASS,
            ego_length_m=_EGO_LENGTH,
        )
    return _FRAME


def scenario_anchor_s(anchor: Optional[str]) -> float:
    """Route s of *anchor* on the scenario's route: the match's own anchors
    from its segments, those placed on the map (``cross:...``,
    ``junction:K:centre``) on its frame
    (:func:`~.positions.route_anchor_s`).

    Raises:
        ValueError: With no route, or an anchor it cannot give.
    """
    from .model import anchor_needs_map  # noqa: PLC0415

    route = _ROUTE
    if route is None:
        raise ValueError("the scenario has no route to place an anchor on")
    match: RouteMatch = route
    if not anchor_needs_map(anchor):
        return match.anchor_s(anchor)
    from .positions import route_anchor_s  # noqa: PLC0415

    return route_anchor_s(scenario_route_frame(), anchor)


def lane_place(
    position: Union[
        CarlaWorldPose,
        Lanelet2Pose,
        OpenDrivePose,
        MapPose,
        RelativeLanePose,
        RouteLanePose,
        RouteOppositePose,
        RouteCrossingPose,
        RouteCrosswalkPose,
        RouteRoadsidePose,
    ],
) -> Optional[Lanelet2Pose]:
    """The lane place *position* is on: a Lanelet2 pose as it is, a route pose
    on a lane (lane, opposite, crossing; one counted from an anchor) as the
    scenario's route places it; ``None`` for any other position, or with no
    route.

    What a spawn shifts along, and the way a place without a heading of its
    own faces (along the lane).
    """
    # Imported here: trajectory.model imports this package (a cycle at the
    # top of the module).
    from ..coordinate.poses import Lanelet2Pose  # noqa: PLC0415

    if isinstance(position, Lanelet2Pose):
        given: Lanelet2Pose = position
        return given
    from ..trajectory.model import (  # noqa: PLC0415
        RouteCrossingPose,
        RouteLanePose,
        RouteOppositePose,
    )

    # Each class on its own, named as the class, as above.
    if isinstance(position, RouteLanePose):
        on_lane: RouteLanePose = position
        return _lane_place_on_route(on_lane)
    if isinstance(position, RouteOppositePose):
        opposite: RouteOppositePose = position
        return _lane_place_on_route(opposite)
    if isinstance(position, RouteCrossingPose):
        crossing: RouteCrossingPose = position
        return _lane_place_on_route(crossing)
    return None


def _lane_place_on_route(
    pose: Union[RouteLanePose, RouteOppositePose, RouteCrossingPose],
) -> Optional[Lanelet2Pose]:
    """:func:`lane_place` of a route pose on a lane: the Lanelet2 pose the
    scenario's route places it at; ``None`` with no route, or where it places
    it at no lane."""
    from ..coordinate.poses import Lanelet2Pose  # noqa: PLC0415
    from .positions import resolve_route_pose  # noqa: PLC0415

    try:
        # A pose counted from the ego (no anchor) has no ego position here.
        placed = resolve_route_pose(pose, scenario_route_frame())
    except ValueError:
        return None
    if isinstance(placed, Lanelet2Pose):
        on: Lanelet2Pose = placed
        return on
    return None


def map_features() -> "MapFeatures":
    """The loaded map's :class:`~.geometry.MapFeatures`, made once per map
    (:attr:`MapManager.features <autoware_carla_scenario.coordinate.MapManager.features>`)."""
    from ..coordinate.map_manager import MapManager  # noqa: PLC0415

    return MapManager.get_instance().features


def map_driving_side() -> TrafficSide:
    """The side opposite traffic keeps to on the loaded map, as a
    :class:`~..traffic_side.TrafficSide`: :func:`map_traffic_side`, and
    right-hand traffic (OpenDRIVE's default, :attr:`TrafficSide.LEFT
    <..traffic_side.TrafficSide.LEFT>`) where the map does not tell it.

    What the framework reads a map's driving side by wherever the side must
    be known, one reading for every map: never the OpenDRIVE's ``rule``,
    which roadgen writes from the same reading of the Lanelet2 map."""
    side = map_traffic_side()
    return TrafficSide.LEFT if side is None else TrafficSide.of(side)


def map_traffic_side() -> Optional[str]:
    """The side opposite traffic keeps to on the loaded map
    (:meth:`~.geometry.MapFeatures.traffic_side` of :func:`map_features`);
    ``None`` where the map does not tell it.  What a name by the traffic
    that is not read at a place (a turn indicator's ``KERB``) is read by."""
    return map_features().traffic_side()
