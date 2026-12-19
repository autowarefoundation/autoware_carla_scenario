"""Sides named by the traffic: ``kerb`` and ``opposite``.

A placement's ``side`` may be ``kerb`` -- the side of the lane away from its
opposite traffic -- or ``opposite``, the side towards it, which the map
resolves to the left or the right lane by lane.  On the synthetic crossroads
of :mod:`._route_maps` (right-hand traffic) the kerb is on the right; on the
same map reflected across the x axis (:func:`._route_maps.mirrored`, left-hand
traffic) it is on the left, and one document places a thing at the kerb on
both.
"""

from __future__ import annotations

from typing import Any

import pytest

from autoware_carla_scenario.route import parse_route_search
from autoware_carla_scenario.route.frame import RouteFrame
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.route.model import PLACEMENT_SIDES
from autoware_carla_scenario.route.positions import resolve_route_pose
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.trajectory.authoring import (
    parse_route_vertices,
    route_pose,
)
from autoware_carla_scenario.trajectory.model import (
    RouteCrosswalkPose,
    RouteRoadsidePose,
)
from autoware_carla_scenario.trajectory.relative_lane import _centreline, _point_at

from . import _route_maps as rm

#: The W approach straight through the junction (the mirrored map has no
#: traffic light, so none is asked for).
_STRAIGHT = {
    "segments": [
        {"kind": "lane", "length": {"max": 60}},
        {"kind": "junction", "turn": "straight"},
        {"kind": "lane", "length": {"max": 50}},
    ]
}

#: Which side the kerb is on, by the map's traffic.
_KERB = {"right_hand": "right", "left_hand": "left"}
_OTHER = {"left": "right", "right": "left"}


def _map(traffic: str) -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    if traffic == "left_hand":
        lanelet_map = rm.mirrored(lanelet_map)
    return lanelet_map, rm.routing_graph(lanelet_map)


@pytest.fixture(scope="module", params=sorted(_KERB))
def traffic(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(scope="module")
def road(traffic: str) -> tuple[Any, Any]:
    return _map(traffic)


@pytest.fixture(scope="module")
def frame(road: tuple[Any, Any]) -> RouteFrame:
    matches = find_route_matches(parse_route_search(_STRAIGHT), *road)
    (match,) = [m for m in matches if m.lanelet_ids[0] in (rm.W_IN1, rm.W_IN2)]
    return RouteFrame(match, *road)


def _middle(features: MapFeatures, lanelet_id: int) -> tuple[Any, float, float]:
    lanelet = features.map.laneletLayer[lanelet_id]
    x, y = _point_at(_centreline(lanelet), features.length(lanelet) / 2.0)
    return lanelet, x, y


def test_the_mirrored_map_is_left_hand_traffic() -> None:
    lanelet_map, _graph = _map("left_hand")
    # The eastbound approach is now north of the westbound road.
    assert _centreline(lanelet_map.laneletLayer[rm.W_IN2])[0][1] == pytest.approx(1.75)
    assert _centreline(lanelet_map.laneletLayer[rm.W_BACK2])[0][1] == pytest.approx(
        -1.75
    )


def test_the_map_s_traffic_side_is_where_opposite_lanes_are(
    road: tuple[Any, Any], traffic: str
) -> None:
    assert MapFeatures(*road).traffic_side() == _OTHER[_KERB[traffic]]


@pytest.mark.parametrize("lanelet_id", [rm.W_IN2, rm.W_OUT_LANE2, rm.E_IN1, rm.N_OUT])
def test_kerb_and_opposite_resolve_by_the_lane_s_opposite_traffic(
    road: tuple[Any, Any], traffic: str, lanelet_id: int
) -> None:
    features = MapFeatures(*road)
    lanelet, x, y = _middle(features, lanelet_id)
    kerb = _KERB[traffic]
    assert features.placement_side("kerb", lanelet, x, y) == kerb
    assert features.placement_side("opposite", lanelet, x, y) == _OTHER[kerb]
    # Left and right are themselves on either map.
    assert features.placement_side("left", lanelet, x, y) == "left"
    assert features.placement_side("right", lanelet, x, y) == "right"


def test_a_one_way_road_takes_the_map_s_traffic_side(
    road: tuple[Any, Any], traffic: str
) -> None:
    features = MapFeatures(*road)
    lanelet, x, y = _middle(features, rm.ONE_WAY1)
    assert features.opposite_abreast(lanelet, x, y) is None
    assert features.placement_side("kerb", lanelet, x, y) == _KERB[traffic]


def test_a_map_with_no_two_way_road_cannot_tell_the_kerb() -> None:
    full = rm.crossroads()
    lanelet_map = type(full)()
    for lanelet_id in (rm.ONE_WAY1, rm.ONE_WAY2):
        lanelet_map.add(full.laneletLayer[lanelet_id])
    features = MapFeatures(lanelet_map, rm.routing_graph(lanelet_map))
    assert features.traffic_side() is None
    lanelet, x, y = _middle(features, rm.ONE_WAY1)
    with pytest.raises(ValueError, match="nothing tells which side its kerb is on"):
        features.placement_side("kerb", lanelet, x, y)
    # A named side needs no traffic.
    assert features.placement_side("left", lanelet, x, y) == "left"


def test_an_unknown_side_is_refused(road: tuple[Any, Any]) -> None:
    features = MapFeatures(*road)
    lanelet, x, y = _middle(features, rm.W_IN2)
    with pytest.raises(ValueError, match="side must be one of"):
        features.placement_side("verge", lanelet, x, y)


@pytest.mark.parametrize("side", ["kerb", "opposite"])
def test_a_roadside_pose_on_the_traffic_s_side(
    frame: RouteFrame, traffic: str, side: str
) -> None:
    kerb = _KERB[traffic]
    named = kerb if side == "kerb" else _OTHER[kerb]
    by_traffic = resolve_route_pose(
        RouteRoadsidePose(ds=10.0, side=side, kerb_distance=1.0, anchor="start"),
        frame,
    )
    by_name = resolve_route_pose(
        RouteRoadsidePose(ds=10.0, side=named, kerb_distance=1.0, anchor="start"),
        frame,
    )
    assert by_traffic == by_name


def test_the_kerb_roadside_is_past_the_lane_beside_not_the_opposite_road(
    frame: RouteFrame, traffic: str
) -> None:
    pose = resolve_route_pose(
        RouteRoadsidePose(ds=10.0, side="kerb", kerb_distance=1.0, anchor="start"),
        frame,
    )
    # Past W_OUT_LANE's outer edge, 7 m off the road's centre line, on the
    # right in right-hand traffic and on the left in left-hand traffic.
    y = -8.0 if traffic == "right_hand" else 8.0
    assert (pose.x, pose.y) == pytest.approx((-60.0, y))  # type: ignore[union-attr]


@pytest.mark.parametrize("leg", ["entry", "exit"])
@pytest.mark.parametrize("side", ["kerb", "opposite"])
def test_a_crosswalk_end_on_the_traffic_s_side(
    frame: RouteFrame, traffic: str, leg: str, side: str
) -> None:
    kerb = _KERB[traffic]
    named = kerb if side == "kerb" else _OTHER[kerb]
    by_traffic = resolve_route_pose(
        RouteCrosswalkPose(leg=leg, side=side, along=1.0), frame
    )
    by_name = resolve_route_pose(
        RouteCrosswalkPose(leg=leg, side=named, along=1.0), frame
    )
    assert by_traffic == by_name


@pytest.mark.parametrize("side", ["kerb", "opposite"])
def test_the_poses_and_their_text_take_the_traffic_sides(side: str) -> None:
    assert side in PLACEMENT_SIDES
    roadside, crosswalk = parse_route_vertices(
        f"roadside ds=5 side={side}\ncrosswalk leg=exit side={side}"
    )
    assert route_pose(roadside) == RouteRoadsidePose(ds=5.0, side=side)
    assert route_pose(crosswalk) == RouteCrosswalkPose(leg="exit", side=side)
