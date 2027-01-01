"""An ego that starts on a road shoulder is routed from the road beside it."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.coordinate import Lanelet2Pose
from autoware_carla_scenario.coordinate.map_manager import create_routing_graph
from autoware_carla_scenario.entity.carla_driver_entity import _on_a_road
from autoware_carla_scenario.odd.route_plan import (
    PlannedRoute,
    plan_route,
    route_lanelets,
    route_poses,
)


def _map(shoulder_gap: float) -> tuple[Any, dict[str, int]]:
    """A road along x in two lanelets (x 0-30, 30-60) and a shoulder left of
    the first, 2.5 m wide: sharing its left bound, or *shoulder_gap* metres
    off it; and a shoulder far off (y 40)."""
    import lanelet2
    from lanelet2.core import Lanelet, LineString3d, Point3d, getId

    def bound(y: float, x0: float, x1: float) -> LineString3d:
        return LineString3d(
            getId(), [Point3d(getId(), x0, y, 0.0), Point3d(getId(), x1, y, 0.0)]
        )

    left, right = bound(1.5, 0.0, 30.0), bound(-1.5, 0.0, 30.0)
    first = Lanelet(getId(), left, right)
    second = Lanelet(
        getId(),
        LineString3d(getId(), [left[-1], Point3d(getId(), 60.0, 1.5, 0.0)]),
        LineString3d(getId(), [right[-1], Point3d(getId(), 60.0, -1.5, 0.0)]),
    )
    inner = left if shoulder_gap == 0.0 else bound(1.5 + shoulder_gap, 0.0, 30.0)
    shoulder = Lanelet(getId(), bound(4.0 + shoulder_gap, 0.0, 30.0), inner)
    far = Lanelet(getId(), bound(42.5, 0.0, 30.0), bound(40.0, 0.0, 30.0))
    for lanelet, subtype in (
        (first, "road"),
        (second, "road"),
        (shoulder, "road_shoulder"),
        (far, "road_shoulder"),
    ):
        lanelet.attributes["subtype"] = subtype
        lanelet.attributes["one_way"] = "yes"
        lanelet.attributes["location"] = "urban"
    lanelets = [first, second, shoulder, far]
    return lanelet2.core.createMapFromLanelets(lanelets), {
        name: int(lanelet.id)
        for name, lanelet in zip(("first", "second", "shoulder", "far"), lanelets)
    }


def _mm(lanelet_map: Any) -> Any:
    return SimpleNamespace(
        lanelet_map=lanelet_map, routing_graph=create_routing_graph(lanelet_map)
    )


@pytest.mark.parametrize("gap", [0.0, 1.0])
def test_an_ego_on_a_shoulder_is_routed_from_the_road_beside_it(gap: float) -> None:
    lanelet_map, ids = _map(gap)
    mm = _mm(lanelet_map)
    start = Lanelet2Pose(lanelet_id=ids["shoulder"], s=12.0)
    goal = Lanelet2Pose(lanelet_id=ids["second"], s=10.0)
    road = _on_a_road(start, mm)
    assert road.lanelet_id == ids["first"]
    assert road.s == pytest.approx(12.0)
    route = route_lanelets(
        PlannedRoute(start=road, goal=goal, via=[]), lanelet_map, mm.routing_graph
    )
    assert [int(lanelet.id) for lanelet in route] == [ids["first"], ids["second"]]


def test_an_ego_on_a_road_or_on_a_shoulder_off_any_road_keeps_its_start() -> None:
    lanelet_map, ids = _map(0.0)
    mm = _mm(lanelet_map)
    on_road = Lanelet2Pose(lanelet_id=ids["first"], s=5.0)
    assert _on_a_road(on_road, mm) is on_road
    far = Lanelet2Pose(lanelet_id=ids["far"], s=5.0)
    assert _on_a_road(far, mm) is far


def test_an_ego_on_a_median_shoulder_is_routed_from_its_own_way_s_lane() -> None:
    """A shoulder between the two ways shares a bound with each; the route
    starts on the lane running the ego's way, whichever lanelet id is lower
    (the oncoming one is made first here)."""
    import lanelet2
    from lanelet2.core import Lanelet, LineString3d, Point3d, getId

    def bound(y: float, x0: float, x1: float) -> LineString3d:
        return LineString3d(
            getId(), [Point3d(getId(), x0, y, 0.0), Point3d(getId(), x1, y, 0.0)]
        )

    median_left, median_right = bound(4.0, 0.0, 30.0), bound(1.5, 0.0, 30.0)
    # Oncoming (-x), y 4-7: its right bound is the median's left, reversed.
    oncoming = Lanelet(getId(), bound(7.0, 30.0, 0.0), median_left.invert())
    forward = Lanelet(getId(), median_right, bound(-1.5, 0.0, 30.0))
    median = Lanelet(getId(), median_left, median_right)
    for lanelet, subtype in (
        (oncoming, "road"),
        (forward, "road"),
        (median, "road_shoulder"),
    ):
        lanelet.attributes["subtype"] = subtype
        lanelet.attributes["one_way"] = "yes"
        lanelet.attributes["location"] = "urban"
    lanelet_map = lanelet2.core.createMapFromLanelets([oncoming, forward, median])
    road = _on_a_road(Lanelet2Pose(lanelet_id=int(median.id), s=5.0), _mm(lanelet_map))
    assert road.lanelet_id == int(forward.id)
    assert road.s == pytest.approx(5.0)
    # Facing the other way on it (heading pi off the lane), the oncoming one.
    back = Lanelet2Pose(lanelet_id=int(median.id), s=5.0, heading=math.pi)
    assert _on_a_road(back, _mm(lanelet_map)).lanelet_id == int(oncoming.id)


def _on_the_map(monkeypatch: pytest.MonkeyPatch, lanelet_map: Any, start: Any) -> None:
    """The driver's map this one, the ego at *start*."""
    from autoware_carla_scenario import coordinate
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    mm = _mm(lanelet_map)
    monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: mm))
    monkeypatch.setattr(coordinate, "to_lanelet2", lambda pose: start)


@pytest.mark.parametrize("t", [0.0, 0.5])
def test_a_goal_on_a_shoulder_is_pulled_in_to_from_the_road_beside_it(
    monkeypatch: pytest.MonkeyPatch, t: float
) -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import (
        _route_lanelets,
        _stop_on_a_road,
    )

    lanelet_map, ids = _map(0.0)
    goal = Lanelet2Pose(lanelet_id=ids["shoulder"], s=20.0, t=t)
    # Abreast of it on the road, the shoulder's centre 2.75 m to the left.
    road = _on_a_road(goal, _mm(lanelet_map))
    assert road.lanelet_id == ids["first"]
    assert road.s == pytest.approx(20.0)
    assert road.t == pytest.approx(2.75 + t)
    _on_the_map(monkeypatch, lanelet_map, Lanelet2Pose(lanelet_id=ids["first"], s=2.0))
    # The route reaches it, where the shoulder had none; the road ahead ends
    # at it, eased over into the shoulder.
    assert _route_lanelets(None, [goal]) == [ids["first"]]  # type: ignore[arg-type]
    stop = _stop_on_a_road(goal)
    assert (stop.lanelet_id, stop.s, stop.t) == (
        ids["first"],
        pytest.approx(20.0),
        pytest.approx(2.75 + t),
    )
    # A goal on the road stays as given.
    on_road = Lanelet2Pose(lanelet_id=ids["second"], s=10.0, t=0.3)
    assert _stop_on_a_road(on_road) is on_road


def test_a_waypoint_on_a_shoulder_is_passed_on_the_road_beside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.entity.carla_driver_entity import _route_lanelets

    lanelet_map, ids = _map(0.0)
    _on_the_map(monkeypatch, lanelet_map, Lanelet2Pose(lanelet_id=ids["first"], s=2.0))
    via = Lanelet2Pose(lanelet_id=ids["shoulder"], s=20.0)
    goal = Lanelet2Pose(lanelet_id=ids["second"], s=10.0)
    assert _route_lanelets(None, [via, goal]) == [ids["first"], ids["second"]]  # type: ignore[arg-type]


def test_a_goal_past_the_road_s_end_is_not_placed_off_its_end() -> None:
    """A shoulder running on past the road's last lanelet: a goal beyond the
    road's end is abreast of no road lanelet, and stays as given rather than
    land at the road's end with the distance to it taken for an offset."""
    import lanelet2
    from lanelet2.core import Lanelet, LineString3d, Point3d, getId

    def bound(y: float, x0: float, x1: float) -> LineString3d:
        return LineString3d(
            getId(), [Point3d(getId(), x0, y, 0.0), Point3d(getId(), x1, y, 0.0)]
        )

    road = Lanelet(getId(), bound(1.5, 0.0, 10.0), bound(-1.5, 0.0, 10.0))
    shoulder = Lanelet(getId(), bound(4.0, 0.0, 20.0), bound(1.5, 0.0, 20.0))
    for lanelet, subtype in ((road, "road"), (shoulder, "road_shoulder")):
        lanelet.attributes["subtype"] = subtype
        lanelet.attributes["one_way"] = "yes"
        lanelet.attributes["location"] = "urban"
    lanelet_map = lanelet2.core.createMapFromLanelets([road, shoulder])
    mm = _mm(lanelet_map)
    past = Lanelet2Pose(lanelet_id=int(shoulder.id), s=15.0)
    assert _on_a_road(past, mm) is past
    beside = _on_a_road(Lanelet2Pose(lanelet_id=int(shoulder.id), s=5.0), mm)
    assert (beside.lanelet_id, beside.t) == (int(road.id), pytest.approx(2.75))


@pytest.mark.parametrize("where", ["start", "waypoint", "goal"])
def test_the_route_planner_routes_a_stop_on_a_shoulder_from_the_road_beside(
    where: str,
) -> None:
    """A shoulder, which no vehicle is routed along, had no route from,
    through or to it at all: the planner takes the road abreast of it, for
    the ODD's coverage as for the run."""
    lanelet_map, ids = _map(0.0)
    graph = create_routing_graph(lanelet_map)
    on_shoulder = Lanelet2Pose(lanelet_id=ids["shoulder"], s=12.0)
    start = on_shoulder if where == "start" else Lanelet2Pose(ids["first"], 2.0)
    via = [on_shoulder] if where == "waypoint" else []
    goal = on_shoulder if where == "goal" else Lanelet2Pose(ids["second"], 10.0)
    route = PlannedRoute(start=start, goal=goal, via=via)
    lanes = [int(lanelet.id) for lanelet in route_lanelets(route, lanelet_map, graph)]
    expected = [ids["first"]] if where == "goal" else [ids["first"], ids["second"]]
    assert lanes == expected
    planned = plan_route(route, lanelet_map, graph)
    assert [i for i, _ in planned] == expected
    poses = route_poses(route, lanelet_map, graph, 1.0)
    assert all(p.lanelet_id in expected for p in poses)
    if where == "goal":
        assert poses[-1].s == pytest.approx(12.0)


def test_a_stop_on_a_shoulder_given_by_a_whole_float_id_is_routed_from_the_road() -> (
    None
):
    """``460.0`` names lanelet 460 (:class:`PlannedRoute`), on a shoulder too."""
    lanelet_map, ids = _map(0.0)
    graph = create_routing_graph(lanelet_map)
    route = PlannedRoute(
        start=Lanelet2Pose(lanelet_id=float(ids["shoulder"]), s=12.0),  # type: ignore[arg-type]
        goal=Lanelet2Pose(lanelet_id=ids["second"], s=10.0),
    )
    lanes = [int(lanelet.id) for lanelet in route_lanelets(route, lanelet_map, graph)]
    assert lanes == [ids["first"], ids["second"]]


def test_a_stop_on_a_non_passable_lanelet_that_is_no_shoulder_is_left_as_it_is() -> (
    None
):
    """A crosswalk or walkway is no place to stop off the road: only a
    shoulder is taken abreast onto the road."""
    lanelet_map, ids = _map(0.0)
    lanelet_map.laneletLayer[ids["shoulder"]].attributes["subtype"] = "walkway"
    graph = create_routing_graph(lanelet_map)
    pose = Lanelet2Pose(lanelet_id=ids["shoulder"], s=12.0)
    assert (
        _on_a_road(pose, SimpleNamespace(lanelet_map=lanelet_map, routing_graph=graph))
        is pose
    )
