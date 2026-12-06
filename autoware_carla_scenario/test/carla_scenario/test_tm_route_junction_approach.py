"""The path :meth:`TrafficManagerBackend.follow_route` hands the
TrafficManager leaves no point just short of a junction, wherever its 5 m
points fall: a straight road along +x with a junction from x = 785.5 to 815.5
(EuroNcapTrack's main road), whose points the TrafficManager used up at the
junction's entry took a car sent straight across off to the left."""

from __future__ import annotations

import math

import pytest

from autoware_carla_scenario.traffic.traffic_manager import (
    _JUNCTION_APPROACH_CLEAR_M,
    ROUTE_POINT_STEP_M,
    _clear_of_junctions,
)

JUNCTION_START_X = 785.5
JUNCTION_END_X = 815.5


class _Location:
    def __init__(self, x: float, y: float = 1.75) -> None:
        self.x = x
        self.y = y
        self.z = 0.0


class _Waypoint:
    def __init__(self, x: float) -> None:
        self.x = x
        self.is_junction = JUNCTION_START_X <= x <= JUNCTION_END_X

    def next(self, distance: float) -> list["_Waypoint"]:
        return [_Waypoint(self.x + distance)]


class _Map:
    def get_waypoint(self, location: _Location) -> _Waypoint:
        return _Waypoint(location.x)


def _path(start_x: float, end_x: float = 860.0) -> list[_Location]:
    count = int((end_x - start_x) / ROUTE_POINT_STEP_M)
    return [_Location(start_x + ROUTE_POINT_STEP_M * k) for k in range(1, count + 1)]


@pytest.mark.parametrize("phase", [0.0, 0.4383, 0.716, 1.611, 2.5, 4.574, 4.99])
def test_no_point_is_left_just_short_of_the_junction(phase: float) -> None:
    clear = _clear_of_junctions(_Map(), _path(590.0 + phase))
    before = [p.x for p in clear if p.x < JUNCTION_START_X]
    after = [p.x for p in clear if p.x > JUNCTION_END_X]
    assert before, "the approach keeps its points further back"
    assert JUNCTION_START_X - max(before) > _JUNCTION_APPROACH_CLEAR_M - 1e-6
    assert after, "the road out keeps its points"
    assert all(not (JUNCTION_START_X <= p.x <= JUNCTION_END_X) for p in clear)


def test_the_point_that_took_the_car_off_to_the_left_is_dropped() -> None:
    # CCCscp's 20/80 and 80/20 cells: spawned at 690.4383 and 590.4383, the
    # last point kept before was 780.44, 5.1 m short of the entry.
    clear = _clear_of_junctions(_Map(), _path(690.4383))
    assert all(not math.isclose(p.x, 780.4383, abs_tol=1e-6) for p in clear)


def test_a_path_with_no_junction_is_kept_whole() -> None:
    path = _path(100.0, 300.0)
    assert [p.x for p in _clear_of_junctions(_Map(), path)] == [p.x for p in path]


# Issue #3042: the approach rule must neither strip a short road between two
# junctions of its only point nor empty a route that ends short of a junction.

FIRST_JUNCTION = (100.0, 120.0)


class _TwoJunctionWaypoint:
    """A straight lane along +x through a 20 m junction at x 100-120 and
    another 20 m one *connector* metres after it."""

    def __init__(self, x: float, connector: float) -> None:
        self.x = x
        self.connector = connector
        second = FIRST_JUNCTION[1] + connector
        self.is_junction = (
            FIRST_JUNCTION[0] <= x <= FIRST_JUNCTION[1] or second <= x <= second + 20.0
        )

    def next(self, distance: float) -> list["_TwoJunctionWaypoint"]:
        return [_TwoJunctionWaypoint(self.x + distance, self.connector)]


class _TwoJunctionMap:
    def __init__(self, connector: float) -> None:
        self.connector = connector

    def get_waypoint(self, location: _Location) -> _TwoJunctionWaypoint:
        return _TwoJunctionWaypoint(location.x, self.connector)


@pytest.mark.parametrize("offset", [0.5 * k for k in range(10)])
@pytest.mark.parametrize("connector", [12.0, 15.0, 18.0])
def test_a_short_road_between_two_junctions_keeps_its_point(
    connector: float, offset: float
) -> None:
    """Where a point on the road between the junctions has no junction point
    beside it -- the point the TrafficManager leaves the first junction by --
    the road keeps it, though it lies within 10 m of the second junction."""
    junctions = _TwoJunctionMap(connector)
    path = [_Location(50.0 + offset + ROUTE_POINT_STEP_M * k) for k in range(1, 40)]
    inside = [junctions.get_waypoint(p).is_junction for p in path]
    between = FIRST_JUNCTION[1], FIRST_JUNCTION[1] + connector
    apart = [
        p.x
        for i, p in enumerate(path)
        if between[0] < p.x < between[1] and not any(inside[max(0, i - 1) : i + 2])
    ]
    clear = [p.x for p in _clear_of_junctions(junctions, path)]  # type: ignore[arg-type]
    assert [x for x in clear if between[0] < x < between[1]] == apart[:1]
    # The approach to the first junction is still kept 10 m clear (#3033).
    before = [x for x in clear if x < FIRST_JUNCTION[0]]
    assert before
    assert FIRST_JUNCTION[0] - max(before) > _JUNCTION_APPROACH_CLEAR_M - 1e-6
    assert any(x > between[1] + 20.0 for x in clear), "the road out keeps its points"


def test_a_route_ending_short_of_a_junction_keeps_its_points() -> None:
    """A route whose last points lie within 10 m of a junction it never
    reaches keeps them up to its goal, 7 m short of the entry: the approach
    rule serves a junction the route crosses."""
    path = [_Location(x) for x in (78.0, 83.0, 88.0, 93.0)]
    clear = _clear_of_junctions(_TwoJunctionMap(30.0), path)  # type: ignore[arg-type]
    assert [p.x for p in clear] == [p.x for p in path]


def test_a_short_route_ending_short_of_a_junction_is_not_carried_through_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route whose one point ahead is its goal, 7 m short of a junction,
    is set as it is: not taken for a route that ends in a junction and
    carried on through it along the lanes after its goal."""
    from types import SimpleNamespace

    import typesafe_carla.carla as carla

    import autoware_carla_scenario.coordinate.map_manager as map_manager
    import autoware_carla_scenario.coordinate.transform as transform
    import autoware_carla_scenario.odd.route_plan as route_plan
    import autoware_carla_scenario.traffic.traffic_manager as tm_module

    from .test_final_approach import _lane_changing_backend
    from .test_traffic_backend import _Actor, _World

    entry = 100.0
    route = [_Location(entry - 12.0), _Location(entry - 7.0)]
    monkeypatch.setattr(route_plan, "route_poses", lambda *a, **k: list(route))
    monkeypatch.setattr(transform, "to_carla_location", lambda pose: pose)
    monkeypatch.setattr(
        map_manager.MapManager,
        "get_instance",
        staticmethod(lambda: SimpleNamespace(lanelet_map=None, routing_graph=None)),
    )
    junction = SimpleNamespace(
        get_waypoint=lambda location: _TwoJunctionWaypoint(location.x, 30.0)
    )
    monkeypatch.setattr(tm_module, "run_carla_map", lambda world: junction)
    beyond: list[object] = []

    def _beyond_goal(goal: object, step: float) -> list[object]:
        beyond.append(goal)
        return []

    monkeypatch.setattr(tm_module, "_beyond_goal", _beyond_goal)
    backend, tm = _lane_changing_backend()
    npc = _Actor(4)
    npc.location = carla.Location(entry - 12.0, 0.0, 0.0)
    npc.get_world = lambda: None  # type: ignore[attr-defined]
    entity = SimpleNamespace(actor=npc, role_name="npc4")
    backend.follow_route(entity, _World(), [SimpleNamespace(), SimpleNamespace()])
    assert beyond == []
    assert [[p.x for p in path] for _, path in tm.paths] == [[entry - 7.0]]
