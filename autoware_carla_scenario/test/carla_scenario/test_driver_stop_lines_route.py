"""driver.stop_lines along the ego's route: a junction where no light stops
the ego does not end the look for the light that governs it.

A map converted from Lanelet2 can have a junction a metre long a few metres
before a signalised stop line, the light's signal standing on the road past
it.  The walk that stopped at the first junction found the light only once
the ego was past that junction, too late to stop for a red from an ordinary
speed.  With the route's roads, the walk goes on through the short junction
and finds the light from the sight distance, as CARLA has it: a light governs
the lanes its signal stands on.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pytest

from autoware_carla_scenario.driver import stop_lines
from autoware_carla_scenario.driver.base import DriverClientConfig
from autoware_carla_scenario.driver.geometry import Pose


def _transform(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(
        location=SimpleNamespace(x=x, y=y, z=0.0),
        rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
    )


@dataclass
class _Lane:
    """A straight lane along CARLA +x at *y*, from *start* for *length* m."""

    road_id: int
    start: float
    length: float
    y: float = 0.0
    junction: bool = False
    #: The road ids of the lanes it runs into at its end.
    then: Sequence[int] = ()
    lane_id: int = -1


class _Graph:
    def __init__(self, lanes: Sequence[_Lane]) -> None:
        self.lanes: Dict[int, _Lane] = {lane.road_id: lane for lane in lanes}

    def at(self, road_id: int, s: float) -> "_Waypoint":
        return _Waypoint(self, self.lanes[road_id], s)


class _Waypoint:
    def __init__(self, graph: _Graph, lane: _Lane, s: float) -> None:
        self._graph = graph
        self._lane = lane
        self.s = s
        self.road_id = lane.road_id
        self.section_id = 0
        self.lane_id = lane.lane_id
        self.is_junction = lane.junction
        self.transform = _transform(lane.start + s, lane.y)

    def next(self, distance: float) -> List["_Waypoint"]:
        s = self.s + distance
        if s <= self._lane.length:
            return [_Waypoint(self._graph, self._lane, s)]
        out: List[_Waypoint] = []
        for road_id in self._lane.then:
            lane = self._graph.lanes[road_id]
            out.extend(
                _Waypoint(self._graph, lane, 0.0).next(s - self._lane.length)
                if s - self._lane.length > 0.0
                else [_Waypoint(self._graph, lane, 0.0)]
            )
        return out


class _Light:
    type_id = "traffic.traffic_light"

    def __init__(self, light_id: int, stops: Sequence[_Waypoint]) -> None:
        self.id = light_id
        self._stops = list(stops)

    def get_stop_waypoints(self) -> List[_Waypoint]:
        return list(self._stops)


class _Actors(list):
    def filter(self, pattern: str) -> List[_Light]:
        return [actor for actor in self if pattern.strip("*") in actor.type_id]


#: The ego's place on road 10: the walk's 2 m steps (``route_resolution_m``)
#: from there land in the short junction, at its end, rather than over it.
#:
#: A road (10) to a junction a metre long (20 straight on, 21 off to the
#: side), the road past it (30) with a light's stop waypoint near its end, at
#: x 55, then the junction that light governs (40, from x 58) and the road
#: beyond (50).  The side way leads onto road 31.
def _short_junction_map() -> _Graph:
    return _Graph(
        [
            _Lane(10, 0.0, 40.0, then=(21, 20)),
            _Lane(20, 40.0, 1.0, junction=True, then=(30,)),
            _Lane(21, 40.0, 1.0, y=-3.5, junction=True, then=(31,)),
            _Lane(30, 41.0, 17.0, then=(40,)),
            _Lane(31, 41.0, 40.0, y=-3.5),
            _Lane(40, 58.0, 20.0, junction=True, then=(50,)),
            _Lane(50, 78.0, 100.0),
        ]
    )


#: The route straight on through both junctions, and the one taking the side
#: way through the short junction.
_STRAIGHT_ON = {"10", "30", "50"}
_OFF_TO_THE_SIDE = {"10", "31"}


def _stop_lines(
    graph: _Graph, lights: Sequence[_Light], ego_at: List[_Waypoint]
) -> stop_lines.StopLines:
    """The stop lines of a world on *graph*, the ego at ``ego_at[0]``."""
    ego = SimpleNamespace(
        get_location=lambda: ego_at[0].transform.location,
        get_transform=lambda: ego_at[0].transform,
    )
    world = SimpleNamespace(get_actors=lambda: _Actors(lights))
    carla_map = SimpleNamespace(
        get_waypoint=lambda location, project_to_road=True: ego_at[0]
    )
    return stop_lines.StopLines(
        world,  # type: ignore[arg-type]
        ego,  # type: ignore[arg-type]
        carla_map,  # type: ignore[arg-type]
        DriverClientConfig(traffic_light_sight_distance_m=60.0),
    )


def _pose(waypoint: _Waypoint) -> Pose:
    location = waypoint.transform.location
    return Pose.from_xyz_yaw(location.x, -location.y, 0.0, 0.0)


@pytest.fixture(autouse=True)
def _no_road_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lights are looked up by their stop waypoints: no network."""
    monkeypatch.setattr(stop_lines.StopLines, "_signal_lanes", lambda self: {})


def _past_the_short_junction(graph: _Graph) -> _Light:
    return _Light(1, [graph.at(30, 14.0)])


@pytest.mark.parametrize("roads", [None, set()])
def test_without_a_route_the_walk_ends_at_the_short_junction(
    roads: Optional[Set[str]],
) -> None:
    """As before: the light past the short junction is found only once the
    ego is past it."""
    graph = _short_junction_map()
    light = _past_the_short_junction(graph)
    ego_at = [graph.at(10, 11.0)]
    lines = _stop_lines(graph, [light], ego_at)
    lines.route_roads = roads

    assert lines.governing_light(_pose(ego_at[0])) == (False, None)

    ego_at[0] = graph.at(30, 2.0)
    assert lines.governing_light(_pose(ego_at[0])) == (True, light)
    # To the mouth of the junction the light governs, the first half-metre
    # step into it at x 58.5, from x 43.
    assert lines.light_distance(light, _pose(ego_at[0])) == pytest.approx(15.5)


def test_along_the_route_the_light_past_a_short_junction_is_found_from_afar() -> None:
    graph = _short_junction_map()
    light = _past_the_short_junction(graph)
    ego_at = [graph.at(10, 11.0)]
    lines = _stop_lines(graph, [light], ego_at)
    lines.route_roads = _STRAIGHT_ON

    assert lines.governing_light(_pose(ego_at[0])) == (True, light)
    assert lines.light_distance(light, _pose(ego_at[0])) == pytest.approx(47.5)
    assert (30, -1) in lines._lanes

    # Inside the short junction, which the walk went through: still the light.
    ego_at[0] = graph.at(20, 0.5)
    assert lines.governing_light(_pose(ego_at[0])) == (True, light)
    assert lines.light_distance(light, _pose(ego_at[0])) == pytest.approx(18.0)

    # Inside the junction the light governs, past its line: nothing.
    ego_at[0] = graph.at(40, 5.0)
    assert lines.governing_light(_pose(ego_at[0])) == (True, None)


def test_inside_a_junction_no_walk_went_through_nothing_governs() -> None:
    """The ego's first look is from inside the short junction: no walk
    went through it, so it may have crossed a line there."""
    graph = _short_junction_map()
    light = _past_the_short_junction(graph)
    ego_at = [graph.at(20, 0.5)]
    lines = _stop_lines(graph, [light], ego_at)
    lines.route_roads = _STRAIGHT_ON

    assert lines.governing_light(_pose(ego_at[0])) == (True, None)


def test_a_route_off_to_the_side_does_not_take_the_light_straight_on() -> None:
    graph = _short_junction_map()
    light = _past_the_short_junction(graph)
    ego_at = [graph.at(10, 11.0)]
    lines = _stop_lines(graph, [light], ego_at)
    lines.route_roads = _OFF_TO_THE_SIDE

    assert lines.governing_light(_pose(ego_at[0])) == (False, None)
    assert (30, -1) not in lines._lanes
    assert (31, -1) in lines._lanes


def test_a_route_that_leaves_the_map_s_roads_ends_the_walk_at_the_junction() -> None:
    """A junction whose ways lead onto none of the route's roads: the ego has
    left its route, and the walk stops there as without one."""
    graph = _short_junction_map()
    light = _past_the_short_junction(graph)
    ego_at = [graph.at(10, 11.0)]
    lines = _stop_lines(graph, [light], ego_at)
    lines.route_roads = {"10", "99"}

    assert lines.governing_light(_pose(ego_at[0])) == (False, None)
    assert lines._lanes[-1] in {(20, -1), (21, -1)}


def test_a_light_at_the_short_junction_stops_the_walk_there() -> None:
    """The short junction's own light governs: the walk does not go on past
    it to the next light, nor through the junction once the ego is in it."""
    graph = _short_junction_map()
    own = _Light(2, [graph.at(10, 36.0)])
    ego_at = [graph.at(10, 11.0)]
    lines = _stop_lines(graph, [_past_the_short_junction(graph), own], ego_at)
    lines.route_roads = _STRAIGHT_ON

    assert lines.governing_light(_pose(ego_at[0])) == (True, own)
    assert lines.light_distance(own, _pose(ego_at[0])) == pytest.approx(29.5)

    ego_at[0] = graph.at(20, 0.5)
    assert lines.governing_light(_pose(ego_at[0])) == (True, None)


def test_lanes_ahead_goes_through_the_route_s_junctions() -> None:
    graph = _short_junction_map()
    ego_at = [graph.at(10, 11.0)]
    lines = _stop_lines(graph, [], ego_at)

    assert lines.lanes_ahead(60.0) == [(10, -1), (21, -1)]
    lines.route_roads = _STRAIGHT_ON
    lanes: List[Tuple[int, int]] = lines.lanes_ahead(60.0)
    assert lanes == [(10, -1), (20, -1), (30, -1), (40, -1)]
