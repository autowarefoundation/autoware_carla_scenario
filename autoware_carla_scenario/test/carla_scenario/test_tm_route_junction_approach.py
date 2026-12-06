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
