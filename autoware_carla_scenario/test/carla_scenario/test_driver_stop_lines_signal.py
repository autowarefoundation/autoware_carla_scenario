"""The light the driver stops for is found by its OpenDRIVE signal's lanes (#4262).

The scenario's ``TrafficSignalAction`` picks the lights of a Lanelet2 element by
the lanes their OpenDRIVE signal stops; the driver's lane walk picked them by
their stop waypoints.  On a roadgen map mini-carla puts a far-side head's stop
waypoint on the lane nearest the head, past the junction, so the walk saw no
light until the ego stood in its trigger box and the ego ran the red the action
had set.  Both now read the signal's lanes, and so do the stop points of the map's
dynamic layer, ``traffic_lights[]`` (#4382).
"""

from __future__ import annotations

import fnmatch
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla
from carla_driver_interface.protocol import carla_driver_pb2

from autoware_carla_scenario.driver.base import DriverClientConfig
from autoware_carla_scenario.driver.geometry import Pose
from autoware_carla_scenario.driver.renderer import RendererDataBuilder
from autoware_carla_scenario.driver.stop_lines import StopLines

_JUNCTION_AT = 35.0


def _waypoint(x: float, *, road_id: int = 1, lane_id: int = -1) -> MagicMock:
    """A waypoint on a straight road along +x; a junction from ``_JUNCTION_AT``."""
    waypoint = MagicMock()
    waypoint.road_id = road_id
    waypoint.lane_id = lane_id
    waypoint.section_id = 0
    waypoint.is_junction = x >= _JUNCTION_AT
    waypoint.transform = SimpleNamespace(
        location=SimpleNamespace(x=x, y=0.0, z=0.0),
        rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
    )
    waypoint.next.side_effect = lambda step: [
        _waypoint(x + step, road_id=road_id, lane_id=lane_id)
    ]
    return waypoint


def _light(light_id: int, opendrive_id: str, stop: MagicMock) -> MagicMock:
    light = MagicMock()
    light.id = light_id
    light.type_id = "traffic.traffic_light"
    light.get_state.return_value = int(carla.TrafficLightState.Red)
    light.get_opendrive_id.return_value = opendrive_id
    light.get_stop_waypoints.return_value = [stop]
    location = stop.transform.location
    light.get_transform.return_value = SimpleNamespace(
        location=SimpleNamespace(x=location.x, y=location.y, z=location.z),
        rotation=SimpleNamespace(roll=0.0, pitch=0.0, yaw=0.0),
    )
    return light


class _Actors(list):
    def filter(self, pattern: str) -> List[MagicMock]:
        return [a for a in self if fnmatch.fnmatchcase(a.type_id, pattern)]


def _world(lights: List[MagicMock]) -> MagicMock:
    world = MagicMock()
    world.get_actors.return_value = _Actors(lights)
    carla_map = world.get_map.return_value
    carla_map.name = "Odaiba_generated"
    carla_map.get_waypoint.return_value = _waypoint(0.0)

    def xodr(road_id: int, lane_id: int, s: float) -> Optional[MagicMock]:
        # Road 1 runs along +x from the origin.
        return _waypoint(s, road_id=road_id, lane_id=lane_id) if road_id == 1 else None

    carla_map.get_waypoint_xodr.side_effect = xodr
    return world


def _ego() -> MagicMock:
    ego = MagicMock()
    ego.id = 1
    ego.type_id = "vehicle.mini.cooper"
    ego.get_location.return_value = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    ego.is_at_traffic_light.return_value = False
    ego.get_speed_limit.return_value = 30.0
    return ego


def _signals(
    monkeypatch: pytest.MonkeyPatch,
    lanes: Dict[str, Tuple[Tuple[str, int, float], ...]],
) -> None:
    monkeypatch.setattr(StopLines, "_signal_lanes", lambda self: lanes)


def _message(world: MagicMock, map_id: str = "") -> Any:
    builder = RendererDataBuilder(world, _ego(), DriverClientConfig(), map_id=map_id)
    message = carla_driver_pb2.CarlaRendererData()
    message.ParseFromString(builder.build(1_000, Pose.identity()))
    return message


# The far-side head: its stop waypoint is past the junction, on the lane
# nearest it -- another road's -- and its signal stops the ego's lane.
_FAR_SIDE_STOP = _waypoint(53.0, road_id=9, lane_id=1)


def test_a_light_whose_signal_stops_our_lane_governs_us(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _signals(monkeypatch, {"930": (("1", -1, _JUNCTION_AT - 3.0),)})
    message = _message(_world([_light(7, "930", _FAR_SIDE_STOP)]))

    assert message.ego_traffic_light == carla_driver_pb2.TRAFFIC_LIGHT_STATE_RED
    # To the junction's mouth, walked on from the signal's stop.
    assert message.ego_traffic_light_distance_m == pytest.approx(_JUNCTION_AT, abs=0.5)


def test_a_light_whose_stop_waypoint_is_on_our_lane_but_signal_is_not_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Its stop waypoint is ours (mini-carla put it there); its signal stops
    # another approach's lane, so it is that approach's light.
    _signals(monkeypatch, {"931": (("4", 1, 20.0),)})
    ours = _waypoint(_JUNCTION_AT - 3.0)
    world = _world([_light(8, "931", ours)])
    world.get_map.return_value.get_waypoint_xodr.side_effect = lambda road, lane, s: (
        _waypoint(s, road_id=road, lane_id=lane)
    )
    message = _message(world)

    assert message.ego_traffic_light == carla_driver_pb2.TRAFFIC_LIGHT_STATE_NONE


def test_without_signal_lanes_a_light_is_found_by_its_stop_waypoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _signals(monkeypatch, {})
    stop = _waypoint(_JUNCTION_AT - 5.0)
    light = _light(9, "77", stop)
    message = _message(_world([light]))

    assert message.ego_traffic_light == carla_driver_pb2.TRAFFIC_LIGHT_STATE_RED


def test_no_road_network_reads_as_no_signal_lanes() -> None:
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    stop_lines = StopLines(MagicMock(), _ego(), MagicMock(), DriverClientConfig())
    saved = MapManager.get_instance()._road_network
    MapManager.get_instance()._road_network = None
    try:
        assert stop_lines._signal_lanes() == {}
    finally:
        MapManager.get_instance()._road_network = saved


# ---------------------------------------------------------------------------
# The map's dynamic layer stops on the same lanes (#4382)
# ---------------------------------------------------------------------------


def _stop_points(message: Any) -> Dict[str, List[Tuple[int, int, float]]]:
    return {
        light.opendrive_id: [
            (stop.road_id, stop.lane_id, stop.position_local.x)
            for stop in light.stop_points
        ]
        for light in message.traffic_lights
    }


def test_the_map_layer_s_stop_points_are_on_the_signal_s_lanes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stop_s = _JUNCTION_AT - 3.0
    _signals(monkeypatch, {"930": (("1", -1, stop_s),)})
    light = _light(7, "930", _FAR_SIDE_STOP)
    message = _message(_world([light]), map_id="Odaiba_generated")

    assert message.map_id == "Odaiba_generated"
    # Not the far-side stop waypoint on (9, 1): the lane the ego stops on.
    points = _stop_points(message)
    assert list(points) == ["930"]
    [(road_id, lane_id, x)] = points["930"]
    assert (road_id, lane_id) == (1, -1)
    assert x == pytest.approx(stop_s)
    # The same lanes the driver's own walk stops for the light.
    assert message.ego_traffic_light == carla_driver_pb2.TRAFFIC_LIGHT_STATE_RED
    stops = StopLines(MagicMock(), _ego(), _world([]).get_map(), DriverClientConfig())
    assert [(w.road_id, w.lane_id) for w in stops.light_stops(light)] == [(1, -1)]


def test_without_signal_lanes_the_map_layer_keeps_the_stop_waypoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The signal names no lane: CARLA's stop waypoint, as before.
    _signals(monkeypatch, {"931": ()})
    message = _message(
        _world([_light(7, "931", _FAR_SIDE_STOP)]), map_id="Odaiba_generated"
    )

    [(road_id, lane_id, x)] = _stop_points(message)["931"]
    assert (road_id, lane_id) == (9, 1)
    assert x == pytest.approx(53.0)


def test_without_a_road_network_the_map_layer_keeps_the_stop_waypoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _signals(monkeypatch, {})
    message = _message(
        _world([_light(7, "930", _FAR_SIDE_STOP)]), map_id="Odaiba_generated"
    )

    assert [(r, lane) for r, lane, _ in _stop_points(message)["930"]] == [(9, 1)]


def test_a_lane_named_twice_by_the_signal_is_sent_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A <signal> and its <signalReference> name the same approach lane.
    stop_s = _JUNCTION_AT - 3.0
    _signals(monkeypatch, {"930": (("1", -1, stop_s), ("1", -1, stop_s))})
    message = _message(
        _world([_light(7, "930", _FAR_SIDE_STOP)]), map_id="Odaiba_generated"
    )

    [(road_id, lane_id, x)] = _stop_points(message)["930"]
    assert (road_id, lane_id) == (1, -1)
    assert x == pytest.approx(stop_s)


def test_light_stops_names_each_lane_once_keeping_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _signals(
        monkeypatch,
        {"930": (("1", -1, 30.0), ("1", -2, 31.0), ("1", -1, 32.0), ("1", -2, 33.0))},
    )
    stops = StopLines(MagicMock(), _ego(), _world([]).get_map(), DriverClientConfig())
    light = _light(7, "930", _FAR_SIDE_STOP)

    found = stops.light_stops(light)
    assert [(w.road_id, w.lane_id, w.transform.location.x) for w in found] == [
        (1, -1, 30.0),
        (1, -2, 31.0),
    ]
    assert stops.light_stops(light) is found


def test_a_lane_in_two_sections_is_named_twice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same road and lane id, another lane section: another lane.
    _signals(monkeypatch, {"930": (("1", -1, 10.0), ("1", -1, 30.0))})
    carla_map = _world([]).get_map()

    def xodr(road_id: int, lane_id: int, s: float) -> MagicMock:
        waypoint = _waypoint(s, road_id=road_id, lane_id=lane_id)
        waypoint.section_id = 0 if s < 20.0 else 1
        return waypoint

    carla_map.get_waypoint_xodr.side_effect = xodr
    stops = StopLines(MagicMock(), _ego(), carla_map, DriverClientConfig())

    found = stops.light_stops(_light(7, "930", _FAR_SIDE_STOP))
    assert [(w.section_id, w.transform.location.x) for w in found] == [
        (0, 10.0),
        (1, 30.0),
    ]
