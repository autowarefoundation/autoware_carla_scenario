"""A pedestrian walking straight turns back when a vehicle comes too close.

Driven against the lane-distance fixture map (Nishi-Shinjuku), so the TTC and
the distance are the real lane-frame measures.  CARLA is faked: the walker
moves as its last ``WalkerControl`` says, and "on the road" is a band of the
fixture road around its reference line.
"""

from __future__ import annotations

import logging
import math
import random
from pathlib import Path
from typing import Any, Iterator, Optional
from unittest.mock import MagicMock

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.carla_release import CARLA_REF_ENV, walker_speed_scale
from autoware_carla_scenario import (
    PedestrianEntity,
    PedestrianEntityConfig,
    SpawnTransform,
    WalkStraightAction,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions import walk_straight as walk_module
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.poses import CarlaWorldPose, OpenDrivePose
from autoware_carla_scenario.coordinate.transform import to_carla_world, to_opendrive
from autoware_carla_scenario.entity import _walker_ai
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity

_DATA = Path(__file__).resolve().parents[3] / "data"
XODR_PATH = _DATA / "nishishinjuku_carla.xodr"
OSM_PATH = _DATA / "nishishinjuku.osm"

#: The fixture road the pedestrian crosses, and where along it.
ROAD = "173"
CROSSING_S = 60.0
#: The road's edge (the kerb), as an offset from its reference line (m).
KERB_T = -3.0
#: Where the pedestrian waits: a metre back from the kerb.
START_T = -4.0
DT = 0.05
SPEED = 2.0


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(XODR_PATH, OSM_PATH)
    yield manager
    MapManager._instance = saved


def _world_at(s: float, t: float) -> CarlaWorldPose:
    return to_carla_world(OpenDrivePose(road_id=ROAD, lane_id=-1, s=s, t=t))


def _t_of(location: Any) -> float:
    pose = to_opendrive(
        CarlaWorldPose(x=location.x, y=location.y, z=location.z, yaw=0.0)
    )
    assert pose.road_id == ROAD
    return pose.t


class _RoadMap:
    """A CARLA map with a driving lane wherever the fixture road is within
    the kerb, and none to project a point off it onto."""

    def get_waypoint(self, location: Any, project_to_road: bool, lane_type: int) -> Any:
        assert lane_type == int(carla.LaneType.Driving)
        if project_to_road:
            return None
        return object() if abs(_t_of(location)) < -KERB_T else None


class _Walker:
    """A walker that walks as its last control says (CARLA 0.10's scale)."""

    def __init__(self, at: CarlaWorldPose, yaw: float) -> None:
        self.location = carla.Location(x=at.x, y=at.y, z=at.z)
        self.yaw = yaw
        self.control: Optional[carla.WalkerControl] = None

    def get_transform(self) -> carla.Transform:
        return carla.Transform(self.location, carla.Rotation(yaw=self.yaw))

    def get_velocity(self) -> carla.Vector3D:
        if self.control is None:
            return carla.Vector3D(0.0, 0.0, 0.0)
        speed = self.control.speed / walker_speed_scale()
        d = self.control.direction
        return carla.Vector3D(d.x * speed, d.y * speed, 0.0)

    def apply_control(self, control: carla.WalkerControl) -> None:
        self.control = control

    def step(self) -> None:
        v = self.get_velocity()
        self.location = carla.Location(
            x=self.location.x + v.x * DT,
            y=self.location.y + v.y * DT,
            z=self.location.z,
        )

    @property
    def speed(self) -> float:
        return (
            0.0 if self.control is None else self.control.speed / walker_speed_scale()
        )


class _Vehicle:
    """A vehicle on the fixture road, at *s*, driving at *speed* along it
    (negative: towards decreasing ``s``)."""

    def __init__(self, s: float, speed: float = 0.0) -> None:
        self.id = 7
        self.s = s
        self.speed = speed

    def get_location(self) -> carla.Location:
        at = _world_at(self.s, 0.0)
        return carla.Location(x=at.x, y=at.y, z=at.z)

    def get_velocity(self) -> carla.Vector3D:
        a, b = _world_at(self.s, 0.0), _world_at(self.s + 1.0, 0.0)
        length = math.hypot(b.x - a.x, b.y - a.y)
        return carla.Vector3D(
            (b.x - a.x) / length * self.speed, (b.y - a.y) / length * self.speed, 0.0
        )

    def step(self) -> None:
        self.s += self.speed * DT


class _Scene:
    def __init__(self, vehicles: list[_Vehicle], start_t: float = START_T) -> None:
        start = _world_at(CROSSING_S, start_t)
        across = _world_at(CROSSING_S, 0.0)
        yaw = math.degrees(math.atan2(across.y - start.y, across.x - start.x))
        self.walker = _Walker(start, yaw)
        self.entity = PedestrianEntity(
            PedestrianEntityConfig(
                role_name="walker1", spawn_location=SpawnTransform(carla.Transform())
            )
        )
        self.entity._walker = self.walker  # type: ignore[assignment]
        self.vehicles = vehicles
        self.world = MagicMock()
        self.world.get_snapshot.return_value.timestamp.delta_seconds = DT
        self.world.get_actors.return_value.filter.side_effect = (
            lambda pattern: list(self.vehicles) if pattern == "vehicle.*" else []
        )
        self.elapsed = 0.0
        self.reversed = False

    @property
    def t(self) -> float:
        return _t_of(self.walker.location)

    def run(
        self, action: WalkStraightAction, seconds: float, on_tick: Any = None
    ) -> None:
        for _ in range(round(seconds / DT)):
            action.tick(self.world, self.elapsed)
            self.walker.step()
            for vehicle in self.vehicles:
                vehicle.step()
            if self.walker.control is not None and self.walker.speed > 0:
                d = self.walker.control.direction
                self.reversed |= (
                    d.x * math.cos(math.radians(self.walker.yaw))
                    + d.y * math.sin(math.radians(self.walker.yaw))
                    < 0
                )
            if on_tick is not None:
                on_tick(self)
            self.elapsed += DT


@pytest.fixture
def scene(loaded_map: MapManager, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    monkeypatch.setattr(walk_module, "run_carla_map", lambda world: _RoadMap())
    scenes: list[_Scene] = []

    def make(*vehicles: _Vehicle, start_t: float = START_T) -> _Scene:
        built = _Scene(list(vehicles), start_t)
        register_entity("walker1", built.entity)
        scenes.append(built)
        return built

    yield make
    if scenes:
        unregister_entity("walker1")


def _action(**options: Any) -> WalkStraightAction:
    return WalkStraightAction("walker1", speed_ms=SPEED, **options)


def test_with_no_vehicle_near_it_walks_on_across(scene: Any) -> None:
    s = scene(_Vehicle(CROSSING_S + 130.0))
    action = _action(turn_back_ttc_s=2.0, turn_back_distance_m=10.0)
    s.run(action, 3.0)
    # 6 m at 2 m/s: a metre to the kerb, then 5 m onto the road.
    assert s.t == pytest.approx(START_T + 6.0, abs=0.2)
    assert not s.reversed
    # Past turning back, the walk was settled and the action is over.
    assert action.settled
    assert action.state is ActionState.COMPLETE


def test_a_vehicle_too_close_along_the_road_turns_it_back_to_the_kerb(
    scene: Any,
) -> None:
    s = scene(_Vehicle(CROSSING_S + 30.0))
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=1.0)

    def close_in(scene: _Scene) -> None:
        # Half a metre onto the road, the vehicle is 8 m away.
        if scene.t > KERB_T + 0.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 0.9, close_in)
    assert s.reversed
    # It turned within a tick or two of the vehicle closing in.
    assert KERB_T + 0.3 < s.t < KERB_T + 0.7
    s.run(action, 1.5)
    # Walked back to half a metre behind the kerb, and stands there.
    assert s.walker.speed == 0.0
    assert KERB_T - 0.65 < s.t < KERB_T - 0.45
    assert action.state is ActionState.COMPLETE


def test_it_steps_back_no_further_than_where_it_set_off(scene: Any) -> None:
    # Set off 0.2 m behind the kerb: back there, not half a metre behind it.
    s = scene(_Vehicle(CROSSING_S + 30.0), start_t=KERB_T - 0.2)
    action = _action(turn_back_distance_m=10.0)

    def close_in(scene: _Scene) -> None:
        if scene.t > KERB_T + 0.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 2.5, close_in)
    assert s.reversed
    assert s.walker.speed == 0.0
    assert KERB_T - 0.35 < s.t < KERB_T - 0.15


def test_a_vehicle_closing_within_the_ttc_turns_it_back(scene: Any) -> None:
    # 45 m away at 20 m/s: 1.5 s out after 0.75 s, when the pedestrian is
    # half a metre onto the road.
    s = scene(_Vehicle(CROSSING_S + 45.0, speed=-20.0))
    action = _action(turn_back_ttc_s=1.5)
    s.run(action, 0.7)
    assert not s.reversed
    s.run(action, 0.15)
    assert s.reversed
    s.run(action, 1.0)
    assert s.walker.speed == 0.0
    assert s.t < KERB_T - 0.4
    assert action.state is ActionState.COMPLETE


def test_a_vehicle_driving_away_has_no_ttc(scene: Any) -> None:
    s = scene(_Vehicle(CROSSING_S + 5.0, speed=15.0))
    action = _action(turn_back_ttc_s=3.0)
    s.run(action, 2.0)
    assert not s.reversed
    assert s.t > KERB_T + 2.0


def test_not_on_the_road_yet_it_stays_off_it(scene: Any) -> None:
    s = scene(_Vehicle(CROSSING_S + 8.0))
    action = _action(turn_back_distance_m=10.0)
    s.run(action, 1.0)
    # Stopped a step from where it set off, back no further than that.
    assert s.walker.speed == 0.0
    # (A tick of overshoot: 0.1 m at 2 m/s.)
    assert START_T - 0.15 < s.t < START_T + 0.15
    assert action.state is ActionState.COMPLETE


def test_too_far_onto_the_road_it_keeps_going(scene: Any) -> None:
    s = scene(_Vehicle(CROSSING_S + 30.0))
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=1.0)

    def close_in(scene: _Scene) -> None:
        if scene.t > KERB_T + 1.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 2.5, close_in)
    assert not s.reversed
    assert s.walker.speed == pytest.approx(SPEED)
    assert s.t > KERB_T + 2.5


def test_across_a_road_narrower_than_turn_back_within_it_settles(
    scene: Any,
) -> None:
    # The road is 6 m wide (|t| < 3) and it may turn back within 10 m: it
    # crosses all of it, and off the road on the far side it is past turning
    # back -- not at a new kerb to step back from towards the road (#2847).
    s = scene(_Vehicle(CROSSING_S + 130.0))
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=10.0)

    def close_in(scene: _Scene) -> None:
        # Across, on the far pavement, a vehicle comes close.
        if scene.t > -KERB_T + 0.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 5.0, close_in)
    assert s.t > -KERB_T + 2.0
    assert not s.reversed
    assert s.walker.speed == pytest.approx(SPEED)
    assert action.settled
    assert action.state is ActionState.COMPLETE


class _MedianMap:
    """Two carriageways with a median between them: driving lanes at
    -3 < t < -1.5 and 1.5 < t < 3, the median |t| <= 1.5."""

    def get_waypoint(self, location: Any, project_to_road: bool, lane_type: int) -> Any:
        if project_to_road:
            return None
        t = abs(_t_of(location))
        return object() if MEDIAN_T < t < -KERB_T else None


#: The median's half-width (m), about the reference line.
MEDIAN_T = 1.5


@pytest.mark.parametrize("into", [0.05, 0.1, 0.2, 0.3, 0.5])
def test_on_a_median_with_road_ahead_it_turns_back_to_the_median(
    scene: Any, monkeypatch: pytest.MonkeyPatch, into: float
) -> None:
    # Off the road after the first carriageway, the second lies ahead within
    # turn_back_within_m: the median is a kerb to turn back to, not the far
    # side of the road -- and however little of it the walker has crossed,
    # its step back leaves it on the median, not in the carriageway behind
    # (#2847).
    monkeypatch.setattr(walk_module, "run_carla_map", lambda world: _MedianMap())
    s = scene(_Vehicle(CROSSING_S + 130.0))
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=10.0)

    def close_in(scene: _Scene) -> None:
        if scene.t > -MEDIAN_T + into:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 3.0, close_in)
    # Turned back (at once standing, when it is still where it came onto the
    # median), and stands.
    assert s.walker.speed == 0.0
    assert action.state is ActionState.COMPLETE
    # Stood back on the median, not in the carriageway behind it: no further
    # back than where it came onto it, give or take the tick of overshoot a
    # walk back has (0.1 m at 2 m/s).  Before #2847's set-off point moved to
    # the median, a step back from near its edge stood 0.2-0.45 m into it.
    assert -MEDIAN_T - SPEED * DT < s.t < -MEDIAN_T + into + 0.2


def test_the_probe_for_road_ahead_stops_at_30_m(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A road further ahead than 30 m is another street, whatever
    # turn_back_within_m says.
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=100.0)
    probed: list[float] = []

    def on_road(world: Any, location: Any) -> bool:
        probed.append(math.hypot(location.x, location.y))
        return False

    monkeypatch.setattr(action, "_on_road", on_road)
    assert not action._road_ahead(MagicMock(), carla.Location(0.0, 0.0, 0.0))
    assert max(probed) == pytest.approx(walk_module._AHEAD_MAX_M)


def test_across_both_carriageways_and_the_median_it_settles(
    scene: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(walk_module, "run_carla_map", lambda world: _MedianMap())
    s = scene(_Vehicle(CROSSING_S + 130.0))
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=10.0)

    def close_in(scene: _Scene) -> None:
        if scene.t > -KERB_T + 0.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 5.0, close_in)
    assert not s.reversed
    assert s.walker.speed == pytest.approx(SPEED)
    assert action.settled


def test_a_rerun_crossing_watches_again_from_the_start(scene: Any) -> None:
    # A walk that crossed once and was reset turns back again on its next
    # run: having been on the road is forgotten with the rest of the walk.
    s = scene(_Vehicle(CROSSING_S + 130.0))
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=10.0)
    s.run(action, 5.0)
    assert action.settled
    action.reset()
    assert action._was_on_road is False
    s.walker.location = carla.Location(
        x=_world_at(CROSSING_S, START_T).x,
        y=_world_at(CROSSING_S, START_T).y,
        z=_world_at(CROSSING_S, START_T).z,
    )

    def close_in(scene: _Scene) -> None:
        if scene.t > KERB_T + 0.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 2.0, close_in)
    assert s.reversed
    assert s.walker.speed == 0.0
    assert s.t < KERB_T


def test_a_backend_that_walks_it_is_told_to_walk_it_back(scene: Any) -> None:
    s = scene(_Vehicle(CROSSING_S + 30.0))
    calls: list[tuple[float, Optional[float]]] = []

    class _Backend:
        def walk_straight(
            self, entity: Any, speed_ms: float, yaw_deg: Any = None
        ) -> bool:
            calls.append((speed_ms, yaw_deg))
            yaw = math.radians(s.walker.yaw if yaw_deg is None else yaw_deg)
            s.walker.apply_control(
                carla.WalkerControl(
                    direction=carla.Vector3D(math.cos(yaw), math.sin(yaw), 0.0),
                    speed=speed_ms * walker_speed_scale(),
                )
            )
            return True

    s.entity.set_traffic_backend(_Backend())  # type: ignore[arg-type]
    action = _action(turn_back_distance_m=10.0)

    def close_in(scene: _Scene) -> None:
        if scene.t > KERB_T + 0.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 2.0, close_in)
    assert calls[0] == (SPEED, None)
    assert calls[1] == (SPEED, pytest.approx(s.walker.yaw + 180.0))
    assert calls[-1][0] == 0.0
    assert action.state is ActionState.COMPLETE


def test_a_walk_back_blocked_stands_where_it_is_after_the_stall_time(
    scene: Any,
) -> None:
    """Its steps back get it no nearer (#2487): it stands short of the kerb
    once BACK_STALL_S has passed, and the walk is settled, as a routed
    walker's turn-back is."""
    s = scene(_Vehicle(CROSSING_S + 30.0))
    action = _action(turn_back_distance_m=10.0)
    blocked: list[bool] = []

    def close_in(scene: _Scene) -> None:
        if scene.t > KERB_T + 0.5 and not blocked:
            scene.vehicles[0].s = CROSSING_S + 8.0
        if scene.reversed and not blocked:
            blocked.append(True)
            # Something behind it: the walker no longer moves.
            scene.walker.step = lambda: None  # type: ignore[method-assign]

    s.run(action, 1.0, close_in)
    assert s.reversed
    assert action.state is not ActionState.COMPLETE
    # Still walking back while within the stall time.
    assert s.walker.speed == pytest.approx(SPEED)
    s.run(action, _walker_ai.BACK_STALL_S + 0.2)
    assert s.walker.speed == 0.0
    # Short of the kerb, where it was stopped.
    assert s.t > KERB_T
    assert action.settled
    assert action.state is ActionState.COMPLETE


def test_a_walk_back_that_progresses_slowly_is_not_stalled(scene: Any) -> None:
    """Under the progress step a tick, but over it in a few: not stalled."""
    s = scene(_Vehicle(CROSSING_S + 30.0))
    action = WalkStraightAction("walker1", speed_ms=0.8, turn_back_distance_m=10.0)

    def close_in(scene: _Scene) -> None:
        if scene.t > KERB_T + 0.3:
            scene.vehicles[0].s = CROSSING_S + 8.0

    s.run(action, 4.0, close_in)
    assert s.reversed
    s.run(action, 2.0)
    assert s.walker.speed == 0.0
    # Back behind the kerb, not stopped short of it.
    assert s.t < KERB_T - 0.4
    assert action.state is ActionState.COMPLETE


def test_a_speed_over_the_servers_walker_maximum_is_held_at_it(
    scene: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CARLA 0.10 walks a walker at 2 m/s at most (#2487): 3 m/s asked is
    held at 2, said once, and the walk back is at 2 as well."""
    monkeypatch.setenv(CARLA_REF_ENV, "ue5-dev")
    s = scene(_Vehicle(CROSSING_S + 30.0))
    calls: list[tuple[float, Optional[float]]] = []
    original = s.entity.walk_straight

    def walk_straight(speed_ms: float, yaw_deg: Optional[float] = None) -> None:
        calls.append((speed_ms, yaw_deg))
        original(speed_ms, yaw_deg=yaw_deg)

    s.entity.walk_straight = walk_straight  # type: ignore[method-assign]
    action = WalkStraightAction("walker1", speed_ms=3.0, turn_back_distance_m=10.0)

    def close_in(scene: _Scene) -> None:
        if scene.t > KERB_T + 0.5:
            scene.vehicles[0].s = CROSSING_S + 8.0

    with caplog.at_level(logging.WARNING):
        s.run(action, 2.0, close_in)
    assert calls[0] == (2.0, None)
    assert calls[1][0] == 2.0
    assert calls[-1][0] == 0.0
    held = [r.getMessage() for r in caplog.records if "held at" in r.getMessage()]
    assert len(held) == 1
    assert "3.00" in held[0] and "2.00" in held[0]
    assert action.state is ActionState.COMPLETE


def test_a_speed_the_server_walks_is_not_held(
    scene: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(CARLA_REF_ENV, "1.0")
    s = scene(_Vehicle(CROSSING_S + 130.0))
    action = WalkStraightAction("walker1", speed_ms=3.0)
    with caplog.at_level(logging.WARNING):
        s.run(action, 0.1)
    assert s.walker.speed == pytest.approx(3.0)
    assert not [r for r in caplog.records if "held at" in r.getMessage()]


def test_without_turn_back_options_the_walk_is_over_at_once(scene: Any) -> None:
    s = scene(_Vehicle(CROSSING_S + 2.0))
    action = _action()
    assert not action.turns_back
    s.run(action, 0.15)
    # Commanded once and over, as before: the vehicle right there changes nothing.
    assert action.state is ActionState.COMPLETE
    assert s.walker.speed == pytest.approx(SPEED)
    s.world.get_actors.assert_not_called()


@pytest.mark.parametrize(
    "option", ["turn_back_ttc_s", "turn_back_distance_m", "turn_back_within_m"]
)
def test_a_negative_turn_back_option_is_refused(option: str) -> None:
    with pytest.raises(ValueError, match=f"{option} must be finite and not negative"):
        options: dict[str, Any] = {option: -1.0}
        WalkStraightAction("walker1", **options)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize(
    "option",
    ["speed_ms", "turn_back_ttc_s", "turn_back_distance_m", "turn_back_within_m"],
)
def test_a_non_finite_option_is_refused(option: str, value: float) -> None:
    # #1328: NaN passed `< 0`; a NaN threshold never triggered.  ``None`` is
    # how a threshold is turned off, so infinity is not needed for that.
    with pytest.raises(ValueError, match=f"{option} must be finite"):
        options: dict[str, Any] = {option: value}
        WalkStraightAction("walker1", **options)


class _ParkedVehicle(_Vehicle):
    """A vehicle parked 500 m under the map, as an entity is until its spawn."""

    def get_location(self) -> carla.Location:
        at = super().get_location()
        return carla.Location(x=at.x, y=at.y, z=at.z - 500.0)


def test_a_vehicle_parked_under_the_map_is_no_threat(loaded_map: MapManager) -> None:
    # #853: its lane projection is 2D, so it read as on the road above.
    from autoware_carla_scenario.actions._road_threat import road_threat

    at = _world_at(CROSSING_S, KERB_T + 0.5)
    location = carla.Location(x=at.x, y=at.y, z=at.z)
    world = MagicMock()
    for vehicle, expected in (
        (_Vehicle(CROSSING_S + 8.0), "vehicle 7 8.0 m away along the road"),
        (_ParkedVehicle(CROSSING_S + 8.0), None),
    ):
        world.get_actors.return_value.filter.side_effect = (
            lambda pattern, v=vehicle: [v] if pattern == "vehicle.*" else []
        )
        assert road_threat(world, location, 0.0, 0.0, 10.0, 2.0) == expected


@pytest.mark.parametrize("right_m", [1.45, 1.55, 1.65])
def test_the_band_carla_s_point_query_misses_is_on_the_road_not_the_kerb(
    right_m: float,
) -> None:
    """#2077: on the fixture map, road 101 lane 2 at s = 50, CARLA's point
    query finds no lane 1.45 to 1.65 m right of the lane's centre, next to
    the lane beside it (#1997).  The pedestrian reads that band as
    OffRoadFractionCondition does -- on the road -- so it is not taken for
    the kerb a turn-back would walk to, inside the first lane."""
    carla_map = carla.Map("nishishinjuku", XODR_PATH.read_text())
    waypoint = next(
        w
        for w in carla_map.generate_waypoints(5.0)
        if w.road_id == 101 and w.lane_id == 2 and abs(w.s - 50.0) < 0.01
    )
    t = waypoint.transform
    yaw = math.radians(t.rotation.yaw)
    location = carla.Location(
        x=t.location.x - right_m * math.sin(yaw),
        y=t.location.y + right_m * math.cos(yaw),
        z=t.location.z,
    )
    # The band is there: CARLA's own point query misses it.
    assert (
        carla_map.get_waypoint(
            location, project_to_road=False, lane_type=int(carla.LaneType.Driving)
        )
        is None
    )
    action = _action(turn_back_distance_m=10.0, turn_back_within_m=5.0)
    action._carla_map = carla_map
    world = MagicMock()

    assert action._on_road(world, location)
    assert action._mark_kerb(world, location)
    assert not action._has_kerb


# -- road_threat's work done once a call (#2336) ------------------------------


def _old_road_threat(
    world: Any,
    location: Any,
    walking_x: float,
    walking_y: float,
    distance_m: Optional[float],
    ttc_s: Optional[float],
) -> Optional[str]:
    """road_threat as it was, on the public measures, a vehicle at a time."""
    from autoware_carla_scenario.coordinate.lane_distance import (
        lane_closing_speed,
        lane_separation,
    )

    if distance_m is None and ttc_s is None:
        return None
    target = CarlaWorldPose(x=location.x, y=location.y, z=location.z, yaw=0.0)
    for vehicle in world.get_actors().filter("vehicle.*"):
        at = vehicle.get_location()
        if at.z < -100.0:
            continue
        source = CarlaWorldPose(x=at.x, y=at.y, z=at.z, yaw=0.0)
        separation = lane_separation(source, target)
        if separation is None:
            continue
        if distance_m is not None and separation <= distance_m:
            return f"vehicle {vehicle.id} {separation:.1f} m away along the road"
        if ttc_s is None or separation < 1e-6:
            continue
        driving = vehicle.get_velocity()
        closing = lane_closing_speed(
            source, driving.x, driving.y, target, walking_x, walking_y
        )
        if closing is None or closing < 1e-6:
            continue
        ttc = separation / closing
        if ttc <= ttc_s:
            return f"vehicle {vehicle.id} {ttc:.1f} s away along the road"
    return None


class _Placed:
    """A vehicle anywhere, driving at any velocity."""

    def __init__(self, actor_id: int, at: CarlaWorldPose, vx: float, vy: float) -> None:
        self.id = actor_id
        self._at = carla.Location(x=at.x, y=at.y, z=at.z)
        self._v = carla.Vector3D(vx, vy, 0.0)

    def get_location(self) -> carla.Location:
        return self._at

    def get_velocity(self) -> carla.Vector3D:
        return self._v


def _random_traffic(rng: Any, count: int) -> list[_Placed]:
    vehicles = []
    for i in range(count):
        if rng.random() < 0.7:
            at = _world_at(rng.uniform(0.0, 120.0), rng.uniform(-6.0, 6.0))
        else:
            near = _world_at(CROSSING_S, 0.0)
            at = CarlaWorldPose(
                x=near.x + rng.uniform(-150.0, 150.0),
                y=near.y + rng.uniform(-150.0, 150.0),
                z=near.z,
                yaw=0.0,
            )
        if rng.random() < 0.05:
            at = CarlaWorldPose(x=at.x, y=at.y, z=at.z - 500.0, yaw=0.0)  # parked
        speed = rng.choice([0.0, 0.0, rng.uniform(0.0, 20.0)])
        angle = rng.uniform(-math.pi, math.pi)
        vehicles.append(
            _Placed(100 + i, at, speed * math.cos(angle), speed * math.sin(angle))
        )
    return vehicles


@pytest.mark.parametrize("seed", range(4))
def test_road_threat_answers_as_measuring_each_vehicle_afresh(
    loaded_map: MapManager, seed: int
) -> None:
    """Against the public lane measures, a vehicle at a time, with the
    thresholds right at a vehicle's own separation and time to collision."""
    from autoware_carla_scenario.actions._road_threat import road_threat
    from autoware_carla_scenario.coordinate.lane_distance import lane_separation

    rng = random.Random(seed)
    world = MagicMock()
    for _trial in range(5):
        vehicles = _random_traffic(rng, rng.randrange(0, 8))
        world.get_actors.return_value.filter.side_effect = (
            lambda pattern, v=vehicles: list(v) if pattern == "vehicle.*" else []
        )
        at = _world_at(CROSSING_S + rng.uniform(-5.0, 5.0), rng.uniform(-5.0, -1.0))
        location = carla.Location(x=at.x, y=at.y, z=at.z)
        walking = rng.choice([(0.0, 0.0), (rng.uniform(-2, 2), rng.uniform(-2, 2))])
        # Thresholds at the bound: one vehicle's separation exactly.
        separations = [
            lane_separation(
                CarlaWorldPose(x=v._at.x, y=v._at.y, z=v._at.z, yaw=0.0),
                CarlaWorldPose(x=at.x, y=at.y, z=at.z, yaw=0.0),
            )
            for v in vehicles
        ]
        known = [s for s in separations if s is not None]
        for distance_m in (None, 5.0, rng.choice(known) if known else 1.0):
            for ttc_s in (None, 3.0, 10.0):
                expected = _old_road_threat(
                    world, location, *walking, distance_m, ttc_s
                )
                got = road_threat(world, location, *walking, distance_m, ttc_s)
                assert got == expected, (distance_m, ttc_s)


def test_road_threat_projects_the_pedestrian_once(
    loaded_map: MapManager, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pedestrian is projected once a call, each vehicle once."""
    from autoware_carla_scenario.actions._road_threat import road_threat
    from autoware_carla_scenario.coordinate import lane_distance

    projected: list[Any] = []
    original = lane_distance.to_opendrive

    def counting(pose: Any) -> Any:
        projected.append(pose)
        return original(pose)

    monkeypatch.setattr(lane_distance, "to_opendrive", counting)
    # The pedestrian's way along the road is read on the road it was placed
    # on (#2908), facing the way it walks.
    walking: list[Any] = []
    original_onto = lane_distance.project_onto_road

    def counting_onto(pose: Any, road_id: str) -> Any:
        if pose.yaw != 0.0:
            walking.append(pose)
        return original_onto(pose, road_id)

    monkeypatch.setattr(lane_distance, "project_onto_road", counting_onto)
    # Ten vehicles standing far along the road, none a threat.
    vehicles = [_Placed(i, _world_at(110.0 + i, 0.0), 0.0, 0.0) for i in range(10)]
    world = MagicMock()
    world.get_actors.return_value.filter.side_effect = (
        lambda pattern: list(vehicles) if pattern == "vehicle.*" else []
    )
    at = _world_at(CROSSING_S, KERB_T + 0.5)
    location = carla.Location(x=at.x, y=at.y, z=at.z)
    assert road_threat(world, location, 0.0, 1.0, 5.0, 2.0) is None
    # The pedestrian once, each vehicle once (standing, it needs no second
    # projection for which way it drives), and the pedestrian's way along
    # the road once.
    assert len(projected) == 1 + len(vehicles)
    assert len(walking) == 1
    projected.clear()
    assert _old_road_threat(world, location, 0.0, 1.0, 5.0, 2.0) is None
    assert len(projected) > 3 * len(vehicles)
    # Standing, with no vehicle moving and no distance asked for, nothing
    # can close on it: nothing is projected.
    projected.clear()
    assert road_threat(world, location, 0.0, 0.0, None, 2.0) is None
    assert projected == []


# ---------------------------------------------------------------------------
# A turn-back walk with nothing to watch (#2687)
# ---------------------------------------------------------------------------


class _StandingWalker:
    """A pedestrian entity that takes the walk, with or without an actor."""

    def __init__(self, actor: Optional[Any]) -> None:
        self.actor = actor
        self.speeds: list[float] = []

    def walk_straight(self, speed: float, yaw_deg: Optional[float] = None) -> None:
        self.speeds.append(speed)


@pytest.mark.parametrize(
    "case", ["missing", "no_actor", "no_speed"], ids=lambda case: case
)
def test_a_turn_back_walk_with_nothing_to_watch_holds_one_tick(case: str) -> None:
    """Settled the moment it is commanded -- no walker, no actor, or no
    speed -- it holds the movement for the trigger tick alone, not into the
    next one, where another action commanding the pedestrian conflicted."""
    from autoware_carla_scenario.actions.base import control_holder
    from autoware_carla_scenario.control_domain import ControlDomain
    from autoware_carla_scenario.entity.registry import register_pedestrian_entity

    if case != "missing":
        actor = None if case == "no_actor" else MagicMock()
        register_pedestrian_entity("walker1", _StandingWalker(actor))  # type: ignore[arg-type]
    try:
        speed = 0.0 if case == "no_speed" else SPEED
        action = WalkStraightAction("walker1", speed_ms=speed, turn_back_distance_m=5.0)
        action.tick(None, 0.0)
        for domain in (ControlDomain.LONGITUDINAL, ControlDomain.LATERAL):
            assert control_holder("walker1", domain, 0.0) is not None
            assert control_holder("walker1", domain, DT) is None
        # Its run ends as it did.
        action.tick(None, DT)
        assert action.state is ActionState.END_TRANSITION
        action.tick(None, 2 * DT)
        assert action.state is ActionState.COMPLETE
    finally:
        if case != "missing":
            unregister_entity("walker1")


def test_a_turn_back_walk_that_walks_holds_its_movement_for_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.actions.base import control_holder
    from autoware_carla_scenario.control_domain import ControlDomain
    from autoware_carla_scenario.entity.registry import register_pedestrian_entity

    monkeypatch.setattr(WalkStraightAction, "_on_road", lambda self, w, at: False)
    actor = MagicMock()
    actor.get_transform.return_value = carla.Transform(
        carla.Location(), carla.Rotation()
    )
    register_pedestrian_entity("walker1", _StandingWalker(actor))  # type: ignore[arg-type]
    try:
        action = WalkStraightAction("walker1", speed_ms=SPEED, turn_back_distance_m=5.0)
        action.tick(None, 0.0)
        assert control_holder("walker1", ControlDomain.LATERAL, DT) is not None
    finally:
        unregister_entity("walker1")
