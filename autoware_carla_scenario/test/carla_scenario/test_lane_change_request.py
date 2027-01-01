"""A lane change asked for at a given place and over a given length, on the
TrafficManager backend: a straight road along +x, the lane to the left at
y = -3.5 (CARLA's world is left-handed)."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from autoware_carla_scenario import LaneChangeAction
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import BaseAction
from autoware_carla_scenario.conditions.base import BaseCondition, ScenarioResult
from autoware_carla_scenario.control_domain import ControlDomain
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.traffic import LaneChangeDirection
from autoware_carla_scenario.traffic.base import NullTrafficBackend
from autoware_carla_scenario.traffic.driven import BackendDriven
from autoware_carla_scenario.traffic.traffic_manager import (
    TrafficManagerBackend,
    _Kept,
)

LANE_WIDTH_M = 3.5
LANE_CHANGE_BOTH = 3
LANE_CHANGE_NONE = 0


class _Vector:
    def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
        self.x = x
        self.y = y
        self.z = 0.0

    def distance(self, other: "_Vector") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


class _Transform:
    def __init__(self, location: _Vector) -> None:
        self.location = location

    def get_forward_vector(self) -> _Vector:
        return _Vector(1.0, 0.0)

    def get_right_vector(self) -> _Vector:
        return _Vector(0.0, 1.0)


class _Box:
    extent = _Vector(2.0, 1.0)


class _Waypoint:
    road_id = 1
    is_junction = False

    def __init__(self, y: float, x: float, lane_change: int, lane_id: int = -1) -> None:
        self.lane_id = lane_id
        self.lane_change = lane_change
        self.transform = _Transform(_Vector(x, y))
        self._x = x

    def get_left_lane(self) -> "_Waypoint":
        return _Waypoint(-LANE_WIDTH_M, self._x, self.lane_change, lane_id=-2)

    def get_right_lane(self) -> None:
        return None


class _Map:
    def __init__(self, lane_change: int) -> None:
        self.lane_change = lane_change

    def get_waypoint(
        self, location: _Vector, project_to_road: bool = True
    ) -> _Waypoint:
        return _Waypoint(0.0, location.x, self.lane_change)


class _Actor:
    bounding_box = _Box()
    is_alive = True

    def __init__(self, actor_id: int, x: float, y: float = 0.0) -> None:
        self.id = actor_id
        self.location = _Vector(x, y)
        self.velocity = _Vector()
        self.attributes = {"role_name": "npc"}

    def get_location(self) -> _Vector:
        return self.location

    def get_transform(self) -> _Transform:
        return _Transform(self.location)

    def get_velocity(self) -> _Vector:
        return self.velocity

    def get_speed_limit(self) -> float:
        return 50.0


class _Actors(list):
    def filter(self, pattern: str) -> "_Actors":
        return self


class _World:
    def __init__(self, actors: list[_Actor], lane_change: int) -> None:
        self.actors = _Actors(actors)
        # A _Map, or a test's own road (_BendMap).
        self.map: Any = _Map(lane_change)

    def get_map(self) -> _Map:
        return self.map

    def get_actors(self) -> _Actors:
        return self.actors


class _TrafficManager:
    def __init__(self) -> None:
        self.auto: list[bool] = []
        self.forced: list[bool] = []
        self.offsets: list[float] = []
        self.speeds: list[float] = []
        self.differences: list[float] = []

    def auto_lane_change(self, actor: Any, enable: bool) -> None:
        self.auto.append(enable)

    def force_lane_change(self, actor: Any, to_right: bool) -> None:
        self.forced.append(to_right)

    def vehicle_lane_offset(self, actor: Any, offset: float) -> None:
        self.offsets.append(offset)

    def set_desired_speed(self, actor: Any, speed: float) -> None:
        self.speeds.append(speed)

    def vehicle_percentage_speed_difference(self, actor: Any, pct: float) -> None:
        self.differences.append(pct)

    def set_path(self, actor: Any, path: list) -> None:
        pass


class _Client:
    def __init__(self, tm: _TrafficManager) -> None:
        self.tm = tm

    def get_trafficmanager(self, port: int) -> _TrafficManager:
        return self.tm


class _Vehicle(BackendDriven):
    def __init__(self, actor: _Actor) -> None:
        self.actor = actor


class _Run:
    def __init__(
        self, lane_change: int = LANE_CHANGE_BOTH, other: Optional[_Actor] = None
    ) -> None:
        self.tm = _TrafficManager()
        self.backend = TrafficManagerBackend()
        self.backend._client = _Client(self.tm)
        self.actor = _Actor(1, 0.0)
        self.entity = _Vehicle(self.actor)
        actors = [self.actor]
        if other is not None:
            actors.append(other)
        self.world = _World(actors, lane_change)

    def ask(self, start_after_m: float, length_m: float) -> None:
        self.backend.change_lane(
            self.entity, self.world, LaneChangeDirection.LEFT, start_after_m, length_m
        )

    def drive_to(self, x: float, y: float = 0.0) -> None:
        self.actor.location = _Vector(x, y)
        self.backend._carry_out_lane_changes(self.world)


class TestStartAfter:
    def test_it_waits_for_the_distance_driven(self) -> None:
        run = _Run()
        run.ask(20.0, 0.0)
        assert run.tm.forced == []
        assert run.entity._lane_change_target is None
        run.drive_to(19.0)
        assert run.tm.forced == []
        run.drive_to(21.0)
        assert run.tm.forced == [False]
        assert run.entity._lane_change_target == (1, -2)

    def test_without_a_length_the_crossing_is_the_traffic_managers(self) -> None:
        run = _Run()
        run.ask(5.0, 0.0)
        run.drive_to(6.0)
        run.drive_to(7.0)
        assert run.tm.offsets == []
        assert run.backend._lane_change_requests == []

    def test_no_options_force_at_once_with_no_offset(self) -> None:
        run = _Run()
        run.ask(0.0, 0.0)
        assert run.tm.forced == [False]
        assert run.tm.offsets == []
        assert run.backend._lane_change_requests == []


class TestOwnLaneChanges:
    def test_they_are_off_from_the_request_to_the_end_of_the_crossing(self) -> None:
        run = _Run()
        run.ask(10.0, 20.0)
        assert run.tm.auto == [False]
        run.drive_to(11.0)
        assert run.tm.auto == [False]
        run.drive_to(40.0)
        assert run.tm.auto == [False, True]

    def test_without_a_length_they_are_back_once_it_is_told(self) -> None:
        run = _Run()
        run.ask(10.0, 0.0)
        run.drive_to(11.0)
        assert run.tm.auto == [False, True]

    def test_no_options_leave_them_alone(self) -> None:
        run = _Run()
        run.ask(0.0, 0.0)
        assert run.tm.auto == []


class _RoutedRun(_Run):
    """A run whose vehicle is kept (as on autopilot) and can be given a route
    along the road, with no map: the route is its points."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__()
        from types import SimpleNamespace  # noqa: PLC0415

        import autoware_carla_scenario.coordinate.map_manager as map_manager  # noqa: PLC0415
        import autoware_carla_scenario.coordinate.transform as transform  # noqa: PLC0415
        import autoware_carla_scenario.traffic.traffic_manager as traffic_manager  # noqa: PLC0415

        monkeypatch.setattr(transform, "to_carla_location", lambda pose: pose)
        monkeypatch.setattr(
            map_manager.MapManager,
            "get_instance",
            staticmethod(
                lambda: SimpleNamespace(
                    lanelet_map=None, routing_graph=None, carla_map=None
                )
            ),
        )
        monkeypatch.setattr(
            traffic_manager, "_clear_of_junctions", lambda m, points: list(points)
        )
        monkeypatch.setattr(traffic_manager, "_in_junction", lambda m, p: False)
        monkeypatch.setattr(traffic_manager, "_at_junction_mouth", lambda m, p: False)
        monkeypatch.setattr(traffic_manager, "_lane_change_marks", lambda path: [])
        self.monkeypatch = monkeypatch
        kept = _Kept(self.actor)
        kept.check_due = 1.0e9  # Never looked at for standing or a dead end.
        self.backend._kept[self.actor.id] = kept

    def route(self, *xs: float) -> None:
        """Give it the route from where it stands through each of *xs*."""
        from types import SimpleNamespace  # noqa: PLC0415

        import autoware_carla_scenario.odd.route_plan as route_plan  # noqa: PLC0415

        here = self.actor.location
        points = [_Vector(here.x, here.y)] + [_Vector(x) for x in xs]
        self.monkeypatch.setattr(route_plan, "route_poses", lambda *a, **k: points)
        self.backend.follow_route(
            self.entity,
            self.world,  # type: ignore[arg-type]
            [SimpleNamespace(), SimpleNamespace()],  # type: ignore[list-item]
        )

    def tick(self) -> None:
        """A backend tick: the route ends where its path is used up."""
        self.backend._keep_scenario_vehicles(self.world, 0.0)  # type: ignore[arg-type]


class TestOwnLaneChangesWithARoute:
    """A route and a crossing each turn the TrafficManager's own lane changes
    off; they come back only once neither holds (#2005)."""

    def test_a_route_used_up_gives_them_back(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _RoutedRun(monkeypatch)
        run.route(10.0, 20.0)
        assert run.tm.auto == [False]
        run.drive_to(10.0)
        run.tick()
        assert run.tm.auto == [False]
        run.drive_to(20.0)
        run.tick()
        assert run.tm.auto == [False, True]
        run.tick()
        assert run.tm.auto == [False, True]

    def test_a_spent_route_leaves_a_later_crossing_locked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _RoutedRun(monkeypatch)
        run.route(10.0, 20.0)
        run.drive_to(10.0)
        run.tick()
        run.drive_to(20.0)
        run.tick()
        assert run.tm.auto == [False, True]
        run.ask(10.0, 20.0)
        assert run.tm.auto == [False, True, False]
        run.tick()
        run.drive_to(31.0)
        run.tick()
        assert run.tm.auto == [False, True, False]
        run.drive_to(60.0)
        run.tick()
        assert run.tm.auto == [False, True, False, True]

    @pytest.mark.parametrize(("start_after_m", "length_m"), [(10.0, 0.0), (0.0, 20.0)])
    def test_a_turn_used_up_leaves_a_crossing_locked(
        self, monkeypatch: pytest.MonkeyPatch, start_after_m: float, length_m: float
    ) -> None:
        """A turn's path, driven to its end, is no route to end."""
        run = _RoutedRun(monkeypatch)
        run.backend._remember_path(run.actor, [_Vector(-10.0), _Vector(0.0)])  # type: ignore[list-item]
        run.tick()
        assert run.backend._kept[1].progress == 2
        run.ask(start_after_m, length_m)
        assert run.tm.auto == [False]
        run.tick()
        assert run.tm.auto == [False]

    def test_the_end_of_a_crossing_leaves_a_later_route_locked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _RoutedRun(monkeypatch)
        run.ask(10.0, 20.0)
        run.route(50.0, 60.0)
        assert run.tm.auto == [False, False]
        run.drive_to(11.0)
        run.drive_to(40.0)
        assert run.backend._lane_change_requests == []
        run.tick()
        assert run.tm.auto == [False, False]
        run.drive_to(50.0)
        run.tick()
        run.drive_to(60.0)
        run.tick()
        assert run.tm.auto == [False, False, True]

    def test_the_end_of_a_route_leaves_a_later_crossing_locked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _RoutedRun(monkeypatch)
        run.route(10.0, 20.0)
        run.drive_to(5.0)
        run.ask(5.0, 30.0)
        assert run.tm.auto == [False]  # Off already.
        run.drive_to(10.0)
        run.tick()
        run.drive_to(20.0)
        run.tick()
        assert run.tm.auto == [False]
        assert run.backend._lane_change_requests != []
        run.drive_to(60.0)
        assert run.tm.auto == [False, True]

    def test_end_route_leaves_a_crossing_locked(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _RoutedRun(monkeypatch)
        run.route(50.0, 60.0)
        run.ask(10.0, 20.0)
        run.backend.end_route(run.entity, run.world)  # type: ignore[arg-type]
        assert run.tm.auto == [False]
        run.drive_to(11.0)
        run.drive_to(40.0)
        assert run.tm.auto == [False, True]


class TestLength:
    def test_the_offset_goes_from_where_it_is_to_nothing(self) -> None:
        run = _Run()
        run.ask(0.0, 40.0)
        # Keeps it where it is, right of the lane it goes to.
        assert run.tm.offsets == [pytest.approx(LANE_WIDTH_M)]
        assert run.tm.forced == [False]
        run.drive_to(20.0, -LANE_WIDTH_M / 2)
        # Half the arc length, as the crow flies from the last tick.
        travelled = math.hypot(20.0, LANE_WIDTH_M / 2)
        expected = LANE_WIDTH_M * 0.5 * (1.0 + math.cos(math.pi * travelled / 40.0))
        assert run.tm.offsets[-1] == pytest.approx(expected)
        run.drive_to(41.0, -LANE_WIDTH_M)
        assert run.tm.offsets[-1] == 0.0
        assert run.backend._lane_change_requests == []

    def test_it_stops_crossing_while_it_stands(self) -> None:
        run = _Run()
        run.ask(0.0, 40.0)
        run.drive_to(20.0, -1.0)
        before = run.tm.offsets[-1]
        run.drive_to(20.0, -1.0)
        assert run.tm.offsets[-1] == pytest.approx(before)

    def test_no_offset_where_the_marking_forbids_it(self) -> None:
        run = _Run(lane_change=LANE_CHANGE_NONE)
        run.ask(0.0, 40.0)
        assert run.tm.offsets == []
        assert run.tm.forced == [False]
        assert run.backend._lane_change_requests == []

    def test_a_crossing_the_traffic_manager_refused_is_given_up(self) -> None:
        run = _Run()
        run.ask(0.0, 40.0)
        # Carried away from the lane it should go to.
        run.drive_to(5.0, 1.0)
        assert run.tm.offsets[-1] == 0.0
        assert run.backend._lane_change_requests == []

    def test_asking_again_replaces_the_request(self) -> None:
        run = _Run()
        run.ask(0.0, 40.0)
        run.ask(100.0, 0.0)
        assert run.tm.offsets[-1] == 0.0
        assert len(run.backend._lane_change_requests) == 1


class _BendWaypoint:
    """A waypoint of a two-lane road bending round a circle: its right vector
    turns with the road."""

    road_id = 1
    is_junction = False

    def __init__(self, bend: "_BendMap", angle: float, lane_id: int) -> None:
        self.bend = bend
        self.angle = angle
        self.lane_id = lane_id
        self.lane_change = bend.lane_change
        radius = bend.radius(lane_id)
        ux, uy = math.cos(angle), math.sin(angle)
        self.transform = _BendTransform(
            _Vector(bend.centre_x + radius * ux, bend.centre_y + radius * uy),
            # To the centre on a bend to the right, away from it on one to
            # the left; forward is right turned back by 90 degrees.
            _Vector(-bend.turn * ux, -bend.turn * uy),
        )

    def get_left_lane(self) -> Optional["_BendWaypoint"]:
        if self.lane_id != -1:
            return None
        return _BendWaypoint(self.bend, self.angle, -2)

    def get_right_lane(self) -> Optional["_BendWaypoint"]:
        if self.lane_id != -2:
            return None
        return _BendWaypoint(self.bend, self.angle, -1)


class _BendTransform(_Transform):
    def __init__(self, location: _Vector, right: _Vector) -> None:
        super().__init__(location)
        self._right = right

    def get_forward_vector(self) -> _Vector:
        return _Vector(-self._right.y, self._right.x)

    def get_right_vector(self) -> _Vector:
        return self._right


class _BendMap:
    """A road from the origin along +x that bends round a circle of *radius_m*:
    to the right, so that the lane to the left is on its outside, or to the
    left, so that it is on its inside."""

    def __init__(self, radius_m: float, outside: bool) -> None:
        self.lane_change = LANE_CHANGE_BOTH
        self.radius_m = radius_m
        # CARLA's world is left-handed: a bend to the right curves to +y.
        self.turn = 1.0 if outside else -1.0
        self.centre_x = 0.0
        self.centre_y = self.turn * radius_m

    def radius(self, lane_id: int) -> float:
        if lane_id == -1:
            return self.radius_m
        return self.radius_m + self.turn * LANE_WIDTH_M

    def get_waypoint(
        self, location: _Vector, project_to_road: bool = True
    ) -> _BendWaypoint:
        dx = location.x - self.centre_x
        dy = location.y - self.centre_y
        lane_id = (
            -1 if abs(math.hypot(dx, dy) - self.radius_m) < LANE_WIDTH_M / 2 else -2
        )
        return _BendWaypoint(self, math.atan2(dy, dx), lane_id)

    def at(self, along_m: float, left_m: float) -> tuple[float, float]:
        """Where *along_m* along the vehicle's lane and *left_m* to its left
        is."""
        angle = math.atan2(-self.centre_y, -self.centre_x)
        angle += self.turn * along_m / self.radius_m
        radius = self.radius_m + self.turn * left_m
        return (
            self.centre_x + radius * math.cos(angle),
            self.centre_y + radius * math.sin(angle),
        )


def _drive_crossing(
    run: _Run, bend: Optional[_BendMap], length_m: float, refused: bool = False
) -> float:
    """Drive *run*'s vehicle along its lane in 0.5 m steps, moved to the left
    as the requested cosine profile says, or, the TrafficManager having
    *refused* the lane change, carried away from it by the lane offset while
    it stays in its own lane; return how far along it was when the request
    ended."""
    if bend is not None:
        run.world.map = bend
    run.ask(0.0, length_m)
    along = 0.0
    while run.backend._lane_change_requests and along < length_m + 10.0:
        along += 0.5
        if refused:
            # Its own lane's centre plus the offset, but no further than its
            # lane's edge.
            left = -min(run.tm.offsets[-1], 0.1 * along, 0.75)
        else:
            progress = min(along / length_m, 1.0)
            left = LANE_WIDTH_M * 0.5 * (1.0 - math.cos(math.pi * progress))
        if bend is None:
            run.drive_to(along, -left)
        else:
            run.drive_to(*bend.at(along, left))
    return along


class TestOnABend:
    """A stretched crossing on a bend runs its length: the road bending is not
    the vehicle drifting the wrong way (#4456)."""

    @pytest.mark.parametrize(
        ("radius_m", "length_m"),
        [(100.0, 60.0), (60.0, 40.0), (150.0, 100.0), (30.0, 40.0)],
    )
    def test_toward_the_outside_it_runs_its_length(
        self, radius_m: float, length_m: float, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = _Run()
        with caplog.at_level(logging.WARNING):
            ended = _drive_crossing(run, _BendMap(radius_m, outside=True), length_m)
        assert ended == pytest.approx(length_m, abs=2.0)
        assert run.tm.offsets[-1] == 0.0
        assert caplog.records == []

    @pytest.mark.parametrize(
        ("radius_m", "length_m"), [(100.0, 60.0), (60.0, 40.0), (30.0, 40.0)]
    )
    def test_toward_the_inside_it_runs_its_length(
        self, radius_m: float, length_m: float, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = _Run()
        with caplog.at_level(logging.WARNING):
            ended = _drive_crossing(run, _BendMap(radius_m, outside=False), length_m)
        assert ended == pytest.approx(length_m, abs=3.0)
        assert caplog.records == []

    def test_on_a_straight_road_it_runs_its_length(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = _Run()
        with caplog.at_level(logging.WARNING):
            ended = _drive_crossing(run, None, 60.0)
        assert ended == pytest.approx(60.0, abs=1.0)
        assert caplog.records == []

    @pytest.mark.parametrize(
        ("turn_deg", "from_m", "to_m"),
        [(20.0, 4.0, 6.0), (30.0, 4.0, 6.0), (60.0, 4.0, 6.0), (90.0, 4.5, 5.0)],
        ids=["20deg-2m", "30deg-2m", "60deg-2m", "90deg-one-tick"],
    )
    @pytest.mark.parametrize("side", [1.0, -1.0], ids=["away", "toward"])
    def test_a_lane_of_another_heading_is_no_drift(
        self,
        turn_deg: float,
        from_m: float,
        to_m: float,
        side: float,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """Where the waypoint found is of a lane overlapping the vehicle's at
        an angle (a merge taper), outside a junction, its frame is not taken:
        driving straight on is no drift across the lane.  Turned *away*, that
        frame reads the vehicle's steps along its lane as away from the lane
        it goes to."""
        run = _Run()
        lane_change = run.world.map.lane_change
        turn = side * math.radians(turn_deg)

        def found(location: _Vector, **kwargs: Any) -> _Waypoint:
            waypoint = _Waypoint(0.0, location.x, lane_change)
            if from_m < location.x <= to_m:
                waypoint.transform = _BendTransform(
                    _Vector(location.x, 0.0),
                    _Vector(math.sin(turn), math.cos(turn)),
                )
            return waypoint

        monkeypatch.setattr(run.world.map, "get_waypoint", found)
        with caplog.at_level(logging.WARNING):
            # Long enough that it has barely started across by then.
            ended = _drive_crossing(run, None, 100.0)
        assert ended == pytest.approx(100.0, abs=1.0)
        assert caplog.records == []

    @pytest.mark.parametrize(
        "bend",
        [None, (60.0, True), (60.0, False), (150.0, True)],
        ids=["straight", "outside", "inside", "gentle-outside"],
    )
    def test_a_refused_one_is_still_given_up(
        self,
        bend: Optional[tuple[float, bool]],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        run = _Run()
        road = None if bend is None else _BendMap(*bend)
        with caplog.at_level(logging.WARNING):
            ended = _drive_crossing(run, road, 40.0, refused=True)
        assert ended <= 15.0
        assert run.tm.offsets[-1] == 0.0
        assert run.backend._lane_change_requests == []
        assert "taken to have refused the lane change" in caplog.text


class TestCancel:
    """A lane change whose action was stopped is dropped (#2430)."""

    def test_one_waiting_for_its_distance_never_starts(self) -> None:
        run = _Run()
        run.ask(20.0, 0.0)
        run.backend.cancel_lane_change(run.entity, run.world)
        assert run.backend._lane_change_requests == []
        # Its own lane changes are given back.
        assert run.tm.auto == [False, True]
        run.drive_to(40.0)
        assert run.tm.forced == []

    def test_one_being_stretched_has_its_offset_taken_off(self) -> None:
        run = _Run()
        run.ask(0.0, 40.0)
        run.drive_to(10.0, -0.5)
        assert run.tm.offsets[-1] != 0.0
        run.backend.cancel_lane_change(run.entity, run.world)
        assert run.tm.offsets[-1] == 0.0
        assert run.backend._lane_change_requests == []
        offsets = len(run.tm.offsets)
        run.drive_to(20.0, -1.0)
        assert len(run.tm.offsets) == offsets

    def test_one_that_is_done_is_left_alone(self) -> None:
        run = _Run()
        run.ask(0.0, 40.0)
        run.drive_to(41.0, -LANE_WIDTH_M)
        calls = (list(run.tm.offsets), list(run.tm.auto), list(run.tm.forced))
        run.backend.cancel_lane_change(run.entity, run.world)
        assert (run.tm.offsets, run.tm.auto, run.tm.forced) == calls

    def test_one_forced_at_once_is_left_alone(self) -> None:
        run = _Run()
        run.ask(0.0, 0.0)
        run.backend.cancel_lane_change(run.entity, run.world)
        assert run.tm.forced == [False]
        assert run.tm.auto == []

    def test_another_vehicle_s_is_kept(self) -> None:
        run = _Run()
        other = _Vehicle(_Actor(2, 0.0, 3.5))
        run.world.actors.append(other.actor)
        run.backend.change_lane(other, run.world, LaneChangeDirection.LEFT, 20.0, 0.0)
        run.ask(20.0, 0.0)
        run.backend.cancel_lane_change(run.entity, run.world)
        assert [r.entity for r in run.backend._lane_change_requests] == [other]

    def test_the_base_backend_does_nothing(self) -> None:
        run = _Run()
        NullTrafficBackend().cancel_lane_change(run.entity, run.world)


class _Never(BaseCondition):
    def __init__(self) -> None:
        super().__init__(label="never")

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        return None


class _TakesTheLane(BaseAction):
    """An action that takes over the vehicle's lateral domain, as a turn does."""

    def __init__(self) -> None:
        super().__init__(label="turn", until=_Never(), overrides=True)

    def _control_claims(self) -> list[tuple[str, ControlDomain]]:
        return [("npc", ControlDomain.LATERAL)]

    def execute(self, world: object) -> None:
        pass


class _Driven(_Vehicle):
    def __init__(self, actor: _Actor, backend: TrafficManagerBackend) -> None:
        super().__init__(actor)
        self._traffic_backend = backend


class TestOverriddenAction:
    """A lane change another action overrides does not happen later (#2430)."""

    def test_its_request_is_cancelled(self) -> None:
        run = _Run()
        entity = _Driven(run.actor, run.backend)
        register_entity("npc", entity)
        try:
            action = LaneChangeAction(
                "npc", LaneChangeDirection.LEFT, start_after_m=40.0, until=_Never()
            )
            action.tick(run.world, 0.0)
            action.tick(run.world, 0.05)
            assert action.state is ActionState.RUNNING
            assert len(run.backend._lane_change_requests) == 1
            _TakesTheLane().tick(run.world, 0.1)
            assert action.state is ActionState.COMPLETE
            assert run.backend._lane_change_requests == []
            run.drive_to(60.0)
            assert run.tm.forced == []
        finally:
            unregister_entity("npc")

    def test_a_missing_entity_is_nothing_to_cancel(self) -> None:
        action = LaneChangeAction("nobody", LaneChangeDirection.LEFT, until=_Never())
        action.tick(None, 0.0)
        action.tick(None, 0.05)
        action._stop_overridden(None, "TurnAction 'turn'")
        assert action.state is ActionState.COMPLETE


class _Flag(BaseCondition):
    """Holds while :attr:`on` is set."""

    def __init__(self) -> None:
        super().__init__(label="flag")
        self.on = False

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        if not self.on:
            return None
        return ScenarioResult(passed=True, message="on", elapsed_seconds=elapsed)


class TestUntilEndsTheRunEarly:
    """A lane change whose *until* ends its run before the vehicle settled
    does not happen later, as an overridden one does not (#2597)."""

    def test_its_request_is_cancelled(self) -> None:
        run = _Run()
        entity = _Driven(run.actor, run.backend)
        register_entity("npc", entity)
        try:
            until = _Flag()
            action = LaneChangeAction(
                "npc", LaneChangeDirection.LEFT, start_after_m=40.0, until=until
            )
            action.tick(run.world, 0.0)
            action.tick(run.world, 0.05)
            assert action.state is ActionState.RUNNING
            assert len(run.backend._lane_change_requests) == 1
            until.on = True
            action.tick(run.world, 0.1)
            assert action.state is ActionState.END_TRANSITION
            assert run.backend._lane_change_requests == []
            run.drive_to(60.0)
            assert run.tm.forced == []
        finally:
            unregister_entity("npc")


class TestWayAhead:
    def test_it_slows_for_one_ahead_in_the_lane_it_leaves(self) -> None:
        run = _Run(other=_Actor(2, 15.0, 0.0))
        run.backend._exact_kmh[1] = 30.0
        run.ask(0.0, 40.0)
        run.drive_to(1.0)
        gap = 14.0 - 2.0 - 2.0 - 3.0
        assert run.tm.speeds[-1] == pytest.approx(
            math.sqrt(2.0 * 3.0 * gap) * 3.6, abs=0.01
        )

    def test_it_slows_for_one_ahead_in_the_lane_it_goes_to(self) -> None:
        run = _Run(other=_Actor(2, 15.0, -LANE_WIDTH_M))
        run.backend._exact_kmh[1] = 30.0
        run.ask(0.0, 40.0)
        run.drive_to(1.0)
        assert len(run.tm.speeds) == 1

    def test_one_in_the_lane_on_the_other_side_is_not_in_the_way(self) -> None:
        run = _Run(other=_Actor(2, 15.0, LANE_WIDTH_M))
        run.backend._exact_kmh[1] = 30.0
        run.ask(0.0, 40.0)
        run.drive_to(1.0)
        assert run.tm.speeds == []

    def test_it_gets_its_speed_back(self) -> None:
        other = _Actor(2, 15.0, 0.0)
        run = _Run(other=other)
        run.backend._exact_kmh[1] = 30.0
        run.ask(0.0, 40.0)
        run.drive_to(1.0)
        other.location = _Vector(200.0, 0.0)
        run.drive_to(2.0)
        assert run.tm.speeds[-1] == 30.0

    @pytest.mark.parametrize("exact", [True, False], ids=["speed", "percentage"])
    def test_it_is_never_sped_up_past_its_hold_to_sight(self, exact: bool) -> None:
        """Held to 20 km/h by what its driver sees (a speed of 50 held to
        20, or 60 % under a 50 km/h road), a car standing 27 m ahead, which
        it could pass the lane at about 39 km/h for, slows it no further and
        never lifts it to that (#2547)."""
        run = _Run(other=_Actor(2, 28.0, 0.0))
        if exact:
            run.backend._exact_kmh[1] = 50.0
            run.backend._held[1] = 20.0
        else:
            run.backend._held[1] = 60.0
        run.ask(0.0, 40.0)
        run.drive_to(1.0)
        assert run.tm.speeds == []
        assert run.backend._own_speed_kmh(run.actor) == pytest.approx(20.0)


class TestAction:
    @pytest.mark.parametrize(
        "kwargs", [{"start_after_m": -1.0}, {"lane_change_length_m": -1.0}]
    )
    def test_a_negative_distance_is_refused(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            LaneChangeAction("npc", LaneChangeDirection.LEFT, **kwargs)

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize("option", ["start_after_m", "lane_change_length_m"])
    def test_a_non_finite_distance_is_refused(self, option: str, value: float) -> None:
        # #2077: NaN passed `< 0` and changed lanes at once; infinity held the
        # lateral domain for the rest of the run.
        with pytest.raises(ValueError, match=f"{option} must be finite"):
            options: dict[str, Any] = {option: value}
            LaneChangeAction("npc", LaneChangeDirection.LEFT, **options)

    @pytest.mark.parametrize("value", [True, False])
    @pytest.mark.parametrize("option", ["start_after_m", "lane_change_length_m"])
    def test_a_boolean_distance_is_refused(self, option: str, value: bool) -> None:
        # True would read as 1 m (#2273).
        with pytest.raises(ValueError, match=rf"{option} .*not {value!r}"):
            options: dict[str, Any] = {option: value}
            LaneChangeAction("npc", LaneChangeDirection.LEFT, **options)

    @pytest.mark.parametrize("option", ["start_after_m", "lane_change_length_m"])
    def test_zero_is_taken(self, option: str) -> None:
        options: dict[str, Any] = {option: 0.0}
        LaneChangeAction("npc", LaneChangeDirection.LEFT, **options)


class _OncomingTransform(_Transform):
    """Facing the other way: its right is the vehicle's left."""

    def get_forward_vector(self) -> _Vector:
        return _Vector(-1.0, 0.0)

    def get_right_vector(self) -> _Vector:
        return _Vector(0.0, -1.0)


class _OncomingWaypoint(_Waypoint):
    """A two-way road: the lane on the left runs the other way."""

    def get_left_lane(self) -> "_Waypoint":
        oncoming = _Waypoint(-LANE_WIDTH_M, self._x, self.lane_change, lane_id=1)
        oncoming.transform = _OncomingTransform(_Vector(self._x, -LANE_WIDTH_M))
        return oncoming


def test_no_lane_change_into_an_oncoming_lane(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The lane on the left runs the other way: there is no lane to change
    into, so no offset swings the vehicle into the oncoming traffic (#2902)."""
    import logging

    run = _Run()
    monkeypatch.setattr(
        run.world.map,
        "get_waypoint",
        lambda location, **kwargs: _OncomingWaypoint(
            location.y, location.x, run.world.map.lane_change
        ),
    )
    with caplog.at_level(logging.WARNING):
        run.ask(0.0, 40.0)
    assert run.entity._lane_change_target is None
    assert run.tm.offsets == []
    assert run.backend._lane_change_requests == []
    assert "no lane left to change into" in caplog.text


def test_a_lane_change_of_no_entity_ends_and_frees_the_lane() -> None:
    """No vehicle to change lane: nothing ever settles, so the run ends rather
    than wait for ever, holding the vehicle's lateral domain for its trigger's
    tick alone; a later lateral action on it does not conflict (#2898)."""
    from autoware_carla_scenario import TurnAction, TurnDirection
    from autoware_carla_scenario.actions.base import control_holder

    action = LaneChangeAction("absent", LaneChangeDirection.LEFT)
    action.tick(None, 0.0)  # type: ignore[arg-type]
    assert control_holder("absent", ControlDomain.LATERAL, 0.0) is not None
    assert control_holder("absent", ControlDomain.LATERAL, 0.05) is None
    action.tick(None, 0.05)  # type: ignore[arg-type]
    assert action.state is ActionState.COMPLETE  # ends on the next tick
    TurnAction("absent", TurnDirection.LEFT).tick(None, 0.2)  # type: ignore[arg-type]


def test_a_repeating_lane_change_waits_on_its_vehicle_again() -> None:
    """A run with no entity dropped the default *until*; the next run puts it
    back, so a vehicle there by then is waited on (#2898)."""
    action = LaneChangeAction("absent", LaneChangeDirection.LEFT, once=False)
    awaits = action._until
    action.tick(None, 0.0)  # type: ignore[arg-type]
    assert action._until is None
    action.reset()
    assert action._until is awaits


def test_a_vehicle_there_by_the_next_run_is_waited_on() -> None:
    """A repeating lane change fired with no vehicle; by its next firing one
    is there, and that run waits on it settling, holding its lane (#2898)."""
    from autoware_carla_scenario.actions.base import control_holder

    run = _Run()
    action = LaneChangeAction(
        "npc", LaneChangeDirection.LEFT, once=False, start_after_m=40.0
    )
    action.tick(run.world, 0.0)
    register_entity("npc", _Driven(run.actor, run.backend))
    try:
        for tick in range(1, 5):
            action.tick(run.world, 0.05 * tick)
        assert len(run.backend._lane_change_requests) == 1
        assert action.state is ActionState.RUNNING
        assert control_holder("npc", ControlDomain.LATERAL, 0.2) is not None
    finally:
        unregister_entity("npc")


def test_a_given_until_is_kept_with_no_entity() -> None:
    """An *until* the scenario gave is its own to end the run on."""
    until = _Never()
    action = LaneChangeAction("absent", LaneChangeDirection.LEFT, until=until)
    action.tick(None, 0.0)  # type: ignore[arg-type]
    assert action._until is until


def _destroyed(actor: _Actor) -> None:
    """Destroy *actor* as CARLA does: the handle stays, says it is no longer
    alive, and reading it fails."""

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("trying to operate on a destroyed actor")

    actor.is_alive = False
    actor.get_location = fail  # type: ignore[method-assign]
    actor.get_transform = fail  # type: ignore[method-assign]
    actor.get_velocity = fail  # type: ignore[method-assign]


class TestDestroyedVehicle:
    """The vehicle's actor was destroyed during the run (a traffic backend
    removed it) while its entity stays registered with the dead handle: there
    is no vehicle to command, rather than a crash on reading it (#4405)."""

    @pytest.mark.parametrize("length_m", [0.0, 40.0])
    def test_a_lane_change_fired_on_it_warns_and_ends(
        self, length_m: float, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        from autoware_carla_scenario.actions.base import control_holder

        run = _Run()
        register_entity("npc", _Driven(run.actor, run.backend))
        try:
            _destroyed(run.actor)
            action = LaneChangeAction(
                "npc", LaneChangeDirection.LEFT, lane_change_length_m=length_m
            )
            with caplog.at_level(logging.WARNING):
                action.tick(run.world, 0.0)
            assert "'npc' is gone" in caplog.text
            assert run.tm.forced == []
            assert run.backend._lane_change_requests == []
            assert control_holder("npc", ControlDomain.LATERAL, 0.05) is None
            action.tick(run.world, 0.05)
            assert action.state is ActionState.COMPLETE
        finally:
            unregister_entity("npc")

    @pytest.mark.parametrize(
        ("start_after_m", "length_m"), [(0.0, 0.0), (0.0, 40.0), (40.0, 0.0)]
    )
    def test_one_destroyed_mid_lane_change_ends_its_run(
        self, start_after_m: float, length_m: float
    ) -> None:
        """It never settles: the run ends rather than hold its lane."""
        from autoware_carla_scenario.actions.base import control_holder

        run = _Run()
        register_entity("npc", _Driven(run.actor, run.backend))
        try:
            action = LaneChangeAction(
                "npc",
                LaneChangeDirection.LEFT,
                start_after_m=start_after_m,
                lane_change_length_m=length_m,
            )
            action.tick(run.world, 0.0)
            assert run.tm.forced == ([] if start_after_m > 0.0 else [False])
            if start_after_m > 0.0:
                # Under way, waiting for its distance.
                action.tick(run.world, 0.05)
                assert action.state is ActionState.RUNNING
            assert control_holder("npc", ControlDomain.LATERAL, 0.1) is not None
            _destroyed(run.actor)

            for tick in range(2, 5):
                run.backend._carry_out_lane_changes(run.world)
                action.tick(run.world, 0.05 * tick)

            assert action.state is ActionState.COMPLETE
            assert control_holder("npc", ControlDomain.LATERAL, 0.25) is None
            assert run.backend._lane_change_requests == []
            assert run.tm.forced == ([] if start_after_m > 0.0 else [False])
        finally:
            unregister_entity("npc")

    def test_a_given_until_ends_it_without_reading_it(self) -> None:
        run = _Run()
        register_entity("npc", _Driven(run.actor, run.backend))
        try:
            until = _Flag()
            action = LaneChangeAction("npc", LaneChangeDirection.LEFT, until=until)
            action.tick(run.world, 0.0)
            action.tick(run.world, 0.05)
            _destroyed(run.actor)
            action.tick(run.world, 0.1)
            assert action.state is ActionState.RUNNING
            until.on = True
            action.tick(run.world, 0.15)
            assert action.state is ActionState.END_TRANSITION
        finally:
            unregister_entity("npc")

    def test_it_has_not_settled(self) -> None:
        run = _Run()
        run.ask(0.0, 0.0)
        _destroyed(run.actor)
        assert run.backend.lane_change_finished(run.entity, run.world) is False

    def test_a_turn_fired_on_it_warns_and_ends(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        from autoware_carla_scenario import TurnAction, TurnDirection

        run = _Run()
        register_entity("npc", _Driven(run.actor, run.backend))
        try:
            _destroyed(run.actor)
            action = TurnAction("npc", TurnDirection.LEFT)
            with caplog.at_level(logging.WARNING):
                action.tick(run.world, 0.0)
                action.tick(run.world, 0.05)
            assert caplog.text.count("TurnAction: entity 'npc' is gone") == 1
            assert action.state is ActionState.COMPLETE
        finally:
            unregister_entity("npc")


class _EmergencyTrafficManager(_TrafficManager):
    def __init__(self) -> None:
        super().__init__()
        self.lights: list[float] = []
        self.signs: list[float] = []

    def ignore_lights_percentage(self, actor: Any, pct: float) -> None:
        self.lights.append(pct)

    def ignore_signs_percentage(self, actor: Any, pct: float) -> None:
        self.signs.append(pct)


class _Ambulance(BackendDriven):
    in_emergency = True

    def __init__(self, actor: _Actor) -> None:
        self.actor = actor


def test_a_vehicle_not_ticked_yet_is_adopted_and_released() -> None:
    """Until the world ticks, a client reads a new actor as not alive
    (``_unticked``).  A vehicle a spawn brings in is adopted and released on
    that tick: it is not taken for one destroyed, so it is still driven as an
    emergency vehicle and kept off autopilot (#4405)."""
    tm = _EmergencyTrafficManager()
    backend = TrafficManagerBackend()
    backend._client = _Client(tm)
    actor = _Actor(42, 0.0)
    actor.is_alive = False
    entity = _Ambulance(actor)

    backend.adopt(entity)
    backend.release(entity, _World([actor], LANE_CHANGE_BOTH))

    assert 42 in backend._emergencies
    assert 42 in backend._released
    assert tm.lights and tm.signs


class TestRefusedLaneChange:
    """A lane change the vehicle refuses -- ``change_lane`` answers ``False``
    -- is never settled: the run ends on the next tick, holding the vehicle's
    lateral domain for its trigger's tick alone, so a later lateral action on
    it does not conflict (#2898)."""

    def test_the_traffic_manager_answers_whether_it_took_the_request(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        run = _Run()
        assert (
            run.backend.change_lane(run.entity, run.world, LaneChangeDirection.LEFT)
            is True
        )
        # Asked for after some driving: taken up, whatever is there then.
        assert (
            run.backend.change_lane(
                run.entity, run.world, LaneChangeDirection.RIGHT, 10.0, 0.0
            )
            is True
        )
        run = _Run()
        assert (
            run.backend.change_lane(run.entity, run.world, LaneChangeDirection.RIGHT)
            is False
        )
        run = _Run()
        monkeypatch.setattr(
            run.world.map,
            "get_waypoint",
            lambda location, **kwargs: _OncomingWaypoint(
                location.y, location.x, run.world.map.lane_change
            ),
        )
        assert (
            run.backend.change_lane(
                run.entity, run.world, LaneChangeDirection.LEFT, 0.0, 40.0
            )
            is False
        )

    def test_no_actor_or_no_traffic_manager_is_refused(self) -> None:
        run = _Run()
        assert (
            run.backend.change_lane(
                _Vehicle(None),  # type: ignore[arg-type]
                run.world,
                LaneChangeDirection.LEFT,
            )
            is False
        )
        assert (
            TrafficManagerBackend().change_lane(
                run.entity, run.world, LaneChangeDirection.LEFT
            )
            is False
        )

    def test_the_none_backend_refuses(self) -> None:
        run = _Run()
        assert (
            NullTrafficBackend().change_lane(
                run.entity, run.world, LaneChangeDirection.LEFT
            )
            is False
        )

    def test_a_driven_vehicle_passes_its_backends_answer_on(self) -> None:
        run = _Run()
        entity = _Driven(run.actor, run.backend)
        assert entity.change_lane(run.world, LaneChangeDirection.LEFT) is True
        assert entity.change_lane(run.world, LaneChangeDirection.RIGHT) is False

    def test_an_ego_driven_by_its_own_stack_refuses(self) -> None:
        from autoware_carla_scenario.entity.externally_driven import (
            ExternallyDrivenEgo,
        )

        assert (
            ExternallyDrivenEgo().change_lane(None, LaneChangeDirection.LEFT)  # type: ignore[arg-type]
            is False
        )

    @pytest.mark.parametrize("backend", ["none", "no_lane", "external"])
    def test_a_refused_lane_change_ends_and_frees_the_lane(
        self, backend: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        from autoware_carla_scenario import LaneChoice
        from autoware_carla_scenario.actions.base import control_holder
        from autoware_carla_scenario.entity.externally_driven import (
            ExternallyDrivenEgo,
        )

        run = _Run()
        entity: Any
        if backend == "external":
            entity = ExternallyDrivenEgo()
        else:
            entity = _Driven(
                run.actor,
                NullTrafficBackend() if backend == "none" else run.backend,  # type: ignore[arg-type]
            )
        direction = (
            LaneChangeDirection.RIGHT
            if backend == "no_lane"
            else LaneChangeDirection.LEFT
        )
        register_entity("npc", entity)
        try:
            action = LaneChangeAction("npc", direction)
            with caplog.at_level(logging.WARNING):
                action.tick(run.world, 0.0)
            assert caplog.text  # the refusal is warned of where it is made
            assert control_holder("npc", ControlDomain.LATERAL, 0.0) is not None
            assert control_holder("npc", ControlDomain.LATERAL, 0.05) is None
            action.tick(run.world, 0.05)
            assert action.state is ActionState.COMPLETE
            # A later lateral action takes the lane without a conflict.
            later = LaneChangeAction("npc", LaneChoice.KEEP)
            later.tick(run.world, 0.2)
            assert later.state is ActionState.START_TRANSITION
        finally:
            unregister_entity("npc")

    def test_an_accepted_lane_change_still_holds_the_lane(self) -> None:
        from autoware_carla_scenario.actions.base import control_holder

        run = _Run()
        register_entity("npc", _Driven(run.actor, run.backend))
        try:
            action = LaneChangeAction(
                "npc", LaneChangeDirection.LEFT, start_after_m=40.0
            )
            for tick in range(5):
                action.tick(run.world, 0.05 * tick)
            assert len(run.backend._lane_change_requests) == 1
            assert action.state is ActionState.RUNNING
            assert control_holder("npc", ControlDomain.LATERAL, 0.25) is not None
        finally:
            unregister_entity("npc")

    def test_an_entity_that_answers_nothing_is_waited_on(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Only ``False`` is a refusal: an entity whose ``change_lane`` returns
        nothing is waited on, as before."""
        from autoware_carla_scenario.actions import lane_change as lane_change_module

        class _Silent:
            def change_lane(self, *args: Any) -> None:
                return None

        silent = _Silent()
        monkeypatch.setattr(lane_change_module, "find_vehicle_entity", lambda _: silent)
        action = LaneChangeAction("npc", LaneChangeDirection.LEFT)
        awaits = action._until
        action.execute(None)  # type: ignore[arg-type]
        assert action._until is awaits

    def test_a_given_until_is_kept_when_refused(self) -> None:
        run = _Run()
        register_entity("npc", _Driven(run.actor, NullTrafficBackend()))  # type: ignore[arg-type]
        try:
            until = _Never()
            action = LaneChangeAction("npc", LaneChangeDirection.LEFT, until=until)
            action.tick(run.world, 0.0)
            assert action._until is until
        finally:
            unregister_entity("npc")


class TestSumoAnswers:
    """The SUMO backend answers whether it took a lane change up (#2898),
    without a SUMO: its TraCI is a stand-in."""

    @staticmethod
    def _backend(monkeypatch: pytest.MonkeyPatch, *, lane: bool = True) -> Any:
        from unittest.mock import MagicMock

        from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
        from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

        backend = SumoTrafficBackend(SumoBackendConfig(scenario_vehicles="sumo"))
        backend._running = True
        backend._traci = MagicMock()
        vehicle = backend._traci.vehicle
        vehicle.getLaneIndex.return_value = 0
        vehicle.getDistance.return_value = 0.0
        vehicle.getLaneChangeMode.return_value = 0
        vehicle.getRoadID.return_value = "e0"
        vehicle.getLaneID.return_value = "e0_0"
        monkeypatch.setattr(backend, "_lane_exists", lambda *args, **kwargs: lane)
        monkeypatch.setattr(backend, "_lane_change_allowed", lambda *args: True)
        return backend

    def test_a_vehicle_it_drives_with_a_lane_that_way_is_taken_up(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = self._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        assert backend.change_lane(entity, None, LaneChangeDirection.LEFT) is True
        backend._traci.vehicle.changeLane.assert_called_once()
        # After some driving: taken up, whatever is there then.
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 10.0, 0.0)
            is True
        )

    def test_no_lane_that_way_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        backend = self._backend(monkeypatch, lane=False)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        assert backend.change_lane(entity, None, LaneChangeDirection.LEFT) is False
        backend._traci.vehicle.changeLane.assert_not_called()
        # Stretched from now on: dropped at once.
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 0.0, 30.0)
            is False
        )
        assert backend._lane_change_requests == {}

    def test_a_mesoscopic_vehicle_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = self._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._meso_entities["m0"] = entity
        assert backend.change_lane(entity, None, LaneChangeDirection.LEFT) is False

    def test_a_vehicle_it_does_not_drive_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = self._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        assert backend.change_lane(entity, None, LaneChangeDirection.LEFT) is False

    def test_a_traci_error_starting_a_stretched_crossing_drops_it(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Refused partway through starting: no request is left to keep
        steering the vehicle across under a later lateral action."""
        backend = self._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        backend._traci.lane.getWidth.side_effect = RuntimeError("connection lost")
        with caplog.at_level(logging.WARNING):
            assert (
                backend.change_lane(entity, None, LaneChangeDirection.LEFT, 0.0, 30.0)
                is False
            )
        assert "could not change lane" in caplog.text
        assert backend._lane_change_requests == {}
        # Its own lane changes were given back.
        assert backend._traci.vehicle.setLaneChangeMode.call_args.args == ("v0", 0)

    @pytest.mark.parametrize("restore_fails", [False, True])
    def test_a_traci_error_mid_crossing_gives_its_own_lane_changes_back(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        restore_fails: bool,
    ) -> None:
        """Refused on a later tick: the request is dropped, and the vehicle
        gets its own lane changes and lateral limits back, not the crossing's
        for the rest of the run.  If SUMO refuses those too (the vehicle gone),
        that is warned of, and the run goes on."""
        backend = self._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        vehicle = backend._traci.vehicle
        vehicle.getLaneChangeMode.return_value = 1621
        vehicle.getMaxSpeedLat.return_value = 1.0
        vehicle.getParameter.return_value = "4.5"
        vehicle.getLateralLanePosition.return_value = 0.0
        backend._traci.lane.getWidth.return_value = 3.5
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 0.0, 30.0)
            is True
        )
        assert "v0" in backend._lane_change_requests
        vehicle.getIDList.return_value = ["v0"]
        vehicle.getLateralLanePosition.side_effect = RuntimeError("refused")
        if restore_fails:
            vehicle.setLaneChangeMode.side_effect = RuntimeError("gone")
        vehicle.setLaneChangeMode.reset_mock()
        vehicle.setMaxSpeedLat.reset_mock()
        vehicle.setParameter.reset_mock()
        with caplog.at_level(logging.WARNING):
            backend._carry_out_lane_changes()
        assert "could not change lane" in caplog.text
        assert backend._lane_change_requests == {}
        assert vehicle.setLaneChangeMode.call_args.args == ("v0", 1621)
        if restore_fails:
            assert "its own lane changes back" in caplog.text
            return
        assert vehicle.setMaxSpeedLat.call_args.args == ("v0", 1.0)
        assert vehicle.setParameter.call_args.args == (
            "v0",
            "laneChangeModel.lcAccelLat",
            "4.5",
        )

    @pytest.mark.parametrize("restore_fails", [False, True])
    def test_a_cancelled_crossing_gives_its_own_lane_changes_back(
        self,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        restore_fails: bool,
    ) -> None:
        backend = self._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        vehicle = backend._traci.vehicle
        vehicle.getLaneChangeMode.return_value = 1621
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 10.0, 30.0)
            is True
        )
        if restore_fails:
            vehicle.setLaneChangeMode.side_effect = RuntimeError("gone")
        with caplog.at_level(logging.INFO):
            backend.cancel_lane_change(entity, None)
        assert backend._lane_change_requests == {}
        assert vehicle.setLaneChangeMode.call_args.args == ("v0", 1621)
        assert ("its own lane changes back" in caplog.text) is restore_fails
        assert ("was cancelled" in caplog.text) is not restore_fails

    def test_a_stretched_crossing_the_marking_forbids_is_refused(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = self._backend(monkeypatch)
        monkeypatch.setattr(backend, "_lane_change_allowed", lambda *args: False)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 0.0, 30.0)
            is False
        )
        assert backend._lane_change_requests == {}

    def test_one_asked_of_sumo_across_a_solid_line_is_taken_up(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """SUMO keeps trying for the change's duration, and may not cross."""
        backend = self._backend(monkeypatch)
        monkeypatch.setattr(backend, "_lane_change_allowed", lambda *args: False)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        with caplog.at_level(logging.WARNING):
            assert backend.change_lane(entity, None, LaneChangeDirection.LEFT) is True
        backend._traci.vehicle.changeLane.assert_called_once()
        assert "may not cross" in caplog.text

    @pytest.mark.parametrize("answer", [True, False])
    def test_a_vehicle_left_to_the_traffic_manager_gets_its_answer(
        self, monkeypatch: pytest.MonkeyPatch, answer: bool
    ) -> None:
        from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
        from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

        backend = SumoTrafficBackend(
            SumoBackendConfig(scenario_vehicles="traffic_manager")
        )
        backend._running = True
        asked: list[Any] = []

        def change_lane(*args: Any) -> bool:
            asked.append(args)
            return answer

        monkeypatch.setattr(backend._tm, "change_lane", change_lane)
        entity = SimpleNamespace(actor=None)
        assert backend.change_lane(entity, None, LaneChangeDirection.LEFT) is answer
        assert len(asked) == 1


class TestDroppedLaneChange:
    """A lane change the backend took up (``change_lane`` answered ``True``)
    and then dropped is never settled: the backend reports it
    (``lane_change_dropped``), and a run on the default *until* ends, freeing
    the vehicle's lateral domain, as a refused one does (#2898)."""

    @staticmethod
    def _ends_and_frees_the_lane(
        action: LaneChangeAction, world: Any, drop: Any, at: float = 0.05
    ) -> None:
        """Tick *action* once it fired, have *drop* drop its lane change, and
        check the run ends and a later lateral action takes the lane."""
        from autoware_carla_scenario import LaneChoice
        from autoware_carla_scenario.actions.base import control_holder

        action.tick(world, at)
        assert action.state is ActionState.RUNNING
        assert control_holder("npc", ControlDomain.LATERAL, at) is not None
        drop()
        action.tick(world, at + 0.05)
        assert action.state is ActionState.END_TRANSITION
        assert control_holder("npc", ControlDomain.LATERAL, at + 0.05) is None
        action.tick(world, at + 0.1)
        assert action.state is ActionState.COMPLETE
        later = LaneChangeAction("npc", LaneChoice.KEEP)
        later.tick(world, at + 0.15)
        assert later.state is ActionState.START_TRANSITION

    def test_the_traffic_manager_drops_one_with_no_lane_when_it_starts(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        run = _Run()
        assert (
            run.backend.change_lane(
                run.entity, run.world, LaneChangeDirection.RIGHT, 10.0, 0.0
            )
            is True
        )
        assert run.backend.lane_change_dropped(run.entity, run.world) is False
        with caplog.at_level(logging.WARNING):
            run.drive_to(11.0)
        assert "no lane right to change into" in caplog.text
        assert run.backend.lane_change_dropped(run.entity, run.world) is True
        # The next request is its own.
        run.ask(10.0, 0.0)
        assert run.backend.lane_change_dropped(run.entity, run.world) is False
        run.drive_to(22.0)
        assert run.backend.lane_change_dropped(run.entity, run.world) is False

    def test_a_stretched_one_with_no_lane_when_it_starts_is_dropped(self) -> None:
        run = _Run()
        assert (
            run.backend.change_lane(
                run.entity, run.world, LaneChangeDirection.RIGHT, 10.0, 30.0
            )
            is True
        )
        run.drive_to(11.0)
        assert run.backend._lane_change_requests == []
        assert run.backend.lane_change_dropped(run.entity, run.world) is True

    def test_the_condition_reports_it_dropped_and_not_settled(self) -> None:
        from autoware_carla_scenario.conditions.lane_change_settled import (
            LaneChangeSettledCondition,
        )

        run = _Run()
        entity = _Driven(run.actor, run.backend)
        register_entity("npc", entity)
        try:
            settled = LaneChangeSettledCondition("npc")
            entity.change_lane(run.world, LaneChangeDirection.RIGHT, 10.0, 0.0)
            assert settled.dropped(run.world) is False
            run.drive_to(11.0)
            assert settled.dropped(run.world) is True
            assert settled.check(run.world, 1.0) is None
            assert LaneChangeSettledCondition("absent").dropped(run.world) is False
        finally:
            unregister_entity("npc")

    def test_a_traffic_manager_one_dropped_ends_and_frees_the_lane(self) -> None:
        run = _Run()
        register_entity("npc", _Driven(run.actor, run.backend))
        try:
            action = LaneChangeAction(
                "npc", LaneChangeDirection.RIGHT, start_after_m=10.0
            )
            action.tick(run.world, 0.0)
            self._ends_and_frees_the_lane(action, run.world, lambda: run.drive_to(11.0))
        finally:
            unregister_entity("npc")

    def test_a_given_until_is_kept_when_dropped(self) -> None:
        run = _Run()
        register_entity("npc", _Driven(run.actor, run.backend))
        try:
            until = _Never()
            action = LaneChangeAction(
                "npc", LaneChangeDirection.RIGHT, start_after_m=10.0, until=until
            )
            action.tick(run.world, 0.0)
            action.tick(run.world, 0.05)
            run.drive_to(11.0)
            action.tick(run.world, 0.1)
            assert action._until is until
            assert action.state is ActionState.RUNNING
        finally:
            unregister_entity("npc")

    def test_a_sumo_one_dropped_as_its_vehicle_jumps_ends_and_frees_the_lane(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        backend = TestSumoAnswers._backend(monkeypatch)
        run = _Run()
        entity = _Driven(run.actor, backend)
        backend._driven["v0"] = entity
        vehicle = backend._traci.vehicle
        vehicle.getIDList.return_value = ["v0"]
        vehicle.getTeleportingIDList.return_value = []
        register_entity("npc", entity)
        try:
            action = LaneChangeAction(
                "npc",
                LaneChangeDirection.LEFT,
                start_after_m=10.0,
                lane_change_length_m=30.0,
            )
            action.tick(run.world, 0.0)
            assert "v0" in backend._lane_change_requests
            assert backend.lane_change_dropped(entity, run.world) is False

            def jump() -> None:
                # Mid-jump in a jam teleport: out of getIDList for the jump.
                vehicle.getIDList.return_value = []
                vehicle.getTeleportingIDList.return_value = ["v0"]
                with caplog.at_level(logging.WARNING):
                    backend._carry_out_lane_changes()
                assert "jumped in a jam teleport" in caplog.text
                assert backend.lane_change_dropped(entity, run.world) is True

            self._ends_and_frees_the_lane(action, run.world, jump)
            # Asked again, it is waited on.
            vehicle.getIDList.return_value = ["v0"]
            assert (
                backend.change_lane(entity, None, LaneChangeDirection.LEFT, 10.0, 0.0)
                is True
            )
            assert backend.lane_change_dropped(entity, run.world) is False
        finally:
            unregister_entity("npc")

    def test_a_sumo_one_with_no_lane_when_it_starts_is_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = TestSumoAnswers._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        backend._traci.vehicle.getIDList.return_value = ["v0"]
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 10.0, 0.0)
            is True
        )
        monkeypatch.setattr(backend, "_lane_exists", lambda *args, **kwargs: False)
        backend._traci.vehicle.getDistance.return_value = 11.0
        backend._carry_out_lane_changes()
        assert backend._lane_change_requests == {}
        assert backend.lane_change_dropped(entity, None) is True

    def test_a_sumo_change_across_a_solid_line_is_not_reported_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """SUMO does not say whether it gave up a ``changeLane``: that lane
        change is waited on, for its *until* or the timeout."""
        backend = TestSumoAnswers._backend(monkeypatch)
        monkeypatch.setattr(backend, "_lane_change_allowed", lambda *args: False)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        assert backend.change_lane(entity, None, LaneChangeDirection.LEFT) is True
        assert backend.lane_change_dropped(entity, None) is False

    def test_a_backend_that_drops_nothing_and_an_entity_that_cannot_tell(
        self,
    ) -> None:
        from autoware_carla_scenario.conditions.lane_change_settled import (
            LaneChangeSettledCondition,
        )

        run = _Run()
        assert NullTrafficBackend().lane_change_dropped(run.entity, run.world) is False
        register_entity("npc", SimpleNamespace(actor=run.actor))  # type: ignore[arg-type]
        try:
            assert LaneChangeSettledCondition("npc").dropped(run.world) is False
        finally:
            unregister_entity("npc")

    def test_a_sumo_crossing_traci_refuses_past_halfway_never_settles(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Dropped on a TraCI error with the vehicle already on its target
        lane: it is dropped and never reads as settled, though nothing steers
        it on across (no state is both)."""
        from unittest.mock import MagicMock

        import sumolib.geomhelper

        backend = TestSumoAnswers._backend(monkeypatch)
        backend._config.lateral_resolution_m = 0.2
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        vehicle = backend._traci.vehicle
        vehicle.getLateralLanePosition.return_value = 0.0
        vehicle.getMaxSpeedLat.return_value = 1.0
        vehicle.getParameter.return_value = "4.5"
        backend._traci.lane.getWidth.return_value = 3.5
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 0.0, 30.0)
            is True
        )
        assert backend._lane_targets["v0"] == 1
        # Past halfway, on lane 1, when TraCI refuses to steer it on.
        vehicle.getIDList.return_value = ["v0"]
        vehicle.getLaneIndex.return_value = 1
        vehicle.getDistance.return_value = 20.0
        vehicle.changeSublane.side_effect = RuntimeError("refused")
        backend._net = MagicMock()
        monkeypatch.setattr(
            sumolib.geomhelper, "distancePointToPolygon", lambda *args: 0.0
        )
        backend._carry_out_lane_changes()
        assert backend.lane_change_dropped(entity, None) is True
        assert "v0" not in backend._lane_targets
        assert backend.lane_change_finished(entity, None) is False

    def test_sumo_answers_for_a_vehicle_it_leaves_to_the_traffic_manager(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend
        from autoware_carla_scenario.traffic.sumo.config import SumoBackendConfig

        backend = SumoTrafficBackend(
            SumoBackendConfig(scenario_vehicles="traffic_manager")
        )
        backend._running = True
        asked: list[Any] = []

        def lane_change_dropped(*args: Any) -> bool:
            asked.append(args)
            return True

        monkeypatch.setattr(backend._tm, "lane_change_dropped", lane_change_dropped)
        entity = SimpleNamespace(actor=None)
        assert backend.lane_change_dropped(entity, None) is True
        assert asked == [(entity, None)]

    def test_a_sumo_vehicle_gone_mesoscopic_reads_its_lane_change_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Off SUMO's road mid-request, now held by the queue model: its lane
        change is dropped, and it is still found to answer for."""
        backend = TestSumoAnswers._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        vehicle = backend._traci.vehicle
        assert (
            backend.change_lane(entity, None, LaneChangeDirection.LEFT, 10.0, 0.0)
            is True
        )
        del backend._driven["v0"]
        backend._meso_entities["v0"] = entity
        vehicle.getIDList.return_value = []
        vehicle.getTeleportingIDList.return_value = []
        backend._carry_out_lane_changes()
        assert backend._lane_change_requests == {}
        assert backend.lane_change_dropped(entity, None) is True

    def test_closing_sumo_forgets_the_dropped_lane_changes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backend = TestSumoAnswers._backend(monkeypatch)
        entity = SimpleNamespace(actor=None)
        backend._driven["v0"] = entity
        backend._lane_changes_dropped.add("v0")
        assert backend.lane_change_dropped(entity, None) is True
        backend.close()
        assert backend._lane_changes_dropped == set()


class TestKeptLaneOffset:
    """A lane offset the vehicle keeps (``RoutingAction`` ``lane_offset_m``):
    acs's positive left, the TrafficManager's positive right."""

    def test_it_is_sent_negated(self) -> None:
        run = _Run()
        run.backend.set_lane_offset(run.entity, run.world, 2.5)
        assert run.tm.offsets == [-2.5]
        run.backend.set_lane_offset(run.entity, run.world, -1.0)
        assert run.tm.offsets == [-2.5, 1.0]

    def test_a_stretched_lane_change_ramps_to_it_and_ends_on_it(self) -> None:
        run = _Run()
        base = 0.5  # left of the centre
        run.backend.set_lane_offset(run.entity, run.world, base)
        # Where it keeps to: 0.5 m left (-y) of its lane's centre.
        run.actor.location = _Vector(0.0, -base)
        run.ask(0.0, 40.0)
        start = LANE_WIDTH_M - base
        assert run.tm.offsets[-1] == pytest.approx(start)
        run.drive_to(20.0, -LANE_WIDTH_M / 2)
        travelled = math.hypot(20.0, LANE_WIDTH_M / 2 - base)
        ramp = 0.5 * (1.0 + math.cos(math.pi * travelled / 40.0))
        assert run.tm.offsets[-1] == pytest.approx(-base + (start + base) * ramp)
        run.drive_to(41.0, -LANE_WIDTH_M - base)
        # On the offset it keeps in its new lane, not on the centre.
        assert run.tm.offsets[-1] == pytest.approx(-base)
        assert run.backend._lane_change_requests == []

    def test_a_cancelled_lane_change_goes_back_to_it(self) -> None:
        run = _Run()
        run.backend.set_lane_offset(run.entity, run.world, 1.0)
        run.ask(0.0, 40.0)
        run.backend.cancel_lane_change(run.entity, run.world)
        assert run.tm.offsets[-1] == pytest.approx(-1.0)

    def test_one_given_mid_crossing_is_where_the_crossing_ends(self) -> None:
        run = _Run()
        run.ask(0.0, 40.0)
        sent = len(run.tm.offsets)
        run.backend.set_lane_offset(run.entity, run.world, 1.0)
        # Not jumped to: the crossing takes the vehicle there.
        assert len(run.tm.offsets) == sent
        run.drive_to(41.0, -LANE_WIDTH_M - 1.0)
        assert run.tm.offsets[-1] == pytest.approx(-1.0)

    def test_one_given_before_a_lane_change_starts_is_where_it_ends(self) -> None:
        """A target lane offset asked with the lane change is not moved to in
        the old lane first: the crossing starts from where the vehicle is and
        ends on it."""
        run = _Run()
        run.ask(10.0, 40.0)
        run.backend.set_lane_offset(run.entity, run.world, 1.0, ending_lane_change=True)
        assert run.tm.offsets == []
        run.drive_to(11.0)
        # Started from where it is, 3.5 m right of the lane it goes to.
        assert run.tm.offsets[-1] == pytest.approx(LANE_WIDTH_M)
        run.drive_to(52.0, -LANE_WIDTH_M - 1.0)
        assert run.tm.offsets[-1] == pytest.approx(-1.0)

    def test_one_given_before_an_unstretched_lane_change_is_kept_after_it(
        self,
    ) -> None:
        run = _Run()
        run.ask(10.0, 0.0)
        run.backend.set_lane_offset(run.entity, run.world, 1.0, ending_lane_change=True)
        assert run.tm.offsets == []
        run.drive_to(11.0)
        assert run.tm.offsets == [pytest.approx(-1.0)]

    def test_any_other_given_while_a_lane_change_waits_is_kept_at_once(
        self,
    ) -> None:
        """A lane_offset action, a route's or a teleport's: at once, not held
        until the lane change waiting on its start_after_m starts."""
        run = _Run()
        run.ask(10.0, 40.0)
        run.backend.set_lane_offset(run.entity, run.world, 1.0)
        assert run.tm.offsets == [pytest.approx(-1.0)]

    def test_it_is_forgotten_with_the_actor_and_the_run(self) -> None:
        run = _Run()
        run.backend.set_lane_offset(run.entity, run.world, 1.0)
        run.backend._forget_actor(run.actor.id)
        assert run.backend._lane_offsets == {}
        run.backend.set_lane_offset(run.entity, run.world, 1.0)
        run.backend.close()
        assert run.backend._lane_offsets == {}

    def test_a_backend_that_cannot_keep_one_says_so_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        backend = NullTrafficBackend()
        entity = _Vehicle(_Actor(1, 0.0))
        world: Any = _World([], LANE_CHANGE_BOTH)
        with caplog.at_level(logging.WARNING):
            backend.set_lane_offset(entity, world, 1.0)
            backend.set_lane_offset(entity, world, 1.0)
        warned = [r for r in caplog.records if "lane's centre" in r.getMessage()]
        assert len(warned) == 1
