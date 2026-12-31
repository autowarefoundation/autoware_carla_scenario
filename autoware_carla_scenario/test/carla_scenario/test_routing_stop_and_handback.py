"""A routing run that ends on its own terms or another action's.

- A ``driver`` route to a goal with ``stop_at_goal`` and no times is paced to
  its goal and stopped there (#1016): the action plans the path itself, on the
  fixture map, rather than end on its first tick.
- A ``follow`` or ``position`` run overridden by another action, or ended
  early by its ``until``, stops the entity it took from its driver and hands
  it back (#1017).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from autoware_carla_scenario import (
    Lanelet2Pose,
    ReferenceContext,
    RoutingAction,
    RoutingMode,
    SetSpeedAction,
    TrajectoryTiming,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions._trajectory_run import TrajectoryRun
from autoware_carla_scenario.conditions import BaseCondition, ScenarioResult
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.entity import registry
from autoware_carla_scenario.entity.registry import (
    register_entity,
    register_pedestrian_entity,
    unregister_entity,
)

from .test_routing_trajectory_action import _DT, _Actor, _Entity, _line, _route, _World

_DATA = Path(__file__).resolve().parents[3] / "data"

#: A straight road lanelet of the fixture map, over 250 m long.
_LANELET = 104


class _At(BaseCondition):
    """Holds from scenario time *t* on."""

    def __init__(self, t: float) -> None:
        super().__init__(label="at")
        self._t = t

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        if elapsed >= self._t - 1e-9:
            return ScenarioResult(True, "", elapsed)
        return None


# ---------------------------------------------------------------------------
# #1016: stop_at_goal on a goal route
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def loaded_map() -> Iterator[MapManager]:
    """The fixture map, loaded once for this module."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager.initialize(_DATA / "nishishinjuku_carla.xodr", _DATA / "nishishinjuku.osm")
    yield manager
    MapManager._instance = saved


class _Car:
    """An autopilot vehicle on the map, which the test moves along its lane."""

    use_autopilot = True

    def __init__(self, x: float, y: float, z: float, yaw: float) -> None:
        self.location = SimpleNamespace(x=x, y=y, z=z)
        self.rotation = SimpleNamespace(yaw=yaw, pitch=0.0, roll=0.0)
        self.routes: list[Lanelet2Pose] = []
        self.speeds: list[float] = []
        self.finishes: list[list[Any]] = []
        self.ended = 0
        self.actor = SimpleNamespace(
            id=7,
            # In the world: not taken for a destroyed actor (#4498).
            is_alive=True,
            get_transform=lambda: SimpleNamespace(
                location=self.location, rotation=self.rotation
            ),
            get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
            get_speed_limit=lambda: 50.0,
        )

    def route_to(
        self, world, goal, *, initial_pose=None, ground_projection=None, waypoints=()
    ):  # noqa: ANN001, ANN201
        self.routes.append(goal)

    def resume_traffic(self, world: Any) -> None:
        pass

    def set_desired_speed(self, world: Any, speed_kmh: float) -> None:
        self.speeds.append(speed_kmh)

    def finish_at(self, world: Any, points: list) -> bool:
        self.finishes.append(points)
        return True

    def end_route(self, world: Any) -> None:
        self.ended += 1


@pytest.fixture
def car(
    loaded_map: MapManager, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[_Car, Any]]:
    """A car standing 10 m into the lanelet, and the lane's centreline."""
    from autoware_carla_scenario.coordinate.transform import to_carla_world

    MapManager._instance = loaded_map
    monkeypatch.setattr(registry, "_VEHICLES", {})
    monkeypatch.setattr(registry, "_PEDESTRIANS", {})
    start = to_carla_world(Lanelet2Pose(_LANELET, 10.0))
    vehicle = _Car(start.x, start.y, start.z, start.yaw)
    register_entity("npc1", vehicle)
    yield vehicle, to_carla_world


def test_a_goal_route_to_stop_at_needs_the_tick_loop(
    car: tuple[_Car, Any],
) -> None:
    goal = Lanelet2Pose(_LANELET, 60.0)
    assert RoutingAction("npc1", goal, stop_at_goal=True).needs_tick_loop
    # Without it, the route is handed to the driver and the run ends.
    assert not RoutingAction("npc1", goal).needs_tick_loop


@pytest.mark.parametrize("speed", [None, 10.0])
def test_a_goal_route_stops_its_vehicle_at_the_goal(
    car: tuple[_Car, Any], speed: Optional[float]
) -> None:
    """Planned on the map, with no pacer handed in: the run goes on until the
    vehicle arrives, which is told no speed there, and only then completes."""
    vehicle, to_carla_world = car
    action = RoutingAction(
        "npc1", Lanelet2Pose(_LANELET, 60.0), speed=speed, stop_at_goal=True
    )
    # Says how long its tick was, which the pacer's smoothing reads.
    world = SimpleNamespace(
        get_snapshot=lambda: SimpleNamespace(
            timestamp=SimpleNamespace(delta_seconds=_DT)
        )
    )
    elapsed = 0.0
    for s in range(10, 46, 5):
        point = to_carla_world(Lanelet2Pose(_LANELET, float(s)))
        vehicle.location.x, vehicle.location.y = point.x, point.y
        action.tick(world, elapsed)
        elapsed += _DT
        assert action.state is not ActionState.COMPLETE, s
    assert vehicle.routes == [Lanelet2Pose(_LANELET, 60.0)]
    assert 0.0 not in vehicle.speeds  # still its driver's (or its given) speed
    at_goal = to_carla_world(Lanelet2Pose(_LANELET, 60.0))
    # The last metres driven by the backend itself, along the lanes to the
    # goal, as a written trajectory's are: stopped there, not braked on from
    # wherever arrival is noticed.
    assert len(vehicle.finishes) == 1
    end = vehicle.finishes[0][-1]
    assert abs(end.x - at_goal.x) < 0.5 and abs(end.y - at_goal.y) < 0.5
    vehicle.location.x, vehicle.location.y = at_goal.x, at_goal.y
    for _ in range(3):
        action.tick(world, elapsed)
        elapsed += _DT
    assert vehicle.speeds[-1] == 0.0
    assert vehicle.ended == 1  # its route ended on arrival (#1100)
    assert action.state is ActionState.COMPLETE


def test_a_route_whose_vehicle_is_destroyed_mid_run_ends(
    car: tuple[_Car, Any], caplog: pytest.LogCaptureFixture
) -> None:
    """The TrafficManager destroyed the vehicle under the run: its handle
    raises nothing, but reads a default snapshot at the origin, and only
    ``is_alive`` says it is gone.  The run ends there, once, rather than
    pace a vehicle that is not there (#4498)."""
    from autoware_carla_scenario.actions.base import control_holder
    from autoware_carla_scenario.control_domain import ControlDomain

    vehicle, to_carla_world = car
    action = RoutingAction(
        "npc1", Lanelet2Pose(_LANELET, 60.0), speed=10.0, stop_at_goal=True
    )
    world: Any = SimpleNamespace(
        get_snapshot=lambda: SimpleNamespace(
            timestamp=SimpleNamespace(delta_seconds=_DT)
        )
    )
    elapsed = 0.0
    for s in (10, 15, 20):
        point = to_carla_world(Lanelet2Pose(_LANELET, float(s)))
        vehicle.location.x, vehicle.location.y = point.x, point.y
        action.tick(world, elapsed)
        elapsed += _DT
    assert action.state is ActionState.RUNNING
    vehicle.actor.is_alive = False
    vehicle.location.x, vehicle.location.y, vehicle.location.z = 0.0, 0.0, 0.0
    sent = len(vehicle.speeds)
    with caplog.at_level("WARNING"):
        for _ in range(3):
            action.tick(world, elapsed)
            elapsed += _DT
    gone = [r for r in caplog.records if "is gone" in r.getMessage()]
    assert len(gone) == 1
    assert len(vehicle.speeds) == sent
    assert action.state is ActionState.COMPLETE
    for domain in (ControlDomain.LONGITUDINAL, ControlDomain.LATERAL):
        assert control_holder("npc1", domain, elapsed) is None


def test_a_goal_route_not_to_stop_at_ends_at_once(car: tuple[_Car, Any]) -> None:
    """Without stop_at_goal, as before: the route is handed over and the run
    ends, with no path planned."""
    vehicle, _ = car
    action = RoutingAction("npc1", Lanelet2Pose(_LANELET, 60.0))
    for i in range(3):
        action.tick(object(), i * _DT)
    assert action._pacer is None
    assert action.state is ActionState.COMPLETE
    assert vehicle.speeds == []


# ---------------------------------------------------------------------------
# #3434: an external stack's ego is watched to its goal, unpaced
# ---------------------------------------------------------------------------


@pytest.fixture
def autoware_ego(
    loaded_map: MapManager,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Iterator[tuple[Any, SimpleNamespace, Any]]:
    """An Autoware ego on a fake bridge (or, parametrized ``"ros2"``, a ROS 2
    ego, which is given no goal), standing 10 m into the lanelet; its
    actor's location; and the lane's centreline."""
    import math

    from autoware_carla_scenario.autoware_bridge import (
        BridgePose,
        FakeAutowareBridge,
    )
    from autoware_carla_scenario.actions.base import reset_control_slots
    from autoware_carla_scenario.coordinate import CarlaWorldPose
    from autoware_carla_scenario.coordinate.transform import to_carla_world
    from autoware_carla_scenario.entity import AutowareEgoEntity
    from autoware_carla_scenario.entity.ros2_entity import Ros2EgoEntity

    MapManager._instance = loaded_map
    monkeypatch.setattr(registry, "_VEHICLES", {})
    monkeypatch.setattr(registry, "_PEDESTRIANS", {})
    monkeypatch.setattr(
        "autoware_carla_scenario.coordinate.snap_to_carla_road",
        lambda pose, world, ground_projection: CarlaWorldPose(
            x=0.0, y=0.0, z=0.0, yaw=0.0
        ),
    )
    monkeypatch.setattr(
        "autoware_carla_scenario.entity.bridged_ego.to_map_frame",
        lambda p: BridgePose.from_yaw(p.x, p.y, p.z, math.radians(p.yaw)),
    )
    reset_control_slots()
    start = to_carla_world(Lanelet2Pose(_LANELET, 10.0))
    location = SimpleNamespace(x=start.x, y=start.y, z=start.z)
    rotation = SimpleNamespace(yaw=start.yaw, pitch=0.0, roll=0.0)
    ego: Any
    if getattr(request, "param", "autoware") == "ros2":
        ego = Ros2EgoEntity()
    else:
        ego = AutowareEgoEntity(None, bridge=FakeAutowareBridge())
    ego._vehicle = SimpleNamespace(  # type: ignore[assignment]
        id=9,
        # In the world: not taken for a destroyed actor (#4498).
        is_alive=True,
        get_transform=lambda: SimpleNamespace(location=location, rotation=rotation),
        get_velocity=lambda: SimpleNamespace(x=0.0, y=0.0, z=0.0),
        get_speed_limit=lambda: 50.0,
    )
    register_entity("Ego", ego)
    yield ego, location, to_carla_world
    reset_control_slots()


def _external_route(**kwargs: Any) -> RoutingAction:
    """stop_at_goal on a goal, or (``trajectory=True``) a route written out,
    its middle waypoint gated on *gate* if given (a timed route)."""
    from autoware_carla_scenario.trajectory.model import Trajectory, TrajectoryVertex

    gate = kwargs.pop("gate", None)
    if kwargs.pop("trajectory", False) or gate is not None:
        vertices = [
            TrajectoryVertex(Lanelet2Pose(_LANELET, 10.0)),
            TrajectoryVertex(Lanelet2Pose(_LANELET, 40.0), gate),
            TrajectoryVertex(Lanelet2Pose(_LANELET, 70.0)),
        ]
        return RoutingAction("Ego", trajectory=Trajectory("r", vertices), **kwargs)
    return RoutingAction(
        "Ego", Lanelet2Pose(_LANELET, 70.0), stop_at_goal=True, **kwargs
    )


@pytest.mark.parametrize(
    ("autoware_ego", "how"),
    [
        ("autoware", {}),
        ("autoware", {"trajectory": True}),
        ("autoware", {"gate": _At(1e9)}),
        ("ros2", {}),
        ("ros2", {"trajectory": True}),
    ],
    indirect=["autoware_ego"],
)
def test_an_external_stack_s_ego_runs_until_it_arrives(
    autoware_ego: tuple[Any, SimpleNamespace, Any],
    how: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Handed its route, an externally driven ego to stop at its goal, or on
    a route written out (timed or not), keeps the run going until it is
    within the arrival tolerance of the route's end (#3434), sent no speed
    on the way.  A ROS 2 ego is given no goal, and is watched all the same."""
    ego, location, to_carla_world = autoware_ego
    action = _external_route(**dict(how))
    assert action.needs_tick_loop
    elapsed = 0.0
    with caplog.at_level("WARNING"):
        for s in range(10, 67, 4):
            point = to_carla_world(Lanelet2Pose(_LANELET, float(s)))
            location.x, location.y = point.x, point.y
            action.tick(object(), elapsed)
            elapsed += _DT
            assert action.state is not ActionState.COMPLETE, s
    assert action.state is ActionState.RUNNING
    if hasattr(ego, "handshake"):
        assert ego.handshake._goal_pose is not None  # handed its route
    # Nothing refused: no speed, no TrafficManager route, no finish_at.
    assert "not driven by the TrafficManager" not in caplog.text
    timed = "gate" in how
    assert caplog.text.count("cannot be met") == (1 if timed else 0)
    at_end = to_carla_world(Lanelet2Pose(_LANELET, 69.5))
    location.x, location.y = at_end.x, at_end.y
    for _ in range(3):
        action.tick(object(), elapsed)
        elapsed += _DT
    assert action.state is ActionState.COMPLETE


def test_an_external_stack_s_ego_gone_ends_its_run(
    autoware_ego: tuple[Any, SimpleNamespace, Any],
) -> None:
    """An ego whose actor is gone is not waited for for ever."""
    ego, _, _ = autoware_ego
    action = _external_route()
    action.tick(object(), 0.0)
    action.tick(object(), _DT)
    assert action.state is ActionState.RUNNING
    ego._vehicle = None
    for i in range(2, 5):
        action.tick(object(), i * _DT)
    assert action.state is ActionState.COMPLETE


def test_an_external_stack_s_ego_re_routed_ends_the_first_run(
    autoware_ego: tuple[Any, SimpleNamespace, Any],
) -> None:
    """A new route overriding the one watched (as it must: both hold the
    ego's movement) ends that run, and is watched from there itself."""
    first = _external_route()
    first.tick(object(), 0.0)
    first.tick(object(), _DT)
    assert first.state is ActionState.RUNNING
    second = _external_route(overrides=True)
    second.tick(object(), 2 * _DT)
    first.tick(object(), 2 * _DT)
    assert first.state is ActionState.COMPLETE
    second.tick(object(), 3 * _DT)
    assert second.state is ActionState.RUNNING


def test_an_external_stack_s_ego_whose_route_cannot_be_planned_ends_at_once(
    autoware_ego: tuple[Any, SimpleNamespace, Any],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """With no path to watch it along, the run ends, and says why."""
    from autoware_carla_scenario.odd import route_plan

    def _no_route(*args: Any, **kwargs: Any) -> Any:
        raise route_plan.RouteError("no route")

    monkeypatch.setattr(route_plan, "route_poses", _no_route)
    action = _external_route()
    with caplog.at_level("WARNING"):
        for i in range(3):
            action.tick(object(), i * _DT)
    assert action.state is ActionState.COMPLETE
    assert caplog.text.count("cannot be watched along its route") == 1
    assert "nor stopped at its goal" not in caplog.text


def test_an_external_stack_s_ego_is_watched_again_after_a_reset(
    autoware_ego: tuple[Any, SimpleNamespace, Any],
) -> None:
    """A retried scenario's run is watched afresh, not ended at once."""
    _, location, to_carla_world = autoware_ego
    action = _external_route()
    at_end = to_carla_world(Lanelet2Pose(_LANELET, 70.0))
    start = to_carla_world(Lanelet2Pose(_LANELET, 10.0))
    for attempt in range(2):
        location.x, location.y = start.x, start.y
        for i in range(3):
            action.tick(object(), i * _DT)
        assert action.state is ActionState.RUNNING, attempt
        location.x, location.y = at_end.x, at_end.y
        for i in range(3, 6):
            action.tick(object(), i * _DT)
        assert action.state is ActionState.COMPLETE, attempt
        action.reset()


def test_an_external_stack_s_ego_given_a_plain_goal_ends_at_once(
    autoware_ego: tuple[Any, SimpleNamespace, Any],
) -> None:
    """Without stop_at_goal, as before: handed over, and the run ends."""
    action = RoutingAction("Ego", Lanelet2Pose(_LANELET, 70.0))
    assert not action.needs_tick_loop
    for i in range(3):
        action.tick(object(), i * _DT)
    assert action._pacer is None
    assert action.state is ActionState.COMPLETE


# ---------------------------------------------------------------------------
# #1017: an overridden follow/position run hands its entity back
# ---------------------------------------------------------------------------


class _Handed(_Entity):
    """A vehicle that counts the hand-backs and the speeds it is told."""

    def __init__(self, actor: _Actor) -> None:
        super().__init__(actor)
        self.resumed = 0
        self.speeds: list[float] = []

    def resume_traffic(self, world: Any) -> None:
        self.resumed += 1

    def set_desired_speed(self, world: Any, kmh: float) -> None:
        self.speeds.append(kmh)


@pytest.fixture
def handed() -> Iterator[_Handed]:
    from autoware_carla_scenario.actions.base import reset_control_slots

    reset_control_slots()
    vehicle = _Handed(_Actor(speed=8.0))
    register_entity("npc1", vehicle)
    yield vehicle
    unregister_entity("npc1")
    reset_control_slots()


def _override(action: TrajectoryRun, actor: _Actor, *, driven: bool) -> SetSpeedAction:
    """Run *action* and, from 2 s on, a SetSpeedAction that overrides it."""
    brake = SetSpeedAction("npc1", 0.0, condition=_At(2.0), overrides=True)
    world, t = _World(), 0.0
    while t < 4.0 - 1e-9:
        action.tick(world, t)
        brake.tick(world, t)
        actor.step(_DT, driven=driven)
        t += _DT
    return brake


@pytest.mark.parametrize(
    ("mode", "timing"),
    [(RoutingMode.FOLLOW, None), (RoutingMode.POSITION, TrajectoryTiming())],
)
def test_an_overridden_run_hands_its_vehicle_back_stopped(
    handed: _Handed, mode: RoutingMode, timing: Optional[TrajectoryTiming]
) -> None:
    trajectory = _line(length=400.0, duration=None if timing is None else 50.0)
    action = _route("npc1", trajectory, timing, mode=mode)
    _override(action, handed.actor, driven=mode is RoutingMode.FOLLOW)
    assert handed.released == 1
    assert handed.resumed == 1
    assert action.state is ActionState.COMPLETE
    assert handed.actor.control.throttle == 0.0
    assert handed.actor.control.brake == 1.0
    assert handed.speeds == [0.0]  # the overriding action's, to the backend


def test_a_run_ending_on_its_own_keeps_its_vehicle(handed: _Handed) -> None:
    """Arrival is no override: the vehicle stays stopped where it ends."""
    action = _route("npc1", _line(length=10.0, duration=1.0), TrajectoryTiming())
    world, t = _World(), 0.0
    while t < 2.0:
        action.tick(world, t)
        t += _DT
    assert action.state is ActionState.COMPLETE
    assert handed.resumed == 0


@pytest.mark.parametrize(
    ("mode", "timing"),
    [(RoutingMode.FOLLOW, None), (RoutingMode.POSITION, TrajectoryTiming())],
)
def test_a_run_its_until_ends_early_hands_its_vehicle_back_stopped(
    handed: _Handed, mode: RoutingMode, timing: Optional[TrajectoryTiming]
) -> None:
    """OpenSCENARIO's stop transition, as an override is: not left released
    on the follower's last pedals."""
    trajectory = _line(length=400.0, duration=None if timing is None else 50.0)
    action = _route("npc1", trajectory, timing, mode=mode, until=_At(2.0))
    world, t = _World(), 0.0
    while t < 3.0 - 1e-9:
        action.tick(world, t)
        handed.actor.step(_DT, driven=mode is RoutingMode.FOLLOW)
        t += _DT
    assert action.state is ActionState.COMPLETE
    assert handed.released == 1
    assert handed.resumed == 1
    assert handed.actor.control.throttle == 0.0
    assert handed.actor.control.brake == 1.0


def test_a_run_its_until_ends_after_arrival_keeps_its_vehicle(
    handed: _Handed,
) -> None:
    """Held at the end until *until* holds, as on arrival: not handed back."""
    trajectory = _line(length=10.0, duration=1.0)
    action = _route("npc1", trajectory, TrajectoryTiming(), until=_At(2.0))
    world, t = _World(), 0.0
    while t < 3.0:
        action.tick(world, t)
        t += _DT
    assert action.state is ActionState.COMPLETE
    assert handed.resumed == 0


def test_an_overridden_hidden_vehicle_is_left_parked() -> None:
    """An actor hidden under the map is left there (#1013)."""
    from autoware_carla_scenario.actions.base import reset_control_slots

    reset_control_slots()
    vehicle = _Handed(_Actor())
    register_entity("npc1", vehicle)
    try:
        trajectory = _line(length=40.0, duration=2.0)
        action = TrajectoryRun(
            "npc1",
            trajectory,
            TrajectoryTiming(ReferenceContext.ABSOLUTE, offset=5.0),
            hidden_outside_trajectory=True,
        )
        # Its clock starts at 5 s on the scenario's: hidden before then.
        _override(action, vehicle.actor, driven=False)
    finally:
        unregister_entity("npc1")
        reset_control_slots()
    assert vehicle.actor.physics is False
    assert vehicle.resumed == 0


class _Walker:
    """A pedestrian the registry knows as one, released and never resumed."""

    def __init__(self, actor: _Actor) -> None:
        self.actor = actor
        self.use_autopilot = True
        self.released = 0

    def release_from_traffic(self, world: Any) -> None:
        self.released += 1


def test_an_overridden_walker_is_stood_still() -> None:
    from autoware_carla_scenario.actions.base import reset_control_slots

    reset_control_slots()
    walker = _Walker(_Actor(speed=1.4, type_id="walker.pedestrian.0001"))
    register_pedestrian_entity("npc1", walker)  # type: ignore[arg-type]
    try:
        action = _route(
            "npc1", _line(length=40.0, duration=None), mode=RoutingMode.FOLLOW
        )
        world, t = _World(), 0.0
        while t < 1.0:
            action.tick(world, t)
            t += _DT
        assert walker.actor.walker_controls[-1].speed > 0.0
        action._stop_overridden(world, "test")
    finally:
        unregister_entity("npc1")
        reset_control_slots()
    assert walker.released == 1
    assert walker.actor.walker_controls[-1].speed == 0.0
