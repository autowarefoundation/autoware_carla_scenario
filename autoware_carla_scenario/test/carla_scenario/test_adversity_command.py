"""Adversarial commands, their planned paths, and how a path is driven (#391).

On the synthetic crossroads of :mod:`._route_maps`: the eastbound W approach
is W_IN2 (x -60..-10, y = -1.75), the outer lane W_OUT_LANE2 at y = -5.25 on
its right, and the straight junction lanelet leads on to E_OUT1 (x 10..60).
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions import _adversarial_execution as execution
from autoware_carla_scenario.adversity import (
    AdversarialCommand,
    AgentFootprint,
    CommandKind,
    PredictedState,
    plan_command,
    predict_command,
)
from autoware_carla_scenario.adversity.command import _LaneWalk, _times
from autoware_carla_scenario.adversity.observation import AgentSnapshot, Scene
from autoware_carla_scenario.adversity.prediction import (
    lane_change_longitudinal_speed,
    predict_distance_velocity,
)
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.trajectory.model import MapPose, TrajectoryFollowingMode

from . import _route_maps as rm

CAR = AgentFootprint(5.0, 2.0)
TWO_STATES = [
    PredictedState(0.0, 0.0, 0.0, 1.0, 0.0),
    PredictedState(1.0, 0.0, 0.0, 1.0, 1.0),
]
INNER = -1.75
OUTER = -5.25


@pytest.fixture(scope="module")
def features() -> MapFeatures:
    lanelet_map = rm.crossroads()
    return MapFeatures(lanelet_map, rm.routing_graph(lanelet_map))


def _seen(
    features: MapFeatures, x: float, y: float = INNER, speed: float = 10.0
) -> Any:
    agent = AgentSnapshot("npc1", x, y, 0.0, speed, 0.0, CAR)
    return Scene(features, [agent], {}).vehicle("npc1")


# -- commands -------------------------------------------------------------------


def test_the_commands() -> None:
    brake = AdversarialCommand.accelerate(-4.0, 2.0)
    assert (brake.kind, brake.acceleration, brake.duration) == (
        CommandKind.ACCELERATION,
        -4.0,
        2.0,
    )
    assert AdversarialCommand.change_lane("left").duration == 1.0
    with pytest.raises(ValueError, match="left or right"):
        AdversarialCommand.change_lane("up")
    with pytest.raises(ValueError, match="two states"):
        AdversarialCommand.follow([PredictedState(0.0, 0.0, 0.0, 0.0, 0.0)])


# -- planning -------------------------------------------------------------------


def test_braking_keeps_to_the_lane(features: MapFeatures) -> None:
    path = plan_command(
        features, _seen(features, -40.0), AdversarialCommand.accelerate(-4.0, 2.0)
    )
    assert len(path) == 21
    assert [p.t for p in path] == pytest.approx([i * 0.1 for i in range(21)])
    # 10 m/s braking at 4 m/s² for 2 s: 2 m/s and 12 m on.
    assert path[-1].speed == pytest.approx(2.0)
    assert (path[-1].x, path[-1].y) == pytest.approx((-28.0, INNER))
    assert all(abs(p.yaw) < 1e-9 for p in path)


def test_the_speed_is_held_at_the_desired_speed(features: MapFeatures) -> None:
    # 50 km/h without a speed limit tag: 10 m/s at 2 m/s² tops out there.
    path = plan_command(
        features, _seen(features, -50.0), AdversarialCommand.accelerate(2.0, 3.0)
    )
    assert max(p.speed for p in path) == pytest.approx(50.0 / 3.6)


def test_the_path_carries_on_past_the_lanelet_end(features: MapFeatures) -> None:
    # From x = -15, 20 m on: through the straight junction lanelet onto E_OUT1.
    path = plan_command(
        features, _seen(features, -15.0), AdversarialCommand.accelerate(0.0, 2.0)
    )
    assert (path[-1].x, path[-1].y) == pytest.approx((5.0, INNER), abs=0.05)


def test_a_lane_change_crosses_within_its_duration(features: MapFeatures) -> None:
    path = plan_command(
        features, _seen(features, -40.0), AdversarialCommand.change_lane("right")
    )
    assert len(path) == 11
    assert (path[0].x, path[0].y) == pytest.approx((-40.0, INNER))
    # The sideways 3.5 m in 1 s comes out of the 10 m/s.
    forward = math.sqrt(10.0**2 - 3.5**2)
    assert (path[-1].x, path[-1].y) == pytest.approx((-40.0 + forward, OUTER))
    # Heading to the right while it crosses.
    assert path[5].yaw < 0.0


def test_a_lane_change_needs_a_lane_there(features: MapFeatures) -> None:
    with pytest.raises(ValueError, match="no lane on the left"):
        plan_command(
            features, _seen(features, -40.0), AdversarialCommand.change_lane("left")
        )


def test_a_vehicle_off_the_lanes_has_no_lane_to_plan_on(features: MapFeatures) -> None:
    with pytest.raises(ValueError, match="off the lanes"):
        plan_command(
            features,
            _seen(features, -40.0, -30.0),
            AdversarialCommand.accelerate(1.0, 1.0),
        )


def test_a_given_path_is_retimed_from_zero(features: MapFeatures) -> None:
    given = [
        PredictedState(0.0, 0.0, 0.0, 1.0, 5.0),
        PredictedState(1.0, 0.0, 0.0, 1.0, 6.0),
    ]
    path = plan_command(
        features, _seen(features, -40.0), AdversarialCommand.follow(given)
    )
    assert [p.t for p in path] == [0.0, 1.0]
    assert [p.x for p in path] == [0.0, 1.0]


# -- planning from the agent's offset (#2382) -------------------------------------

#: Two straight lanes along x 0..100, side by side: the agent's at y = 0, the
#: one on its left at y = 3.5.
TWO_LANES_RIGHT, TWO_LANES_LEFT = 1, 2


@pytest.fixture(scope="module")
def two_lanes() -> MapFeatures:
    builder = rm._Builder()
    builder.lanelet(TWO_LANES_RIGHT, rm._line((0.0, 0.0), (100.0, 0.0)))
    builder.lanelet(TWO_LANES_LEFT, rm._line((0.0, 3.5), (100.0, 3.5)))
    return MapFeatures(builder.map, rm.routing_graph(builder.map))


def _off_centre(features: MapFeatures) -> Any:
    """The agent at (50, 1): 1 m left of its lane's centreline."""
    seen = _seen(features, 50.0, 1.0)
    assert seen.lane is not None and int(seen.lane.lanelet.id) == TWO_LANES_RIGHT
    assert seen.lane.t == pytest.approx(1.0)
    assert seen.left is not None and int(seen.left.lanelet.id) == TWO_LANES_LEFT
    return seen


def test_an_acceleration_holds_the_agent_s_offset(two_lanes: MapFeatures) -> None:
    path = plan_command(
        two_lanes, _off_centre(two_lanes), AdversarialCommand.accelerate(1.0, 2.0)
    )
    # It starts where the agent is, not on the centreline below it.
    assert (path[0].x, path[0].y) == pytest.approx((50.0, 1.0))
    assert all(p.y == pytest.approx(1.0) for p in path)
    # 10 m/s at 1 m/s² for 2 s: 22 m on.
    assert path[-1].x == pytest.approx(72.0)


def test_a_lane_change_starts_from_the_agent_s_offset(two_lanes: MapFeatures) -> None:
    path = plan_command(
        two_lanes, _off_centre(two_lanes), AdversarialCommand.change_lane("left")
    )
    assert (path[0].x, path[0].y) == pytest.approx((50.0, 1.0))
    # It ends on the new lane's centreline, and the 2.5 m it actually crosses
    # in 1 s, not the lanes' 3.5 m, is what comes out of the 10 m/s.
    forward = math.sqrt(10.0**2 - 2.5**2)
    assert (path[-1].x, path[-1].y) == pytest.approx((50.0 + forward, 3.5))
    assert path[5].y == pytest.approx(2.25)


def test_a_lane_change_prediction_starts_from_the_agent_s_offset(
    two_lanes: MapFeatures,
) -> None:
    # NADE's predictions: the same geometry, kept to the new lane once across.
    path = predict_command(
        two_lanes,
        _off_centre(two_lanes),
        AdversarialCommand.change_lane("left"),
        0.1,
        3.0,
    )
    assert (path[0].x, path[0].y) == pytest.approx((50.0, 1.0))
    assert all(p.y == pytest.approx(3.5) for p in path if p.t >= 1.0 - 1e-9)
    held = predict_command(
        two_lanes,
        _off_centre(two_lanes),
        AdversarialCommand.accelerate(0.0, 1.0),
        0.1,
        3.0,
    )
    assert all(p.y == pytest.approx(1.0) for p in held)


def test_a_lane_change_prediction_goes_on_at_the_agent_s_speed_once_across(
    two_lanes: MapFeatures,
) -> None:
    # Only the 1 s crossing is slowed (by its sideways speed, 2.5 m in 1 s);
    # after it, over the rest of the horizon, the agent goes on at 10 m/s
    # along the new lane, the speed every predicted state reports (#2652).
    path = predict_command(
        two_lanes,
        _off_centre(two_lanes),
        AdversarialCommand.change_lane("left"),
        0.5,
        5.0,
    )
    crossing = lane_change_longitudinal_speed(10.0, 2.5, 1.0)
    assert crossing < 10.0
    at = {round(p.t, 6): p for p in path}
    assert at[1.0].x == pytest.approx(50.0 + crossing)
    for t in (1.5, 2.0, 3.0, 5.0):
        assert at[t].x == pytest.approx(50.0 + crossing + 10.0 * (t - 1.0))
        assert at[t].y == pytest.approx(3.5)
    assert all(p.speed == 10.0 for p in path)
    # The plan ends with the crossing: unchanged.
    plan = plan_command(
        two_lanes, _off_centre(two_lanes), AdversarialCommand.change_lane("left")
    )
    assert plan[-1].t == pytest.approx(1.0)
    assert plan[-1].x == pytest.approx(50.0 + crossing)


def _old_accelerate(
    features: MapFeatures, seen: Any, command: AdversarialCommand
) -> list[PredictedState]:
    """ACCELERATION as it was planned before the offset was applied."""
    lane = seen.lane
    times = _times(command.duration, 0.1)
    distances, speeds = predict_distance_velocity(
        seen.agent.speed,
        command.acceleration,
        times,
        max(seen.desired_speed, seen.agent.speed),
    )
    walk = _LaneWalk(features, lane.lanelet, lane.s)
    return [
        PredictedState(*walk.at(d), v, t) for t, d, v in zip(times, distances, speeds)
    ]


def _old_change_lane(
    features: MapFeatures, seen: Any, side: Any, command: AdversarialCommand
) -> list[PredictedState]:
    """LANE_CHANGE as it was planned before the offset was applied."""
    lane = seen.lane
    own = _LaneWalk(features, lane.lanelet, lane.s)
    beside = _LaneWalk(features, side.lanelet, side.s)
    times = _times(command.duration, 0.1)
    xs: list[float] = []
    ys: list[float] = []
    speed = seen.agent.speed
    for i, t in enumerate(times):
        ox, oy, _o = own.at(speed * t)
        nx, ny, _n = beside.at(speed * t)
        if i == 0:
            speed = lane_change_longitudinal_speed(
                seen.agent.speed, math.hypot(nx - ox, ny - oy), command.duration
            )
        f = min(t / command.duration, 1.0)
        xs.append(ox + (nx - ox) * f)
        ys.append(oy + (ny - oy) * f)
    last = len(times) - 1
    return [
        PredictedState(
            xs[i],
            ys[i],
            math.atan2(
                ys[min(i + 1, last)] - ys[max(i - 1, 0)],
                xs[min(i + 1, last)] - xs[max(i - 1, 0)],
            ),
            seen.agent.speed,
            t,
        )
        for i, t in enumerate(times)
    ]


@pytest.mark.parametrize(
    ("x", "y", "side"),
    [(-40.0, INNER, "right"), (-15.0, INNER, "right"), (-12.0, OUTER, "left")],
)
def test_on_the_centreline_the_paths_are_unchanged(
    features: MapFeatures, x: float, y: float, side: str
) -> None:
    """With ``t = 0`` the paths are bit for bit what they were."""
    seen = _seen(features, x, y)
    seen = dataclasses.replace(seen, lane=dataclasses.replace(seen.lane, t=0.0))
    accelerate = AdversarialCommand.accelerate(1.5, 3.0)
    assert plan_command(features, seen, accelerate) == _old_accelerate(
        features, seen, accelerate
    )
    change = AdversarialCommand.change_lane(side)
    beside = seen.left if side == "left" else seen.right
    assert plan_command(features, seen, change) == _old_change_lane(
        features, seen, beside, change
    )


# -- driving --------------------------------------------------------------------


def test_the_vehicle_is_left_moving_for_traffic_to_take_over() -> None:
    run = execution.AdversarialExecution("npc1", TWO_STATES)
    assert run._follow._stop_at_end is False


def test_the_path_becomes_a_timed_trajectory_in_the_map_frame() -> None:
    path = [
        PredictedState(1.0, 2.0, 0.5, 3.0, 4.0),
        PredictedState(2.0, 3.0, 0.6, 3.0, 4.5),
    ]
    trajectory = execution.path_trajectory("cut-in", path)
    assert trajectory.name == "cut-in"
    assert [v.time for v in trajectory.vertices] == [0.0, 0.5]
    assert trajectory.vertices[0].position == MapPose(1.0, 2.0, 0.5)
    # No offset given, or a zero one: the poses are the path's own.
    assert execution.path_trajectory("cut-in", path, 0.0, 0.0) == trajectory


def test_a_box_offset_is_taken_off_each_pose_along_its_heading() -> None:
    # The box's centre 1.3 m ahead of the origin and 0.2 m to its right
    # (#889): each pose is the origin's, the offset turned by the state's yaw.
    path = [
        PredictedState(1.0, 2.0, 0.5, 3.0, 4.0),
        PredictedState(2.0, 3.0, math.pi / 2, 3.0, 4.5),
    ]
    trajectory = execution.path_trajectory("cut-in", path, 1.3, -0.2)
    first, second = (v.position for v in trajectory.vertices)
    assert isinstance(first, MapPose) and isinstance(second, MapPose)
    c, s = math.cos(0.5), math.sin(0.5)
    assert (first.x, first.y) == pytest.approx(
        (1.0 - 1.3 * c - 0.2 * s, 2.0 - 1.3 * s + 0.2 * c)
    )
    assert first.yaw == 0.5
    # Heading north: ahead is +y and right is +x, so the origin is south and
    # west of the centre.
    assert (second.x, second.y) == pytest.approx((2.0 - 0.2, 3.0 - 1.3))


def test_an_execution_drives_the_origin_of_a_box_offset_vehicle() -> None:
    run = execution.AdversarialExecution(
        "npc1",
        [
            PredictedState(-38.7, -1.75, 0.0, 10.0, 0.0),
            PredictedState(-37.7, -1.75, 0.0, 10.0, 0.1),
        ],
        box_ahead=1.3,
    )
    first = run._follow._trajectory.vertices[0].position
    assert isinstance(first, MapPose)
    assert (first.x, first.y) == pytest.approx((-40.0, -1.75))


def test_the_vehicle_is_handed_back_once_the_path_is_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resumed: list[Any] = []
    vehicle = SimpleNamespace(resume_traffic=lambda world: resumed.append(world))
    monkeypatch.setattr(execution, "find_vehicle_entity", lambda name: vehicle)
    path = [
        PredictedState(0.0, 0.0, 0.0, 1.0, 0.0),
        PredictedState(1.0, 0.0, 0.0, 1.0, 1.0),
    ]
    run = execution.AdversarialExecution("npc1", path, TrajectoryFollowingMode.POSITION)
    follow = SimpleNamespace(state=ActionState.RUNNING, label="adversity", ticks=0)

    def tick(world: Any, elapsed: float) -> None:
        follow.ticks += 1

    follow.tick = tick
    run._follow = follow  # type: ignore[assignment]
    world = object()
    run.tick(world, 0.0)
    assert not run.done and resumed == []
    follow.state = ActionState.COMPLETE
    run.tick(world, 0.1)
    assert run.done and resumed == [world]
    run.tick(world, 0.2)  # done: nothing more, and handed back once
    assert follow.ticks == 2 and resumed == [world]


def test_a_pedestrian_is_left_where_the_path_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(execution, "find_vehicle_entity", lambda name: None)
    path = [
        PredictedState(0.0, 0.0, 0.0, 1.0, 0.0),
        PredictedState(1.0, 0.0, 0.0, 1.0, 1.0),
    ]
    run = execution.AdversarialExecution("p1", path)
    run._follow = SimpleNamespace(  # type: ignore[assignment]
        state=ActionState.COMPLETE, label="adversity", tick=lambda world, elapsed: None
    )
    run.tick(object(), 0.0)
    assert run.done


class _Backend:
    """Records what a traffic backend is asked of a background vehicle (#417)."""

    def __init__(self) -> None:
        self.released: list[Any] = []
        self.resumed: list[Any] = []

    def release_actor(self, world: Any, actor: Any) -> None:
        self.released.append(actor)

    def resume_actor(self, world: Any, actor: Any) -> None:
        self.resumed.append(actor)


def test_a_background_vehicle_is_handed_back_to_its_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(execution, "find_vehicle_entity", lambda name: None)
    actor, backend = SimpleNamespace(id=7, is_alive=True), _Backend()
    run = execution.AdversarialExecution(
        "background7",
        TWO_STATES,
        actor=actor,
        backend=backend,  # type: ignore[arg-type]
    )
    assert isinstance(run._follow, execution._ActorFollow)
    run._follow = SimpleNamespace(  # type: ignore[assignment]
        state=ActionState.COMPLETE, label="adversity", tick=lambda world, elapsed: None
    )
    run.tick(object(), 0.0)
    assert run.done and backend.resumed == [actor]


def test_a_background_vehicle_s_actor_is_driven_without_an_entity() -> None:
    from autoware_carla_scenario import CarlaWorldPose, Trajectory, TrajectoryVertex
    from autoware_carla_scenario.conditions import TrajectoryTimeCondition
    from autoware_carla_scenario.entity.registry import find_vehicle_entity

    from .test_routing_trajectory_action import _Actor, _run

    actor, backend = _Actor(), _Backend()
    line = Trajectory(
        "line",
        [
            TrajectoryVertex(
                CarlaWorldPose(0.0, 0.0, 0.0), TrajectoryTimeCondition(0.0)
            ),
            TrajectoryVertex(
                CarlaWorldPose(10.0, 0.0, 0.0), TrajectoryTimeCondition(1.0)
            ),
        ],
    )
    follow = execution._ActorFollow(
        "background7",
        actor,  # type: ignore[arg-type]
        backend,  # type: ignore[arg-type]
        line,
        TrajectoryFollowingMode.POSITION,
        "adversity",
    )
    _run(follow, actor, 0.5)
    assert find_vehicle_entity("background7") is None
    assert backend.released == [actor]  # once, when the run began
    assert actor.x == pytest.approx(5.0, abs=0.6)


def _line_follow(actor: Any, backend: Any, name: str = "background1") -> Any:
    """A FOLLOW run of *actor* along CARLA +x, 10 m in 1 s."""
    from autoware_carla_scenario import CarlaWorldPose, Trajectory, TrajectoryVertex
    from autoware_carla_scenario.conditions import TrajectoryTimeCondition

    line = Trajectory(
        "line",
        [
            TrajectoryVertex(
                CarlaWorldPose(10.0 * i, 0.0, 0.0), TrajectoryTimeCondition(float(i))
            )
            for i in range(3)
        ],
    )
    return execution._ActorFollow(
        name, actor, backend, line, TrajectoryFollowingMode.FOLLOW, "adversity"
    )


def _destroyable_actor(x: float = 0.0) -> Any:
    """The routing tests' fake vehicle, which raises once destroyed, as
    LibCarla's handle does."""
    from .test_routing_trajectory_action import _Actor

    class _Destroyable(_Actor):
        def destroy(self) -> bool:
            self.is_alive = False
            return True

        def get_location(self) -> Any:
            return self.get_transform().location

        def __getattribute__(self, name: str) -> Any:
            if name.startswith("get_") and not object.__getattribute__(
                self, "is_alive"
            ):
                raise RuntimeError("trying to operate on a destroyed actor")
            return object.__getattribute__(self, name)

    return _Destroyable(x=x, speed=10.0)


def test_a_background_vehicle_s_run_ends_when_its_actor_is_destroyed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Destroyed under the run, by whatever took it off the road, the actor
    is not read again (which raises): the run ends, and nothing is handed
    back (#3419)."""
    from .test_routing_trajectory_action import _World

    monkeypatch.setattr(execution, "find_vehicle_entity", lambda name: None)
    actor, backend = _destroyable_actor(), _Backend()
    run = execution.AdversarialExecution(
        "background1",
        TWO_STATES,
        actor=actor,
        backend=backend,  # type: ignore[arg-type]
    )
    run._follow = _line_follow(actor, backend)
    world = _World()
    elapsed = 0.0
    for _ in range(5):
        run.tick(world, elapsed)
        actor.step(0.05, driven=True)
        elapsed += 0.05
    assert backend.released == [actor] and not run.done
    actor.destroy()
    for _ in range(3):
        run.tick(world, elapsed)
        elapsed += 0.05
    assert run.done
    assert backend.resumed == []


def test_a_sink_leaves_a_vehicle_an_adversity_drives_until_it_is_handed_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sink whose region covers a background vehicle NADE drives leaves it
    be -- removing it would leave the adversity driving a destroyed actor --
    and takes it off once it is handed back, if still there (#3419)."""
    import typesafe_carla.carla as carla

    from autoware_carla_scenario import TrafficSinkAction
    from autoware_carla_scenario.traffic.traffic_manager import (
        TrafficManagerBackend,
    )

    from .test_background_traffic_regions import _defaults
    from .test_routing_trajectory_action import _World

    actor = _destroyable_actor()

    class _SpawnWorld:
        def get_blueprint_library(self) -> Any:
            blueprint = SimpleNamespace(has_attribute=lambda name: False)
            return SimpleNamespace(filter=lambda pattern: [blueprint])

        def try_spawn_actor(self, blueprint: Any, transform: Any) -> Any:
            return actor

        def get_map(self) -> Any:
            return SimpleNamespace(
                get_waypoint=lambda location, **kwargs: SimpleNamespace(
                    transform=carla.Transform(location, carla.Rotation())
                )
            )

    monkeypatch.setattr(execution, "find_vehicle_entity", lambda name: None)
    backend = TrafficManagerBackend()
    handle = backend.spawn_background(
        _SpawnWorld(),  # type: ignore[arg-type]
        carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation()),
        speed_kmh=36.0,
    )
    assert handle is not None
    run = execution.AdversarialExecution(
        handle, TWO_STATES, actor=actor, backend=backend
    )
    run._follow = _line_follow(actor, backend, handle)
    sink = TrafficSinkAction(_defaults()["sink"]["constraints"])
    sink._region = SimpleNamespace(  # type: ignore[assignment]
        contains=lambda x, y, z=None: True
    )
    sink.set_traffic_backend(backend)
    world: Any = _World()
    elapsed = 0.0
    for _ in range(5):
        run.tick(world, elapsed)
        actor.step(0.05, driven=True)
        elapsed += 0.05
    assert handle in backend.background_vehicles(world)
    sink.execute(world)
    # The run drives on without raising, the vehicle held: not removed.
    run.tick(world, elapsed)
    assert actor.is_alive and sink.removed == 0 and not run.done
    run.hand_back(world)
    assert backend.released_background(world) == set()
    sink.execute(world)
    assert not actor.is_alive and sink.removed == 1
    assert handle not in backend.background_vehicles(world)
