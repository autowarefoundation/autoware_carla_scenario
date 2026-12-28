"""Adversarial commands, their planned paths, and how a path is driven (#391).

On the synthetic crossroads of :mod:`._route_maps`: the eastbound W approach
is W_IN2 (x -60..-10, y = -1.75), the outer lane W_OUT_LANE2 at y = -5.25 on
its right, and the straight junction lanelet leads on to E_OUT1 (x 10..60).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import lanelet2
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
from autoware_carla_scenario.adversity.command import (
    _crossing_speed,
    _LaneWalk,
    _times,
)
from autoware_carla_scenario.adversity.observation import AgentSnapshot, Scene
from autoware_carla_scenario.adversity.prediction import (
    lane_change_longitudinal_speed,
    predict_distance_velocity,
)
from autoware_carla_scenario.coordinate.map_manager import build_routing_graph
from autoware_carla_scenario.coordinate.projection import load_lanelet2
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.trajectory.model import MapPose, TrajectoryFollowingMode
from autoware_carla_scenario.trajectory.relative_lane import (
    _centreline,
    _heading_at,
    _point_at,
)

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


# -- the lane beside where the lanes are cut elsewhere (#4354) -------------------

#: The nishishinjuku fixture map, kept at the repository root.
_OSM = Path(__file__).resolve().parents[3] / "data" / "nishishinjuku.osm"


@pytest.fixture(scope="module")
def fixture_map() -> MapFeatures:
    lanelet_map, _, _ = load_lanelet2(_OSM, lanelet2.io.Origin(35.68855, 139.69142))
    graph = build_routing_graph(
        lanelet_map, lanelet2.traffic_rules.Participants.Vehicle
    )
    return MapFeatures(lanelet_map, graph)


def _on(features: MapFeatures, name: str, lanelet_id: int, s: float) -> AgentSnapshot:
    """A car at 10 m/s *s* metres along lanelet *lanelet_id*, along it."""
    points = _centreline(features.map.laneletLayer[lanelet_id])
    x, y = _point_at(points, s)
    return AgentSnapshot(name, x, y, _heading_at(points, s), 10.0, 0.0, CAR)


def _forward(agent: AgentSnapshot, path: list[PredictedState]) -> list[float]:
    """How far each state of *path* is ahead of *agent*, along its heading."""
    c, s = math.cos(agent.yaw), math.sin(agent.yaw)
    return [(p.x - agent.x) * c + (p.y - agent.y) * s for p in path]


class TestTheLaneBesideWhereTheLanesAreCutElsewhere:
    """141's right neighbour in the routing graph is 142, which ends about
    7.3 m before 141 does, 146 following it.  The lane beside is read on its
    lanelet abreast of the agent, as ``shift_lanes`` steps (#3430); it was
    clamped onto 142's end, and the crossing planned from there went
    backwards (#4354)."""

    def test_past_the_neighbour_s_end_the_lane_beside_is_its_successor(
        self, fixture_map: MapFeatures
    ) -> None:
        layer = fixture_map.map.laneletLayer
        neighbour = fixture_map.neighbour(layer[141], "right")
        assert neighbour is not None and int(neighbour.id) == 142
        assert [int(ll.id) for ll in fixture_map.following(layer[142])] == [146]
        agent = _on(fixture_map, "npc1", 141, 95.0)
        seen = Scene(fixture_map, [agent], {}).vehicle("npc1")
        assert seen.right is not None
        assert int(seen.right.lanelet.id) == 146
        assert seen.right.s == pytest.approx(7.31, abs=0.01)

    def test_the_crossing_goes_forward(self, fixture_map: MapFeatures) -> None:
        agent = _on(fixture_map, "npc1", 141, 95.0)
        seen = Scene(fixture_map, [agent], {}).vehicle("npc1")
        path = plan_command(fixture_map, seen, AdversarialCommand.change_lane("right"))
        forward = _forward(agent, path)
        assert all(b > a for a, b in zip(forward, forward[1:]))
        assert seen.lane is not None and seen.right is not None
        speed = _crossing_speed(fixture_map, seen.lane, seen.right, 10.0, 1.0)
        assert speed > 9.0
        assert forward == pytest.approx([speed * p.t for p in path], abs=0.05)

    def test_a_car_abreast_on_the_successor_overlaps(
        self, fixture_map: MapFeatures
    ) -> None:
        agent = _on(fixture_map, "npc1", 141, 95.0)
        beside = _on(fixture_map, "npc2", 146, 7.31)
        seen = Scene(fixture_map, [agent, beside], {}).vehicle("npc1")
        assert seen.right is not None
        near = [n for n in (seen.right.leader, seen.right.follower) if n is not None]
        assert [n.name for n in near] == ["npc2"]
        # Abreast: overlapping by the cars' length, not 2.3 m ahead.
        assert near[0].gap == pytest.approx(-CAR.length, abs=0.01)

    def test_before_the_neighbour_s_start_the_lane_beside_is_its_predecessor(
        self, fixture_map: MapFeatures
    ) -> None:
        agent = _on(fixture_map, "npc1", 146, 1.0)
        seen = Scene(fixture_map, [agent], {}).vehicle("npc1")
        neighbour = fixture_map.neighbour(fixture_map.map.laneletLayer[146], "left")
        assert neighbour is not None and int(neighbour.id) == 145
        assert seen.left is not None
        assert int(seen.left.lanelet.id) == 141
        assert seen.left.s == pytest.approx(88.67, abs=0.01)
        path = plan_command(fixture_map, seen, AdversarialCommand.change_lane("left"))
        forward = _forward(agent, path)
        assert all(b > a for a, b in zip(forward, forward[1:]))
        assert forward[-1] == pytest.approx(9.5, abs=0.1)

    def test_a_neighbour_beside_the_agent_is_kept(
        self, fixture_map: MapFeatures
    ) -> None:
        agent = _on(fixture_map, "npc1", 141, 50.0)
        seen = Scene(fixture_map, [agent], {}).vehicle("npc1")
        assert seen.right is not None
        assert int(seen.right.lanelet.id) == 142
        assert seen.right.s == pytest.approx(49.93, abs=0.01)
        path = plan_command(fixture_map, seen, AdversarialCommand.change_lane("right"))
        assert _forward(agent, path)[-1] == pytest.approx(9.54, abs=0.01)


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
