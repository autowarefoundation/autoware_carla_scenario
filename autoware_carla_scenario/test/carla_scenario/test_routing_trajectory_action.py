"""The follow-trajectory action against a simulated vehicle.

The world and the vehicle are fakes with just enough physics to close the loop:
a teleport puts the vehicle where it was told, a target velocity carries it
through the tick, and in ``FOLLOW`` mode its pedals and steering drive a
kinematic bicycle on the MKZ's powertrain.  So each test is about the action's
decisions -- where it puts the vehicle, when, and when it says it is done.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, Optional

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import (
    CarlaWorldPose,
    RoutingAction,
    RoutingMode,
    ReferenceContext,
    Trajectory,
    TrajectoryTimeCondition,
    TrajectoryFollowingMode,
    TrajectoryTiming,
    TrajectoryVertex,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions import _trajectory_run
from autoware_carla_scenario.actions._speed_profile import SpeedRamp
from autoware_carla_scenario.actions._trajectory_run import (
    TrajectoryRun,
    _entity_actor,
    _ReferenceMissing,
    _TrajectoryEnd,
)
from autoware_carla_scenario.conditions import (
    ActionStateCondition,
    AlwaysTrueCondition,
    BaseCondition,
    ScenarioResult,
)
from autoware_carla_scenario.driver.control import ControlConfig, steer_angle
from autoware_carla_scenario.trajectory.model import ResolvedTrajectory
from autoware_carla_scenario.entity.registry import (
    register_entity,
    register_pedestrian_entity,
    register_vehicle_entity,
    unregister_entity,
)

from ._vehicle_physics import mkz_physics, mkz_powertrain

_DT = 0.05

#: Actor ids, unique within the test session as CARLA's are within an episode.
_ACTOR_IDS = itertools.count(1)


def _at(time: Optional[float]) -> Optional[TrajectoryTimeCondition]:
    """A vertex's time, as the condition it departs on (``None``: no time)."""
    return None if time is None else TrajectoryTimeCondition(time)


def _route(
    entity_name: Any,
    trajectory: Trajectory,
    time_reference: Optional[TrajectoryTiming] = None,
    mode: RoutingMode = RoutingMode.POSITION,
    initial_distance_offset: float = 0.0,
    condition: Any = None,
    **kwargs: Any,
) -> RoutingAction:
    """A RoutingAction along *trajectory*, its arguments in the order the
    trajectory-following tests give them (``position`` mode unless told)."""
    return RoutingAction(
        entity_name,
        condition=condition,
        trajectory=trajectory,
        time_reference=time_reference,
        mode=mode,
        initial_distance_offset=initial_distance_offset,
        **kwargs,
    )


class _Actor:
    """A vehicle (or walker) with the CARLA calls the action makes."""

    def __init__(
        self,
        x: float = 0.0,
        y: float = 0.0,
        yaw: float = 0.0,
        speed: float = 0.0,
        type_id: str = "vehicle.lincoln.mkz",
    ) -> None:
        self.id = next(_ACTOR_IDS)
        self.is_alive = True
        self.type_id = type_id
        self.attributes = {"role_name": "npc1"}
        self.bounding_box = SimpleNamespace(extent=SimpleNamespace(x=2.4, y=1.0, z=0.9))
        self.x, self.y, self.z, self.yaw = x, y, 0.0, yaw
        self.speed = speed
        self.vx = speed * math.cos(math.radians(yaw))
        self.vy = speed * math.sin(math.radians(yaw))
        self.physics = True
        self.control: Any = carla.VehicleControl()
        self.walker_controls: list[Any] = []
        self.teleports = 0
        # Every velocity set_target_velocity wrote, as (vx, vy).
        self.target_velocities: list[tuple[float, float]] = []
        self.powertrain = mkz_powertrain()
        self.config = ControlConfig()

    # -- what the action calls ------------------------------------------
    def get_transform(self) -> carla.Transform:
        return carla.Transform(
            carla.Location(x=self.x, y=self.y, z=self.z), carla.Rotation(yaw=self.yaw)
        )

    def get_velocity(self) -> carla.Vector3D:
        return carla.Vector3D(self.vx, self.vy, 0.0)

    def get_angular_velocity(self) -> carla.Vector3D:
        # Its yaw rate (deg/s, CARLA's sign: a growing yaw), which the
        # controller's yaw-rate trim reads.
        return carla.Vector3D(0.0, 0.0, getattr(self, "yaw_rate", 0.0))

    def get_control(self) -> Any:
        return self.control

    def get_physics_control(self) -> Any:
        return mkz_physics()

    def set_transform(self, transform: carla.Transform) -> None:
        self.x, self.y, self.z = (
            transform.location.x,
            transform.location.y,
            transform.location.z,
        )
        self.yaw = transform.rotation.yaw
        self.teleports += 1

    def set_target_velocity(self, velocity: carla.Vector3D) -> None:
        self.target_velocities.append((velocity.x, velocity.y))
        self.vx, self.vy = velocity.x, velocity.y
        self.speed = math.hypot(self.vx, self.vy)

    def set_target_angular_velocity(self, velocity: carla.Vector3D) -> None:
        pass

    def set_simulate_physics(self, enabled: bool) -> None:
        self.physics = enabled

    def apply_control(self, control: Any) -> None:
        if isinstance(control, carla.WalkerControl):
            self.walker_controls.append(control)
        else:
            self.control = control

    # -- the world's tick -------------------------------------------------
    def step(self, dt: float, *, driven: bool) -> None:
        if not self.physics:
            return
        if driven:
            # A kinematic bicycle on the MKZ's pedals, about its box's centre
            # (CARLA's origin) with its rear axle half the box behind (where
            # rear_axle_offset puts it): the centre moves at the slip angle
            # off its heading.  CARLA steers positive right, which is a
            # growing (clockwise) yaw.
            accel = self.powertrain.acceleration(
                self.speed, self.control.throttle, self.control.brake, 1
            )
            self.speed = max(0.0, self.speed + accel * dt)
            angle = steer_angle(self.control.steer, self.config)
            base = self.config.wheelbase_m
            slip = math.atan(self.bounding_box.extent.x / 2.0 / base * math.tan(angle))
            self.yaw_rate = math.degrees(
                self.speed * math.cos(slip) / base * math.tan(angle)
            )
            self.yaw += self.yaw_rate * dt
            heading = math.radians(self.yaw) + slip
            self.vx = self.speed * math.cos(heading)
            self.vy = self.speed * math.sin(heading)
        self.x += self.vx * dt
        self.y += self.vy * dt


class _Entity:
    def __init__(self, actor: _Actor, *, use_autopilot: bool = True) -> None:
        self.actor = actor
        self.use_autopilot = use_autopilot
        self.released = 0

    def release_from_traffic(self, world: Any) -> None:
        self.released += 1

    def resume_traffic(self, world: Any) -> None:
        pass


class _World:
    def get_map(self) -> Any:
        return SimpleNamespace(get_waypoint=lambda *a, **k: None)

    def get_snapshot(self) -> Any:
        return SimpleNamespace(timestamp=SimpleNamespace(delta_seconds=_DT))


@pytest.fixture
def entity() -> Iterator[_Entity]:
    registered = _Entity(_Actor())
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")


def _line(
    length: float = 20.0, duration: Optional[float] = 2.0, count: int = 5
) -> Trajectory:
    """A straight line along CARLA +x, timed at constant speed or untimed."""
    return Trajectory(
        "line",
        [
            TrajectoryVertex(
                CarlaWorldPose(length * i / (count - 1), 0.0, 0.0, yaw=0.0),
                _at(None if duration is None else duration * i / (count - 1)),
            )
            for i in range(count)
        ],
    )


def _run(
    action: TrajectoryRun,
    actor: _Actor,
    seconds: float,
    *,
    start: float = 0.0,
    driven: bool = False,
) -> float:
    """Tick the action and the world for *seconds*; return the clock."""
    world = _World()
    elapsed = start
    for _ in range(int(round(seconds / _DT))):
        action.tick(world, elapsed)
        actor.step(_DT, driven=driven)
        elapsed += _DT
    return elapsed


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_a_timing_needs_vertex_times(self) -> None:
        with pytest.raises(ValueError, match="no vertex times"):
            _route("npc1", _line(duration=None), TrajectoryTiming())

    def test_a_negative_offset_is_refused(self) -> None:
        with pytest.raises(ValueError, match="initial_distance_offset"):
            _route("npc1", _line(), initial_distance_offset=-1.0)

    @pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
    @pytest.mark.parametrize(
        "name",
        [
            "initial_distance_offset",
            "walking_speed",
            "turn_back_ttc_s",
            "turn_back_distance_m",
            "turn_back_within_m",
            "speed",
        ],
    )
    def test_a_non_finite_parameter_is_refused(self, name: str, value: float) -> None:
        # #1328: NaN passed the sign checks; a NaN turn-back threshold never
        # triggered.  ``None`` is how a threshold is turned off.
        kwargs: dict[str, Any] = {name: value}
        with pytest.raises(ValueError, match=f"{name} must be finite"):
            _route("npc1", _line(), **kwargs)

    def test_a_negative_speed_is_refused(self) -> None:
        with pytest.raises(ValueError, match="speed must be finite and not negative"):
            _route("npc1", _line(), speed=-1.0)

    @pytest.mark.parametrize("value", [None, 0.0, 5.0])
    def test_a_finite_or_absent_speed_is_taken(self, value: Optional[float]) -> None:
        # #1333: ``None`` keeps the entity's own speed; only inf and NaN go.
        _route("npc1", _line(), speed=value)

    def test_it_reissues_every_tick(self) -> None:
        assert _route("npc1", _line()).reissues_while_running


# ---------------------------------------------------------------------------
# POSITION mode
# ---------------------------------------------------------------------------


class TestPositionWithTiming:
    def test_the_vehicle_is_where_the_trajectory_says(self, entity: _Entity) -> None:
        action = _route("npc1", _line(), TrajectoryTiming())
        _run(action, entity.actor, 1.0)
        # The last pose was set at t = 0.95 and carried one tick on at 10 m/s.
        assert entity.actor.x == pytest.approx(10.0)
        assert entity.actor.speed == pytest.approx(10.0)
        assert action.state is ActionState.RUNNING

    def test_it_completes_at_the_last_vertex_and_stops_there(
        self, entity: _Entity
    ) -> None:
        action = _route("npc1", _line(), TrajectoryTiming())
        _run(action, entity.actor, 2.5)
        assert action.finished
        assert action.state is ActionState.COMPLETE
        assert entity.actor.x == pytest.approx(20.0)
        assert entity.actor.speed == 0.0
        assert entity.actor.control.brake == 1.0

    def test_it_can_end_still_moving(self, entity: _Entity) -> None:
        """stop_at_end=False: handed back to traffic at speed, not braked."""
        action = _route("npc1", _line(), TrajectoryTiming(), stop_at_end=False)
        _run(action, entity.actor, 2.5)
        assert action.state is ActionState.COMPLETE
        assert entity.actor.speed > 0.0
        assert entity.actor.control.brake == 0.0

    def test_relative_timing_starts_with_the_action(self, entity: _Entity) -> None:
        action = _route("npc1", _line(), TrajectoryTiming(ReferenceContext.RELATIVE))
        _run(action, entity.actor, 0.5, start=30.0)
        assert entity.actor.x == pytest.approx(5.0)

    def test_absolute_timing_follows_the_scenario_clock(self, entity: _Entity) -> None:
        """Started late, an absolute replay is already partway along."""
        action = _route("npc1", _line(), TrajectoryTiming(ReferenceContext.ABSOLUTE))
        _run(action, entity.actor, 0.05, start=1.0)
        assert entity.actor.x == pytest.approx(10.5)

    def test_scale_slows_the_replay(self, entity: _Entity) -> None:
        action = _route("npc1", _line(), TrajectoryTiming(scale=2.0))
        _run(action, entity.actor, 1.0)
        assert entity.actor.x == pytest.approx(5.0)
        assert entity.actor.speed == pytest.approx(5.0)

    def test_an_initial_offset_starts_further_along(self, entity: _Entity) -> None:
        action = _route(
            "npc1", _line(), TrajectoryTiming(), initial_distance_offset=10.0
        )
        _run(action, entity.actor, 0.05)
        assert entity.actor.x == pytest.approx(10.5)

    def test_the_vehicle_is_taken_from_the_traffic_once(self, entity: _Entity) -> None:
        action = _route("npc1", _line(), TrajectoryTiming())
        _run(action, entity.actor, 1.0)
        assert entity.released == 1


def _late_line(first: float, *, gated: bool) -> Trajectory:
    """:func:`_line` with its first vertex at *first*: 20 m at 10 m/s from then.

    *gated* replaces the last vertex's time with another condition, which
    puts the run on its departure timeline (at the action's speed, 10 m/s,
    the same motion).
    """
    vertices = []
    for i in range(5):
        advance: Any = TrajectoryTimeCondition(first + 0.5 * i)
        if gated and i == 4:
            advance = AlwaysTrueCondition(label="go")
        vertices.append(
            TrajectoryVertex(CarlaWorldPose(5.0 * i, 0.0, 0.0, yaw=0.0), advance)
        )
    return Trajectory("line", vertices)


class TestInitialOffsetWithALateFirstVertex:
    """#1169: a first vertex after 0 and an initial distance offset.

    The run starts at the offset point, waits there (at rest) until the first
    vertex is due, then goes on from it -- the rest of the trajectory brought
    forward by the time the skipped part takes -- gated or not, in either
    domain.  The action starts at 0.5 s: the first vertex (1 s) is due at
    1.0 s on an absolute clock and at 1.5 s on a relative one.
    """

    @pytest.mark.parametrize("gated", [False, True], ids=["timed", "gated"])
    @pytest.mark.parametrize(
        ("domain", "departure"),
        [(ReferenceContext.RELATIVE, 1.5), (ReferenceContext.ABSOLUTE, 1.0)],
        ids=["relative", "absolute"],
    )
    def test_it_starts_at_the_offset_point(
        self,
        entity: _Entity,
        domain: ReferenceContext,
        departure: float,
        gated: bool,
    ) -> None:
        action = _route(
            "npc1",
            _late_line(1.0, gated=gated),
            TrajectoryTiming(domain),
            initial_distance_offset=10.0,
            speed=10.0,
        )
        elapsed = _run(action, entity.actor, 0.05, start=0.5)
        assert entity.actor.x == pytest.approx(10.0)
        assert entity.actor.speed == 0.0
        # Waiting there, not replaying the part skipped.
        elapsed = _run(action, entity.actor, departure - elapsed, start=elapsed)
        assert entity.actor.x == pytest.approx(10.0)
        # Then on from it at 10 m/s: the pose set at 0.45 s past the departure,
        # carried a tick on.
        _run(action, entity.actor, 0.5, start=elapsed)
        assert entity.actor.x == pytest.approx(15.0)
        assert entity.actor.speed == pytest.approx(10.0)

    @pytest.mark.parametrize("gated", [False, True], ids=["timed", "gated"])
    def test_hidden_it_appears_at_the_offset_point(
        self, entity: _Entity, gated: bool
    ) -> None:
        action = TrajectoryRun(
            "npc1",
            _late_line(1.0, gated=gated),
            TrajectoryTiming(ReferenceContext.ABSOLUTE),
            initial_distance_offset=10.0,
            speed=10.0,
            hidden_outside_trajectory=True,
        )
        elapsed = _run(action, entity.actor, 1.0)
        # Out of the world until the first vertex is due, under the point it
        # will appear at.
        assert entity.actor.physics is False
        assert entity.actor.x == pytest.approx(10.0)
        assert entity.actor.z < 0.0
        _run(action, entity.actor, 0.05, start=elapsed)
        assert entity.actor.physics is True
        assert entity.actor.x == pytest.approx(10.5)
        assert entity.actor.z == pytest.approx(0.0)

    def test_a_timing_offset_delays_the_start_from_the_offset_point(
        self, entity: _Entity
    ) -> None:
        """A first vertex at 0 due 1 s after the action starts: the same wait."""
        action = _route(
            "npc1",
            _late_line(0.0, gated=False),
            TrajectoryTiming(offset=1.0),
            initial_distance_offset=10.0,
        )
        elapsed = _run(action, entity.actor, 0.5)
        assert entity.actor.x == pytest.approx(10.0)
        assert entity.actor.speed == 0.0
        elapsed = _run(action, entity.actor, 0.5, start=elapsed)
        assert entity.actor.x == pytest.approx(10.0)
        _run(action, entity.actor, 0.5, start=elapsed)
        assert entity.actor.x == pytest.approx(15.0)

    def test_a_following_walker_waits_for_the_first_vertex(self) -> None:
        walker = _Entity(_Actor(x=10.0, type_id="walker.pedestrian.0001"))
        register_entity("walker1", walker)
        try:
            action = _route(
                "walker1",
                _late_line(1.0, gated=False),
                TrajectoryTiming(),
                RoutingMode.FOLLOW,
                initial_distance_offset=10.0,
            )
            elapsed = _run(action, walker.actor, 0.95)
            assert walker.actor.walker_controls[-1].speed == 0.0
            _run(action, walker.actor, 0.1, start=elapsed)
            assert walker.actor.walker_controls[-1].speed > 0.0
        finally:
            unregister_entity("walker1")

    def test_a_first_vertex_at_zero_is_as_before(self, entity: _Entity) -> None:
        """No wait: the clock starts where the trajectory is at the offset."""
        action = _route(
            "npc1",
            _late_line(0.0, gated=False),
            TrajectoryTiming(ReferenceContext.ABSOLUTE),
            initial_distance_offset=10.0,
        )
        _run(action, entity.actor, 0.05)
        assert entity.actor.x == pytest.approx(10.5)


def _arrivals(action: RoutingAction) -> list[tuple[int, float, float, str]]:
    """The waypoint arrivals noted: vertex, target and actual time, kind."""
    return [
        (a.vertex, round(a.target_t, 6), round(a.actual_t, 6), a.kind)
        for a in action.take_waypoint_arrivals()
    ]


class TestArrivalsFromTheStartPoint:
    """A vertex before the point a run starts from is passed already, not
    reached: no arrival is logged for it (#3464); one at the point is the
    run's first, due and reached as the run starts."""

    def test_from_the_start_every_vertex_is_logged(self, entity: _Entity) -> None:
        action = _route("npc1", _line(), TrajectoryTiming())
        _run(action, entity.actor, 1.5)
        assert [a[0] for a in _arrivals(action)] == [0, 1, 2, 3]

    def test_position_skips_the_vertices_before_the_offset(
        self, entity: _Entity
    ) -> None:
        action = _route(
            "npc1", _line(), TrajectoryTiming(), initial_distance_offset=10.0
        )
        _run(action, entity.actor, 1.5)
        arrivals = _arrivals(action)
        assert [a[0] for a in arrivals] == [2, 3, 4]
        # Vertex 2, the start point, is due as the run starts and met then.
        assert arrivals[0] == (2, 0.0, 0.0, "time")
        for _, target, actual, _ in arrivals:
            assert target >= 0.0
            assert abs(actual - target) <= 0.1 + 1e-9

    def test_an_offset_between_vertices_keeps_the_next(self, entity: _Entity) -> None:
        action = _route(
            "npc1", _line(), TrajectoryTiming(), initial_distance_offset=7.5
        )
        _run(action, entity.actor, 1.5)
        arrivals = _arrivals(action)
        assert [a[0] for a in arrivals] == [2, 3, 4]
        assert arrivals[0][1] == pytest.approx(0.25)

    def test_follow_skips_the_vertices_before_the_offset(self, entity: _Entity) -> None:
        entity.actor.x = 10.0
        action = _route(
            "npc1",
            _line(),
            TrajectoryTiming(),
            mode=RoutingMode.FOLLOW,
            initial_distance_offset=10.0,
        )
        _run(action, entity.actor, 1.5, driven=True)
        arrivals = _arrivals(action)
        assert [a[0] for a in arrivals][:2] == [2, 3]
        assert arrivals[0] == (2, 0.0, 0.0, "time")
        for _, target, _, _ in arrivals:
            assert target >= 0.0

    def test_a_gated_timeline_skips_the_vertices_before_its_start(
        self, entity: _Entity
    ) -> None:
        line = _line()
        gated = Trajectory(
            "gated",
            [
                TrajectoryVertex(
                    vertex.position,
                    AlwaysTrueCondition() if index in (1, 3) else vertex.advance,
                )
                for index, vertex in enumerate(line.vertices)
            ],
        )
        action = _route(
            "npc1",
            gated,
            TrajectoryTiming(),
            initial_distance_offset=10.0,
            speed=10.0,
        )
        _run(action, entity.actor, 2.5)
        arrivals = _arrivals(action)
        assert [(a[0], a[3]) for a in arrivals] == [
            (2, "time"),
            (3, "condition"),
            (4, "time"),
        ]
        assert arrivals[0][1:3] == (0.0, 0.0)

    def test_a_closed_path_skips_the_vertices_before_its_start(
        self, entity: _Entity
    ) -> None:
        square = Trajectory(
            "square",
            [
                TrajectoryVertex(
                    CarlaWorldPose(x, y, 0.0, yaw=0.0), AlwaysTrueCondition()
                )
                for x, y in ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
            ],
            closed=True,
        )
        action = _route("npc1", square, None, initial_distance_offset=15.0, speed=10.0)
        # Past the first vertex on the next lap: it and vertex 1 are still
        # not logged as reached when the run started.
        _run(action, entity.actor, 9.0)
        assert [a[0] for a in _arrivals(action)] == [2, 3]

    def test_a_whole_lap_of_offset_on_a_closed_path_starts_at_its_first_vertex(
        self, entity: _Entity
    ) -> None:
        square = Trajectory(
            "square",
            [
                TrajectoryVertex(
                    CarlaWorldPose(x, y, 0.0, yaw=0.0), AlwaysTrueCondition()
                )
                for x, y in ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
            ],
            closed=True,
        )
        action = _route(
            "npc1", square, None, initial_distance_offset=40.0 - 5e-7, speed=10.0
        )
        _run(action, entity.actor, 4.5)
        assert [a[0] for a in _arrivals(action)] == [0, 1, 2, 3]

    @pytest.mark.parametrize(
        "mode", [RoutingMode.POSITION, RoutingMode.FOLLOW], ids=lambda m: m.value
    )
    @pytest.mark.parametrize("offset", [150.0, 200.0])
    def test_a_far_offset_finds_the_entity_where_it_starts(
        self, entity: _Entity, mode: RoutingMode, offset: float
    ) -> None:
        """Further on than the 30 m the entity is first looked for round:
        the vertex at (or next after) the offset is not logged late."""
        entity.actor.x = offset
        action = _route(
            "npc1",
            _line(length=400.0, duration=40.0, count=81),
            TrajectoryTiming(),
            mode=mode,
            initial_distance_offset=offset,
        )
        _run(action, entity.actor, 0.1, driven=mode is RoutingMode.FOLLOW)
        arrivals = _arrivals(action)
        assert arrivals[0] == (int(offset / 5.0), 0.0, 0.0, "time")

    def test_a_condition_at_a_closed_path_s_start_is_logged_when_it_held(
        self, entity: _Entity
    ) -> None:
        """Its condition holds on the run's first tick: logged then, not when
        it holds again a lap later."""
        square = Trajectory(
            "square",
            [
                TrajectoryVertex(
                    CarlaWorldPose(x, y, 0.0, yaw=0.0), AlwaysTrueCondition()
                )
                for x, y in ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
            ],
            closed=True,
        )
        action = _route("npc1", square, None, speed=10.0)
        _run(action, entity.actor, 4.5)
        arrivals = _arrivals(action)
        assert arrivals[0] == (0, 0.0, 0.0, "condition")
        assert [a[0] for a in arrivals] == [0, 1, 2, 3]

    def test_a_condition_at_the_offset_is_logged_when_it_held(
        self, entity: _Entity
    ) -> None:
        line = _line()
        gated = Trajectory(
            "gated",
            [
                TrajectoryVertex(
                    vertex.position,
                    AlwaysTrueCondition() if index == 2 else vertex.advance,
                )
                for index, vertex in enumerate(line.vertices)
            ],
        )
        action = _route(
            "npc1",
            gated,
            TrajectoryTiming(),
            initial_distance_offset=10.0,
            speed=10.0,
        )
        _run(action, entity.actor, 2.5)
        arrivals = _arrivals(action)
        assert arrivals[0] == (2, 0.0, 0.0, "condition")
        assert [a[0] for a in arrivals] == [2, 3, 4]


class TestWhereAPlacedRunReportsItsEntity:
    """``_path_position`` and ``_path_ahead`` of a ``POSITION`` run follow
    where it places its entity: a timed or gated run by its clock, not the
    distance an untimed one steps (#43)."""

    @pytest.mark.parametrize("gated", [False, True], ids=["timed", "gated"])
    def test_mid_run_it_is_where_it_was_placed(
        self, entity: _Entity, gated: bool
    ) -> None:
        action = _route(
            "npc1", _late_line(0.0, gated=gated), TrajectoryTiming(), speed=10.0
        )
        elapsed = _run(action, entity.actor, 1.0)
        last = elapsed - _DT
        # Placed 9.5 m along at 0.95 s (carried on to 10 m by the tick).
        assert entity.actor.x == pytest.approx(10.0)
        found = action._path_position(20.0, 0.0, last)
        assert found is not None
        assert found[0] == pytest.approx(20.0 - 9.5)
        ahead = action._path_ahead(last)
        assert ahead[0] == pytest.approx((9.5, 0.0))
        assert ahead[-1] == pytest.approx((20.0, 0.0))

    @pytest.mark.parametrize("gated", [False, True], ids=["timed", "gated"])
    def test_waiting_at_the_offset_point_it_is_there(
        self, entity: _Entity, gated: bool
    ) -> None:
        # The first vertex is due at 1.5 s: until then it waits 10 m along.
        action = _route(
            "npc1",
            _late_line(1.0, gated=gated),
            TrajectoryTiming(),
            initial_distance_offset=10.0,
            speed=10.0,
        )
        elapsed = _run(action, entity.actor, 0.5, start=0.5)
        found = action._path_position(20.0, 0.0, elapsed - _DT)
        assert found is not None
        assert found[0] == pytest.approx(10.0)
        elapsed = _run(action, entity.actor, 1.0, start=elapsed)
        # On from it at 10 m/s since 1.5 s: 4.5 m on at 1.95 s.
        assert entity.actor.x == pytest.approx(15.0)
        found = action._path_position(20.0, 0.0, elapsed - _DT)
        assert found is not None
        assert found[0] == pytest.approx(20.0 - 14.5)


class TestPositionWithoutTiming:
    def test_it_goes_at_the_speed_it_had(self, entity: _Entity) -> None:
        entity.actor.vx = entity.actor.speed = 4.0
        action = _route("npc1", _line(duration=None))
        _run(action, entity.actor, 1.0)
        assert entity.actor.x == pytest.approx(4.0)
        assert not action.finished

    def test_it_completes_at_the_end_of_the_path(self, entity: _Entity) -> None:
        entity.actor.vx = entity.actor.speed = 20.0
        action = _route("npc1", _line(duration=None))
        _run(action, entity.actor, 2.0)
        assert action.state is ActionState.COMPLETE
        assert entity.actor.x == pytest.approx(20.0)

    def test_a_closed_path_goes_round_and_round(self, entity: _Entity) -> None:
        entity.actor.vx = entity.actor.speed = 10.0
        square = Trajectory(
            "square",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0)),
                TrajectoryVertex(CarlaWorldPose(10.0, 0.0, 0.0)),
                TrajectoryVertex(CarlaWorldPose(10.0, 10.0, 0.0)),
                TrajectoryVertex(CarlaWorldPose(0.0, 10.0, 0.0)),
            ],
            closed=True,
        )
        action = _route("npc1", square)
        _run(action, entity.actor, 6.0)
        assert not action.finished

    @staticmethod
    def _finishing_tick(entity: _Entity, length: float, speed: float) -> int:
        """The tick (counted from 0) on which the action finishes, on a clock
        summed 0.05 s at a time as the scenario's is."""
        entity.actor.vx = entity.actor.speed = speed
        action = _route("npc1", _line(length=length, duration=None, count=2))
        world = _World()
        elapsed = 0.0
        for tick in range(10_000):
            action.tick(world, elapsed)
            if action.finished:
                return tick
            entity.actor.step(_DT, driven=False)
            elapsed += _DT
        raise AssertionError("the action never finished")

    def test_a_whole_number_of_steps_finishes_on_the_last(
        self, entity: _Entity
    ) -> None:
        # 10 m at 2 m/s is 5 s: 100 ticks of 0.05 s, not 101.
        assert self._finishing_tick(entity, 10.0, 2.0) == 100

    @pytest.mark.parametrize(
        ("length", "speed"),
        [(10.0, 2.0), (5.0, 1.0), (30.0, 3.0), (20.0, 4.0), (8.0, 2.0), (10.0, 1.0)],
    )
    def test_it_finishes_on_the_tick_it_reaches_the_end(
        self, entity: _Entity, length: float, speed: float
    ) -> None:
        # The distance is a running sum of speed * dt, which can fall a hair
        # short of the length on the tick that reaches it.
        expected = round(length / speed / _DT)
        assert self._finishing_tick(entity, length, speed) == expected

    def test_a_length_between_steps_finishes_on_the_step_past_it(
        self, entity: _Entity
    ) -> None:
        # 0.1 m a tick: 10.03 m is reached on tick 101, and not on tick 100.
        assert self._finishing_tick(entity, 10.03, 2.0) == 101


class TestLateEntity:
    def test_a_run_begins_on_the_first_tick_that_finds_the_entity(self) -> None:
        """Triggered before the entity exists, it still takes it over and starts."""
        action = _route("late1", _line(), TrajectoryTiming(ReferenceContext.RELATIVE))
        world = _World()
        action.tick(world, 0.0)  # triggered: nobody answers to "late1" yet
        late = _Entity(_Actor())
        register_entity("late1", late)
        try:
            _run(action, late.actor, 0.5, start=_DT)
        finally:
            unregister_entity("late1")
        assert late.released == 1
        # The clock started when the entity was found, not at the trigger.
        assert late.actor.x == pytest.approx(5.0)


class TestWho:
    def test_an_externally_driven_ego_is_refused(self) -> None:
        driven = _Entity(_Actor(), use_autopilot=False)
        register_entity("ego", driven)
        try:
            action = _route("ego", _line(), TrajectoryTiming())
            _run(action, driven.actor, 0.5)
        finally:
            unregister_entity("ego")
        assert driven.actor.teleports == 0
        assert driven.released == 0

    @pytest.mark.parametrize("mode", [RoutingMode.POSITION, RoutingMode.FOLLOW])
    def test_a_refused_run_ends_with_one_warning(
        self, mode: RoutingMode, caplog: pytest.LogCaptureFixture
    ) -> None:
        # #2687: it warned every tick and held the ego's movement for ever.
        from autoware_carla_scenario.actions.base import control_holder
        from autoware_carla_scenario.control_domain import ControlDomain

        driven = _Entity(_Actor(), use_autopilot=False)
        register_entity("ego", driven)
        try:
            action = _route("ego", _line(), TrajectoryTiming(), mode=mode)
            with caplog.at_level("WARNING"):
                action.tick(_World(), 0.0)
                assert action.finished
                # Over on its trigger's call: the ego's movement is held for
                # that tick alone.
                assert control_holder("ego", ControlDomain.LATERAL, 0.0) is not None
                assert control_holder("ego", ControlDomain.LATERAL, _DT) is None
                _run(action, driven.actor, 0.5, start=_DT)
        finally:
            unregister_entity("ego")
        assert action.state is ActionState.COMPLETE
        refused = [r for r in caplog.records if "external stack" in r.getMessage()]
        assert len(refused) == 1
        assert driven.actor.teleports == 0
        assert driven.released == 0

    def test_a_repeating_refused_run_warns_once_a_run(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        driven = _Entity(_Actor(), use_autopilot=False)
        register_entity("ego", driven)
        try:
            action = _route("ego", _line(), TrajectoryTiming(), once=False)
            with caplog.at_level("WARNING"):
                # Fires at 0, ends, back to standby, fires again at 0.15.
                _run(action, driven.actor, 0.2)
        finally:
            unregister_entity("ego")
        refused = [r for r in caplog.records if "external stack" in r.getMessage()]
        assert len(refused) == 2

    def test_an_entity_without_an_actor_is_waited_for_and_warned_about_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # #2687: a mesoscopic entity far off has no actor; it was warned
        # about every tick.  It may get one later, so the run waits.
        waiting = _Entity(_Actor())
        actor = waiting.actor
        waiting.actor = None  # type: ignore[assignment]
        register_entity("npc8", waiting)
        try:
            action = _route("npc8", _line(), TrajectoryTiming())
            with caplog.at_level("WARNING"):
                _run(action, actor, 0.5)
                assert action.state is ActionState.RUNNING
                assert not action.finished
                waiting.actor = actor
                _run(action, actor, 2.5, start=0.5)
        finally:
            unregister_entity("npc8")
        no_actor = [r for r in caplog.records if "has no actor" in r.getMessage()]
        assert len(no_actor) == 1
        # Begun when it got its actor, and followed to the end.
        assert action.state is ActionState.COMPLETE
        assert actor.x == pytest.approx(20.0)

    def test_a_walker_is_placed_by_its_middle_and_animated(self) -> None:
        walker = _Entity(_Actor(type_id="walker.pedestrian.0001"))
        register_entity("walker1", walker)
        try:
            action = _route("walker1", _line(), TrajectoryTiming())
            _run(action, walker.actor, 0.5)
        finally:
            unregister_entity("walker1")
        assert walker.actor.z == pytest.approx(walker.actor.bounding_box.extent.z)
        assert walker.actor.walker_controls[-1].speed > 0.0


# ---------------------------------------------------------------------------
# FOLLOW mode
# ---------------------------------------------------------------------------


def _bend() -> Trajectory:
    """20 m straight, then a quarter circle of 20 m radius to the right, at 6 m/s."""
    points = [(float(x), 0.0) for x in range(0, 20, 2)]
    for step in range(1, 16):
        angle = math.pi / 2 * step / 15
        points.append((20.0 + 20.0 * math.sin(angle), 20.0 - 20.0 * math.cos(angle)))
    vertices = []
    elapsed = 0.0
    for index, (x, y) in enumerate(points):
        if index:
            px, py = points[index - 1]
            elapsed += math.hypot(x - px, y - py) / 6.0
        vertices.append(TrajectoryVertex(CarlaWorldPose(x, y, 0.0), _at(elapsed)))
    return Trajectory("bend", vertices)


class TestFollow:
    def test_a_controller_drives_it_round_the_bend(self, entity: _Entity) -> None:
        trajectory = _bend()
        action = _route("npc1", trajectory, TrajectoryTiming(), RoutingMode.FOLLOW)
        worst = 0.0
        world = _World()
        elapsed = 0.0
        while elapsed < 20.0 and not action.finished:
            action.tick(world, elapsed)
            entity.actor.step(_DT, driven=True)
            elapsed += _DT
            assert action._resolved is not None
            near = action._resolved.project(entity.actor.x, entity.actor.y)
            if near >= action._resolved.length - 1e-6:
                continue  # braked to a stop past the end, off the path
            sample = action._resolved.at_distance(near)
            worst = max(
                worst, math.hypot(entity.actor.x - sample.x, entity.actor.y - sample.y)
            )
        assert action.finished
        last = trajectory.vertices[-1].time
        assert last is not None and elapsed < last + 3.0
        # Round the bend to the right (CARLA's yaw grows clockwise), and within
        # the arrival band of where it ends.
        assert entity.actor.yaw > 60.0
        # Braked to a stop from 6 m/s once in the band (#4326): v²/2a, about
        # 2.6 m on the MKZ's brakes, takes it a little past the end -- along
        # the bend's last heading (+y), its steer kept, not out across it
        # (straightened, it ended 0.34 m off).
        assert math.hypot(entity.actor.x - 40.0, entity.actor.y - 20.0) < 2.0
        assert abs(entity.actor.x - 40.0) < 0.15
        assert entity.actor.speed == 0.0
        # Pursued from its rear axle with its centre on the path: within a
        # few decimetres round the bend (from its centre it cut 0.4 m in).
        assert worst < 0.3
        assert entity.actor.control.brake == 1.0

    def test_a_timed_stop_lasts_its_time_not_its_distance(
        self, entity: _Entity
    ) -> None:
        # A brake check: from 8 m/s at 9 m/s^2 it stops 3.6 m on in 0.9 s,
        # and the path holds it there until its 2 s are up.  Within the
        # arrival band of the end long before then, it is not let go early.
        speed, rate = 8.0, 9.0
        stop_t = speed / rate
        vertices = []
        for step in range(21):
            t = step * 0.1
            moving = min(t, stop_t)
            x = speed * moving - 0.5 * rate * moving * moving
            vertices.append(TrajectoryVertex(CarlaWorldPose(x, 0.0, 0.0), _at(t)))
        action = _route(
            "npc1",
            Trajectory("brake", vertices),
            TrajectoryTiming(),
            RoutingMode.FOLLOW,
        )
        entity.actor.vx = entity.actor.speed = speed
        world = _World()
        elapsed = 0.0
        while elapsed < 1.9:
            action.tick(world, elapsed)
            entity.actor.step(_DT, driven=True)
            elapsed += _DT
        assert not action.finished
        while elapsed < 3.0 and not action.finished:
            action.tick(world, elapsed)
            entity.actor.step(_DT, driven=True)
            elapsed += _DT
        assert action.finished
        assert elapsed == pytest.approx(2.0, abs=2 * _DT)

    def test_untimed_it_holds_the_speed_it_had(self, entity: _Entity) -> None:
        entity.actor.vx = entity.actor.speed = 5.0
        action = _route(
            "npc1",
            _line(length=200.0, duration=None),
            mode=RoutingMode.FOLLOW,
        )
        _run(action, entity.actor, 5.0, driven=True)
        assert entity.actor.speed == pytest.approx(5.0, abs=0.5)
        assert entity.actor.teleports == 0

    def test_it_brakes_for_a_walker_in_its_way(
        self, entity: _Entity, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A walker in its way stops it, as the TrafficManager would: full
        # brake, no throttle, whatever the plan asks for (#1925).
        monkeypatch.setattr(_trajectory_run, "_walker_in_way", lambda *a: True)
        entity.actor.vx = entity.actor.speed = 5.0
        action = _route(
            "npc1",
            _line(length=200.0, duration=None),
            mode=RoutingMode.FOLLOW,
        )
        _run(action, entity.actor, 10 * _DT, driven=True)
        assert entity.actor.control.brake == 1.0
        assert entity.actor.control.throttle == 0.0
        assert entity.actor.speed < 5.0

    def test_its_plan_is_the_rear_axle_s_own_track(self, entity: _Entity) -> None:
        # The bend's quarter circle of 20 m radius: with its origin on it, a
        # car's rear axle (1.2 m back, half its 2.4 m box) runs on the circle
        # of radius sqrt(20^2 - 1.2^2) inside, heading from the axle to the
        # origin -- the pose the controller is given for each plan point.
        action = _route("npc1", _bend(), TrajectoryTiming(), RoutingMode.FOLLOW)
        action.tick(_World(), 0.0)
        assert action._rig_offset == pytest.approx(-1.2)
        resolved = action._resolved
        assert resolved is not None
        along = resolved.length - 5.0
        pose = action._rig_pose(along, resolved.at_distance(along))
        x, y = float(pose.position[0]), -float(pose.position[1])
        assert math.hypot(x - 20.0, y - 20.0) == pytest.approx(
            math.sqrt(20.0**2 - 1.2**2), abs=0.03
        )

    @staticmethod
    def _loop_run() -> tuple[TrajectoryRun, ResolvedTrajectory]:
        """A FOLLOW run on a closed circle of 20 m radius, its rear axle
        1.5 m behind its origin, 30 s into an 8 m/s cruise."""
        radius, count = 20.0, 72
        xs = [radius * math.cos(2 * math.pi * k / count) for k in range(count)]
        ys = [radius * math.sin(2 * math.pi * k / count) for k in range(count)]
        trajectory = Trajectory(
            "loop",
            [TrajectoryVertex(CarlaWorldPose(x, y, 0.0)) for x, y in zip(xs, ys)],
            closed=True,
        )
        run = TrajectoryRun(
            "npc1",
            trajectory,
            following_mode=TrajectoryFollowingMode.FOLLOW,
            speed=8.0,
            acceleration=2.0,
            label="loop",
        )
        resolved = ResolvedTrajectory(
            xs, ys, [0.0] * count, [None] * count, closed=True
        )
        run._resolved = resolved
        run._rig_offset = -1.5
        run._elapsed = 30.0
        run._speed = 8.0
        return run, resolved

    @staticmethod
    def _points(plan: Any) -> list[tuple[float, float]]:
        return [(float(p[0]), float(p[1])) for p in plan.positions]

    def test_a_closed_loop_s_profile_plan_is_the_same_every_lap(self) -> None:
        # A speed profile's plan takes the distance driven across laps: the
        # rear axle's points on lap 2 are those of lap 1, not posed on the
        # heading the lap ended on (#3321).
        run, resolved = self._loop_run()
        run._ramp = SpeedRamp(0.0, 0.0, 8.0, 2.0)

        def plan_at(here: float) -> list[tuple[float, float]]:
            ramp = run._ramp
            assert ramp is not None
            run._ramp_origin = here - ramp.distance_at(run._elapsed)
            return self._points(run._plan(here))

        lap1 = plan_at(40.0)
        lap2 = plan_at(40.0 + resolved.length)
        assert len(lap1) == len(lap2) > 0
        for (x1, y1), (x2, y2) in zip(lap1, lap2):
            assert math.hypot(x1 - x2, y1 - y2) < 1e-6

    def test_a_closed_loop_s_plan_past_the_seam_is_posed_as_on_the_lap(
        self,
    ) -> None:
        # No speed profile: the horizon runs past the end of the lap, and a
        # plan point there is posed as the same point asked within the lap.
        run, resolved = self._loop_run()
        run._ramp = None
        length = resolved.length
        here = length - 5.0
        points = self._points(run._plan(here))
        start = max(0.0, here - _trajectory_run._PLAN_BEHIND_M)
        k = 25
        distance = start + k
        assert distance > length
        want = run._rig_pose(distance - length, resolved.at_distance(distance))
        x, y = points[k]
        assert math.hypot(x - float(want.position[0]), y - float(want.position[1])) < (
            1e-6
        )

    def test_a_closed_loop_s_rear_axle_runs_on_across_the_seam(self) -> None:
        # The rear axle's track starts where the axle is at the end of a lap,
        # not on the first tangent: the pose steps across the seam as far as
        # it does along the lap, not 0.2 m back onto the tangent (#3323).
        run, resolved = self._loop_run()
        length = resolved.length
        step = 0.05

        def at(distance: float) -> tuple[float, float]:
            pose = run._rig_pose(distance, resolved.at_distance(distance))
            return float(pose.position[0]), float(pose.position[1])

        def gap(a: tuple[float, float], b: tuple[float, float]) -> float:
            return math.hypot(a[0] - b[0], a[1] - b[1])

        normal = gap(at(40.0), at(40.0 + step))
        across = gap(at(length - step), at(length))
        assert across == pytest.approx(normal, abs=0.005)
        assert gap(at(length - step), at(0.0)) == pytest.approx(normal, abs=0.005)

    def test_told_not_to_it_drives_on_through_a_walker(
        self, entity: _Entity, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # stop_for_walkers=False: a test's driving robot, run into its
        # target on purpose, keeps its pace with a walker in its way.
        monkeypatch.setattr(_trajectory_run, "_walker_in_way", lambda *a: True)
        entity.actor.vx = entity.actor.speed = 5.0
        action = _route(
            "npc1",
            _line(length=200.0, duration=None),
            mode=RoutingMode.FOLLOW,
            stop_for_walkers=False,
        )
        _run(action, entity.actor, 10 * _DT, driven=True)
        assert entity.actor.control.brake < 1.0
        assert entity.actor.speed == pytest.approx(5.0, abs=0.5)


def _straight(
    heading: float, step: float = 2.0, count: int = 11
) -> list[tuple[float, float]]:
    """*count* points *step* m apart on a straight line from the origin at
    *heading* (deg, CARLA's yaw)."""
    ux, uy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    return [(step * i * ux, step * i * uy) for i in range(count)]


def _resolved(points: list[tuple[float, float]]) -> ResolvedTrajectory:
    """An untimed resolved path over *points*."""
    count = len(points)
    return ResolvedTrajectory(
        [x for x, _y in points], [y for _x, y in points], [0.0] * count, [None] * count
    )


def _rear_track(points: list[tuple[float, float]]) -> Any:
    """A FOLLOW run's rear-axle track over *points* (the axle 1.2 m behind,
    as the MKZ's), with no start heading, as ``_rig_pose`` builds it."""
    return _trajectory_run.rear_axle_track(_resolved(points), -1.2)


class TestFollowPullingAwayFromAStop:
    """A path whose first point is written twice -- a stop at its start, a
    recorded car that waits, then pulls away -- is followed as it is
    without the stop: its tangents look past the segment that does not move
    rather than take +x for it (#4449)."""

    @pytest.mark.parametrize("heading", [90.0, 135.0, 160.0, -160.0])
    def test_it_keeps_to_a_straight_path_whatever_its_heading(
        self, entity: _Entity, heading: float
    ) -> None:
        ux, uy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        points = _straight(heading)
        # A 2 s stop at the start, then 4 m/s along the line.
        vertices = [TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0), _at(0.0))]
        for x, y in points:
            along = math.hypot(x, y)
            vertices.append(
                TrajectoryVertex(CarlaWorldPose(x, y, 0.0), _at(2.0 + along / 4.0))
            )
        entity.actor.yaw = heading
        action = _route(
            "npc1",
            Trajectory("pull away", vertices),
            TrajectoryTiming(),
            RoutingMode.FOLLOW,
        )
        world: Any = _World()
        elapsed = 0.0
        worst = 0.0
        while elapsed < 15.0 and not action.finished:
            action.tick(world, elapsed)
            entity.actor.step(_DT, driven=True)
            elapsed += _DT
            x, y = entity.actor.x, entity.actor.y
            worst = max(worst, abs(-x * uy + y * ux))
        assert action.finished
        # It swerved 0.28-0.51 m off the line as it pulled away.
        assert worst < 0.02
        # The stop is kept: the track runs over every point, the repeated
        # one included, and the resolved path keeps its time.
        resolved = action._resolved
        track = action._rear_track
        assert resolved is not None and track is not None
        assert len(track.points) == len(resolved.xs) == len(vertices)
        assert resolved.times is not None
        assert list(resolved.times[:2]) == [0.0, 2.0]

    @pytest.mark.parametrize("heading", [90.0, 135.0, 160.0, -160.0])
    def test_the_track_starts_on_the_path_s_heading(self, heading: float) -> None:
        ux, uy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        points = _straight(heading)
        track = _rear_track([points[0], *points])
        assert track.tangents[0] == pytest.approx((ux, uy))
        for distance in (0.0, 1.0, 2.0, 10.0):
            _x, _y, hx, hy = track.body_pose(distance)
            assert (hx, hy) == pytest.approx((ux, uy), abs=1e-9)

    @pytest.mark.parametrize("where", ["middle", "end"])
    def test_a_point_written_twice_further_on_keeps_the_heading(
        self, where: str
    ) -> None:
        heading = 135.0
        ux, uy = math.cos(math.radians(heading)), math.sin(math.radians(heading))
        points = _straight(heading)
        repeated = 5 if where == "middle" else len(points) - 1
        points.insert(repeated, points[repeated])
        track = _rear_track(points)
        for tangent in track.tangents:
            assert tangent == pytest.approx((ux, uy))
        for k in range(int(track.length / 0.25) + 1):
            _x, _y, hx, hy = track.body_pose(0.25 * k)
            assert (hx, hy) == pytest.approx((ux, uy), abs=1e-9)

    def test_a_path_that_never_moves_faces_plus_x(self) -> None:
        points = [(3.0, 4.0)] * 3
        track = _rear_track(points)
        assert track.length == 0.0
        assert track.tangents == [(1.0, 0.0)] * 3
        assert track.pose(0.0) == (3.0, 4.0, 1.0, 0.0)
        assert track.body_pose(0.0) == (3.0, 4.0, 1.0, 0.0)
        # The controller's pose is the sample's own heading's.
        sample = _resolved(points).at_distance(0.0)
        pose = _trajectory_run.rear_axle_pose(track, -1.2, 0.0, sample)
        yaw = math.radians(sample.yaw)
        assert float(pose.position[0]) == pytest.approx(3.0 - 1.2 * math.cos(yaw))
        assert -float(pose.position[1]) == pytest.approx(4.0 - 1.2 * math.sin(yaw))


# ---------------------------------------------------------------------------
# Who: the lookup by kind and what an entity or actor may lack
# ---------------------------------------------------------------------------


class _Bare:
    """An entity with an actor and nothing else: no autopilot flag, no release."""

    def __init__(self, actor: Any) -> None:
        self.actor = actor


class _Raising:
    """An entity whose actor property fails with something else than a lookup."""

    @property
    def actor(self) -> Any:
        raise RuntimeError("the simulator is gone")


class _NoTypeId(_Actor):
    """An actor that has no type id at all."""

    def __getattribute__(self, name: str) -> Any:
        if name == "type_id":
            raise AttributeError(name)
        return super().__getattribute__(name)


class _GearlessControl:
    """A vehicle control as a test double reads it back: no gear."""

    def __init__(self) -> None:
        self.throttle = 0.0
        self.brake = 0.0
        self.steer = 0.0


class TestLookup:
    def test_a_vehicle_found_only_as_a_vehicle_is_moved(self) -> None:
        npc = _Entity(_Actor())
        register_vehicle_entity("npc7", npc)  # type: ignore[arg-type]
        try:
            action = _route("npc7", _line(), TrajectoryTiming())
            _run(action, npc.actor, 0.5)
        finally:
            unregister_entity("npc7")
        assert npc.actor.x == pytest.approx(5.0)
        assert npc.released == 1

    def test_a_pedestrian_found_only_as_a_pedestrian_is_moved(self) -> None:
        walker = _Entity(_Actor(type_id="walker.pedestrian.0001"))
        register_pedestrian_entity("walker7", walker)  # type: ignore[arg-type]
        try:
            action = _route("walker7", _line(), TrajectoryTiming())
            _run(action, walker.actor, 0.5)
        finally:
            unregister_entity("walker7")
        assert walker.actor.x > 4.0
        assert walker.actor.walker_controls[-1].speed > 0.0
        assert walker.released == 1

    def test_nobody_is_warned_about_and_waited_for(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        action = _route("nobody", _line(), TrajectoryTiming())
        with caplog.at_level("WARNING"):
            action.tick(_World(), 0.0)
        assert any("'nobody' not found" in r.getMessage() for r in caplog.records)
        assert not action.finished

    @pytest.mark.parametrize("entity", [object(), _Bare(None)])
    def test_an_entity_without_an_actor_is_warned_about(
        self, entity: Any, caplog: pytest.LogCaptureFixture
    ) -> None:
        register_entity("npc8", entity)
        try:
            action = _route("npc8", _line(), TrajectoryTiming())
            with caplog.at_level("WARNING"):
                action.tick(_World(), 0.0)
        finally:
            unregister_entity("npc8")
        assert any("'npc8' has no actor" in r.getMessage() for r in caplog.records)
        assert not action.finished

    def test_an_actor_property_failing_otherwise_is_not_swallowed(self) -> None:
        register_entity("npc8", _Raising())
        try:
            action = _route("npc8", _line(), TrajectoryTiming())
            with pytest.raises(RuntimeError, match="simulator is gone"):
                action.tick(_World(), 0.0)
            with pytest.raises(RuntimeError, match="simulator is gone"):
                _entity_actor("npc8")
        finally:
            unregister_entity("npc8")

    def test_an_entity_with_no_autopilot_flag_or_release_is_moved(self) -> None:
        bare = _Bare(_Actor())
        register_entity("npc8", bare)
        try:
            action = _route("npc8", _line(), TrajectoryTiming())
            _run(action, bare.actor, 0.5)
        finally:
            unregister_entity("npc8")
        assert bare.actor.x == pytest.approx(5.0)

    def test_an_entity_whose_release_is_none_is_moved(self) -> None:
        bare = _Bare(_Actor())
        bare.release_from_traffic = None  # type: ignore[attr-defined]
        register_entity("npc8", bare)
        try:
            action = _route("npc8", _line(), TrajectoryTiming())
            _run(action, bare.actor, 0.5)
        finally:
            unregister_entity("npc8")
        assert bare.actor.x == pytest.approx(5.0)

    def test_an_actor_without_a_type_id_is_a_vehicle(self) -> None:
        bare = _Bare(_NoTypeId())
        register_entity("npc8", bare)
        try:
            action = _route("npc8", _line(), TrajectoryTiming())
            _run(action, bare.actor, 0.5)
        finally:
            unregister_entity("npc8")
        assert bare.actor.x == pytest.approx(5.0)
        assert bare.actor.z == pytest.approx(0.0)  # not lifted by its middle
        assert bare.actor.walker_controls == []

    def test_a_control_without_a_gear_is_driven(self, entity: _Entity) -> None:
        entity.actor.control = _GearlessControl()
        entity.actor.vx = entity.actor.speed = 5.0
        action = _route(
            "npc1",
            _line(length=200.0, duration=None),
            mode=RoutingMode.FOLLOW,
        )
        _run(action, entity.actor, 1.0, driven=True)
        assert entity.actor.x > 3.0
        assert isinstance(entity.actor.control, carla.VehicleControl)

    def test_a_reference_is_found_as_a_vehicle_or_a_pedestrian(
        self, entity: _Entity
    ) -> None:
        walker = _Entity(_Actor(x=7.0, y=-3.0, type_id="walker.pedestrian.0001"))
        register_pedestrian_entity("walker7", walker)  # type: ignore[arg-type]
        try:
            action = _route("npc1", _line(), TrajectoryTiming())
            own = action._reference_pose(None)
            other = action._reference_pose("walker7")
            assert _entity_actor("walker7") is walker.actor
        finally:
            unregister_entity("walker7")
        assert (own.x, own.y) == pytest.approx((0.0, 0.0))
        assert (other.x, other.y) == pytest.approx((7.0, -3.0))
        assert _entity_actor("walker7") is None
        with pytest.raises(_ReferenceMissing):
            action._reference_pose("walker7")


class TestUntil:
    def test_the_default_ends_at_the_end_of_the_trajectory(self) -> None:
        action = _route("npc1", _line(), TrajectoryTiming())
        assert isinstance(action._until, _TrajectoryEnd)
        assert action._until.label == "routing_end"

    def test_a_given_condition_is_kept(self) -> None:
        until = AlwaysTrueCondition()
        action = _route("npc1", _line(), TrajectoryTiming(), until=until)
        assert action._until is until


# ---------------------------------------------------------------------------
# #4326: a FOLLOW vehicle is braked to a stop, not stopped in a tick
# ---------------------------------------------------------------------------

#: The hardest a car brakes on dry asphalt, about 1.2 g: a tick's speed lost
#: faster than this is no brake's doing.
_REALISTIC_DECEL_MPS2 = 12.0


class _From(BaseCondition):
    """Holds from scenario time *t* on."""

    def __init__(self, t: float) -> None:
        super().__init__(label="from")
        self._t = t

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        if elapsed >= self._t - 1e-9:
            return ScenarioResult(True, "", elapsed)
        return None


class _Resumed(_Entity):
    """A vehicle that counts its hand-backs to traffic."""

    def __init__(self, actor: _Actor) -> None:
        super().__init__(actor)
        self.resumed = 0

    def resume_traffic(self, world: Any) -> None:
        self.resumed += 1


@pytest.fixture
def moving() -> Iterator[_Resumed]:
    """A vehicle at 8 m/s along +x, its movement free for the run to take."""
    from autoware_carla_scenario.actions.base import reset_control_slots

    reset_control_slots()
    registered = _Resumed(_Actor(speed=8.0))
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")
    reset_control_slots()


def _drive_to_the_end(
    action: RoutingAction, actor: _Actor, seconds: float
) -> tuple[float, float, Optional[float]]:
    """Tick the action and the vehicle's physics for *seconds*: the hardest
    deceleration (m/s²) seen in one tick, the clock, and when it finished."""
    world, elapsed = _World(), 0.0
    worst, finished_at = 0.0, None
    for _ in range(int(round(seconds / _DT))):
        # Measured across the whole tick: the action's commands, then the world.
        before = actor.speed
        action.tick(world, elapsed)
        actor.step(_DT, driven=True)
        worst = max(worst, (before - actor.speed) / _DT)
        elapsed += _DT
        if finished_at is None and action.finished:
            finished_at = elapsed
    return worst, elapsed, finished_at


class TestFollowStopsOnItsBrakes:
    @pytest.mark.parametrize("duration", [None, 5.0], ids=["untimed", "timed"])
    def test_it_is_braked_to_a_stop_at_the_end(
        self, moving: _Resumed, duration: Optional[float]
    ) -> None:
        """8 m/s to the end of a 40 m path: braked to rest on its own brakes
        (the MKZ's about 7 m/s², a few metres past the end), never stopped in
        one tick by a velocity written over its physics."""
        action = _route(
            "npc1",
            _line(length=40.0, duration=duration),
            None if duration is None else TrajectoryTiming(),
            RoutingMode.FOLLOW,
        )
        actor = moving.actor
        worst, _, finished_at = _drive_to_the_end(action, actor, 9.0)
        assert finished_at is not None
        assert action.state is ActionState.COMPLETE
        assert worst < _REALISTIC_DECEL_MPS2
        assert actor.target_velocities == []
        assert actor.speed == 0.0
        assert actor.control.throttle == 0.0
        assert actor.control.brake == 1.0
        # v²/2a = 4.5 m past where it is in the arrival band (1 m short).
        assert 40.0 < actor.x < 45.0
        assert moving.resumed == 0

    def test_the_run_ends_once_it_is_at_rest(self, moving: _Resumed) -> None:
        """Held on the brake until it stops, as a brake check's end is: not
        let go still braking."""
        action = _route(
            "npc1", _line(length=40.0, duration=None), mode=RoutingMode.FOLLOW
        )
        actor = moving.actor
        world, elapsed = _World(), 0.0
        while actor.x < 39.0 and elapsed < 9.0:
            action.tick(world, elapsed)
            actor.step(_DT, driven=True)
            elapsed += _DT
        action.tick(world, elapsed)
        assert actor.speed > 5.0
        assert not action.finished
        assert action.state is ActionState.RUNNING
        assert actor.control.brake == 1.0

    def test_position_mode_is_still_stopped_at_the_end(self, entity: _Entity) -> None:
        """Placed kinematically, it is left at the end with no velocity."""
        action = _route("npc1", _line(), TrajectoryTiming())
        _run(action, entity.actor, 2.5)
        assert action.finished
        assert entity.actor.target_velocities[-1] == (0.0, 0.0)
        assert entity.actor.speed == 0.0
        assert entity.actor.control.brake == 1.0

    def test_not_stopping_at_the_end_it_ends_at_speed(self, moving: _Resumed) -> None:
        """stop_at_end=False: it ends the tick it arrives, still moving."""
        action = _route(
            "npc1",
            _line(length=40.0, duration=None),
            mode=RoutingMode.FOLLOW,
            stop_at_end=False,
        )
        actor = moving.actor
        world, elapsed = _World(), 0.0
        while not action.finished and elapsed < 9.0:
            action.tick(world, elapsed)
            actor.step(_DT, driven=True)
            elapsed += _DT
        assert action.finished
        assert 39.0 <= actor.x < 40.0 + 8.0 * _DT
        assert actor.speed > 7.0
        assert actor.control.brake < 1.0
        assert actor.target_velocities == []

    def test_the_stop_transition_brakes_it_rather_than_stops_it(
        self, moving: _Resumed
    ) -> None:
        """An until that ends the run mid-path: braked and handed back as it
        is, at speed, not stopped in a tick."""
        action = _route(
            "npc1",
            _line(length=400.0, duration=None),
            mode=RoutingMode.FOLLOW,
            until=_From(2.0),
        )
        actor = moving.actor
        # Ended at 2 s, and a tick on: two ticks on the brake (0.35 m/s each).
        worst, _, _ = _drive_to_the_end(action, actor, 2.1)
        assert action.state is ActionState.COMPLETE
        assert moving.resumed == 1
        assert worst < _REALISTIC_DECEL_MPS2
        assert actor.target_velocities == []
        assert actor.speed > 7.0
        assert actor.control.throttle == 0.0
        assert actor.control.brake == 1.0

    def test_the_stop_transition_still_stops_a_placed_vehicle(
        self, moving: _Resumed
    ) -> None:
        action = _route(
            "npc1",
            _line(length=400.0, duration=50.0),
            TrajectoryTiming(),
            until=_From(2.0),
        )
        _run(action, moving.actor, 2.5)
        assert action.state is ActionState.COMPLETE
        assert moving.resumed == 1
        assert moving.actor.target_velocities[-1] == (0.0, 0.0)
        assert moving.actor.control.brake == 1.0

    def test_an_until_holding_as_it_brakes_at_the_end_keeps_it(
        self, moving: _Resumed
    ) -> None:
        """It has arrived: held there, not handed back, as an until that
        holds after the end leaves it."""
        action = _route(
            "npc1",
            _line(length=40.0, duration=None),
            mode=RoutingMode.FOLLOW,
            until=_From(4.95),
        )
        actor = moving.actor
        _drive_to_the_end(action, actor, 6.0)
        assert action.state is ActionState.COMPLETE
        assert moving.resumed == 0
        assert actor.target_velocities == []
        assert actor.control.brake == 1.0


class _Creeping(_Actor):
    """A vehicle never slower than 0.5 m/s, braked or not: pushed along, or
    its measured speed noisy."""

    def step(self, dt: float, *, driven: bool) -> None:
        super().step(dt, driven=driven)
        if self.speed < 0.5:
            heading = math.radians(self.yaw)
            self.speed = 0.5
            self.vx, self.vy = 0.5 * math.cos(heading), 0.5 * math.sin(heading)


def _stronger_brakes(actor: _Actor, factor: float) -> None:
    """Give *actor* brakes *factor* times what its physics control reads:
    a vehicle the powertrain model misjudges."""
    model = actor.powertrain
    actor.powertrain = dataclasses.replace(
        model,
        wheel_brake_torques_nm=tuple(
            factor * torque for torque in model.wheel_brake_torques_nm
        ),
    )


class TestFollowStopsWithinItsBound:
    """With an end_deceleration (the scenario's bound for its kind of road
    user), the stop at the end is braked no harder than it."""

    def _bounded(self, bound: float, **kwargs: Any) -> RoutingAction:
        return _route(
            "npc1",
            _line(length=40.0, duration=None),
            mode=RoutingMode.FOLLOW,
            end_deceleration=bound,
            **kwargs,
        )

    def test_it_brakes_no_harder_than_the_bound_and_stops_past_the_end(
        self, moving: _Resumed
    ) -> None:
        """8 m/s at a 3 m/s² bound: no tick slows it harder, and it comes to
        rest v²/2a = 10.7 m on from where it began to brake, not the 4.5 m
        of full brake."""
        action = self._bounded(3.0)
        actor = moving.actor
        worst, _, finished_at = _drive_to_the_end(action, actor, 12.0)
        assert finished_at is not None
        assert action.state is ActionState.COMPLETE
        assert worst <= 3.0 * 1.001
        assert actor.speed == 0.0
        # Braked from the arrival band (1 m short of the end).
        assert 39.0 + 8.0**2 / (2 * 3.0) - 0.5 < actor.x < 39.0 + 8.0**2 / 6.0 + 0.5
        # At rest: held on full brake, which takes nothing more off.
        assert (actor.control.throttle, actor.control.brake) == (0.0, 1.0)
        assert actor.target_velocities == []
        assert moving.resumed == 0

    def test_it_stops_as_soon_as_the_bound_allows(self, moving: _Resumed) -> None:
        """Braked at the bound, not under it: at rest within a tick or two of
        v0 / a."""
        action = self._bounded(4.0)
        actor = moving.actor
        world, elapsed, began = _World(), 0.0, None
        while not action.finished and elapsed < 12.0:
            action.tick(world, elapsed)
            if began is None and action._braking_to_end:
                began = elapsed
            actor.step(_DT, driven=True)
            elapsed += _DT
        assert began is not None and action.finished
        assert elapsed - began == pytest.approx(8.0 / 4.0, abs=3 * _DT)

    def test_a_vehicle_the_model_misjudges_is_still_held_to_the_bound(
        self, moving: _Resumed
    ) -> None:
        """Brakes half again as strong as the model reads: after the first
        tick at the end (braked by the model alone), the brake is scaled down
        to what gives the bound, to within 1 %."""
        actor = moving.actor
        _stronger_brakes(actor, 1.5)
        action = self._bounded(3.0)
        world, elapsed, slowed = _World(), 0.0, []
        while not action.finished and elapsed < 12.0:
            before, braking = actor.speed, action._braking_to_end
            action.tick(world, elapsed)
            actor.step(_DT, driven=True)
            if braking and action._braking_to_end:
                slowed.append((before - actor.speed) / _DT)
            elapsed += _DT
        assert action.finished
        assert actor.speed == 0.0
        assert max(slowed) <= 3.0 * 1.01

    def test_brakes_the_model_reads_too_weak_for_the_bound_are_held_to_it(
        self, moving: _Resumed
    ) -> None:
        """Brakes half again as strong as the model reads, and a bound past
        the model's full brake (the MKZ's 7 m/s²) but short of the real one:
        the model asks for more than full brake, the first tick at the end
        is on full brake, and from the next on the brake is eased to what
        gives the bound, not left on full brake to the stop."""
        actor = moving.actor
        _stronger_brakes(actor, 1.5)
        bound = 9.0
        action = self._bounded(bound)
        world, elapsed, slowed = _World(), 0.0, []
        while not action.finished and elapsed < 12.0:
            before, braking = actor.speed, action._braking_to_end
            action.tick(world, elapsed)
            actor.step(_DT, driven=True)
            if braking and action._braking_to_end:
                slowed.append((before - actor.speed) / _DT)
            elapsed += _DT
        assert action.finished
        assert actor.speed == 0.0
        assert slowed
        assert max(slowed) <= bound * 1.01

    def test_a_bound_past_what_its_brakes_give_is_full_brake(
        self, moving: _Resumed
    ) -> None:
        """A bound harder than the MKZ's 7 m/s²: braked as without one."""
        action = self._bounded(20.0)
        actor = moving.actor
        world, elapsed = _World(), 0.0
        while not action._braking_to_end and elapsed < 9.0:
            action.tick(world, elapsed)
            actor.step(_DT, driven=True)
            elapsed += _DT
        action.tick(world, elapsed)
        assert (actor.control.throttle, actor.control.brake) == (0.0, 1.0)
        _drive_to_the_end(action, actor, 3.0)
        assert 40.0 < actor.x < 45.0

    def test_taken_over_as_it_brakes_it_is_left_on_the_bounded_brake(
        self, moving: _Resumed
    ) -> None:
        """An action taking it over mid-stop finds it on the brake that held
        it to the bound, not on full brake."""
        action = self._bounded(3.0)
        actor = moving.actor
        world, elapsed = _World(), 0.0
        while not action._braking_to_end and elapsed < 9.0:
            action.tick(world, elapsed)
            actor.step(_DT, driven=True)
            elapsed += _DT
        action.tick(world, elapsed)
        braked = actor.control.brake
        assert 0.0 < braked < 1.0
        action._stop_overridden(world, "another")
        assert actor.control.brake == pytest.approx(braked)
        assert action.finished

    def test_one_that_never_comes_to_rest_ends_when_it_should_have_stopped(
        self, moving: _Resumed, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Pushed along at 0.5 m/s: the run ends, left on the brake, once
        braked v0 / a and two ticks from where it began to brake."""
        creeping = _Creeping(speed=8.0)
        moving.actor = creeping
        action = self._bounded(3.0)
        world, elapsed, began, arrived = _World(), 0.0, None, 0.0
        while not action.finished and elapsed < 12.0:
            if began is None:
                arrived = creeping.speed
            action.tick(world, elapsed)
            if began is None and action._braking_to_end:
                began = elapsed
            creeping.step(_DT, driven=True)
            elapsed += _DT
        assert began is not None and action.finished
        assert creeping.speed >= 0.5
        assert elapsed - began == pytest.approx(arrived / 3.0 + 2 * _DT, abs=1.5 * _DT)
        assert "still moving" in caplog.text

    def test_no_bound_is_full_brake_as_before(self, moving: _Resumed) -> None:
        action = _route(
            "npc1", _line(length=40.0, duration=None), mode=RoutingMode.FOLLOW
        )
        assert action.end_deceleration is None
        worst, _, _ = _drive_to_the_end(action, moving.actor, 9.0)
        assert worst > 6.0
        assert 40.0 < moving.actor.x < 45.0

    @pytest.mark.parametrize("bound", [0.0, -1.0, math.nan, math.inf, True, "3"])
    def test_a_bound_that_is_no_positive_number_is_refused(self, bound: Any) -> None:
        with pytest.raises(ValueError, match="end_deceleration"):
            self._bounded(bound)

    def test_a_bound_is_set_and_cleared(self) -> None:
        action = _route("npc1", _line(), mode=RoutingMode.FOLLOW)
        action.bound_end_deceleration(2)
        assert action.end_deceleration == 2.0
        action.bound_end_deceleration(None)
        assert action.end_deceleration is None


class TestFollowBrakingAtTheEnd:
    """What else goes on while a FOLLOW vehicle brakes to rest at the end."""

    def _braking(self, moving: _Resumed) -> tuple[RoutingAction, float]:
        """A run along 40 m at 8 m/s, ticked until it brakes at the end."""
        action = _route(
            "npc1", _line(length=40.0, duration=None), mode=RoutingMode.FOLLOW
        )
        world, elapsed = _World(), 0.0
        while not action._braking_to_end and elapsed < 9.0:
            action.tick(world, elapsed)
            moving.actor.step(_DT, driven=True)
            elapsed += _DT
        assert action._braking_to_end
        return action, elapsed

    def test_an_action_after_it_takes_the_vehicle_over_without_overriding(
        self, moving: _Resumed
    ) -> None:
        """A second routing fired as the first brakes at the end: no
        ControlConflictError, the second drives on, the first ends as an
        arrived run (not handed back), and nothing stops it in a tick."""
        first = _route(
            "npc1",
            _line(length=40.0, duration=None),
            mode=RoutingMode.FOLLOW,
            label="first",
        )
        onward = Trajectory(
            "onward",
            [
                TrajectoryVertex(CarlaWorldPose(x, 0.0, 0.0, yaw=0.0), None)
                for x in (40.0, 120.0, 200.0)
            ],
        )
        second = _route(
            "npc1",
            onward,
            mode=RoutingMode.FOLLOW,
            condition=_From(5.2),
            speed=5.0,
            label="second",
        )
        actor = moving.actor
        world, elapsed, worst = _World(), 0.0, 0.0
        braking_when_taken = False
        while elapsed < 9.0:
            before = actor.speed
            if abs(elapsed - 5.2) < _DT / 2:
                braking_when_taken = first._braking_to_end
            first.tick(world, elapsed)
            second.tick(world, elapsed)
            actor.step(_DT, driven=True)
            worst = max(worst, (before - actor.speed) / _DT)
            elapsed += _DT
        assert braking_when_taken
        assert first.state is ActionState.COMPLETE
        assert first.finished
        assert second.state is ActionState.RUNNING
        assert moving.resumed == 0
        assert worst < _REALISTIC_DECEL_MPS2
        assert actor.target_velocities == []
        # Driven on by the second at its 5 m/s.
        assert actor.x > 50.0
        assert actor.speed == pytest.approx(5.0, abs=0.5)

    def test_a_vehicle_that_never_stops_ends_its_run_after_a_bound(self) -> None:
        """Never below 0.5 m/s: the run ends after max(2 s, v0/3 + 1 s) of
        braking (3.7 s from 8 m/s), left on the brake."""
        from autoware_carla_scenario.actions.base import reset_control_slots

        reset_control_slots()
        registered = _Resumed(_Creeping(speed=8.0))
        register_entity("npc1", registered)
        try:
            action, braked_at = self._braking(registered)
            until = action._brake_until
            world, elapsed = _World(), braked_at
            while not action.finished and elapsed < 20.0:
                action.tick(world, elapsed)
                registered.actor.step(_DT, driven=True)
                elapsed += _DT
        finally:
            unregister_entity("npc1")
            reset_control_slots()
        assert action.finished
        assert registered.actor.speed == pytest.approx(0.5)
        # Braked from about 8 m/s on the tick before braked_at: 3.7 s.
        assert until - (braked_at - _DT) == pytest.approx(8.0 / 3.0 + 1.0, abs=0.1)
        # Ended on the first tick at or after the bound.
        assert until - 1e-9 <= elapsed - _DT < until + _DT
        assert registered.actor.control.brake == 1.0
        assert registered.actor.target_velocities == []

    def test_a_retime_while_it_brakes_at_the_end_is_refused(
        self, moving: _Resumed
    ) -> None:
        action, elapsed = self._braking(moving)
        why = action._retime_path(5.0, 2.0, elapsed)
        assert "no run under way" in why

    @pytest.mark.parametrize(
        ("x0", "y0"), [(33.0, 0.8), (31.0, -0.6)], ids=["left", "right"]
    )
    def test_it_brakes_along_a_straight_end_from_an_offset_approach(
        self, x0: float, y0: float
    ) -> None:
        """Started a few metres short of the end and off the path, it reaches
        the end still converging on it -- where the follower's target has
        collapsed onto the end point and its last steer is a correction --
        and is braked along the path's line, not swerving across it."""
        from autoware_carla_scenario.actions.base import reset_control_slots

        reset_control_slots()
        registered = _Resumed(_Actor(x=x0, y=y0, speed=8.0))
        register_entity("npc1", registered)
        actor = registered.actor
        try:
            action = _route(
                "npc1",
                _line(length=40.0, duration=None),
                mode=RoutingMode.FOLLOW,
                initial_distance_offset=x0,
            )
            world, elapsed = _World(), 0.0
            while not action._braking_to_end and elapsed < 9.0:
                action.tick(world, elapsed)
                actor.step(_DT, driven=True)
                elapsed += _DT
            assert action._braking_to_end
            start_y = actor.y
            widest = abs(actor.y)
            while not action.finished and elapsed < 15.0:
                action.tick(world, elapsed)
                actor.step(_DT, driven=True)
                elapsed += _DT
                widest = max(widest, abs(actor.y))
        finally:
            unregister_entity("npc1")
            reset_control_slots()
        assert action.finished
        assert actor.speed == 0.0
        # Within a few centimetres of where it started braking from the
        # path's line all the way (heading 8 degrees across it, it swings a
        # little wide first), and stopped on it heading along it (its last
        # steer held, it ended 0.26 m off or 6 degrees across).
        assert widest <= max(abs(start_y), 0.1) + 0.05
        assert abs(actor.y) < 0.1
        assert abs(actor.yaw) < 3.0


class TestFollowTakenOverAsItBrakes:
    """A run taken over while it brakes at the end ends as an arrived one:
    through endTransition, then as *once* says."""

    def _taken_over(self, moving: _Resumed, **kwargs: Any) -> tuple[Any, ...]:
        """A run along 40 m at 8 m/s, a second routing fired at 5.2 s (as it
        brakes at the end), and the first one's state on each tick after."""
        first = _route(
            "npc1",
            _line(length=40.0, duration=None),
            mode=RoutingMode.FOLLOW,
            label="first",
            **kwargs,
        )
        onward = Trajectory(
            "onward",
            [
                TrajectoryVertex(CarlaWorldPose(x, 0.0, 0.0, yaw=0.0), None)
                for x in (40.0, 120.0)
            ],
        )
        second = _route(
            "npc1",
            onward,
            mode=RoutingMode.FOLLOW,
            condition=_From(5.2),
            speed=5.0,
            label="second",
        )
        ended = ActionStateCondition(
            "first", ActionState.END_TRANSITION, {"first": first}
        )
        world, elapsed = _World(), 0.0
        states: list[tuple[float, ActionState]] = []
        seen_ending: list[float] = []
        while elapsed < 6.0:
            first.tick(world, elapsed)
            second.tick(world, elapsed)
            if ended.check(world, elapsed) is not None:
                seen_ending.append(elapsed)
            if elapsed > 5.2 - 1e-9:
                states.append((elapsed, first.state))
            moving.actor.step(_DT, driven=True)
            elapsed += _DT
        return first, second, states, seen_ending

    def test_an_end_transition_condition_sees_it(self, moving: _Resumed) -> None:
        first, second, states, seen = self._taken_over(moving)
        assert seen and seen[0] == pytest.approx(5.2)
        assert states[0][1] is ActionState.END_TRANSITION
        assert states[1][1] is ActionState.COMPLETE
        assert first.finished
        assert second.state is ActionState.RUNNING
        assert moving.resumed == 0

    def test_a_repeating_run_is_armed_again(self, moving: _Resumed) -> None:
        """once=False: back in standby, as after arrival, not retired."""
        first, second, states, _ = self._taken_over(
            moving, once=False, condition=_Before(0.01)
        )
        assert states[0][1] is ActionState.END_TRANSITION
        assert states[1][1] is ActionState.STANDBY
        assert first.state is ActionState.STANDBY
        assert second.state is ActionState.RUNNING


class _Before(BaseCondition):
    """Holds before scenario time *t* only."""

    def __init__(self, t: float) -> None:
        super().__init__(label="before")
        self._t = t

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        if elapsed < self._t:
            return ScenarioResult(True, "", elapsed)
        return None


# ---------------------------------------------------------------------------
# FOLLOW mode: timed stops before the end (#4452)
# ---------------------------------------------------------------------------


def _timed_line(points: list[tuple[float, float]]) -> Trajectory:
    """A timed path along CARLA +x through ``(x, t)`` *points*."""
    return Trajectory(
        "stops",
        [
            TrajectoryVertex(CarlaWorldPose(x, 0.0, 0.0, yaw=0.0), _at(t))
            for x, t in points
        ],
    )


def _follow_timed(
    entity: _Entity, trajectory: Trajectory, seconds: float
) -> tuple[list[tuple[float, float, float, float]], RoutingAction]:
    """Follow *trajectory* for up to *seconds*, or until it ends: every tick's
    ``(clock after it, x, speed, brake)``, and the action."""
    action = _route("npc1", trajectory, TrajectoryTiming(), RoutingMode.FOLLOW)
    world: Any = _World()
    elapsed = 0.0
    ticks = []
    while elapsed < seconds and not action.finished:
        action.tick(world, elapsed)
        entity.actor.step(_DT, driven=True)
        elapsed += _DT
        actor = entity.actor
        ticks.append((elapsed, actor.x, actor.speed, actor.control.brake))
    return ticks, action


class TestFollowTimedStops:
    def test_a_stop_at_the_start_holds_then_pulls_away(self, entity: _Entity) -> None:
        # The same point twice, 2 s apart, then 10 m in 2.5 s.  It crept
        # 2.5 m forward under throttle through the stop, with no brake.
        ticks, action = _follow_timed(
            entity, _timed_line([(0, 0), (0, 2), (10, 4.5)]), 9.0
        )
        # The world steps after the tick that drives it, so the last stamp
        # held is the departure's own.
        waiting = [tick for tick in ticks if tick[0] <= 2.0 + 1e-9]
        assert waiting
        assert max(abs(x) for _, x, _, _ in waiting) < 0.05
        assert all(brake == 1.0 for *_, brake in waiting)
        assert any(x > 0.05 for _, x, _, _ in ticks)
        # Then to the end: late by what the car takes to reach a plan that
        # starts at 4 m/s from rest, then braked to a stop there (#4326).
        assert action.finished
        assert entity.actor.x == pytest.approx(10.0, abs=1.0)
        assert ticks[-1][0] < 4.5 + 1.5

    def test_a_stop_in_the_middle_is_stood_at(self, entity: _Entity) -> None:
        # 10 m in 2.5 s, 2 s at x=10, 10 m in 2.5 s.  It drove through the
        # stop at 2.9 m/s and was 13.6 m on at its departure.
        ticks, action = _follow_timed(
            entity, _timed_line([(0, 0), (10, 2.5), (10, 4.5), (20, 7)]), 11.0
        )
        window = [tick for tick in ticks if 2.5 <= tick[0] <= 4.5 + 1e-9]
        # Not run past it: braked where it comes to rest on the stop.
        assert max(x for _, x, _, _ in window) < 10.0 + 0.1
        # A step to 4 m/s from rest, it comes late (about 2.5 m behind at the
        # arrival time), and stands on the brake by 1.1 s into the window
        # (3.6 s), within a few centimetres of the stop, until the departure.
        standing = [tick for tick in window if tick[0] >= 3.6 - 1e-9]
        assert standing
        for _, x, speed, brake in standing:
            assert x == pytest.approx(10.0, abs=0.1)
            assert speed == 0.0
            assert brake == 1.0
        # Pulled away after the departure, and on to the end.
        assert any(t > 4.5 and x > 10.5 for t, x, _, _ in ticks)
        assert action.finished
        assert entity.actor.x == pytest.approx(20.0, abs=1.0)

    def test_a_resampled_recording_s_pauses_are_driven_through(
        self, entity: _Entity
    ) -> None:
        # A recording at 4 m/s resampled onto a tick twice as fast: every
        # sample written twice, 0.05 s apart.  Pauses that short are not
        # stops (the model's _STOP_MIN_S): never braked for.
        points = []
        for step in range(51):
            x, t = 0.4 * step, 0.1 * step
            points += [(x, t), (x, t + 0.05)]
        entity.actor.vx = entity.actor.speed = 4.0
        ticks, action = _follow_timed(entity, _timed_line(points[:-1]), 8.0)
        before_end = [tick for tick in ticks if tick[1] < 20.0 - 1.5]
        assert before_end
        assert all(brake < 1.0 for *_, brake in before_end)
        assert min(speed for _, _, speed, _ in before_end[10:]) > 3.0
        assert action.finished


class TestTheRunAssignsItsRoute:
    """A run moving its entity along a path assigns it that path as its
    route (``coordinate.assigned_route``), which a lane-frame condition
    measured from the entity measures along, until the run is closed."""

    def test_a_follow_run_assigns_its_path_from_its_start_to_its_close(
        self, moving: _Resumed
    ) -> None:
        from autoware_carla_scenario.coordinate.assigned_route import (
            assigned_route,
        )

        action = _route(
            "npc1", _line(length=40.0, duration=None), mode=RoutingMode.FOLLOW
        )
        actor = moving.actor
        assert assigned_route("npc1", actor.id) is None
        action.tick(_World(), 0.0)
        path = assigned_route("npc1", actor.id)
        assert path is not None
        assert path.length == pytest.approx(40.0)
        action.close()
        assert assigned_route("npc1", actor.id) is None

    def test_a_reset_forgets_it(self, entity: _Entity) -> None:
        from autoware_carla_scenario.coordinate.assigned_route import (
            assigned_route,
        )

        action = _route("npc1", _line(), TrajectoryTiming())
        action.tick(_World(), 0.0)
        assert assigned_route("npc1", entity.actor.id) is not None
        action.reset()
        assert assigned_route("npc1", entity.actor.id) is None
