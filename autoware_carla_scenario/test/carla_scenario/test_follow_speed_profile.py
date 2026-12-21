"""Deterministic acceleration along a path: a routing run's speed profile and
the Change Path Speed card (``FollowSpeedAction``) that retimes it.

The timing math (:class:`SpeedRamp`) on its own; then a ``RoutingAction`` in
``position`` mode, which places the entity on the profile exactly, and in
``follow`` mode on the simulated MKZ of ``test_routing_trajectory_action``
(its pedals through the powertrain model, the world a kinematic bicycle), which
measures how closely the controller brakes at the profile's rate; then the
card, its spec and builder, and the validator's checks.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterator
from typing import Any, Optional

import pytest

from autoware_carla_scenario import (
    CarlaWorldPose,
    ElapsedTimeCondition,
    FollowSpeedAction,
    RoutingAction,
    RoutingMode,
    Trajectory,
    TrajectoryTimeCondition,
    TrajectoryTiming,
    TrajectoryVertex,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions._speed_profile import SpeedRamp
from autoware_carla_scenario.authoring import registry
from autoware_carla_scenario.authoring.builders import instantiate_action
from autoware_carla_scenario.authoring.compiler import BuildContext, compile_document
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Assertions,
    ConditionNode,
    Entity,
    ScenarioDocument,
    SpawnSpec,
    VertexCondition,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions import AlwaysTrueCondition
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity

from .test_routing_trajectory_action import _DT, _Actor, _Entity, _World


def _line(length: float = 400.0) -> Trajectory:
    """A straight untimed path along CARLA +x."""
    return Trajectory(
        "line",
        [
            TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
            TrajectoryVertex(CarlaWorldPose(length, 0.0, 0.0, yaw=0.0)),
        ],
    )


@pytest.fixture
def car() -> Iterator[_Entity]:
    registered = _Entity(_Actor())
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")


def _tick(
    actions: list[Any],
    actor: _Actor,
    seconds: float,
    *,
    start: float = 0.0,
    driven: bool = False,
    speeds: Optional[list[float]] = None,
) -> float:
    """Tick *actions* and the world for *seconds*; return the clock.  The
    actor's speed after each tick is appended to *speeds*."""
    world = _World()
    elapsed = start
    for _ in range(int(round(seconds / _DT))):
        for action in actions:
            action.tick(world, elapsed)
        actor.step(_DT, driven=driven)
        elapsed += _DT
        if speeds is not None:
            speeds.append(math.hypot(actor.vx, actor.vy))
    return elapsed


# ---------------------------------------------------------------------------
# The timing math
# ---------------------------------------------------------------------------


class TestSpeedRamp:
    def test_a_ramp_up_integrates_exactly(self) -> None:
        ramp = SpeedRamp(start=1.0, initial=0.0, target=10.0, rate=2.0)
        assert ramp.duration == pytest.approx(5.0)
        assert ramp.ramp_distance == pytest.approx(25.0)
        assert ramp.speed_at(0.5) == 0.0
        assert ramp.speed_at(3.0) == pytest.approx(4.0)
        assert ramp.speed_at(9.0) == pytest.approx(10.0)
        # s = ½ a t² during, then the cruise speed on.
        assert ramp.distance_at(3.0) == pytest.approx(4.0)
        assert ramp.distance_at(8.0) == pytest.approx(25.0 + 10.0 * 2.0)

    def test_a_ramp_down_integrates_exactly(self) -> None:
        ramp = SpeedRamp(start=0.0, initial=20.0, target=10.0, rate=4.0)
        assert ramp.duration == pytest.approx(2.5)
        assert ramp.speed_at(1.0) == pytest.approx(16.0)
        assert ramp.distance_at(1.0) == pytest.approx(20.0 - 2.0)
        assert ramp.distance_at(2.5) == pytest.approx(37.5)
        assert not ramp.at_rest(100.0)

    def test_a_stop_holds_where_it_stops(self) -> None:
        # CCRb: 50 km/h at -4 m/s² stops in 3.47 s, 48.2 m on.
        v0 = 50.0 / 3.6
        ramp = SpeedRamp(start=2.0, initial=v0, target=0.0, rate=4.0)
        assert ramp.stops
        assert ramp.end == pytest.approx(2.0 + v0 / 4.0)
        assert ramp.ramp_distance == pytest.approx(v0 * v0 / 8.0)
        assert ramp.distance_at(60.0) == pytest.approx(ramp.ramp_distance)
        assert ramp.speed_at(60.0) == 0.0
        assert ramp.at_rest(ramp.end) and not ramp.at_rest(ramp.end - 0.01)
        # Never further than where it stands.
        assert ramp.time_into(ramp.ramp_distance + 0.1) is None

    @pytest.mark.parametrize(
        ("initial", "target", "rate"),
        [(0.0, 10.0, 2.0), (13.9, 0.0, 4.0), (5.0, 15.0, 1.5), (8.0, 8.0, 3.0)],
    )
    def test_the_time_to_cover_inverts_the_distance(
        self, initial: float, target: float, rate: float
    ) -> None:
        ramp = SpeedRamp(start=0.5, initial=initial, target=target, rate=rate)
        for ahead in (0.0, 0.3, 4.0, 17.0):
            took = ramp.time_into(ahead)
            if took is None:
                assert ramp.stops
                continue
            assert ramp.distance_at(ramp.start + took) == pytest.approx(ahead, abs=1e-9)

    @pytest.mark.parametrize(
        ("initial", "target", "rate"),
        [
            (-1.0, 5.0, 1.0),
            (1.0, -5.0, 1.0),
            (1.0, 5.0, 0.0),
            (1.0, 5.0, -2.0),
            (math.nan, 5.0, 1.0),
            (1.0, math.inf, 1.0),
            (True, 5.0, 1.0),
        ],
    )
    def test_numbers_out_of_range_are_refused(
        self, initial: float, target: float, rate: float
    ) -> None:
        with pytest.raises(ValueError):
            SpeedRamp(0.0, initial, target, rate)


# ---------------------------------------------------------------------------
# The routing run's profile
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_an_acceleration_with_a_time_reference_is_refused(self) -> None:
        timed = Trajectory(
            "timed",
            [
                TrajectoryVertex(
                    CarlaWorldPose(0.0, 0.0, 0.0), TrajectoryTimeCondition(0.0)
                ),
                TrajectoryVertex(
                    CarlaWorldPose(9.0, 0.0, 0.0), TrajectoryTimeCondition(3.0)
                ),
            ],
        )
        with pytest.raises(ValueError, match="time reference"):
            RoutingAction(
                "npc1",
                trajectory=timed,
                mode=RoutingMode.FOLLOW,
                time_reference=TrajectoryTiming(),
                acceleration=2.0,
            )

    def test_an_acceleration_on_a_gated_path_is_refused(self) -> None:
        gated = Trajectory(
            "gated",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0)),
                TrajectoryVertex(
                    CarlaWorldPose(9.0, 0.0, 0.0), ElapsedTimeCondition(3.0, label="t")
                ),
            ],
        )
        with pytest.raises(ValueError, match="waypoint conditions"):
            RoutingAction(
                "npc1", trajectory=gated, mode=RoutingMode.FOLLOW, acceleration=2.0
            )

    def test_an_initial_speed_needs_an_acceleration(self) -> None:
        with pytest.raises(ValueError, match="give acceleration too"):
            RoutingAction(
                "npc1", trajectory=_line(), mode=RoutingMode.FOLLOW, initial_speed=3.0
            )

    def test_driver_mode_takes_no_profile(self) -> None:
        with pytest.raises(ValueError, match="driver mode"):
            RoutingAction("npc1", trajectory=_line(), acceleration=2.0)

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("acceleration", 0.0),
            ("acceleration", -4.0),
            ("acceleration", math.nan),
            ("acceleration", True),
            ("initial_speed", -1.0),
            ("initial_speed", math.inf),
        ],
    )
    def test_numbers_out_of_range_are_refused(self, name: str, value: float) -> None:
        kwargs: dict[str, Any] = {name: value}
        if name == "initial_speed":
            kwargs["acceleration"] = 2.0
        with pytest.raises(ValueError, match=name):
            RoutingAction(
                "npc1", trajectory=_line(), mode=RoutingMode.POSITION, **kwargs
            )

    def test_without_a_profile_it_goes_as_before(self, car: _Entity) -> None:
        car.actor.vx = car.actor.speed = 4.0
        action = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        _tick([action], car.actor, 1.0)
        assert car.actor.x == pytest.approx(4.0)


class TestPositionProfile:
    def test_it_pulls_away_at_the_rate(self, car: _Entity) -> None:
        # CCCscp: from a standstill at 2 m/s² to 10 m/s, then constant.
        action = RoutingAction(
            "npc1",
            trajectory=_line(),
            mode=RoutingMode.POSITION,
            speed=10.0,
            acceleration=2.0,
        )
        speeds: list[float] = []
        _tick([action], car.actor, 3.0, speeds=speeds)
        # Placed at the start of each tick: the pose after 3 s of ticks is
        # where the profile is at 2.95 s.
        assert car.actor.x == pytest.approx(
            0.5 * 2.0 * (3.0 - _DT) ** 2 + 2.0 * (3.0 - _DT) * _DT, abs=0.2
        )
        assert speeds[-1] == pytest.approx(2.0 * (3.0 - _DT))
        _tick([action], car.actor, 5.0, start=3.0, speeds=speeds)
        assert speeds[-1] == pytest.approx(10.0)
        # Exactly the profile's distance by 8 s: 25 m of ramp, then 30 m.
        assert action._distance == pytest.approx(25.0 + 10.0 * 3.0, abs=1e-6)

    def test_an_initial_speed_starts_the_ramp(self, car: _Entity) -> None:
        action = RoutingAction(
            "npc1",
            trajectory=_line(),
            mode=RoutingMode.POSITION,
            speed=4.0,
            initial_speed=12.0,
            acceleration=4.0,
        )
        _tick([action], car.actor, 2.0)
        # 12 -> 4 m/s in 2 s covers 16 m.
        assert action._distance == pytest.approx(16.0, abs=1e-6)

    def test_the_initial_speed_defaults_to_the_entitys_own(self, car: _Entity) -> None:
        car.actor.vx = car.actor.speed = 6.0
        action = RoutingAction(
            "npc1",
            trajectory=_line(),
            mode=RoutingMode.POSITION,
            speed=2.0,
            acceleration=2.0,
        )
        _tick([action], car.actor, 2.0)
        assert action._distance == pytest.approx(8.0, abs=1e-6)

    def test_a_stop_is_held_on_the_path_and_the_run_goes_on(self, car: _Entity) -> None:
        # 14 m/s, which the velocity's float32 holds exactly.
        v0 = 14.0
        car.actor.vx = car.actor.speed = v0
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.POSITION)
        brake = FollowSpeedAction(
            "npc1", 0.0, 4.0, ElapsedTimeCondition(1.0, label="t"), label="brake"
        )
        speeds: list[float] = []
        _tick([route, brake], car.actor, 8.0, speeds=speeds)
        stop = v0 * 1.0 + v0 * v0 / 8.0
        assert route._distance == pytest.approx(stop, abs=1e-6)
        assert speeds[-1] == 0.0
        assert route.state is ActionState.RUNNING
        assert brake.state is ActionState.COMPLETE
        # The deceleration between ticks is the rate, exactly (to the
        # velocity's float32), while braking.
        braking = [(a - b) / _DT for a, b in zip(speeds, speeds[1:]) if 0.0 < b < a]
        assert braking and all(d == pytest.approx(4.0, abs=1e-3) for d in braking)

    def test_a_retime_mid_run_ramps_from_the_profiles_speed(self, car: _Entity) -> None:
        # Pulling away at 1 m/s² to 10 m/s, retimed at 4 s (4 m/s by then)
        # to 2 m/s at 0.5 m/s²: down, not up, from the profile's own speed.
        route = RoutingAction(
            "npc1",
            trajectory=_line(),
            mode=RoutingMode.POSITION,
            speed=10.0,
            initial_speed=0.0,
            acceleration=1.0,
        )
        retime = FollowSpeedAction(
            "npc1", 2.0, 0.5, ElapsedTimeCondition(4.0, label="t")
        )
        _tick([route, retime], car.actor, 10.0)
        ramp = route._ramp
        assert ramp is not None
        assert ramp.start == pytest.approx(4.0)
        assert ramp.initial == pytest.approx(4.0)
        assert ramp.target == 2.0
        assert ramp.speed_at(10.0) == pytest.approx(2.0)


class TestFollowProfile:
    def test_the_controller_brakes_at_the_rate_and_holds(self, car: _Entity) -> None:
        # CCRb on the simulated MKZ: 50 km/h, then -4 m/s² to a standstill.
        v0 = 50.0 / 3.6
        car.actor.vx = car.actor.speed = v0
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.FOLLOW)
        brake = FollowSpeedAction(
            "npc1", 0.0, 4.0, ElapsedTimeCondition(2.0, label="t")
        )
        speeds: list[float] = []
        _tick([route, brake], car.actor, 2.0, driven=True, speeds=speeds)
        start_x = car.actor.x
        assert speeds[-1] == pytest.approx(v0, abs=0.3)
        braking: list[float] = []
        _tick([route, brake], car.actor, 6.0, start=2.0, driven=True, speeds=braking)
        # Mean deceleration from 1 s in to just before the stop.
        at_1s = braking[int(1.0 / _DT) - 1]
        at_3s = braking[int(3.0 / _DT) - 1]
        assert (at_1s - at_3s) / 2.0 == pytest.approx(4.0, abs=0.1)
        # -4 m/s² reached at once: a second in, 4 m/s slower.
        assert v0 - at_1s == pytest.approx(4.0, abs=0.3)
        # Stopped, held on the brake, where the profile stands.
        assert braking[-1] < 0.05
        assert car.actor.control.brake == 1.0
        assert car.actor.x - start_x == pytest.approx(v0 * v0 / 8.0, abs=0.5)
        assert route.state is ActionState.RUNNING
        assert car.actor.teleports == 0

    def test_the_controller_pulls_away_at_the_rate(self, car: _Entity) -> None:
        route = RoutingAction(
            "npc1",
            trajectory=_line(),
            mode=RoutingMode.FOLLOW,
            speed=10.0,
            acceleration=2.0,
        )
        speeds: list[float] = []
        _tick([route], car.actor, 8.0, driven=True, speeds=speeds)
        # 2 m/s² for 5 s: the speed follows the ramp, a few ticks behind.
        assert speeds[int(3.0 / _DT) - 1] == pytest.approx(6.0, abs=0.8)
        assert speeds[-1] == pytest.approx(10.0, abs=0.5)

    def test_a_closed_path_keeps_its_profile_lap_after_lap(self, car: _Entity) -> None:
        # A 60 m oval-ish loop: the profile's distance is unwrapped across
        # laps, so the second lap is not driven as if back at its start.
        points = [(0.0, 0.0), (20.0, 0.0), (30.0, 10.0), (20.0, 20.0), (0.0, 20.0)]
        points.append((-10.0, 10.0))
        loop = Trajectory(
            "loop",
            [TrajectoryVertex(CarlaWorldPose(x, y, 0.0)) for x, y in points],
            closed=True,
        )
        route = RoutingAction(
            "npc1",
            trajectory=loop,
            mode=RoutingMode.FOLLOW,
            speed=4.0,
            initial_speed=0.0,
            acceleration=1.0,
        )
        speeds: list[float] = []
        _tick([route], car.actor, 40.0, driven=True, speeds=speeds)
        assert route._progress > 1.5 * route._resolved.length  # type: ignore[union-attr]
        assert speeds[-1] == pytest.approx(4.0, abs=0.5)

    def test_a_late_retime_on_a_closed_path_starts_where_the_vehicle_is(
        self, car: _Entity
    ) -> None:
        # A run with no profile of its own still counts its laps, so a retime
        # well past half the loop unwraps from where the vehicle is: its
        # profile starts there, not at the loop's seam ahead of it.
        points = [(0.0, 0.0), (20.0, 0.0), (30.0, 10.0), (20.0, 20.0), (0.0, 20.0)]
        points.append((-10.0, 10.0))
        loop = Trajectory(
            "loop",
            [TrajectoryVertex(CarlaWorldPose(x, y, 0.0)) for x, y in points],
            closed=True,
        )
        route = RoutingAction(
            "npc1", trajectory=loop, mode=RoutingMode.FOLLOW, speed=4.0
        )
        faster = FollowSpeedAction(
            "npc1", 6.0, 1.0, ElapsedTimeCondition(20.0, label="t")
        )

        def off_path() -> float:
            x, y = car.actor.x, car.actor.y
            best = math.inf
            for k, (ax, ay) in enumerate(points):
                bx, by = points[(k + 1) % len(points)]
                dx, dy = bx - ax, by - ay
                t = ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)
                t = min(1.0, max(0.0, t))
                best = min(best, math.hypot(x - ax - t * dx, y - ay - t * dy))
            return best

        elapsed = _tick([route, faster], car.actor, 20.0 + _DT, driven=True)
        resolved = route._resolved
        assert resolved is not None
        assert route._ramp is not None
        on_path = resolved.project(car.actor.x, car.actor.y)
        assert route._progress == pytest.approx(on_path, abs=0.5)
        worst = 0.0
        world = _World()
        for _ in range(int(round(15.0 / _DT))):
            route.tick(world, elapsed)
            faster.tick(world, elapsed)
            car.actor.step(_DT, driven=True)
            elapsed += _DT
            worst = max(worst, off_path())
        assert worst < 2.0


class TestWalker:
    def test_a_walker_is_walked_at_the_profiles_speed(self) -> None:
        walker = _Entity(_Actor(type_id="walker.pedestrian.0001"))
        register_entity("walker1", walker)
        try:
            route = RoutingAction(
                "walker1",
                trajectory=_line(),
                mode=RoutingMode.FOLLOW,
                speed=1.5,
                initial_speed=0.0,
                acceleration=1.0,
            )
            _tick([route], walker.actor, 1.0)
        finally:
            unregister_entity("walker1")
        speeds = [control.speed for control in walker.actor.walker_controls]
        assert speeds[0] == 0.0
        assert speeds[10] == pytest.approx(0.5)
        assert speeds[-1] == pytest.approx(0.95)


# ---------------------------------------------------------------------------
# The Change Path Speed action
# ---------------------------------------------------------------------------


class TestFollowSpeedAction:
    @pytest.mark.parametrize(
        ("target", "rate"),
        [(-1.0, 4.0), (5.0, 0.0), (5.0, -4.0), (math.nan, 4.0), (5.0, True)],
    )
    def test_numbers_out_of_range_are_refused(self, target: float, rate: float) -> None:
        with pytest.raises(ValueError):
            FollowSpeedAction("npc1", target, rate)

    def test_it_takes_no_control_domain(self) -> None:
        action = FollowSpeedAction("npc1", 0.0, 4.0)
        assert action._control_claims() == []
        assert not action.needs_tick_loop

    def test_without_a_path_run_it_warns_and_completes(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        action = FollowSpeedAction("npc1", 0.0, 4.0, AlwaysTrueCondition())
        with caplog.at_level(logging.WARNING):
            _tick([action], car.actor, 3 * _DT)
        assert action.state is ActionState.COMPLETE
        assert "driven along no path" in caplog.text

    def test_a_driver_run_is_not_retimed(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        route = RoutingAction("npc1", trajectory=_line(), speed=5.0)
        assert "driver mode" in route._retime_path(0.0, 4.0, 0.0)

    def test_a_timed_run_is_not_retimed(
        self, car: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        timed = Trajectory(
            "timed",
            [
                TrajectoryVertex(
                    CarlaWorldPose(0.0, 0.0, 0.0), TrajectoryTimeCondition(0.0)
                ),
                TrajectoryVertex(
                    CarlaWorldPose(90.0, 0.0, 0.0), TrajectoryTimeCondition(30.0)
                ),
            ],
        )
        route = RoutingAction(
            "npc1",
            trajectory=timed,
            mode=RoutingMode.POSITION,
            time_reference=TrajectoryTiming(),
        )
        retime = FollowSpeedAction(
            "npc1", 0.0, 4.0, ElapsedTimeCondition(0.5, label="t")
        )
        with caplog.at_level(logging.WARNING):
            _tick([route, retime], car.actor, 1.0)
        assert "waypoints' times" in caplog.text
        assert route._ramp is None

    def test_a_run_not_begun_is_not_retimed(self) -> None:
        route = RoutingAction("npc1", trajectory=_line(), mode=RoutingMode.FOLLOW)
        assert "no run under way" in route._retime_path(0.0, 4.0, 0.0)


# ---------------------------------------------------------------------------
# The document: spec, builder, validator
# ---------------------------------------------------------------------------

_ROWS = [[100.0, 200.0, None], [110.0, 200.0, None], [400.0, 200.0, None]]


def _document(
    routing: dict[str, Any],
    *,
    follow_speed: bool = True,
    gates: Optional[list[VertexCondition]] = None,
) -> ScenarioDocument:
    params = {"path_source": "vertices", "vertices": _ROWS, "time_domain": "none"}
    params.update(routing)
    actions = [
        ActionNode(
            id="lead_drive",
            type="routing",
            actor="lead",
            phase="pre_tick",
            params=params,
            advance_conditions=gates or [],
        )
    ]
    if follow_speed:
        actions.append(
            ActionNode(
                id="lead_brakes",
                type="follow_speed",
                actor="lead",
                trigger=ConditionNode(
                    type="elapsed_time", params={"duration_seconds": 4.0}
                ),
                params={"target_speed_ms": 0.0, "rate_mps2": 4.0},
            )
        )
    return ScenarioDocument(
        id="s",
        # As long as the timeout card, which would otherwise end the run
        # before the document's own timeout (a warning, #3834).
        timeout_seconds=20.0,
        entities=[
            Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)),
            Entity(id="lead", kind="vehicle", spawn=SpawnSpec(lanelet_id=2)),
        ],
        actions=actions,
        assertions=Assertions.model_validate(
            {
                "pass": [
                    ConditionNode(type="elapsed_time", params={"duration_seconds": 9.0})
                ],
                "fail": [
                    ConditionNode(type="timeout", params={"timeout_seconds": 20.0})
                ],
            }
        ),
    )


def _issues(document: ScenarioDocument) -> tuple[list[str], list[str]]:
    report = validate_document(document)
    return (
        [f"{i.path}: {i.message}" for i in report.errors],
        [f"{i.path}: {i.message}" for i in report.warnings],
    )


def _built(document: ScenarioDocument, action_id: str) -> Any:
    compiled = compile_document(document)
    (card,) = [a for a in compiled.actions if a.node.id == action_id]
    return instantiate_action(card, BuildContext(scenario=None))


class TestSpec:
    def test_the_card_is_registered(self) -> None:
        spec = registry.get_action_spec("follow_speed")
        assert spec is not None
        assert spec.title == "Change Path Speed"
        assert [f.name for f in spec.fields] == ["target_speed_ms", "rate_mps2"]
        rate = spec.fields[1]
        assert rate.exclusive_minimum == 0.0 and rate.unit == "m/s²"

    def test_the_routing_card_has_the_profile_fields(self) -> None:
        spec = registry.get_action_spec("routing")
        assert spec is not None
        names = {f.name: f for f in spec.fields}
        assert names["acceleration_mps2"].exclusive_minimum == 0.0
        assert names["initial_speed_ms"].minimum == 0.0
        assert not names["acceleration_mps2"].required

    def test_both_cards_build(self) -> None:
        document = _document(
            {
                "mode": "follow",
                "speed_ms": 8.0,
                "acceleration_mps2": 2.0,
                "initial_speed_ms": 0.0,
            }
        )
        errors, warnings = _issues(document)
        assert errors == [] and warnings == []
        route = _built(document, "lead_drive")
        assert isinstance(route, RoutingAction)
        assert route._acceleration == 2.0 and route._given_initial == 0.0
        brake = _built(document, "lead_brakes")
        assert isinstance(brake, FollowSpeedAction)
        assert brake.target_speed_ms == 0.0 and brake.rate_mps2 == 4.0

    def test_a_card_without_a_profile_builds_as_before(self) -> None:
        route = _built(_document({"mode": "follow"}, follow_speed=False), "lead_drive")
        assert route._acceleration is None and route._given_initial is None


class TestValidator:
    def test_a_profile_in_driver_mode_is_an_error(self) -> None:
        errors, _ = _issues(_document({"mode": "driver", "acceleration_mps2": 2.0}))
        assert any("acceleration_mps2" in e and "Driver mode" in e for e in errors)

    def test_a_profile_with_a_time_reference_is_an_error(self) -> None:
        errors, _ = _issues(
            _document(
                {"mode": "follow", "time_domain": "relative", "acceleration_mps2": 2.0},
                gates=[
                    VertexCondition(
                        vertex=v,
                        condition=ConditionNode(
                            type="trajectory_time", params={"time": float(t)}
                        ),
                    )
                    for v, t in ((1, 0), (2, 2), (3, 30))
                ],
            )
        )
        assert any("time reference to None" in e for e in errors)

    def test_a_profile_with_waypoint_conditions_is_an_error(self) -> None:
        errors, _ = _issues(
            _document(
                {"mode": "follow", "acceleration_mps2": 2.0},
                gates=[
                    VertexCondition(
                        vertex=2,
                        condition=ConditionNode(
                            type="elapsed_time", params={"duration_seconds": 1.0}
                        ),
                    )
                ],
            )
        )
        assert any("waypoint conditions" in e for e in errors)

    def test_a_start_speed_without_an_acceleration_is_an_error(self) -> None:
        errors, _ = _issues(_document({"mode": "follow", "initial_speed_ms": 3.0}))
        assert any("initial_speed_ms" in e and "acceleration too" in e for e in errors)

    @pytest.mark.parametrize(
        ("key", "value"), [("acceleration_mps2", 0.0), ("initial_speed_ms", -1.0)]
    )
    def test_numbers_out_of_range_are_errors(self, key: str, value: float) -> None:
        routing: dict[str, Any] = {"mode": "follow", "acceleration_mps2": 2.0}
        routing[key] = value
        errors, _ = _issues(_document(routing))
        assert any(key in e for e in errors)

    @pytest.mark.parametrize(
        ("key", "value"), [("target_speed_ms", -1.0), ("rate_mps2", 0.0)]
    )
    def test_the_cards_numbers_out_of_range_are_errors(
        self, key: str, value: float
    ) -> None:
        document = _document({"mode": "follow"})
        document.actions[1].params[key] = value
        errors, _ = _issues(document)
        assert any(key in e for e in errors)

    @pytest.mark.parametrize(
        "routing",
        [
            {"mode": "driver"},
            {"mode": "follow", "time_domain": "relative"},
        ],
    )
    def test_a_card_on_an_entity_no_path_paces_is_a_warning(
        self, routing: dict[str, Any]
    ) -> None:
        document = _document(routing)
        if routing.get("time_domain") == "relative":
            document.actions[0].advance_conditions = [
                VertexCondition(
                    vertex=v,
                    condition=ConditionNode(
                        type="trajectory_time", params={"time": float(t)}
                    ),
                )
                for v, t in ((1, 0), (2, 2), (3, 30))
            ]
        _, warnings = _issues(document)
        assert any(
            w.startswith("actions[1].actor") and "paced by a speed" in w
            for w in warnings
        )

    def test_a_card_with_no_routing_card_at_all_is_a_warning(self) -> None:
        document = _document({"mode": "follow"})
        document.actions[0].actor = "ego"
        _, warnings = _issues(document)
        assert any("No Set Goal card drives lead" in w for w in warnings)

    @pytest.mark.parametrize("mode", ["follow", "position"])
    def test_a_card_on_a_paced_path_is_fine(self, mode: str) -> None:
        errors, warnings = _issues(_document({"mode": mode, "speed_ms": 13.9}))
        assert errors == [] and warnings == []
