"""RoutingAction in ``driver`` mode, its pacing, and the NPC collision log.

On fakes: the pacer is plain arithmetic; the action is driven against a
duck-typed vehicle that records what it is told; the collision monitor is
fed sensor events and snapshots by hand.
"""

from __future__ import annotations

import json
import logging
import math
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import MagicMock

import jsonschema
import pytest

from autoware_carla_scenario import (
    EGO_ROLE_NAME,
    Lanelet2Pose,
    RouteProgressCondition,
    RoutingAction,
    RoutingMode,
    TurnAction,
    TurnDirection,
)
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.base import control_holder
from autoware_carla_scenario.control_domain import ControlConflictError, ControlDomain
from autoware_carla_scenario.actions._route_pacing import (
    HOLD_MARGIN_M,
    PaceMark,
    RoutePacer,
)
from autoware_carla_scenario.authoring.models import (
    ActionNode,
    Entity,
    ScenarioDocument,
    SpawnSpec,
)
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.conditions import AlwaysTrueCondition
from autoware_carla_scenario.conditions.base import BaseCondition, ScenarioResult
from autoware_carla_scenario.collision_events import (
    SCAN_EVERY_TICKS,
    CollisionEventMonitor,
)
from autoware_carla_scenario.trajectory_recorder import SCHEMA_PATH, TrajectoryRecorder
from autoware_carla_scenario.waypoint_arrival import WaypointArrival


class _TickedWorld:
    """A world that says only how long its last tick was, the step the
    pacer's smoothing reads."""

    def get_snapshot(self) -> Any:
        return SimpleNamespace(timestamp=SimpleNamespace(delta_seconds=0.05))


_WORLD: Any = _TickedWorld()


class _Never(BaseCondition):
    """A departure condition that never holds and cannot be predicted."""

    def __init__(self) -> None:
        super().__init__(label="never")

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        return None


class _Switch(BaseCondition):
    """A condition the test turns on."""

    def __init__(self) -> None:
        super().__init__(label="switch")
        self.on = False

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        if not self.on:
            return None
        return ScenarioResult(passed=True, message="on", elapsed_seconds=elapsed)


class _Progress(RouteProgressCondition):
    """A rising route_progress whose entity's progress the test sets."""

    def __init__(self, target: float, entity: Optional[str] = None) -> None:
        super().__init__(entity, value=target, label="progress")
        self.now = 0.0
        self.hidden = False  # out of the world: no progress
        self._threshold = target

    def check(self, world: Any, elapsed: float) -> Optional[ScenarioResult]:
        self._last = None if self.hidden else self.now
        self._target = self._threshold
        if self.hidden or self.now < self._threshold:
            return None
        return ScenarioResult(passed=True, message="", elapsed_seconds=elapsed)


# ---------------------------------------------------------------------------
# The pacer
# ---------------------------------------------------------------------------


class TestPacer:
    def test_a_timed_waypoint_is_met_by_distance_over_time(self) -> None:
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 100.0, time=10.0)], 1.0, 10.0)
        speed = pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0)
        # 10 m/s needed; the command starts there.
        assert speed == pytest.approx(10.0)

    def test_the_command_is_smoothed_towards_the_target(self) -> None:
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 50.0, time=10.0)], 1.0, 0.0)
        first = pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0)
        assert 0.0 < first < 5.0
        for _ in range(30):
            last = pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0)
        assert last == pytest.approx(5.0, abs=0.01)

    @staticmethod
    def _settle_seconds(tick: float) -> float:
        """The simulated time the command takes from 0 to within 1 % of a
        5 m/s target, at ticks of *tick* seconds."""
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 50.0, time=10.0)], 1.0, 0.0)
        for n in range(1, 2000):
            speed = pacer.speed(
                _WORLD, 0.0, 0.0, cruise=8.0, limit=15.0, tick_seconds=tick
            )
            if speed >= 0.99 * 5.0:
                return n * tick
        raise AssertionError("never settled")

    def test_the_smoothing_settles_in_the_same_simulated_time_at_any_tick_rate(
        self,
    ) -> None:
        # #2219: smoothed once per tick, the command settled twice as fast
        # (in simulated time) at 10 Hz as at 20 Hz.
        assert self._settle_seconds(0.1) == pytest.approx(
            self._settle_seconds(0.05), abs=0.1
        )
        assert self._settle_seconds(0.025) == pytest.approx(
            self._settle_seconds(0.05), abs=0.05
        )

    def test_at_the_tuned_tick_the_smoothing_is_what_it_was(self) -> None:
        # 0.05 s, the default step: each tick moves exactly 0.3 of the way,
        # bit for bit, as before the smoothing was scaled.
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 50.0, time=10.0)], 1.0, 0.0)
        command = 0.0
        for _ in range(20):
            command += 0.3 * (5.0 - command)
            assert pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0) == command
            assert (
                pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0, tick_seconds=0.0)
                == command  # a tick that covered no time moves nothing
            )

    def test_a_late_entity_catches_up_at_the_limit(self) -> None:
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 50.0, time=10.0)], 1.0, 15.0)
        assert pacer.speed(_WORLD, 0.0, 10.0, cruise=8.0, limit=15.0) == 15.0

    def test_an_entity_on_time_is_not_sent_the_limit_just_before_a_waypoint(
        self,
    ) -> None:
        # #4448: 1.5 m to go in 0.3 s is 5 m/s, the speed it goes at; the
        # last 0.5 s before a waypoint used to count as late.
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 10.0, time=2.0)], 1.0, 5.0)
        assert pacer.speed(_WORLD, 8.5, 1.7, cruise=13.9, limit=13.9) == (
            pytest.approx(5.0)
        )

    def test_an_entity_behind_just_before_a_waypoint_is_sent_faster(self) -> None:
        # 3 m to go in 0.3 s: 10 m/s, more than it goes at, short of the limit.
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 10.0, time=2.0)], 1.0, 5.0)
        speed = pacer.speed(_WORLD, 7.0, 1.7, cruise=13.9, limit=13.9)
        assert 5.0 < speed < 13.9
        for _ in range(30):
            speed = pacer.speed(_WORLD, 7.0, 1.7, cruise=13.9, limit=13.9)
        assert speed == pytest.approx(10.0, abs=0.01)

    @staticmethod
    def _drive(start: float, speed: float) -> tuple[list[float], list[float]]:
        """Drive a plant that follows the command at no more than 3.5 m/s²
        along waypoints every 10 m, each 2 s after the last (5 m/s), from
        *start* m at *speed*; the commands and speeds until the last one."""
        marks = [PaceMark(i, 10.0 * i, time=2.0 * i) for i in range(1, 11)]
        pacer = RoutePacer("npc1", "driver", marks, 1.0, speed)
        here, t, dt = start, 0.0, 0.05
        commands: list[float] = []
        speeds: list[float] = []
        while marks[-1].reached_at is None:
            pacer.observe(here, t)
            if marks[-1].reached_at is not None:
                break
            command = pacer.speed(_WORLD, here, t, cruise=13.9, limit=13.9)
            commands.append(command)
            speeds.append(speed)
            speed += max(-3.5 * dt, min(3.5 * dt, command - speed))
            here += speed * dt
            t += dt
        return commands, speeds

    def test_an_entity_on_time_keeps_its_speed_through_the_waypoints(self) -> None:
        # #4448: on time, the command jumped towards the limit (13.6 m/s)
        # before every waypoint, and the speed pulsed 4.6-6.2 m/s with it.
        commands, speeds = self._drive(0.0, 5.0)
        assert max(commands) <= 6.0
        assert min(speeds) >= 4.5
        assert max(speeds) <= 5.5

    def test_a_late_entity_is_still_sent_the_limit(self) -> None:
        # 20 m behind at rest: two waypoints' worth late.
        commands, _ = self._drive(-20.0, 0.0)
        assert max(commands) == pytest.approx(13.9, abs=0.05)

    def test_the_speed_is_clamped_to_the_limit(self) -> None:
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 500.0, time=10.0)], 1.0, 15.0)
        assert pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0) == 15.0

    def test_with_nothing_due_it_cruises(self) -> None:
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 50.0)], 1.0, 8.0)
        assert pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0) == 8.0

    def test_an_unpredictable_condition_is_held_short_of_the_waypoint(self) -> None:
        mark = PaceMark(1, 20.0, gate=_Never())
        pacer = RoutePacer("npc1", "driver", [mark], 1.0, 0.0)
        for _ in range(40):
            speed = pacer.speed(_WORLD, 20.0 - HOLD_MARGIN_M, 0.0, 8.0, 15.0)
        assert speed == 0.0
        pacer.observe(19.5, 3.0)  # within the tolerance: reached, still closed
        assert pacer.speed(_WORLD, 19.5, 3.0, 8.0, 15.0) == 0.0
        assert pacer.take_arrivals() == []  # its condition has not held

    def test_a_route_progress_condition_is_predicted(self) -> None:
        gate = _Progress(target=50.0)
        pacer = RoutePacer("npc1", "driver", [PaceMark(1, 40.0, gate=gate)], 1.0, 4.0)
        # The ego comes 5 m/s closer to 50 m; 40 m to go for the entity.
        speed = 0.0
        for tick in range(60):
            t = tick * 0.05
            gate.now = 5.0 * t
            speed = pacer.speed(_WORLD, 0.0, t, cruise=8.0, limit=15.0)
        # The ego needs (50 - 14.75) / 5 = 7.05 s more; 40 m over that is 5.7 m/s.
        assert speed == pytest.approx(40.0 / ((50.0 - 5.0 * 2.95) / 5.0), rel=0.15)

    @staticmethod
    def _two_gates(
        first: str, second: str, second_from: float
    ) -> tuple[RoutePacer, _Progress, _Progress, float]:
        """A pacer whose first waypoint is gated on *first* and second on
        *second*, both entities going 10 m/s, run until the first opens."""
        gate1 = _Progress(target=50.0, entity=first)
        gate2 = _Progress(target=400.0, entity=second)
        marks = [PaceMark(1, 30.0, gate=gate1), PaceMark(2, 80.0, gate=gate2)]
        pacer = RoutePacer("npc2", "driver", marks, 1.0, 1.0)
        gate1.now, gate2.now = 20.0, second_from
        t = 0.0
        for _ in range(60):
            t += 0.05
            gate1.now += 0.5
            gate2.now += 0.5
            pacer.speed(_WORLD, 0.0, t, cruise=1.4, limit=3.0)
        assert pacer.marks[0].opened_at == pytest.approx(t)  # the first opens
        assert pacer._rate == pytest.approx(10.0, rel=0.01)
        pacer.observe(30.0, t)  # and the entity reaches it
        return pacer, gate1, gate2, t

    @pytest.mark.parametrize("second_from", [100.0, 5.0], ids=["ahead", "behind"])
    def test_a_gate_on_another_entity_starts_its_own_rate(
        self, second_from: float
    ) -> None:
        pacer, _, gate2, t = self._two_gates("Ego", "npc1", second_from)
        for _ in range(10):
            t += 0.05
            gate2.now += 0.5
            pacer.speed(_WORLD, 30.0, t, cruise=1.4, limit=3.0)
            # Never the gap between the two entities over a tick.
            assert 0.0 <= pacer._rate <= 10.0 + 1e-6
        assert pacer._rate == pytest.approx(10.0)
        eta = pacer._eta(gate2, t)
        assert eta is not None
        assert eta == pytest.approx(t + (400.0 - gate2.now) / 10.0, rel=0.01)

    def test_gates_on_the_same_entity_go_on_with_its_rate(self) -> None:
        pacer, gate1, gate2, t = self._two_gates("Ego", "Ego", 20.0)
        gate2.now = gate1.now  # both measure the one entity
        # The estimate goes on: no tick without a rate, no jump.
        for _ in range(3):
            t += 0.05
            gate2.now += 0.5
            pacer.speed(_WORLD, 30.0, t, cruise=1.4, limit=3.0)
            assert pacer._rate == pytest.approx(10.0, rel=0.01)

    def test_an_entity_back_in_the_world_starts_a_new_rate(self) -> None:
        gate = _Progress(target=900.0)
        pacer = RoutePacer("npc2", "driver", [PaceMark(1, 80.0, gate=gate)], 1.0)
        t, now = 0.0, 20.0
        for _ in range(20):
            t, now = t + 0.05, now + 0.5
            gate.now = now
            pacer.speed(_WORLD, 0.0, t, cruise=1.4, limit=3.0)
        gate.hidden = True  # under the map
        t += 0.05
        pacer.speed(_WORLD, 0.0, t, cruise=1.4, limit=3.0)
        gate.hidden = False
        now = 500.0  # and brought back further on
        for _ in range(5):
            t, now = t + 0.05, now + 0.5
            gate.now = now
            pacer.speed(_WORLD, 0.0, t, cruise=1.4, limit=3.0)
            assert 0.0 <= pacer._rate <= 10.0 + 1e-6

    def test_arrivals_are_logged_with_their_targets(self) -> None:
        gate = _Progress(target=10.0)
        marks = [PaceMark(1, 10.0, time=5.0), PaceMark(2, 20.0, gate=gate)]
        pacer = RoutePacer("npc1", "follow", marks, 1.0, 0.0)
        pacer.observe(9.5, 6.0)
        gate.now = 10.0
        pacer.note_open(2, 7.0)
        pacer.observe(19.5, 6.5)
        arrivals = pacer.take_arrivals()
        assert arrivals == [
            WaypointArrival("npc1", 1, "time", "follow", 5.0, 6.0),
            WaypointArrival("npc1", 2, "condition", "follow", 7.0, 6.5),
        ]
        assert arrivals[0].error_s == pytest.approx(1.0)
        assert pacer.take_arrivals() == []


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


class _Vehicle:
    """A backend-driven vehicle that records what it is told."""

    use_autopilot = True

    def __init__(self) -> None:
        self.routes: list[tuple[Lanelet2Pose, tuple[Lanelet2Pose, ...]]] = []
        self.speeds: list[float] = []
        self.ended: int = 0
        self.actor: Any = None

    def end_route(self, world):  # noqa: ANN001, ANN201
        self.ended += 1

    def route_to(
        self, world, goal, *, initial_pose=None, ground_projection=None, waypoints=()
    ):  # noqa: ANN001, ANN201
        self.routes.append((goal, tuple(waypoints)))

    def set_desired_speed(self, world, speed_kmh):  # noqa: ANN001, ANN201
        self.speeds.append(speed_kmh)


@pytest.fixture
def vehicle(monkeypatch: pytest.MonkeyPatch) -> _Vehicle:
    from autoware_carla_scenario.entity import registry

    monkeypatch.setattr(registry, "_VEHICLES", {})
    monkeypatch.setattr(registry, "_PEDESTRIANS", {})
    entity = _Vehicle()
    registry.register_entity("npc1", entity)
    return entity


class TestDriverMode:
    def test_an_untimed_route_is_handed_over_and_ends_at_once(
        self, vehicle: _Vehicle
    ) -> None:
        via = [Lanelet2Pose(1, 0.0)]
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), waypoints=via)
        assert action.mode is RoutingMode.DRIVER
        assert not action.needs_tick_loop
        action.tick(_WORLD, 0.0)
        action.tick(_WORLD, 0.05)
        assert vehicle.routes == [(Lanelet2Pose(3, 7.0), tuple(via))]
        assert vehicle.speeds == []
        assert action.state in (ActionState.END_TRANSITION, ActionState.COMPLETE)

    def test_an_entity_with_no_actor_is_warned_about_once_a_run(
        self, vehicle: _Vehicle, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A trajectory given in world coordinates has to be placed in the
        # world, so the route waits for the entity's actor -- and says so once
        # a run, not every tick.
        from autoware_carla_scenario import CarlaWorldPose
        from autoware_carla_scenario.trajectory.model import (
            Trajectory,
            TrajectoryVertex,
        )

        action = RoutingAction(
            "npc1",
            trajectory=Trajectory(
                name="world",
                vertices=[
                    TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
                    TrajectoryVertex(CarlaWorldPose(10.0, 0.0, 0.0, yaw=0.0)),
                ],
            ),
        )
        with caplog.at_level("WARNING"):
            for i in range(5):
                action.tick(_WORLD, 0.05 * i)
        warned = [r for r in caplog.records if "has no actor" in r.getMessage()]
        assert len(warned) == 1
        assert vehicle.routes == []

    def test_a_cruise_speed_is_set_once(self, vehicle: _Vehicle) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0)
        action.tick(_WORLD, 0.0)
        assert vehicle.speeds == [pytest.approx(36.0)]

    def test_an_external_stack_takes_the_route_and_a_warning(
        self, vehicle: _Vehicle, caplog: pytest.LogCaptureFixture
    ) -> None:
        from autoware_carla_scenario.trajectory.model import (
            Trajectory,
            TrajectoryVertex,
        )

        vehicle.use_autopilot = False
        gated = Trajectory(
            "r",
            [
                TrajectoryVertex(Lanelet2Pose(1, 0.0)),
                TrajectoryVertex(Lanelet2Pose(3, 7.0), _Never()),
            ],
        )
        action = RoutingAction("npc1", trajectory=gated)
        assert action.needs_tick_loop
        with caplog.at_level(logging.WARNING):
            action.tick(_WORLD, 0.0)
        assert vehicle.routes == [(Lanelet2Pose(3, 7.0), (Lanelet2Pose(1, 0.0),))]
        assert vehicle.speeds == []
        assert sum("cannot be met" in r.getMessage() for r in caplog.records) == 1

    def test_a_route_needs_a_goal_or_a_trajectory(self) -> None:
        with pytest.raises(ValueError, match="goal"):
            RoutingAction("npc1")


class _OffsetVehicle(_Vehicle):
    """A vehicle that records, in order, the lane offset and route it is given."""

    def __init__(self) -> None:
        super().__init__()
        self.told: list[Any] = []

    def set_lane_offset(self, world, offset_m):  # noqa: ANN001, ANN201
        self.told.append(("offset", offset_m))

    def route_to(
        self, world, goal, *, initial_pose=None, ground_projection=None, waypoints=()
    ):  # noqa: ANN001, ANN201
        super().route_to(
            world,
            goal,
            initial_pose=initial_pose,
            ground_projection=ground_projection,
            waypoints=waypoints,
        )
        self.told.append(("route", goal))


@pytest.fixture
def offset_vehicle(monkeypatch: pytest.MonkeyPatch) -> _OffsetVehicle:
    from autoware_carla_scenario.entity import registry

    monkeypatch.setattr(registry, "_VEHICLES", {})
    monkeypatch.setattr(registry, "_PEDESTRIANS", {})
    entity = _OffsetVehicle()
    registry.register_entity("npc1", entity)
    return entity


class TestLaneOffset:
    def test_the_offset_is_given_before_the_route(
        self, offset_vehicle: _OffsetVehicle
    ) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), lane_offset_m=2.5)
        action.tick(_WORLD, 0.0)
        assert offset_vehicle.told == [
            ("offset", 2.5),
            ("route", Lanelet2Pose(3, 7.0)),
        ]

    def test_without_one_no_offset_is_given(
        self, offset_vehicle: _OffsetVehicle
    ) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0))
        action.tick(_WORLD, 0.0)
        assert offset_vehicle.told == [("route", Lanelet2Pose(3, 7.0))]

    def test_an_external_stack_keeps_its_own_place_in_the_lane(
        self, offset_vehicle: _OffsetVehicle, caplog: pytest.LogCaptureFixture
    ) -> None:
        offset_vehicle.use_autopilot = False
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), lane_offset_m=-1.0)
        with caplog.at_level(logging.WARNING):
            action.tick(_WORLD, 0.0)
        assert offset_vehicle.told == [("route", Lanelet2Pose(3, 7.0))]
        assert any("lane_offset_m" in r.getMessage() for r in caplog.records)

    @pytest.mark.parametrize("bad", [True, math.nan, math.inf, "2.5"])
    def test_an_offset_must_be_a_finite_number(self, bad: Any) -> None:
        with pytest.raises(ValueError, match="lane_offset_m must be"):
            RoutingAction("npc1", Lanelet2Pose(3, 7.0), lane_offset_m=bad)

    @pytest.mark.parametrize("mode", [RoutingMode.FOLLOW, RoutingMode.POSITION])
    def test_an_offset_is_the_driver_s_to_keep(self, mode: RoutingMode) -> None:
        from autoware_carla_scenario.trajectory.model import (
            Trajectory,
            TrajectoryVertex,
        )

        route = Trajectory(
            "r",
            [
                TrajectoryVertex(Lanelet2Pose(1, 0.0)),
                TrajectoryVertex(Lanelet2Pose(3, 7.0)),
            ],
        )
        with pytest.raises(ValueError, match="driver mode"):
            RoutingAction("npc1", trajectory=route, mode=mode, lane_offset_m=1.0)

    @pytest.mark.parametrize(("mode", "refused"), [("driver", False), ("follow", True)])
    def test_the_card_keeps_an_offset_in_driver_mode_only(
        self, mode: str, refused: bool
    ) -> None:
        document = ScenarioDocument(
            id="s",
            entities=[
                Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)),
                Entity(id="npc1", kind="bicycle", spawn=SpawnSpec(lanelet_id=2)),
            ],
            actions=[
                ActionNode(
                    id="a1",
                    type="routing",
                    actor="npc1",
                    params={
                        "path_source": "lanelets",
                        "lanelet_ids": [2],
                        "mode": mode,
                        "lane_offset_m": 2.5,
                    },
                )
            ],
        )
        paths = [i.path for i in validate_document(document).errors]
        assert any(p.endswith("lane_offset_m") for p in paths) is refused


class TestControlOfARouteOverOnItsTrigger:
    """A ``driver`` run over on its trigger's call holds control for that
    tick alone, as an action over the moment it is commanded does (#2687)."""

    def test_an_untimed_route_holds_the_lateral_domain_for_its_tick(
        self, vehicle: _Vehicle
    ) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0))
        action.tick(_WORLD, 0.0)
        assert control_holder("npc1", ControlDomain.LATERAL, 0.0) == (
            "RoutingAction 'routing'"
        )
        assert control_holder("npc1", ControlDomain.LATERAL, 0.05) is None

    def test_a_turn_commanded_on_the_next_tick_does_not_conflict(
        self, vehicle: _Vehicle
    ) -> None:
        turns: list[Any] = []
        vehicle.turn_at_junction = lambda world, direction, **_: turns.append(  # type: ignore[attr-defined]
            direction
        )
        route = RoutingAction("npc1", Lanelet2Pose(3, 7.0))
        route.tick(_WORLD, 0.0)
        TurnAction("npc1", TurnDirection.LEFT).tick(_WORLD, 0.05)
        assert turns == [TurnDirection.LEFT]
        route.tick(_WORLD, 0.05)
        assert route.state is ActionState.END_TRANSITION

    def test_a_turn_commanded_on_the_same_tick_still_conflicts(
        self, vehicle: _Vehicle
    ) -> None:
        RoutingAction("npc1", Lanelet2Pose(3, 7.0)).tick(_WORLD, 0.0)
        with pytest.raises(ControlConflictError):
            TurnAction("npc1", TurnDirection.LEFT).tick(_WORLD, 0.0)

    def test_a_cruise_speed_holds_the_movement_for_its_tick(
        self, vehicle: _Vehicle
    ) -> None:
        RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0).tick(_WORLD, 0.0)
        for domain in (ControlDomain.LONGITUDINAL, ControlDomain.LATERAL):
            assert control_holder("npc1", domain, 0.0) is not None
            assert control_holder("npc1", domain, 0.05) is None

    def test_an_external_stack_s_route_holds_its_domains_for_its_tick(
        self, vehicle: _Vehicle
    ) -> None:
        from autoware_carla_scenario.trajectory.model import (
            Trajectory,
            TrajectoryVertex,
        )

        vehicle.use_autopilot = False
        gated = Trajectory(
            "r",
            [
                TrajectoryVertex(Lanelet2Pose(1, 0.0)),
                TrajectoryVertex(Lanelet2Pose(3, 7.0), _Never()),
            ],
        )
        action = RoutingAction("npc1", trajectory=gated)
        action.tick(_WORLD, 0.0)
        assert control_holder("npc1", ControlDomain.LONGITUDINAL, 0.0) is not None
        assert control_holder("npc1", ControlDomain.LONGITUDINAL, 0.05) is None
        assert control_holder("npc1", ControlDomain.LATERAL, 0.05) is None

    def test_its_lifecycle_is_unchanged(self, vehicle: _Vehicle) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0))
        states = []
        for n in range(3):
            action.tick(_WORLD, n * 0.05)
            states.append(action.state)
        assert states == [
            ActionState.START_TRANSITION,
            ActionState.END_TRANSITION,
            ActionState.COMPLETE,
        ]

    def test_a_route_given_an_until_holds_its_domain_for_the_run(
        self, vehicle: _Vehicle
    ) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), until=_Never())
        action.tick(_WORLD, 0.0)
        assert control_holder("npc1", ControlDomain.LATERAL, 0.05) is not None


class TestARouteGivenAnUntil:
    """A ``driver`` route given an *until* waits on it on the tick loop (#2687)."""

    def test_it_needs_the_tick_loop(self, vehicle: _Vehicle) -> None:
        assert RoutingAction(
            "npc1", Lanelet2Pose(3, 7.0), until=_Never()
        ).needs_tick_loop

    def test_without_one_an_untimed_route_does_not(self, vehicle: _Vehicle) -> None:
        assert not RoutingAction("npc1", Lanelet2Pose(3, 7.0)).needs_tick_loop

    def test_registered_for_init_it_completes_on_its_until(
        self, vehicle: _Vehicle
    ) -> None:
        from .test_init_phase_tick_loop import _scenario

        until = _Switch()
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), until=until)
        scenario = _scenario()
        scenario.register_init(action)
        assert action in scenario._pre_tick_actions
        assert action not in scenario._init_actions
        action.tick(_WORLD, 0.0)
        action.tick(_WORLD, 0.05)
        assert action.state is ActionState.RUNNING
        until.on = True
        action.tick(_WORLD, 0.1)
        action.tick(_WORLD, 0.15)
        assert action.state is ActionState.COMPLETE


def _destroyed(vehicle: _Vehicle) -> MagicMock:
    """Destroy *vehicle*'s actor as CARLA does: the handle stays, and says it
    is no longer alive, and reading it fails."""
    error = RuntimeError("trying to operate on a destroyed actor")
    actor = MagicMock()
    actor.is_alive = False
    for read in ("get_transform", "get_location", "get_velocity"):
        getattr(actor, read).side_effect = error
    vehicle.actor = actor
    return actor


class TestARouteOnAVehicleGoneBeforeItStarts:
    """The vehicle's actor was destroyed before the run began (a traffic
    backend removed it): the run ends with nothing handed over, as one whose
    vehicle goes mid-run does, rather than crash on reading it (#4498)."""

    @staticmethod
    def _run(
        action: RoutingAction, caplog: pytest.LogCaptureFixture, world: Any = _WORLD
    ) -> list[ActionState]:
        states = []
        with caplog.at_level(logging.WARNING):
            for n in range(3):
                action.tick(world, n * 0.05)
                states.append(action.state)
        return states

    def test_a_driver_route_is_not_handed_over(
        self, vehicle: _Vehicle, caplog: pytest.LogCaptureFixture
    ) -> None:
        _destroyed(vehicle)
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0)
        states = self._run(action, caplog)
        assert vehicle.routes == []
        assert vehicle.speeds == []
        gone = [r for r in caplog.records if "is gone" in r.getMessage()]
        assert len(gone) == 1
        assert states[-1] is ActionState.COMPLETE
        for domain in (ControlDomain.LONGITUDINAL, ControlDomain.LATERAL):
            assert control_holder("npc1", domain, 0.05) is None

    @pytest.mark.parametrize("mode", [RoutingMode.FOLLOW, RoutingMode.POSITION])
    def test_a_follow_or_position_run_moves_nothing(
        self,
        vehicle: _Vehicle,
        caplog: pytest.LogCaptureFixture,
        mode: RoutingMode,
    ) -> None:
        from autoware_carla_scenario import CarlaWorldPose
        from autoware_carla_scenario.trajectory.model import (
            Trajectory,
            TrajectoryVertex,
        )

        actor = _destroyed(vehicle)
        action = RoutingAction(
            "npc1",
            trajectory=Trajectory(
                name="world",
                vertices=[
                    TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0, yaw=0.0)),
                    TrajectoryVertex(CarlaWorldPose(10.0, 0.0, 0.0, yaw=0.0)),
                ],
            ),
            mode=mode,
        )
        # Its world-coordinate path is placed on a road with no waypoints.
        world = SimpleNamespace(
            get_map=lambda: SimpleNamespace(get_waypoint=lambda *a, **k: None),
            get_snapshot=_WORLD.get_snapshot,
        )
        states = self._run(action, caplog, world)
        assert vehicle.routes == []
        assert vehicle.speeds == []
        moved = [c for c in actor.mock_calls if not c[0].startswith("get_")]
        assert moved == []
        gone = [r for r in caplog.records if "is gone" in r.getMessage()]
        assert len(gone) == 1
        assert states[-1] is ActionState.COMPLETE
        for domain in (ControlDomain.LONGITUDINAL, ControlDomain.LATERAL):
            assert control_holder("npc1", domain, 0.05) is None


class TestTheCardIsGone:
    def test_a_follow_trajectory_card_is_refused_pointing_to_routing(self) -> None:
        document = ScenarioDocument(
            id="s",
            entities=[
                Entity(id="ego", kind="ego", spawn=SpawnSpec(lanelet_id=1)),
                Entity(id="npc1", kind="vehicle", spawn=SpawnSpec(lanelet_id=2)),
            ],
            actions=[
                ActionNode(
                    id="a1",
                    type="follow_trajectory",
                    actor="npc1",
                    params={"following_mode": "follow"},
                )
            ],
        )
        messages = [i.message for i in validate_document(document).errors]
        assert any("routing" in m and "removed" in m for m in messages)


# ---------------------------------------------------------------------------
# The NPC collision log
# ---------------------------------------------------------------------------


def _actor(actor_id: int, type_id: str, role: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=actor_id,
        type_id=type_id,
        attributes={"role_name": role},
        bounding_box=SimpleNamespace(extent=SimpleNamespace(z=0.9)),
    )


class _Sensor:
    def __init__(self) -> None:
        self.listener: Any = None
        self.stopped = False

    def listen(self, callback: Any) -> None:
        self.listener = callback

    def stop(self) -> None:
        self.stopped = True

    def destroy(self) -> None:
        pass


class _MonitoredWorld:
    def __init__(self, actors: list[SimpleNamespace]) -> None:
        self.actors = actors
        self.sensors: list[_Sensor] = []
        self.poses: dict[int, tuple[float, float, float, float]] = {}
        self.frame = 1

    def get_actors(self) -> list[SimpleNamespace]:
        return self.actors

    def get_blueprint_library(self) -> Any:
        return SimpleNamespace(find=lambda name: name)

    def spawn_actor(self, blueprint: Any, transform: Any, attach_to: Any) -> _Sensor:
        sensor = _Sensor()
        self.sensors.append(sensor)
        return sensor

    def get_snapshot(self) -> Any:
        def find(actor_id: int) -> Any:
            if actor_id not in self.poses:
                return None
            x, y, z, pitch = self.poses[actor_id]
            transform = SimpleNamespace(
                location=SimpleNamespace(x=x, y=y, z=z),
                rotation=SimpleNamespace(pitch=pitch, roll=0.0),
            )
            return SimpleNamespace(get_transform=lambda: transform)

        return SimpleNamespace(find=find, frame=self.frame)


class TestCollisionEvents:
    def test_a_collision_is_logged_once_per_pair_and_contact(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        ego = _actor(1, "vehicle.mini", str(EGO_ROLE_NAME))
        a = _actor(2, "vehicle.mini", "npc1")
        b = _actor(3, "vehicle.mini", "npc2")
        world = _MonitoredWorld([ego, a, b])
        monitor = CollisionEventMonitor()
        monitor.tick(world, 0.0)  # type: ignore[arg-type]
        assert len(world.sensors) == 3  # the ego's too
        # Each side's sensor hears the other.
        for sensor, other in zip(world.sensors[1:], (b, a)):
            sensor.listener(
                SimpleNamespace(
                    frame=7,
                    other_actor=other,
                    normal_impulse=SimpleNamespace(x=3.0, y=4.0, z=0.0),
                )
            )
        with caplog.at_level(logging.WARNING):
            collisions, _, _ = monitor.tick(world, 0.05)  # type: ignore[arg-type]
        assert len(collisions) == 1
        assert collisions[0].actors[1] == "npc2" and collisions[0].impulse == 5.0
        assert collisions[0].phase == "start"
        assert not collisions[0].ego
        assert any("Collision" in r.getMessage() for r in caplog.records)
        monitor.close()
        assert all(sensor.stopped for sensor in world.sensors)

    def test_a_vehicle_gone_before_its_sensor_is_skipped_not_fatal(self) -> None:
        # A backend takes a vehicle out of CARLA between the listing and the
        # sensor's spawn (SUMO's mesoscopic far traffic, #449): that one is
        # skipped, and the others are still sensed, then and on later ticks.
        a = _actor(2, "vehicle.mini", "sumo:far")
        b = _actor(3, "vehicle.mini", "npc2")
        world = _MonitoredWorld([a, b])
        spawn = world.spawn_actor

        def gone_once(blueprint: Any, transform: Any, attach_to: Any) -> _Sensor:
            if attach_to is a:
                raise RuntimeError("tsc_world_spawn_actor: std::exception")
            return spawn(blueprint, transform, attach_to)

        world.spawn_actor = gone_once  # type: ignore[method-assign]
        monitor = CollisionEventMonitor()
        monitor.tick(world, 0.0)  # type: ignore[arg-type]
        assert len(world.sensors) == 1
        world.actors.append(_actor(4, "vehicle.mini", "npc3"))
        for tick in range(1, SCAN_EVERY_TICKS + 1):  # to the next scan
            monitor.tick(world, 0.05 * tick)  # type: ignore[arg-type]
        assert len(world.sensors) == 2  # still logging: npc3 is sensed
        monitor.close()

    def test_a_walker_that_falls_is_logged_once(self) -> None:
        walker = _actor(5, "walker.pedestrian.0001", "w1")
        world = _MonitoredWorld([walker])
        monitor = CollisionEventMonitor()
        falls: list[Any] = []
        for tick in range(80):
            world.poses[5] = (0.1 * tick, 0.0, 1.0, 80.0 if tick >= 60 else 0.0)
            falls += monitor.tick(world, tick * 0.05)[1]  # type: ignore[arg-type]
        assert [f.role for f in falls] == ["w1"]

    def test_a_walker_bumped_into_the_air_is_not_fallen(self) -> None:
        """Pushed up half a metre, it lands where it stood: no fall; one that
        goes down below where it stood has fallen."""
        walker = _actor(5, "walker.pedestrian.0001", "w1")
        world = _MonitoredWorld([walker])
        monitor = CollisionEventMonitor()
        falls: list[Any] = []
        for tick in range(200):
            z = 0.94
            if 100 <= tick < 105:
                z = 1.43  # in the air a moment
            if tick >= 170:
                z = 0.2  # down
            world.poses[5] = (0.01 * tick, 0.0, z, 0.0)
            falls += monitor.tick(world, tick * 0.05)[1]  # type: ignore[arg-type]
        assert [round(f.t, 2) for f in falls] == [8.5]

    def test_a_walker_already_gone_is_logged_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A walker whose destroy() raises was already gone: that is the one
        line logged, not "despawned" as well (#2401)."""

        def destroy() -> None:
            raise RuntimeError("actor already destroyed")

        walker = SimpleNamespace(id=5, destroy=destroy)
        world = SimpleNamespace(
            get_actor=lambda actor_id: walker,
            get_actors=lambda: SimpleNamespace(filter=lambda pattern: []),
        )
        monitor = CollisionEventMonitor()
        with caplog.at_level(logging.INFO, logger="autoware_carla_scenario"):
            removed = monitor._remove_walker(world, 5, "w1")  # type: ignore[arg-type]
        assert removed
        lines = [
            r.getMessage() for r in caplog.records if "fallen walker" in r.getMessage()
        ]
        assert lines == ["fallen walker: 'w1' was already gone from the world"]
        monitor.close()

    def test_a_walker_that_appears_is_not_fallen(self) -> None:
        walker = _actor(5, "walker.pedestrian.0001", "w1")
        world = _MonitoredWorld([walker])
        monitor = CollisionEventMonitor()
        falls: list[Any] = []
        for tick in range(80):
            z = -500.0 if tick < 20 else (2.0 if tick < 25 else 1.0)
            world.poses[5] = (0.0, 0.0, z, 0.0)
            falls += monitor.tick(world, tick * 0.05)[1]  # type: ignore[arg-type]
        assert falls == []


def test_the_new_records_follow_the_schema(tmp_path: Any) -> None:
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA_PATH.read_text()))
    recorder = TrajectoryRecorder(tmp_path / "t.jsonl")
    recorder._out = (tmp_path / "t.jsonl").open("wb")  # noqa: SLF001
    recorder.record_waypoint_arrival(
        "r", WaypointArrival("npc1", 2, "condition", "driver", 5.0, 6.5)
    )
    recorder.record_collision(
        SimpleNamespace(
            frame=3,
            t=1.0,
            actors=["a", "b"],
            ids=[1, 2],
            impulse=9.0,
            ego=False,
            phase="end",
            duration=2.5,
            start_frame=2,
        )
    )
    recorder.record_walker_fallen(
        SimpleNamespace(frame=3, t=1.0, id=4, role="w", drop=0.8, tilt=0.0)
    )
    recorder.close()
    lines = [
        json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()
    ]
    assert [line["type"] for line in lines] == [
        "waypoint_arrival",
        "collision",
        "walker_fallen",
    ]
    for line in lines:
        validator.validate(line)
    assert lines[0]["error_s"] == pytest.approx(1.5)
    assert (lines[1]["frame"], lines[1]["start_frame"]) == (3, 2)


def test_an_always_true_gate_never_holds_the_entity() -> None:
    mark = PaceMark(1, 20.0, gate=AlwaysTrueCondition())
    pacer = RoutePacer("npc1", "driver", [mark], 1.0, 8.0)
    assert pacer.speed(_WORLD, 0.0, 0.0, cruise=8.0, limit=15.0) == 8.0


def test_a_hold_in_the_measured_entitys_way_is_let_go(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Held for the ego's progress, in the ego's lane just ahead of it, while
    the ego stands behind it: after BLOCK_WAIT_S the hold is let go."""
    import autoware_carla_scenario.actions._route_pacing as pacing

    monkeypatch.setattr(
        pacing, "route_s_of_carla_point", lambda x, y, near=None: (x, 0.5)
    )
    gate = _Progress(target=50.0)
    gate.now = 10.0  # the ego, standing at route s 10
    mark = PaceMark(1, 1.0, gate=gate)
    pacer = RoutePacer("npc1", "driver", [mark], 0.5, 0.0)
    pacer.observe(1.0, 0.0)
    with caplog.at_level(logging.WARNING):
        t = 0.0
        while t < pacing.BLOCK_WAIT_S + 0.5:
            pacer.speed(_WORLD, 1.0, t, 8.0, 15.0, position=(18.0, 0.0))
            t += 0.05
    assert mark.opened_at is not None
    assert sum("stops holding" in r.getMessage() for r in caplog.records) == 1


def test_a_hold_let_go_for_one_entity_is_not_let_go_for_another(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Let go at a waypoint gated on the standing ego, the entity is held
    at the next one, gated on another entity that stands at about the same
    route s: that one is waited for afresh."""
    import autoware_carla_scenario.actions._route_pacing as pacing

    monkeypatch.setattr(
        pacing, "route_s_of_carla_point", lambda x, y, near=None: (x, 0.5)
    )
    gate1 = _Progress(target=50.0)
    gate1.now = 10.0  # the ego, standing at route s 10
    gate2 = _Progress(target=50.0, entity="npc3")
    gate2.now = 10.2  # npc3, standing abreast of it
    marks = [PaceMark(1, 1.0, gate=gate1), PaceMark(2, 3.0, gate=gate2)]
    pacer = RoutePacer("npc1", "driver", marks, 0.5, 0.0)
    pacer.observe(1.0, 0.0)
    t = 0.0
    while marks[0].opened_at is None:
        pacer.speed(_WORLD, 1.0, t, 8.0, 15.0, position=(18.0, 0.0))
        t += 0.05
    pacer.observe(3.0, t)
    stop = t + pacing.BLOCK_WAIT_S - 0.5
    while t < stop:
        pacer.speed(_WORLD, 3.0, t, 8.0, 15.0, position=(18.0, 0.0))
        t += 0.05
    assert marks[1].opened_at is None


def test_a_hold_out_of_the_measured_entitys_way_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autoware_carla_scenario.actions._route_pacing as pacing

    # Beside the route (8 m off its line): not in the ego's way.
    monkeypatch.setattr(
        pacing, "route_s_of_carla_point", lambda x, y, near=None: (x, 8.0)
    )
    gate = _Progress(target=50.0)
    gate.now = 10.0
    mark = PaceMark(1, 1.0, gate=gate)
    pacer = RoutePacer("npc1", "driver", [mark], 0.5, 0.0)
    pacer.observe(1.0, 0.0)
    t = 0.0
    while t < 10.0:
        assert pacer.speed(_WORLD, 1.0, t, 8.0, 15.0, position=(18.0, 0.0)) == 0.0
        t += 0.05
    assert mark.opened_at is None


def test_a_contact_is_logged_when_it_starts_and_when_it_ends() -> None:
    a = _actor(2, "vehicle.mini", "npc1")
    b = _actor(3, "vehicle.mini", "npc2")
    world = _MonitoredWorld([a, b])
    monitor = CollisionEventMonitor()
    monitor.tick(world, 0.0)  # type: ignore[arg-type]
    records: list[Any] = []
    t = 0.05
    while t < 6.0:
        if t < 3.0:  # in contact for 3 s, an event every tick
            world.sensors[0].listener(
                SimpleNamespace(
                    frame=int(t * 20),
                    other_actor=b,
                    normal_impulse=SimpleNamespace(x=1.0, y=0.0, z=0.0),
                )
            )
        records += monitor.tick(world, t)[0]  # type: ignore[arg-type]
        t += 0.05
    assert [r.phase for r in records] == ["start", "end"]
    assert records[1].duration == pytest.approx(2.95, abs=0.06)


def test_a_contacts_records_each_name_one_tick() -> None:
    """#2019: a contact lasting several ticks, heard a tick before the tick
    that takes it up: the start record is that tick's frame and time, the end
    record the frame and time of the tick that saw it end, and the frame of
    its first event is start_frame on both."""
    a = _actor(2, "vehicle.mini", "npc1")
    b = _actor(3, "vehicle.mini", "npc2")
    world = _MonitoredWorld([a, b])
    monitor = CollisionEventMonitor()
    monitor.tick(world, 0.0)  # type: ignore[arg-type]
    records: list[Any] = []
    times: dict[int, float] = {}  # each tick's frame: its time
    for tick in range(1, 100):
        t = round(0.05 * tick, 2)
        world.frame = 500 + tick
        times[world.frame] = t
        if tick <= 20:  # in contact for 20 ticks, heard on the frame before
            world.sensors[0].listener(
                SimpleNamespace(
                    frame=world.frame - 1,
                    other_actor=b,
                    normal_impulse=SimpleNamespace(x=1.0, y=0.0, z=0.0),
                )
            )
        records += monitor.tick(world, t)[0]  # type: ignore[arg-type]
    assert [r.phase for r in records] == ["start", "end"]
    start, end = records
    for record in records:
        assert times[record.frame] == record.t
        assert record.start_frame == 500
    assert (start.frame, start.t) == (501, 0.05)
    # Last heard on tick 20 (t = 1.0); quiet for more than REPEAT_S on tick 41.
    assert (end.frame, end.t) == (541, 2.05)
    assert end.duration == pytest.approx(0.95)


def test_a_contact_still_going_when_the_run_ends_is_ended_with_it() -> None:
    """#1539: a contact that never goes quiet for REPEAT_S still gets its end
    record, from finish(), with how long it lasted and its strongest impulse."""
    a = _actor(2, "vehicle.mini", "npc1")
    b = _actor(3, "vehicle.mini", "npc2")
    world = _MonitoredWorld([a, b])
    monitor = CollisionEventMonitor()
    monitor.tick(world, 0.0)  # type: ignore[arg-type]
    records: list[Any] = []
    t = 0.05
    last = t
    while t < 3.0:  # in contact until the run ends
        world.frame = int(round(t * 20)) + 1000
        world.sensors[0].listener(
            SimpleNamespace(
                frame=int(t * 20),
                other_actor=b,
                normal_impulse=SimpleNamespace(x=4.0 if t > 2.0 else 1.0, y=0.0, z=0.0),
            )
        )
        records += monitor.tick(world, t)[0]  # type: ignore[arg-type]
        last = t
        t += 0.05
    assert [r.phase for r in records] == ["start"]
    ended = monitor.finish(last)
    monitor.close()
    assert [r.phase for r in ended] == ["end"]
    end = ended[0]
    # The last tick's frame and time (#2019), and the contact's first event.
    assert end.frame == world.frame and end.t == last
    assert end.start_frame == records[0].start_frame == 1
    assert end.duration == pytest.approx(last - records[0].t)
    assert end.impulse == 4.0
    assert end.actors == ["npc1", "npc2"] and not end.ego
    # Only once, and harmless after close.
    assert monitor.finish(last) == []


def test_finish_takes_up_the_events_heard_since_the_last_tick() -> None:
    a = _actor(2, "vehicle.mini", "npc1")
    b = _actor(3, "vehicle.mini", "npc2")
    world = _MonitoredWorld([a, b])
    monitor = CollisionEventMonitor()
    monitor.tick(world, 0.0)  # type: ignore[arg-type]
    world.sensors[0].listener(
        SimpleNamespace(
            frame=4,
            other_actor=b,
            normal_impulse=SimpleNamespace(x=2.0, y=0.0, z=0.0),
        )
    )
    records = monitor.finish(0.2)
    monitor.close()
    assert [(r.phase, r.duration) for r in records] == [("start", None), ("end", 0.0)]


def test_finish_on_a_tick_the_monitor_did_not_see_takes_that_ticks_frame() -> None:
    """#2019: finish() given the frame of its time ends the contacts on it,
    though the monitor's last tick was an earlier one."""
    a = _actor(2, "vehicle.mini", "npc1")
    b = _actor(3, "vehicle.mini", "npc2")
    world = _MonitoredWorld([a, b])
    monitor = CollisionEventMonitor()
    world.frame = 10
    monitor.tick(world, 0.0)  # type: ignore[arg-type]
    world.sensors[0].listener(
        SimpleNamespace(
            frame=10,
            other_actor=b,
            normal_impulse=SimpleNamespace(x=2.0, y=0.0, z=0.0),
        )
    )
    world.frame = 11
    monitor.tick(world, 0.05)  # type: ignore[arg-type]
    records = monitor.finish(0.1, 12)
    monitor.close()
    assert [(r.phase, r.frame, r.t, r.start_frame) for r in records] == [
        ("end", 12, 0.1, 10)
    ]


def test_finish_with_no_contact_records_nothing() -> None:
    world = _MonitoredWorld([_actor(2, "vehicle.mini", "npc1")])
    monitor = CollisionEventMonitor()
    monitor.tick(world, 0.0)  # type: ignore[arg-type]
    monitor.close()
    assert monitor.finish(0.05) == []


def _register_walker(monkeypatch: pytest.MonkeyPatch, role: str, actor_id: int) -> None:
    """An entity answering to *role* whose walker is *actor_id*, for the run."""
    from autoware_carla_scenario.entity import registry

    entity = SimpleNamespace(actor=SimpleNamespace(id=actor_id))
    monkeypatch.setitem(registry._PEDESTRIANS, role, entity)  # noqa: SLF001


def test_a_fallen_walker_is_despawned_after_it_has_lain_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autoware_carla_scenario.actions.despawn as despawn

    gone: list[str] = []

    def despawn_entity(world: Any, name: str, label: str) -> int:
        gone.append(name)
        return 9

    monkeypatch.setattr(despawn, "despawn_entity", despawn_entity)
    _register_walker(monkeypatch, "w1", 5)
    walker = _actor(5, "walker.pedestrian.0001", "w1")
    world = _MonitoredWorld([walker])
    monitor = CollisionEventMonitor(despawn_fallen_after_s=5.0)
    despawned: list[Any] = []
    fell_at = None
    for tick in range(300):
        t = tick * 0.05
        world.poses[5] = (0.0, 0.0, 1.0, 80.0 if tick >= 60 else 0.0)
        _, falls, out = monitor.tick(world, t)  # type: ignore[arg-type]
        if falls:
            fell_at = t
        despawned += [(name, t) for name, _ in out]
    assert fell_at is not None
    assert gone == ["w1"]
    ((name, at),) = despawned
    assert name == "w1" and 5.0 <= at - fell_at < 5.5


def test_a_fallen_walker_is_despawned_on_its_tick_on_a_summed_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CARLA's clock is a running sum of the 0.05 s tick, so 100 ticks after
    the fall read a hair short of 5 s; the walker still goes on that tick,
    not one late (#845)."""
    import autoware_carla_scenario.actions.despawn as despawn

    monkeypatch.setattr(despawn, "despawn_entity", lambda world, name, label: 9)
    _register_walker(monkeypatch, "w1", 5)
    walker = _actor(5, "walker.pedestrian.0001", "w1")
    world = _MonitoredWorld([walker])
    monitor = CollisionEventMonitor(despawn_fallen_after_s=5.0)
    fell: Optional[int] = None
    despawned: Optional[int] = None
    t = fell_at = 0.0
    for tick in range(300):
        world.poses[5] = (0.0, 0.0, 1.0, 80.0 if tick >= 60 else 0.0)
        _, falls, out = monitor.tick(world, t)  # type: ignore[arg-type]
        if falls:
            fell = tick
            fell_at = t
        if out and despawned is None:
            despawned = tick
            assert t - fell_at < 5.0  # the summed clock falls short
        t += 0.05
    assert fell is not None and despawned == fell + 100


class _ActorList(list):
    def filter(self, pattern: str) -> list[Any]:
        prefix = pattern.rstrip("*")
        return [a for a in self if str(a.type_id).startswith(prefix)]


class _RemovableWorld(_MonitoredWorld):
    """A world whose walkers (and their controllers) can be destroyed."""

    def __init__(self, actors: list[SimpleNamespace]) -> None:
        super().__init__(actors)
        self.destroyed: list[int] = []
        for actor in actors:
            self._destroyable(actor)

    def _destroyable(self, actor: SimpleNamespace) -> None:
        def destroy() -> bool:
            self.destroyed.append(actor.id)
            self.actors.remove(actor)
            self.poses.pop(actor.id, None)
            return True

        actor.destroy = destroy
        actor.stop = lambda: None

    def add(self, actor: SimpleNamespace) -> None:
        self._destroyable(actor)
        self.actors.append(actor)

    def get_actors(self) -> _ActorList:
        return _ActorList(self.actors)

    def get_actor(self, actor_id: int) -> Any:
        return next((a for a in self.actors if a.id == actor_id), None)


class _WalkerOwner:
    """A traffic backend that put walker *owned* in the world."""

    def __init__(self, owned: int) -> None:
        self.owned = owned
        self.removed: list[int] = []

    def remove_walker(self, world: Any, actor: Any) -> bool:
        if actor.id != self.owned:
            return False
        self.removed.append(actor.id)
        return True


def _fall(
    world: _MonitoredWorld, monitor: CollisionEventMonitor, walker_id: int
) -> tuple[Optional[float], list[tuple[str, int, float]]]:
    """Tick *walker_id* down at 3 s and on for 15 s: when it fell, and what
    was despawned when."""
    fell_at: Optional[float] = None
    out: list[tuple[str, int, float]] = []
    for tick in range(300):
        t = tick * 0.05
        if walker_id in world.poses or tick == 0:
            world.poses[walker_id] = (0.0, 0.0, 1.0, 80.0 if tick >= 60 else 0.0)
        _, falls, gone = monitor.tick(world, t)  # type: ignore[arg-type]
        if falls:
            fell_at = t
        out += [(name, actor_id, t) for name, actor_id in gone]
    return fell_at, out


def test_a_fallen_walker_no_entity_stands_for_is_destroyed_by_its_actor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1240: a walker with no role_name is not in the registry; it is
    still destroyed, its AI controller first, and its despawn returned."""
    import autoware_carla_scenario.actions.despawn as despawn

    called: list[str] = []
    monkeypatch.setattr(
        despawn, "despawn_entity", lambda world, name, label: called.append(name)
    )
    walker = SimpleNamespace(
        id=5,
        type_id="walker.pedestrian.0015",
        attributes={},
        bounding_box=SimpleNamespace(extent=SimpleNamespace(z=0.9)),
    )
    world = _RemovableWorld([walker])
    controller = SimpleNamespace(
        id=6, type_id="controller.ai.walker", attributes={}, parent=walker
    )
    world.add(controller)
    other = SimpleNamespace(
        id=8,
        type_id="controller.ai.walker",
        attributes={},
        parent=SimpleNamespace(id=99),
    )
    world.add(other)
    monitor = CollisionEventMonitor(despawn_fallen_after_s=5.0)
    fell_at, out = _fall(world, monitor, 5)
    assert fell_at is not None
    assert called == []
    ((name, actor_id, at),) = out
    assert (name, actor_id) == ("walker.pedestrian.0015", 5)
    assert 5.0 <= at - fell_at < 5.5
    assert world.destroyed == [6, 5]  # the controller, then the walker
    assert monitor._down == {}  # noqa: SLF001


def test_a_fallen_sumo_mirror_is_taken_back_from_its_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autoware_carla_scenario.actions.despawn as despawn

    monkeypatch.setattr(despawn, "despawn_entity", lambda world, name, label: None)
    walker = _actor(5, "walker.pedestrian.0001", "sumo:p7")
    world = _RemovableWorld([walker])
    backend = _WalkerOwner(5)
    monitor = CollisionEventMonitor(
        despawn_fallen_after_s=5.0,
        traffic_backend=backend,  # type: ignore[arg-type]
    )
    fell_at, out = _fall(world, monitor, 5)
    assert fell_at is not None
    assert [(name, actor_id) for name, actor_id, _ in out] == [("sumo:p7", 5)]
    assert backend.removed == [5]
    assert world.destroyed == [5]


def test_a_fallen_walker_that_left_the_world_is_forgotten(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """#2701: a SUMO person's mirror that fell, then reached its destination
    (its backend took it out of the world), is not despawned as a fall later,
    nor warned of as "not in the world"."""
    walker = _actor(5, "walker.pedestrian.0001", "sumo:p7")
    world = _RemovableWorld([walker])
    monitor = CollisionEventMonitor(despawn_fallen_after_s=5.0)
    fell_at: Optional[float] = None
    gone: list[tuple[str, int]] = []
    with caplog.at_level(
        logging.INFO, logger="autoware_carla_scenario.collision_events"
    ):
        for tick in range(300):
            t = tick * 0.05
            if tick < 100:
                world.poses[5] = (0.0, 0.0, 1.0, 80.0 if tick >= 60 else 0.0)
            elif tick == 100:  # the backend takes the person out
                world.actors.remove(walker)
                world.poses.pop(5)
            _, falls, despawned = monitor.tick(world, t)  # type: ignore[arg-type]
            if falls:
                fell_at = t
            gone += despawned
    assert fell_at is not None and fell_at < 5.0
    assert gone == []
    assert "not in the world" not in caplog.text
    assert "removed after 5s" in caplog.text  # the fall's warning
    assert monitor._down == {}  # noqa: SLF001
    assert monitor._settled == {}  # noqa: SLF001
    assert 5 not in monitor._fallen  # noqa: SLF001


def test_a_fall_is_warned_as_left_where_it_is_only_without_a_despawn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    walker = _actor(5, "walker.pedestrian.0001", "sumo:p7")
    monitor = CollisionEventMonitor(despawn_fallen_after_s=None)
    with caplog.at_level(
        logging.WARNING, logger="autoware_carla_scenario.collision_events"
    ):
        fell_at, out = _fall(_RemovableWorld([walker]), monitor, 5)
    assert fell_at is not None and out == []
    assert "left where it is" in caplog.text
    assert "removed after" not in caplog.text


def test_a_fallen_registered_walker_still_goes_through_despawn_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import autoware_carla_scenario.actions.despawn as despawn

    called: list[str] = []

    def despawn_entity(world: Any, name: str, label: str) -> int:
        called.append(name)
        return 5

    monkeypatch.setattr(despawn, "despawn_entity", despawn_entity)
    _register_walker(monkeypatch, "w1", 5)
    walker = _actor(5, "walker.pedestrian.0001", "w1")
    world = _RemovableWorld([walker])
    backend = _WalkerOwner(5)
    monitor = CollisionEventMonitor(
        despawn_fallen_after_s=5.0,
        traffic_backend=backend,  # type: ignore[arg-type]
    )
    _, out = _fall(world, monitor, 5)
    assert called == ["w1"]
    assert [(name, actor_id) for name, actor_id, _ in out] == [("w1", 5)]
    assert backend.removed == [] and world.destroyed == []


def test_a_fallen_registered_walker_ends_the_run_holding_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallen walker goes through the real despawn_entity: the run that
    held its movement is stopped and gives it back (#3317)."""
    import autoware_carla_scenario.actions.spawn as spawn
    from autoware_carla_scenario.actions.base import reset_control_slots
    from autoware_carla_scenario.control_domain import MOVEMENT
    from autoware_carla_scenario.entity import registry

    from .test_control_domain import _Command, _Switch

    monkeypatch.setattr(spawn, "forget_brought_in", lambda world, name: None)
    entity = SimpleNamespace(
        actor=SimpleNamespace(id=5),
        release_from_traffic=lambda world: None,
        destroy=lambda: None,
    )
    monkeypatch.setitem(registry._PEDESTRIANS, "w1", entity)  # noqa: SLF001
    reset_control_slots()
    try:
        walk = _Command("walk", MOVEMENT, entity="w1", until=_Switch())
        walk.tick(None, 0.0)  # type: ignore[arg-type]
        assert control_holder("w1", ControlDomain.LONGITUDINAL, 0.05) is not None
        walker = _actor(5, "walker.pedestrian.0001", "w1")
        world = _RemovableWorld([walker])
        monitor = CollisionEventMonitor(despawn_fallen_after_s=5.0)
        _, out = _fall(world, monitor, 5)
        assert [(name, actor_id) for name, actor_id, _ in out] == [("w1", 5)]
        assert walk.state is ActionState.COMPLETE
        for domain in MOVEMENT:
            assert control_holder("w1", domain, 15.0) is None
        monitor.close()
    finally:
        reset_control_slots()


def test_a_walker_under_a_registered_role_but_another_actor_is_removed_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entity answering to the role has another walker now: the fallen
    one is removed by its actor, the entity left alone."""
    import autoware_carla_scenario.actions.despawn as despawn

    called: list[str] = []
    monkeypatch.setattr(
        despawn, "despawn_entity", lambda world, name, label: called.append(name)
    )
    _register_walker(monkeypatch, "w1", 77)
    walker = _actor(5, "walker.pedestrian.0001", "w1")
    world = _RemovableWorld([walker])
    monitor = CollisionEventMonitor(despawn_fallen_after_s=5.0)
    _, out = _fall(world, monitor, 5)
    assert called == []
    assert [(name, actor_id) for name, actor_id, _ in out] == [("w1", 5)]
    assert world.destroyed == [5]


def test_release_forgets_a_walker_lying_down() -> None:
    """An actor released (despawned elsewhere) is not despawned as a fall
    later: the role may answer to another actor by then."""
    monitor = CollisionEventMonitor(despawn_fallen_after_s=5.0)
    monitor._down[42] = 0.0  # noqa: SLF001
    monitor._fallen.add(42)  # noqa: SLF001
    monitor.release(42)
    assert monitor._down == {}  # noqa: SLF001
    assert 42 not in monitor._fallen  # noqa: SLF001
    assert monitor.tick(_RemovableWorld([]), 10.0)[2] == []  # type: ignore[arg-type]


def test_sumo_lets_go_of_a_person_mirror_and_its_person() -> None:
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    removed: list[str] = []
    backend = object.__new__(SumoTrafficBackend)
    mirror = _actor(5, "walker.pedestrian.0001", "sumo:p7")
    backend._persons = {"p7": mirror}  # noqa: SLF001
    backend._physics = {5: {}}  # noqa: SLF001
    backend._constant_speed = {}  # noqa: SLF001
    backend._box_offsets = {}  # noqa: SLF001
    backend._traci = SimpleNamespace(  # noqa: SLF001
        person=SimpleNamespace(remove=removed.append)
    )
    stranger = _actor(9, "walker.pedestrian.0001", "sumo:p8")
    assert not backend.remove_walker(None, stranger)
    assert not backend.remove_walker(None, _actor(6, "walker.pedestrian.0001", "w1"))
    assert backend.remove_walker(None, mirror)
    assert backend._persons == {} and backend._physics == {}  # noqa: SLF001
    assert removed == ["p7"]


def test_sumo_lets_go_of_a_mirror_whose_person_has_left_already() -> None:
    """A person SUMO took out itself (arrived) cannot be removed again: the
    mirror is let go of all the same."""
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    def remove(person: str) -> None:
        raise RuntimeError(f"Person '{person}' is not known")

    backend = object.__new__(SumoTrafficBackend)
    mirror = _actor(5, "walker.pedestrian.0001", "sumo:p7")
    backend._persons = {"p7": mirror}  # noqa: SLF001
    backend._physics = {}  # noqa: SLF001
    backend._constant_speed = {5: 1.2}  # noqa: SLF001
    backend._box_offsets = {5: (0.0, 0.0)}  # noqa: SLF001
    backend._traci = SimpleNamespace(person=SimpleNamespace(remove=remove))  # noqa: SLF001
    assert backend.remove_walker(None, mirror)
    assert backend._persons == {}  # noqa: SLF001
    assert backend._constant_speed == {} and backend._box_offsets == {}  # noqa: SLF001


class _SnapshotWorld:
    """A world whose snapshot holds the actors of *poses*."""

    id = 1

    def __init__(self, actors: dict[int, tuple[str, float, float, float]]) -> None:
        self.actors = actors

    def get_snapshot(self) -> Any:
        def seen(actor_id: int, x: float, y: float, speed: float) -> Any:
            return SimpleNamespace(
                id=actor_id,
                get_transform=lambda: SimpleNamespace(
                    location=SimpleNamespace(x=x, y=y, z=0.0),
                    rotation=SimpleNamespace(yaw=0.0),
                ),
                get_velocity=lambda: SimpleNamespace(x=speed, y=0.0, z=0.0),
            )

        class _Snapshot(list):
            frame = 1

        return _Snapshot(seen(i, x, y, v) for i, (_, x, y, v) in self.actors.items())

    def get_actor(self, actor_id: int) -> Any:
        if actor_id not in self.actors:
            return None  # as CARLA's world says of one not in it
        type_id = self.actors[actor_id][0]
        extent = (2.0, 1.0) if type_id.startswith("vehicle.") else (0.3, 0.3)
        return SimpleNamespace(
            type_id=type_id,
            bounding_box=SimpleNamespace(
                extent=SimpleNamespace(x=extent[0], y=extent[1], z=1.0)
            ),
        )


def test_a_walker_ahead_is_found_and_one_beside_is_not() -> None:
    from autoware_carla_scenario.utils import clearance

    clearance._CACHE.frame = -1
    world = _SnapshotWorld(
        {
            1: ("vehicle.mini", 0.0, 0.0, 0.0),
            2: ("walker.pedestrian.0001", 6.0, 0.5, 0.0),
            3: ("walker.pedestrian.0001", 6.0, 5.0, 0.0),
        }
    )
    found = clearance.first_in_way(world, 1, 0.0, 0.0, 0.0, "walker", 8.0, 1.5)
    assert found is not None and found.id == 2
    assert clearance.first_in_way(world, 1, 0.0, 0.0, 180.0, "walker", 8.0, 1.5) is None


class _Controller:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def start(self) -> None:
        self.calls.append("start")

    def go_to_location(self, location: Any) -> None:
        self.calls.append(("go", round(location.x, 1)))

    def set_max_speed(self, speed: float) -> None:
        self.calls.append(("speed", speed))

    def stop(self) -> None:
        self.calls.append("stop")

    def destroy(self) -> None:
        self.calls.append("destroy")


class _AiWorld:
    def __init__(self, navmesh: bool, world_id: int) -> None:
        self.id = world_id
        self.navmesh = navmesh
        self.controller = _Controller()

    def set_pedestrians_cross_factor(self, factor: float) -> None:
        self.cross_factor = factor

    def get_random_location_from_navigation(self) -> Any:
        return SimpleNamespace(x=0.0, y=0.0, z=0.0) if self.navmesh else None

    def get_blueprint_library(self) -> Any:
        return SimpleNamespace(find=lambda name: name)

    def spawn_actor(self, blueprint: Any, transform: Any, attach_to: Any) -> Any:
        assert blueprint == "controller.ai.walker"
        return self.controller


def path_of(length: float) -> Any:
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    return ResolvedTrajectory([0.0, length], [0.0, 0.0], [0.0, 0.0], [None, None])


def test_a_routed_walker_is_walked_by_carlas_controller() -> None:
    from autoware_carla_scenario.entity import _walker_ai

    world = _AiWorld(True, 101)
    where = SimpleNamespace(x=0.0, y=0.0, z=-500.0)
    walker = SimpleNamespace(
        id=55,
        get_world=lambda: world,
        get_location=lambda: where,
        apply_control=lambda control: world.controller.calls.append("stand"),
    )
    path = path_of(25.0)
    # Still under the map (brought in, not yet moved there): not started yet.
    assert _walker_ai.drive(walker, path, 0.0, 1.4, where)
    assert world.controller.calls == []
    where.z = 0.0
    assert _walker_ai.drive(walker, path, 0.0, 1.4, where)
    assert _walker_ai.drive(walker, path, 9.0, 1.4, where)  # 2 m short: reached
    assert _walker_ai.drive(walker, path, 9.5, 0.0, where)  # held: speed 0
    assert _walker_ai.drive(walker, path, 9.5, 1.0, where)  # on: target again
    _walker_ai.release(55)
    assert world.controller.calls == [
        "start",
        ("go", 10.0),
        ("speed", 1.4),
        ("go", 20.0),
        ("speed", 0.0),
        ("go", 20.0),
        ("speed", 1.0),
        "stop",
        "destroy",
    ]


def test_a_walker_off_its_walk_is_stepped_toward_it_after_a_few_ticks(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """One that stands more than _START_NEAR_M off its walk waits a few ticks
    (one just brought in reads its old place), then is stepped toward it
    (``False``), said once, until its controller takes it near enough (#2593)."""
    from autoware_carla_scenario.entity import _walker_ai

    world = _AiWorld(True, 105)
    where = SimpleNamespace(x=0.0, y=8.0, z=0.0)
    walker = SimpleNamespace(id=61, get_world=lambda: world, get_location=lambda: where)
    path = path_of(25.0)
    with caplog.at_level(logging.WARNING):
        for _ in range(_walker_ai._START_WAIT_TICKS):  # noqa: SLF001
            assert _walker_ai.drive(walker, path, 0.0, 1.4, where)
        assert not _walker_ai.drive(walker, path, 0.0, 1.4, where)
        assert not _walker_ai.drive(walker, path, 0.0, 1.4, where)
    assert sum("off its walk" in r.getMessage() for r in caplog.records) == 1
    assert world.controller.calls == []
    where.y = 1.0  # stepped near enough: its controller starts
    assert _walker_ai.drive(walker, path, 0.0, 1.4, where)
    assert world.controller.calls[0] == "start"
    assert 61 not in _walker_ai._START_WAITED  # noqa: SLF001
    _walker_ai.release(61)


def test_a_walkers_own_cross_factor_is_set_as_its_controller_starts() -> None:
    from autoware_carla_scenario.entity import _walker_ai

    world = _AiWorld(True, 103)
    factors: list[float] = []
    world.set_pedestrians_cross_factor = factors.append  # type: ignore[assignment]
    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    for walker_id, factor in ((57, 1.0), (58, 0.0), (60, None)):
        walker = SimpleNamespace(id=walker_id, get_world=lambda: world)
        assert _walker_ai.drive(walker, path_of(25.0), 0.0, 1.4, where, factor)
        _walker_ai.release(walker_id)
    # Each set just before its start and put back after; None leaves it.
    assert factors == [1.0, 0.0, -1.0, 0.0]


def test_without_a_navmesh_the_walker_is_stepped_and_it_is_said_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from autoware_carla_scenario.entity import _walker_ai
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    world = _AiWorld(False, 102)
    walker = SimpleNamespace(id=56, get_world=lambda: world)
    path = ResolvedTrajectory([0.0, 25.0], [0.0, 0.0], [0.0, 0.0], [None, None])
    with caplog.at_level(logging.WARNING):
        assert not _walker_ai.drive(walker, path, 0.0, 1.4)
        assert not _walker_ai.drive(walker, path, 1.0, 1.4)
    assert sum("navigation mesh" in r.getMessage() for r in caplog.records) == 1
    assert world.controller.calls == []


def test_a_target_near_enough_counts_as_reached_off_the_walk() -> None:
    """Taken off the line of its walk, the walker projects short of the
    target; 2 m from it in a straight line, it has reached it all the same."""
    from autoware_carla_scenario.entity import _walker_ai

    world = _AiWorld(True, 104)
    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker = SimpleNamespace(id=59, get_world=lambda: world, get_location=lambda: where)
    assert _walker_ai.drive(walker, path_of(25.0), 0.0, 1.4, where)
    beside = SimpleNamespace(x=9.0, y=1.5, z=0.0)
    assert _walker_ai.drive(walker, path_of(25.0), 3.0, 1.4, beside)
    _walker_ai.release(59)
    assert ("go", 20.0) in world.controller.calls


def _road_between(monkeypatch: pytest.MonkeyPatch, a: float, b: float) -> None:
    """A map whose road runs across the walk from x=a to x=b; walkway else."""
    from autoware_carla_scenario.entity import _walker_ai

    monkeypatch.setattr(
        _walker_ai, "_kind_at", lambda x, y: "road" if a < x < b else "walk"
    )


def test_a_walks_road_stretches_are_found_along_its_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.entity import _walker_ai

    _road_between(monkeypatch, 10.0, 17.0)
    assert _walker_ai.road_stretches(path_of(30.0)) == [(10.5, 16.5)]
    # Ending on the road: the stretch runs to the walk's end.
    _road_between(monkeypatch, 10.0, 99.0)
    assert _walker_ai.road_stretches(path_of(30.0)) == [(10.5, 30.0)]
    # Starting on the road (a walk along its edge from where it appears).
    _road_between(monkeypatch, -5.0, 12.0)
    assert _walker_ai.road_stretches(path_of(30.0)) == [(0.0, 11.5)]
    # Along the road's edge all the way, however long.
    _road_between(monkeypatch, -5.0, 999.0)
    assert _walker_ai.road_stretches(path_of(240.0)) == [(0.0, 240.0)]


def test_a_walker_that_may_cross_is_stepped_over_the_road_and_handed_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On the controller to the kerb, stepped across, back on it only on the
    far pavement a metre on; one that may not cross is never stepped."""
    from autoware_carla_scenario.entity import _walker_ai

    _road_between(monkeypatch, 10.0, 17.0)
    world = _AiWorld(True, 105)
    path = path_of(30.0)
    steps: dict[float, bool] = {}
    for factor, walker_id in ((1.0, 61), (0.0, 62)):
        walker = SimpleNamespace(
            id=walker_id, get_world=lambda: world, apply_control=lambda c: None
        )
        for here in (0.0, 5.0, 10.2, 14.0, 17.0, 17.6, 19.0, 25.0):
            where = SimpleNamespace(x=here, y=0.0, z=0.0)
            on = _walker_ai.drive(walker, path, here, 1.4, where, factor)
            if factor == 1.0:
                steps[here] = not on
            else:
                assert on  # never stepped
        _walker_ai.release(walker_id)
    # Stepped from just before the kerb to a metre past the far one.
    assert [here for here, stepped in steps.items() if stepped] == [10.2, 14.0, 17.0]


def test_a_walk_ending_on_the_road_is_stepped_to_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.entity import _walker_ai

    _road_between(monkeypatch, 10.0, 99.0)
    world = _AiWorld(True, 106)
    walker = SimpleNamespace(
        id=63, get_world=lambda: world, apply_control=lambda c: None
    )
    path = path_of(30.0)
    stepped = []
    for here in (0.0, 12.0, 29.0):
        where = SimpleNamespace(x=here, y=0.0, z=0.0)
        stepped.append(not _walker_ai.drive(walker, path, here, 1.4, where, 1.0))
    _walker_ai.release(63)
    assert stepped == [False, True, True]


def test_a_jump_as_the_controller_starts_is_said(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from autoware_carla_scenario.entity import _walker_ai

    world = _AiWorld(True, 107)
    walker = SimpleNamespace(
        id=64, get_world=lambda: world, apply_control=lambda c: None
    )
    path = path_of(30.0)
    with caplog.at_level(logging.WARNING):
        _walker_ai.drive(walker, path, 0.0, 1.4, SimpleNamespace(x=0.0, y=0.0, z=0.0))
        _walker_ai.drive(walker, path, 0.0, 1.4, SimpleNamespace(x=2.0, y=0.0, z=0.0))
    _walker_ai.release(64)
    assert sum("jumped" in r.getMessage() for r in caplog.records) == 1


def test_a_target_on_the_road_is_moved_to_the_nearest_walkway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A walker that may not use the road is never sent where CARLA finds it
    no route (it would walk to a random point instead): a target on the road
    goes to the nearest walkway; at its walk's end so moved, it is held."""
    from autoware_carla_scenario.entity import _walker_ai

    monkeypatch.setattr(
        _walker_ai, "_kind_at", lambda x, y: "road" if 5.0 < x < 22.0 else "walk"
    )
    monkeypatch.setattr(_walker_ai, "_nearest_walk", lambda x, y: (x, 3.0))
    world = _AiWorld(True, 107)
    sent: list[Any] = []
    world.controller.go_to_location = lambda location: sent.append(  # type: ignore[method-assign]
        (round(location.x, 1), round(location.y, 1))
    )
    where = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    walker = SimpleNamespace(id=62, get_world=lambda: world)
    path = path_of(20.0)
    assert _walker_ai.drive(walker, path, 0.0, 1.4, where, 0.0)
    assert sent == [(10.0, 3.0)]
    where.x, where.y = 20.0, 2.0  # near its end, as near as it goes
    assert _walker_ai.drive(walker, path, 19.0, 1.4, where, 0.0)
    assert sent[-1] == (20.0, 3.0)
    assert world.controller.calls[-1] == ("speed", 0.0)
    _walker_ai.release(62)
    # A walker that may cross keeps its targets (its road stretches stepped).
    world = _AiWorld(True, 108)
    sent.clear()
    world.controller.go_to_location = lambda location: sent.append(  # type: ignore[method-assign]
        (round(location.x, 1), round(location.y, 1))
    )
    walker = SimpleNamespace(id=63, get_world=lambda: world)
    monkeypatch.setattr(_walker_ai, "road_stretches", lambda path: [])
    assert _walker_ai.drive(
        walker, path, 0.0, 1.4, SimpleNamespace(x=0.0, y=0.0, z=0.0), 1.0
    )
    assert sent == [(10.0, 0.0)]
    _walker_ai.release(63)


@pytest.mark.parametrize("limit_s", [1.5, 2.0, 4.0, 60.0])
def test_a_walker_timer_reaches_a_whole_number_of_ticks_on_time(
    limit_s: float,
) -> None:
    """Added up tick by tick, a limit of whole ticks is reached on its tick,
    not one later (#3231): 80 ticks of 0.05 s sum to a little under 4.0."""
    from autoware_carla_scenario.entity import _walker_ai

    ticks = round(limit_s / 0.05)
    waited = 0.0
    for _ in range(ticks - 1):
        waited += 0.05
    assert not _walker_ai.time_reached(waited, limit_s)
    waited += 0.05
    assert _walker_ai.time_reached(waited, limit_s)


def test_a_stepped_walker_gives_way_to_a_walker_in_its_way() -> None:
    """Off its controller no crowd steers it round others: it stands for a
    walker just ahead on its walk, for at most GIVE_WAY_MAX_S at a time."""
    from autoware_carla_scenario.entity import _walker_ai

    world = _SnapshotWorld(
        {
            70: ("walker.pedestrian.0001", 0.0, 0.0, 0.0),
            71: ("walker.pedestrian.0001", 1.2, 0.1, 0.0),
        }
    )
    world.id = 709  # type: ignore[misc]
    walker = SimpleNamespace(id=70, get_world=lambda: world)
    here = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    path = path_of(20.0)
    assert _walker_ai.give_way(walker, path, 0.0, here)
    ticks = 1
    while _walker_ai.give_way(walker, path, 0.0, here):
        ticks += 1
    # 80 ticks of 0.05 s, not 81: the sum is a little under 4.0 (#3231).
    assert ticks == round(_walker_ai.GIVE_WAY_MAX_S / 0.05)
    # The way clear, and then a walker beside the walk: walks on.
    world.actors[71] = ("walker.pedestrian.0001", 1.2, 1.5, 0.0)
    world2 = _SnapshotWorld(dict(world.actors))
    world2.id = 710  # type: ignore[misc]
    walker2 = SimpleNamespace(id=70, get_world=lambda: world2)
    assert not _walker_ai.give_way(walker2, path, 0.0, here)
    _walker_ai.release(70)


def test_a_vehicle_in_the_next_lane_is_not_in_the_way_ahead() -> None:
    """Outlines, not circles, ahead too (first_box_in_way): a car 3.5 m to
    the side of a lane-wide rectangle ahead is not in it, as first_in_way's
    circles have it; one ahead in it is."""
    from autoware_carla_scenario.utils import clearance

    world = _SnapshotWorld(
        {
            1: ("vehicle.mini", 4.0, 3.5, 0.0),
            2: ("vehicle.mini", 9.0, 0.5, 0.0),
        }
    )
    world.id = 9812  # type: ignore[misc]
    found = clearance.first_box_in_way(world, 99, 0.0, 0.0, 0.0, "vehicle", 6.0, 1.3)
    assert found is None
    assert clearance.first_in_way(world, 99, 0.0, 0.0, 0.0, "vehicle", 6.0, 1.3)
    found = clearance.first_box_in_way(world, 99, 0.0, 0.0, 0.0, "vehicle", 8.0, 1.3)
    assert found is not None and found.id == 2


def test_a_walker_off_its_controller_has_its_physics_and_collisions_back() -> None:
    """Its controller's start set both off; stepping without collisions drops
    the walker through the ground."""
    from autoware_carla_scenario.entity import _walker_ai

    calls: list[tuple[str, bool]] = []
    walker = SimpleNamespace(
        set_simulate_physics=lambda on: calls.append(("physics", on)),
        set_collisions=lambda on: calls.append(("collisions", on)),
    )
    _walker_ai.own_steps(walker)
    assert calls == [("physics", True), ("collisions", True)]


def test_a_road_user_in_the_lane_beside_does_not_take_a_spot() -> None:
    """Outlines, not circles: a car 3.5 m to the side leaves the spot clear,
    one overlapping it (a margin added) takes it."""
    from autoware_carla_scenario.utils import clearance

    world = _SnapshotWorld(
        {
            1: ("vehicle.mini", 0.0, 3.5, 0.0),
            2: ("vehicle.mini", 30.0, 0.0, 0.0),
        }
    )
    world.id = 811  # type: ignore[misc]
    assert clearance.overlaps(world, 99, 0.0, 0.0, 0.0, 2.0, 1.0) is None
    assert clearance.overlaps(world, 99, 26.0, 0.5, 0.0, 2.0, 1.0) == 2
    assert clearance.overlaps(world, 99, 25.4, 0.0, 0.0, 2.0, 1.0) is None


def test_a_spawn_whose_place_is_taken_takes_one_further_on_if_allowed(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """SpawnAction does not wait (its trigger does): a place taken as it fires
    is given up for the nearest clear one within shift_max along its lane,
    else it spawns where it was due; each said, naming what stood there."""
    from autoware_carla_scenario.actions import SpawnAction
    from autoware_carla_scenario.actions import spawn as spawn_module
    from autoware_carla_scenario.coordinate import Lanelet2Pose

    taken_until = {"m": 7.0}
    monkeypatch.setattr(
        spawn_module,
        "resolve_position",
        lambda position, reference: (float(position.s), 0.0, 0.0, 0.0),
    )
    monkeypatch.setattr(
        spawn_module,
        "_along_lane",
        lambda pose, d, lanes=None: Lanelet2Pose(pose.lanelet_id, pose.s + d),
    )
    monkeypatch.setattr(
        spawn_module,
        "_taken",
        lambda world, actor_id, x, y, yaw, hl, hw, ahead=0.0, z=0.0, offset=None: (
            5 if x < taken_until["m"] else -1
        ),
    )
    held: list[float] = []
    monkeypatch.setattr(
        spawn_module,
        "_hold",
        lambda world, actor_id, x, y, yaw, hl, hw, z, offset=None: held.append(x),
    )

    def place(shift: float) -> Any:
        action = SpawnAction("npc1", position=Lanelet2Pose(3, 0.0), shift_max=shift)
        return action._place(None, 1, 2.0, 1.0)  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING):
        assert place(30.0)[0] == 8.0
        assert place(0.0)[0] == 0.0
        taken_until["m"] = 999.0
        assert place(30.0)[0] == 0.0
    said = [r.getMessage() for r in caplog.records]
    assert any("8 m on along its lane" in m and "actor 5" in m for m in said)
    assert sum("where it was due, on actor 5" in m for m in said) == 2
    assert held == [8.0, 0.0, 0.0]  # each place claimed for the frame
    taken_until["m"] = -1.0
    assert place(30.0)[0] == 0.0


def test_what_a_spawn_refuses() -> None:
    from autoware_carla_scenario.actions import SpawnAction
    from autoware_carla_scenario.coordinate import Lanelet2Pose

    with pytest.raises(ValueError, match="shift_max"):
        SpawnAction("npc1", position=Lanelet2Pose(1, 0.0), shift_max=-1.0)
    with pytest.raises(ValueError, match="ego"):
        SpawnAction("Ego")
    with pytest.raises(ValueError, match="one of the two"):
        SpawnAction()


def test_a_spawn_with_no_place_brings_the_entity_up_where_it_was_declared() -> None:
    """Parked 500 m under its declared spawn: brought straight up."""
    from autoware_carla_scenario.actions import SpawnAction
    from autoware_carla_scenario.entity.registry import (
        register_entity,
        unregister_entity,
    )

    transforms: list[Any] = []
    actor = SimpleNamespace(
        id=31,
        type_id="vehicle.mini.cooper",
        bounding_box=SimpleNamespace(extent=SimpleNamespace(x=2.0, y=1.0, z=0.8)),
        get_transform=lambda: SimpleNamespace(
            location=SimpleNamespace(x=4.0, y=5.0, z=-499.8),
            rotation=SimpleNamespace(yaw=90.0),
        ),
        set_simulate_physics=lambda on: None,
        set_transform=transforms.append,
        set_target_velocity=lambda v: None,
    )
    register_entity("npc31", SimpleNamespace(actor=actor))
    try:
        SpawnAction("npc31").tick(None, 0.0)  # type: ignore[arg-type]
    finally:
        unregister_entity("npc31")
    (put,) = transforms
    assert (put.location.x, put.location.y, put.location.z) == pytest.approx(
        (4.0, 5.0, 0.2)
    )
    assert put.rotation.yaw == pytest.approx(90.0)


def test_a_place_clear_condition_holds_while_nothing_stands_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A generic place (a lanelet pose) and a footprint: passes while no road
    user overlaps it, says once what stands there."""
    from autoware_carla_scenario.conditions import PlaceClearCondition
    from autoware_carla_scenario.conditions import place_clear as place_module
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.trajectory import resolve as resolve_module

    monkeypatch.setattr(
        resolve_module,
        "resolve_position",
        lambda position, reference=None: (10.0, 2.0, 0.0, 90.0),
    )
    seen: list[tuple[float, ...]] = []
    occupant = {"id": 7}

    def look(
        world: Any,
        x: float,
        y: float,
        yaw: float,
        hl: float,
        hw: float,
        m: float,
        z: Optional[float],
    ) -> int:
        seen.append((x, y, yaw, hl, hw, m))
        return occupant["id"]

    monkeypatch.setattr(place_module, "_occupant", look)
    condition = PlaceClearCondition(Lanelet2Pose(3, 5.0, 1.0), 4.0, 2.0, label="p")
    assert condition.check(None, 1.0) is None  # type: ignore[arg-type]
    assert seen[-1] == (10.0, 2.0, 90.0, 2.0, 1.0, 0.3)
    occupant["id"] = -1
    result = condition.check(None, 2.0)  # type: ignore[arg-type]
    assert result is not None and result.passed
    assert condition.get_details()["lanelet_id"] == 3
    with pytest.raises(ValueError):
        PlaceClearCondition(Lanelet2Pose(3, 5.0), 0.0, 2.0, label="p")


def test_a_place_clear_condition_on_a_route_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route pose is placed (on the scenario's route) when the place is
    first looked at, and once; one that cannot be placed holds nothing."""
    from autoware_carla_scenario.conditions import PlaceClearCondition
    from autoware_carla_scenario.conditions import place_clear as place_module
    from autoware_carla_scenario.trajectory import resolve as resolve_module
    from autoware_carla_scenario.trajectory.model import RouteLanePose

    placed: list[Any] = []

    def resolve(position: Any, reference: Any = None) -> tuple[float, ...]:
        placed.append(position)
        if position.ds < 0.0:
            raise ValueError("before the route's start")
        return (4.0, -3.0, 0.0, 180.0)

    monkeypatch.setattr(resolve_module, "resolve_position", resolve)
    seen: list[tuple[float, float, float]] = []

    def look(
        world: Any,
        x: float,
        y: float,
        yaw: float,
        hl: float,
        hw: float,
        m: float,
        z: Optional[float],
    ) -> int:
        seen.append((x, y, yaw))
        return -1

    monkeypatch.setattr(place_module, "_occupant", look)
    pose = RouteLanePose(ds=5.0, anchor="start")
    condition = PlaceClearCondition(pose, 4.0, 2.0, label="p")
    assert condition.check(None, 0.0) is not None  # type: ignore[arg-type]
    assert condition.check(None, 0.1) is not None  # type: ignore[arg-type]
    assert placed == [pose]
    assert seen == [(4.0, -3.0, 180.0)] * 2
    details = condition.get_details()
    assert (details["position"], details["x"], details["y"]) == (
        "RouteLanePose",
        4.0,
        -3.0,
    )
    nowhere = PlaceClearCondition(
        RouteLanePose(ds=-5.0, anchor="start"), 4.0, 2.0, label="q"
    )
    assert nowhere.check(None, 0.0) is None  # type: ignore[arg-type]


def test_a_place_with_no_heading_faces_along_its_lane(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route pose without a yaw: the rectangle lies along the lane it is on."""
    from autoware_carla_scenario.conditions import PlaceClearCondition
    from autoware_carla_scenario.conditions import place_clear as place_module
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.route import active as active_module
    from autoware_carla_scenario.trajectory import resolve as resolve_module
    from autoware_carla_scenario.trajectory.model import RouteOppositePose

    monkeypatch.setattr(
        resolve_module,
        "resolve_position",
        lambda position, reference=None: (
            (4.0, -3.0, 0.0, -90.0)
            if isinstance(position, Lanelet2Pose)
            else (4.0, -3.0, 0.0, None)
        ),
    )
    monkeypatch.setattr(
        active_module, "lane_place", lambda position: Lanelet2Pose(7, 2.0)
    )
    seen: list[float] = []

    def look(
        world: Any,
        x: float,
        y: float,
        yaw: float,
        hl: float,
        hw: float,
        m: float,
        z: Optional[float],
    ) -> int:
        seen.append(yaw)
        return -1

    monkeypatch.setattr(place_module, "_occupant", look)
    pose = RouteOppositePose(ds=5.0, lane=1, anchor="start")
    PlaceClearCondition(pose, 4.0, 2.0, label="p").check(None, 0.0)  # type: ignore[arg-type]
    assert seen == [-90.0]


def test_a_spawn_on_a_route_pose_shifts_along_the_lane_it_is_placed_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route pose on a lane shifts as the Lanelet2 place the route gives it,
    and with no yaw of its own faces along that lane."""
    from autoware_carla_scenario.actions import SpawnAction
    from autoware_carla_scenario.actions import spawn as spawn_module
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.route import active as active_module
    from autoware_carla_scenario.trajectory import resolve as resolve_module
    from autoware_carla_scenario.trajectory.model import RouteCrossingPose

    pose = RouteCrossingPose(approach="same", turn="right", distance=-5.0)
    # Where the spawn shifts, and where the heading of a place without a
    # yaw is looked up (heading_without_yaw) alike.
    for module in (spawn_module, active_module):
        monkeypatch.setattr(
            module,
            "lane_place",
            lambda position: Lanelet2Pose(3, 10.0) if position == pose else None,
        )
    for module in (spawn_module, resolve_module):
        monkeypatch.setattr(
            module,
            "resolve_position",
            lambda position, reference: (
                (float(position.s), 0.0, 0.0, 90.0)
                if isinstance(position, Lanelet2Pose)
                else (10.0, 0.0, 0.0, None)
            ),
        )
    monkeypatch.setattr(
        spawn_module,
        "_along_lane",
        lambda lane, d, lanes=None: Lanelet2Pose(lane.lanelet_id, lane.s + d),
    )
    monkeypatch.setattr(
        spawn_module,
        "_taken",
        lambda world, actor_id, x, y, yaw, hl, hw, ahead=0.0, z=0.0, offset=None: 5
        if x < 14.0
        else -1,
    )
    monkeypatch.setattr(spawn_module, "_hold", lambda *args, **kwargs: None)
    action = SpawnAction("npc1", position=pose, shift_max=30.0)
    assert action._place(None, 1, 2.0, 1.0)[0] == 14.0  # type: ignore[arg-type,index]
    # Its own place, clear, faces along its lane: 90 deg here.
    monkeypatch.setattr(
        spawn_module,
        "_taken",
        lambda world, actor_id, x, y, yaw, hl, hw, ahead=0.0, z=0.0, offset=None: -1,
    )
    assert action._place(None, 1, 2.0, 1.0) == (10.0, 0.0, 0.0, 90.0)  # type: ignore[arg-type]


def test_the_place_clear_card_builds_its_condition() -> None:
    """The card's lanelet pose and footprint reach the condition."""
    from autoware_carla_scenario.authoring import _builders_generated as builders
    from autoware_carla_scenario.conditions import PlaceClearCondition

    compiled = SimpleNamespace(
        label="p",
        params={
            "lanelet_id": 12,
            "s": 3.0,
            "t": -1.5,
            "heading": 0.0,
            "length": 0.5,
            "width": 0.4,
            "margin": 0.3,
            "route_pose": None,
        },
    )
    built = builders.build_place_clear_condition(compiled, [], None)  # type: ignore[arg-type]
    assert isinstance(built, PlaceClearCondition)
    details = built.get_details()
    assert (details["lanelet_id"], details["s"], details["t"]) == (12, 3.0, -1.5)
    assert (details["length"], details["width"], details["margin"]) == (0.5, 0.4, 0.3)
    routed = SimpleNamespace(
        label="q",
        params={
            **compiled.params,
            "route_pose": [
                {"kind": "crossing", "junction": 0, "approach": "same", "turn": "right"}
            ],
        },
    )
    on_route = builders.build_place_clear_condition(routed, [], None)  # type: ignore[arg-type]
    assert on_route.get_details()["position"] == "RouteCrossingPose"


def test_a_walker_the_crowd_took_for_run_over_goes_on_as_a_new_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """CARLA's crowd kills a walker a vehicle merely came near (and removes
    it ten seconds on): a new walker of the same role takes its place and
    walks on."""
    import typesafe_carla.carla as tcarla

    from autoware_carla_scenario.entity import (
        PedestrianEntity,
        PedestrianEntityConfig,
        SpawnTransform,
    )
    from autoware_carla_scenario.entity import pedestrian_entity as pe

    spawned: list[Any] = []

    class _Blueprint:
        def __init__(self) -> None:
            self.attributes: dict[str, str] = {}

        def set_attribute(self, key: str, value: str) -> None:
            self.attributes[key] = value

        def has_attribute(self, key: str) -> bool:
            return True

    class _Walker:
        def __init__(self, walker_id: int) -> None:
            self.id = walker_id
            self.destroyed = False

        def get_world(self) -> Any:
            return world

        def get_transform(self) -> Any:
            return tcarla.Transform(tcarla.Location(3.0, 4.0, 1.0), tcarla.Rotation())

        def destroy(self) -> None:
            self.destroyed = True

        def apply_control(self, control: Any) -> None:
            pass

    def try_spawn_actor(blueprint: Any, transform: Any) -> Any:
        new = _Walker(80 + len(spawned))
        spawned.append((blueprint.attributes["role_name"], transform.location.x, new))
        return new

    world = SimpleNamespace(
        get_blueprint_library=lambda: SimpleNamespace(find=lambda name: _Blueprint()),
        try_spawn_actor=try_spawn_actor,
    )
    entity = PedestrianEntity(
        PedestrianEntityConfig(
            role_name="w9", spawn_location=SpawnTransform(tcarla.Transform())
        )
    )
    old = _Walker(70)
    entity._walker = old  # type: ignore[assignment]
    entity.walk_along(path_of(20.0), 1.2)
    killed = {70}
    monkeypatch.setattr(pe, "_killed_by_crowd", lambda walker: int(walker.id) in killed)
    monkeypatch.setattr(pe, "_walk_by_ai", lambda *args: True)
    with caplog.at_level(logging.WARNING):
        entity.walk_on()
    assert old.destroyed
    assert [(role, x) for role, x, _ in spawned] == [("w9", 3.0)]
    assert entity.actor is spawned[0][2]
    assert entity.walking
    assert any("goes on in its place" in r.getMessage() for r in caplog.records)


def test_a_driver_run_that_has_not_begun_is_tried_again_each_tick() -> None:
    """One that could not begin on its trigger's tick (its spot taken) is
    executed again on the next; once begun, only while it paces or walks."""
    from autoware_carla_scenario.actions.routing import RoutingAction, RoutingMode

    action = RoutingAction.__new__(RoutingAction)
    action._mode = RoutingMode.DRIVER
    action._stepping = False
    action._begun = False
    assert action._reissues_by_default()
    action._begun = True
    assert not action._reissues_by_default()
    action._stepping = True
    assert action._reissues_by_default()


def test_a_spot_claimed_this_frame_is_taken_before_the_snapshot_shows_it() -> None:
    """Two entities due at one spot on one tick: the second waits."""
    from autoware_carla_scenario.utils import clearance

    world = _SnapshotWorld({})
    world.id = 812  # type: ignore[misc]
    assert clearance.overlaps(world, 2, 10.0, 0.0, 0.0, 2.0, 1.0) is None
    clearance.claim_spot(world, 1, 10.5, 0.0, 0.0, 2.0, 1.0)
    assert clearance.overlaps(world, 2, 10.0, 0.0, 0.0, 2.0, 1.0) == 1
    assert clearance.overlaps(world, 1, 10.0, 0.0, 0.0, 2.0, 1.0) is None  # its own
    clearance._CACHE.claims_frame = -5  # a later frame: shown by the snapshot
    assert clearance.overlaps(world, 2, 10.0, 0.0, 0.0, 2.0, 1.0) is None


def test_a_spawn_at_speed_needs_room_to_stop_ahead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A car entering at 5.7 m/s 0.3 m behind a slower one ran into it: the
    place checked is stretched forward by its stopping distance and 2 m."""
    from autoware_carla_scenario.actions import spawn as spawn_module

    looked: list[tuple[float, float, float]] = []

    def overlaps(
        world: Any,
        actor_id: int,
        x: float,
        y: float,
        yaw: float,
        hl: float,
        hw: float,
        *,
        z: Optional[float] = None,
    ) -> Any:
        looked.append((round(x, 3), round(hl, 3), round(hw, 3)))
        return None

    from autoware_carla_scenario.utils import clearance

    monkeypatch.setattr(clearance, "overlaps", overlaps)
    assert spawn_module._taken(None, 1, 10.0, 0.0, 0.0, 2.3, 1.0, 6.0, z=0.0) == -1  # type: ignore[arg-type]
    assert looked == [(13.0, 5.3, 1.0)]


def test_a_shift_runs_along_the_lanes_given_and_no_further(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Along its route's lanelets, not the straightest way on: vehicle_165,
    shifted 10 m on a 4 m route, and vehicle_12, shifted down another branch,
    left their routes."""
    from autoware_carla_scenario import coordinate
    from autoware_carla_scenario.actions import spawn as spawn_module
    from autoware_carla_scenario.coordinate import Lanelet2Pose

    monkeypatch.setattr(coordinate, "lanelet_length", lambda lanelet: 10.0)
    on = spawn_module._along_lane(Lanelet2Pose(7, 6.0), 12.0, [5, 7, 9])
    assert on is not None and (on.lanelet_id, on.s) == (9, 8.0)
    assert spawn_module._along_lane(Lanelet2Pose(7, 6.0), 15.0, [5, 7, 9]) is None
    assert spawn_module._along_lane(Lanelet2Pose(8, 6.0), 1.0, [5, 7, 9]) is None


def test_a_bicycle_spawn_checks_the_place_of_its_recorded_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ridden by a walker mesh (0.43 x 0.16 m), a bicycle needs 1.8 x 0.7 m:
    its footprint, not its actor's outline, is what the place is checked for."""
    from autoware_carla_scenario.actions import SpawnAction
    from autoware_carla_scenario.actions import spawn as spawn_module
    from autoware_carla_scenario.coordinate import Lanelet2Pose
    from autoware_carla_scenario.entity.registry import (
        register_entity,
        unregister_entity,
    )

    sizes: list[tuple[float, float]] = []

    def place(
        self: Any,
        world: Any,
        actor_id: int,
        hl: float,
        hw: float,
        box: Any = None,
        offset: Any = None,
    ) -> Any:
        sizes.append((hl, hw))
        return (0.0, 0.0, 0.0, 0.0)

    monkeypatch.setattr(spawn_module.SpawnAction, "_place", place)
    monkeypatch.setattr(spawn_module, "_put", lambda *args: args[4])
    actor = SimpleNamespace(
        id=41,
        type_id="walker.pedestrian.0015",
        bounding_box=SimpleNamespace(extent=SimpleNamespace(x=0.215, y=0.08, z=0.9)),
    )
    register_entity("npc41", SimpleNamespace(actor=actor))
    try:
        SpawnAction("npc41", position=Lanelet2Pose(1, 0.0), length=1.8, width=0.7).tick(
            None, 0.0
        )  # type: ignore[arg-type]
        SpawnAction("npc41", position=Lanelet2Pose(1, 0.0)).tick(None, 0.0)  # type: ignore[arg-type]
    finally:
        unregister_entity("npc41")
    assert sizes == [(0.9, 0.35), (0.215, 0.08)]


def test_a_walker_waits_at_the_kerb_for_the_light_and_a_threat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before it steps onto a road stretch: while the light nearest it is
    green or yellow for the vehicles (CARLA's walker rule), and while a
    vehicle is a threat by WalkStraight's test; at most 60 s."""
    from autoware_carla_scenario.actions import _road_threat
    from autoware_carla_scenario.entity import _walker_ai

    import typesafe_carla.carla as carla

    # typesafe_carla's get_state() gives a plain int, not an enum member.
    green = int(carla.TrafficLightState.Green)
    red = int(carla.TrafficLightState.Red)

    class _Light:
        id = 3

        def __init__(self) -> None:
            self.state = green

        def get_state(self) -> int:
            return self.state

    asked: list[tuple[Any, ...]] = []
    threat = {"on": True}

    def road_threat(
        world: Any, location: Any, wx: float, wy: float, d: Any, t: Any, near: Any
    ) -> Any:
        asked.append((wx, wy, d, t))
        return "vehicle 9 4.0 m away along the road" if threat["on"] else None

    monkeypatch.setattr(_road_threat, "road_threat", road_threat)
    light = _Light()
    walker = SimpleNamespace(id=7, get_world=lambda: SimpleNamespace(id=917))
    driven = _walker_ai._Driven(None, [], 1.0)
    driven.stretches = [(1.0, 9.0)]
    driven.kerb_light, driven.kerb_light_read = light, True
    driven.turn_back = (6.0, 3.0, 1.0)
    path = path_of(20.0)
    here = SimpleNamespace(x=0.5, y=0.0, z=0.0)
    assert _walker_ai._kerb_wait(walker, driven, path, 0.5, here)  # green
    assert asked == []
    light.state = red
    assert _walker_ai._kerb_wait(walker, driven, path, 0.5, here)  # the threat
    assert asked == [(0.0, 0.0, 6.0, 3.0)]  # as standing at the kerb
    threat["on"] = False
    assert not _walker_ai._kerb_wait(walker, driven, path, 0.5, here)
    # No thresholds: the light only.
    driven.turn_back = None
    threat["on"] = True
    assert not _walker_ai._kerb_wait(walker, driven, path, 0.5, here)
    # Bounded: past 60 s it steps whatever stands there.
    driven.kerb_waited = _walker_ai.KERB_WAIT_MAX_S
    light.state = green
    assert not _walker_ai._kerb_wait(walker, driven, path, 0.5, here)


def test_a_stepped_walker_turns_back_within_reach_of_the_kerb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Off the kerb, a threat within turn_back_within_m turns it back to half
    a metre behind the kerb, where it checks again; further out it goes on."""
    from autoware_carla_scenario.actions import _road_threat
    from autoware_carla_scenario.entity import _walker_ai

    threat = {"on": False}
    monkeypatch.setattr(
        _road_threat,
        "road_threat",
        lambda *args: "vehicle 9 2.0 s away along the road" if threat["on"] else None,
    )
    monkeypatch.setattr(_walker_ai, "_kerb_wait", lambda *args: threat["on"])
    controls: list[Any] = []
    walker = SimpleNamespace(
        id=8,
        get_world=lambda: SimpleNamespace(id=918),
        get_velocity=lambda: SimpleNamespace(x=1.0, y=0.0, z=0.0),
        apply_control=controls.append,
    )
    driven = _walker_ai._Driven(None, [], 1.0)
    driven.turn_back = (6.0, 3.0, 1.0)
    driven.stepping = True
    driven.kerb_here = 4.0  # stepped off the kerb 4 m along its walk
    path = path_of(20.0)
    at = SimpleNamespace(x=4.6, y=0.0, z=0.0)
    assert not _walker_ai._turns_back(walker, driven, path, 4.6, at, 1.4)  # clear
    threat["on"] = True
    assert _walker_ai._turns_back(walker, driven, path, 4.6, at, 1.4)
    assert driven.turning_back and driven.back_to is not None
    assert driven.back_to.x == pytest.approx(3.5)
    assert controls[-1].direction.x < 0.0  # walking back
    back = SimpleNamespace(x=3.6, y=0.0, z=0.0)
    assert _walker_ai._turns_back(walker, driven, path, 3.6, back, 1.4)
    assert driven.waiting_back and not driven.turning_back
    assert _walker_ai._turns_back(
        walker, driven, path, 3.6, back, 1.4
    )  # still a threat
    threat["on"] = False
    assert not _walker_ai._turns_back(walker, driven, path, 3.6, back, 1.4)  # off again
    # Still watched from the kerb it stepped off, not from behind it: turned
    # back again, it goes to the same place, not a metre further each time
    # (#2003).
    assert driven.kerb_here == 4.0
    # Further out than within_m: it carries on whatever comes.
    threat["on"] = True
    far = SimpleNamespace(x=5.1, y=0.0, z=0.0)
    assert not _walker_ai._turns_back(walker, driven, path, 5.1, far, 1.4)
    assert driven.kerb_here < 0.0


def test_a_stepped_walker_waits_for_a_vehicle_standing_in_its_way_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.entity import _walker_ai

    standing = _SnapshotWorld(
        {
            70: ("walker.pedestrian.0001", 0.0, 0.0, 0.0),
            2: ("vehicle.mini", 3.4, 0.0, 0.0),
        }
    )
    standing.id = 915  # type: ignore[misc]
    walker = SimpleNamespace(
        id=70,
        get_world=lambda: standing,
        bounding_box=SimpleNamespace(extent=SimpleNamespace(x=0.2, y=0.3, z=0.9)),
    )
    here = SimpleNamespace(x=0.0, y=0.0, z=0.0)
    assert _walker_ai.give_way(walker, path_of(20.0), 0.0, here)
    _walker_ai.release(70)
    coming = _SnapshotWorld(
        {
            70: ("walker.pedestrian.0001", 0.0, 0.0, 0.0),
            2: ("vehicle.mini", 3.4, 0.0, 6.0),
        }
    )
    coming.id = 916  # type: ignore[misc]
    walker.get_world = lambda: coming  # type: ignore[assignment]
    assert not _walker_ai.give_way(walker, path_of(20.0), 0.0, here)
    _walker_ai.release(70)


def test_a_vehicle_brought_in_before_the_clock_starts_keeps_its_speed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The init phase holds every vehicle still: one a spawn card brings in
    then starts the run at the speed it entered at, a walker as it walks."""
    from types import SimpleNamespace

    from autoware_carla_scenario.actions import _trajectory_run
    from autoware_carla_scenario.actions import spawn as spawn_module
    from autoware_carla_scenario.entity import vehicle_entity

    monkeypatch.setattr(
        _trajectory_run, "_is_walker", lambda actor: actor.type_id.startswith("walker.")
    )
    car = SimpleNamespace(id=41, type_id="vehicle.a.b")
    walker = SimpleNamespace(id=42, type_id="walker.pedestrian.0001")
    vehicle_entity._clear_entry_speeds()
    try:
        vehicle_entity._set_warmup_done(False)
        spawn_module._keep_entry_speed(car, 10.1)
        spawn_module._keep_entry_speed(walker, 1.3)
        spawn_module._keep_entry_speed(
            SimpleNamespace(id=43, type_id="vehicle.c.d"), 0.0
        )
        assert vehicle_entity.entry_speeds() == {41: 10.1}
        # On the clock it moves at once: nothing to hold for it.
        vehicle_entity._set_warmup_done(True)
        spawn_module._keep_entry_speed(
            SimpleNamespace(id=44, type_id="vehicle.c.d"), 8.0
        )
        assert vehicle_entity.entry_speeds() == {41: 10.1}
    finally:
        vehicle_entity._set_warmup_done(False)
        vehicle_entity._clear_entry_speeds()
    assert vehicle_entity.entry_speeds() == {}


@pytest.mark.parametrize(("stop_at_goal", "told"), [(True, 0.0), (False, 36.0)])
def test_a_driven_vehicle_at_its_route_end_stops_if_asked(
    vehicle: _Vehicle, stop_at_goal: bool, told: float
) -> None:
    """At its route's end, a driver-mode vehicle given stop_at_goal is told no
    speed -- it stops and stays (a road user replayed from a recording waits
    where it was last seen going); without, its driver drives on at its own."""
    from types import SimpleNamespace

    from autoware_carla_scenario.actions._route_pacing import RoutePacer
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    action = RoutingAction(
        "npc1", Lanelet2Pose(3, 7.0), speed=10.0, stop_at_goal=stop_at_goal
    )
    action._path = ResolvedTrajectory([0.0, 20.0], [0.0, 0.0], [0.0, 0.0], [None, None])
    action._pacer = RoutePacer("npc1", "driver", [], 1.0, 0.0)
    vehicle.finish_at = lambda world, points: True  # type: ignore[attr-defined]
    at_end = SimpleNamespace(
        is_alive=True,
        get_transform=lambda: SimpleNamespace(location=SimpleNamespace(x=20.0, y=0.0)),
        get_speed_limit=lambda: 50.0,
    )
    action._pace_vehicle(_WORLD, vehicle, at_end)  # type: ignore[arg-type]
    assert vehicle.speeds[-1] == pytest.approx(told)


def _paced_to(action: RoutingAction, length: float) -> None:
    """Put *action* mid-run on a paced route of *length* m, as a timed
    ``driver`` run is once its vehicle was given the route."""
    from autoware_carla_scenario.actions._route_pacing import RoutePacer
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    action._path = ResolvedTrajectory(
        [0.0, length], [0.0, 0.0], [0.0, 0.0], [None, None]
    )
    action._pacer = RoutePacer("npc1", "driver", [], 1.0, 0.0)
    action._stepping = True
    action._route_held = True


def _standing_at(x: float):  # noqa: ANN202
    from types import SimpleNamespace

    return SimpleNamespace(
        is_alive=True,
        get_transform=lambda: SimpleNamespace(location=SimpleNamespace(x=x, y=0.0)),
        get_speed_limit=lambda: 50.0,
        get_world=lambda: _WORLD,
    )


class TestTheRouteIsEnded:
    """A watched ``driver`` route is ended on its vehicle (``end_route``),
    once, however its run ends, so that its backend gives back the lane
    changes the route turned off (#1100)."""

    def test_on_arrival(self, vehicle: _Vehicle) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0)
        _paced_to(action, 20.0)
        action._pace_vehicle(_WORLD, vehicle, _standing_at(10.0))  # type: ignore[arg-type]
        assert vehicle.ended == 0  # on its way
        action._pace_vehicle(_WORLD, vehicle, _standing_at(20.0))  # type: ignore[arg-type]
        assert action._finished
        assert vehicle.ended == 1
        action.close()
        assert vehicle.ended == 1  # once

    def test_when_overridden(self, vehicle: _Vehicle) -> None:
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0)
        _paced_to(action, 20.0)
        action._pace_vehicle(_WORLD, vehicle, _standing_at(10.0))  # type: ignore[arg-type]
        action._stop_overridden(_WORLD, "other")
        assert vehicle.ended == 1
        action._stopped(_WORLD)
        assert vehicle.ended == 1

    def test_when_closed_mid_route(self, vehicle: _Vehicle) -> None:
        vehicle.actor = _standing_at(10.0)  # type: ignore[assignment]
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0)
        _paced_to(action, 20.0)
        action.close()
        assert vehicle.ended == 1

    def test_not_an_untimed_route_handed_over(self, vehicle: _Vehicle) -> None:
        """Handed over untimed, the route is its driver's to the end: its run
        ends at once, and the route with it would be left mid-way."""
        action = RoutingAction("npc1", Lanelet2Pose(3, 7.0))
        action.tick(_WORLD, 0.0)
        action.tick(_WORLD, 0.05)
        assert vehicle.routes
        action.close()
        assert vehicle.ended == 0


def test_a_vehicle_stopping_at_its_goal_is_driven_there_exactly(
    vehicle: _Vehicle,
) -> None:
    """Near its goal (within _FINISH_M), a stop_at_goal vehicle hands the rest
    of its route as written -- its last point the exact goal, off the lane's
    middle as it may be -- to its backend to drive and stop on (finish_at)."""
    from types import SimpleNamespace

    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.actions._route_pacing import RoutePacer
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    asked: list = []

    def finish_at(world: object, points: list) -> bool:
        asked.append(points)
        return True

    vehicle.finish_at = finish_at  # type: ignore[attr-defined]
    action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0, stop_at_goal=True)
    action._path = ResolvedTrajectory([0.0, 40.0], [0.0, 0.0], [0.0, 0.0], [None, None])
    # As written: it ends 1 m off the lane's middle.
    action._resolved = ResolvedTrajectory(
        [0.0, 30.0, 40.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [None, None, None]
    )
    action._pacer = RoutePacer("npc1", "driver", [], 1.0, 0.0)

    def at(x: float):
        return SimpleNamespace(
            is_alive=True,
            get_transform=lambda: SimpleNamespace(location=SimpleNamespace(x=x, y=0.0)),
            get_speed_limit=lambda: 50.0,
        )

    action._pace_vehicle(_WORLD, vehicle, at(10.0))  # type: ignore[arg-type]
    assert asked == []  # 30 m short: still its driver's
    action._pace_vehicle(_WORLD, vehicle, at(40.0 - routing_module._FINISH_M + 1.0))  # type: ignore[arg-type]
    (points,) = asked
    assert (points[-1].x, points[-1].y) == pytest.approx((40.0, 1.0), abs=0.05)
    action._pace_vehicle(_WORLD, vehicle, at(38.0))  # type: ignore[arg-type]
    assert len(asked) == 1  # asked once


def test_a_walker_waits_for_a_vehicle_standing_in_its_way() -> None:
    """A car stopped 1 m ahead of a cyclist, in its line, is in its way; one in
    the next lane, or behind it, is not."""
    from types import SimpleNamespace

    from autoware_carla_scenario.actions._trajectory_run import _vehicle_before_walker

    def walker_on(world):
        return SimpleNamespace(
            id=99,
            get_transform=lambda: SimpleNamespace(
                location=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                rotation=SimpleNamespace(yaw=0.0),
            ),
            get_velocity=lambda: SimpleNamespace(x=2.0, y=0.0, z=0.0),
            bounding_box=SimpleNamespace(extent=SimpleNamespace(x=0.9, y=0.3, z=0.9)),
            get_world=lambda: world,
        )

    ahead = _SnapshotWorld({1: ("vehicle.mini", 3.5, 0.2, 0.0)})
    ahead.id = 9813  # type: ignore[misc]
    assert _vehicle_before_walker(walker_on(ahead))  # type: ignore[arg-type]
    beside = _SnapshotWorld({1: ("vehicle.mini", 3.5, 3.0, 0.0)})
    beside.id = 9814  # type: ignore[misc]
    assert not _vehicle_before_walker(walker_on(beside))  # type: ignore[arg-type]
    behind = _SnapshotWorld({1: ("vehicle.mini", -4.0, 0.0, 0.0)})
    behind.id = 9815  # type: ignore[misc]
    assert not _vehicle_before_walker(walker_on(behind))  # type: ignore[arg-type]


def test_a_vehicle_stopping_at_its_goal_is_driven_from_before_its_last_lane_change() -> (
    None
):
    """A route crossing to the lane beside 30 m before its end is driven from
    5 m before the crossing; one with no crossing, from _FINISH_M."""
    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    straight = ResolvedTrajectory(
        [0.0, 20.0, 40.0, 60.0], [0.0] * 4, [0.0] * 4, [None] * 4
    )
    assert routing_module._finish_from(straight) == routing_module._FINISH_M
    across = ResolvedTrajectory(
        [0.0, 20.0, 30.0, 60.0], [0.0, 0.0, 3.5, 3.5], [0.0] * 4, [None] * 4
    )
    crossing_at = across.vertex_distance(1)
    assert routing_module._finish_from(across) == pytest.approx(
        across.length - crossing_at + 5.0
    )


def test_a_goal_route_is_driven_only_from_a_lane_change_near_its_goal() -> None:
    """A route to a goal, planned on the lanes, is driven from before its last
    lane change only when that is near the goal: one 180 m before it is its
    driver's to make, and the last _FINISH_M are driven as ever."""
    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    far = ResolvedTrajectory(
        [0.0, 20.0, 22.0, 200.0], [0.0, 0.0, 3.5, 3.5], [0.0] * 4, [None] * 4
    )
    within = routing_module._OFF_LANE_WITHIN_M
    assert routing_module._finish_from(far, None, within) == routing_module._FINISH_M
    near = ResolvedTrajectory(
        [0.0, 20.0, 30.0, 50.0], [0.0, 0.0, 3.5, 3.5], [0.0] * 4, [None] * 4
    )
    assert routing_module._finish_from(near, None, within) == pytest.approx(
        near.length - near.vertex_distance(1) + 5.0
    )
    # A route written out keeps its rule: from before the change, however far.
    assert routing_module._finish_from(far) > 150.0


def test_an_off_lane_waypoint_near_the_goal_is_not_masked_by_an_earlier_one() -> None:
    """A written waypoint 2 m off the lanes' middle 20 m before the goal is
    driven from 5 m before it, whether or not one 200 m before the goal (a
    recording starting at the kerb) is off the middle too; one only that far
    out is its driver's to keep to, and the last _FINISH_M are driven."""
    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    xs = [float(i) for i in range(0, 201, 2)]
    planned = ResolvedTrajectory(xs, [0.0] * len(xs), [0.0] * len(xs), [None] * len(xs))

    def written(ys: list[float]) -> ResolvedTrajectory:
        wx = [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 200.0]
        return ResolvedTrajectory(wx, ys, [0.0] * len(wx), [None] * len(wx))

    only_late = written([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0])
    early_and_late = written([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0])
    only_early = written([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    expected = 200.0 - 180.0 + routing_module._BEFORE_LANE_CHANGE_M
    assert routing_module._finish_from(planned, only_late) == pytest.approx(expected)
    assert routing_module._finish_from(planned, early_and_late) == pytest.approx(
        expected
    )
    assert routing_module._finish_from(planned, only_early) == routing_module._FINISH_M
    # Looking from 160 m on, the earlier waypoint is passed over.
    assert routing_module._leaves_lanes(planned, early_and_late) == pytest.approx(0.0)
    assert routing_module._leaves_lanes(
        planned, early_and_late, 160.0
    ) == pytest.approx(180.0)


def test_an_off_lane_waypoint_far_from_the_one_before_is_found_in_its_place() -> None:
    """Waypoints 50-70 m apart are each projected onto their own place on the
    lanes, not within 30 m of the one before's (#3325): the one 2 m off the
    middle 30 m before the goal is found at 170 m, and driven from 5 m
    before it."""
    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    xs = [float(x) for x in range(0, 201, 2)]
    lanes = ResolvedTrajectory(xs, [0.0] * len(xs), [0.0] * len(xs), [None] * len(xs))
    written = ResolvedTrajectory(
        [0.0, 50.0, 100.0, 170.0, 200.0],
        [0.0, 0.0, 0.0, 2.0, 0.0],
        [0.0] * 5,
        [None] * 5,
    )
    assert routing_module._leaves_lanes(
        lanes, written, lanes.length - routing_module._OFF_LANE_WITHIN_M
    ) == pytest.approx(170.0)
    assert routing_module._finish_from(lanes, written) == pytest.approx(
        200.0 - 170.0 + routing_module._BEFORE_LANE_CHANGE_M
    )


def test_a_vehicle_stopping_at_its_goal_is_driven_on_from_where_it_is() -> None:
    """Waypoints 50 m apart, joined along lanes with a point every 2 m: the
    points a vehicle 85 m along is driven the rest of the way along lie ahead
    of it, every _FINISH_STEP_M m, not behind it near the waypoints' first
    projections (#3325)."""
    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    xs = [float(x) for x in range(0, 101, 2)]
    lanes = ResolvedTrajectory(xs, [0.0] * len(xs), [0.0] * len(xs), [None] * len(xs))
    written = ResolvedTrajectory([0.0, 50.0, 100.0], [0.0] * 3, [0.0] * 3, [None] * 3)
    points = routing_module._finish_points(written, lanes, 85.0, 0.0)
    expected = [(float(x), 0.0) for x in range(87, 100, 2)]
    assert [(x, y) for x, y, _z in points] == pytest.approx(expected)


def test_a_long_route_s_last_long_spans_are_driven_on_from_where_it_is() -> None:
    """Waypoints every 2 m for 260 m, then 10 m apart to the goal at 300 m:
    the spans near the goal, long past 30 m along, are projected where they
    lie, not near the route's start, so a vehicle 285 m along is driven on
    ahead of it (#3325)."""
    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    xs = [float(x) for x in range(0, 301, 2)]
    lanes = ResolvedTrajectory(xs, [0.0] * len(xs), [0.0] * len(xs), [None] * len(xs))
    marks = [float(x) for x in range(0, 261, 2)] + [270.0, 280.0, 290.0, 300.0]
    n = len(marks)
    written = ResolvedTrajectory(marks, [0.0] * n, [0.0] * n, [None] * n)
    points = routing_module._finish_points(written, lanes, 285.0, 0.0)
    expected = [(float(x), 0.0) for x in range(287, 300, 2)]
    assert [(x, y) for x, y, _z in points] == pytest.approx(expected)


def test_a_spawn_at_speed_keeps_its_place_behind_one_driving_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entering at 6.2 m/s 11 m behind vehicle_117 doing 7.6 m/s the same way,
    vehicle_135 needs no room to stop short of it: it keeps its place, not one
    18 m on past it.  Behind one standing there it keeps its place too, and
    enters slower; only a place it would stand on is given up."""
    from types import SimpleNamespace

    from autoware_carla_scenario.actions import SpawnAction
    from autoware_carla_scenario.actions import spawn as spawn_module
    from autoware_carla_scenario.coordinate import Lanelet2Pose

    monkeypatch.setattr(
        spawn_module,
        "resolve_position",
        lambda position, reference: (float(position.s), 0.0, 0.0, 0.0),
    )
    monkeypatch.setattr(
        spawn_module,
        "_along_lane",
        lambda pose, d, lanes=None: Lanelet2Pose(pose.lanelet_id, pose.s + d),
    )
    ahead_x = 11.0
    # Taken while the room looked ahead reaches the one ahead (half lengths
    # 2.3 m each): the room needed is the question.
    monkeypatch.setattr(
        spawn_module,
        "_taken",
        lambda world, actor_id, x, y, yaw, hl, hw, ahead=0.0, z=0.0, offset=None: (
            5 if x <= ahead_x <= x + hl + ahead + 2.3 else -1
        ),
    )
    monkeypatch.setattr(spawn_module, "_hold", lambda *args, **kwargs: None)
    speed = {"x": 7.6}
    world = SimpleNamespace(
        get_actor=lambda actor_id: SimpleNamespace(
            get_velocity=lambda: SimpleNamespace(x=speed["x"], y=0.0)
        )
    )

    action = SpawnAction("npc1", position=Lanelet2Pose(3, 0.0), shift_max=30.0)

    def place() -> Any:
        action._ahead = 6.16 * 6.16 / 8.0 + 2.0
        action._speed = 6.16
        return action._place(world, 1, 2.3, 1.0)  # type: ignore[arg-type]

    assert place()[0] == 0.0 and action._speed == pytest.approx(6.16)
    speed["x"] = 0.0
    assert place()[0] == 0.0 and action._speed < 6.16
    ahead_x = 3.0  # on the place itself: moved on past it
    assert place()[0] > ahead_x


def test_a_vehicle_stopping_at_its_goal_keeps_to_its_lanes_round_a_corner(
    vehicle: _Vehicle,
) -> None:
    """Its waypoints joined straight cut the corner its lanes turn (vehicle_41
    onto the kerb): the points driven follow the lanes, moved over to the
    recording's end only bit by bit, and the last is that end."""
    from types import SimpleNamespace

    from autoware_carla_scenario.actions._route_pacing import RoutePacer
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    asked: list = []

    def finish_at(world: Any, points: Any) -> bool:
        asked.append(points)
        return True

    vehicle.finish_at = finish_at  # type: ignore[attr-defined]
    action = RoutingAction("npc1", Lanelet2Pose(3, 7.0), speed=10.0, stop_at_goal=True)
    # Lanes: 10 m east, then 10 m south (CARLA's y down).
    action._path = ResolvedTrajectory(
        [0.0, 10.0, 10.0], [0.0, 0.0, 10.0], [0.0] * 3, [None] * 3
    )
    # As written: straight across the corner, ending 0.5 m east of the lane.
    action._resolved = ResolvedTrajectory(
        [0.0, 10.5], [0.0, 10.0], [0.0, 0.0], [None, None]
    )
    action._pacer = RoutePacer("npc1", "driver", [], 1.0, 0.0)
    here = SimpleNamespace(x=0.0, y=0.0)
    action._finish_exactly(_WORLD, vehicle, here)  # type: ignore[arg-type]
    (points,) = asked
    assert (points[-1].x, points[-1].y) == pytest.approx((10.5, 10.0))
    # On the lanes (moved over at most the 0.5 m it ends off them), not
    # across the corner.
    lanes = action._path
    for point in points[:-1]:
        on = lanes.at_distance(lanes.project(point.x, point.y))
        assert math.hypot(point.x - on.x, point.y - on.y) <= 0.5 + 1e-6
    assert any(p.x > 9.5 and p.y < 2.0 for p in points)  # round the corner


def test_a_vehicle_stopping_at_its_goal_moves_over_where_its_waypoints_do() -> None:
    """Waypoints 2 m apart, moved over to the next lane early (vehicle_96
    passing vehicle_88), are driven as written, not along the lane's middle."""
    from autoware_carla_scenario.actions import routing as routing_module
    from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

    xs = [float(x) for x in range(0, 21, 2)]
    ys = [0.0, 1.0, 2.5, 3.5] + [3.5] * (len(xs) - 4)
    written = ResolvedTrajectory(xs, ys, [0.0] * len(xs), [None] * len(xs))
    lanes = ResolvedTrajectory([0.0, 20.0], [0.0, 0.0], [0.0, 0.0], [None, None])
    points = routing_module._finish_points(written, lanes, 0.0, 0.0)
    for x, y, _z in points:
        on = written.at_distance(written.project(x, y))
        assert math.hypot(x - on.x, y - on.y) < 1e-6
    assert any(y > 3.0 and x < 8.0 for x, y, _z in points)  # over early
