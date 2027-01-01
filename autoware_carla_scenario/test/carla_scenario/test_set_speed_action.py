"""The set-speed action: what reaches the entity, and when the run is over.

The entity is faked and registered, so these tests are about the action's own
decisions -- what it commands, how a rate is walked, and what ends the run --
rather than about the TrafficManager.

The rate tests are about two properties.  The commanded target is walked at
the rate on its own clock, from the vehicle's speed when the run began, so a
vehicle that lags its command or settles a little short of it -- as every
controller does -- still gets there at the rate (#3432).  And the command never
leads the vehicle's **actual** speed by more than a small band, so a vehicle
held up by traffic is not chased by a target it never reached; it simply takes
longer.
"""

from __future__ import annotations

import logging

import math
from collections.abc import Iterator
from typing import TYPE_CHECKING, Optional
from unittest.mock import MagicMock

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import SetSpeedAction
from autoware_carla_scenario.action_state import ActionState
from autoware_carla_scenario.actions.set_speed import (
    ARRIVAL_TOLERANCE_KMH,
    _gap_in_path_m,
)
from autoware_carla_scenario.conditions.base import BaseCondition, ScenarioResult
from autoware_carla_scenario.entity import (
    AutowareEgoEntity,
    CarlaDriverEntity,
)
from autoware_carla_scenario.entity.registry import (
    register_entity,
    unregister_entity,
)
from autoware_carla_scenario.entity.externally_driven import ExternallyDrivenEgo
from autoware_carla_scenario.entity.ros2_entity import Ros2EgoEntity
from autoware_carla_scenario.kinematics import Vector3
from autoware_carla_scenario.traffic.driven import BackendDriven

from ._fake_world import ActorsById

if TYPE_CHECKING:
    from autoware_carla_scenario import BaseScenario
    from autoware_carla_scenario.authoring.models import ScenarioDocument

_KMH_PER_MS = 3.6


class _RecordingVehicle:
    """An entity that records every speed it is told to hold.

    Its actor is what both the action and the arrival condition read, so the
    speed set here is the one the closed loop sees.
    """

    def __init__(self, speed_kmh: float = 0.0, *, role_name: str = "npc1") -> None:
        self.commanded: list[float] = []
        self.speed_kmh = speed_kmh
        self.actor = MagicMock()
        self.actor.attributes = {"role_name": role_name}
        self.actor.get_velocity.side_effect = lambda: carla.Vector3D(
            self.speed_kmh / _KMH_PER_MS, 0.0, 0.0
        )

    def set_desired_speed(self, world: object, speed_kmh: float) -> None:
        self.commanded.append(speed_kmh)


class _FakeWorld(ActorsById):
    """A world that knows how long a tick took and which actors are in it."""

    def __init__(
        self, *vehicles: _RecordingVehicle, delta_seconds: float = 0.1
    ) -> None:
        self._vehicles = vehicles
        self._delta_seconds = delta_seconds

    def get_snapshot(self) -> MagicMock:
        snapshot = MagicMock()
        snapshot.timestamp.delta_seconds = self._delta_seconds
        return snapshot

    def get_actors(self) -> list[MagicMock]:
        return [vehicle.actor for vehicle in self._vehicles]


@pytest.fixture
def vehicle() -> Iterator["_RecordingVehicle"]:
    """A vehicle registered as ``npc1`` for the duration of one test."""
    entity = _RecordingVehicle()
    register_entity("npc1", entity)
    yield entity
    unregister_entity("npc1")


def _drive(
    action: SetSpeedAction,
    world: object,
    ticks: int,
    *,
    follows: "_RecordingVehicle | None" = None,
    step_seconds: float = 0.1,
) -> None:
    """Tick *action* *ticks* times.

    When *follows* is given the vehicle is moved to whatever it was last
    commanded, which is the best case a rate limit can be asked to handle: a
    vehicle that tracks its target exactly.
    """
    elapsed = 0.0
    for _ in range(ticks):
        action.tick(world, elapsed)
        if follows is not None and follows.commanded:
            follows.speed_kmh = follows.commanded[-1]
        elapsed += step_seconds


class TestImmediateChange:
    def test_the_target_is_commanded_once(self, vehicle: _RecordingVehicle) -> None:
        action = SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0)

        _drive(action, _FakeWorld(vehicle), ticks=10)

        assert vehicle.commanded == [10.0]

    def test_nothing_is_re_sent(self) -> None:
        """`set_desired_speed` holds what it was given; repeating says it again."""
        action = SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0)

        assert action.reissues_while_running is False

    def test_it_is_complete_immediately(self, vehicle: _RecordingVehicle) -> None:
        """Nothing is left to wait for: handing over a target is not a manoeuvre."""
        action = SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0)
        world = _FakeWorld(vehicle)

        action.tick(world, 0.0)
        assert action.state is ActionState.START_TRANSITION
        action.tick(world, 0.1)
        assert action.state is ActionState.COMPLETE


class TestRateLimitedChange:
    def test_the_command_is_re_sent_every_tick(self) -> None:
        """A target that is walked has to be moved to move at all."""
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=50.0, rate_kmh_s=36.0
        )

        assert action.reissues_while_running is True

    def test_each_step_is_the_rate_times_the_tick(
        self, vehicle: _RecordingVehicle
    ) -> None:
        # 36 km/h/s over a 0.1 s tick is 3.6 km/h per tick.
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=50.0, rate_kmh_s=36.0
        )

        _drive(action, _FakeWorld(vehicle), ticks=4, follows=vehicle)

        assert [round(value, 6) for value in vehicle.commanded] == [
            3.6,
            7.2,
            10.8,
            14.4,
        ]

    def test_the_command_never_runs_ahead_of_the_vehicle(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """A vehicle that cannot keep up is not chased by an open-loop target.

        The vehicle here never moves -- held up by traffic, a speed limit, or
        a TrafficManager that will not oblige -- so the command walks no
        further than a step and the lead band (5 km/h at a standstill) ahead of
        it rather than off to the target on its own.
        """
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=50.0, rate_kmh_s=36.0
        )

        _drive(action, _FakeWorld(vehicle), ticks=5)

        assert [round(value, 6) for value in vehicle.commanded] == [
            3.6,
            7.2,
            8.6,
            8.6,
            8.6,
        ]

    def test_a_rate_slows_a_deceleration_too(self) -> None:
        # 10 m/s == 36 km/h, braking to a stop at 36 km/h/s over 0.1 s ticks.
        entity = _RecordingVehicle(speed_kmh=36.0)
        register_entity("npc1", entity)
        try:
            action = SetSpeedAction(
                entity_name="npc1", target_speed_kmh=0.0, rate_kmh_s=36.0
            )
            _drive(action, _FakeWorld(entity), ticks=3, follows=entity)
        finally:
            unregister_entity("npc1")

        assert [round(value, 6) for value in entity.commanded] == [32.4, 28.8, 25.2]

    def test_a_deceleration_stops_on_the_target(self) -> None:
        # 2 km/h over the target, short of one 3.6 km/h step (36 km/h/s over
        # the 0.1 s tick): the target, not the 8.4 a full step would give.
        entity = _RecordingVehicle(speed_kmh=12.0)
        register_entity("npc1", entity)
        try:
            SetSpeedAction(
                entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=36.0
            ).tick(_FakeWorld(entity), 0.0)
        finally:
            unregister_entity("npc1")

        assert entity.commanded == [10.0]

    def test_the_walk_ends_exactly_on_the_target(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """No overshoot, whatever the tick alignment."""
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=36.0
        )

        _drive(action, _FakeWorld(vehicle), ticks=8, follows=vehicle)

        assert max(vehicle.commanded) <= 10.0
        assert vehicle.commanded[-1] == 10.0


class TestWhenARateLimitedRunIsOver:
    """`completeState` means the vehicle got there, not that commands stopped."""

    def test_it_stays_running_until_the_vehicle_arrives(
        self, vehicle: _RecordingVehicle
    ) -> None:
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=50.0, rate_kmh_s=3.6
        )
        world = _FakeWorld(vehicle)

        _drive(action, world, ticks=5, follows=vehicle)

        assert action.state is ActionState.RUNNING

    def test_arriving_ends_the_run(self, vehicle: _RecordingVehicle) -> None:
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=36.0
        )
        world = _FakeWorld(vehicle)

        _drive(action, world, ticks=10, follows=vehicle)

        assert vehicle.speed_kmh == 10.0
        assert action.state is ActionState.COMPLETE

    def test_close_enough_counts_as_arrived(self) -> None:
        """Whatever drives the vehicle sits near its target, not exactly on it."""
        entity = _RecordingVehicle(speed_kmh=10.0 - ARRIVAL_TOLERANCE_KMH / 2.0)
        register_entity("npc1", entity)
        try:
            action = SetSpeedAction(
                entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=36.0
            )
            # The vehicle is left where it is: nothing but the tolerance can
            # end this run.
            _drive(action, _FakeWorld(entity), ticks=4)
            state = action.state
        finally:
            unregister_entity("npc1")

        assert state is ActionState.COMPLETE

    def test_the_exact_target_is_the_last_value_commanded(self) -> None:
        """What the backend keeps must be what the scenario asked for.

        The backend holds the last target it was given forever, so a run that
        completes one step short leaves an intermediate value in force.  It
        bites whenever `rate_kmh_s * delta_seconds` is smaller than the arrival
        band -- here 3 km/h/s over a 0.05 s tick is 0.15 km/h against a 0.5
        km/h band -- and a brake to a stop is the case that shows it: the
        action would report `completeState` while the vehicle crawled on.
        """
        entity = _RecordingVehicle(speed_kmh=1.0)
        register_entity("npc1", entity)
        try:
            action = SetSpeedAction(
                entity_name="npc1", target_speed_kmh=0.0, rate_kmh_s=3.0
            )
            _drive(
                action,
                _FakeWorld(entity, delta_seconds=0.05),
                ticks=30,
                follows=entity,
                step_seconds=0.05,
            )
            state = action.state
        finally:
            unregister_entity("npc1")

        assert state is ActionState.COMPLETE
        assert entity.commanded[-1] == 0.0

    def test_a_given_until_replaces_the_arrival_condition(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """The default is a default, so a scenario can say `for two seconds`."""
        from autoware_carla_scenario.conditions.elapsed_time import ElapsedTimeCondition

        action = SetSpeedAction(
            entity_name="npc1",
            target_speed_kmh=50.0,
            rate_kmh_s=3.6,
            until=ElapsedTimeCondition(duration_seconds=0.25, label="past_two_ticks"),
        )

        # The vehicle never gets near 50 km/h, so only the given `until` can
        # end this run.
        _drive(action, _FakeWorld(vehicle), ticks=6, follows=vehicle)

        assert action.state is ActionState.COMPLETE


def _run_with_a_plant(
    start_kmh: float,
    target_kmh: float,
    rate_kmh_s: float,
    *,
    dt: float,
    gain: float = 3.0,
    settles_at: float = 1.0,
    ceiling_kmh: float = math.inf,
    released_at_s: float = math.inf,
    seconds: float = 30.0,
) -> tuple[Optional[float], list[float], list[float]]:
    """Run a rate-limited change against a vehicle that lags its command.

    The vehicle's speed follows a first-order lag, ``v += gain * (settles_at *
    command - v) * dt``: *settles_at* below 1 is a controller that settles that
    share short of its target, as the TrafficManager's does (about 1.5-2 %),
    and *ceiling_kmh* is traffic it cannot get past until *released_at_s*.
    Returns when the run
    completed (``None`` if it did not), and the vehicle's speed and the command
    at every tick.
    """
    action = SetSpeedAction(
        entity_name="npc1", target_speed_kmh=target_kmh, rate_kmh_s=rate_kmh_s
    )
    entity = _RecordingVehicle(speed_kmh=start_kmh)
    register_entity("npc1", entity)
    speeds: list[float] = []
    try:
        world = _FakeWorld(entity, delta_seconds=dt)
        for tick in range(round(seconds / dt)):
            action.tick(world, tick * dt)
            if action.state is ActionState.COMPLETE:
                return tick * dt, speeds, entity.commanded
            command = entity.commanded[-1] if entity.commanded else start_kmh
            entity.speed_kmh += gain * (settles_at * command - entity.speed_kmh) * dt
            if tick * dt < released_at_s:
                entity.speed_kmh = min(entity.speed_kmh, ceiling_kmh)
            speeds.append(entity.speed_kmh)
    finally:
        action.close()
        unregister_entity("npc1")
    return None, speeds, entity.commanded


class TestARateAgainstALaggingVehicle:
    """A vehicle lags its command and settles short of it (#3432).

    The walk used to be re-anchored on the measured speed every tick, so a
    controller settling a step short of its command stalled it -- the more so
    the shorter the tick -- and a fixed 0.5 km/h band was then never reached.
    30 -> 80 km/h at 10 km/h/s is a 5 s walk; the vehicle gets there that
    long after the run began plus its lag.
    """

    @pytest.mark.parametrize("dt", [0.1, 0.05])
    @pytest.mark.parametrize("settles_at", [1.0, 0.98])
    def test_it_arrives_at_the_rate_plus_the_lag(
        self, dt: float, settles_at: float
    ) -> None:
        done, _, commanded = _run_with_a_plant(
            30.0, 80.0, 10.0, dt=dt, settles_at=settles_at
        )

        assert done is not None
        # 5 s of walk, and the plant's time constant (1/3 s) to catch up.
        assert 5.0 <= done <= 6.0
        assert commanded[-1] == 80.0

    @pytest.mark.parametrize("settles_at", [1.0, 0.98])
    def test_the_tick_does_not_change_how_long_it_takes(
        self, settles_at: float
    ) -> None:
        coarse, _, _ = _run_with_a_plant(
            30.0, 80.0, 10.0, dt=0.1, settles_at=settles_at
        )
        fine, _, _ = _run_with_a_plant(30.0, 80.0, 10.0, dt=0.05, settles_at=settles_at)

        assert coarse is not None and fine is not None
        assert abs(coarse - fine) <= 0.2

    def test_a_slow_rate_is_not_stalled_by_a_short_tick(self) -> None:
        """5 km/h/s over 0.05 s is a 0.25 km/h step, less than 2 % of 30 km/h:
        a walk re-anchored on the measured speed never left 30 km/h."""
        done, speeds, _ = _run_with_a_plant(
            30.0, 80.0, 5.0, dt=0.05, settles_at=0.98, gain=5.0
        )

        assert speeds[round(5.0 / 0.05)] == pytest.approx(55.0, abs=2.0)
        assert done is not None
        assert 10.0 <= done <= 11.0

    def test_a_deceleration_keeps_the_rate_too(self) -> None:
        done, _, commanded = _run_with_a_plant(
            80.0, 30.0, 10.0, dt=0.05, settles_at=0.98
        )

        assert done is not None
        assert 5.0 <= done <= 6.0
        assert commanded[-1] == 30.0

    def test_a_vehicle_held_up_is_not_chased(self) -> None:
        """Traffic holds the vehicle at 40 km/h: the command waits a step (1
        km/h) and the lead band (5 km/h) ahead of it rather than walk on to
        80."""
        done, speeds, commanded = _run_with_a_plant(
            30.0, 80.0, 10.0, dt=0.1, ceiling_kmh=40.0, seconds=10.0
        )

        assert done is None
        assert speeds[-1] == 40.0
        assert max(commanded) == pytest.approx(46.0)

    def test_a_vehicle_released_surges_briefly_then_walks_at_the_rate(
        self,
    ) -> None:
        """Held at 40 km/h for 5 s, the command waits at 46 km/h; released,
        the vehicle closes that band faster than the rate, never past where
        the walk could have got from there, and the walk carries on at the
        rate to 80 km/h."""
        dt = 0.1
        done, speeds, commanded = _run_with_a_plant(
            30.0, 80.0, 10.0, dt=dt, ceiling_kmh=40.0, released_at_s=5.0
        )
        release = round(5.0 / dt)
        held = commanded[release]
        after = speeds[release:]
        rises = [b - a for a, b in zip(after, after[1:])]

        assert held == pytest.approx(46.0)
        # A surge: faster than the rate's 1 km/h a tick at first...
        assert max(rises) > 10.0 * dt
        # ...but bounded by the walk from the held command.
        for tick, speed in enumerate(after):
            assert speed <= held + 10.0 * dt * (tick + 1) + 1e-6
        # The command itself never steps faster than the rate, and walks at
        # it once the vehicle has caught up.
        steps = [b - a for a, b in zip(commanded[release:], commanded[release + 1 :])]
        assert max(steps) <= 10.0 * dt + 1e-6
        assert steps[10:25] == pytest.approx([10.0 * dt] * 15)
        assert done is not None
        assert done <= 5.0 + (80.0 - 46.0) / 10.0 + 1.0

    def test_a_change_of_tick_mid_run_keeps_the_rate(self) -> None:
        """The walk advances by each tick's own length: 1 s of 0.1 s ticks and
        1 s of 0.05 s ticks walk 30 -> 40 -> 50 km/h at 10 km/h/s, though
        the vehicle lags and settles 2 % short."""
        entity = _RecordingVehicle(speed_kmh=30.0)
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=80.0, rate_kmh_s=10.0
        )
        register_entity("npc1", entity)
        world = _FakeWorld(entity, delta_seconds=0.1)
        elapsed = 0.0
        try:
            for dt, ticks, walked_to in ((0.1, 10, 40.0), (0.05, 20, 50.0)):
                world._delta_seconds = dt
                for _ in range(ticks):
                    action.tick(world, elapsed)
                    command = entity.commanded[-1]
                    entity.speed_kmh += 3.0 * (0.98 * command - entity.speed_kmh) * dt
                    elapsed += dt
                assert entity.commanded[-1] == pytest.approx(walked_to)
        finally:
            action.close()
            unregister_entity("npc1")

    def test_settling_short_of_a_fast_target_counts_as_arrived(self) -> None:
        """2 % short of 80 km/h is 1.6 km/h: inside the band, which is 3 % of
        the target where that is wider than 0.5 km/h."""
        entity = _RecordingVehicle(speed_kmh=80.0 * 0.98)
        register_entity("npc1", entity)
        try:
            action = SetSpeedAction(
                entity_name="npc1", target_speed_kmh=80.0, rate_kmh_s=10.0
            )
            _drive(action, _FakeWorld(entity), ticks=3)
            state = action.state
        finally:
            unregister_entity("npc1")

        assert state is ActionState.COMPLETE
        assert entity.commanded
        assert set(entity.commanded) == {80.0}


class TestMissingEntity:
    def test_an_immediate_change_completes_rather_than_hanging(self) -> None:
        """A missing NPC must not look like a manoeuvre still under way."""
        action = SetSpeedAction(entity_name="nobody", target_speed_kmh=10.0)
        world = MagicMock()

        action.tick(world, 0.0)
        action.tick(world, 0.1)
        assert action.state is ActionState.COMPLETE

    def test_a_missing_entity_is_reported_rather_than_crashing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        action = SetSpeedAction(entity_name="nobody", target_speed_kmh=10.0)

        with caplog.at_level("WARNING"):
            action.tick(MagicMock(), 0.0)

        assert "not found" in caplog.text


def _destroyed(vehicle: _RecordingVehicle) -> None:
    """Destroy *vehicle*'s actor as CARLA does: the handle stays, and says it
    is no longer alive, and reading it fails."""
    vehicle.actor.is_alive = False
    vehicle.actor.get_velocity.side_effect = RuntimeError(
        "trying to operate on a destroyed actor"
    )


class TestDestroyedActor:
    """The vehicle's actor was destroyed during the run (a traffic backend
    removed it): there is no vehicle to command, rather than a crash on
    reading it."""

    @pytest.mark.parametrize("continuous", [False, True])
    def test_a_rate_limited_relative_change_is_not_read_from_it(
        self, vehicle: _RecordingVehicle, continuous: bool
    ) -> None:
        action = SetSpeedAction(
            entity_name="npc1",
            relative_to="ego",
            delta_kmh=10.0,
            rate_kmh_s=9.0,
            continuous=continuous,
        )
        world = _FakeWorld(vehicle, _reference(30.0))
        action.tick(world, 0.0)
        sent = len(vehicle.commanded)
        _destroyed(vehicle)

        for tick in range(1, 4):
            action.tick(world, tick * 0.1)

        assert len(vehicle.commanded) == sent

    def test_an_absolute_rate_limited_change_ends(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """Its arrival can never come: it ends as one with no vehicle does."""
        action = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=50.0, rate_kmh_s=9.0
        )
        world = _FakeWorld(vehicle)
        _destroyed(vehicle)

        for tick in range(3):
            action.tick(world, tick * 0.1)

        assert vehicle.commanded == []
        assert action.state is ActionState.COMPLETE


class TestSelfDrivenEgos:
    """An ego the TrafficManager does not drive must refuse, not pretend."""

    @pytest.mark.parametrize(
        "entity_class",
        [AutowareEgoEntity, CarlaDriverEntity, Ros2EgoEntity],
        ids=lambda entity_class: entity_class.__name__,
    )
    def test_the_class_overrides_set_desired_speed(
        self, entity_class: "type[ExternallyDrivenEgo]"
    ) -> None:
        """Inherited from BackendDriven, it would send the command to the TrafficManager.

        The runner puts these egos in `skip_actor_ids`, so the command would
        reach an actor the TrafficManager does not control -- while the action
        reported progress and completion, which is worse than refusing.

        Asserted on where the method resolves rather than by calling it,
        because inheriting BackendDriven's is exactly the defect: a call would
        succeed either way and only the TrafficManager would know.
        """
        assert entity_class.set_desired_speed is not BackendDriven.set_desired_speed, (
            f"{entity_class.__name__} inherits set_desired_speed from "
            f"BackendDriven, so a speed command would go to the TrafficManager"
        )

    def test_a_driver_ego_is_told_the_speed_as_its_velocity_limit(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A policy is not steered to a speed; it is told the limit to drive
        to (``CarlaRendererData.velocity_limit_mps``), which 0 makes a stop."""
        entity = CarlaDriverEntity(client=MagicMock())
        assert entity._velocity_limit_mps is None
        with caplog.at_level("WARNING"):
            entity.set_desired_speed(MagicMock(), 36.0)
        assert entity._velocity_limit_mps == pytest.approx(10.0)
        assert "not driven by the TrafficManager" not in caplog.text
        entity.set_desired_speed(MagicMock(), 0.0)
        assert entity._velocity_limit_mps == 0.0


class TestInitPhase:
    def _document(self, params: dict[str, object]) -> "ScenarioDocument":
        from autoware_carla_scenario.authoring.models import (
            ActionNode,
            Entity,
            ScenarioDocument,
        )

        return ScenarioDocument(
            id="s",
            entities=[Entity(id="ego", kind="ego")],
            actions=[
                ActionNode(
                    id="a1",
                    type="set_speed",
                    actor="ego",
                    phase="init",
                    params=params,
                )
            ],
        )

    @staticmethod
    def _phase_errors(document: "ScenarioDocument") -> list[str]:
        from autoware_carla_scenario.authoring.validator import validate_document

        return [
            issue.message
            for issue in validate_document(document).errors
            if issue.path.endswith(".phase")
        ]

    def test_a_rate_in_init_is_valid(self) -> None:
        """`register_init` puts a rate-limited change on the tick loop, from
        the first tick, so the walk advances: init no longer refuses it."""
        document = self._document({"target_speed_kmh": 10.0, "rate_kmh_s": 5.0})

        assert self._phase_errors(document) == []

    def test_an_immediate_change_in_init_is_fine(self) -> None:
        """Setting a speed once, before anything moves, is what init is for."""
        document = self._document({"target_speed_kmh": 10.0, "rate_kmh_s": None})

        assert self._phase_errors(document) == []

    def test_a_blank_rate_in_init_is_fine(self) -> None:
        """The editor writes an empty field as `""`, not as `None`."""
        document = self._document({"target_speed_kmh": 10.0, "rate_kmh_s": ""})

        assert self._phase_errors(document) == []

    def test_a_rate_registered_for_init_runs_on_the_tick_loop(self) -> None:
        """What makes the rule above safe: the walk is ticked, not dropped."""
        action = SetSpeedAction("npc1", 10.0, rate_kmh_s=5.0)
        immediate = SetSpeedAction("npc1", 10.0)

        assert action.needs_tick_loop
        assert not immediate.needs_tick_loop

    def test_a_reissued_change_registered_for_init_is_reissued(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """`reissue=True` with no rate (#1972): the init phase would send it
        once and leave it running for good, so it goes on the tick loop, where
        it is sent again on the tick of its run and then completes."""
        action = SetSpeedAction("npc1", 10.0, reissue=True)
        assert action.needs_tick_loop

        world = _FakeWorld(vehicle)
        states = []
        for tick in range(4):
            action.tick(world, tick * 0.1)
            states.append(action.state)

        assert vehicle.commanded == [10.0, 10.0]
        assert states == [
            ActionState.START_TRANSITION,
            ActionState.END_TRANSITION,
            ActionState.COMPLETE,
            ActionState.COMPLETE,
        ]


class TestConstruction:
    def test_a_negative_target_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be finite and not negative"):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=-1.0)

    def test_a_zero_rate_is_refused_rather_than_never_arriving(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=0.0)

    def test_a_negative_rate_is_refused(self) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=-1.0)

    @pytest.mark.parametrize("target", [math.nan, math.inf])
    def test_a_non_finite_target_is_refused(self, target: float) -> None:
        """NaN fails every comparison, so a rate-limited walk to it would never
        arrive and would send `set_desired_speed(nan)` every tick."""
        with pytest.raises(
            ValueError, match="target_speed_kmh must be finite and not negative"
        ):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=target)
        with pytest.raises(
            ValueError, match="target_speed_kmh must be finite and not negative"
        ):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=target, rate_kmh_s=1.0)

    @pytest.mark.parametrize("rate", [math.nan, math.inf])
    def test_a_non_finite_rate_is_refused(self, rate: float) -> None:
        """An unbounded rate is `None`; NaN and inf are not rates."""
        with pytest.raises(ValueError, match="rate_kmh_s must be positive and finite"):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=rate)

    def test_a_boolean_target_or_rate_is_refused(self) -> None:
        """True was read as 1 km/h (#2191)."""
        with pytest.raises(
            ValueError,
            match=r"^target_speed_kmh must be finite and not negative, not True$",
        ):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=True)
        with pytest.raises(
            ValueError, match=r"^rate_kmh_s must be positive and finite, not True$"
        ):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=True)

    def test_the_messages_show_the_value(self) -> None:
        """As every sibling action's do (#2191)."""
        with pytest.raises(ValueError, match=r", not -1\.0$"):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=-1.0)
        with pytest.raises(ValueError, match=r", not nan$"):
            SetSpeedAction(
                entity_name="npc1", target_speed_kmh=10.0, rate_kmh_s=math.nan
            )

    def test_a_target_of_zero_without_a_rate_is_accepted(self) -> None:
        SetSpeedAction(entity_name="npc1", target_speed_kmh=0.0)
        SetSpeedAction(entity_name="npc1", target_speed_kmh=0.0, rate_kmh_s=5.0)

    def test_a_rate_that_is_told_not_to_reissue_is_refused(self) -> None:
        """The seam carries a target and not a rate, so the walk must re-send.

        Accepting it would send one step and then wait forever for an arrival
        that nothing was still driving towards -- and no backend could take
        over, because `set_desired_speed` is handed that intermediate value rather
        the rate or the final target.
        """
        with pytest.raises(ValueError, match="must reissue"):
            SetSpeedAction(
                entity_name="npc1",
                target_speed_kmh=50.0,
                rate_kmh_s=10.0,
                reissue=False,
            )

    def test_an_immediate_change_may_still_be_told_to_reissue(self) -> None:
        """The injection point survives: only the impossible corner is closed.

        A backend that keeps nothing needs the same target sent again, and that
        is exactly what `reissue` is for.
        """
        action = SetSpeedAction(entity_name="npc1", target_speed_kmh=50.0, reissue=True)

        assert action.reissues_while_running is True


def _reference(speed_kmh: float) -> _RecordingVehicle:
    """An entity named ``ego`` in the scene (above the road), at *speed_kmh*."""
    reference = _RecordingVehicle(speed_kmh, role_name="ego")
    reference.actor.get_location.return_value = carla.Location(0.0, 0.0, 0.5)
    return reference


class TestRelativeTarget:
    """A target relative to another entity's speed (OpenSCENARIO's
    ``RelativeTargetSpeed``): its speed times ``factor`` plus ``delta_kmh``."""

    def test_delta_and_factor_make_the_target(self, vehicle: _RecordingVehicle) -> None:
        ego = _reference(40.0)
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=10.0, factor=0.5
        )

        _drive(action, _FakeWorld(vehicle, ego), ticks=3)

        # The actor's velocity is float32, as CARLA's is.
        assert vehicle.commanded == pytest.approx([30.0])

    def test_without_delta_or_factor_it_matches_the_reference(
        self, vehicle: _RecordingVehicle
    ) -> None:
        action = SetSpeedAction(entity_name="npc1", relative_to="ego")

        _drive(action, _FakeWorld(vehicle, _reference(25.0)), ticks=1)

        assert vehicle.commanded == pytest.approx([25.0])

    def test_a_target_below_zero_is_zero(self, vehicle: _RecordingVehicle) -> None:
        action = SetSpeedAction(entity_name="npc1", relative_to="ego", delta_kmh=-50.0)

        _drive(action, _FakeWorld(vehicle, _reference(20.0)), ticks=1)

        assert vehicle.commanded == [0.0]

    def test_the_target_is_read_once_when_not_continuous(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """The reference speeds up after the start; the walk keeps the target
        it read, and completes there."""
        ego = _reference(36.0)
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=0.0, rate_kmh_s=360.0
        )
        world = _FakeWorld(vehicle, ego)
        action.tick(world, 0.0)
        ego.speed_kmh = 80.0
        _drive(action, world, ticks=5, follows=vehicle)

        assert max(vehicle.commanded) == 36.0
        assert action.state is ActionState.COMPLETE

    def test_a_continuous_target_follows_the_reference(
        self, vehicle: _RecordingVehicle
    ) -> None:
        ego = _reference(30.0)
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=5.0, continuous=True
        )
        world = _FakeWorld(vehicle, ego)

        action.tick(world, 0.0)
        action.tick(world, 0.1)
        ego.speed_kmh = 50.0
        action.tick(world, 0.2)
        ego.speed_kmh = 10.0
        action.tick(world, 0.3)

        assert vehicle.commanded[0] == pytest.approx(35.0)
        assert vehicle.commanded[-2:] == pytest.approx([55.0, 15.0])
        assert action.reissues_while_running is True
        assert action.state is not ActionState.COMPLETE

    def test_nothing_is_commanded_while_the_reference_is_absent(
        self, vehicle: _RecordingVehicle
    ) -> None:
        action = SetSpeedAction(entity_name="npc1", relative_to="ego", delta_kmh=5.0)

        _drive(action, _FakeWorld(vehicle), ticks=2)

        assert vehicle.commanded == []

    def test_a_reset_forgets_the_target_read(self, vehicle: _RecordingVehicle) -> None:
        """The same action on a second run reads the reference anew."""
        ego = _reference(20.0)
        action = SetSpeedAction(entity_name="npc1", relative_to="ego")
        world = _FakeWorld(vehicle, ego)
        action.tick(world, 0.0)
        # As the runner ends one run and begins the next.
        action.close()
        action.reset()
        ego.speed_kmh = 60.0
        action.tick(world, 0.0)

        assert vehicle.commanded == pytest.approx([20.0, 60.0])


class TestRelativeConstruction:
    def test_a_target_is_needed(self) -> None:
        with pytest.raises(ValueError, match="needs a target"):
            SetSpeedAction(entity_name="npc1")

    def test_an_absolute_and_a_relative_target_are_exclusive(self) -> None:
        with pytest.raises(ValueError, match="give one"):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, relative_to="ego")

    @pytest.mark.parametrize(
        "kwargs",
        [{"delta_kmh": 5.0}, {"factor": 1.1}, {"continuous": True}],
    )
    def test_relative_settings_need_a_reference(self, kwargs: dict) -> None:
        with pytest.raises(ValueError, match="give relative_to too"):
            SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, **kwargs)

    def test_continuous_false_without_a_reference_is_the_default(self) -> None:
        """What an editor's unchecked box sends."""
        SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, continuous=False)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"delta_kmh": math.nan}, "delta_kmh must be finite"),
            ({"delta_kmh": True}, "delta_kmh must be finite"),
            ({"factor": -1.0}, "factor must be finite and not negative"),
            ({"factor": math.inf}, "factor must be finite and not negative"),
        ],
    )
    def test_bad_relative_settings_are_refused(
        self, kwargs: dict, message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            SetSpeedAction(entity_name="npc1", relative_to="ego", **kwargs)

    def test_continuous_without_reissue_is_refused(self) -> None:
        with pytest.raises(ValueError, match="reissue=False would send it once"):
            SetSpeedAction(
                entity_name="npc1", relative_to="ego", continuous=True, reissue=False
            )


class _TimedWorld(_FakeWorld):
    """A world whose snapshot also says the simulated time."""

    def __init__(self, *vehicles: _RecordingVehicle) -> None:
        super().__init__(*vehicles)
        self.seconds = 0.0

    def get_snapshot(self) -> MagicMock:
        snapshot = super().get_snapshot()
        snapshot.timestamp.elapsed_seconds = self.seconds
        return snapshot


class TestRelativeTargetOfAWalker:
    def test_a_walkers_speed_is_measured_from_where_it_moved(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """CARLA reports a walker on its controller standing: the reference's
        speed is measured from its moves, not read."""
        walker = _reference(0.0)
        walker.actor.type_id = "walker.pedestrian.0001"
        position = {"x": 0.0}
        walker.actor.get_location.side_effect = lambda: carla.Location(
            position["x"], 0.0, 0.5
        )
        world = _TimedWorld(vehicle, walker)
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=1.0, continuous=True
        )

        action.tick(world, 0.0)  # nothing measured yet: nothing commanded
        assert vehicle.commanded == []
        position["x"], world.seconds = 1.5, 1.0  # 1.5 m/s
        action.tick(world, 1.0)
        action.tick(world, 1.0)

        assert vehicle.commanded[-1] == pytest.approx(1.5 * 3.6 + 1.0)


class TestARepeatingRelativeAction:
    def test_each_firing_reads_the_reference_anew(
        self, vehicle: _RecordingVehicle
    ) -> None:
        ego = _reference(20.0)
        action = SetSpeedAction(entity_name="npc1", relative_to="ego", once=False)
        world = _FakeWorld(vehicle, ego)

        _drive(action, world, ticks=3)
        ego.speed_kmh = 60.0
        _drive(action, world, ticks=3)

        assert vehicle.commanded[0] == pytest.approx(20.0)
        assert vehicle.commanded[-1] == pytest.approx(60.0)


class _OpenAtTimes(BaseCondition):
    """A trigger that holds before *until* seconds and from *again*."""

    def __init__(self, until: float, again: float) -> None:
        super().__init__(label="open_at_times")
        self._until = until
        self._again = again

    def check(self, world: object, elapsed: float) -> Optional[ScenarioResult]:
        if self._until <= elapsed < self._again:
            return None
        return ScenarioResult(passed=True, message="open", elapsed_seconds=elapsed)


class TestARepeatingRateLimitedAction:
    def test_each_run_walks_from_the_vehicle_speed_when_it_fires(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """A repeat starts its walk afresh: the vehicle, pushed to 30 km/h
        after the first run reached 10, is walked down from 30 rather than
        from where the first walk ended."""
        action = SetSpeedAction(
            entity_name="npc1",
            target_speed_kmh=10.0,
            rate_kmh_s=36.0,
            once=False,
            condition=_OpenAtTimes(0.05, 2.0),
        )
        world = _FakeWorld(vehicle)
        for tick in range(10):
            action.tick(world, tick * 0.1)
            vehicle.speed_kmh = vehicle.commanded[-1]
        assert vehicle.commanded[-1] == 10.0
        assert action.state is ActionState.STANDBY
        vehicle.speed_kmh = 30.0
        first = len(vehicle.commanded)

        action.tick(world, 2.0)

        # 36 km/h/s over the 0.1 s tick, from 30 km/h.
        assert vehicle.commanded[first:] == pytest.approx([26.4])


class TestARateLimitedRelativeTargetArrives:
    """The arrival band is 3 % of a relative target too, where that is wider
    than 0.5 km/h: 2.4 km/h at 80 km/h."""

    @pytest.mark.parametrize(("speed_kmh", "arrives"), [(78.4, True), (77.0, False)])
    def test_within_the_band_of_the_target_read(
        self, vehicle: _RecordingVehicle, speed_kmh: float, arrives: bool
    ) -> None:
        vehicle.speed_kmh = speed_kmh
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=0.0, rate_kmh_s=10.0
        )

        _drive(action, _FakeWorld(vehicle, _reference(80.0)), ticks=4)

        assert (action.state is ActionState.COMPLETE) is arrives


class TestARepeatingActionRelativeToAWalker:
    @pytest.mark.parametrize("rate_kmh_s", [None, 100.0])
    def test_a_new_run_measures_the_walker_afresh(
        self, vehicle: _RecordingVehicle, rate_kmh_s: Optional[float]
    ) -> None:
        """A walker's speed is its move since it was last read: a run that
        fires again long after the last one measures it anew rather than take
        its average over the gap (#2831).  The walker stands until 19 s, then
        walks 1.5 m/s."""
        walker = _reference(0.0)
        walker.actor.type_id = "walker.pedestrian.0001"
        position = {"x": 0.0}
        walker.actor.get_location.side_effect = lambda: carla.Location(
            position["x"], 0.0, 0.5
        )
        world = _TimedWorld(vehicle, walker)
        action = SetSpeedAction(
            entity_name="npc1",
            relative_to="ego",
            delta_kmh=1.0,
            rate_kmh_s=rate_kmh_s,
            once=False,
            condition=_OpenAtTimes(2.5, 20.0),
        )

        before = 0
        for tick in range(25):
            if tick == 20:
                before = len(vehicle.commanded)
            world.seconds = float(tick)
            position["x"] = 1.5 * max(0.0, tick - 19.0)
            action.tick(world, float(tick))
            if vehicle.commanded:
                vehicle.speed_kmh = vehicle.commanded[-1]  # keeps up exactly

        later = vehicle.commanded[before:]
        # Only the walker's speed now, never 1.5 m over the 17 s since the
        # first run last read it (0.3 km/h).
        assert later
        assert later == pytest.approx([1.5 * _KMH_PER_MS + 1.0] * len(later))


class TestAnImmediateRelativeChangeWaitsForItsTarget:
    """Without a rate or *continuous*, the run is held open until the
    reference has a speed and the target has been commanded once (#2658)."""

    @staticmethod
    def _walker(position: dict[str, float]) -> _RecordingVehicle:
        walker = _reference(0.0)
        walker.actor.type_id = "walker.pedestrian.0001"
        walker.actor.get_location.side_effect = lambda: carla.Location(
            position["x"], 0.0, 0.5
        )
        return walker

    def test_a_walker_reference_is_commanded_once_measured(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """A walker's first read gives no speed: the action keeps trying
        rather than complete having commanded nothing."""
        position = {"x": 0.0}
        world = _TimedWorld(vehicle, self._walker(position))
        action = SetSpeedAction(entity_name="npc1", relative_to="ego", delta_kmh=1.0)

        states = []
        for tick in range(5):
            world.seconds = float(tick)
            position["x"] = 1.5 * tick  # 1.5 m/s
            action.tick(world, float(tick))
            states.append(action.state)

        assert vehicle.commanded == pytest.approx([1.5 * 3.6 + 1.0])
        assert states == [
            ActionState.START_TRANSITION,
            ActionState.END_TRANSITION,
            ActionState.COMPLETE,
            ActionState.COMPLETE,
            ActionState.COMPLETE,
        ]

    def test_a_reference_spawned_later_is_waited_for(
        self, vehicle: _RecordingVehicle
    ) -> None:
        world = _FakeWorld(vehicle)
        action = SetSpeedAction(entity_name="npc1", relative_to="ego", delta_kmh=5.0)

        _drive(action, world, ticks=3)
        assert vehicle.commanded == []
        assert action.state is ActionState.RUNNING

        world._vehicles = (vehicle, _reference(20.0))
        _drive(action, world, ticks=3)

        assert vehicle.commanded == pytest.approx([25.0])
        assert action.state is ActionState.COMPLETE

    def test_a_reference_with_a_speed_completes_as_an_absolute_change(
        self, vehicle: _RecordingVehicle
    ) -> None:
        world = _FakeWorld(vehicle, _reference(20.0))
        action = SetSpeedAction(entity_name="npc1", relative_to="ego")

        action.tick(world, 0.0)
        assert action.state is ActionState.START_TRANSITION
        action.tick(world, 0.1)
        assert action.state is ActionState.COMPLETE
        _drive(action, world, ticks=3)

        assert vehicle.commanded == pytest.approx([20.0])

    def test_registered_for_init_it_stays_in_that_phase(self) -> None:
        """Its one try is the initialization phase's, as on master: the
        waiting is the tick loop's."""
        assert not SetSpeedAction("npc1", relative_to="ego").needs_tick_loop
        assert SetSpeedAction("npc1", relative_to="ego", reissue=True).needs_tick_loop

    def test_a_repeating_one_waits_again_on_each_run(
        self, vehicle: _RecordingVehicle
    ) -> None:
        world = _FakeWorld(vehicle, _reference(20.0))
        action = SetSpeedAction(entity_name="npc1", relative_to="ego", once=False)
        _drive(action, world, ticks=2)
        assert vehicle.commanded == pytest.approx([20.0, 20.0])

        world._vehicles = (vehicle,)
        _drive(action, world, ticks=3)
        assert action.state is ActionState.RUNNING
        world._vehicles = (vehicle, _reference(40.0))
        _drive(action, world, ticks=1)

        assert vehicle.commanded[-1] == pytest.approx(40.0)

    def test_reissue_false_keeps_it_to_the_trigger_tick(
        self, vehicle: _RecordingVehicle
    ) -> None:
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=5.0, reissue=False
        )

        _drive(action, _FakeWorld(vehicle), ticks=2)

        assert vehicle.commanded == []
        assert action.state is ActionState.COMPLETE
        assert not action.needs_tick_loop

    def test_reissue_true_does_not_wait_either(
        self, vehicle: _RecordingVehicle
    ) -> None:
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=5.0, reissue=True
        )

        _drive(action, _FakeWorld(vehicle), ticks=3)

        assert vehicle.commanded == []
        assert action.state is ActionState.COMPLETE


class TestAnImmediateRelativeChangeHoldsControlAsAnAbsoluteOneDoes:
    """Commanded on the tick it fired, it holds the vehicle's speed for that
    tick alone: an action firing on the next one is not in conflict."""

    @pytest.fixture(autouse=True)
    def _slots(self) -> Iterator[None]:
        from autoware_carla_scenario.actions.base import reset_control_slots

        reset_control_slots()
        yield
        reset_control_slots()

    @staticmethod
    def _next_tick_action() -> SetSpeedAction:
        from autoware_carla_scenario.conditions.elapsed_time import (
            ElapsedTimeCondition,
        )

        return SetSpeedAction(
            "npc1", 30.0, condition=ElapsedTimeCondition(0.05, label="t")
        )

    @pytest.mark.parametrize(
        "kwargs",
        [{"target_speed_kmh": 20.0}, {"relative_to": "ego"}],
        ids=["absolute", "relative"],
    )
    def test_the_next_tick_is_free(
        self, vehicle: _RecordingVehicle, kwargs: dict
    ) -> None:
        world = _FakeWorld(vehicle, _reference(20.0))
        first = SetSpeedAction("npc1", **kwargs)
        second = self._next_tick_action()
        first.tick(world, 0.0)
        second.tick(world, 0.0)

        second.tick(world, 0.1)  # before `first` steps on: no conflict
        first.tick(world, 0.1)

        assert vehicle.commanded == pytest.approx([20.0, 30.0])
        assert first.state is ActionState.COMPLETE

    def test_one_still_waiting_holds_control(self, vehicle: _RecordingVehicle) -> None:
        from autoware_carla_scenario.control_domain import ControlConflictError

        world = _FakeWorld(vehicle)
        first = SetSpeedAction("npc1", relative_to="ego")
        second = self._next_tick_action()
        first.tick(world, 0.0)
        second.tick(world, 0.0)

        with pytest.raises(ControlConflictError):
            second.tick(world, 0.1)

    @pytest.mark.parametrize(
        "kwargs",
        [{"target_speed_kmh": 20.0}, {"relative_to": "ego"}],
        ids=["absolute", "relative"],
    )
    def test_one_of_no_vehicle_ends_and_frees_its_speed(self, kwargs: dict) -> None:
        """A vehicle despawned before the card fires: nothing to command, so
        the run ends rather than wait for ever holding its speed, and a later
        speed card on it is not in conflict."""
        from autoware_carla_scenario.conditions.elapsed_time import (
            ElapsedTimeCondition,
        )

        world = _FakeWorld(_reference(20.0))
        first = SetSpeedAction("gone", **kwargs)
        second = SetSpeedAction(
            "gone", 30.0, condition=ElapsedTimeCondition(0.15, label="t")
        )
        states = []
        for tick in range(3):
            first.tick(world, tick * 0.1)
            second.tick(world, tick * 0.1)  # no ControlConflictError
            states.append(first.state)

        assert states == [
            ActionState.START_TRANSITION,
            ActionState.COMPLETE,
            ActionState.COMPLETE,
        ]
        assert second.state is ActionState.START_TRANSITION

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"target_speed_kmh": 20.0, "rate_kmh_s": 5.0},
            {"relative_to": "ego", "rate_kmh_s": 5.0},
            {"target_speed_kmh": 20.0, "rate_kmh_s": 5.0, "reissue": True},
        ],
        ids=["absolute", "relative", "reissue"],
    )
    def test_a_rate_limited_one_of_no_vehicle_ends_and_frees_its_speed(
        self, kwargs: dict
    ) -> None:
        """A rate-limited change of a vehicle that is not there does not wait
        for an arrival it never makes, holding its speed (#3469): it holds it
        for the trigger's tick alone, and its run ends."""
        from autoware_carla_scenario.conditions.elapsed_time import (
            ElapsedTimeCondition,
        )

        world = _FakeWorld(_reference(20.0))
        first = SetSpeedAction("gone", **kwargs)
        second = SetSpeedAction(
            "gone", 30.0, condition=ElapsedTimeCondition(0.05, label="t")
        )
        states = []
        for tick in range(4):
            first.tick(world, tick * 0.1)
            second.tick(world, tick * 0.1)  # no ControlConflictError
            states.append(first.state)

        assert states == [
            ActionState.START_TRANSITION,
            ActionState.END_TRANSITION,
            ActionState.COMPLETE,
            ActionState.COMPLETE,
        ]
        assert second.state is not ActionState.STANDBY

    def test_a_rate_limited_one_walks_a_vehicle_back_before_its_end(
        self,
    ) -> None:
        """A vehicle there again on the tick after the trigger's, the run
        not ended yet: it is walked to the target after all rather than left
        at the first step, and its speed is held again."""
        from autoware_carla_scenario.control_domain import ControlConflictError

        action = SetSpeedAction("npc1", 20.0, rate_kmh_s=5.0)
        action.tick(_FakeWorld(), 0.0)  # fired, no vehicle
        vehicle = _RecordingVehicle()
        register_entity("npc1", vehicle)
        try:
            world = _FakeWorld(vehicle)
            for tick in range(1, 5):
                action.tick(world, tick * 0.1)
            assert action.state is ActionState.RUNNING
            assert vehicle.commanded == pytest.approx([0.5, 1.0, 1.5, 2.0])
            with pytest.raises(ControlConflictError):
                self._next_tick_action().tick(world, 0.5)
        finally:
            unregister_entity("npc1")

    def test_a_rate_limited_one_leaves_its_speed_taken_meanwhile(self) -> None:
        """Back too late: another action took the vehicle's speed on the tick
        after the trigger's, before the run was ticked, so the run leaves it
        alone and ends."""
        action = SetSpeedAction("npc1", 20.0, rate_kmh_s=5.0)
        action.tick(_FakeWorld(), 0.0)  # fired, no vehicle
        vehicle = _RecordingVehicle()
        register_entity("npc1", vehicle)
        try:
            world = _FakeWorld(vehicle)
            other = self._next_tick_action()
            other.tick(world, 0.1)  # no ControlConflictError
            action.tick(world, 0.1)
            action.tick(world, 0.2)
            assert action.state is ActionState.COMPLETE
            assert vehicle.commanded == pytest.approx([30.0])
        finally:
            unregister_entity("npc1")

    def test_a_rate_limited_one_waits_for_its_arrival_again_once_reset(
        self,
    ) -> None:
        """The arrival dropped for a run with no vehicle is put back for the
        next run: with the vehicle there, it runs until the vehicle arrives,
        holding its speed meanwhile."""
        from autoware_carla_scenario.control_domain import ControlConflictError

        action = SetSpeedAction("npc1", 20.0, rate_kmh_s=5.0)
        action.tick(_FakeWorld(), 0.0)
        action.tick(_FakeWorld(), 0.1)
        action.tick(_FakeWorld(), 0.2)
        assert action.state is ActionState.COMPLETE

        action.reset()
        vehicle = _RecordingVehicle()
        register_entity("npc1", vehicle)
        try:
            world = _FakeWorld(vehicle)
            other = self._next_tick_action()
            for tick in range(5):
                action.tick(world, tick * 0.1)
            assert action.state is ActionState.RUNNING
            assert vehicle.commanded  # walking towards the target
            with pytest.raises(ControlConflictError):
                other.tick(world, 0.5)
        finally:
            unregister_entity("npc1")

    def test_reissue_true_holds_it_for_the_run(
        self, vehicle: _RecordingVehicle
    ) -> None:
        from autoware_carla_scenario.control_domain import ControlConflictError

        world = _FakeWorld(vehicle, _reference(20.0))
        first = SetSpeedAction("npc1", relative_to="ego", reissue=True)
        second = self._next_tick_action()
        first.tick(world, 0.0)
        second.tick(world, 0.0)

        with pytest.raises(ControlConflictError):
            second.tick(world, 0.1)


class TestAnImmediateRelativeChangeRegisteredForInit:
    """One try in the initialization phase, settled there, as an absolute
    immediate change is."""

    @pytest.fixture(autouse=True)
    def _slots(self) -> Iterator[None]:
        from autoware_carla_scenario.actions.base import reset_control_slots

        reset_control_slots()
        yield
        reset_control_slots()

    @staticmethod
    def _scenario() -> "BaseScenario":
        from autoware_carla_scenario import BaseScenario, EgoConfig, SpawnTransform

        class _Scenario(BaseScenario):
            def setup(self) -> None:
                pass

            def is_done(self) -> bool:
                return False

        return _Scenario(
            EgoConfig(spawn_location=SpawnTransform(carla.Transform(carla.Location())))
        )

    def test_it_does_not_conflict_with_a_pre_tick_speed(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """Settled at init, it holds nothing on the first tick."""
        scenario = self._scenario()
        relative = SetSpeedAction("npc1", relative_to="ego", label="init")
        absolute = SetSpeedAction("npc1", 30.0, label="tick")
        scenario.register_init(relative)
        scenario.register_pre_tick(absolute)
        world = _FakeWorld(vehicle, _reference(20.0))

        scenario.run_init(world)  # type: ignore[arg-type]
        for action in scenario._pre_tick_actions:
            action.tick(world, 0.0)

        assert vehicle.commanded == pytest.approx([20.0, 30.0])
        assert relative.state is ActionState.COMPLETE

    def test_a_reference_with_no_speed_at_init_is_settled_not_left_running(
        self, vehicle: _RecordingVehicle
    ) -> None:
        scenario = self._scenario()
        relative = SetSpeedAction("npc1", relative_to="ego")
        scenario.register_init(relative)

        scenario.run_init(_FakeWorld(vehicle))  # type: ignore[arg-type]

        assert vehicle.commanded == []
        assert relative.state is ActionState.COMPLETE
        # Released: a speed action on the vehicle on the first tick is free.
        SetSpeedAction("npc1", 30.0).tick(_FakeWorld(vehicle), 0.0)
        assert vehicle.commanded == [30.0]


class _InLane(_RecordingVehicle):
    """A vehicle heading along +x at *x* (*y* across), with a box, whose
    driver follows a slower vehicle in its path on its own terms within
    :meth:`following_reach_m` at most -- as the TrafficManager does, whose
    look-ahead is laid on its waypoints and so reaches somewhere short of
    what its backend answers; here 2.5 m short, :meth:`takes_over_m`."""

    reach_min_m = 2.5 + 5.0

    def __init__(
        self, x: float, speed_kmh: float, *, role_name: str, y: float = 0.0
    ) -> None:
        super().__init__(speed_kmh, role_name=role_name)
        self.x = x
        self.y = y
        self.actor.get_location.side_effect = lambda: carla.Location(
            self.x, self.y, 0.5
        )
        self.actor.get_transform.return_value.get_forward_vector.return_value = (
            carla.Vector3D(1.0, 0.0, 0.0)
        )
        self.actor.bounding_box = carla.BoundingBox(
            carla.Location(0.0, 0.0, 0.0), carla.Vector3D(2.0, 0.9, 0.8)
        )

    def following_reach_m(self, speed_mps: float) -> Optional[float]:
        return self.takes_over_m(speed_mps) + 2.5

    def takes_over_m(self, speed_mps: float) -> float:
        return self.reach_min_m - 2.5 + (0.36 * speed_mps) ** 2


def _come_up_behind(
    *,
    gap_m: float,
    follower_kmh: float,
    lead_kmh: float,
    delta_kmh: float,
    rate_kmh_s: float = 9.0,
    lead_braking_mps2: float = 0.0,
    lead_y: float = 0.0,
    seconds: float = 30.0,
) -> tuple[list[float], list[float]]:
    """Run a continuous rate-limited ``delta_kmh`` over the lead against a
    follower *gap_m* behind it (box to box), whose driver brakes at
    8 m/s² for the lead once it is within its reach still faster.

    Returns the follower's deceleration (m/s², positive braking) and the gap
    (m) at every tick."""
    dt = 0.05
    follower = _InLane(0.0, follower_kmh, role_name="npc1")
    lead = _InLane(4.0 + gap_m, lead_kmh, role_name="ego", y=lead_y)
    register_entity("npc1", follower)
    action = SetSpeedAction(
        entity_name="npc1",
        relative_to="ego",
        delta_kmh=delta_kmh,
        continuous=True,
        rate_kmh_s=rate_kmh_s,
    )
    world = _TimedWorld(follower, lead)
    world._delta_seconds = dt
    braking: list[float] = []
    gaps: list[float] = []
    try:
        for tick in range(round(seconds / dt)):
            world.seconds = tick * dt
            action.tick(world, tick * dt)
            v = follower.speed_kmh / _KMH_PER_MS
            v_lead = lead.speed_kmh / _KMH_PER_MS
            gap = lead.x - follower.x - 4.0
            command = follower.commanded[-1] / _KMH_PER_MS
            if gap < follower.takes_over_m(v) and v > v_lead and lead_y == 0.0:
                # Its own following: the lead's speed, braking hard for it.
                new_v = max(v_lead, v - 8.0 * dt)
            else:
                new_v = v + 3.0 * (command - v) * dt
            braking.append((v - new_v) / dt)
            follower.speed_kmh = new_v * _KMH_PER_MS
            follower.x += new_v * dt
            v_lead = max(0.0, v_lead - lead_braking_mps2 * dt)
            lead.speed_kmh = v_lead * _KMH_PER_MS
            lead.x += v_lead * dt
            gaps.append(lead.x - follower.x - 4.0)
    finally:
        action.close()
        unregister_entity("npc1")
    return braking, gaps


class TestClosingOnTheReference:
    """A vehicle sent to come up behind its reference faster than it slows to
    its speed at the rate before its driver's own following -- which brakes
    as hard as it takes -- reaches it."""

    @pytest.mark.parametrize("delta_kmh", [10.0, 16.0, 30.0])
    def test_it_slows_at_the_rate_to_the_speed_of_the_one_in_front(
        self, delta_kmh: float
    ) -> None:
        braking, gaps = _come_up_behind(
            gap_m=40.0, follower_kmh=27.0, lead_kmh=27.0, delta_kmh=delta_kmh
        )

        assert max(braking) <= 2.5 + 1e-6
        # Came up, and keeps behind its driver's reach.
        reach = _InLane.reach_min_m + (0.36 * 7.5) ** 2
        assert gaps[-1] == pytest.approx(reach, abs=0.5)

    def test_a_reference_braking_meanwhile_is_shed_too(self) -> None:
        braking, _ = _come_up_behind(
            gap_m=40.0,
            follower_kmh=27.0,
            lead_kmh=36.0,
            delta_kmh=16.0,
            lead_braking_mps2=1.0,
            seconds=8.0,
        )

        assert max(braking) <= 2.5 + 1e-6

    def test_the_braking_of_a_vehicle_in_front_lowers_the_cap(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cap is the lead's speed plus what the follower can shed at the
        rate less the deceleration the lead brakes at, measured from its
        speed between ticks: a vehicle's is read every tick (#4600)."""
        dt = 0.05
        follower = _InLane(0.0, 40.0, role_name="npc1")
        lead = _InLane(44.0, 36.0, role_name="ego")
        register_entity("npc1", follower)
        action = SetSpeedAction(
            entity_name="npc1",
            relative_to="ego",
            delta_kmh=16.0,
            continuous=True,
            rate_kmh_s=9.0,
        )
        caps: list[Optional[float]] = []
        closing = SetSpeedAction._closing_cap_kmh

        def recorded(self: SetSpeedAction, *args: object) -> Optional[float]:
            cap = closing(self, *args)  # type: ignore[arg-type]
            caps.append(cap)
            return cap

        monkeypatch.setattr(SetSpeedAction, "_closing_cap_kmh", recorded)
        world = _TimedWorld(follower, lead)
        world._delta_seconds = dt
        try:
            for tick in range(3):
                world.seconds = tick * dt
                if tick == 2:
                    lead.speed_kmh = 36.0 - 2.0 * dt * _KMH_PER_MS  # 2 m/s²
                action.tick(world, tick * dt)
        finally:
            action.close()
            unregister_entity("npc1")

        # Steady at 36 km/h, then braking at 2 m/s²: 9 km/h/s = 2.5 m/s²,
        # less 2 m/s², is what is left to shed.
        assert caps == pytest.approx([68.6986, 68.6986, 50.2632], abs=1e-3)

    def test_without_a_rate_nothing_holds_it(self, vehicle: _RecordingVehicle) -> None:
        follower = _InLane(0.0, 27.0, role_name="npc1")
        lead = _InLane(14.0, 27.0, role_name="ego")
        register_entity("npc1", follower)
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=16.0, continuous=True
        )
        world = _TimedWorld(follower, lead)
        action.tick(world, 0.0)

        assert follower.commanded == pytest.approx([43.0])

    def test_one_in_the_next_lane_does_not_hold_it(self) -> None:
        """Passing a vehicle in the next lane is not closing on it."""
        braking, gaps = _come_up_behind(
            gap_m=40.0,
            follower_kmh=27.0,
            lead_kmh=27.0,
            delta_kmh=16.0,
            lead_y=3.5,
            seconds=20.0,
        )

        assert gaps[-1] < -20.0

    def test_a_driver_that_keeps_its_own_limits_is_not_held(self) -> None:
        """A vehicle whose backend answers no reach (SUMO's) is not held."""
        follower = _InLane(0.0, 27.0, role_name="npc1")
        follower.following_reach_m = lambda speed_mps: None  # type: ignore[method-assign]
        lead = _InLane(14.0, 27.0, role_name="ego")
        register_entity("npc1", follower)
        try:
            action = SetSpeedAction(
                entity_name="npc1",
                relative_to="ego",
                delta_kmh=16.0,
                continuous=True,
                rate_kmh_s=9.0,
            )
            world = _TimedWorld(follower, lead)
            action.tick(world, 0.0)
        finally:
            unregister_entity("npc1")

        assert follower.commanded[-1] > 27.0


def _on_a_bend(radius_m: float, arc_m: float, *, role_name: str) -> _InLane:
    """A vehicle on a circle of *radius_m* about the origin, *arc_m* along it
    from the +y axis, heading along it (turning right, in CARLA's frame)."""
    angle = arc_m / radius_m
    vehicle = _InLane(0.0, 27.0, role_name=role_name)
    vehicle.x, vehicle.y = radius_m * math.sin(angle), radius_m * math.cos(angle)
    vehicle.actor.get_transform.return_value.get_forward_vector.return_value = (
        carla.Vector3D(math.cos(angle), -math.sin(angle), 0.0)
    )
    return vehicle


class TestClosingRoundABend:
    """The one ahead round a bend in the same lane is in the path; one in
    the next lane is not."""

    def test_the_same_lane_round_a_bend_is_in_the_path(self) -> None:
        follower = _on_a_bend(40.0, 0.0, role_name="npc1")
        lead = _on_a_bend(40.0, 30.0, role_name="ego")

        gap = _gap_in_path_m(follower.actor, lead.actor, _forward(follower))

        # The chord of 30 m of arc, less what each box reaches along it: each
        # is turned half the bend's angle from it.
        half_angle = 30.0 / 80.0
        chord = 2 * 40.0 * math.sin(half_angle)
        reach = 2.0 * math.cos(half_angle) + 0.9 * math.sin(half_angle)
        assert gap == pytest.approx(chord - 2 * reach, abs=0.01)

    def test_the_next_lane_round_a_bend_is_not(self) -> None:
        follower = _on_a_bend(40.0, 0.0, role_name="npc1")
        lead = _on_a_bend(43.5, 30.0 * 43.5 / 40.0, role_name="ego")

        assert _gap_in_path_m(follower.actor, lead.actor, _forward(follower)) is None

    def test_one_coming_the_other_way_is_not(self) -> None:
        follower = _InLane(0.0, 27.0, role_name="npc1")
        oncoming = _InLane(30.0, 27.0, role_name="ego")
        oncoming.actor.get_transform.return_value.get_forward_vector.return_value = (
            carla.Vector3D(-1.0, 0.0, 0.0)
        )

        assert (
            _gap_in_path_m(follower.actor, oncoming.actor, _forward(follower)) is None
        )


def _forward(vehicle: _InLane) -> Vector3:
    forward = vehicle.actor.get_transform().get_forward_vector()
    return Vector3(forward.x, forward.y, 0.0)


class TestCapAndFallback:
    """``max_kmh`` caps a relative target; ``otherwise_kmh`` is the target
    while the reference is not in the scene."""

    def test_the_target_is_capped(self, vehicle: _RecordingVehicle) -> None:
        action = SetSpeedAction(
            entity_name="npc1", relative_to="ego", delta_kmh=20.0, max_kmh=45.0
        )

        _drive(action, _FakeWorld(vehicle, _reference(40.0)), ticks=1)

        assert vehicle.commanded == pytest.approx([45.0])

    def test_without_the_reference_the_fallback_is_commanded(
        self, vehicle: _RecordingVehicle
    ) -> None:
        action = SetSpeedAction(
            entity_name="npc1",
            relative_to="ego",
            delta_kmh=7.2,
            continuous=True,
            otherwise_kmh=36.0,
        )

        _drive(action, _FakeWorld(vehicle), ticks=2)

        assert vehicle.commanded == pytest.approx([36.0, 36.0])

    def test_a_continuous_one_follows_the_reference_once_it_is_there(
        self, vehicle: _RecordingVehicle
    ) -> None:
        action = SetSpeedAction(
            entity_name="npc1",
            relative_to="ego",
            delta_kmh=7.2,
            continuous=True,
            max_kmh=36.0,
            otherwise_kmh=36.0,
        )
        world_without = _FakeWorld(vehicle)
        world_with = _FakeWorld(vehicle, _reference(10.0))

        action.tick(world_without, 0.0)
        action.tick(world_with, 0.1)
        action.tick(world_with, 0.2)

        assert vehicle.commanded == pytest.approx([36.0, 17.2, 17.2])

    @pytest.mark.parametrize("continuous", [False, True])
    def test_a_present_walker_not_measured_yet_is_waited_for(
        self, vehicle: _RecordingVehicle, continuous: bool
    ) -> None:
        """A walker in the scene is no absent reference: its first read
        gives no speed, and the action waits for the next rather than take
        (and, not continuous, keep) *otherwise_kmh* (#4568)."""
        position = {"x": 0.0}
        walker = TestAnImmediateRelativeChangeWaitsForItsTarget._walker(position)
        world = _TimedWorld(vehicle, walker)
        action = SetSpeedAction(
            entity_name="npc1",
            relative_to="ego",
            factor=1.0,
            continuous=continuous,
            otherwise_kmh=30.0,
        )

        for tick in range(3):
            world.seconds = float(tick)
            position["x"] = 5.0 / 3.6 * tick  # 5 km/h
            action.tick(world, float(tick))

        expected = [5.0, 5.0] if continuous else [5.0]
        assert vehicle.commanded == pytest.approx(expected)

    @pytest.mark.parametrize("name", ["max_kmh", "otherwise_kmh"])
    def test_they_are_relative_only(self, name: str) -> None:
        with pytest.raises(ValueError, match=f"{name} is relative"):
            if name == "max_kmh":
                SetSpeedAction(entity_name="npc1", target_speed_kmh=10.0, max_kmh=5.0)
            else:
                SetSpeedAction(
                    entity_name="npc1", target_speed_kmh=10.0, otherwise_kmh=5.0
                )

    @pytest.mark.parametrize("value", [-1.0, math.inf, True])
    def test_a_bound_out_of_range_is_refused(self, value: float) -> None:
        with pytest.raises(ValueError, match="max_kmh must be finite"):
            SetSpeedAction(entity_name="npc1", relative_to="ego", max_kmh=value)


class TestRelativeToASelector:
    """*relative_to* naming an entity selector reads whichever entity it
    picked this tick (``autoware_carla_scenario.actions.entity_selection``)."""

    def test_it_follows_the_entity_picked(self, vehicle: _RecordingVehicle) -> None:
        from autoware_carla_scenario.entity_role import (
            clear_selected,
            set_selected,
        )

        action = SetSpeedAction(
            entity_name="npc1",
            relative_to="selector:ahead",
            continuous=True,
            otherwise_kmh=30.0,
        )
        world = _FakeWorld(vehicle, _reference(20.0))
        try:
            action.tick(world, 0.0)
            set_selected("selector:ahead", "ego")
            action.tick(world, 0.1)
            set_selected("selector:ahead", None)
            action.tick(world, 0.2)
        finally:
            clear_selected()

        assert vehicle.commanded == pytest.approx([30.0, 20.0, 30.0])


class TestSpeedCap:
    """A speed cap (``SpeedCapAction``) keeps the vehicle no faster than the
    reference's speed plus its delta, capping the target the speed cards
    commanded, after them each tick."""

    @staticmethod
    def _tick(world: object, *actions: object, at: float) -> None:
        for action in actions:
            action.tick(world, at)  # type: ignore[attr-defined]

    def test_it_caps_the_target_and_gives_it_back(
        self, vehicle: _RecordingVehicle
    ) -> None:
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction
        from autoware_carla_scenario.entity.commanded_speed import clear_commanded

        lead = _reference(10.0)
        world = _FakeWorld(vehicle, lead)
        speed = SetSpeedAction(entity_name="npc1", target_speed_kmh=40.0)
        cap = SpeedCapAction(entity_name="npc1", relative_to="ego", delta_kmh=7.2)
        try:
            self._tick(world, speed, cap, at=0.0)
            self._tick(world, speed, cap, at=0.1)
            lead.speed_kmh = 50.0
            self._tick(world, speed, cap, at=0.2)
            self._tick(world, speed, cap, at=0.3)
        finally:
            clear_commanded()

        # 40 commanded, capped at 17.2 while the lead drives 10; the lead
        # faster than the target: 40 again, once.
        assert vehicle.commanded == pytest.approx([40.0, 17.2, 17.2, 40.0])
        # The speed card completed as an immediate change does.
        assert speed.state is ActionState.COMPLETE

    def test_a_later_speed_card_sets_the_target_it_caps(
        self, vehicle: _RecordingVehicle
    ) -> None:
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction
        from autoware_carla_scenario.entity.commanded_speed import clear_commanded

        world = _FakeWorld(vehicle, _reference(30.0))
        first = SetSpeedAction(entity_name="npc1", target_speed_kmh=20.0)
        cap = SpeedCapAction(entity_name="npc1", relative_to="ego")
        try:
            self._tick(world, first, cap, at=0.0)
            second = SetSpeedAction(
                entity_name="npc1", target_speed_kmh=60.0, overrides=True
            )
            self._tick(world, second, cap, at=0.1)
        finally:
            clear_commanded()

        assert vehicle.commanded == pytest.approx([20.0, 60.0, 30.0])

    def test_nothing_is_capped_without_a_reference_or_a_target(
        self, vehicle: _RecordingVehicle
    ) -> None:
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction
        from autoware_carla_scenario.entity.commanded_speed import clear_commanded

        cap = SpeedCapAction(entity_name="npc1", relative_to="ego")
        try:
            # No target commanded: the driver's own speed is left alone.
            self._tick(_FakeWorld(vehicle, _reference(5.0)), cap, at=0.0)
            # A target, and no reference in the scene.
            speed = SetSpeedAction(entity_name="npc1", target_speed_kmh=40.0)
            self._tick(_FakeWorld(vehicle), speed, cap, at=0.1)
        finally:
            clear_commanded()

        assert vehicle.commanded == pytest.approx([40.0])

    def test_it_holds_a_rate_limited_change_short_of_arriving(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """Held below its target, the change does not arrive: as a vehicle
        held up by traffic."""
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction
        from autoware_carla_scenario.entity.commanded_speed import clear_commanded

        world = _FakeWorld(vehicle, _reference(10.0))
        speed = SetSpeedAction(
            entity_name="npc1", target_speed_kmh=40.0, rate_kmh_s=100.0
        )
        cap = SpeedCapAction(entity_name="npc1", relative_to="ego", delta_kmh=7.2)
        try:
            for tick in range(20):
                self._tick(world, speed, cap, at=tick * 0.1)
                vehicle.speed_kmh = vehicle.commanded[-1]
        finally:
            clear_commanded()

        assert vehicle.speed_kmh == pytest.approx(17.2)
        assert speed.state is ActionState.RUNNING

    def test_an_ego_its_own_stack_drives_is_left_alone(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Autoware or the STL driver set the ego's speed, and take none from
        the traffic backend: the cap sends it nothing (one info line)."""
        from autoware_carla_scenario.actions import speed_cap as speed_cap_module
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction
        from autoware_carla_scenario.entity.commanded_speed import (
            clear_commanded,
            command_speed,
        )
        from autoware_carla_scenario.entity.externally_driven import (
            ExternallyDrivenEgo,
        )

        class _Stack(ExternallyDrivenEgo):
            sent: list[float]

            def __init__(self) -> None:
                self.sent = []

            def set_desired_speed(self, world: object, speed_kmh: float) -> None:
                self.sent.append(speed_kmh)

        ego = _Stack()
        monkeypatch.setattr(speed_cap_module, "find_vehicle_entity", lambda _: ego)
        monkeypatch.setattr(speed_cap_module, "entity_actor_gone", lambda _: False)
        world = _FakeWorld(_reference(5.0))
        cap = SpeedCapAction(entity_name="me", relative_to="ego")
        try:
            command_speed(ego, world, "me", 40.0)
            with caplog.at_level(logging.INFO):
                self._tick(world, cap, at=0.0)
                self._tick(world, cap, at=0.1)
        finally:
            clear_commanded()

        assert ego.sent == [40.0]  # the speed card's own, not a cap
        told = [r for r in caplog.records if "its own stack" in r.getMessage()]
        assert len(told) == 1

    def test_it_takes_no_control(self) -> None:
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction

        assert (
            SpeedCapAction(entity_name="npc1", relative_to="ego")._control_claims()
            == []
        )

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"delta_kmh": math.nan}, "delta_kmh must be finite"),
            ({"factor": -1.0}, "factor must be finite"),
            ({"factor": True}, "factor must be finite"),
        ],
    )
    def test_bad_numbers_are_refused(self, kwargs: dict, message: str) -> None:
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction

        with pytest.raises(ValueError, match=message):
            SpeedCapAction(entity_name="npc1", relative_to="ego", **kwargs)


def _walking_then(after: "tuple[float, float]") -> "object":
    """Where a walker stands at *t*: walking at 1.4 m/s up to 1 s, then
    *after* -- ``(x, z)`` from 1 s to 6 s -- and from 6 s on standing 20 m
    further on than where it was at 1 s."""

    def where(t: float) -> carla.Location:
        if t <= 1.0 + 1e-9:
            return carla.Location(1.4 * t, 5.0, 0.9)
        if t < 6.0 - 1e-9:
            x, z = after
            return carla.Location(x + 4.0 * (t - 1.0), 5.0, z)
        return carla.Location(21.4, 5.0, 0.9)

    return where


class TestAWalkerReferenceBackFromAGap:
    """A walker reference not read for a while -- hidden under the map, or a
    selector's pick elsewhere -- is measured afresh when it is read again,
    not as its move over the gap (#4600): back 20 m on after 5 s and
    standing, it is not read as walking at 4 m/s (14.4 km/h)."""

    _TICK = 0.05

    @staticmethod
    def _walker(world: "_TimedWorld", where: "object") -> _RecordingVehicle:
        walker = _RecordingVehicle(0.0, role_name="ped")
        walker.actor.id = 2
        walker.actor.is_alive = True
        walker.actor.type_id = "walker.pedestrian.0001"
        walker.actor.get_location.side_effect = lambda: where(world.seconds)  # type: ignore[operator]
        return walker

    def _run(
        self,
        world: "_TimedWorld",
        vehicle: _RecordingVehicle,
        actions: "list[tuple[float, object]]",
        picks: "Optional[object]" = None,
    ) -> "list[tuple[float, float]]":
        """Tick each ``(from_s, action)`` from *from_s* on to 6.2 s; return
        what *vehicle* was told when, ``(t, km/h)``."""
        from autoware_carla_scenario.entity.commanded_speed import clear_commanded
        from autoware_carla_scenario.entity_role import clear_selected

        world._delta_seconds = self._TICK
        sent: list[tuple[float, float]] = []
        try:
            for tick in range(125):
                t = round(tick * self._TICK, 2)
                world.seconds = t
                if picks is not None:
                    picks(t)  # type: ignore[operator]
                before = len(vehicle.commanded)
                for start, action in actions:
                    if t >= start - 1e-9:
                        action.tick(world, t)  # type: ignore[attr-defined]
                sent += [(t, kmh) for kmh in vehicle.commanded[before:]]
        finally:
            clear_commanded()
            clear_selected()
        return sent

    @staticmethod
    def _assert_measured_afresh(sent: "list[tuple[float, float]]") -> None:
        assert not [kmh for _t, kmh in sent if kmh == pytest.approx(14.4, abs=0.05)]
        back = [(t, kmh) for t, kmh in sent if t >= 6.0 - 1e-9]
        assert back, sent
        # Nothing on the read it is back on (its speed not known yet), then
        # its speed: standing.
        assert back[0] == (pytest.approx(6.05), pytest.approx(0.0))

    def _hidden(self, world: "_TimedWorld") -> _RecordingVehicle:
        return self._walker(world, _walking_then((0.0, -500.0)))

    def test_a_speed_cap(self, vehicle: _RecordingVehicle) -> None:
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction

        world = _TimedWorld(vehicle)
        world._vehicles = (vehicle, self._hidden(world))
        speed = SetSpeedAction(entity_name="npc1", target_speed_kmh=40.0)
        cap = SpeedCapAction(entity_name="npc1", relative_to="ped")

        sent = self._run(world, vehicle, [(0.0, speed), (0.0, cap)])

        self._assert_measured_afresh(sent)
        # Capped while it walked, given back while it was hidden.
        assert [kmh for t, kmh in sent if t < 6.0][-1] == pytest.approx(40.0)
        assert sent[1][1] == pytest.approx(1.4 * 3.6)

    def test_a_continuous_relative_speed(self, vehicle: _RecordingVehicle) -> None:
        world = _TimedWorld(vehicle)
        world._vehicles = (vehicle, self._hidden(world))
        action = SetSpeedAction(entity_name="npc1", relative_to="ped", continuous=True)

        sent = self._run(world, vehicle, [(0.0, action)])

        self._assert_measured_afresh(sent)
        assert sent[0][1] == pytest.approx(1.4 * 3.6)

    def test_a_relative_speed_read_once(self, vehicle: _RecordingVehicle) -> None:
        """Fired on the walker's last tick before it is hidden, it waits --
        its first read gives no speed -- until it is measured: standing, back
        in the scene, not 4 m/s across the gap."""
        world = _TimedWorld(vehicle)
        world._vehicles = (vehicle, self._hidden(world))
        action = SetSpeedAction(entity_name="npc1", relative_to="ped")

        sent = self._run(world, vehicle, [(1.0, action)])

        self._assert_measured_afresh(sent)
        assert [kmh for _t, kmh in sent] == pytest.approx([0.0])
        assert action.state is ActionState.COMPLETE

    @pytest.mark.parametrize("cap", [False, True])
    def test_a_selector_back_on_the_walker(
        self, vehicle: _RecordingVehicle, cap: bool
    ) -> None:
        """Picked, then a vehicle picked for 5 s, the walker -- running
        meanwhile, standing once picked again -- is measured afresh."""
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction
        from autoware_carla_scenario.entity_role import set_selected

        world = _TimedWorld(vehicle)
        walker = self._walker(world, _walking_then((1.4, 0.9)))
        lead = _reference(30.0)
        lead.actor.attributes = {"role_name": "lead"}
        lead.actor.id = 3
        lead.actor.is_alive = True
        lead.actor.type_id = "vehicle.test"
        world._vehicles = (vehicle, walker, lead)

        def picks(t: float) -> None:
            on_lead = 1.0 + 1e-9 < t < 6.0 - 1e-9
            set_selected("selector:ahead", "lead" if on_lead else "ped")

        actions: list[tuple[float, object]]
        if cap:
            speed = SetSpeedAction(entity_name="npc1", target_speed_kmh=40.0)
            capping = SpeedCapAction(entity_name="npc1", relative_to="selector:ahead")
            actions = [(0.0, speed), (0.0, capping)]
        else:
            following = SetSpeedAction(
                entity_name="npc1", relative_to="selector:ahead", continuous=True
            )
            actions = [(0.0, following)]

        sent = self._run(world, vehicle, actions, picks)

        self._assert_measured_afresh(sent)
        # The lead's 30 km/h is what was in force until the walker was
        # measured again: kept, not given back to 40 meanwhile.
        assert [kmh for t, kmh in sent if t < 6.0][-1] == pytest.approx(30.0)


class TestAWalkerReferenceWhileTheVehicleIsAway:
    def test_a_walker_read_before_the_vehicle_went_is_measured_afresh(
        self, vehicle: _RecordingVehicle
    ) -> None:
        """The walker is read once; the vehicle is away from 0.05 s to 5 s,
        when the walker is 20 m on and standing: it is not read as walking
        at 4 m/s (#4600)."""
        world = _TimedWorld(vehicle)
        world._delta_seconds = 0.05

        def where(t: float) -> carla.Location:
            return carla.Location(min(20.0, 4.0 * t), 5.0, 0.9)

        walker = TestAWalkerReferenceBackFromAGap._walker(world, where)
        world._vehicles = (vehicle, walker)
        action = SetSpeedAction(entity_name="npc1", relative_to="ped", continuous=True)
        sent: list[tuple[float, float]] = []
        try:
            for tick in range(104):
                t = round(tick * 0.05, 2)
                world.seconds = t
                if tick == 1:
                    unregister_entity("npc1")
                if tick == 100:
                    register_entity("npc1", vehicle)
                before = len(vehicle.commanded)
                action.tick(world, t)
                sent += [(t, kmh) for kmh in vehicle.commanded[before:]]
        finally:
            register_entity("npc1", vehicle)

        assert sent
        assert not [kmh for _t, kmh in sent if kmh == pytest.approx(14.4, abs=0.05)]
        assert sent[0] == (pytest.approx(5.05), pytest.approx(0.0))


class TestSpeedCapReset:
    def test_a_reset_says_again_that_its_own_stack_drives_the_ego(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        """One info line a run: the next run, after a reset, says it again."""
        from autoware_carla_scenario.actions import speed_cap as speed_cap_module
        from autoware_carla_scenario.actions.speed_cap import SpeedCapAction

        class _Stack(ExternallyDrivenEgo):
            def set_desired_speed(self, world: object, speed_kmh: float) -> None:
                raise AssertionError("nothing is sent to its own stack")

        ego = _Stack()
        monkeypatch.setattr(speed_cap_module, "find_vehicle_entity", lambda _: ego)
        monkeypatch.setattr(speed_cap_module, "entity_actor_gone", lambda _: False)
        world = _FakeWorld(_reference(5.0))
        cap = SpeedCapAction(entity_name="me", relative_to="ego")
        with caplog.at_level(logging.INFO):
            for _run in range(2):
                cap.tick(world, 0.0)
                cap.tick(world, 0.1)
                cap.close()
                cap.reset()

        told = [r for r in caplog.records if "its own stack" in r.getMessage()]
        assert len(told) == 2
