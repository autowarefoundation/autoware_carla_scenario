"""The collision sensor is attached before the vehicles are released (#3122).

The runner checks no condition before the tick loop's first tick, but the
vehicles move from the brake-release tick before it.  A ``CollisionCondition``
that attached its sensor on its first check never heard a contact on those
ticks: the runner prepares every pass and fail condition
(:meth:`BaseCondition.prepare`) just before it releases the brakes, and the
condition attaches its sensor there.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence
from unittest.mock import MagicMock, patch

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario import ScenarioRunner
from autoware_carla_scenario.conditions import (
    AndCondition,
    CollisionCondition,
    NotCondition,
    OrCondition,
    StickyCondition,
    TimeoutCondition,
)
from autoware_carla_scenario.conditions.base import BaseCondition
from autoware_carla_scenario.conditions.composition.base import CompositionCondition
from autoware_carla_scenario.conditions.persistent import PersistentCondition
from autoware_carla_scenario.collision_events import CollisionEventMonitor

from .test_metrics import _Actor
from .test_scenario_runner import _mock_scenario


class _Actors(list):  # type: ignore[type-arg]
    """``world.get_actors()``, filtered by blueprint id."""

    def filter(self, pattern: str) -> "_Actors":
        prefix = pattern.rstrip("*")
        return _Actors(a for a in self if str(a.type_id).startswith(prefix))


class _World:
    """A world ticked by the runner: it logs the ticks and the sensors
    spawned, and has a sensor's listener hear a collision on *hit_frame* and
    the *contact* - 1 frames after it; *on_tick* moves the actors to each
    new frame."""

    def __init__(self, ego: _Actor, npc: _Actor) -> None:
        self.ego = ego
        self.npc = npc
        self.frame = 0
        self.log: list[str] = []
        self.listeners: list[Callable[[Any], None]] = []
        self.sensors: list[MagicMock] = []
        self.hit_frame: Optional[int] = None
        self.contact = 1
        self.on_tick: Optional[Callable[[int], None]] = None

    def tick(self, *args: Any, **kwargs: Any) -> int:
        self.frame += 1
        self.log.append(f"tick {self.frame}")
        if self.on_tick is not None:
            self.on_tick(self.frame)
        hit = self.hit_frame
        if hit is not None and hit <= self.frame < hit + self.contact:
            event = SimpleNamespace(
                actor=self.ego,
                other_actor=self.npc,
                normal_impulse=carla.Vector3D(1000.0, 0.0, 0.0),
                frame=self.frame,
                timestamp=self.frame * 0.05,
            )
            for listener in self.listeners:
                listener(event)
        return self.frame

    def get_snapshot(self) -> Any:
        return SimpleNamespace(
            frame=self.frame,
            timestamp=SimpleNamespace(
                elapsed_seconds=self.frame * 0.05, delta_seconds=0.05
            ),
        )

    def get_actors(self, *args: Any) -> _Actors:
        return _Actors([self.ego, self.npc])

    def spawn_actor(self, blueprint: Any, transform: Any, attach_to: Any = None) -> Any:
        self.log.append(f"sensor spawned on {attach_to.id}")
        sensor = MagicMock()
        sensor.listen.side_effect = self.listeners.append
        self.sensors.append(sensor)
        return sensor

    def __getattr__(self, name: str) -> Any:
        # Everything else the runner asks of the world (settings, the
        # blueprint library, the map) is a stand-in.
        value = MagicMock()
        setattr(self, name, value)
        return value


class _RunActor(_Actor):
    """A vehicle the collision condition measures; anything else the runner
    asks of it (its autopilot, its control, its destruction) is a stand-in."""

    parent = None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        value = MagicMock()
        setattr(self, name, value)
        return value


def _actors() -> tuple[_Actor, _Actor]:
    ego = _RunActor(1, "vehicle.ego", (0.0, 0.0), role="ego")
    npc = _RunActor(2, "vehicle.npc", (4.7, 0.0), role="npc")
    return ego, npc


def _run(
    tmp_path: Path,
    fail_conditions: list[BaseCondition],
    *,
    hit: Optional[str] = None,
    npc_monitor: Any = None,
    rear_end: int = 0,
    loops: int = 3,
    pass_conditions: Sequence[BaseCondition] = (),
    invalid_conditions: Sequence[BaseCondition] = (),
) -> tuple[Any, _World]:
    """Run *loops* ticks of a scenario failing on *fail_conditions* through
    run_scenario; *hit* names the tick the ego hits the NPC on: ``"brake"``
    (a brake-release tick) or ``"loop"`` (the tick loop's first).

    With *rear_end*, the NPC stands 0.5 m behind the ego, which stands
    still, and its initial speed is 10 m/s: it runs into the ego on the tick
    loop's first tick, at 10 m/s, and stays in contact *rear_end* ticks,
    pushing at 5 m/s after the first.  *pass_conditions* and
    *invalid_conditions* are registered beside the fail conditions."""
    ego, npc = _actors()
    world = _World(ego, npc)
    if rear_end:
        # Its front 0.5 m behind the ego's rear (each 4.6 m long).
        npc._at.x = -(2 * 2.3 + 0.5)
        world.contact = rear_end
    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        runner = ScenarioRunner(MagicMock(), output_dir=tmp_path)
    runner._world = world  # type: ignore[assignment]
    runner._pace_tick = lambda: None  # type: ignore[method-assign]
    runner._hold_vehicles_still = lambda w, spare=None: None  # type: ignore[method-assign,assignment]

    def release(w: Any) -> None:
        world.log.append("release")
        if hit == "brake":
            world.hit_frame = world.frame + 1

    runner._release_vehicles = release  # type: ignore[method-assign,assignment]
    runner._release_latched_vehicles = lambda w, attempt, name: None  # type: ignore[method-assign,assignment]
    scenario = _mock_scenario()
    scenario.STABILIZE_TICKS = 2
    scenario._pass_conditions = list(pass_conditions)
    scenario._fail_conditions = list(fail_conditions)
    scenario._invalid_conditions = list(invalid_conditions)
    scenario._pre_tick_actions = []
    scenario._post_tick_actions = []
    scenario._pre_tick_callbacks = []
    scenario._post_tick_callbacks = []
    scenario.is_done.side_effect = [False] * loops + [True]

    def set_initial_speed(actor: Any) -> None:
        world.log.append("initial speed")
        if hit == "loop" or rear_end:
            world.hit_frame = world.frame + 1
        if rear_end:
            npc.velocity.x = 10.0
            first = world.frame + 1

            def move(frame: int) -> None:
                if frame == first:
                    npc._at.x += 10.0 * 0.05  # touching the ego
                elif frame > first:
                    npc.velocity.x = 5.0  # the impact slowed it

            world.on_tick = move

    scenario.set_initial_speed.side_effect = set_initial_speed
    driver = scenario.create_ego.return_value
    driver.is_initialized = True
    driver.termination_requested = False
    driver.use_autopilot = True
    driver.attaches_to_existing_actor = False
    driver.carried_actor_ids = frozenset()
    driver.spawn.return_value = ego
    monitor = npc_monitor
    if monitor is None:
        monitor = MagicMock()
        monitor.tick.return_value = ([], [], [])
        monitor.finish.return_value = []
    monitor.prepare.side_effect = lambda w: world.log.append("npc prepare")
    with (
        patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
        patch("autoware_carla_scenario.scenario_runner.CoverageCollector"),
        patch("autoware_carla_scenario.scenario_runner._write_result"),
        patch("autoware_carla_scenario.scenario_runner._record_run"),
        patch(
            "autoware_carla_scenario.scenario_runner._collision_event_monitor",
            new=MagicMock(return_value=monitor),
        ),
        patch(
            "autoware_carla_scenario.scenario_runner.TrajectoryRecorder",
            new=MagicMock(return_value=MagicMock(active=False)),
        ),
    ):
        result = runner.run_scenario(scenario, reset_world=False)
    return result, world


def _wrapped(kind: str, collision: CollisionCondition) -> BaseCondition:
    if kind == "plain":
        return collision
    if kind == "or":
        return OrCondition([collision, TimeoutCondition(60.0, label="t")], label="or")
    if kind == "and":
        return AndCondition(
            [collision, NotCondition(TimeoutCondition(60.0, label="t"))]
        )
    if kind == "sticky":
        return StickyCondition(collision)
    if kind == "persistent":
        return PersistentCondition(collision, duration=0.01)
    return NotCondition(NotCondition(collision))


_KINDS = ["plain", "or", "and", "sticky", "persistent", "not"]


class TestTheRunnerAttachesTheSensorBeforeTheVehiclesMove:
    @pytest.mark.parametrize("kind", _KINDS)
    def test_the_sensor_is_spawned_before_the_brakes_come_off(
        self, tmp_path: Path, kind: str
    ) -> None:
        collision = CollisionCondition(label="hit")
        _, world = _run(tmp_path, [_wrapped(kind, collision)])
        spawned = world.log.index("sensor spawned on 1")
        assert spawned < world.log.index("release")
        # Once: the first check does not spawn another.
        assert world.log.count("sensor spawned on 1") == 1
        assert collision._sensor is world.sensors[0]

    @pytest.mark.parametrize("hit", ["brake", "loop"])
    def test_a_contact_before_the_first_check_fails_the_run(
        self, tmp_path: Path, hit: str
    ) -> None:
        collision = CollisionCondition(label="hit")
        result, world = _run(tmp_path, [collision], hit=hit)
        assert world.hit_frame is not None
        assert result is not None and not result.passed
        assert "collided with 'vehicle.npc'" in result.message
        # Measured from a tick kept before the contact, not as they are.
        assert collision._held_until > 0

    def test_a_brake_release_contact_is_measured_at_rest(self, tmp_path: Path) -> None:
        # Every vehicle is held still on the brake-release ticks: the tick
        # prepare() kept measures it, at no speed.
        collision = CollisionCondition(label="hit")
        result, _ = _run(tmp_path, [collision], hit="brake")
        assert result is not None and not result.passed
        details = collision.get_details()
        assert details["ego_speed_kmh"] == 0.0
        assert details["relative_speed_magnitude_kmh"] == 0.0

    @pytest.mark.parametrize("contact", [1, 3, 12])
    @pytest.mark.parametrize("floor", [0.0, 10.0])
    def test_a_first_loop_tick_contact_is_measured_at_its_speed(
        self, tmp_path: Path, contact: int, floor: float
    ) -> None:
        """A contact from the tick loop's first tick on is never measured
        from the held tick prepare() kept, before the initial speeds: a
        36 km/h rear-end is 36 km/h, and a speed floor below it latches it
        (the review of #3122)."""
        collision = CollisionCondition(label="hit", min_relative_speed_kmh=floor)
        result, _ = _run(tmp_path, [collision], rear_end=contact, loops=14)
        assert result is not None and not result.passed
        details = collision.get_details()
        assert details["ego_speed_kmh"] == pytest.approx(0.0)
        assert details["other_speed_kmh"] == pytest.approx(36.0)
        assert details["relative_speed_magnitude_kmh"] == pytest.approx(36.0)
        assert details["relative_speed_kmh"] == pytest.approx(-36.0)

    def test_a_listen_that_fails_in_prepare_is_retried_on_the_first_check(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A sensor that could not listen is not kept half attached: the
        first check attaches another, and the contact latches."""
        spawn = _World.spawn_actor
        spawned: list[Any] = []

        def failing_first(self: _World, *args: Any, **kwargs: Any) -> Any:
            sensor = spawn(self, *args, **kwargs)
            if not spawned:
                sensor.listen.side_effect = RuntimeError("stream busy")
            spawned.append(sensor)
            return sensor

        monkeypatch.setattr(_World, "spawn_actor", failing_first)
        collision = CollisionCondition(label="hit", min_relative_speed_kmh=10.0)
        result, world = _run(tmp_path, [collision], rear_end=12, loops=14)
        assert len(spawned) == 2
        spawned[0].destroy.assert_called_once()
        assert result is not None and not result.passed
        assert collision.get_details()["relative_speed_magnitude_kmh"] == (
            pytest.approx(36.0)
        )

    def test_a_wrapped_condition_hears_a_brake_release_contact(
        self, tmp_path: Path
    ) -> None:
        collision = CollisionCondition(label="hit")
        result, _ = _run(tmp_path, [StickyCondition(collision)], hit="brake")
        assert result is not None and not result.passed

    def test_the_npc_sensors_are_attached_before_the_brakes_come_off(
        self, tmp_path: Path
    ) -> None:
        monitor = MagicMock()
        monitor.tick.return_value = ([], [], [])
        monitor.finish.return_value = []
        _, world = _run(tmp_path, [], npc_monitor=monitor)
        monitor.prepare.assert_called_once()
        assert world.log.index("npc prepare") < world.log.index("release")
        monitor.tick.assert_called()


class _UnitWorld:
    """Just what CollisionCondition.prepare reads of a world."""

    def __init__(self, *actors: _Actor) -> None:
        self.actors = list(actors)
        self.frame = 6
        self.spawned: list[MagicMock] = []

    def get_actors(self) -> _Actors:
        return _Actors(self.actors)

    def get_snapshot(self) -> Any:
        return SimpleNamespace(
            frame=self.frame,
            timestamp=SimpleNamespace(elapsed_seconds=self.frame * 0.05),
        )

    def get_blueprint_library(self) -> Any:
        return MagicMock()

    def spawn_actor(self, blueprint: Any, transform: Any, attach_to: Any = None) -> Any:
        sensor = MagicMock()
        self.spawned.append(sensor)
        return sensor


class TestPrepare:
    def test_prepare_attaches_and_keeps_the_tick(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        condition = CollisionCondition(label="hit")
        condition.prepare(world)  # type: ignore[arg-type]
        assert len(world.spawned) == 1
        assert condition._ego is ego
        assert [t.frame for t in condition._history] == [6]
        assert 2 in condition._history[0].others
        # The first check does not attach again.
        world.frame = 7
        assert condition.check(world, 0.05) is None  # type: ignore[arg-type]
        assert len(world.spawned) == 1
        # The held tick is let go once the tick loop's first is kept: no
        # later contact is measured from it.
        assert [t.frame for t in condition._history] == [7]
        assert condition._held_frame == -1

    def test_a_failing_spawn_lets_the_first_check_retry_at_once(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        world.spawn_actor = MagicMock(side_effect=RuntimeError("busy"))  # type: ignore[method-assign]
        condition = CollisionCondition(label="hit")
        with pytest.raises(RuntimeError):
            condition.prepare(world)  # type: ignore[arg-type]
        world.spawn_actor = MagicMock(return_value=MagicMock())  # type: ignore[method-assign]
        condition.check(world, 0.05)  # type: ignore[arg-type]
        world.spawn_actor.assert_called_once()

    @pytest.mark.parametrize("kind", _KINDS)
    def test_a_wrapped_condition_is_prepared(self, kind: str) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        collision = CollisionCondition(label="hit")
        _wrapped(kind, collision).prepare(world)  # type: ignore[arg-type]
        assert collision._sensor is not None
        assert len(world.spawned) == 1

    def test_a_composition_condition_prepares_its_child(self) -> None:
        class _Built(CompositionCondition):
            def _check(self, world: Any, elapsed: float) -> None:
                return None

        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        collision = CollisionCondition(label="hit")
        _Built(child=collision, entity_name="npc", label="built").prepare(world)  # type: ignore[arg-type]
        assert collision._sensor is not None

    def test_a_retry_attaches_again(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        condition = CollisionCondition(label="hit")
        condition.prepare(world)  # type: ignore[arg-type]
        first = world.spawned[0]
        condition.close()
        first.destroy.assert_called_once()
        # Closed: nothing until the next run's reset.
        condition.prepare(world)  # type: ignore[arg-type]
        assert len(world.spawned) == 1
        condition.reset()
        condition.prepare(world)  # type: ignore[arg-type]
        assert len(world.spawned) == 2
        assert condition._sensor is world.spawned[1]
        # And a reset without a close releases the sensor held, then the
        # next run's prepare attaches its own.
        condition.reset()
        world.spawned[1].destroy.assert_called_once()
        condition.prepare(world)  # type: ignore[arg-type]
        assert len(world.spawned) == 3

    def test_a_failing_listen_keeps_no_sensor(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        sensor = MagicMock()
        sensor.listen.side_effect = RuntimeError("stream busy")
        sensor.destroy.side_effect = RuntimeError("already gone")
        world.spawn_actor = MagicMock(return_value=sensor)  # type: ignore[method-assign]
        condition = CollisionCondition(label="hit")
        # The listen error is the one raised, not the destroy's.
        with pytest.raises(RuntimeError, match="stream busy"):
            condition.prepare(world)  # type: ignore[arg-type]
        assert condition._sensor is None and condition._ego is None
        assert not condition._listening
        world.spawn_actor = MagicMock(return_value=MagicMock())  # type: ignore[method-assign]
        condition.check(world, 0.05)  # type: ignore[arg-type]
        world.spawn_actor.assert_called_once()
        assert condition._sensor is not None

    def test_without_an_ego_the_first_check_still_looks_for_it(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(npc)
        condition = CollisionCondition(label="hit")
        condition.prepare(world)  # type: ignore[arg-type]
        assert world.spawned == []
        assert condition._history == []
        # The ego spawns; the check right after finds it, not a second later.
        world.actors.append(ego)
        condition.check(world, 0.05)  # type: ignore[arg-type]
        assert len(world.spawned) == 1

    def test_an_unprepared_condition_attaches_on_its_first_check(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        condition = CollisionCondition(label="hit")
        condition.check(world, 0.05)  # type: ignore[arg-type]
        assert len(world.spawned) == 1

    def test_the_default_does_nothing(self) -> None:
        TimeoutCondition(1.0, label="t").prepare(MagicMock())


class TestCollisionEventMonitorPrepare:
    def test_prepare_attaches_the_vehicles_sensors(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        monitor = CollisionEventMonitor(despawn_fallen_after_s=None)
        try:
            monitor.prepare(world)  # type: ignore[arg-type]
            # The NPC's and the ego's.
            assert len(world.spawned) == 2
            assert ego.id in monitor._sensed and npc.id in monitor._sensed
            # The first tick scans again and attaches nothing more.
            monitor.tick(world, 0.05)  # type: ignore[arg-type]
            assert len(world.spawned) == 2
        finally:
            monitor.close()

    def test_a_failing_prepare_stops_the_log_without_raising(self) -> None:
        world = MagicMock()
        world.get_actors.side_effect = RuntimeError("gone")
        monitor = CollisionEventMonitor(despawn_fallen_after_s=None)
        try:
            monitor.prepare(world)
            assert monitor.tick(world, 0.05) == ([], [], [])
        finally:
            monitor.close()
