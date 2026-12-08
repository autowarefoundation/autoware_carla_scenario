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
from typing import Any, Callable, Optional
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
from autoware_carla_scenario.npc_collisions import NpcCollisionMonitor

from .test_metrics import _Actor
from .test_scenario_runner import _mock_scenario


class _Actors(list):  # type: ignore[type-arg]
    """``world.get_actors()``, filtered by blueprint id."""

    def filter(self, pattern: str) -> "_Actors":
        prefix = pattern.rstrip("*")
        return _Actors(a for a in self if str(a.type_id).startswith(prefix))


class _World:
    """A world ticked by the runner: it logs the ticks and the sensors
    spawned, and has a sensor's listener hear a collision on *hit_frame*."""

    def __init__(self, ego: _Actor, npc: _Actor) -> None:
        self.ego = ego
        self.npc = npc
        self.frame = 0
        self.log: list[str] = []
        self.listeners: list[Callable[[Any], None]] = []
        self.sensors: list[MagicMock] = []
        self.hit_frame: Optional[int] = None

    def tick(self, *args: Any, **kwargs: Any) -> int:
        self.frame += 1
        self.log.append(f"tick {self.frame}")
        if self.frame == self.hit_frame:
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
) -> tuple[Any, _World]:
    """Run three ticks of a scenario failing on *fail_conditions* through
    run_scenario; *hit* names the tick the ego hits the NPC on: ``"brake"``
    (the brake-release tick) or ``"loop"`` (the tick loop's first)."""
    ego, npc = _actors()
    world = _World(ego, npc)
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
    scenario = _mock_scenario()
    scenario.STABILIZE_TICKS = 2
    scenario._pass_conditions = []
    scenario._fail_conditions = list(fail_conditions)
    scenario._pre_tick_actions = []
    scenario._post_tick_actions = []
    scenario._pre_tick_callbacks = []
    scenario._post_tick_callbacks = []
    scenario.is_done.side_effect = [False, False, False, True]

    def set_initial_speed(actor: Any) -> None:
        world.log.append("initial speed")
        if hit == "loop":
            world.hit_frame = world.frame + 1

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
            "autoware_carla_scenario.scenario_runner._npc_collision_monitor",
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
        assert collision._history
        assert collision._history[0].frame < world.hit_frame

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
        assert [t.frame for t in condition._history] == [6, 7]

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


class TestNpcCollisionMonitorPrepare:
    def test_prepare_attaches_the_npc_sensors(self) -> None:
        ego, npc = _actors()
        world = _UnitWorld(ego, npc)
        monitor = NpcCollisionMonitor(despawn_fallen_after_s=None)
        try:
            monitor.prepare(world)  # type: ignore[arg-type]
            # The NPC's, not the ego's.
            assert len(world.spawned) == 1
            assert 2 in monitor._sensed
            # The first tick scans again and attaches nothing more.
            monitor.tick(world, 0.05)  # type: ignore[arg-type]
            assert len(world.spawned) == 1
        finally:
            monitor.close()

    def test_a_failing_prepare_stops_the_log_without_raising(self) -> None:
        world = MagicMock()
        world.get_actors.side_effect = RuntimeError("gone")
        monitor = NpcCollisionMonitor(despawn_fallen_after_s=None)
        try:
            monitor.prepare(world)
            assert monitor.tick(world, 0.05) == ([], [], [])
        finally:
            monitor.close()
