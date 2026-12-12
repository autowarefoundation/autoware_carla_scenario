"""The world reset between the cases of a batch: ``reload`` and ``soft`` (#282).

A reload loads the map again (~5 s a case on CARLA UE5).  A soft reset keeps
the episode and puts back what a run changed in it; it must leave nothing of
the previous case behind, and fall back to a reload whenever it cannot be sure
of that.  No CARLA here: the server is a fake that hands out worlds whose
actors, settings, weather, traffic lights and spectator the tests can read.
"""

from __future__ import annotations

import copy
import fnmatch
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, Optional
from unittest.mock import MagicMock, patch

import pytest

from autoware_carla_scenario import (
    EnvironmentAction,
    ScenarioQueue,
    ScenarioRunner,
    ServerConfig,
)
from autoware_carla_scenario.world_reset import (
    RESET_STRATEGIES,
    capture_baseline,
    check_world_reset,
    lights_switched,
    note_lights_switched,
    soft_reset_world,
)

_CONF = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "autoware_carla_scenario"
    / "examples"
    / "conf"
)


# ---------------------------------------------------------------------------
# A fake CARLA server
# ---------------------------------------------------------------------------


class _WalkerAIController:
    def __init__(self, actor: "_Actor") -> None:
        self._actor = actor

    def stop(self) -> None:
        self._actor.world.events.append(("stop", self._actor.type_id))


class _Actor:
    def __init__(
        self,
        world: "_World",
        actor_id: int,
        type_id: str,
        parent: Optional["_Actor"] = None,
    ) -> None:
        self.world = world
        self.id = actor_id
        self.type_id = type_id
        self.parent = parent
        self.attributes: dict[str, str] = {}
        self.transform = "origin"
        #: A destroy the server refuses (returns False and the actor stays).
        self.stuck = False

    def as_walker_ai_controller(self) -> "_WalkerAIController":
        # Like typesafe_carla's plain Actor: no stop() without the conversion.
        assert self.type_id.startswith("controller.ai.walker")
        return _WalkerAIController(self)

    def destroy(self) -> bool:
        if self.stuck:
            return False
        self.world.events.append(("destroy", self.type_id))
        del self.world.actors[self.id]
        return True

    def get_transform(self) -> str:
        return self.transform

    def set_transform(self, transform: str) -> None:
        self.transform = transform


class _TrafficLight(_Actor):
    def __init__(self, world: "_World", actor_id: int) -> None:
        super().__init__(world, actor_id, "traffic.traffic_light")
        self.green = 10.0
        self.yellow = 3.0
        self.red = 2.0
        self.frozen = False

    def get_green_time(self) -> float:
        return self.green

    def get_yellow_time(self) -> float:
        return self.yellow

    def get_red_time(self) -> float:
        return self.red

    def set_green_time(self, value: float) -> None:
        self.green = value

    def set_yellow_time(self, value: float) -> None:
        self.yellow = value

    def set_red_time(self, value: float) -> None:
        self.red = value

    def is_frozen(self) -> bool:
        return self.frozen

    def freeze(self, frozen: bool) -> None:
        self.frozen = frozen


class _LightManager:
    """The level's lights: three street and two building lights, on with
    the day/night cycle as a freshly loaded world has them."""

    def __init__(self) -> None:
        self.day_night_cycle = True
        # Light id -> (group, on).
        self.lights: dict[int, list] = {
            1: [2, False],
            2: [2, False],
            3: [2, False],
            4: [3, True],
            5: [3, True],
        }

    def set_day_night_cycle(self, active: bool) -> None:
        self.day_night_cycle = active

    def get_all_lights(self, group: int) -> list[int]:
        return [i for i, (g, _) in self.lights.items() if g == group]

    def turn_on(self, lights: list[int]) -> None:
        for i in lights:
            self.lights[i][1] = True

    def turn_off(self, lights: list[int]) -> None:
        for i in lights:
            self.lights[i][1] = False


class _ActorList(list):
    def filter(self, pattern: str) -> "_ActorList":
        return _ActorList(a for a in self if fnmatch.fnmatch(a.type_id, pattern))


class _World:
    """A freshly loaded world: the spectator, two traffic lights and a sign."""

    def __init__(self, server: "_Server", episode: int, map_name: str) -> None:
        self.server = server
        self.id = episode
        self.map_name = map_name
        self.events: list[tuple[str, str]] = []
        self.actors: dict[int, _Actor] = {}
        self.settings = SimpleNamespace(
            synchronous_mode=False, fixed_delta_seconds=None, substepping=True
        )
        self.weather = SimpleNamespace(
            cloudiness=0.0, fog_density=0.0, sun_altitude_angle=70.0
        )
        self.ticks = 0
        self.light_manager = _LightManager()
        self._spectator = self._add(_Actor(self, 0, "spectator"))
        self._add(_TrafficLight(self, 0))
        self._add(_TrafficLight(self, 0))
        self._add(_Actor(self, 0, "traffic.stop"))

    def _add(self, actor: _Actor) -> _Actor:
        actor.id = self.server.next_id()
        self.actors[actor.id] = actor
        return actor

    def spawn(self, type_id: str, parent: Optional[_Actor] = None) -> _Actor:
        return self._add(_Actor(self, 0, type_id, parent))

    def get_actors(self) -> _ActorList:
        return _ActorList(self.actors.values())

    def lights(self) -> list[_TrafficLight]:
        return [a for a in self.actors.values() if isinstance(a, _TrafficLight)]

    def get_settings(self) -> SimpleNamespace:
        return copy.copy(self.settings)

    def apply_settings(self, settings: SimpleNamespace) -> None:
        self.events.append(("apply_settings", ""))
        self.settings = copy.copy(settings)

    def get_weather(self) -> SimpleNamespace:
        return copy.copy(self.weather)

    def set_weather(self, weather: SimpleNamespace) -> None:
        self.weather = copy.copy(weather)

    def get_spectator(self) -> _Actor:
        return self._spectator

    def get_lightmanager(self) -> _LightManager:
        return self.light_manager

    def reset_all_traffic_lights(self) -> None:
        self.events.append(("reset_all_traffic_lights", ""))

    def tick(self) -> int:
        self.ticks += 1
        return self.ticks

    def get_map(self) -> SimpleNamespace:
        return SimpleNamespace(name=f"Carla/Maps/{self.map_name}")


class _Server:
    """A CARLA client on a server other clients may load worlds on."""

    def __init__(self, maps: tuple[str, ...] = ("Town10HD_Opt", "Town01")) -> None:
        self.maps = maps
        self.loads: list[str] = []
        self.recorder_stops = 0
        self._ids = 0
        self._episode = 0
        self.world = _World(self, self._new_episode(), maps[0])

    def next_id(self) -> int:
        self._ids += 1
        return self._ids

    def _new_episode(self) -> int:
        self._episode += 1
        return self._episode

    def get_available_maps(self) -> list[str]:
        return [f"/Game/Carla/Maps/{name}" for name in self.maps]

    def load_world(self, name: str) -> _World:
        self.loads.append(name)
        self.foreign_load(name)
        return self.world

    def foreign_load(self, name: str) -> None:
        """Another client (or this one) loads *name*: a new episode."""
        self.world = _World(self, self._new_episode(), name)

    def get_world(self) -> _World:
        return self.world

    def stop_recorder(self) -> None:
        self.recorder_stops += 1


def _runner(server: _Server, **kwargs: object) -> ScenarioRunner:
    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        runner = ScenarioRunner(MagicMock(), **kwargs)  # type: ignore[arg-type]
    runner._client = server  # type: ignore[assignment]
    return runner


def _play_a_case(world: _World) -> list[_Actor]:
    """What a case leaves in the world when its own cleanup misses it all."""
    ego = world.spawn("vehicle.lincoln.mkz")
    camera = world.spawn("sensor.camera.rgb", parent=ego)
    collision = world.spawn("sensor.other.collision", parent=ego)
    walker = world.spawn("walker.pedestrian.0001")
    controller = world.spawn("controller.ai.walker", parent=walker)
    prop = world.spawn("static.prop.trafficcone01")
    world.settings.synchronous_mode = True
    world.settings.fixed_delta_seconds = 0.05
    world.weather.cloudiness = 90.0
    world.weather.fog_density = 40.0
    for light in world.lights():
        light.frozen = True
        light.green = 99.0
    world.get_spectator().transform = "behind the ego"
    return [ego, camera, collision, walker, controller, prop]


@pytest.fixture()
def server() -> Iterator[_Server]:
    yield _Server()


# ---------------------------------------------------------------------------
# The runner
# ---------------------------------------------------------------------------


class TestReloadIsTheDefault:
    def test_the_default_reset_loads_the_map_again(self, server: _Server) -> None:
        runner = _runner(server)
        runner.load_map_by_name("Town10HD_Opt")
        _play_a_case(server.world)

        runner.reset_world("Case0")

        assert runner.world_reset == "reload"
        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert runner._baseline is None


class TestSoftResetOnTheSameMap:
    def test_no_reload_and_every_actor_of_the_case_destroyed(
        self, server: _Server
    ) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        world = server.world
        map_actors = set(world.actors)
        left = _play_a_case(world)

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt"]
        assert server.world is world
        assert runner._world is world
        assert set(world.actors) == map_actors
        assert all(actor.id not in world.actors for actor in left)

    def test_sensors_and_controllers_go_before_what_they_are_on(
        self, server: _Server
    ) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        _play_a_case(server.world)

        runner.reset_world("Case0")

        events = server.world.events
        destroyed = [t for kind, t in events if kind == "destroy"]
        # CARLA's order (#2426): the walker's controller is stopped first.
        assert events.index(("stop", "controller.ai.walker")) < events.index(
            ("destroy", "sensor.camera.rgb")
        )
        assert destroyed[:3] == [
            "sensor.camera.rgb",
            "sensor.other.collision",
            "controller.ai.walker",
        ]
        assert destroyed.index("walker.pedestrian.0001") < destroyed.index(
            "vehicle.lincoln.mkz"
        )

    def test_settings_weather_lights_spectator_and_recorder_are_put_back(
        self, server: _Server
    ) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        world = server.world
        _play_a_case(world)

        runner.reset_world("Case0")

        assert world.settings.synchronous_mode is False
        assert world.settings.fixed_delta_seconds is None
        assert world.weather.cloudiness == 0.0
        assert world.weather.fog_density == 0.0
        assert all(not light.frozen for light in world.lights())
        assert all(light.green == 10.0 for light in world.lights())
        assert ("reset_all_traffic_lights", "") in world.events
        assert world.get_spectator().transform == "origin"
        assert server.recorder_stops == 1
        # The settings go last: the world is ticked in step before them.
        assert world.events[-1] == ("apply_settings", "")

    def test_the_lights_red_and_yellow_times_are_put_back(
        self, server: _Server
    ) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        world = server.world
        _play_a_case(world)
        for light in world.lights():
            light.red = 99.0
            light.yellow = 98.0

        runner.reset_world("Case0")

        assert [(light.red, light.yellow) for light in world.lights()] == [
            (2.0, 3.0)
        ] * 2

    def test_a_light_frozen_on_load_is_frozen_again(self, server: _Server) -> None:
        runner = _runner(server, world_reset="soft")
        world = server.load_world("Town10HD_Opt")
        world.lights()[0].frozen = True
        server.loads.clear()
        runner._baseline = capture_baseline(world)  # type: ignore[arg-type]
        for light in world.lights():
            light.frozen = False

        runner.reset_world("Case0")

        assert server.loads == []
        assert [light.frozen for light in world.lights()] == [True, False]

    def test_soft_resets_follow_one_another_with_no_load(self, server: _Server) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")

        for case in range(5):
            _play_a_case(server.world)
            runner.reset_world(f"Case{case}")

        assert server.loads == ["Town10HD_Opt"]
        assert len(server.world.actors) == 4

    def test_a_map_actor_the_baseline_missed_is_kept(self, server: _Server) -> None:
        """A sign the server listed only after the baseline was read is the
        map's, not a run's."""
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        late = server.world._add(_Actor(server.world, 0, "traffic.speed_limit.30"))

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt"]
        assert late.id in server.world.actors

    def test_a_light_the_baseline_missed_reloads(self, server: _Server) -> None:
        """Its timing and frozen state are not known, so a case's freeze of it
        could not be undone: the map is loaded instead."""
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        late = _TrafficLight(server.world, 0)
        late.frozen = True
        server.world._add(late)

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert all(not light.frozen for light in server.world.lights())
        # The reload's baseline lists every light: the next reset is soft.
        runner.reset_world("Case1")
        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]

    def test_the_next_run_sets_up_on_the_soft_reset_world(
        self, server: _Server
    ) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        runner.reset_world("Case0")

        assert runner._world_for_next_run("Case1") is server.world
        assert server.loads == ["Town10HD_Opt"]


class TestTheReloadFallback:
    def test_a_different_map_is_reloaded(self, server: _Server) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        server.foreign_load("Town01")

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert server.world.map_name == "Town10HD_Opt"

    def test_the_same_map_loaded_by_someone_else_is_reloaded(
        self, server: _Server
    ) -> None:
        """Another episode of the same map holds another client's actors."""
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        server.foreign_load("Town10HD_Opt")

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]

    def test_a_failure_during_the_soft_reset_reloads(
        self, server: _Server, caplog: pytest.LogCaptureFixture
    ) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        world = server.world
        _play_a_case(world)

        def broken(weather: object) -> None:
            raise RuntimeError("time-out of 10000ms while waiting for the simulator")

        world.set_weather = broken  # type: ignore[method-assign]

        with caplog.at_level("WARNING", logger="autoware_carla_scenario"):
            runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert server.world is not world
        assert any("soft reset failed" in r.getMessage() for r in caplog.records)
        # The reload read a new baseline: the next reset is soft again.
        runner.reset_world("Case1")
        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]

    def test_an_actor_that_survives_reloads(self, server: _Server) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        stuck = server.world.spawn("vehicle.tesla.model3")
        stuck.stuck = True

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert stuck.id not in server.world.actors

    def test_a_map_actor_gone_reloads(self, server: _Server) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        light = server.world.lights()[0]
        del server.world.actors[light.id]

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]

    def test_an_unreadable_baseline_reloads(self, server: _Server) -> None:
        with patch(
            "autoware_carla_scenario.scenario_runner.capture_baseline",
            side_effect=RuntimeError("no"),
        ):
            runner = _runner(server, world_reset="soft")
            runner.load_map_by_name("Town10HD_Opt")
        assert runner._baseline is None

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert runner._baseline is not None

    def test_an_unknown_episode_is_not_blamed_on_another_client(
        self, server: _Server, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No baseline episode (``world.id`` unreadable) is not another
        client's load (#2621)."""
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        assert runner._baseline is not None
        runner._baseline.episode = None

        with caplog.at_level("WARNING", logger="autoware_carla_scenario"):
            runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        messages = [r.getMessage() for r in caplog.records]
        assert any("episode could not be read" in m for m in messages)
        assert not any("another client" in m for m in messages)

    def test_a_failed_reload_leaves_no_baseline(self, server: _Server) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        server.foreign_load("Town01")
        server.load_world = MagicMock(side_effect=RuntimeError("std::exception"))  # type: ignore[method-assign]

        runner.reset_world("Case0")

        assert runner._baseline is None

    @pytest.mark.parametrize(
        ("reload_every", "expected_loads"),
        [(0, 0), (1, 6), (2, 3), (3, 2)],
    )
    def test_reload_every(
        self, server: _Server, reload_every: int, expected_loads: int
    ) -> None:
        runner = _runner(server, world_reset="soft", reload_every=reload_every)
        runner.load_map_by_name("Town10HD_Opt")

        for case in range(6):
            _play_a_case(server.world)
            runner.reset_world(f"Case{case}")

        assert len(server.loads) == 1 + expected_loads
        assert len(server.world.actors) == 4

    def test_a_reload_reads_the_baseline_once_on_the_ticked_world(
        self, server: _Server
    ) -> None:
        """The reload of a runner that loaded a map reads its baseline after
        ticking the fresh world, and only then: not also as the map loads,
        a full read thrown away (#2200)."""
        from autoware_carla_scenario import scenario_runner

        runner = _runner(server, world_reset="soft", reload_every=1)
        read: list[tuple[str, int]] = []
        real = scenario_runner.capture_baseline

        def counted(world: _World) -> object:
            read.append((world.map_name, world.ticks))
            return real(world)  # type: ignore[arg-type]

        with patch.object(scenario_runner, "capture_baseline", counted):
            runner.load_map_by_name("Town10HD_Opt")
            # load_map_by_name, called by itself, reads it as it loads.
            assert read == [("Town10HD_Opt", 0)]
            read.clear()

            runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert read == [("Town10HD_Opt", 1)]
        assert runner._baseline is not None

    def test_a_case_that_switched_the_lights_reloads(self, server: _Server) -> None:
        """The day/night cycle and the lights cannot be put back (#2849)."""
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        world = server.world
        _play_a_case(world)
        EnvironmentAction(street_lights="off").execute(world)  # type: ignore[arg-type]
        assert world.light_manager.day_night_cycle is False

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]
        assert server.world is not world
        assert runner._world is server.world
        assert server.world.light_manager.day_night_cycle is True
        # The next case leaves the lights alone: the reset is soft again.
        _play_a_case(server.world)
        runner.reset_world("Case1")
        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]

    def test_a_case_that_left_the_lights_soft_resets(self, server: _Server) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        world = server.world
        EnvironmentAction(cloudiness=50.0).execute(world)  # type: ignore[arg-type]

        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt"]
        assert server.world is world

    def test_a_runner_that_loaded_no_map_reloads_first_then_soft_resets(
        self, server: _Server
    ) -> None:
        runner = _runner(server, world_reset="soft")

        runner.reset_world("Case0")
        runner.reset_world("Case1")

        assert server.loads == ["Town10HD_Opt"]


class TestAFailedReset:
    """A reset whose load fails (#2243): logged and swallowed by default, and
    raised with ``strict`` -- which the queue uses, so that the next case does
    not run on the world the last one left."""

    def test_the_default_reset_logs_and_swallows_the_failure(
        self, server: _Server, caplog: pytest.LogCaptureFixture
    ) -> None:
        runner = _runner(server, world_reset="soft")
        runner.load_map_by_name("Town10HD_Opt")
        server.foreign_load("Town01")
        server.load_world = MagicMock(side_effect=RuntimeError("std::exception"))  # type: ignore[method-assign]

        with caplog.at_level("WARNING", logger="autoware_carla_scenario"):
            runner.reset_world("Case0")

        assert runner._baseline is None
        failures = [
            r for r in caplog.records if "Reloading the map failed" in r.getMessage()
        ]
        assert len(failures) == 1
        (record,) = failures
        assert record.levelname == "WARNING"
        assert "[Case0]" in record.getMessage()
        # The swallowed error is in the log, with its traceback.
        assert record.exc_info is not None
        assert isinstance(record.exc_info[1], RuntimeError)
        assert "std::exception" in str(record.exc_info[1])

    @pytest.mark.parametrize("world_reset", ["reload", "soft"])
    def test_a_strict_reset_raises_once_it_has_dropped_the_baseline(
        self, server: _Server, world_reset: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        runner = _runner(server, world_reset=world_reset)
        runner.load_map_by_name("Town10HD_Opt")
        # The soft reset cannot run on another episode: the load is the
        # fallback, and it fails.
        server.foreign_load("Town01")
        server.load_world = MagicMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("time-out of 10000ms")
        )

        with (
            caplog.at_level("WARNING", logger="autoware_carla_scenario"),
            pytest.raises(RuntimeError, match="time-out"),
        ):
            runner.reset_world("Case0", strict=True)

        assert runner._baseline is None
        assert any("Reloading the map failed" in r.getMessage() for r in caplog.records)

    def _queue(
        self, server: _Server, tmp_path: Path, *, retries: int
    ) -> tuple[ScenarioQueue, list[float]]:
        """A queue on a real runner (its own _reload_world) on *server*,
        whose runs record the cloudiness of the world they start on and then
        leave it cloudy, as a case's weather does."""
        runner = _runner(server)
        runner.load_map_by_name("Town10HD_Opt")
        cloudiness: list[float] = []

        def run_scenario(scenario: object, **_: object) -> object:
            from autoware_carla_scenario import ScenarioResult

            cloudiness.append(server.world.weather.cloudiness)
            _play_a_case(server.world)
            return ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0)

        runner.run_scenario = run_scenario  # type: ignore[method-assign,assignment]
        queue = ScenarioQueue(
            server=MagicMock(),
            output_dir=tmp_path,
            cooldown_max_retries=retries,
        )
        queue._runner = runner
        for _ in range(2):
            queue.add(MagicMock())
        return queue, cloudiness

    def test_a_failed_load_before_a_case_is_retried_on_a_reloaded_world(
        self, server: _Server, tmp_path: Path
    ) -> None:
        queue, cloudiness = self._queue(server, tmp_path, retries=1)
        real_load = server.load_world
        outcomes = [RuntimeError("time-out of 10000ms")]

        def load_world(name: str) -> _World:
            if outcomes:
                raise outcomes.pop(0)
            return real_load(name)

        server.load_world = load_world  # type: ignore[method-assign]

        results = queue.run_all(continue_on_error=True)

        assert [r.passed for r in results] == [True, True]
        assert queue.errored_indices() == []
        # The second case ran once, on the world its retry reloaded.
        assert cloudiness == [0.0, 0.0]
        assert server.loads == ["Town10HD_Opt", "Town10HD_Opt"]

    def test_a_case_whose_world_never_reloads_errors_rather_than_runs(
        self, server: _Server, tmp_path: Path
    ) -> None:
        queue, cloudiness = self._queue(server, tmp_path, retries=1)
        server.load_world = MagicMock(  # type: ignore[method-assign]
            side_effect=RuntimeError("time-out of 10000ms")
        )

        results = queue.run_all(continue_on_error=True)

        assert [r.passed for r in results] == [True, False]
        assert queue.errored_indices() == [1]
        assert "time-out" in results[1].message
        # Never run on the cloudy world the first case left.
        assert cloudiness == [0.0]
        assert server.load_world.call_count == 2


# ---------------------------------------------------------------------------
# The soft reset itself
# ---------------------------------------------------------------------------


def test_the_soft_reset_refuses_another_episode(server: _Server) -> None:
    baseline = capture_baseline(server.world)  # type: ignore[arg-type]
    server.foreign_load("Town10HD_Opt")

    with pytest.raises(RuntimeError, match="not the episode"):
        soft_reset_world(server, server.world, baseline)  # type: ignore[arg-type]


def test_the_soft_reset_refuses_switched_lights_before_changing_anything(
    server: _Server,
) -> None:
    world = server.world
    baseline = capture_baseline(world)  # type: ignore[arg-type]
    left = _play_a_case(world)
    EnvironmentAction(building_lights="on").execute(world)  # type: ignore[arg-type]
    assert lights_switched(world.id)

    with pytest.raises(RuntimeError, match="street or building lights"):
        soft_reset_world(server, world, baseline)  # type: ignore[arg-type]
    # The map is loaded instead: nothing was destroyed on the way.
    assert all(actor.id in world.actors for actor in left)


def test_only_the_episode_whose_lights_were_switched_is_refused(
    server: _Server,
) -> None:
    note_lights_switched(server.world.id)
    server.foreign_load("Town10HD_Opt")
    world = server.world
    baseline = capture_baseline(world)  # type: ignore[arg-type]
    assert not lights_switched(world.id) and not lights_switched(None)

    assert soft_reset_world(server, world, baseline) == 0  # type: ignore[arg-type]


def test_two_servers_switched_lights_are_both_refused() -> None:
    """Two runners in one process, each on its own server: a note for one
    episode does not erase the other's."""
    first, second = _Server(), _Server()
    second.foreign_load("Town10HD_Opt")  # another episode id than first's
    assert first.world.id != second.world.id
    baselines = [capture_baseline(s.world) for s in (first, second)]  # type: ignore[arg-type]
    EnvironmentAction(street_lights="off").execute(first.world)  # type: ignore[arg-type]
    EnvironmentAction(building_lights="on").execute(second.world)  # type: ignore[arg-type]

    for server, baseline in zip((first, second), baselines):
        assert lights_switched(server.world.id)
        with pytest.raises(RuntimeError, match="street or building lights"):
            soft_reset_world(server, server.world, baseline)  # type: ignore[arg-type]


def test_the_soft_reset_counts_what_it_destroyed(server: _Server) -> None:
    baseline = capture_baseline(server.world)  # type: ignore[arg-type]
    _play_a_case(server.world)

    assert soft_reset_world(server, server.world, baseline) == 6  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize("strategy", RESET_STRATEGIES)
    def test_both_strategies_are_accepted(self, strategy: str) -> None:
        check_world_reset(strategy, 0)

    def test_an_unknown_strategy_is_refused_by_the_runner(self) -> None:
        with pytest.raises(ValueError, match="world_reset must be one of"):
            _runner(_Server(), world_reset="hard")

    def test_a_negative_reload_every_is_refused_by_the_runner(self) -> None:
        with pytest.raises(ValueError, match="reload_every must be >= 0"):
            _runner(_Server(), world_reset="soft", reload_every=-1)

    @pytest.mark.parametrize("reload_every", [2.5, True, float("nan"), "3", None])
    def test_a_reload_every_that_is_no_whole_number_is_refused(
        self, reload_every: object
    ) -> None:
        """The only check on the Python API: 2.5 would act as 3, True as 1 and
        NaN never reload (#2621)."""
        with pytest.raises(ValueError, match="reload_every must be"):
            check_world_reset("soft", reload_every)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reload_every must be"):
            _runner(_Server(), world_reset="soft", reload_every=reload_every)
        with pytest.raises(ValueError, match="reload_every must be"):
            ScenarioQueue(reload_every=reload_every)  # type: ignore[arg-type]

    def test_a_whole_float_reload_every_is_accepted(self) -> None:
        check_world_reset("soft", 2.0)  # type: ignore[arg-type]

    def test_the_queue_refuses_before_carla_starts(self) -> None:
        with pytest.raises(ValueError, match="world_reset must be one of"):
            ScenarioQueue(world_reset="Soft")
        with pytest.raises(ValueError, match="reload_every must be >= 0"):
            ScenarioQueue(reload_every=-2)

    def test_the_queue_hands_the_strategy_to_its_runner(self) -> None:
        with (
            patch("autoware_carla_scenario.scenario_queue.CarlaServerManager"),
            patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner,
        ):
            queue = ScenarioQueue(
                map_name="Town10HD_Opt", world_reset="soft", reload_every=4
            )
            queue.start()

        assert runner.call_args.kwargs["world_reset"] == "soft"
        assert runner.call_args.kwargs["reload_every"] == 4


class TestTheConfig:
    def test_server_config_defaults_to_reload(self) -> None:
        config = ServerConfig()
        assert config.world_reset == "reload"
        assert config.reload_every == 0

    def _composed(self, overrides: list[str]):
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(config_dir=str(_CONF.resolve()), version_base=None):
            return compose(config_name="config", overrides=overrides)

    def test_the_shipped_server_config_matches_the_defaults(self) -> None:
        from autoware_carla_scenario.examples.run import world_reset_settings

        cfg = self._composed([])
        assert cfg.server.world_reset == ServerConfig.world_reset
        assert cfg.server.reload_every == ServerConfig.reload_every
        assert world_reset_settings(cfg) == ("reload", 0)

    def test_soft_is_read_from_the_command_line(self) -> None:
        from autoware_carla_scenario.examples.run import world_reset_settings

        cfg = self._composed(["server.world_reset=soft", "server.reload_every=10"])
        assert world_reset_settings(cfg) == ("soft", 10)

    @pytest.mark.parametrize(
        ("override", "message"),
        [
            ("server.world_reset=fast", "server.world_reset must be one of"),
            ("server.reload_every=-1", "server.reload_every must be >= 0"),
        ],
    )
    def test_a_bad_value_is_refused_naming_its_key(
        self, override: str, message: str
    ) -> None:
        from autoware_carla_scenario.examples.run import world_reset_settings

        cfg = self._composed([override])
        with pytest.raises(ValueError, match=message):
            world_reset_settings(cfg)

    def test_a_config_without_the_keys_reloads(self) -> None:
        from omegaconf import OmegaConf

        from autoware_carla_scenario.examples.run import world_reset_settings

        cfg = OmegaConf.create({"server": {"host": "localhost"}})
        assert world_reset_settings(cfg) == ("reload", 0)
