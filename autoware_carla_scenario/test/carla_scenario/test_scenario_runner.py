"""Unit tests for ScenarioRunner's tick pacing."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from autoware_carla_scenario import ScenarioRunner
from autoware_carla_scenario.constants import FIXED_DELTA_SECONDS
from autoware_carla_scenario.scenario_runner import (
    _destroy_all_dynamic_actors,
    _ScenarioClock,
    check_max_tick_rate,
)


def _make_runner(max_tick_rate_hz: float | None) -> ScenarioRunner:
    """Build a runner without touching CARLA."""
    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        return ScenarioRunner(MagicMock(), max_tick_rate_hz=max_tick_rate_hz)


def _mock_scenario() -> MagicMock:
    """A stand-in scenario, built with no ``environment.rules``: the runner
    follows the rules a scenario was built with (#1936), which a bare
    ``MagicMock`` would hand it as mocks."""
    scenario = MagicMock()
    scenario._weather_rules_default = None
    scenario._weather_rules_vehicles = []
    return scenario


class _FakeClock:
    """A clock the test moves by hand, and the sleeps taken from it."""

    def __init__(self, now: float = 100.0) -> None:
        self.now = now
        self.slept: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


class _FakeWorld:
    """A world whose simulated clock the test advances by hand."""

    def __init__(self, simulated_now: float = 0.0) -> None:
        self.simulated_now = simulated_now

    def tick(self, ticks: int = 1) -> None:
        """Advance simulated time by *ticks* of ``fixed_delta_seconds``."""
        self.simulated_now += ticks * FIXED_DELTA_SECONDS

    def get_snapshot(self) -> MagicMock:
        snapshot = MagicMock()
        snapshot.timestamp.elapsed_seconds = self.simulated_now
        return snapshot


class TestScenarioClock:
    """A scenario is measured on the world's clock, not on the machine's.

    The loop steps the world as fast as the slowest client allows, so how much
    simulated time fits into a second of real time is a property of the host.
    Reading a scenario's durations off the wall clock would make the same
    scenario fire its triggers in different places on a fast machine and a slow
    one -- exactly the determinism synchronous mode exists to provide.
    """

    def test_it_starts_at_zero_however_long_the_world_has_been_up(self):
        """Init ticks the world before the run, and must not count against it."""
        world = _FakeWorld(simulated_now=1234.5)

        assert _ScenarioClock(world).simulated == 0.0

    def test_it_advances_by_one_fixed_delta_per_tick(self):
        world = _FakeWorld(simulated_now=1234.5)
        clock = _ScenarioClock(world)

        world.tick()
        assert clock.simulated == pytest.approx(FIXED_DELTA_SECONDS)

        world.tick(3)
        assert clock.simulated == pytest.approx(4 * FIXED_DELTA_SECONDS)

    def test_real_time_passing_does_not_move_it(self):
        """The whole point: twenty ticks are one second on every host.

        Whether those twenty ticks took a tenth of a real second on an idle
        machine or ten real seconds with an autonomy stack attached, the
        scenario is one second further along.
        """
        world = _FakeWorld()
        wall = _FakeClock()

        with patch(
            "autoware_carla_scenario.scenario_runner.time.monotonic", wall.monotonic
        ):
            clock = _ScenarioClock(world)
            world.tick(20)
            wall.now += 10.0

            assert clock.simulated == pytest.approx(1.0)

    def test_a_stalled_world_stops_the_clock(self):
        """A consequence worth stating: no ticks, no time.

        A run whose simulator has stopped is not protected by this clock at
        all.  That is the CARLA client's RPC timeout and the sweeper's
        ``job_timeout_seconds``, which are about the machine rather than about
        the scenario.
        """
        world = _FakeWorld()
        wall = _FakeClock()

        with patch(
            "autoware_carla_scenario.scenario_runner.time.monotonic", wall.monotonic
        ):
            clock = _ScenarioClock(world)
            wall.now += 90.0

            assert clock.simulated == 0.0


class TestTickPacing:
    """The runner steps the world no faster than the slowest client can read it.

    Whoever ticks the world decides what every other client sees: one that
    cannot service every tick sees the simulation jump rather than step, and
    reads its own missing samples as sensor dropouts.
    """

    @staticmethod
    def _pace(runner: ScenarioRunner, clock: _FakeClock, times: int) -> None:
        with (
            patch(
                "autoware_carla_scenario.scenario_runner.time.monotonic",
                clock.monotonic,
            ),
            patch("autoware_carla_scenario.scenario_runner.time.sleep", clock.sleep),
        ):
            for _ in range(times):
                runner._pace_tick()

    def test_uncapped_never_sleeps(self):
        clock = _FakeClock()
        self._pace(_make_runner(None), clock, times=3)
        assert clock.slept == []

    def test_capped_sleeps_out_the_rest_of_the_slot(self):
        clock = _FakeClock()
        # The first tick starts the schedule, so only the ones after it wait.
        self._pace(_make_runner(5.0), clock, times=3)
        assert clock.slept == pytest.approx([0.2, 0.2])

    def test_an_overrunning_tick_does_not_push_the_next_one_back(self):
        # A tick that takes longer than its slot has already spent the budget:
        # the one after it is due immediately, and the schedule restarts from
        # now rather than firing a burst to catch up.
        runner = _make_runner(5.0)
        clock = _FakeClock()
        self._pace(runner, clock, times=1)
        clock.now += 0.5
        self._pace(runner, clock, times=1)
        assert clock.slept == []
        self._pace(runner, clock, times=1)
        assert clock.slept == pytest.approx([0.2])

    def test_an_overrunning_tick_pushes_the_later_ones_back(self):
        # The schedule re-anchors on the late tick, as _pace_tick's docstring
        # says (#2747): at 10 Hz, a third tick taking 0.25 s gives ticks at
        # 0, 0.1, 0.2, 0.45, 0.55 -- not back on the 0.1 s grid.
        runner = _make_runner(10.0)
        clock = _FakeClock(now=0.0)
        sent: list[float] = []
        for took in (0.0, 0.0, 0.25, 0.0, 0.0):
            self._pace(runner, clock, times=1)
            sent.append(clock.now)
            clock.now += took
        assert sent == pytest.approx([0.0, 0.1, 0.2, 0.45, 0.55])

    @pytest.mark.parametrize("rate", [1e-10, 9.99e-10, 5e-324])
    def test_a_rate_whose_interval_cannot_be_slept_is_refused(self, rate: float):
        # time.sleep() raises an OverflowError for a wait past about 9.2e9 s
        # (and for 1 / 5e-324, which is inf): at the second tick, after the
        # ego spawned.  Refused when the runner is made instead.
        with pytest.raises(ValueError, match=r"^max_tick_rate_hz must be at least"):
            _make_runner(rate)

    @pytest.mark.parametrize("rate", [1e-9, 1e-6, 1e6])
    def test_a_slow_or_fast_rate_that_can_be_slept_is_kept(self, rate: float):
        clock = _FakeClock()
        self._pace(_make_runner(rate), clock, times=2)
        assert clock.slept == pytest.approx([1.0 / rate])

    def test_the_queue_refuses_such_a_rate_before_anything_starts(self):
        from autoware_carla_scenario import ScenarioQueue

        with pytest.raises(ValueError, match=r"^max_tick_rate_hz must be at least"):
            ScenarioQueue(max_tick_rate_hz=1e-10)

    @pytest.mark.parametrize(
        "rate",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "20",
            pytest.param(10**400, id="10**400"),
        ],
    )
    def test_a_rate_that_is_not_a_finite_number_is_refused(self, rate: Any):
        # NaN and +-inf ran uncapped and True at 1 Hz (#3660).
        with pytest.raises(ValueError, match=r"^max_tick_rate_hz must be"):
            check_max_tick_rate(rate)
        with pytest.raises(ValueError, match=r"^max_tick_rate_hz must be"):
            _make_runner(rate)

    @pytest.mark.parametrize("rate", [float("nan"), float("inf"), True, "20"])
    def test_the_queue_refuses_a_rate_that_is_not_a_finite_number(self, rate: Any):
        from autoware_carla_scenario import ScenarioQueue

        with pytest.raises(ValueError, match=r"^max_tick_rate_hz must be"):
            ScenarioQueue(max_tick_rate_hz=rate)

    @pytest.mark.parametrize(
        ("rate", "checked"),
        [(None, None), (0, 0.0), (-5, -5.0), (20, 20.0), (1e-9, 1e-9)],
    )
    def test_none_a_rate_of_zero_or_less_and_a_valid_rate_are_kept(
        self, rate: Any, checked: float | None
    ):
        assert check_max_tick_rate(rate) == checked

    @pytest.mark.parametrize("rate", [None, 0, -5.0])
    def test_none_or_a_rate_of_zero_or_less_leaves_the_run_uncapped(self, rate: Any):
        clock = _FakeClock()
        self._pace(_make_runner(rate), clock, times=3)
        assert clock.slept == []

    def test_an_int_rate_paces_as_its_float(self):
        clock = _FakeClock()
        self._pace(_make_runner(20), clock, times=2)
        assert clock.slept == pytest.approx([0.05])


class _FakeActor:
    """The parts of a CARLA actor the cleanup looks at."""

    def __init__(
        self,
        actor_id: int,
        role_name: str = "",
        parent=None,
        type_id: str = "vehicle.tesla.model3",
        events: list | None = None,
    ) -> None:
        self.id = actor_id
        self.type_id = type_id
        self.attributes = {"role_name": role_name} if role_name else {}
        self.parent = parent
        self.destroyed = False
        #: What happened to the actors of one world, in order.
        self.events = events if events is not None else []

    def as_walker_ai_controller(self) -> MagicMock:
        # Like typesafe_carla's plain Actor: no stop() without the conversion.
        assert self.type_id.startswith("controller.ai.walker")
        controller = MagicMock()
        controller.stop.side_effect = lambda: self.events.append(("stop", self.type_id))
        return controller

    def destroy(self) -> None:
        self.destroyed = True
        self.events.append(("destroy", self.type_id))


class _FakeActorList:
    """``world.get_actors()``: a list that filters by type wildcard.

    An unknown pattern is empty rather than an error, because the real
    ``ActorList`` answers every wildcard: a test that has no walkers should
    read as a world with no walkers, not as one that has never heard of them.
    """

    def __init__(
        self,
        vehicles: list,
        sensors: list,
        walkers: list | None = None,
        controllers: list | None = None,
    ) -> None:
        self._by_kind = {
            "vehicle.*": vehicles,
            "sensor.*": sensors,
            "walker.*": walkers or [],
            "controller.*": controllers or [],
        }

    def filter(self, pattern: str) -> list:
        return list(self._by_kind.get(pattern, []))


class TestCleanupExemption:
    """A run may start beside an ego the scenario does not own."""

    @staticmethod
    def _world(vehicles: list, sensors: list, walkers: list | None = None) -> MagicMock:
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList(
            vehicles, sensors, walkers=walkers
        )
        return world

    def test_leftovers_are_destroyed(self):
        leftover = _FakeActor(1, "npc1")
        sensor = _FakeActor(2, parent=leftover)
        _destroy_all_dynamic_actors(self._world([leftover], [sensor]), "S")
        assert leftover.destroyed
        assert sensor.destroyed

    def test_a_leftover_walker_is_destroyed_too(self):
        """A queue runs several scenarios against one world.

        A pedestrian left standing from the last one is a pedestrian the next
        one did not put there, and nothing in the next scenario would explain
        why the ego stopped for it.
        """
        walker = _FakeActor(1, "walker1")
        _destroy_all_dynamic_actors(self._world([], [], walkers=[walker]), "S")
        assert walker.destroyed

    def test_a_leftover_walker_controller_is_destroyed_too(self):
        # The runner forgets the walker AI's controllers without destroying
        # them (#1982): this sweep, at the start of the next run, does.
        walker = _FakeActor(1, "walker1")
        controller = _FakeActor(2, parent=walker)
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList(
            [], [], walkers=[walker], controllers=[controller]
        )
        _destroy_all_dynamic_actors(world, "S")
        assert controller.destroyed

    def test_walker_controllers_are_stopped_and_destroyed_before_their_walkers(
        self,
    ):
        # CARLA's order (#2426): controller.stop(), destroy the controller,
        # then the walker; sensors and controllers before what they are on,
        # as the soft reset destroys.
        events: list = []
        car = _FakeActor(1, "npc1", events=events)
        camera = _FakeActor(2, parent=car, type_id="sensor.camera.rgb", events=events)
        walker = _FakeActor(
            3, "walker1", type_id="walker.pedestrian.0001", events=events
        )
        controller = _FakeActor(
            4, parent=walker, type_id="controller.ai.walker", events=events
        )
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList(
            [car], [camera], walkers=[walker], controllers=[controller]
        )
        _destroy_all_dynamic_actors(world, "S")
        assert events == [
            ("stop", "controller.ai.walker"),
            ("destroy", "sensor.camera.rgb"),
            ("destroy", "controller.ai.walker"),
            ("destroy", "walker.pedestrian.0001"),
            ("destroy", "vehicle.tesla.model3"),
        ]

    def test_a_controller_already_gone_does_not_stop_the_sweep(self):
        walker = _FakeActor(1, "walker1", type_id="walker.pedestrian.0001")
        controller = _FakeActor(2, parent=walker, type_id="controller.ai.walker")
        controller.as_walker_ai_controller = MagicMock(  # type: ignore[method-assign]
            return_value=MagicMock(
                stop=MagicMock(side_effect=RuntimeError("actor not found"))
            )
        )
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList(
            [], [], walkers=[walker], controllers=[controller]
        )
        _destroy_all_dynamic_actors(world, "S")
        assert controller.destroyed
        assert walker.destroyed

    def test_a_kept_ego_survives_with_its_sensors(self):
        # The interface node spawns this ego and drives it; destroying it would
        # leave the run polling for an actor that is never coming back.
        ego = _FakeActor(1, "Ego")
        lidar = _FakeActor(2, parent=ego)
        other = _FakeActor(3, "npc1")
        _destroy_all_dynamic_actors(
            self._world([ego, other], [lidar]), "S", keep_role_names=frozenset({"Ego"})
        )
        assert not ego.destroyed
        assert not lidar.destroyed
        assert other.destroyed


class _FakeEgo:
    """An ego that becomes ready after a given number of ticks."""

    attaches_to_existing_actor = True
    carried_actor_ids: frozenset[int] = frozenset()
    actor = None

    def __init__(self, ready_after: int, gives_up_after: int | None = None) -> None:
        self._ready_after = ready_after
        self._gives_up_after = gives_up_after
        self.ticks = 0

    @property
    def is_initialized(self) -> bool:
        return self.ticks >= self._ready_after

    @property
    def termination_requested(self) -> bool:
        return self._gives_up_after is not None and self.ticks >= self._gives_up_after

    def on_tick(self, world, elapsed) -> None:
        del world, elapsed
        self.ticks += 1


class TestWaitForEgo:
    """The scenario is judged only once its ego can act on it."""

    def test_an_ego_that_is_ready_is_not_waited_for(self):
        runner = _make_runner(None)
        world = MagicMock()
        runner._wait_for_ego(world, _FakeEgo(ready_after=0), "S")
        world.tick.assert_not_called()

    def test_the_world_ticks_until_the_ego_is_ready(self):
        # Autoware only makes progress while simulation time advances, so the
        # wait has to tick rather than sleep.
        runner = _make_runner(None)
        world = MagicMock()
        ego = _FakeEgo(ready_after=3)
        runner._wait_for_ego(world, ego, "S")
        assert world.tick.call_count == 3
        assert ego.is_initialized

    def test_an_ego_that_gives_up_ends_the_wait(self):
        runner = _make_runner(None)
        world = MagicMock()
        ego = _FakeEgo(ready_after=100, gives_up_after=2)
        runner._wait_for_ego(world, ego, "S")
        assert world.tick.call_count == 2
        assert not ego.is_initialized


class TestInitPhaseOrdering:
    """Init actions run before the ego is asked to start, and before the clock.

    The order is what makes the phase useful: an ego that plans its own route
    is handed its mission by an init action, and the runner then asks it to
    start and waits for it to be ready.  Registering the hand-over on the tick
    loop instead could never work -- the loop begins after that wait, and the
    wait is for a stack that has not been told where to go.
    """

    def test_init_runs_before_on_scenario_start_and_the_wait(self):
        import typesafe_carla.carla as carla

        from autoware_carla_scenario import BaseScenario, EgoConfig, SpawnTransform

        order: list[str] = []

        class _Scenario(BaseScenario):
            def setup(self) -> None:
                self.register_init(lambda _w: order.append("init"))

            def is_done(self) -> bool:
                return True

        scenario = _Scenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0, y=0, z=0))
                )
            )
        )
        scenario.setup()

        ego = _FakeEgo(ready_after=1)
        ego.on_scenario_start = lambda _w: order.append("on_scenario_start")  # type: ignore[method-assign]

        world = MagicMock()
        scenario.run_init(world)
        ego.on_scenario_start(world)
        _make_runner(None)._wait_for_ego(world, ego, "S")

        assert order == ["init", "on_scenario_start"]


class _SnapshotLight:
    """A traffic light whose ``is_frozen()`` reads as CARLA's client reads it.

    ``freeze()`` reaches the server at once, but ``is_frozen()`` answers from
    the snapshot the last tick sent, so a freeze reads only after a tick.  Only
    the freeze is modelled; ``set_state()`` is accepted and ignored.
    """

    type_id = "traffic.traffic_light"

    def __init__(self) -> None:
        self.frozen = False  # on the server
        self._seen = False  # in the client's snapshot

    def set_state(self, state: object) -> None:
        del state

    def freeze(self, frozen: bool) -> None:
        self.frozen = frozen

    def is_frozen(self) -> bool:
        return self._seen

    def snapshot(self) -> None:
        self._seen = self.frozen


class _SnapshotWorld:
    """A world of traffic lights whose tick refreshes what the client reads."""

    def __init__(self, lights: list[_SnapshotLight]) -> None:
        self.lights = lights
        self.ticks = 0

    def get_actors(self) -> "_LightList":
        return _LightList(self.lights)

    def tick(self) -> int:
        self.ticks += 1
        for light in self.lights:
            light.snapshot()
        return self.ticks


class _LightList:
    def __init__(self, lights: list[_SnapshotLight]) -> None:
        self._lights = lights

    def filter(self, pattern: str) -> list:
        return list(self._lights) if pattern.startswith("traffic.traffic_light") else []


class TestTheEgoStartsOnTheInitPhasesWorld:
    """The runner ticks after the init actions, before the ego is started.

    A client reads ``is_frozen()`` from the last tick, so an ego started on
    the init actions' own tick reads every light they froze as running.  The
    policy run-up then froze those lights as its own and thawed them on
    arrival: CARLA's cycle turned the scenario's red lights yellow mid-run.
    """

    _LIGHTS = 3

    def _start(self, runner: ScenarioRunner, tmp_path) -> tuple[list[str], list]:
        """Run a scenario up to ``ego.on_scenario_start``, through run_scenario.

        Returns what happened, in order (``init``, ``tick``, ``start``), and the
        lights the policy run-up, started there, would take over as its own.
        """
        from autoware_carla_scenario.entity._policy_warmup import PolicyWarmup

        world = _SnapshotWorld([_SnapshotLight() for _ in range(self._LIGHTS)])
        calls: list[str] = []
        taken: list = []

        def tick(*_a, **_k) -> int:
            calls.append("tick")
            return _SnapshotWorld.tick(world)

        def run_init(w) -> None:
            # What TrafficSignalAction(Red, ALL) does: freeze every light.
            for light in w.get_actors().filter("traffic.traffic_light*"):
                light.freeze(True)
            calls.append("init")

        def on_scenario_start(w) -> None:
            calls.append("start")
            # What CarlaDriverEntity does there with warmup_s > 0.
            taken.extend(PolicyWarmup._freeze_lights(w))
            raise _Stop

        world_mock = MagicMock()
        world_mock.get_actors.side_effect = world.get_actors
        world_mock.tick.side_effect = tick
        runner.output_dir = tmp_path
        runner._world = world_mock
        runner._pace_tick = lambda: None  # type: ignore[method-assign]

        scenario = _mock_scenario()
        scenario.STABILIZE_TICKS = 2
        scenario.run_init.side_effect = run_init
        ego = scenario.create_ego.return_value
        ego.spawn.return_value.id = 1
        ego.on_scenario_start.side_effect = on_scenario_start

        with patch("autoware_carla_scenario.scenario_runner.prepare_measures"):
            with pytest.raises(_Stop):
                runner.run_scenario(scenario, reset_world=False)
        return calls, taken

    def test_the_world_ticks_between_the_init_actions_and_the_egos_start(
        self, tmp_path
    ):
        calls, _ = self._start(_make_runner(None), tmp_path)
        assert calls[calls.index("init") :] == ["init", "tick", "start"]

    def test_the_run_up_takes_over_no_light_the_init_phase_froze(self, tmp_path):
        _, taken = self._start(_make_runner(None), tmp_path)
        assert taken == []

    def test_without_that_tick_the_run_up_takes_them_all_over(self, tmp_path):
        """The fault the tick prevents, through the same run: an ego started on
        the init actions' own tick reads their lights as running."""
        runner = _make_runner(None)
        runner._run_init = lambda w, s: s.run_init(w)  # type: ignore[method-assign]
        calls, taken = self._start(runner, tmp_path)
        assert calls[calls.index("init") :] == ["init", "start"]
        assert len(taken) == self._LIGHTS


class TestNothingMovesDuringInit:
    """The clock ticks through init, but no vehicle does anything with it.

    Simulation time has to advance -- a stack localizes, routes and engages
    only while it does, and its sensors only publish then -- so the phase
    cannot be a pause.  What must not happen is a vehicle using that time: an
    ego that engages partway through the wait, or a car rolling down a slope,
    would both have moved before the run started measuring anything.
    """

    @staticmethod
    def _vehicle() -> MagicMock:
        actor = MagicMock()
        actor.attributes = {"role_name": "npc1"}
        return actor

    def _world(self, vehicles: list) -> MagicMock:
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList(vehicles, [])
        return world

    def test_the_wait_holds_every_vehicle(self):
        vehicle = self._vehicle()
        world = self._world([vehicle])
        runner = ScenarioRunner.__new__(ScenarioRunner)
        runner._pace_tick = lambda: None  # type: ignore[method-assign]

        ego = _FakeEgo(ready_after=3)
        runner._wait_for_ego(world, ego, "S")

        assert vehicle.apply_control.call_count == 3
        held = vehicle.apply_control.call_args[0][0]
        assert held.hand_brake is True
        assert held.brake == 1.0
        assert held.throttle == 0.0

    def test_the_hold_comes_off_again(self):
        vehicle = self._vehicle()
        world = self._world([vehicle])

        ScenarioRunner._release_vehicles(world)

        released = vehicle.apply_control.call_args[0][0]
        assert released.hand_brake is False
        assert released.brake == 0.0


def test_the_init_hold_spares_an_ego_that_is_moving_itself():
    from autoware_carla_scenario.utils.vehicles import hold_vehicles_still

    ego, other = MagicMock(id=1), MagicMock(id=2)
    world = MagicMock()
    world.get_actors.return_value.filter.return_value = [ego, other]
    hold_vehicles_still(world, spare={ego.id})
    ego.apply_control.assert_not_called()
    other.apply_control.assert_called_once()


def test_the_release_is_not_the_default_control():
    """CARLA's client drops a control equal to the last one sent through the same
    handle, and a fresh handle's last is the default: a release equal to the
    default never reaches the vehicle."""
    from autoware_carla_scenario.utils.vehicles import release_vehicle

    vehicle = MagicMock()
    release_vehicle(vehicle)
    released = vehicle.apply_control.call_args[0][0]
    assert (released.throttle, released.brake, released.hand_brake) == (0.0, 0.0, False)
    assert released.gear == 1 and released.manual_gear_shift is False


class TestReleasingALatchedHandbrake:
    """A vehicle driven by Ackermann control from outside the runner can come
    out of the init phase's release with its handbrake still on, and CARLA's
    Ackermann controller never takes it off: the release is sent again while
    the brakes come off (autowarefoundation/autoware_carla_interface_v2#6)."""

    @staticmethod
    def _vehicle(actor_id: int, hand_brake: bool) -> MagicMock:
        vehicle = MagicMock(id=actor_id)
        vehicle.get_control.return_value = SimpleNamespace(hand_brake=hand_brake)
        return vehicle

    def test_only_a_vehicle_still_latched_is_released_again(self):
        from autoware_carla_scenario.utils.vehicles import release_latched_vehicles

        latched, free = self._vehicle(1, True), self._vehicle(2, False)
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList([latched, free], [])

        assert release_latched_vehicles(world, 1) == [1]
        released = latched.apply_control.call_args[0][0]
        assert (released.throttle, released.brake, released.hand_brake) == (
            0.0,
            0.0,
            False,
        )
        assert released.manual_gear_shift is False
        free.apply_control.assert_not_called()

    def test_each_release_again_names_another_gear(self):
        """CARLA's client drops a control equal to the last one sent through
        the same handle: a release repeated through a handle that sent one the
        tick before (first gear, like the init phase's) would never be sent."""
        from autoware_carla_scenario.utils.vehicles import release_latched_vehicles

        vehicle = self._vehicle(1, True)
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList([vehicle], [])

        gears = []
        for attempt in (1, 2, 3):
            release_latched_vehicles(world, attempt)
            gears.append(vehicle.apply_control.call_args[0][0].gear)
        assert gears == [2, 1, 2]

    def test_a_vehicle_destroyed_since_the_list_was_read_is_skipped(self):
        from autoware_carla_scenario.utils.vehicles import release_latched_vehicles

        gone, latched = self._vehicle(1, True), self._vehicle(2, True)
        gone.get_control.side_effect = RuntimeError("actor destroyed")
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList([gone, latched], [])

        assert release_latched_vehicles(world, 1) == [2]
        gone.apply_control.assert_not_called()

    def test_a_release_sent_again_is_logged(self, caplog: pytest.LogCaptureFixture):
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList(
            [self._vehicle(7, True), self._vehicle(8, False)], []
        )
        with caplog.at_level(
            logging.WARNING, logger="autoware_carla_scenario.scenario_runner"
        ):
            ScenarioRunner._release_latched_vehicles(world, 1, "S")
        assert (
            "[S] Handbrake still on after the release, released again: vehicle(s) 7"
            in caplog.text
        )

    def test_nothing_is_logged_when_every_handbrake_came_off(
        self, caplog: pytest.LogCaptureFixture
    ):
        world = MagicMock()
        world.get_actors.return_value = _FakeActorList([self._vehicle(8, False)], [])
        with caplog.at_level(
            logging.WARNING, logger="autoware_carla_scenario.scenario_runner"
        ):
            ScenarioRunner._release_latched_vehicles(world, 1, "S")
        assert "Handbrake" not in caplog.text


class TestReloadingTheMap:
    """The world is reset by loading its map by name, not with reload_world()."""

    @staticmethod
    def _client(map_name: str) -> MagicMock:
        client = MagicMock()
        client.get_world.return_value.get_map.return_value.name = map_name
        return client

    def test_the_map_is_loaded_by_its_name(self):
        from autoware_carla_scenario.world_reset import reload_current_map

        client = self._client("Carla/Maps/Town10HD_Opt")

        world = reload_current_map(client)

        # FindMapPath on a CARLA UE5 server matches the name, not the path,
        # and an empty name (what reload_world sends) matches nothing.
        client.load_world.assert_called_once_with("Town10HD_Opt")
        client.reload_world.assert_not_called()
        assert world is client.load_world.return_value

    def test_a_map_without_a_name_falls_back_to_reload_world(self):
        from autoware_carla_scenario.world_reset import reload_current_map

        client = self._client("")

        reload_current_map(client)

        client.reload_world.assert_called_once_with()
        client.load_world.assert_not_called()


class TestRecordRun:
    """What a run's coverage file says of its outcome."""

    def test_a_failed_run_records_when_and_on_what(self) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.environment import capture
        from autoware_carla_scenario.scenario_runner import _record_run

        coverage = MagicMock()
        result = ScenarioResult(passed=False, message="crash", elapsed_seconds=123.45)
        _record_run(coverage, None, result)
        coverage.record_case.assert_not_called()
        coverage.record_outcome.assert_called_once_with(
            False, failed_at=123.45, environment=capture().id, weight=None
        )

    def test_a_passed_run_records_no_failure_time(self) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.environment import capture
        from autoware_carla_scenario.scenario_runner import _record_run

        coverage = MagicMock()
        case = (MagicMock(), MagicMock())
        _record_run(
            coverage,
            case,
            ScenarioResult(passed=True, message="ok", elapsed_seconds=9.0),
        )
        coverage.record_case.assert_called_once_with(*case)
        coverage.record_outcome.assert_called_once_with(
            True, failed_at=None, environment=capture().id, weight=None
        )

    def test_an_unreadable_environment_is_none(self) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.scenario_runner import _record_run

        coverage = MagicMock()
        with patch(
            "autoware_carla_scenario.environment.capture",
            side_effect=RuntimeError("no"),
        ):
            _record_run(
                coverage,
                None,
                ScenarioResult(passed=False, message="x", elapsed_seconds=1.0),
            )
        coverage.record_outcome.assert_called_once_with(
            False, failed_at=1.0, environment=None, weight=None
        )

    def test_an_importance_sampled_run_records_its_weight(self) -> None:
        from autoware_carla_scenario.conditions import ScenarioResult
        from autoware_carla_scenario.environment import capture
        from autoware_carla_scenario.scenario_runner import _record_run

        coverage = MagicMock()
        result = ScenarioResult(passed=False, message="crash", elapsed_seconds=2.0)
        _record_run(coverage, None, result, 0.0125)
        coverage.record_outcome.assert_called_once_with(
            False, failed_at=2.0, environment=capture().id, weight=0.0125
        )


def test_only_an_importance_sampled_run_has_an_outcome_weight() -> None:
    from autoware_carla_scenario import AdversarialTrafficAction, BaseScenario
    from autoware_carla_scenario.actions import SetSpeedAction

    class _Actions:
        """BaseScenario's two weights, over action lists set by hand."""

        outcome_weight = BaseScenario.outcome_weight
        importance_sampling_weight = BaseScenario.importance_sampling_weight
        registered_actions = BaseScenario.registered_actions

        def __init__(self) -> None:
            self._init_actions: list[Any] = []
            self._pre_tick_actions: list[Any] = [SetSpeedAction("npc1", 1.0)]
            self._post_tick_actions: list[Any] = []

    actions = _Actions()
    assert actions.outcome_weight is None  # type: ignore[misc]
    # NADE samples, even before it has sampled anything (weight 1).
    actions._post_tick_actions.append(AdversarialTrafficAction([]))
    assert actions.outcome_weight == 1.0  # type: ignore[misc]


def test_what_the_odds_measures_read_is_built_before_the_first_tick(
    tmp_path,
) -> None:
    """The vehicle-ahead measures' routing graph takes tens of seconds on a
    large map: the runner builds it (prepare_measures) in setup, before the
    world is ticked -- not on the first tick that reads it."""

    class _Stop(Exception):
        pass

    calls: list[str] = []
    runner = _make_runner(None)
    runner.output_dir = tmp_path
    world = MagicMock()
    world.tick.side_effect = lambda *a, **k: calls.append("tick")
    runner._world = world
    scenario = _mock_scenario()
    scenario.setup.side_effect = lambda: calls.append("setup")

    def prepare(odd: object, measured: object) -> None:
        assert odd is runner.odd
        # The scenario, whose replacements of the built-in measures need none.
        assert measured is scenario
        calls.append("prepare")
        raise _Stop  # enough: what follows is the ego, then the ticks

    with patch(
        "autoware_carla_scenario.scenario_runner.prepare_measures", side_effect=prepare
    ):
        try:
            runner.run_scenario(scenario, reset_world=False)
        except _Stop:
            pass

    assert calls[:2] == ["setup", "prepare"]


class _SharedServer:
    """A CARLA client on a server other clients may load worlds on.

    Every load starts a new episode, as on a real server; the worlds it hands
    out say which episode and which map they belong to, and every map name
    asked for is counted (``get_map()`` builds the whole road network).
    """

    def __init__(self, maps: tuple[str, ...], current: str, episode: int = 1) -> None:
        self.maps = maps
        self.current = current
        self.episode = episode
        self.loads: list[str] = []
        self.map_reads = 0

    def get_available_maps(self) -> list[str]:
        return [f"/Game/Carla/Maps/{name}" for name in self.maps]

    def load_world(self, name: str) -> MagicMock:
        self.loads.append(name)
        self.foreign_load(name)
        return self.get_world()

    def reload_world(self) -> MagicMock:  # pragma: no cover - must not be called
        raise AssertionError("reload_world() cannot reload a map on CARLA UE5")

    def foreign_load(self, name: str) -> None:
        """Another client loads *name* on the same server."""
        self.current = name
        self.episode += 1

    def get_world(self) -> MagicMock:
        world = MagicMock()
        world.id = self.episode
        loaded = f"Carla/Maps/{self.current}"

        def get_map() -> MagicMock:
            self.map_reads += 1
            carla_map = MagicMock()
            carla_map.name = loaded
            return carla_map

        world.get_map.side_effect = get_map
        return world


class _Stop(Exception):
    """Ends a run once the part under test is over."""


def _runner_on(server: _SharedServer) -> ScenarioRunner:
    runner = _make_runner(None)
    runner._client = server  # type: ignore[assignment]
    return runner


def _set_up_once(runner: ScenarioRunner) -> None:
    """Start a run and stop it where the scenario would build its ego.

    That is right after the runner has settled which world the run is on.
    """
    scenario = _mock_scenario()
    scenario.create_ego.side_effect = _Stop
    with pytest.raises(_Stop):
        runner.run_scenario(scenario, reset_world=False)


class TestTheRunsSeed:
    """A scenario's random_seed is checked before the run touches the world
    (#1576): one assigned after construction that CARLA or SUMO would refuse
    leaves the world as it was, not synchronous."""

    @pytest.mark.parametrize("seed", [-1, 2**31, 2**32 - 1, 1.5])
    def test_a_seed_out_of_range_is_refused_before_the_world_is_touched(
        self, seed: object
    ) -> None:
        from autoware_carla_scenario.seed import run_seed

        runner = _make_runner(None)
        client = runner._client
        built = list(client.mock_calls)  # type: ignore[attr-defined]
        world = MagicMock()
        runner._world = world
        scenario = _mock_scenario()
        scenario.random_seed = seed
        before = run_seed()

        with (
            patch.object(runner, "_world_for_next_run") as next_world,
            pytest.raises(ValueError, match=r"^random_seed must"),
        ):
            runner.run_scenario(scenario, reset_world=False)

        next_world.assert_not_called()
        scenario.create_ego.assert_not_called()
        world.apply_settings.assert_not_called()
        assert client.mock_calls == built  # type: ignore[attr-defined]
        assert run_seed() == before

    def test_a_seed_on_the_bound_runs_on(self) -> None:
        runner = _make_runner(None)
        scenario = _mock_scenario()
        scenario.random_seed = 2**31 - 1
        scenario.create_ego.side_effect = _Stop

        with (
            patch.object(runner, "_world_for_next_run") as next_world,
            pytest.raises(_Stop),
        ):
            runner.run_scenario(scenario, reset_world=False)

        next_world.assert_called_once()


class TestTheRunsTimeout:
    """The default timeout is checked when it is given -- to the runner, or to
    run_scenario -- not once a run has spawned its ego and registers it
    (#2287)."""

    @pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), float("inf")])
    def test_a_runner_refuses_a_timeout_that_is_not_positive_and_finite(
        self, seconds: float
    ) -> None:
        with (
            patch("autoware_carla_scenario.scenario_runner.carla.Client") as client,
            pytest.raises(
                ValueError, match=r"^timeout_seconds must be positive and finite"
            ),
        ):
            ScenarioRunner(MagicMock(), timeout_seconds=seconds)
        client.assert_not_called()

    @pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan")])
    def test_run_scenario_refuses_one_before_the_world_is_touched(
        self, seconds: float
    ) -> None:
        runner = _make_runner(None)
        client = runner._client
        built = list(client.mock_calls)  # type: ignore[attr-defined]
        world = MagicMock()
        runner._world = world
        scenario = _mock_scenario()

        with (
            patch.object(runner, "_world_for_next_run") as next_world,
            pytest.raises(
                ValueError, match=r"^timeout_seconds must be positive and finite"
            ),
        ):
            runner.run_scenario(scenario, timeout_seconds=seconds, reset_world=False)

        next_world.assert_not_called()
        scenario.create_ego.assert_not_called()
        scenario.setup.assert_not_called()
        world.apply_settings.assert_not_called()
        assert client.mock_calls == built  # type: ignore[attr-defined]

    def test_a_valid_timeout_runs_on(self) -> None:
        runner = _make_runner(None)
        scenario = _mock_scenario()
        scenario.create_ego.side_effect = _Stop

        with (
            patch.object(runner, "_world_for_next_run") as next_world,
            pytest.raises(_Stop),
        ):
            runner.run_scenario(scenario, timeout_seconds=0.5, reset_world=False)

        next_world.assert_called_once()


class TestTheBatchMap:
    """A batch runs on the map it loaded, even when another client loads a
    world of its own on the same server between (or during) its runs."""

    def test_reload_map_loads_the_named_map_not_the_current_one(self):
        from autoware_carla_scenario.world_reset import reload_map

        server = _SharedServer(("Odaiba_generated", "Town10HD_Opt"), "Town10HD_Opt")

        reload_map(server, "/Game/Carla/Maps/Odaiba_generated")  # type: ignore[arg-type]

        assert server.loads == ["Odaiba_generated"]

    def test_the_reset_reloads_the_batch_map_not_a_foreign_one(self):
        server = _SharedServer(("Odaiba_generated", "Town10HD_Opt"), "Town10HD_Opt")
        runner = _runner_on(server)
        runner.load_map_by_name("Odaiba_generated")
        server.foreign_load("Town10HD_Opt")

        runner.reset_world("Case9")

        assert server.loads == ["Odaiba_generated", "Odaiba_generated"]
        assert server.current == "Odaiba_generated"

    def test_a_run_on_a_foreign_map_loads_the_batch_map_first(self, caplog):
        server = _SharedServer(("Odaiba_generated", "Town10HD_Opt"), "Town10HD_Opt")
        runner = _runner_on(server)
        runner.load_map_by_name("Odaiba_generated")
        server.foreign_load("Town10HD_Opt")

        with caplog.at_level("WARNING", logger="autoware_carla_scenario"):
            _set_up_once(runner)

        assert server.loads == ["Odaiba_generated", "Odaiba_generated"]
        assert server.current == "Odaiba_generated"
        assert runner._world is not None and runner._world.id == server.episode
        warning = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert any(
            "'Odaiba_generated' again" in message for message in warning
        ), warning

    def test_an_installed_opendrive_is_installed_again(self, tmp_path, monkeypatch):
        xodr = tmp_path / "odaiba.xodr"
        xodr.write_text("<OpenDRIVE/>")
        installed = tmp_path / "installed.xodr"
        monkeypatch.setenv("ODAIBA_GENERATED_PATH", str(installed))
        server = _SharedServer(("Odaiba_generated", "Town10HD_Opt"), "Town10HD_Opt")
        runner = _runner_on(server)
        with patch(
            "autoware_carla_scenario.scenario_runner.map_asset_env_var",
            return_value="ODAIBA_GENERATED_PATH",
        ):
            runner.load_map_by_overwriting_xodr(xodr, "Odaiba_generated")
            installed.write_text("<OpenDRIVE>someone else's</OpenDRIVE>")
            server.foreign_load("Town10HD_Opt")

            _set_up_once(runner)

        assert server.loads == ["Odaiba_generated", "Odaiba_generated"]
        assert installed.read_text() == "<OpenDRIVE/>"

    def test_a_foreign_reload_of_the_same_map_is_loaded_again(self):
        """Another client's world of the same map holds its own actors,
        settings and weather: the run gets a clean one."""
        server = _SharedServer(("Odaiba_generated",), "Odaiba_generated")
        runner = _runner_on(server)
        runner.load_map_by_name("Odaiba_generated")
        server.foreign_load("Odaiba_generated")

        _set_up_once(runner)

        assert server.loads == ["Odaiba_generated", "Odaiba_generated"]
        assert runner._world is not None and runner._world.id == server.episode

    def test_the_reset_installs_the_opendrive_again(self, tmp_path, monkeypatch):
        xodr = tmp_path / "odaiba.xodr"
        xodr.write_text("<OpenDRIVE/>")
        installed = tmp_path / "installed.xodr"
        monkeypatch.setenv("ODAIBA_GENERATED_PATH", str(installed))
        server = _SharedServer(("Odaiba_generated",), "Odaiba_generated")
        runner = _runner_on(server)
        with patch(
            "autoware_carla_scenario.scenario_runner.map_asset_env_var",
            return_value="ODAIBA_GENERATED_PATH",
        ):
            runner.load_map_by_overwriting_xodr(xodr, "Odaiba_generated")
            # Another queue installs its own OpenDRIVE for the same map.
            installed.write_text("<OpenDRIVE>someone else's</OpenDRIVE>")

            runner.reset_world("Case1")

        assert server.loads == ["Odaiba_generated", "Odaiba_generated"]
        assert installed.read_text() == "<OpenDRIVE/>"

    def test_a_runner_that_loaded_no_map_resets_to_the_current_one(self):
        """As before: the server's map, and no world fetched per run."""
        server = _SharedServer(("Odaiba_generated", "Town10HD_Opt"), "Town10HD_Opt")
        runner = _runner_on(server)
        held = server.get_world()
        runner._world = held

        _set_up_once(runner)
        assert runner._world is held
        runner.reset_world("Case0")

        assert server.loads == ["Town10HD_Opt"]

    def test_the_normal_path_loads_no_more_than_before(self):
        """One load at the start and one per reset; no map read to check."""
        server = _SharedServer(("Odaiba_generated",), "Town10HD_Opt")
        runner = _runner_on(server)
        runner.load_map_by_name("Odaiba_generated")

        for case in range(3):
            _set_up_once(runner)
            runner.reset_world(f"Case{case}")

        assert server.loads == ["Odaiba_generated"] * 4
        assert server.map_reads == 0

    def test_a_negative_episode_id_is_an_id(self, caplog):
        """The id is a random 64-bit number, which typesafe-carla hands over
        signed: a negative one is the same episode for all that, not an
        unknown one to load the map again for."""
        server = _SharedServer(
            ("Odaiba_generated",), "Town10HD_Opt", episode=-1240847540305438359
        )
        runner = _runner_on(server)
        runner.load_map_by_name("Odaiba_generated")

        with caplog.at_level("WARNING", logger="autoware_carla_scenario"):
            for case in range(3):
                _set_up_once(runner)
                runner.reset_world(f"Case{case}")

        assert server.loads == ["Odaiba_generated"] * 4
        assert not [r for r in caplog.records if r.levelname == "WARNING"]

    def test_an_unknown_episode_is_never_the_batch_one(self):
        from autoware_carla_scenario.world_reset import episode_of, same_episode

        world = MagicMock()
        type(world).id = property(lambda self: (_ for _ in ()).throw(RuntimeError()))

        assert episode_of(world) is None
        assert not same_episode(None, None)
        assert not same_episode(None, 7)
        assert same_episode(-7, -7)


class TestOverwritingTheOpenDrive:
    """Issue #1031: the destination variable is read the way
    ``maps.opendrive.installed_xodr`` reads it."""

    def test_a_tilde_and_whitespace_in_the_destination_are_resolved(
        self, tmp_path, monkeypatch
    ):
        xodr = tmp_path / "odaiba.xodr"
        xodr.write_text("<OpenDRIVE/>")
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("ODAIBA_GENERATED_PATH", " ~/installed.xodr\n")
        server = _SharedServer(("Odaiba_generated",), "Odaiba_generated")
        runner = _runner_on(server)

        runner.load_map_by_overwriting_xodr(xodr, "Odaiba_generated")

        assert (home / "installed.xodr").read_text() == "<OpenDRIVE/>"
        assert not (tmp_path / "~").exists()

    def test_the_installations_original_is_kept_and_a_reload_writes_nothing(
        self, tmp_path, monkeypatch
    ):
        """#2446: the original is kept as ``<file>.orig`` before the first
        overwrite, and reloading the batch's map leaves the installed file,
        which already holds the bytes, alone."""
        xodr = tmp_path / "odaiba.xodr"
        xodr.write_text("<OpenDRIVE/>")
        installed = tmp_path / "installed.xodr"
        installed.write_text("<OpenDRIVE>carla</OpenDRIVE>")
        monkeypatch.setenv("ODAIBA_GENERATED_PATH", str(installed))
        server = _SharedServer(("Odaiba_generated",), "Odaiba_generated")
        runner = _runner_on(server)

        runner.load_map_by_overwriting_xodr(xodr, "Odaiba_generated")
        assert installed.read_text() == "<OpenDRIVE/>"
        original = tmp_path / "installed.xodr.orig"
        assert original.read_text() == "<OpenDRIVE>carla</OpenDRIVE>"
        inode = installed.stat().st_ino

        runner.reset_world("Case0")

        assert server.loads == ["Odaiba_generated", "Odaiba_generated"]
        assert installed.stat().st_ino == inode, "rewrote the same bytes"
        assert original.read_text() == "<OpenDRIVE>carla</OpenDRIVE>"

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_an_unset_or_blank_destination_is_an_error(
        self, tmp_path, monkeypatch, value
    ):
        monkeypatch.chdir(tmp_path)
        if value is None:
            monkeypatch.delenv("ODAIBA_GENERATED_PATH", raising=False)
        else:
            monkeypatch.setenv("ODAIBA_GENERATED_PATH", value)
        server = _SharedServer(("Odaiba_generated",), "Odaiba_generated")
        runner = _runner_on(server)

        with pytest.raises(RuntimeError, match="ODAIBA_GENERATED_PATH") as raised:
            runner.load_map_by_overwriting_xodr(
                tmp_path / "odaiba.xodr", "Odaiba_generated"
            )
        assert server.loads == []
        # The hint names the current package layout, not the old CarlaUE5 one (#3972).
        assert "CarlaUnreal/Content/" in str(raised.value)
        assert "CarlaUE5" not in str(raised.value)


class TestTheResetReleasesTheRunsSensors:
    """The reset destroys the run's actors through the server, then reloads.

    The reload alone does not release a sensor that is still listening. A
    ``CollisionCondition`` leaves one in every run, and its stream keeps the
    server and the client busy for the rest of the batch, so the tick loop
    slows a little more with every case (#290).
    """

    @staticmethod
    def _server(events: list, actors) -> _SharedServer:
        server = _SharedServer(("Town10HD_Opt",), "Town10HD_Opt")
        plain_get_world = server.get_world
        plain_load_world = server.load_world

        def get_world() -> MagicMock:
            world = plain_get_world()
            world.get_actors.side_effect = actors
            return world

        def load_world(name: str) -> MagicMock:
            events.append(("load", name))
            return plain_load_world(name)

        server.get_world = get_world  # type: ignore[method-assign]
        server.load_world = load_world  # type: ignore[method-assign]
        return server

    def test_a_listening_sensor_is_destroyed_before_the_reload(self):
        events: list = []

        class _Logged(_FakeActor):
            def destroy(self) -> None:
                super().destroy()
                events.append(("destroy", self.id))

        npc = _Logged(1, "npc1")
        collision = _Logged(2, parent=npc)
        left = [npc, collision]

        def actors() -> _FakeActorList:
            alive = [a for a in left if not a.destroyed]
            return _FakeActorList(
                [a for a in alive if a.parent is None],
                [a for a in alive if a.parent is not None],
            )

        runner = _runner_on(self._server(events, actors))
        runner.load_map_by_name("Town10HD_Opt")
        events.clear()

        runner.reset_world("Case0")

        assert events == [("destroy", 1), ("destroy", 2), ("load", "Town10HD_Opt")]

    def test_the_map_is_reloaded_even_when_the_destroy_fails(self, caplog):
        def actors() -> _FakeActorList:
            raise RuntimeError("time-out of 10000ms while waiting for the simulator")

        events: list = []
        runner = _runner_on(self._server(events, actors))
        runner.load_map_by_name("Town10HD_Opt")
        events.clear()

        with caplog.at_level("WARNING", logger="autoware_carla_scenario"):
            runner.reset_world("Case0")

        assert events == [("load", "Town10HD_Opt")]
        assert any("before the reload failed" in r.getMessage() for r in caplog.records)


def _never(label: str):
    """A condition that never fires: the other half of a composite."""
    from autoware_carla_scenario import BaseCondition

    class _Never(BaseCondition):
        def check(self, world, elapsed):
            return None

    return _Never(label=label)


class TestTheDefaultTimeout:
    """The runner's timeout is a default: a scenario's own timeout replaces it.

    A red light whose drawn red phase is 13.4 s, with seven seconds allowed
    after the green, has to run for 20.4 s; a run whose default is twelve
    used to fail it before the light ever turned green.
    """

    @staticmethod
    def _scenario(*fail_conditions, passes=()):
        import typesafe_carla.carla as carla

        from autoware_carla_scenario import BaseScenario, EgoConfig, SpawnTransform

        class _Scenario(BaseScenario):
            def setup(self) -> None:
                for condition in passes:
                    self.register_pass_condition(condition)
                for condition in fail_conditions:
                    self.register_fail_condition(condition)

            def is_done(self) -> bool:
                return True

        scenario = _Scenario(
            EgoConfig(
                spawn_location=SpawnTransform(
                    carla.Transform(carla.Location(x=0, y=0, z=0))
                )
            )
        )
        scenario.setup()
        return scenario

    @staticmethod
    def _timeouts(scenario) -> list[tuple[str, float]]:
        from autoware_carla_scenario import TimeoutCondition

        return [
            (c.label, c.timeout_seconds)
            for c in scenario._fail_conditions
            if isinstance(c, TimeoutCondition)
        ]

    def test_a_scenario_without_a_timeout_gets_the_default(self):
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario()
        assert _register_default_timeout(scenario, 12.0, "S") is True
        assert self._timeouts(scenario) == [("default_timeout", 12.0)]

    def test_a_scenario_with_its_own_timeout_keeps_it_alone(self):
        from autoware_carla_scenario import TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(
            TimeoutCondition(13.4 + 7.0, label="scenario_timeout")
        )
        assert _register_default_timeout(scenario, 12.0, "S") is False
        assert self._timeouts(scenario) == [("scenario_timeout", 20.4)]

    def test_a_shorter_own_timeout_is_kept_too(self):
        from autoware_carla_scenario import TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(TimeoutCondition(5.0, label="scenario_timeout"))
        assert _register_default_timeout(scenario, 60.0, "S") is False
        assert self._timeouts(scenario) == [("scenario_timeout", 5.0)]

    def test_a_pass_timeout_bounds_the_run_too(self):
        """A run that passes when its timeout runs out ends there; a default
        fail timeout could only fail it first (#2382)."""
        from autoware_carla_scenario import TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(
            passes=[TimeoutCondition(20.0, label="scenario_timeout")]
        )
        assert _register_default_timeout(scenario, 12.0, "S") is False
        assert scenario._fail_conditions == []

    def test_a_pass_condition_that_is_no_timeout_does_not_count(self):
        from autoware_carla_scenario import AndCondition, TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(
            passes=[
                _never("other"),
                AndCondition([_never("other"), TimeoutCondition(20.0, label="t")]),
            ]
        )
        assert _register_default_timeout(scenario, 12.0, "S") is True
        assert self._timeouts(scenario) == [("default_timeout", 12.0)]

    @pytest.mark.parametrize("wrapper", ["or", "sticky"])
    def test_a_pass_timeout_inside_an_or_or_a_sticky_counts(self, wrapper):
        from autoware_carla_scenario import (
            OrCondition,
            StickyCondition,
            TimeoutCondition,
        )
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        timeout = TimeoutCondition(20.0, label="t")
        condition = {
            "or": lambda: OrCondition([_never("other"), timeout]),
            "sticky": lambda: StickyCondition(timeout),
        }[wrapper]()
        scenario = self._scenario(passes=[condition])
        assert _register_default_timeout(scenario, 12.0, "S") is False
        assert scenario._fail_conditions == []

    def test_a_non_finite_pass_timeout_does_not_bound_the_run(self):
        from autoware_carla_scenario import TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        timeout = TimeoutCondition(20.0, label="t")
        timeout.timeout_seconds = float("inf")
        scenario = self._scenario(passes=[timeout])
        assert _register_default_timeout(scenario, 12.0, "S") is True
        assert self._timeouts(scenario) == [("default_timeout", 12.0)]

    def test_a_timeout_inside_an_or_counts(self):
        from autoware_carla_scenario import OrCondition, TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(
            OrCondition(
                [
                    _never("other"),
                    TimeoutCondition(20.0, label="scenario_timeout"),
                ]
            )
        )
        assert _register_default_timeout(scenario, 12.0, "S") is False
        assert scenario._fail_conditions[-1].label != "default_timeout"

    def test_a_timeout_inside_a_sticky_counts(self):
        from autoware_carla_scenario import StickyCondition, TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        sticky = StickyCondition(TimeoutCondition(20.0, label="scenario_timeout"))
        scenario = self._scenario(sticky)
        assert _register_default_timeout(scenario, 12.0, "S") is False
        assert scenario._fail_conditions == [sticky]
        # And it does fail the run when the timeout does.
        assert sticky.check(MagicMock(), 20.0) is not None

    @pytest.mark.parametrize("side", ["pass", "fail"])
    def test_a_timeout_inside_a_not_counts(self, side):
        """The default NOT fires on the tick its timeout does, turning its
        failure into a pass, as its docstring recommends: it bounds the run,
        and a shorter default would fail the run first (#2685)."""
        from autoware_carla_scenario import NotCondition, TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        condition = NotCondition(TimeoutCondition(20.0, label="t"))
        scenario = (
            self._scenario(passes=[condition])
            if side == "pass"
            else self._scenario(condition)
        )
        assert _register_default_timeout(scenario, 12.0, "S") is False
        assert all(c.label != "default_timeout" for c in scenario._fail_conditions)
        # And it does end the run when the timeout runs out.
        assert condition.check(MagicMock(), 19.9) is None
        fired = condition.check(MagicMock(), 20.0)
        assert fired is not None and fired.passed

    @pytest.mark.parametrize("wrapper", ["and", "not_holds_when_pending", "persistent"])
    def test_a_timeout_that_does_not_bound_the_run_does_not_count(self, wrapper):
        """An AND fires only on its other children too; a NOT that holds
        while its child is pending stops firing once the timeout runs out; a
        PersistentCondition never fires around one."""
        from autoware_carla_scenario import (
            AndCondition,
            NotCondition,
            PersistentCondition,
            TimeoutCondition,
        )
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        timeout = TimeoutCondition(20.0, label="t")
        condition = {
            "and": lambda: AndCondition([_never("other"), timeout]),
            "not_holds_when_pending": lambda: NotCondition(
                timeout, holds_when_pending=True
            ),
            "persistent": lambda: PersistentCondition(timeout, duration=0.1),
        }[wrapper]()
        scenario = self._scenario(condition)
        assert _register_default_timeout(scenario, 12.0, "S") is True
        assert scenario._fail_conditions[-1].label == "default_timeout"

    @staticmethod
    def _run(scenario, until: float = 200.0):
        """The run's end, ticked as the runner does: the pass conditions,
        then the fail ones, on a summed clock; ``(side, passed, elapsed)``."""
        elapsed = 0.0
        while elapsed < until:
            elapsed += FIXED_DELTA_SECONDS
            for side, conditions in (
                ("pass", scenario._pass_conditions),
                ("fail", scenario._fail_conditions),
            ):
                for condition in conditions:
                    if condition.check(MagicMock(), elapsed) is not None:
                        return side, condition.label, elapsed
        return None

    @pytest.mark.parametrize("rule", ["GREATER_THAN_OR_EQUAL", "GREATER_THAN"])
    def test_an_elapsed_time_pass_bounds_the_run(self, rule):
        """ "Drive for 90 s" passes at 90 s: the runner's 60 s default would
        fail it at 60 s first (#4494)."""
        from autoware_carla_scenario import ComparisonRule, ElapsedTimeCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(
            passes=[ElapsedTimeCondition(90.0, ComparisonRule[rule], label="drove_90s")]
        )
        assert _register_default_timeout(scenario, 60.0, "S") is False
        assert scenario._fail_conditions == []
        side, label, elapsed = self._run(scenario)
        assert (side, label) == ("pass", "drove_90s")
        assert elapsed == pytest.approx(90.0, abs=2 * FIXED_DELTA_SECONDS)

    def test_the_default_still_ends_an_unbounded_run(self):
        """What the elapsed-time pass is measured against: without one the
        default fails the run at 60 s."""
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(passes=[_never("other")])
        assert _register_default_timeout(scenario, 60.0, "S") is True
        side, label, elapsed = self._run(scenario)
        assert (side, label) == ("fail", "default_timeout")
        assert elapsed == pytest.approx(60.0, abs=FIXED_DELTA_SECONDS)

    def test_an_elapsed_time_fail_bounds_the_run_as_a_timeout_does(self):
        from autoware_carla_scenario import ElapsedTimeCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(ElapsedTimeCondition(90.0, label="t"))
        assert _register_default_timeout(scenario, 60.0, "S") is False
        assert all(c.label != "default_timeout" for c in scenario._fail_conditions)

    @pytest.mark.parametrize("rule", ["LESS_THAN", "LESS_THAN_OR_EQUAL", "EQUAL_TO"])
    @pytest.mark.parametrize("side", ["pass", "fail"])
    def test_an_elapsed_time_that_does_not_hold_from_its_duration_on_does_not_count(
        self, rule, side
    ):
        """``<`` and ``<=`` hold until the duration, ``==`` only around it:
        neither is a limit on the run."""
        from autoware_carla_scenario import ComparisonRule, ElapsedTimeCondition
        from autoware_carla_scenario.scenario_runner import (
            _bounds_the_run,
            _register_default_timeout,
        )

        condition = ElapsedTimeCondition(90.0, ComparisonRule[rule], label="t")
        assert _bounds_the_run(condition) is False
        scenario = (
            self._scenario(passes=[condition])
            if side == "pass"
            else self._scenario(condition)
        )
        assert _register_default_timeout(scenario, 60.0, "S") is True
        assert scenario._fail_conditions[-1].label == "default_timeout"

    @pytest.mark.parametrize("wrapper", ["or", "sticky", "not"])
    @pytest.mark.parametrize("kind", ["timeout", "elapsed_time"])
    def test_an_elapsed_time_counts_inside_a_wrapper_as_a_timeout_does(
        self, wrapper, kind
    ):
        from autoware_carla_scenario import (
            ElapsedTimeCondition,
            NotCondition,
            OrCondition,
            StickyCondition,
            TimeoutCondition,
        )
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        child = (
            TimeoutCondition(90.0, label="t")
            if kind == "timeout"
            else ElapsedTimeCondition(90.0, label="t")
        )
        condition = {
            "or": lambda: OrCondition([_never("other"), child]),
            "sticky": lambda: StickyCondition(child),
            "not": lambda: NotCondition(child),
        }[wrapper]()
        scenario = self._scenario(passes=[condition])
        assert _register_default_timeout(scenario, 60.0, "S") is False
        assert scenario._fail_conditions == []
        _side, _label, elapsed = self._run(scenario)
        assert elapsed == pytest.approx(90.0, abs=FIXED_DELTA_SECONDS)

    @pytest.mark.parametrize("wrapper", ["and", "not_holds_when_pending", "persistent"])
    @pytest.mark.parametrize("kind", ["timeout", "elapsed_time"])
    def test_an_elapsed_time_does_not_count_where_a_timeout_does_not(
        self, wrapper, kind
    ):
        from autoware_carla_scenario import (
            AndCondition,
            ElapsedTimeCondition,
            NotCondition,
            PersistentCondition,
            TimeoutCondition,
        )
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        child = (
            TimeoutCondition(90.0, label="t")
            if kind == "timeout"
            else ElapsedTimeCondition(90.0, label="t")
        )
        condition = {
            "and": lambda: AndCondition([_never("other"), child]),
            "not_holds_when_pending": lambda: NotCondition(
                child, holds_when_pending=True
            ),
            "persistent": lambda: PersistentCondition(child, duration=0.1),
        }[wrapper]()
        scenario = self._scenario(passes=[condition])
        assert _register_default_timeout(scenario, 60.0, "S") is True
        assert scenario._fail_conditions[-1].label == "default_timeout"

    @pytest.mark.parametrize("rule", ["LESS_THAN", "LESS_THAN_OR_EQUAL"])
    def test_a_logical_not_of_an_elapsed_time_until_its_duration_counts(self, rule):
        """``NOT(elapsed < 90, holds_when_pending=True)`` is ``elapsed >= 90``:
        its child fires until 90 s and is pending from then on."""
        from autoware_carla_scenario import (
            ComparisonRule,
            ElapsedTimeCondition,
            NotCondition,
        )
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        condition = NotCondition(
            ElapsedTimeCondition(90.0, ComparisonRule[rule], label="t"),
            holds_when_pending=True,
        )
        scenario = self._scenario(passes=[condition])
        assert _register_default_timeout(scenario, 60.0, "S") is False
        assert scenario._fail_conditions == []
        _side, _label, elapsed = self._run(scenario)
        assert elapsed == pytest.approx(90.0, abs=FIXED_DELTA_SECONDS)

    @pytest.mark.parametrize("rule", ["LESS_THAN", "EQUAL_TO"])
    def test_a_default_not_of_an_elapsed_time_that_does_not_count_does_not(self, rule):
        from autoware_carla_scenario import (
            ComparisonRule,
            ElapsedTimeCondition,
            NotCondition,
        )
        from autoware_carla_scenario.scenario_runner import _bounds_the_run

        child = ElapsedTimeCondition(90.0, ComparisonRule[rule], label="t")
        assert _bounds_the_run(NotCondition(child)) is False

    def test_a_persistent_timeout_never_fires(self):
        """Why a PersistentCondition does not count: it resets on a failure."""
        from autoware_carla_scenario import PersistentCondition, TimeoutCondition

        persistent = PersistentCondition(TimeoutCondition(1.0, label="t"), duration=0.1)
        assert all(persistent.check(MagicMock(), t) is None for t in (0.5, 1.0, 99.0))

    @pytest.mark.parametrize("timeout", [float("nan"), float("inf")])
    def test_a_non_finite_timeout_does_not_bound_the_run(self, timeout):
        """It never fires, so the default timeout is still added (#934)."""
        from autoware_carla_scenario import OrCondition, TimeoutCondition
        from autoware_carla_scenario.scenario_runner import (
            _bounds_the_run,
            _register_default_timeout,
        )

        # The constructor refuses one; a timeout changed afterwards is the
        # case left.
        own = TimeoutCondition(20.0, label="scenario_timeout")
        own.timeout_seconds = timeout
        assert _bounds_the_run(own) is False
        assert _bounds_the_run(OrCondition([_never("other"), own])) is False
        scenario = self._scenario(own)
        assert _register_default_timeout(scenario, 12.0, "S") is True
        assert scenario._fail_conditions[-1].label == "default_timeout"

    @pytest.mark.parametrize("timeout", ["nan", "inf", "-inf", "0", "-1"])
    def test_the_command_line_refuses_a_timeout_that_is_not_positive_and_finite(
        self, timeout
    ):
        """Hydra reads ``scenario.timeout_seconds=nan`` as a float (#934)."""
        from omegaconf import OmegaConf

        from autoware_carla_scenario.run_timeout import run_timeout_seconds

        cfg = OmegaConf.create({"scenario": {"timeout_seconds": float(timeout)}})
        with pytest.raises(ValueError, match="scenario.timeout_seconds"):
            run_timeout_seconds(cfg)

    @pytest.mark.parametrize(
        "timeout",
        [10**400, -(10**400), 10**5000],
        ids=["huge", "-huge", "too-long-for-repr"],
    )
    def test_the_command_line_refuses_a_timeout_too_big_for_a_float(self, timeout):
        """#1652: ``float()`` raised OverflowError on it, and ``repr()`` refuses
        one of more than ``sys.get_int_max_str_digits()`` digits."""
        from autoware_carla_scenario.run_timeout import run_timeout_seconds

        with pytest.raises(
            ValueError, match="^scenario.timeout_seconds must be positive and finite"
        ):
            run_timeout_seconds({"scenario": {"timeout_seconds": timeout}})

    def test_the_command_line_timeout_is_read_as_given(self):
        from omegaconf import OmegaConf

        from autoware_carla_scenario.run_timeout import run_timeout_seconds

        assert run_timeout_seconds(OmegaConf.create({"scenario": {}})) == 60.0
        cfg = OmegaConf.create({"scenario": {"timeout_seconds": 15}})
        assert run_timeout_seconds(cfg) == 15.0

    def test_a_null_command_line_timeout_falls_back_to_the_default(self):
        """#1188: ``scenario.timeout_seconds=null`` sets none, as an absent key."""
        from omegaconf import OmegaConf

        from autoware_carla_scenario.run_timeout import (
            DEFAULT_RUN_TIMEOUT_SECONDS,
            run_timeout_seconds,
        )

        cfg = OmegaConf.create({"scenario": {"timeout_seconds": None}})
        assert run_timeout_seconds(cfg) == DEFAULT_RUN_TIMEOUT_SECONDS
        assert run_timeout_seconds({"scenario": {"timeout_seconds": None}}) == 60.0
        assert run_timeout_seconds(OmegaConf.create({})) == 60.0

    @pytest.mark.parametrize(
        ("scenario", "shown"),
        [(False, "False (bool)"), (0, "0 (int)"), ([], "[] (list)"), ("", "'' (str)")],
    )
    def test_a_scenario_group_that_is_no_mapping_is_refused(self, scenario, shown):
        """#2143: read as no timeout (the default) before; only an absent or
        null ``scenario`` sets none."""
        from autoware_carla_scenario.run_timeout import run_timeout_seconds

        with pytest.raises(ValueError) as refused:
            run_timeout_seconds({"scenario": scenario})
        assert str(refused.value) == f"scenario must be a mapping, got {shown}"

    def test_a_null_scenario_group_sets_no_timeout(self):
        from omegaconf import OmegaConf

        from autoware_carla_scenario.run_timeout import run_timeout_seconds

        assert run_timeout_seconds({"scenario": None}) == 60.0
        assert run_timeout_seconds(OmegaConf.create({"scenario": None})) == 60.0

    @pytest.mark.parametrize("timeout", ["fast", "15", True, False, [15], {"s": 1}])
    def test_the_command_line_refuses_a_timeout_that_is_not_a_number(self, timeout):
        """#1188: a ValueError naming the key, not a bare TypeError."""
        from omegaconf import OmegaConf

        from autoware_carla_scenario.run_timeout import run_timeout_seconds

        cfg = OmegaConf.create({"scenario": {"timeout_seconds": timeout}})
        with pytest.raises(ValueError, match="scenario.timeout_seconds"):
            run_timeout_seconds(cfg)

    def test_the_registered_conditions_fire_at_the_scenarios_own_limit(self):
        """What is left registered fails at 20.4 s, and not at 12 s."""
        from autoware_carla_scenario import TimeoutCondition
        from autoware_carla_scenario.scenario_runner import _register_default_timeout

        scenario = self._scenario(TimeoutCondition(20.4, label="scenario_timeout"))
        _register_default_timeout(scenario, 12.0, "S")
        world = MagicMock()

        def fired(elapsed: float) -> list[str]:
            return [
                c.label
                for c in scenario._fail_conditions
                if c.check(world, elapsed) is not None
            ]

        assert fired(12.0) == []
        assert fired(20.4) == ["scenario_timeout"]


class TestRunScenarioRegistersTheDefaultTimeout:
    """The wiring in ``run_scenario``: after setup and ``ego_existence``.

    The run is stopped where the clock would start, right after the default
    timeout is (or is not) registered.
    """

    @staticmethod
    def _run(tmp_path, scenario, timeout_seconds: float) -> None:
        runner = _make_runner(None)
        runner.output_dir = tmp_path
        runner._world = MagicMock()
        with (
            patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
            patch(
                "autoware_carla_scenario.scenario_runner._ScenarioClock",
                side_effect=_Stop,
            ),
            pytest.raises(_Stop),
        ):
            runner.run_scenario(
                scenario, timeout_seconds=timeout_seconds, reset_world=False
            )

    @staticmethod
    def _scenario(*own):
        """A stand-in scenario whose fail conditions are a real list."""
        scenario = _mock_scenario()
        scenario.STABILIZE_TICKS = 0
        scenario._fail_conditions = []
        scenario.register_fail_condition.side_effect = scenario._fail_conditions.append
        scenario.setup.side_effect = lambda: [
            scenario.register_fail_condition(c) for c in own
        ]
        ego = _FakeEgo(ready_after=0)
        ego.set_traffic_backend = MagicMock()  # type: ignore[attr-defined]
        ego.spawn = MagicMock()  # type: ignore[attr-defined]
        ego.set_initial_speeds = MagicMock()  # type: ignore[attr-defined]
        ego.on_scenario_start = MagicMock()  # type: ignore[attr-defined]
        ego.on_scenario_end = MagicMock()  # type: ignore[attr-defined]
        ego.destroy = MagicMock()  # type: ignore[attr-defined]
        ego.use_autopilot = True  # type: ignore[attr-defined]
        scenario.create_ego.return_value = ego
        return scenario

    @staticmethod
    def _labels(scenario) -> list[str]:
        return [c.label for c in scenario._fail_conditions]

    def test_the_default_comes_after_setup_and_ego_existence(self, tmp_path):
        scenario = self._scenario(_never("own"))
        self._run(tmp_path, scenario, 12.0)
        assert self._labels(scenario) == ["own", "ego_existence", "default_timeout"]
        assert scenario._fail_conditions[-1].timeout_seconds == 12.0

    def test_no_default_for_a_scenario_with_its_own(self, tmp_path):
        from autoware_carla_scenario import TimeoutCondition

        scenario = self._scenario(TimeoutCondition(20.4, label="scenario_timeout"))
        self._run(tmp_path, scenario, 12.0)
        assert self._labels(scenario) == ["scenario_timeout", "ego_existence"]

    def test_a_retry_does_not_add_a_second_default(self, tmp_path):
        """setup() runs again on the same object, after the earlier attempt's
        registrations are reset: the retry is given the default again, once."""
        scenario = self._scenario()
        scenario._reset_registrations.side_effect = scenario._fail_conditions.clear
        self._run(tmp_path, scenario, 12.0)
        self._run(tmp_path, scenario, 12.0)
        assert self._labels(scenario).count("default_timeout") == 1


class TestRunScenarioForgetsTheLastRunsWeather:
    """A soft world reset keeps the episode, so every run starts by forgetting
    the visibility and the tire friction the last run left (#795)."""

    def test_the_tire_friction_the_last_run_set_is_forgotten(self, tmp_path):
        from types import SimpleNamespace

        from autoware_carla_scenario.actions.environment import (
            apply_tire_friction,
            world_tire_friction,
        )
        from autoware_carla_scenario.visibility import (
            set_world_visibility,
            world_visibility,
        )

        class _Actors(list):
            def filter(self, _pattern):
                return []

        last_run = SimpleNamespace(
            id=795, get_actors=lambda ids=None: _Actors(), get_snapshot=lambda: []
        )
        apply_tire_friction(last_run, 0.55)  # type: ignore[arg-type]
        set_world_visibility(795, 80.0)

        runner = _make_runner(None)
        runner.output_dir = tmp_path
        runner._world = MagicMock()
        scenario = _mock_scenario()
        scenario.STABILIZE_TICKS = 0
        scenario.setup.side_effect = _Stop
        with (
            patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
            pytest.raises(_Stop),
        ):
            runner.run_scenario(scenario, reset_world=False)

        assert world_visibility(795) is None
        assert world_tire_friction(795) is None

    def test_the_run_follows_its_scenarios_rules_not_the_last_built(self, tmp_path):
        """A batch builds every case before any runs (#1936): the run
        follows the rules its scenario was built with before setup()."""
        from autoware_carla_scenario.actions.environment import tire_friction_range
        from autoware_carla_scenario.weather_rules import use_weather_rules

        from .test_weather_rules import _grip_file

        grip = _grip_file(tmp_path / "grip_low.yaml", (0.30, 0.40))
        runner = _make_runner(None)
        runner.output_dir = tmp_path
        runner._world = MagicMock()
        seen: list = []

        def setup() -> None:
            seen.append(tire_friction_range(100.0))
            raise _Stop

        scenario = _mock_scenario()
        scenario.STABILIZE_TICKS = 0
        scenario._weather_rules_default = str(grip)
        scenario.setup.side_effect = setup
        # The last case built named none.
        use_weather_rules(None)
        try:
            with (
                patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
                pytest.raises(_Stop),
            ):
                runner.run_scenario(scenario, reset_world=False)
        finally:
            use_weather_rules(None)
        assert seen == [pytest.approx((0.30, 0.40))]


class TestRunScenarioNamesTheTrafficBackendsRun:
    """The traffic backend is told the run's file stem, so what it writes per
    run (SUMO's FCD and clock) is not overwritten by the next run of a batch
    sharing the output directory (#1544)."""

    @staticmethod
    def _context(tmp_path, file_stem=None):
        from autoware_carla_scenario.traffic.base import TrafficContext

        contexts: list[TrafficContext] = []

        def prepare(context: TrafficContext) -> None:
            contexts.append(context)
            raise _Stop

        runner = _make_runner(None)
        runner.output_dir = tmp_path
        runner._world = MagicMock()
        runner._traffic_backend = MagicMock()
        runner._traffic_backend.prepare.side_effect = prepare
        scenario = _mock_scenario()
        scenario.STABILIZE_TICKS = 0
        with (
            patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
            pytest.raises(_Stop),
        ):
            runner.run_scenario(scenario, reset_world=False, file_stem=file_stem)
        (context,) = contexts
        assert context.output_dir == tmp_path
        return context

    def test_the_stem_given_is_the_backends(self, tmp_path):
        assert self._context(tmp_path, "CutInScenario-3").file_stem == (
            "CutInScenario-3"
        )

    def test_the_stem_taken_skips_an_earlier_runs_sumo_outputs(self, tmp_path):
        (tmp_path / "MagicMock.sumo").mkdir()
        assert self._context(tmp_path).file_stem == "MagicMock-1"
