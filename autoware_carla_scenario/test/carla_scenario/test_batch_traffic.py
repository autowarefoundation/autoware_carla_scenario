"""A batch's cases share one traffic backend, each with its own traffic
parameters (#3568).

The queue is built from the batch's first case, its traffic backend too: what
the backend is built with (``traffic.backend``, ``traffic.options``,
``traffic_manager.port``) the cases must share, and is refused up front when
they do not; how its road users behave (``traffic.vehicles``,
``.pedestrians``, ``.bicycles``) is each case's own, handed to the backend
before the case runs and recorded as the run's.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from omegaconf import DictConfig

from autoware_carla_scenario import ScenarioQueue, ScenarioRunner
from autoware_carla_scenario.traffic import (
    TrafficBackend,
    TrafficParameters,
    VehicleParameters,
)
from autoware_carla_scenario.traffic.parameters import Spread, run_parameters

from .test_runner_teardown import _Ego, _npc_monitor
from .test_scenario_runner import _mock_scenario

_SCENARIO = "traffic_light_compliance/traffic_light_compliance"


class _SpeedBackend(TrafficBackend):
    """A backend honouring ``speed_factor``, which notes, as each run starts,
    the speed factor it drives with and the one the run recorded."""

    name = "speed_fake"

    def __init__(self) -> None:
        self.started: list[tuple[Any, Any]] = []

    def supported_vehicle_parameters(self) -> set[str]:
        return {"speed_factor"}

    def start(self, world: Any, *, skip_actor_ids: Collection[int] = ()) -> None:
        recorded = run_parameters()
        assert recorded is not None
        self.started.append(
            (self.vehicle_parameters.speed_factor, recorded[0].speed_factor)
        )


def _speed(mean: float) -> TrafficParameters:
    return TrafficParameters(vehicles=VehicleParameters(speed_factor=Spread(mean)))


def _scenario() -> MagicMock:
    """A stand-in scenario of three ticks, as test_runner_teardown runs one."""
    scenario = _mock_scenario()
    scenario.random_seed = 0
    scenario.STABILIZE_TICKS = 2
    scenario._pass_conditions = []
    scenario._fail_conditions = []
    scenario._pre_tick_actions = []
    scenario._post_tick_actions = []
    scenario._pre_tick_callbacks = []
    scenario._post_tick_callbacks = []
    scenario.is_done.side_effect = [False, False, False, True]
    scenario.create_ego.return_value = _Ego()
    return scenario


@pytest.fixture
def queue_on(tmp_path: Path) -> Iterator[Any]:
    """A function giving a queue whose runner is a real ScenarioRunner on
    stand-ins (no CARLA), driving traffic with *backend*."""

    def make(backend: TrafficBackend) -> ScenarioQueue:
        with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
            runner = ScenarioRunner(
                MagicMock(), output_dir=tmp_path, traffic_backend=backend
            )
        world = MagicMock()
        frame = {"n": 0}

        def tick() -> None:
            frame["n"] += 1

        world.tick.side_effect = tick
        world.get_snapshot.side_effect = lambda: SimpleNamespace(frame=frame["n"])
        runner._world = world
        runner._pace_tick = lambda: None  # type: ignore[method-assign]
        with patch("autoware_carla_scenario.scenario_queue.CarlaServerManager"):
            queue = ScenarioQueue(output_dir=tmp_path, traffic_backend=backend)
        queue._runner = runner
        return queue

    with (
        patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
        patch("autoware_carla_scenario.scenario_runner.CoverageCollector"),
        patch("autoware_carla_scenario.scenario_runner._write_result"),
        patch("autoware_carla_scenario.scenario_runner._record_run"),
        patch(
            "autoware_carla_scenario.scenario_runner._collision_event_monitor",
            new=MagicMock(return_value=_npc_monitor()),
        ),
        patch("autoware_carla_scenario.scenario_runner._ScenarioClock") as clock,
        patch("autoware_carla_scenario.scenario_runner.TrajectoryRecorder"),
    ):
        clock.return_value.simulated = 0.1
        yield make


def test_each_case_runs_with_its_own_speed_factor_and_records_it(
    queue_on: Any,
) -> None:
    """Two cases drawing different ``traffic.vehicles.speed_factor`` each
    drive with their own, and their runs record what they drove with; a case
    queued without its own runs with the backend's own as it was built."""
    backend = _SpeedBackend()
    backend.set_vehicle_parameters(VehicleParameters(speed_factor=Spread(0.8)))
    queue = queue_on(backend)
    queue.add(_scenario(), traffic=_speed(0.8))
    queue.add(_scenario(), traffic=_speed(1.3))
    queue.add(_scenario())
    queue.add(_scenario(), traffic=_speed(1.1))

    results = queue.run_all(release=True)

    assert [r.passed for r in results] == [True] * 4
    assert backend.started == [
        (Spread(0.8), Spread(0.8)),
        (Spread(1.3), Spread(1.3)),
        (Spread(0.8), Spread(0.8)),
        (Spread(1.1), Spread(1.1)),
    ]


def test_a_queue_with_no_case_parameters_leaves_its_backend_as_built(
    queue_on: Any,
) -> None:
    backend = _SpeedBackend()
    backend.set_vehicle_parameters(VehicleParameters(speed_factor=Spread(0.9)))
    built = backend._vehicle_parameters
    queue = queue_on(backend)
    queue.add(_scenario())
    queue.add(_scenario())

    queue.run_all()

    assert backend._vehicle_parameters is built
    assert backend.started == [(Spread(0.9), Spread(0.9))] * 2


def test_a_case_parameter_the_backend_refuses_errors_that_case_alone(
    queue_on: Any,
) -> None:
    """A parameter the queue's backend does not support fails the case it was
    given with, as building the backend with it would, and the next case
    runs with its own."""
    backend = _SpeedBackend()
    queue = queue_on(backend)
    queue.add(
        _scenario(),
        traffic=TrafficParameters(vehicles=VehicleParameters(min_gap_m=Spread(2.0))),
    )
    queue.add(_scenario(), traffic=_speed(1.2))

    results = queue.run_all(continue_on_error=True)

    assert queue.errored_indices() == [0]
    assert "min_gap_m" in results[0].message
    assert backend.started == [(Spread(1.2), Spread(1.2))]


class _OverridingBackend(_SpeedBackend):
    """A :class:`_SpeedBackend` that, in the runs it is told to, changes the
    speed factor mid-run as a TrafficParametersAction does
    (:meth:`override_vehicle_parameters`), and puts the run's own back when
    the run closes, as the built-in backends do."""

    name = "overriding_fake"

    def __init__(self, override_in: set[int]) -> None:
        super().__init__()
        self._override_in = override_in
        self._ticked = False
        #: The speed factor each overridden run drove with after the override.
        self.overridden: list[Any] = []

    def supported_vehicle_overrides(self) -> set[str]:
        return {"speed_factor"}

    def override_vehicle_parameters(
        self, world: Any, overrides: VehicleParameters
    ) -> None:
        self._remember_parameters()
        self._vehicle_parameters = self.vehicle_parameters.overridden_by(overrides)

    def start(self, world: Any, *, skip_actor_ids: Collection[int] = ()) -> None:
        super().start(world, skip_actor_ids=skip_actor_ids)
        self._ticked = False

    def tick(self, world: Any, elapsed: float) -> None:
        if not self._ticked and len(self.started) - 1 in self._override_in:
            self._ticked = True
            self.override_vehicle_parameters(
                world, VehicleParameters(speed_factor=Spread(2.0))
            )
            self.overridden.append(self.vehicle_parameters.speed_factor)

    def close(self) -> None:
        self._restore_parameters()


def test_a_mid_run_override_does_not_leak_into_the_next_case(
    queue_on: Any,
) -> None:
    """A case whose run changes the speed factor (a TrafficParametersAction)
    leaves the next case to run with its own -- given, or the backend's as
    built -- and that is what the next run records."""
    backend = _OverridingBackend(override_in={0, 1})
    backend.set_vehicle_parameters(VehicleParameters(speed_factor=Spread(0.9)))
    queue = queue_on(backend)
    # Overridden in its run, and followed by a case without its own.
    queue.add(_scenario(), traffic=_speed(0.8))
    # Without its own, overridden in its run too.
    queue.add(_scenario())
    queue.add(_scenario())
    queue.add(_scenario(), traffic=_speed(1.3))

    results = queue.run_all(release=True)

    assert [r.passed for r in results] == [True] * 4
    assert backend.started == [
        (Spread(0.8), Spread(0.8)),
        (Spread(0.9), Spread(0.9)),
        (Spread(0.9), Spread(0.9)),
        (Spread(1.3), Spread(1.3)),
    ]
    # Each overridden run did drive with the override.
    assert backend.overridden == [Spread(2.0), Spread(2.0)]


# ---------------------------------------------------------------------------
# The batch: each case's parameters reach the queue; what cannot vary is refused
# ---------------------------------------------------------------------------


def _compose(*overrides: str) -> DictConfig:
    from autoware_carla_scenario.examples import run

    return run._compose_config(_SCENARIO, list(overrides))


def test_traffic_parameters_are_the_case_s_own() -> None:
    from autoware_carla_scenario.examples import run

    slow = run.traffic_parameters(_compose("traffic.vehicles.speed_factor.mean=0.8"))
    fast = run.traffic_parameters(_compose("traffic.vehicles.speed_factor.mean=1.3"))

    assert slow.vehicles.speed_factor == Spread(0.8)
    assert fast.vehicles.speed_factor == Spread(1.3)


def test_cases_differing_only_in_traffic_parameters_are_accepted() -> None:
    from autoware_carla_scenario.examples import run

    run.check_batch_configs(
        [
            _compose("traffic.vehicles.speed_factor.mean=0.8"),
            _compose(
                "traffic.vehicles.speed_factor.mean=1.3",
                "traffic.vehicles.speed_factor.std=0.1",
            ),
            # The default port, given or left null, is one port.
            _compose("traffic_manager.port=8100"),
        ],
        ["slow", "fast", "default"],
    )


@pytest.mark.parametrize(
    ("first", "second", "key", "found"),
    [
        (
            ["traffic_manager.port=8000", "traffic.vehicles.speed_factor.mean=0.8"],
            ["traffic_manager.port=8100", "traffic.vehicles.speed_factor.mean=1.3"],
            "traffic_manager.port",
            "8000 in A; 8100 in B",
        ),
        (
            [],
            ["traffic=none"],
            "traffic.backend",
            "'traffic_manager' in A; 'none' in B",
        ),
        (
            [],
            ["traffic.options.port=8200"],
            "traffic.options.port",
            "8100 in A; 8200 in B",
        ),
    ],
)
def test_cases_needing_another_backend_are_refused_naming_key_and_cases(
    first: list[str], second: list[str], key: str, found: str
) -> None:
    from autoware_carla_scenario.examples import run

    with pytest.raises(run.RunConfigError) as refused:
        run.check_batch_configs([_compose(*first), _compose(*second)], ["A", "B"])
    message = str(refused.value)
    assert f"must share one traffic backend, but {key} differs: {found}." in message


def test_a_config_without_the_traffic_group_compares_by_its_port() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run

    def legacy(port: Any) -> DictConfig:
        return OmegaConf.create({"traffic_manager": {"port": port}})

    run.check_batch_traffic([legacy(None), legacy(8100)])
    with pytest.raises(run.RunConfigError, match=r"traffic_manager\.port differs"):
        run.check_batch_traffic([legacy(8100), legacy(8000)])


def test_a_batch_queues_each_case_with_its_own_traffic_parameters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_batch hands each case's own parameters to the queue built from the
    first case (the batch's ``queue.add(..., traffic=...)``)."""
    from autoware_carla_scenario.examples import run

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    compose = run._compose_config
    speeds = {"lane_change/left": "0.8", "lane_change_fail/right": "1.3"}

    def composed(name: str, overrides: list[str]) -> DictConfig:
        return compose(
            name, [*overrides, f"traffic.vehicles.speed_factor.mean={speeds[name]}"]
        )

    added: list[Any] = []

    class FakeQueue:
        def __init__(self, **_: object) -> None:
            pass

        def add(self, scenario: object, *, traffic: Any = None, **_: object) -> None:
            added.append(traffic)

        def __enter__(self) -> FakeQueue:
            return self

        def __exit__(self, *_: object) -> None:
            pass

        def run_all(self, **_: object) -> list[object]:
            return []

        def errored_indices(self) -> list[int]:
            return []

    monkeypatch.setattr(run, "_compose_config", composed)
    monkeypatch.setattr(run, "build_scenario", lambda cfg, **_: (None, object()))
    monkeypatch.setattr(run, "ScenarioQueue", FakeQueue)
    monkeypatch.setattr(
        run,
        "resolve_map_paths",
        lambda _m: SimpleNamespace(
            install_xodr=None,
            overwrite_xodr=False,
            opendrive_path=None,
            lanelet2_path=None,
            name="M",
            projector_type=None,
        ),
    )
    monkeypatch.setattr(run, "build_traffic_backend", lambda _cfg: None)
    monkeypatch.setattr(run, "_make_batch_output_dir", lambda: None)
    monkeypatch.setattr(run, "_print_summary", lambda *a, **k: True)

    with pytest.raises(SystemExit):
        run.run_batch(list(speeds), [])

    assert [t.vehicles.speed_factor for t in added] == [Spread(0.8), Spread(1.3)]
