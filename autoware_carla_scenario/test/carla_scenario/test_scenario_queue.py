"""Unit tests for ScenarioQueue."""

from __future__ import annotations

import gc
import sys
import weakref
from pathlib import Path
from unittest.mock import MagicMock, patch

import typesafe_carla.carla as carla
import pytest

from autoware_carla_scenario import (
    BaseScenario,
    EgoConfig,
    ScenarioQueue,
    ScenarioResult,
    ScenarioRunner,
    SpawnTransform,
)
from autoware_carla_scenario.run_outputs import run_output_paths
from autoware_carla_scenario.scenario_runner import _run_file_stem
from autoware_carla_scenario.slurm.stems import sequential_stems


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ego_config() -> EgoConfig:
    return EgoConfig(
        spawn_location=SpawnTransform(carla.Transform(carla.Location(x=0, y=0, z=0))),
        vehicle_type="vehicle.mini.cooper",
    )


def _position(order: list[object], scenario: object) -> int:
    """Where *scenario* first ran in *order*, by identity: the fakes keep the
    scenarios themselves, not their id(), which CPython hands out again once
    a released scenario is freed (a later scenario then took its position)."""
    return next(i for i, seen in enumerate(order) if seen is scenario)


class _NullScenario(BaseScenario):
    """Minimal scenario: setup is a no-op, is_done always returns True."""

    def setup(self) -> None:
        pass

    def is_done(self) -> bool:
        return True


class _HeavyScenario(_NullScenario):
    """A scenario holding what a run leaves behind (a stand-in for its
    entities, conditions and the ego's driver)."""

    payload: bytearray

    def __init__(self, ego_config: EgoConfig) -> None:
        super().__init__(ego_config)
        self.payload = bytearray(1 << 20)


class _RecordingRunner:
    """A runner that keeps no scenario: it records, when each one starts,
    which scenarios it ran before are still alive.  (A MagicMock keeps every
    argument it was called with.)"""

    def __init__(self) -> None:
        self._ran: list[weakref.ref[BaseScenario]] = []
        self.alive_before: list[list[int]] = []
        self.timeouts: list[float | None] = []
        self.results: list[ScenarioResult] = []

    def run_scenario(
        self,
        scenario: BaseScenario,
        *,
        timeout_seconds: float | None = None,
        case: object = None,
        reset_world: bool = True,
    ) -> ScenarioResult:
        gc.collect()
        self.alive_before.append(
            [k for k, ref in enumerate(self._ran) if ref() is not None]
        )
        self._ran.append(weakref.ref(scenario))
        self.timeouts.append(timeout_seconds)
        result = ScenarioResult(passed=True, message="ok", elapsed_seconds=0.0)
        self.results.append(result)
        return result

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        pass


class _SecondCaseRaises:
    """A runner whose run of one scenario (``failing``) raises *error* on
    every attempt; it records which scenarios it ran, by position, and when
    it reloaded the world."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.failing: BaseScenario | None = None
        self.order: list[object] = []
        self.ran: list[int] = []
        self.events: list[str] = []

    def run_scenario(self, scenario: BaseScenario, **_: object) -> ScenarioResult:
        if not any(seen is scenario for seen in self.order):
            self.order.append(scenario)
        self.ran.append(_position(self.order, scenario))
        self.events.append("run")
        if scenario is self.failing:
            raise self.error
        return ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0)

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        self.events.append("reset")


class _RaisesThenRuns:
    """A runner whose first *run_failures* runs raise, and whose first
    *reset_failures* resets do; it records each run (by position, with the
    reset_world it was given) and each reset (with the name it was given)."""

    def __init__(self, *, run_failures: int = 1, reset_failures: int = 0) -> None:
        self.run_failures = run_failures
        self.reset_failures = reset_failures
        self.order: list[object] = []
        self.events: list[tuple[str, object]] = []

    def run_scenario(
        self, scenario: BaseScenario, *, reset_world: bool = True, **_: object
    ) -> ScenarioResult:
        if not any(seen is scenario for seen in self.order):
            self.order.append(scenario)
        self.events.append(("run", (_position(self.order, scenario), reset_world)))
        if self.run_failures > 0:
            self.run_failures -= 1
            raise RuntimeError("RPC timed out")
        return ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0)

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        self.events.append(("reset", scenario_name))
        if self.reset_failures > 0:
            self.reset_failures -= 1
            raise RuntimeError("reset failed")


class _ResetsAtItsEnd:
    """A runner like the real one: a run asked to reset the world at its end
    (``reset_world=True``) does, after it has its verdict.  The runs of the
    scenarios at the positions in *failing* raise; *reset_outcomes* says, call
    by call, whether a reset raises (a reset past its end succeeds).  It
    records each run (by position, with its verdict or "raised") and each
    reset ("reset" or "reset failed")."""

    def __init__(
        self, *, failing: tuple[int, ...] = (), reset_outcomes: tuple[bool, ...] = ()
    ) -> None:
        self.failing = failing
        self.reset_outcomes = list(reset_outcomes)
        self.order: list[object] = []
        self.events: list[str] = []

    def run_scenario(
        self, scenario: BaseScenario, *, reset_world: bool = True, **_: object
    ) -> ScenarioResult:
        if not any(seen is scenario for seen in self.order):
            self.order.append(scenario)
        position = _position(self.order, scenario)
        if position in self.failing:
            self.events.append(f"run {position} raised")
            raise RuntimeError("no ground under the spawn point")
        self.events.append(f"run {position} passed")
        result = ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0)
        if reset_world:
            self.reset_world(type(scenario).__name__)
        return result

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        fails = self.reset_outcomes.pop(0) if self.reset_outcomes else False
        if fails:
            self.events.append("reset failed")
            raise RuntimeError("load_world timed out")
        self.events.append("reset")


def _make_queue_with_mock_runner() -> tuple[ScenarioQueue, MagicMock]:
    """Return a ScenarioQueue whose internal runner is a MagicMock.

    The server is also mocked so no real CARLA connection is attempted.
    """
    with (
        patch(
            "autoware_carla_scenario.scenario_queue.CarlaServerManager"
        ) as mock_server_cls,
        patch(
            "autoware_carla_scenario.scenario_queue.ScenarioRunner"
        ) as mock_runner_cls,
    ):
        mock_server_cls.return_value = MagicMock()
        mock_runner = MagicMock(spec=ScenarioRunner)
        mock_runner_cls.return_value = mock_runner

        queue = ScenarioQueue(map_name="Town10HD_Opt")
        queue.start()  # sets self._runner to mock_runner

    return queue, mock_runner


# ---------------------------------------------------------------------------
# ScenarioQueue – unit tests (no CARLA required)
# ---------------------------------------------------------------------------


class TestScenarioQueueUnit:
    def test_start_drops_the_map_an_earlier_queue_left(self) -> None:
        """A queue with no Lanelet2 map builds no MapManager map, and must not
        run on the one an earlier queue of this process left there: the runs
        read that map (run_carla_map) for snaps, spawns and the map's name."""
        from autoware_carla_scenario.coordinate.map_manager import MapManager

        found = MapManager._instance
        try:
            MapManager.reset()
            MapManager.get_instance()._carla_map = MagicMock(name="Odaiba map")
            _make_queue_with_mock_runner()  # map_name only: no Lanelet2 map
            assert MapManager.get_instance().carla_map is None
        finally:
            MapManager._instance = found

    def test_negative_cooldown_max_retries_is_refused(self) -> None:
        with pytest.raises(ValueError, match="cooldown_max_retries must be >= 0"):
            ScenarioQueue(cooldown_max_retries=-1)

    @pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan")])
    def test_a_default_timeout_that_never_fires_is_refused(
        self, seconds: float
    ) -> None:
        # Before the server is made, not once each case (and each retry) has
        # spawned its ego (#2287).
        with (
            patch(
                "autoware_carla_scenario.scenario_queue.CarlaServerManager"
            ) as server,
            pytest.raises(
                ValueError, match=r"^timeout_seconds must be positive and finite"
            ),
        ):
            ScenarioQueue(timeout_seconds=seconds)
        server.assert_not_called()

    @pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan")])
    def test_a_case_timeout_that_never_fires_is_refused_and_not_added(
        self, seconds: float
    ) -> None:
        queue = ScenarioQueue()
        with pytest.raises(
            ValueError, match=r"^timeout_seconds must be positive and finite"
        ):
            queue.add(_NullScenario(_make_ego_config()), timeout_seconds=seconds)
        assert len(queue) == 0
        assert queue._timeouts == {}

    def test_a_scenario_queued_twice_is_refused(self) -> None:
        # Its timeout, case and stem are kept by the object: a second add
        # merged them into the first's, and both runs wrote under one stem
        # (#2936).
        queue = ScenarioQueue()
        scenario = _NullScenario(_make_ego_config())
        queue.add(scenario, timeout_seconds=10.0, file_stem="case_a")
        with pytest.raises(ValueError, match="queued already"):
            queue.add(scenario, timeout_seconds=20.0, file_stem="case_b")
        assert len(queue) == 1
        assert queue._stems == {id(scenario): "case_a"}
        assert queue._timeouts == {id(scenario): 10.0}

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({"cooldown_max_retries": 1.5}, "cooldown_max_retries must be a whole"),
            ({"cooldown_max_retries": True}, "cooldown_max_retries must be a whole"),
            ({"cooldown_seconds": float("inf")}, "cooldown_seconds must be finite"),
            ({"cooldown_seconds": float("nan")}, "cooldown_seconds must be finite"),
            ({"cooldown_seconds": True}, "cooldown_seconds"),
            ({"cooldown_seconds": -1.0}, "cooldown_seconds must be >= 0"),
        ],
    )
    def test_a_cooldown_run_all_cannot_use_is_refused(
        self, options: dict, match: str
    ) -> None:
        # Taken, they failed inside run_all(), after CARLA started (#2936).
        with pytest.raises(ValueError, match=match):
            ScenarioQueue(**options)

    @pytest.mark.parametrize("cooldown", [1e18, 1e308])
    def test_a_cooldown_too_long_to_count_is_refused(self, cooldown: float) -> None:
        # Finite, so taken: the wait before every case but the first raised
        # a bare OverflowError counting its 0.1 s steps, after CARLA started.
        with pytest.raises(ValueError, match="cooldown_seconds is too long"):
            ScenarioQueue(server=MagicMock(), cooldown_seconds=cooldown)

    def test_the_longest_cooldown_taken_can_be_counted(self) -> None:
        import math

        from autoware_carla_scenario.scenario_queue import check_cooldown_seconds

        longest = 9.223372036854775e17  # the largest float * 10 below 2**63 - 1
        if sys.maxsize < 2**63 - 1:  # a 32-bit host (Pyodide's wasm32)
            longest = 214748364.69999996
        check_cooldown_seconds("cooldown_seconds", longest)
        steps = max(1, int(longest * 10))
        assert len(range(steps)) == steps
        with pytest.raises(ValueError, match="too long to wait out"):
            check_cooldown_seconds(
                "cooldown_seconds", math.nextafter(longest, math.inf)
            )

    def test_the_cooldown_bound_is_the_hosts_ssize_t(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # #3570: on wasm32 sys.maxsize is 2**31 - 1, and len(range()) of more
        # steps than that overflows.
        from autoware_carla_scenario import scenario_queue

        assert scenario_queue._MAX_COOLDOWN_STEPS == sys.maxsize
        monkeypatch.setattr(scenario_queue, "_MAX_COOLDOWN_STEPS", 2**31 - 1)
        scenario_queue.check_cooldown_seconds("cooldown_seconds", 214748364.6)
        with pytest.raises(ValueError, match="fewer than 2147483647"):
            scenario_queue.check_cooldown_seconds("cooldown_seconds", 214748364.8)

    def test_empty_queue_len_is_zero(self) -> None:
        queue = ScenarioQueue()
        assert len(queue) == 0

    def test_add_increases_length(self) -> None:
        queue = ScenarioQueue()
        assert len(queue) == 0
        queue.add(_NullScenario(_make_ego_config()))
        assert len(queue) == 1
        queue.add(_NullScenario(_make_ego_config()))
        assert len(queue) == 2

    def test_run_all_raises_if_not_started(self) -> None:
        queue = ScenarioQueue()
        queue.add(_NullScenario(_make_ego_config()))
        with pytest.raises(RuntimeError, match="started"):
            queue.run_all()

    def test_result_for_raises_before_run_all(self) -> None:
        queue = ScenarioQueue()
        scenario = _NullScenario(_make_ego_config())
        queue.add(scenario)
        with pytest.raises(KeyError):
            queue.result_for(scenario)

    def test_run_all_calls_run_scenario_for_each(self) -> None:
        queue, mock_runner = _make_queue_with_mock_runner()
        s1 = _NullScenario(_make_ego_config())
        s2 = _NullScenario(_make_ego_config())
        queue.add(s1)
        queue.add(s2)

        expected = ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0)
        mock_runner.run_scenario.return_value = expected

        results = queue.run_all()

        assert mock_runner.run_scenario.call_count == 2
        assert results == [expected, expected]

    def test_run_all_preserves_order(self) -> None:
        queue, mock_runner = _make_queue_with_mock_runner()
        scenarios = [_NullScenario(_make_ego_config()) for _ in range(3)]
        for s in scenarios:
            queue.add(s)

        expected_results = [
            ScenarioResult(passed=True, message=f"r{i}", elapsed_seconds=float(i))
            for i in range(3)
        ]
        mock_runner.run_scenario.side_effect = expected_results

        results = queue.run_all()
        assert results == expected_results

    def test_result_for_returns_correct_result(self) -> None:
        queue, mock_runner = _make_queue_with_mock_runner()
        s1 = _NullScenario(_make_ego_config())
        s2 = _NullScenario(_make_ego_config())
        queue.add(s1)
        queue.add(s2)

        r1 = ScenarioResult(passed=True, message="s1", elapsed_seconds=1.0)
        r2 = ScenarioResult(passed=False, message="s2", elapsed_seconds=2.0)
        mock_runner.run_scenario.side_effect = [r1, r2]

        queue.run_all()

        assert queue.result_for(s1) is r1
        assert queue.result_for(s2) is r2

    def test_run_all_passes_correct_scenario_to_runner(self) -> None:
        queue, mock_runner = _make_queue_with_mock_runner()
        s1 = _NullScenario(_make_ego_config())
        s2 = _NullScenario(_make_ego_config())
        queue.add(s1)
        queue.add(s2)
        mock_runner.run_scenario.return_value = ScenarioResult(
            passed=True, message="ok", elapsed_seconds=0.0
        )

        queue.run_all()

        called_scenarios = [
            call.args[0] for call in mock_runner.run_scenario.call_args_list
        ]
        assert called_scenarios[0] is s1
        assert called_scenarios[1] is s2

    def test_run_all_passes_each_scenarios_own_timeout(self) -> None:
        queue, mock_runner = _make_queue_with_mock_runner()
        s1 = _NullScenario(_make_ego_config())
        s2 = _NullScenario(_make_ego_config())
        queue.add(s1, timeout_seconds=1.5)
        queue.add(s2)
        mock_runner.run_scenario.return_value = ScenarioResult(
            passed=True, message="ok", elapsed_seconds=0.0
        )

        queue.run_all()

        timeouts = [
            call.kwargs["timeout_seconds"]
            for call in mock_runner.run_scenario.call_args_list
        ]
        assert timeouts == [1.5, None]  # None: the runner's own default

    def test_run_all_passes_each_scenarios_odd_case(self) -> None:
        queue, mock_runner = _make_queue_with_mock_runner()
        s1 = _NullScenario(_make_ego_config())
        s2 = _NullScenario(_make_ego_config())
        case = (MagicMock(), MagicMock())
        queue.add(s1, case=case)
        queue.add(s2)
        mock_runner.run_scenario.return_value = ScenarioResult(
            passed=True, message="ok", elapsed_seconds=0.0
        )

        queue.run_all()

        cases = [
            call.kwargs["case"] for call in mock_runner.run_scenario.call_args_list
        ]
        assert cases == [case, None]

    def test_the_world_is_reset_after_every_scenario_but_the_last(self) -> None:
        """By the queue, before the next case (#1941): the runner never resets
        at the end of its run."""
        queue, mock_runner = _make_queue_with_mock_runner()
        for _ in range(3):
            queue.add(_NullScenario(_make_ego_config()))
        mock_runner.run_scenario.return_value = ScenarioResult(
            passed=True, message="ok", elapsed_seconds=0.0
        )

        queue.run_all()

        resets = [
            call.kwargs["reset_world"]
            for call in mock_runner.run_scenario.call_args_list
        ]
        assert resets == [False, False, False]
        assert mock_runner.reset_world.call_count == 2

    def test_a_second_run_all_first_resets_the_world_the_first_left(self) -> None:
        queue, mock_runner = _make_queue_with_mock_runner()
        queue.add(_NullScenario(_make_ego_config()))
        mock_runner.run_scenario.return_value = ScenarioResult(
            passed=True, message="ok", elapsed_seconds=0.0
        )

        queue.run_all()
        mock_runner.reset_world.assert_not_called()
        queue.run_all()

        mock_runner.reset_world.assert_called_once_with("_NullScenario", strict=True)

    def test_a_releasing_run_lets_go_of_each_scenario_once_it_has_run(
        self,
    ) -> None:
        queue = ScenarioQueue(server=MagicMock())
        runner = _RecordingRunner()
        queue._runner = runner  # type: ignore[assignment]
        refs = []
        for k in range(4):
            scenario = _HeavyScenario(_make_ego_config())
            refs.append(weakref.ref(scenario))
            queue.add(scenario, timeout_seconds=float(k + 1), case=MagicMock())
        del scenario

        results = queue.run_all(release=True)

        # While each case ran, every case before it was already gone.
        assert runner.alive_before == [[], [], [], []]
        assert runner.timeouts == [1.0, 2.0, 3.0, 4.0]
        assert results == runner.results
        gc.collect()
        assert all(ref() is None for ref in refs)
        assert len(queue) == 0
        assert queue._timeouts == {} and queue._cases == {}
        assert queue._scenario_results == {}

    def test_a_releasing_run_retries_with_the_same_scenario(self) -> None:
        """A retry gets the scenario, timeout and case it was added with,
        though the queue has let go of them by then."""

        class _FailsOnce(_RecordingRunner):
            def __init__(self) -> None:
                super().__init__()
                self.calls: list[tuple[int, float | None, object]] = []

            def run_scenario(
                self, scenario, *, timeout_seconds=None, case=None, reset_world=True
            ):  # noqa: ANN001, ANN202
                self.calls.append((id(scenario), timeout_seconds, case))
                if len(self.calls) == 1:
                    raise RuntimeError("CARLA went away")
                return super().run_scenario(
                    scenario,
                    timeout_seconds=timeout_seconds,
                    case=case,
                    reset_world=reset_world,
                )

        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=1)
        runner = _FailsOnce()
        queue._runner = runner  # type: ignore[assignment]
        scenario = _HeavyScenario(_make_ego_config())
        case = MagicMock()
        queue.add(scenario, timeout_seconds=7.0, case=case)

        results = queue.run_all(release=True)

        assert len(results) == 1
        assert runner.calls == [(id(scenario), 7.0, case)] * 2

    def test_a_releasing_run_that_fails_leaves_nothing_keyed(self) -> None:
        """A case that fails every attempt ends the run; the cases after it
        are out of the queue and leave nothing keyed by their ids."""

        class _AlwaysFails(_RecordingRunner):
            def run_scenario(self, scenario, **_):  # noqa: ANN001, ANN003, ANN202
                raise RuntimeError("no")

        queue = ScenarioQueue(server=MagicMock())
        queue._runner = _AlwaysFails()  # type: ignore[assignment]
        for k in range(3):
            queue.add(
                _HeavyScenario(_make_ego_config()),
                timeout_seconds=float(k + 1),
                case=MagicMock(),
            )

        with pytest.raises(RuntimeError, match="failed after 1 attempt"):
            queue.run_all(release=True)

        assert len(queue) == 0
        assert queue._timeouts == {} and queue._cases == {}

    def test_a_releasing_run_cut_short_by_ctrl_c_leaves_nothing_keyed(
        self,
    ) -> None:
        """Ctrl-C in the first case ends the run: the cases not run yet are
        out of the queue, and leave no timeout, case or stem keyed by their
        ids, which a later scenario could take (#2747)."""

        class _Interrupted(_RecordingRunner):
            def run_scenario(self, scenario, **_):  # noqa: ANN001, ANN003, ANN202
                raise KeyboardInterrupt

        queue = ScenarioQueue(server=MagicMock())
        queue._runner = _Interrupted()  # type: ignore[assignment]
        for k in range(3):
            queue.add(
                _HeavyScenario(_make_ego_config()),
                timeout_seconds=float(k + 1),
                case=MagicMock(),
                file_stem=f"case{k}",
            )

        with pytest.raises(KeyboardInterrupt):
            queue.run_all(release=True)

        assert len(queue) == 0
        assert queue._timeouts == {} and queue._cases == {} and queue._stems == {}

    def test_a_releasing_run_whose_on_result_raises_leaves_nothing_keyed(
        self,
    ) -> None:
        """What on_result raises ends the run as Ctrl-C does (#2747)."""

        def on_result(index: int, result: ScenarioResult) -> None:
            raise OSError("cannot write the summary")

        class _Passes(_RecordingRunner):
            def run_scenario(self, scenario, **_):  # noqa: ANN001, ANN003, ANN202
                return ScenarioResult(passed=True, message="ok", elapsed_seconds=0.0)

        queue = ScenarioQueue(server=MagicMock())
        queue._runner = _Passes()  # type: ignore[assignment]
        for k in range(3):
            queue.add(
                _HeavyScenario(_make_ego_config()),
                timeout_seconds=float(k + 1),
                case=MagicMock(),
                file_stem=f"case{k}",
            )

        with pytest.raises(OSError, match="summary"):
            queue.run_all(release=True, on_result=on_result)

        assert len(queue) == 0
        assert queue._timeouts == {} and queue._cases == {} and queue._stems == {}

    @staticmethod
    def _queue_whose_second_case_cannot_run(
        error: BaseException, *, retries: int = 1, cases: int = 3
    ) -> tuple[ScenarioQueue, "_SecondCaseRaises", list[BaseScenario]]:
        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=retries)
        runner = _SecondCaseRaises(error)
        queue._runner = runner  # type: ignore[assignment]
        scenarios: list[BaseScenario] = [
            _NullScenario(_make_ego_config()) for _ in range(cases)
        ]
        for scenario in scenarios:
            queue.add(scenario)
        runner.failing = scenarios[1]
        return queue, runner, scenarios

    @pytest.mark.parametrize("release", [False, True])
    def test_a_run_that_continues_on_error_records_the_case_and_goes_on(
        self, release: bool
    ) -> None:
        """A case that raises on every attempt is a failed result naming the
        error; the world is reloaded and the next case runs."""
        queue, runner, scenarios = self._queue_whose_second_case_cannot_run(
            RuntimeError("ground_projection returned no hit at (1.0, 2.0)")
        )

        results = queue.run_all(release=release, continue_on_error=True)

        assert len(results) == 3
        assert results[0].passed and results[2].passed
        assert not results[1].passed
        assert results[1].message == (
            "Errored after 2 attempt(s): RuntimeError: "
            "ground_projection returned no hit at (1.0, 2.0)"
        )
        # Both attempts of the second case, then the third case.
        assert runner.ran == [0, 1, 1, 2]
        assert queue.errored_indices() == [1]
        # Reset before every attempt that follows a run: the second case's
        # first, its retry, and the third case's first.
        assert runner.events == [
            "run",
            "reset",
            "run",
            "reset",
            "run",
            "reset",
            "run",
        ]
        if not release:
            assert queue.result_for(scenarios[1]) is results[1]

    def test_on_result_hears_each_case_as_it_ends_errored_or_not(self) -> None:
        """#1566: a batch writes its summary from it, case by case; a retried
        case is heard once, after its last attempt, and an errored one is
        among the errored indices by then."""
        queue, runner, _ = self._queue_whose_second_case_cannot_run(RuntimeError("no"))
        heard: list[tuple[int, bool, list[int], int]] = []

        def on_result(index: int, result: ScenarioResult) -> None:
            heard.append(
                (index, result.passed, queue.errored_indices(), len(runner.ran))
            )

        results = queue.run_all(continue_on_error=True, on_result=on_result)

        assert heard == [(0, True, [], 1), (1, False, [1], 3), (2, True, [1], 4)]
        assert [r.passed for r in results] == [True, False, True]

    def test_what_on_result_raises_ends_the_run_and_is_no_failed_attempt(
        self,
    ) -> None:
        queue, runner, _ = self._queue_whose_second_case_cannot_run(RuntimeError("no"))

        def on_result(index: int, _result: ScenarioResult) -> None:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            queue.run_all(continue_on_error=True, on_result=on_result)

        assert runner.ran == [0]

    def test_an_errored_last_case_leaves_the_world_to_the_next_run(self) -> None:
        queue, runner, _ = self._queue_whose_second_case_cannot_run(
            RuntimeError("no"), retries=0, cases=2
        )

        results = queue.run_all(continue_on_error=True)

        assert [r.passed for r in results] == [True, False]
        assert queue.errored_indices() == [1]
        assert runner.events == ["run", "reset", "run"]
        assert queue._world_dirty

    def test_a_run_forgets_the_errors_of_the_last(self) -> None:
        queue, runner, _ = self._queue_whose_second_case_cannot_run(
            RuntimeError("no"), retries=0
        )
        queue.run_all(continue_on_error=True)
        runner.failing = None

        queue.run_all(continue_on_error=True)

        assert queue.errored_indices() == []

    def test_a_run_ends_at_a_case_that_raises_by_default(self) -> None:
        queue, runner, _ = self._queue_whose_second_case_cannot_run(RuntimeError("no"))

        with pytest.raises(RuntimeError, match="failed after 2 attempt"):
            queue.run_all()

        assert runner.ran == [0, 1, 1]

    def test_a_run_after_one_that_raised_resets_the_world_first(self) -> None:
        """A run that raises out of run_all() never reaches the reset at
        the end of its run: the next run_all() resets the world before its
        first case."""
        queue, runner, _ = self._queue_whose_second_case_cannot_run(
            RuntimeError("no"), retries=0
        )
        with pytest.raises(RuntimeError, match="failed after 1 attempt"):
            queue.run_all()
        assert runner.events == ["run", "reset", "run"]
        runner.failing = None

        queue.run_all()

        assert runner.events == ["run", "reset", "run"] + ["reset", "run"] * 3

    def test_a_retry_resets_the_world_the_failed_attempt_left(self) -> None:
        """A run that raises skips its own reset: the world is reset
        before its retry, and not before a first attempt."""
        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=1)
        runner = _RaisesThenRuns()
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))
        queue.add(_NullScenario(_make_ego_config()))

        results = queue.run_all()

        assert [r.passed for r in results] == [True, True]
        assert runner.events == [
            ("run", (0, False)),
            ("reset", "_NullScenario"),
            ("run", (0, False)),
            ("reset", "_NullScenario"),
            ("run", (1, False)),
        ]

    def test_a_failed_reset_is_the_failure_of_its_attempt(self) -> None:
        """A reset before a retry that raises fails that attempt, and the
        next attempt resets again before it runs."""
        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=2)
        runner = _RaisesThenRuns(reset_failures=1)
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))

        results = queue.run_all()

        assert results[0].passed
        assert runner.events == [
            ("run", (0, False)),
            ("reset", "_NullScenario"),
            ("reset", "_NullScenario"),
            ("run", (0, False)),
        ]

    def test_a_case_whose_last_reset_fails_errors_with_that_error(self) -> None:
        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=1)
        runner = _RaisesThenRuns(reset_failures=1)
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))

        results = queue.run_all(continue_on_error=True)

        assert results[0].message == (
            "Errored after 2 attempt(s): RuntimeError: reset failed"
        )
        assert queue.errored_indices() == [0]
        assert runner.events == [("run", (0, False)), ("reset", "_NullScenario")]

    @pytest.mark.parametrize("retries", [0, 1])
    def test_a_case_that_ran_keeps_its_verdict_when_the_reset_after_it_fails(
        self, retries: int
    ) -> None:
        """#1941: the failed reset after a passed case is the failure of the
        next case's attempt, not of the case that ran, which is neither
        recorded as errored nor run again."""
        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=retries)
        runner = _ResetsAtItsEnd(reset_outcomes=(True,))
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))
        queue.add(_NullScenario(_make_ego_config()))

        results = queue.run_all(continue_on_error=True)

        assert results[0].passed
        assert results[0].message == "ok"
        assert runner.events.count("run 0 passed") == 1
        if retries == 0:
            # The second case's only attempt was the failed reset.
            assert runner.events == ["run 0 passed", "reset failed"]
            assert queue.errored_indices() == [1]
            assert results[1].message == (
                "Errored after 1 attempt(s): RuntimeError: load_world timed out"
            )
        else:
            # Its retry resets again, and runs.
            assert runner.events == [
                "run 0 passed",
                "reset failed",
                "reset",
                "run 1 passed",
            ]
            assert queue.errored_indices() == []
            assert results[1].passed

    def test_a_failed_reset_after_an_errored_case_does_not_end_the_batch(
        self,
    ) -> None:
        """#1941: with continue_on_error, the errored case is reported and the
        reset that fails after it is the next case's attempt's failure."""
        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=1)
        # Before the first case's retry; before the second case's first
        # attempt (fails); before its retry.
        runner = _ResetsAtItsEnd(failing=(0,), reset_outcomes=(False, True, False))
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))
        queue.add(_NullScenario(_make_ego_config()))
        heard: list[tuple[int, bool, list[int]]] = []

        def on_result(index: int, result: ScenarioResult) -> None:
            heard.append((index, result.passed, list(queue.errored_indices())))

        results = queue.run_all(continue_on_error=True, on_result=on_result)

        assert heard == [(0, False, [0]), (1, True, [0])]
        assert [r.passed for r in results] == [False, True]
        assert runner.events == [
            "run 0 raised",
            "reset",
            "run 0 raised",
            "reset failed",
            "reset",
            "run 1 passed",
        ]

    def test_a_failed_reset_at_the_start_of_a_run_all_is_retried(self) -> None:
        """#1941: the SLURM worker runs each case with a run_all() of its own;
        the reset of the world the last one left is the first attempt's, and
        a failed one is retried like any other."""
        queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=2)
        runner = _ResetsAtItsEnd(reset_outcomes=(True,))
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))
        (first,) = queue.run_all(release=True, continue_on_error=True)
        queue.add(_NullScenario(_make_ego_config()))

        (second,) = queue.run_all(release=True, continue_on_error=True)

        assert first.passed and second.passed
        assert queue.errored_indices() == []
        assert runner.events == [
            "run 0 passed",
            "reset failed",
            "reset",
            "run 1 passed",
        ]

    def test_between_cases_the_world_is_reset_then_the_server_cools_down(
        self,
    ) -> None:
        """#1941 review: as when the runner reset at the end of a run, the
        cooldown between two cases follows the reset, so the server settles
        after the reload; a retry waits first, then resets."""
        queue = ScenarioQueue(
            server=MagicMock(), cooldown_seconds=1.0, cooldown_max_retries=1
        )
        runner = _RaisesThenRuns(run_failures=0)
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))
        queue.add(_NullScenario(_make_ego_config()))
        queue.add(_NullScenario(_make_ego_config()))
        events = runner.events

        def wait(_seconds: float, *, desc: str) -> None:
            events.append(("wait", desc))

        with patch("autoware_carla_scenario.scenario_queue._wait_with_progress", wait):
            queue.run_all()
            runner.run_failures = 1
            queue.run_all()

        assert events == [
            ("run", (0, False)),
            ("reset", "_NullScenario"),
            ("wait", "CARLA cooldown"),
            ("run", (1, False)),
            ("reset", "_NullScenario"),
            ("wait", "CARLA cooldown"),
            ("run", (2, False)),
            # A later run_all(): its first case resets the world the last one
            # left, and cools down after it, as any case after a run (#2584).
            ("reset", "_NullScenario"),
            ("wait", "CARLA cooldown"),
            ("run", (0, False)),
            # ... and its retry waits, then resets.
            ("wait", "CARLA cooldown (retry)"),
            ("reset", "_NullScenario"),
            ("run", (0, False)),
            ("reset", "_NullScenario"),
            ("wait", "CARLA cooldown"),
            ("run", (1, False)),
            ("reset", "_NullScenario"),
            ("wait", "CARLA cooldown"),
            ("run", (2, False)),
        ]

    def test_a_retry_after_a_failed_cooldown_does_not_reset(self) -> None:
        """Between cases the world is reset before the cooldown: an attempt
        that fails in its cooldown never ran on the world it reset, and its
        retry runs on it as it is."""
        queue = ScenarioQueue(
            server=MagicMock(), cooldown_seconds=1.0, cooldown_max_retries=1
        )
        runner = _RaisesThenRuns(run_failures=0)
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))
        queue.add(_NullScenario(_make_ego_config()))
        waits: list[str] = []

        def wait(_seconds: float, *, desc: str) -> None:
            waits.append(desc)
            if len(waits) == 1:
                raise RuntimeError("CARLA did not answer")

        with patch("autoware_carla_scenario.scenario_queue._wait_with_progress", wait):
            results = queue.run_all()

        assert [r.passed for r in results] == [True, True]
        assert waits == ["CARLA cooldown", "CARLA cooldown (retry)"]
        assert runner.events == [
            ("run", (0, False)),
            ("reset", "_NullScenario"),
            ("run", (1, False)),
        ]

    def test_a_fresh_world_s_first_case_does_not_cool_down(self) -> None:
        """#2584: a local batch keeps its timing -- no cooldown before the
        first case on a freshly started server, one after each reset after."""
        queue = ScenarioQueue(server=MagicMock(), cooldown_seconds=1.0)
        runner = _RaisesThenRuns(run_failures=0)
        queue._runner = runner  # type: ignore[assignment]
        for _ in range(3):
            queue.add(_NullScenario(_make_ego_config()))
        events = runner.events

        def wait(_seconds: float, *, desc: str) -> None:
            events.append(("wait", desc))

        with patch("autoware_carla_scenario.scenario_queue._wait_with_progress", wait):
            queue.run_all(release=True, continue_on_error=True)

        assert events == [
            ("run", (0, False)),
            ("reset", "_NullScenario"),
            ("wait", "CARLA cooldown"),
            ("run", (1, False)),
            ("reset", "_NullScenario"),
            ("wait", "CARLA cooldown"),
            ("run", (2, False)),
        ]

    def test_a_case_per_run_all_cools_down_after_the_reset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#2584: a SLURM task runs its cases one run_all() each, so the
        cooldown between cases is the queue's, after the reset of the world
        the case before left -- as a local batch's -- not the worker's own
        sleep before run_all() (and so before the reset)."""
        import autoware_carla_scenario.scenario_queue as queue_module

        runner = _RaisesThenRuns(run_failures=0)
        events = runner.events

        class _Clock:
            @staticmethod
            def sleep(seconds: float) -> None:
                if events and events[-1][0] == "sleep":
                    events[-1] = ("sleep", events[-1][1] + seconds)  # type: ignore[operator]
                else:
                    events.append(("sleep", seconds))

        monkeypatch.setattr(queue_module, "time", _Clock)
        queue = ScenarioQueue(server=MagicMock(), cooldown_seconds=2.0)
        queue._runner = runner  # type: ignore[assignment]
        for _ in range(3):
            queue.add(_NullScenario(_make_ego_config()))
            (result,) = queue.run_all(release=True, continue_on_error=True)
            assert result.passed

        assert [kind for kind, _ in events] == [
            "run",
            "reset",
            "sleep",
            "run",
            "reset",
            "sleep",
            "run",
        ]
        slept = [seconds for kind, seconds in events if kind == "sleep"]
        assert slept == [pytest.approx(2.0), pytest.approx(2.0)]

    def test_the_slurm_worker_leaves_the_cooldown_to_the_queue(self) -> None:
        """#2584: the worker slept before each case's run_all(), ahead of the
        queue's reset; the queue cools down after it now, so a worker that
        slept as well would wait twice."""
        import inspect

        from autoware_carla_scenario.slurm import worker

        source = inspect.getsource(worker.run_task)
        assert "_cooldown_seconds" not in source
        assert "time.sleep(cooldown)" not in source

    def test_an_interrupt_ends_a_run_that_continues_on_error(self) -> None:
        queue, runner, _ = self._queue_whose_second_case_cannot_run(KeyboardInterrupt())

        with pytest.raises(KeyboardInterrupt):
            queue.run_all(continue_on_error=True)

        # Not retried, and the third case never ran.
        assert runner.ran == [0, 1]

    def test_a_run_that_does_not_release_keeps_its_scenarios(self) -> None:
        queue = ScenarioQueue(server=MagicMock())
        runner = _RecordingRunner()
        queue._runner = runner  # type: ignore[assignment]
        scenarios = [_HeavyScenario(_make_ego_config()) for _ in range(2)]
        for scenario in scenarios:
            queue.add(scenario)

        queue.run_all()
        again = queue.run_all()

        assert len(queue) == 2
        assert len(again) == 2
        assert queue.result_for(scenarios[1]) is runner.results[-1]

    @pytest.mark.parametrize(
        ("xodr_path", "map_name"),
        [(None, "Town10HD_Opt"), (Path("map.xodr"), None), (None, None)],
    )
    def test_overwrite_xodr_without_its_paths_is_refused_before_carla_starts(
        self, xodr_path: Path | None, map_name: str | None
    ) -> None:
        """#2584: refused when the queue is made, as its other settings are,
        not once start() has launched CARLA and connected a runner -- a CARLA
        town's OpenDRIVE is derived, so its batch has no xodr_path."""
        server = MagicMock()
        with (
            patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner,
            patch(
                "autoware_carla_scenario.scenario_queue.CarlaServerManager"
            ) as manager,
        ):
            for given in (server, None):
                with pytest.raises(ValueError, match="overwrite_xodr requires both"):
                    ScenarioQueue(
                        server=given,
                        overwrite_xodr=True,
                        xodr_path=xodr_path,
                        map_name=map_name,
                    )
        server.start.assert_not_called()
        manager.assert_not_called()
        runner.assert_not_called()

    @pytest.mark.parametrize("map_name", ["", " ", "\t\n"])
    @pytest.mark.parametrize("overwrite_xodr", [False, True])
    def test_a_blank_map_name_is_refused_before_carla_starts(
        self, map_name: str, overwrite_xodr: bool
    ) -> None:
        """#4163: a blank map_name passed the overwrite_xodr guard (which
        checks for None) and reached load_map_by_name('') once CARLA was up,
        or the install of map.xodr into the asset of a map named ''."""
        server = MagicMock()
        with (
            patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner,
            patch(
                "autoware_carla_scenario.scenario_queue.CarlaServerManager"
            ) as manager,
        ):
            for given in (server, None):
                with pytest.raises(
                    ValueError,
                    match=r"^ScenarioQueue: map_name must name a CARLA map, got "
                    + repr(map_name).replace("\\", "\\\\"),
                ):
                    ScenarioQueue(
                        server=given,
                        overwrite_xodr=overwrite_xodr,
                        xodr_path=Path("map.xodr"),
                        map_name=map_name,
                    )
        server.start.assert_not_called()
        server.serve_map.assert_not_called()
        manager.assert_not_called()
        runner.assert_not_called()

    def test_overwrite_xodr_installs_the_given_map(self) -> None:
        server = MagicMock()
        with patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner:
            queue = ScenarioQueue(
                server=server,
                overwrite_xodr=True,
                xodr_path=Path("map.xodr"),
                map_name="Odaiba",
            )
            queue.start()
        runner.return_value.load_map_by_overwriting_xodr.assert_called_once_with(
            Path("map.xodr"), "Odaiba"
        )
        runner.return_value.load_map_by_name.assert_not_called()

    def test_an_opendrive_only_map_gets_the_lanelet2_map_roadgen_converts(
        self, tmp_path: Path
    ) -> None:
        xodr = tmp_path / "map.xodr"
        xodr.write_text("<OpenDRIVE/>", encoding="utf-8")
        derived = tmp_path / "derived" / "lanelet2_map.osm"
        with (
            patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner,
            patch("autoware_carla_scenario.scenario_queue.MapManager") as manager,
            patch(
                "autoware_carla_scenario.maps.derived_lanelet2.lanelet2_from_opendrive",
                return_value=derived,
            ) as convert,
        ):
            ScenarioQueue(server=MagicMock(), xodr_path=xodr, map_name="Town").start()
        convert.assert_called_once_with(xodr)
        kwargs = manager.get_instance.return_value.initialize.call_args.kwargs
        assert kwargs["lanelet2_path"] == derived
        assert kwargs["projector_type"] == "local_xy"
        assert runner.return_value.lanelet2_path == derived

    def test_without_roadgen_an_opendrive_only_map_runs_without_lanelet2(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        xodr = tmp_path / "map.xodr"
        xodr.write_text("<OpenDRIVE/>", encoding="utf-8")
        with (
            patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner,
            patch("autoware_carla_scenario.scenario_queue.MapManager") as manager,
            patch(
                "autoware_carla_scenario.maps.derived_lanelet2.lanelet2_from_opendrive",
                side_effect=ImportError("needs roadgen"),
            ),
        ):
            ScenarioQueue(server=MagicMock(), xodr_path=xodr, map_name="Town").start()
        manager.get_instance.return_value.initialize.assert_not_called()
        assert runner.return_value.lanelet2_path is None
        assert "needs roadgen; running without a Lanelet2 map" in caplog.text

    def test_a_failed_add_after_start_leaves_the_queue_as_it_was(self) -> None:
        """#2584: the scenario was queued before its backends were prepared,
        and its timeout, case and stem recorded after: a preparation that
        raised left it queued without them, to run with the queue's default
        timeout, no case and a numbered stem."""
        from autoware_carla_scenario.prepare import InsufficientResourcesError

        pool = MagicMock()
        pool.prepare_scenarios.side_effect = InsufficientResourcesError("no room")
        queue = ScenarioQueue(server=MagicMock(), backends=pool)
        queue._runner = MagicMock()  # as after start()
        scenario = _NullScenario(_make_ego_config())

        with pytest.raises(InsufficientResourcesError, match="no room"):
            queue.add(
                scenario,
                timeout_seconds=300.0,
                case=MagicMock(),
                file_stem="CutIn-3",
            )

        assert len(queue) == 0
        assert (queue._timeouts, queue._cases, queue._stems) == ({}, {}, {})
        # One that prepares is queued with what it was added with.
        pool.prepare_scenarios.side_effect = None
        queue.add(scenario, timeout_seconds=300.0, file_stem="CutIn-3")
        assert len(queue) == 1
        assert queue._timeouts == {id(scenario): 300.0}
        assert queue._stems == {id(scenario): "CutIn-3"}

    def test_owns_server_flag_when_no_server_provided(self) -> None:
        with patch("autoware_carla_scenario.scenario_queue.CarlaServerManager"):
            queue = ScenarioQueue()
        assert queue._owns_server is True

    def test_borrows_server_when_provided(self) -> None:
        mock_server = MagicMock()
        queue = ScenarioQueue(server=mock_server)
        assert queue._owns_server is False
        assert queue._server is mock_server

    def test_stop_does_not_call_server_stop_when_borrowed(self) -> None:
        mock_server = MagicMock()
        with patch("autoware_carla_scenario.scenario_queue.ScenarioRunner"):
            queue = ScenarioQueue(server=mock_server)
            queue.start()
            queue.stop()

        mock_server.stop.assert_not_called()

    def test_context_manager_calls_start_and_stop(self) -> None:
        with (
            patch(
                "autoware_carla_scenario.scenario_queue.CarlaServerManager"
            ) as mock_server_cls,
            patch("autoware_carla_scenario.scenario_queue.ScenarioRunner"),
        ):
            mock_server = MagicMock()
            mock_server_cls.return_value = mock_server

            queue = ScenarioQueue()
            with queue:
                assert queue._runner is not None

            mock_server.start.assert_called_once()
            mock_server.stop.assert_called_once()
            assert queue._runner is None


# ---------------------------------------------------------------------------
# The OpenDRIVE a run captures is the town's, not the last run's (#3485)
# ---------------------------------------------------------------------------


def _overwritten_town(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Town10HD_Opt's installed ``.xodr``, overwritten by an earlier run's
    ``map.overwrite_xodr`` (which kept the original as its ``.orig``)."""
    from autoware_carla_scenario.maps.opendrive import (
        install_xodr,
        map_asset_env_var,
    )

    asset = tmp_path / "carla" / "Town10HD_Opt.xodr"
    asset.parent.mkdir()
    asset.write_text("CARLA ORIGINAL")
    monkeypatch.setenv(map_asset_env_var("Town10HD_Opt"), str(asset))
    custom = tmp_path / "custom.xodr"
    custom.write_text("LAST RUN CUSTOM")
    install_xodr(custom, asset)
    return asset


def _serving(asset: Path) -> MagicMock:
    """A world whose map is what the installation's file holds now."""
    world = MagicMock()
    world.get_map.return_value.to_opendrive.side_effect = asset.read_text
    return world


def test_the_captured_opendrive_is_the_installations_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asset = _overwritten_town(tmp_path, monkeypatch)
    queue, mock_runner = _make_queue_with_mock_runner()
    mock_runner._world = _serving(asset)
    destination = tmp_path / ".derived" / "Town10HD_Opt.xodr"
    queue._opendrive_path = destination

    assert queue._capture_opendrive() == destination
    assert destination.read_text() == "CARLA ORIGINAL"


def test_a_world_with_the_queues_own_map_installed_is_never_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With overwrite_xodr the world is the run's map, not the town."""
    asset = _overwritten_town(tmp_path, monkeypatch)
    queue, mock_runner = _make_queue_with_mock_runner()
    mock_runner._world = _serving(asset)
    destination = tmp_path / ".derived" / "Town10HD_Opt.xodr"
    queue._opendrive_path = destination
    queue._overwrite_xodr = True

    assert queue._capture_opendrive() is None
    assert not destination.exists()


def test_with_no_installation_the_loaded_world_is_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.maps.opendrive import map_asset_env_var

    monkeypatch.delenv(map_asset_env_var("Town10HD_Opt"), raising=False)
    queue, mock_runner = _make_queue_with_mock_runner()
    world = MagicMock()
    world.get_map.return_value.to_opendrive.return_value = "<OpenDRIVE/>"
    mock_runner._world = world
    destination = tmp_path / ".derived" / "Town10HD_Opt.xodr"
    queue._opendrive_path = destination

    assert queue._capture_opendrive() == destination
    assert destination.read_text() == "<OpenDRIVE/>"


# ---------------------------------------------------------------------------
# A start() that fails undoes what it started (#711)
# ---------------------------------------------------------------------------


class _RecordingLauncher:
    """An Autoware launcher that records prepare() and close()."""

    def __init__(self, events: list[str]) -> None:
        self._events = events

    def prepare(self, log_dir: object = None) -> None:
        self._events.append("prepare")

    def close(self) -> None:
        self._events.append("close")


def _failing_start_queue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: object,
    error: BaseException,
    server: object = None,
) -> tuple[ScenarioQueue, list[str]]:
    """A queue whose runner raises *error* after the server has started."""
    from autoware_carla_scenario import scenario_queue as sq
    from autoware_carla_scenario.server import CarlaServerManager

    events: list[str] = []
    monkeypatch.setattr(
        CarlaServerManager, "start", lambda self: events.append("start")
    )
    monkeypatch.setattr(CarlaServerManager, "stop", lambda self: events.append("stop"))

    def broken_runner(*args: object, **kwargs: object) -> None:
        events.append("runner")
        raise error

    monkeypatch.setattr(sq, "ScenarioRunner", broken_runner)
    queue = ScenarioQueue(
        output_dir=tmp_path,  # type: ignore[arg-type]
        server=server,  # type: ignore[arg-type]
        autoware_launcher=_RecordingLauncher(events),  # type: ignore[arg-type]
    )
    return queue, events


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("map 'Town99' is not one of the server's maps"),
        KeyboardInterrupt(),
    ],
)
def test_a_failed_enter_stops_the_owned_server_and_closes_the_launcher(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object, error: BaseException
) -> None:
    queue, events = _failing_start_queue(monkeypatch, tmp_path, error)
    with pytest.raises(type(error)):
        with queue:
            pytest.fail("the body ran")
    assert events == ["prepare", "start", "runner", "close", "stop"]
    assert queue._runner is None


def test_a_failed_start_leaves_a_server_the_queue_was_given_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    server = MagicMock()
    queue, events = _failing_start_queue(
        monkeypatch, tmp_path, RuntimeError("no connection"), server=server
    )
    with pytest.raises(RuntimeError):
        queue.start()
    server.start.assert_called_once()
    server.stop.assert_not_called()
    assert events == ["prepare", "runner", "close"]


def test_a_fixture_whose_queue_fails_to_start_stops_its_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """as_fixture() skips on the failure, its server already stopped."""
    from autoware_carla_scenario.server import CarlaServerManager

    monkeypatch.setattr(
        CarlaServerManager, "executable", classmethod(lambda cls: tmp_path)
    )
    queue, events = _failing_start_queue(
        monkeypatch, tmp_path, RuntimeError("map load failed")
    )
    fixture = queue.as_fixture()
    generator = fixture.__wrapped__()  # type: ignore[attr-defined]
    with pytest.raises(pytest.skip.Exception, match="map load failed"):
        next(generator)
    assert events == ["prepare", "start", "runner", "close", "stop"]


def _remote_fixture_queue(
    monkeypatch: pytest.MonkeyPatch, answers: bool
) -> tuple[ScenarioQueue, list[str]]:
    """A queue for as_fixture() of a remote host, on a machine with no CARLA
    installed, whose start() starts its own (real) server manager."""
    from autoware_carla_scenario.server import CarlaServerManager

    monkeypatch.setattr(CarlaServerManager, "executable", classmethod(lambda cls: None))
    monkeypatch.setattr(CarlaServerManager, "_ping", lambda self: answers)
    events: list[str] = []
    queue = ScenarioQueue(host="192.0.2.10", cooldown_max_retries=0)

    def start() -> None:
        queue._server.start()
        events.append("start")
        queue._runner = MagicMock()

    monkeypatch.setattr(queue, "start", start)
    monkeypatch.setattr(queue, "stop", lambda: events.append("stop"))
    return queue, events


def test_a_fixture_uses_a_remote_server_with_no_carla_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No CARLA installed here does not skip a fixture whose server answers
    at a remote host (#2300): it is tried, and reused."""
    queue, events = _remote_fixture_queue(monkeypatch, answers=True)
    generator = queue.as_fixture().__wrapped__()  # type: ignore[attr-defined]
    try:
        yielded = next(generator)
    except pytest.skip.Exception as exc:
        pytest.fail(f"the fixture skipped: {exc}")
    assert yielded is queue
    assert queue._server.reused
    with pytest.raises(StopIteration):
        next(generator)
    assert events == ["start", "stop"]


def test_a_fixture_whose_remote_server_does_not_answer_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no server at the remote host, start() raises and the fixture
    skips, naming the host."""
    queue, events = _remote_fixture_queue(monkeypatch, answers=False)
    generator = queue.as_fixture().__wrapped__()  # type: ignore[attr-defined]
    with pytest.raises(pytest.skip.Exception, match="192.0.2.10:2000"):
        next(generator)
    assert events == []


def test_a_bracketed_ipv6_host_reaches_the_runner_unbracketed() -> None:
    """The runner and a map pack connect to the queue's host, so "[::1]" is
    kept as "::1", as its server manager keeps it (#2300)."""
    queue = ScenarioQueue(host="[::1]")
    assert queue._host == "::1"
    assert queue._server.host == "::1"


def test_a_borrowed_servers_address_is_the_one_connected_to() -> None:
    """A queue given a server connects its runner and its map pack to the
    server's host and port, not to its own defaults (#56)."""
    from autoware_carla_scenario.server import CarlaServerManager

    server = CarlaServerManager(host="127.0.0.1", port=3000)
    map_pack = MagicMock()
    with (
        patch.object(server, "start"),
        patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner_cls,
        patch("autoware_carla_scenario.scenario_queue.MapManager"),
    ):
        queue = ScenarioQueue(server=server, map_name="Town", map_pack=map_pack)
        queue.start()
    assert runner_cls.call_args.kwargs["host"] == "127.0.0.1"
    assert runner_cls.call_args.kwargs["port"] == 3000
    assert map_pack.deploy.call_args.args[:2] == ("127.0.0.1", 3000)


def test_an_output_dir_the_traffic_backend_cannot_use_is_refused_up_front(
    tmp_path: Path,
) -> None:
    """SUMO splits every file option at a comma, so an output directory with
    one is refused before the server is even made -- not once CARLA is up and
    SUMO fails to start (#3366).  A backend that does not mind takes it."""
    from autoware_carla_scenario.traffic import TrafficManagerBackend
    from autoware_carla_scenario.traffic.sumo.backend import SumoTrafficBackend

    comma = tmp_path / "Doe, Jane"
    with (
        patch("autoware_carla_scenario.scenario_queue.CarlaServerManager") as made,
        pytest.raises(ValueError, match="SUMO reads its file options as comma"),
    ):
        ScenarioQueue(output_dir=comma, traffic_backend=SumoTrafficBackend())
    made.assert_not_called()
    for backend in (TrafficManagerBackend(), None):
        ScenarioQueue(output_dir=comma, traffic_backend=backend)
    ScenarioQueue(output_dir=tmp_path, traffic_backend=SumoTrafficBackend())


def test_a_borrowed_servers_own_address_may_be_repeated() -> None:
    from autoware_carla_scenario.server import CarlaServerManager

    server = CarlaServerManager(host="::1", port=3000)
    queue = ScenarioQueue(server=server, host="[::1]", port=3000)
    assert (queue._host, queue._port) == ("::1", 3000)


@pytest.mark.parametrize(
    "address", [{"host": "192.0.2.10"}, {"port": 3001}, {"host": "[::1]"}]
)
def test_an_address_other_than_the_borrowed_servers_is_refused(
    address: dict[str, object],
) -> None:
    from autoware_carla_scenario.server import CarlaServerManager

    server = CarlaServerManager(host="127.0.0.1", port=3000)
    with pytest.raises(ValueError, match="127.0.0.1:3000"):
        ScenarioQueue(server=server, **address)  # type: ignore[arg-type]


def test_a_borrowed_server_stays_its_owners_to_stop() -> None:
    """The queue's start() of a server its owner launched leaves it the
    owner's: not marked reused, so the owner's stop() kills it (#56)."""
    import os
    import signal
    import subprocess

    from autoware_carla_scenario.server import CarlaServerManager

    server = CarlaServerManager()
    process = subprocess.Popen(["sleep", "300"], start_new_session=True)
    server._process = process
    try:
        with (
            patch.object(server, "_ping", return_value=True),
            patch.object(server, "_check_client_matches"),
            patch("autoware_carla_scenario.scenario_queue.ScenarioRunner"),
            patch("autoware_carla_scenario.scenario_queue.MapManager"),
        ):
            queue = ScenarioQueue(server=server)
            queue.start()
            queue.stop()
            assert not server.reused
            assert process.poll() is None
            server.stop()
        assert process.poll() is not None
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def _fixture_queue(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object, runner: object
) -> tuple[ScenarioQueue, list[str]]:
    """A queue for as_fixture() whose start() hands it *runner* and whose
    start() and stop() are recorded."""
    from autoware_carla_scenario.server import CarlaServerManager

    monkeypatch.setattr(
        CarlaServerManager, "executable", classmethod(lambda cls: tmp_path)
    )
    events: list[str] = []
    queue = ScenarioQueue(server=MagicMock(), cooldown_max_retries=0)

    def start() -> None:
        events.append("start")
        queue._runner = runner  # type: ignore[assignment]

    monkeypatch.setattr(queue, "start", start)
    monkeypatch.setattr(queue, "stop", lambda: events.append("stop"))
    return queue, events


def test_a_fixture_whose_scenario_raises_fails_only_that_scenario(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """A scenario that raises on every attempt does not skip the session
    (#1035): its result is a failed one, the others pass, and the queue is
    stopped when the session ends."""
    runner = _SecondCaseRaises(
        AttributeError("'NoneType' object has no attribute 'lanelet_id'")
    )
    queue, events = _fixture_queue(monkeypatch, tmp_path, runner)
    good = _NullScenario(_make_ego_config())
    broken = _NullScenario(_make_ego_config())
    queue.add(good)
    queue.add(broken)
    runner.failing = broken

    generator = queue.as_fixture().__wrapped__()  # type: ignore[attr-defined]
    try:
        yielded = next(generator)
    except pytest.skip.Exception as exc:
        # Raised in this test, a skip would skip it rather than fail it.
        pytest.fail(f"the fixture skipped the session: {exc}")
    assert yielded is queue
    assert queue.result_for(good).passed
    errored = queue.result_for(broken)
    assert not errored.passed
    assert "lanelet_id" in errored.message
    assert queue.errored_indices() == [1]
    assert events == ["start"]

    with pytest.raises(StopIteration):
        next(generator)
    assert events == ["start", "stop"]


def test_a_result_fixture_of_an_errored_scenario_fails_its_tests(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """A CarlaScenarioFixture whose scenario raised on every attempt fails the
    tests that use it, naming the error, rather than hand them a result a
    test reading only, say, elapsed_seconds would pass on (#1035)."""
    from autoware_carla_scenario import CarlaScenarioFixture

    runner = _SecondCaseRaises(RuntimeError("no ground under the spawn point"))
    queue, _ = _fixture_queue(monkeypatch, tmp_path, runner)
    ego = _make_ego_config()
    good = CarlaScenarioFixture(_NullScenario, ego, queue=queue)
    broken = CarlaScenarioFixture(_NullScenario, ego, queue=queue)
    runner.failing = broken._scenario

    generator = queue.as_fixture().__wrapped__()  # type: ignore[attr-defined]
    try:
        next(generator)
    except pytest.skip.Exception as exc:
        pytest.fail(f"the fixture skipped the session: {exc}")
    request = MagicMock()
    good_fixture = good.as_fixture().__wrapped__  # type: ignore[attr-defined]
    broken_fixture = broken.as_fixture().__wrapped__  # type: ignore[attr-defined]
    assert good_fixture(request).passed
    with pytest.raises(pytest.fail.Exception, match="no ground under"):
        broken_fixture(request)
    request.getfixturevalue.assert_called_with("carla_queue")


def test_a_fixture_whose_queue_fails_to_start_skips_without_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    """Only a failed start() (no CARLA session) skips the session; nothing
    runs and the fixture does not stop the queue a second time."""
    runner = MagicMock()
    queue, events = _fixture_queue(monkeypatch, tmp_path, runner)
    queue.add(_NullScenario(_make_ego_config()))

    def failing_start() -> None:
        events.append("start")
        raise ConnectionError("CARLA did not answer")

    monkeypatch.setattr(queue, "start", failing_start)
    generator = queue.as_fixture().__wrapped__()  # type: ignore[attr-defined]
    with pytest.raises(pytest.skip.Exception, match="CARLA did not answer"):
        next(generator)
    runner.run_scenario.assert_not_called()
    assert events == ["start"]


def test_a_failed_stop_does_not_hide_why_start_failed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    queue, events = _failing_start_queue(
        monkeypatch, tmp_path, RuntimeError("map 'Town99' is unknown")
    )

    def broken_stop() -> None:
        events.append("broken stop")
        raise OSError("stop failed")

    monkeypatch.setattr(queue, "stop", broken_stop)
    with pytest.raises(RuntimeError, match="Town99"):
        queue.start()
    assert events == ["prepare", "start", "runner", "broken stop"]


def test_stop_stops_the_owned_server_when_the_launcher_close_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    queue, events = _failing_start_queue(monkeypatch, tmp_path, RuntimeError())

    def broken_close() -> None:
        events.append("close")
        raise OSError("close failed")

    monkeypatch.setattr(queue._autoware_launcher, "close", broken_close)
    with pytest.raises(OSError, match="close failed"):
        queue.stop()
    assert events == ["close", "stop"]


# ---------------------------------------------------------------------------
# Integration tests – real CARLA (skipped if CARLA unavailable)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestScenarioQueueIntegration:
    @pytest.fixture(autouse=True)
    def skip_if_no_carla(self, carla_queue: ScenarioQueue) -> None:
        """Require the session-scoped carla_queue fixture."""

    def test_queue_has_results_after_run(self, carla_queue: ScenarioQueue) -> None:
        """After run_all(), the queue must have non-empty results."""
        assert len(carla_queue._results) > 0

    def test_all_results_are_scenario_result_instances(
        self, carla_queue: ScenarioQueue
    ) -> None:
        for result in carla_queue._results:
            assert isinstance(result, ScenarioResult)

    def test_result_fixtures_hold_each_scenarios_own_result(
        self,
        immediate_scenario_result: ScenarioResult,
        another_immediate_result: ScenarioResult,
    ) -> None:
        """The fixtures conftest.py makes with CarlaScenarioFixture.as_fixture()
        each hand their own scenario's result from the one session run: both
        scenarios end on their first is_done(), so both passed."""
        assert isinstance(immediate_scenario_result, ScenarioResult)
        assert isinstance(another_immediate_result, ScenarioResult)
        assert immediate_scenario_result is not another_immediate_result
        assert immediate_scenario_result.passed, immediate_scenario_result.message
        assert another_immediate_result.passed, another_immediate_result.message


# ---------------------------------------------------------------------------
# Retries and the files a failed attempt left (issue #1028)
# ---------------------------------------------------------------------------


class _FirstAttemptFailsMidRun:
    """A runner that names its files as ScenarioRunner does: it opens the
    trajectory log and the T4 dataset under the stem, and its first attempt
    then fails.  It records, per attempt, the stem and whether the T4 dataset
    directory was already there (the T4 writer refuses to write over one)."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.attempts: list[tuple[str, bool]] = []

    def run_scenario(
        self,
        scenario: BaseScenario,
        *,
        timeout_seconds: float | None = None,
        case: object = None,
        reset_world: bool = True,
        file_stem: str | None = None,
    ) -> ScenarioResult:
        stem = file_stem or _run_file_stem(self.output_dir, type(scenario).__name__)
        dataset = self.output_dir / f"{stem}.t4" / "0" / "annotation"
        self.attempts.append((stem, dataset.exists()))
        dataset.mkdir(parents=True, exist_ok=True)
        attempt = len(self.attempts)
        (self.output_dir / f"{stem}.trajectory.jsonl").write_text(f"{attempt}\n")
        if attempt == 1:
            raise RuntimeError("CARLA went away")
        (self.output_dir / f"{stem}_result.json").write_text(f"{attempt}\n")
        return ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0)

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        pass


def test_a_local_retry_keeps_its_stem_and_replaces_what_the_attempt_left(
    tmp_path: Path,
) -> None:
    """A case named by its class keeps its stem when retried: the failed
    attempt's partial outputs make way for the retry's, and the next run of
    the class takes the next stem, as slurm.stems names them."""
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=1
    )
    runner = _FirstAttemptFailsMidRun(tmp_path)
    queue._runner = runner  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()))
    queue.add(_NullScenario(_make_ego_config()))

    results = queue.run_all(release=True, continue_on_error=True)

    assert [r.passed for r in results] == [True, True]
    assert queue.errored_indices() == []
    first, second = "_NullScenario", "_NullScenario-1"
    assert runner.attempts == [(first, False), (first, False), (second, False)]
    assert sequential_stems(["_NullScenario", "_NullScenario"]) == [first, second]
    # The retry's, not the failed attempt's.
    assert (tmp_path / f"{first}.trajectory.jsonl").read_text() == "2\n"
    assert (tmp_path / f"{first}_result.json").read_text() == "2\n"
    assert (tmp_path / f"{second}_result.json").read_text() == "3\n"
    assert not (tmp_path / "_NullScenario-2.trajectory.jsonl").exists()


def test_a_retry_over_a_given_stem_starts_from_a_clean_slate(
    tmp_path: Path,
) -> None:
    """A SLURM case (a stem given) retried after a failed attempt finds none
    of that attempt's outputs, its T4 dataset included; the outputs of other
    stems stay."""
    stem = "_NullScenario-3"
    neighbour = run_output_paths(tmp_path, "_NullScenario-4")
    neighbour[0].write_text("other case\n")
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=2
    )
    runner = _FirstAttemptFailsMidRun(tmp_path)
    queue._runner = runner  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem=stem)

    (result,) = queue.run_all(release=True, continue_on_error=True)

    assert result.passed
    assert runner.attempts == [(stem, False), (stem, False)]
    assert (tmp_path / f"{stem}.trajectory.jsonl").read_text() == "2\n"
    assert neighbour[0].read_text() == "other case\n"


def test_a_retry_after_a_failed_restart_still_keeps_its_stem(
    tmp_path: Path,
) -> None:
    """#2481: the first attempt's server restart raises, before the stem is
    settled.  The next attempt settles it, so the attempt after that writes
    over its partial outputs under the same stem rather than taking the next
    one and leaving them behind."""
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=2
    )
    runner = _FirstAttemptFailsMidRun(tmp_path)
    queue._runner = runner  # type: ignore[assignment]
    downs = iter([True])
    queue._server_down = lambda: next(downs, False)  # type: ignore[method-assign]

    def restart(index: int, total: int) -> None:
        raise RuntimeError("restart failed")

    queue._restart_server = restart  # type: ignore[method-assign,assignment]
    queue.add(_NullScenario(_make_ego_config()))

    (result,) = queue.run_all(release=True, continue_on_error=True)

    assert result.passed
    stem = "_NullScenario"
    assert runner.attempts == [(stem, False), (stem, False)]
    assert (tmp_path / f"{stem}.trajectory.jsonl").read_text() == "2\n"
    assert not (tmp_path / f"{stem}-1.trajectory.jsonl").exists()
    assert not (tmp_path / f"{stem}-1.t4").exists()


class _StemLauncher:
    """An Autoware launcher recording the stems use_log_stem() is given."""

    def __init__(self) -> None:
        self.stems: list[str | None] = []

    def use_log_stem(self, stem: str | None) -> None:
        self.stems.append(stem)


@pytest.mark.parametrize("by_stem", [True, False])
def test_a_batch_queue_names_each_stack_log_after_its_case_stem(
    tmp_path: Path, by_stem: bool
) -> None:
    """#2247: with stack_logs_by_stem (a batch's queue, a SLURM task's) the
    launcher is told each case's stem before it runs -- once per case, its
    retries included -- and None for a case without one; without it, never
    (a single run names its log as before)."""
    launcher = _StemLauncher()
    queue = ScenarioQueue(
        server=MagicMock(),
        output_dir=tmp_path,
        cooldown_max_retries=1,
        autoware_launcher=launcher,  # type: ignore[arg-type]
        stack_logs_by_stem=by_stem,
    )
    queue._runner = _FirstAttemptFailsMidRun(tmp_path)  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="_NullScenario-3")
    queue.add(_NullScenario(_make_ego_config()))

    results = queue.run_all(release=True, continue_on_error=True)

    assert [r.passed for r in results] == [True, True]
    assert launcher.stems == (["_NullScenario-3", None] if by_stem else [])


def test_a_launcher_without_use_log_stem_runs_in_a_batch_queue(
    tmp_path: Path,
) -> None:
    """use_log_stem() is not part of the AutowareLauncher protocol: a
    launcher of one's own without it names its logs as it does."""
    queue = ScenarioQueue(
        server=MagicMock(),
        output_dir=tmp_path,
        cooldown_max_retries=1,
        autoware_launcher=_RecordingLauncher([]),  # type: ignore[arg-type]
        stack_logs_by_stem=True,
    )
    queue._runner = _FirstAttemptFailsMidRun(tmp_path)  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="_NullScenario-3")
    (result,) = queue.run_all(release=True, continue_on_error=True)
    assert result.passed


class _BatchLauncher(_StemLauncher):
    """An Autoware launcher recording what the queue asks of it."""

    def __init__(self, name: str, events: list[str], close_error: bool = False):
        super().__init__()
        self.name = name
        self.events = events
        self.close_error = close_error

    def prepare(self, log_dir: object = None) -> None:
        self.events.append(f"prepare {self.name} {log_dir}")

    def close(self) -> None:
        self.events.append(f"close {self.name}")
        if self.close_error:
            raise OSError(f"close {self.name} failed")


def test_a_queue_prepares_stems_and_closes_every_launcher_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#3574: the launchers of a batch's other cases are prepared (logs in the
    output directory), told each case's stem and closed as the first case's
    is, each once however often it is given, in the order given."""
    events: list[str] = []
    first = _BatchLauncher("a", events)
    other = _BatchLauncher("b", events)
    queue = ScenarioQueue(
        server=MagicMock(),
        output_dir=tmp_path,
        autoware_launcher=first,  # type: ignore[arg-type]
        autoware_launchers=[other, first, other],  # type: ignore[list-item]
        stack_logs_by_stem=True,
    )
    monkeypatch.setattr(queue, "_start_world", lambda: None)
    queue.start()
    assert events == [f"prepare a {tmp_path}", f"prepare b {tmp_path}"]

    queue._runner = _FirstAttemptFailsMidRun(tmp_path)  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="case-0")
    queue.add(_NullScenario(_make_ego_config()), file_stem="case-1")
    queue.run_all(release=True, continue_on_error=True)
    assert first.stems == other.stems == ["case-0", "case-1"]

    events.clear()
    queue.stop()
    assert events == ["close a", "close b"]


def test_a_queue_of_other_launchers_alone_prepares_them(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A batch whose first case is not an Autoware one has no
    *autoware_launcher*: a later case's is prepared all the same."""
    events: list[str] = []
    queue = ScenarioQueue(
        server=MagicMock(),
        output_dir=tmp_path,
        autoware_launchers=[_BatchLauncher("b", events)],  # type: ignore[list-item]
    )
    monkeypatch.setattr(queue, "_start_world", lambda: None)
    with queue:
        assert events == [f"prepare b {tmp_path}"]
    assert events[-1] == "close b"


def test_every_launcher_is_closed_when_one_close_raises(tmp_path: Path) -> None:
    """Against its contract: the next launchers, the backends and the server
    are stopped all the same, and the first error is raised."""
    events: list[str] = []
    backends = MagicMock()
    queue = ScenarioQueue(
        server=MagicMock(),
        output_dir=tmp_path,
        autoware_launcher=_BatchLauncher("a", events, close_error=True),  # type: ignore[arg-type]
        autoware_launchers=[
            _BatchLauncher("b", events, close_error=True),  # type: ignore[list-item]
            _BatchLauncher("c", events),  # type: ignore[list-item]
        ],
        backends=backends,
    )
    with pytest.raises(OSError, match="close a failed"):
        queue.stop()
    assert events == ["close a", "close b", "close c"]
    backends.close.assert_called_once_with()


def test_a_retry_waits_for_the_failed_attempts_recording_first(
    tmp_path: Path,
) -> None:
    """The failed attempt's log is converted in the background: the queue
    waits for that before it removes the attempt's outputs, so the
    conversion neither reads the retry's log nor writes over its recording."""
    rerun = MagicMock()
    seen: list[bool] = []
    rerun.wait.side_effect = lambda: seen.append(
        (tmp_path / "_NullScenario.trajectory.jsonl").exists()
    )
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=1, rerun=rerun
    )
    runner = _FirstAttemptFailsMidRun(tmp_path)
    queue._runner = runner  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()))

    (result,) = queue.run_all(release=True, continue_on_error=True)

    assert result.passed
    # Once, between the attempts, with the failed attempt's log still there.
    assert seen == [True]
    # And the recording removed with its outputs is forgotten (#2485).
    rerun.forget.assert_called_once_with(tmp_path / "_NullScenario.rrd")


# ---------------------------------------------------------------------------
# A server that dies mid-batch is restarted (issue #1834)
# ---------------------------------------------------------------------------


class _DyingServer:
    """A CarlaServerManager stand-in that records its calls in *events*; it
    is alive until :attr:`alive` is cleared, and its first *start_failures*
    starts after the first raise."""

    def __init__(
        self, events: list[str], *, reused: bool = False, start_failures: int = 0
    ) -> None:
        self.events = events
        self.alive = True
        self.reused = reused
        self.start_failures = start_failures
        self.host = "localhost"
        self.port = 2000
        # The queue serves the map as the server's backend has it (#3555).
        self.backend = "carla"
        self.started = 0

    def start(self) -> None:
        self.events.append("start")
        self.started += 1
        if self.started > 1 and self.start_failures > 0:
            self.start_failures -= 1
            raise RuntimeError("CARLA did not come up")
        self.alive = True

    def stop(self) -> None:
        self.events.append("stop")
        self.alive = False

    def is_alive(self) -> bool:
        self.events.append("is_alive")
        return self.alive


class _CrashingRunner:
    """A runner that kills *server* once it has run the case at position
    *crash_after* (counted across every runner made); it records each run
    and map load in *events*."""

    def __init__(
        self, server: _DyingServer, events: list[str], crash_after: int | None
    ) -> None:
        self.server = server
        self.events = events
        self.crash_after = crash_after
        self.order: list[object] = []
        self._world = None

    def load_map_by_name(self, name: str) -> None:
        self.events.append("load_map")

    def run_scenario(self, scenario: BaseScenario, **_: object) -> ScenarioResult:
        if not self.server.alive:
            self.events.append("run on a dead server")
            raise RuntimeError("time-out while waiting for the simulator")
        if not any(seen is scenario for seen in self.order):
            self.order.append(scenario)
        position = _position(self.order, scenario)
        self.events.append(f"run {position}")
        if position == self.crash_after:
            self.server.alive = False
        return ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0)

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        self.events.append("reset")


def _crashing_queue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    crash_after: int | None,
    cases: int = 3,
    given: bool = False,
    retries: int = 0,
    reused: bool = False,
    start_failures: int = 0,
    cooldown: float = 0.0,
) -> tuple[ScenarioQueue, _DyingServer, list[str], list[_CrashingRunner]]:
    """A started queue of *cases* scenarios on a :class:`_DyingServer` that
    dies after the case at *crash_after*, its own unless *given*."""
    from autoware_carla_scenario import scenario_queue as sq

    events: list[str] = []
    server = _DyingServer(events, reused=reused, start_failures=start_failures)
    shared: list[object] = []
    runners: list[_CrashingRunner] = []

    def make_runner(*args: object, **kwargs: object) -> _CrashingRunner:
        events.append("runner")
        runner = _CrashingRunner(server, events, crash_after)
        runner.order = shared  # positions count across the restarts
        runners.append(runner)
        return runner

    monkeypatch.setattr(sq, "ScenarioRunner", make_runner)
    if not given:
        monkeypatch.setattr(sq, "CarlaServerManager", lambda **_: server)
    queue = ScenarioQueue(
        server=server if given else None,  # type: ignore[arg-type]
        map_name="Town10HD_Opt",
        output_dir=tmp_path,
        cooldown_max_retries=retries,
        cooldown_seconds=cooldown,
    )
    queue.start()
    for _ in range(cases):
        queue.add(_NullScenario(_make_ego_config()))
    events.clear()
    return queue, server, events, runners


def test_a_server_that_dies_mid_batch_is_restarted_before_the_next_case(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    queue, server, events, runners = _crashing_queue(
        monkeypatch, tmp_path, crash_after=1
    )

    results = queue.run_all(continue_on_error=True)

    assert [r.passed for r in results] == [True, True, True]
    assert queue.errored_indices() == []
    # Case 1 kills the server.  The next case finds it dead: stopped,
    # started, a new runner, the map again -- and no reset of a world that
    # was just loaded.
    assert events == [
        "is_alive",
        "run 0",
        "is_alive",
        "reset",
        "run 1",
        "is_alive",
        "stop",
        "start",
        "runner",
        "load_map",
        "run 2",
    ]
    assert len(runners) == 2
    assert queue._runner is runners[-1]


def test_a_restarted_server_s_first_case_does_not_cool_down(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """#4161: the case after a restart runs on a freshly loaded world, which
    needs no cooldown -- as a SLURM worker's case after a restart does not."""
    from autoware_carla_scenario import scenario_queue as sq

    queue, server, events, runners = _crashing_queue(
        monkeypatch, tmp_path, crash_after=1, cases=4, cooldown=5.0
    )
    monkeypatch.setattr(
        sq, "_wait_with_progress", lambda _s, *, desc: events.append(f"wait {desc}")
    )

    results = queue.run_all(continue_on_error=True)

    assert [r.passed for r in results] == [True, True, True, True]
    assert events == [
        "is_alive",
        "run 0",
        "is_alive",
        "reset",
        "wait CARLA cooldown",
        "run 1",
        "is_alive",
        "stop",
        "start",
        "runner",
        "load_map",
        "run 2",
        "is_alive",
        "reset",
        "wait CARLA cooldown",
        "run 3",
    ]


def test_a_server_that_died_between_run_alls_is_restarted_not_reset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The SLURM worker runs each case with a run_all() of its own: the
    server that died in the last one is restarted before the next, rather
    than its world reset."""
    queue, server, events, _ = _crashing_queue(
        monkeypatch, tmp_path, crash_after=0, cases=1
    )
    (first,) = queue.run_all(release=True, continue_on_error=True)
    queue.add(_NullScenario(_make_ego_config()))
    events.clear()

    (second,) = queue.run_all(release=True, continue_on_error=True)

    assert first.passed and second.passed
    assert "reset" not in events
    assert events[:4] == ["is_alive", "stop", "start", "runner"]
    assert events[-1] == "run 1"


def test_a_failed_restart_is_the_failure_of_its_attempt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    queue, server, events, _ = _crashing_queue(
        monkeypatch, tmp_path, crash_after=0, cases=2, start_failures=1, retries=1
    )

    results = queue.run_all(continue_on_error=True)

    assert [r.passed for r in results] == [True, True]
    assert queue.errored_indices() == []
    # The first restart raises: that attempt fails, and the retry restarts
    # again (without asking the server) before it runs.
    assert events == [
        "is_alive",
        "run 0",
        "is_alive",
        "stop",
        "start",
        "stop",
        "start",
        "runner",
        "load_map",
        "run 1",
    ]


def test_a_case_whose_every_restart_fails_errors_and_the_next_restarts_again(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    queue, server, events, _ = _crashing_queue(
        monkeypatch, tmp_path, crash_after=0, cases=3, start_failures=1
    )

    results = queue.run_all(continue_on_error=True)

    assert [r.passed for r in results] == [True, False, True]
    assert queue.errored_indices() == [1]
    assert "CARLA did not come up" in results[1].message
    # No reset of the dead server's world after the errored case.
    assert "reset" not in events
    assert events.count("start") == 2
    # The errored case never reached the runner: the third is its second run.
    assert events.count("run on a dead server") == 0
    assert events[-1] == "run 1"


def test_a_failed_restart_ends_a_run_that_does_not_continue_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    queue, _, _, _ = _crashing_queue(
        monkeypatch, tmp_path, crash_after=0, cases=2, start_failures=1
    )
    with pytest.raises(RuntimeError, match="failed after 1 attempt") as info:
        queue.run_all()
    assert "CARLA did not come up" in str(info.value.__cause__)


def test_a_server_that_dies_in_the_reset_is_restarted_by_the_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The queue resets strictly (#2243): a load that fails because the
    server died in it fails the attempt, and the retry finds the server dead
    and restarts it, rather than running on the world the case before left."""
    queue, server, events, runners = _crashing_queue(
        monkeypatch, tmp_path, crash_after=None, cases=2, retries=1
    )
    stricts: list[bool] = []

    def dies_in_the_load(scenario_name: str = "", *, strict: bool = False) -> None:
        stricts.append(strict)
        events.append("reset")
        server.alive = False
        raise RuntimeError("time-out of 10000ms while waiting for the simulator")

    runners[0].reset_world = dies_in_the_load  # type: ignore[method-assign]

    results = queue.run_all(continue_on_error=True)

    assert [r.passed for r in results] == [True, True]
    assert queue.errored_indices() == []
    assert stricts == [True]
    assert events == [
        "is_alive",
        "run 0",
        "is_alive",
        "reset",
        "is_alive",
        "stop",
        "start",
        "runner",
        "load_map",
        "run 1",
    ]


@pytest.mark.parametrize("given", [True, False], ids=["given", "reused"])
def test_a_server_the_queue_does_not_own_is_never_restarted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, given: bool
) -> None:
    """Neither a server the queue was given nor one its own manager found
    running and reused is the queue's to restart: it is not even asked."""
    queue, server, events, runners = _crashing_queue(
        monkeypatch, tmp_path, crash_after=0, cases=2, given=given, reused=not given
    )

    results = queue.run_all(continue_on_error=True)

    assert [r.passed for r in results] == [True, False]
    assert not {"is_alive", "stop", "start", "runner"} & set(events)
    assert len(runners) == 1


def test_a_run_on_a_live_server_restarts_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    queue, server, events, runners = _crashing_queue(
        monkeypatch, tmp_path, crash_after=None, cases=3
    )

    results = queue.run_all(continue_on_error=True)

    assert [r.passed for r in results] == [True, True, True]
    assert not {"stop", "start", "runner", "load_map"} & set(events)
    assert events.count("is_alive") == 3
    assert len(runners) == 1
    assert server.started == 1


def test_a_run_all_after_a_restart_still_resets_the_world_the_last_case_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Three single-case run_all()s (the SLURM worker's pattern), the server
    dying in the first: the second restarts it, and its case still leaves its
    world as it was, so the third resets that world before it runs."""
    queue, server, events, _ = _crashing_queue(
        monkeypatch, tmp_path, crash_after=0, cases=1
    )
    queue.run_all(release=True, continue_on_error=True)
    queue.add(_NullScenario(_make_ego_config()))
    queue.run_all(release=True, continue_on_error=True)
    assert "start" in events
    queue.add(_NullScenario(_make_ego_config()))
    events.clear()

    (third,) = queue.run_all(release=True, continue_on_error=True)

    assert third.passed
    assert events == ["is_alive", "reset", "run 2"]


# ---------------------------------------------------------------------------
# An errored case names the recording of its last attempt (issue #2843)
# ---------------------------------------------------------------------------


class _RecordsThenRaises:
    """A runner whose runs hand their log over to the Rerun converter, as
    ScenarioRunner does, then raise: each run names its recording
    (``last_rerun_recording``) by the attempt, ``{stem}.attempt-N.rrd``.
    A run is preceded by the queue's reset of the world after an attempt;
    the first *reset_failures* resets raise."""

    def __init__(self, output_dir: Path, *, reset_failures: int = 0) -> None:
        self.output_dir = output_dir
        self.reset_failures = reset_failures
        self.runs = 0
        self.last_rerun_recording: str | None = None

    def run_scenario(
        self,
        scenario: BaseScenario,
        *,
        file_stem: str | None = None,
        **_: object,
    ) -> ScenarioResult:
        self.last_rerun_recording = None
        self.runs += 1
        stem = file_stem or type(scenario).__name__
        self.last_rerun_recording = str(
            self.output_dir / f"{stem}.attempt-{self.runs}.rrd"
        )
        raise RuntimeError("log cut off mid-line")

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        if self.reset_failures > 0:
            self.reset_failures -= 1
            raise RuntimeError("reset failed")


@pytest.mark.parametrize("retries", [0, 1])
def test_an_errored_case_names_the_recording_of_its_last_run(
    tmp_path: Path, retries: int
) -> None:
    """The runner converts the log of a run that raised: the errored result
    names that recording, so that its conversion -- written or failed -- is
    the case's in batch_results.json and the SLURM record and summary."""
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=retries
    )
    queue._runner = _RecordsThenRaises(tmp_path)  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="Case-3")

    (result,) = queue.run_all(release=True, continue_on_error=True)

    assert result.message.startswith(f"Errored after {retries + 1} attempt(s)")
    # The last attempt's: an earlier one's outputs made way for the retry's.
    assert result.rerun_recording == str(tmp_path / f"Case-3.attempt-{retries + 1}.rrd")
    assert result.to_dict()["rerun_recording"] == result.rerun_recording


def test_an_errored_case_s_failed_conversion_is_in_its_rerun_errors(
    tmp_path: Path,
) -> None:
    """The issue's repro: the conversion that failed is the errored case's,
    in the errors examples.run and the SLURM worker report by the case."""
    from autoware_carla_scenario.batch_report import _failed_recordings
    from autoware_carla_scenario.rerun_report import RerunConversion, rerun_errors

    queue = ScenarioQueue(server=MagicMock(), output_dir=tmp_path)
    queue._runner = _RecordsThenRaises(tmp_path)  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="Case")
    (result,) = queue.run_all(release=True, continue_on_error=True)

    why = "MalformedLineError: :7: tick: invalid type: null, expected f64"
    conversions = [
        RerunConversion(
            "Case",
            tmp_path / "Case.trajectory.jsonl",
            tmp_path / "Case.attempt-1.rrd",
            error=why,
        )
    ]
    errors = rerun_errors([result.rerun_recording], conversions)
    assert errors == {0: why}
    assert _failed_recordings([result], errors) == {0: why}


def test_an_errored_case_whose_retry_removed_the_recording_names_none(
    tmp_path: Path,
) -> None:
    """The first attempt's outputs, its recording among them, are removed
    before the retry, whose reset then raises before it runs: the case has
    no recording left to name."""
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=1
    )
    runner = _RecordsThenRaises(tmp_path, reset_failures=1)
    queue._runner = runner  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="Case")

    (result,) = queue.run_all(release=True, continue_on_error=True)

    assert result.message == "Errored after 2 attempt(s): RuntimeError: reset failed"
    assert runner.runs == 1
    assert result.rerun_recording is None


def test_an_errored_case_of_a_runner_that_names_no_recording_names_none(
    tmp_path: Path,
) -> None:
    """A runner of one's own that does not say (no last_rerun_recording), or
    a mock that answers anything: the errored result names no recording."""
    for runner in (
        _RaisesThenRuns(),
        MagicMock(**{"run_scenario.side_effect": OSError}),
    ):
        queue = ScenarioQueue(server=MagicMock(), output_dir=tmp_path)
        queue._runner = runner  # type: ignore[assignment]
        queue.add(_NullScenario(_make_ego_config()))
        (result,) = queue.run_all(release=True, continue_on_error=True)
        assert not result.passed
        assert result.rerun_recording is None


class _ConvertsByAttempt:
    """A converter module (``convert(jsonl, out_rrd, *, strict)``) whose
    conversion of the log fails when the log names an attempt in *failing*
    (the log holds its attempt's number), and writes the recording otherwise."""

    def __init__(self, failing: set[int]) -> None:
        self.failing = failing

    def convert(self, jsonl: str, out: str, **_: object) -> dict[str, object]:
        attempt = int(Path(jsonl).read_text())
        if attempt in self.failing:
            raise ValueError(f"{Path(jsonl).name}:1: tick: invalid type: null")
        Path(out).write_bytes(b"RRD")
        return {}


class _SubmitsThenRaises:
    """A runner that writes its trajectory log, hands it to its converter
    (``rerun``, as the queue sets it on ScenarioRunner) and raises, as
    ScenarioRunner does with a run that raised."""

    def __init__(self, output_dir: Path, rerun: object) -> None:
        self.output_dir = output_dir
        self.rerun = rerun
        self.runs = 0
        self.last_rerun_recording: str | None = None

    def run_scenario(
        self, scenario: BaseScenario, *, file_stem: str | None = None, **_: object
    ) -> ScenarioResult:
        self.last_rerun_recording = None
        self.runs += 1
        stem = file_stem or type(scenario).__name__
        log = self.output_dir / f"{stem}.trajectory.jsonl"
        log.write_text(f"{self.runs}\n")
        self.last_rerun_recording = str(self.rerun.submit(log, stem))  # type: ignore[attr-defined]
        raise RuntimeError("log cut off mid-line")

    def reset_world(self, scenario_name: str = "", *, strict: bool = False) -> None:
        pass


@pytest.mark.parametrize(
    ("failing", "written", "errors"),
    [({2}, 0, 1), ({1}, 1, 0), ({1, 2}, 0, 1)],
)
def test_an_errored_case_is_in_step_with_the_converter_s_report(
    tmp_path: Path, failing: set[int], written: int, errors: int
) -> None:
    """With a real RerunConverter across a retry: the errored result names
    the recording the converter's report counts once, by its last attempt's
    conversion, and the case's rerun errors are that conversion's."""
    from autoware_carla_scenario.batch_report import _failed_recordings
    from autoware_carla_scenario.rerun import RerunConverter
    from autoware_carla_scenario.rerun_report import latest, rerun_errors

    rerun = RerunConverter(converter=_ConvertsByAttempt(failing))
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=1, rerun=rerun
    )
    runner = _SubmitsThenRaises(tmp_path, rerun)
    queue._runner = runner  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="Case")

    (result,) = queue.run_all(release=True, continue_on_error=True)
    conversions = latest(rerun.close())

    assert runner.runs == 2
    assert result.rerun_recording == str(tmp_path / "Case.rrd")
    assert [str(c.recording) for c in conversions] == [result.rerun_recording]
    assert sum(c.ok for c in conversions) == written
    found = rerun_errors([result.rerun_recording], conversions)
    assert len(_failed_recordings([result], found)) == errors
    assert (0 in found) == (not conversions[0].ok)


def test_a_retry_whose_removal_raises_names_no_forgotten_recording(
    tmp_path: Path,
) -> None:
    """The first attempt's recording is forgotten before its outputs are
    removed: a removal that raises leaves the errored result naming none,
    as the converter's report counts none."""
    from autoware_carla_scenario.rerun import RerunConverter
    from autoware_carla_scenario.rerun_report import latest

    rerun = RerunConverter(converter=_ConvertsByAttempt({1}))
    queue = ScenarioQueue(
        server=MagicMock(), output_dir=tmp_path, cooldown_max_retries=1, rerun=rerun
    )
    runner = _SubmitsThenRaises(tmp_path, rerun)
    queue._runner = runner  # type: ignore[assignment]
    queue.add(_NullScenario(_make_ego_config()), file_stem="Case")

    with patch(
        "autoware_carla_scenario.scenario_queue.remove_run_outputs",
        side_effect=OSError("Read-only file system"),
    ):
        (result,) = queue.run_all(release=True, continue_on_error=True)

    assert runner.runs == 1
    assert result.message.endswith("OSError: Read-only file system")
    assert result.rerun_recording is None
    assert latest(rerun.close()) == []
