"""Unit tests for what run_scenario does at its end (no CARLA server)."""

from __future__ import annotations

import logging
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import ANY, MagicMock, patch

import pytest

from autoware_carla_scenario import ScenarioRunner
from autoware_carla_scenario.debug_markers import DebugMarkers, DebugPolyline
from autoware_carla_scenario.rerun import recording_path

from .test_scenario_runner import _mock_scenario


class _Ego:
    attaches_to_existing_actor = False
    carried_actor_ids: frozenset[int] = frozenset()
    actor = None
    use_autopilot = True
    is_initialized = True
    termination_requested = False

    def __init__(self) -> None:
        self.markers = DebugMarkers()
        self.markers.add_polyline(DebugPolyline([(1.0, 0.0, 0.3), (1.0, 1.0, 0.3)]))
        for name in (
            "set_traffic_backend",
            "set_initial_speeds",
            "on_scenario_start",
            "on_scenario_end",
            "destroy",
        ):
            setattr(self, name, MagicMock())
        self.spawn = MagicMock(return_value=SimpleNamespace(id=7, type_id="vehicle.x"))

    def on_tick(self, world: Any, elapsed: float) -> None:
        del world, elapsed

    def debug_markers(self) -> DebugMarkers:
        return self.markers


def _npc_monitor(finished: list[Any] | None = None) -> MagicMock:
    """A stand-in CollisionEventMonitor that hears nothing on a tick and ends
    *finished* when the run does."""
    monitor = MagicMock()
    monitor.tick.return_value = ([], [], [])
    monitor.finish.return_value = [] if finished is None else finished
    return monitor


def _run(
    tmp_path: Path,
    trajectory: Any,
    *,
    stop_recorder_fails: bool = False,
    start_recorder: Any = None,
    scenario_out: list[Any] | None = None,
    traffic_backend: Any = None,
    write_result: Any = None,
    rerun: Any = None,
    npc_monitor: Any = None,
    tick_error: BaseException | None = None,
    coverage_end_error: BaseException | None = None,
    coverage_write_error: BaseException | None = None,
    metrics_error: BaseException | None = None,
    settings_before: Any = None,
    runner_out: list[ScenarioRunner] | None = None,
) -> ScenarioRunner:
    """Run a scenario of three ticks through run_scenario, on stand-ins
    (the runner also appended to *runner_out*, for a run that raises);
    *metrics_error* is raised judging the metrics of its pass."""
    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        runner = ScenarioRunner(MagicMock(), output_dir=tmp_path)
    if runner_out is not None:
        runner_out.append(runner)
    if stop_recorder_fails:
        runner._client.stop_recorder.side_effect = RuntimeError("std::exception")
    if start_recorder is not None:
        cast(MagicMock, runner._client).start_recorder.side_effect = start_recorder
    if traffic_backend is not None:
        runner._traffic_backend = traffic_backend
    runner.rerun = rerun
    world = MagicMock()
    frame = {"n": 0}

    def tick() -> None:
        frame["n"] += 1

    world.tick.side_effect = tick
    if settings_before is not None:
        found = settings_before
        world.get_settings.side_effect = lambda: SimpleNamespace(**vars(found))
    world.get_snapshot.side_effect = lambda: SimpleNamespace(frame=frame["n"])
    runner._world = world
    runner._pace_tick = lambda: None  # type: ignore[method-assign]
    scenario = _mock_scenario()
    scenario.STABILIZE_TICKS = 2
    scenario._pass_conditions = []
    scenario._fail_conditions = []
    scenario._pre_tick_actions = []
    scenario._post_tick_actions = []
    scenario._pre_tick_callbacks = []
    scenario._post_tick_callbacks = []
    if tick_error is not None:
        error = tick_error

        def fail(world: Any) -> None:
            raise error

        scenario._post_tick_callbacks = [fail]
    scenario.is_done.side_effect = [False, False, False, True]
    scenario.create_ego.return_value = _Ego()
    if scenario_out is not None:
        scenario_out.append(scenario)
    with (
        patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
        patch("autoware_carla_scenario.scenario_runner.CoverageCollector") as cov,
        patch(
            "autoware_carla_scenario.scenario_runner._write_result",
            new=write_result or MagicMock(),
        ),
        patch("autoware_carla_scenario.scenario_runner._record_run"),
        patch(
            "autoware_carla_scenario.scenario_runner._collision_event_monitor",
            new=MagicMock(return_value=npc_monitor or _npc_monitor()),
        ),
        patch("autoware_carla_scenario.scenario_runner._ScenarioClock") as clock,
        patch(
            "autoware_carla_scenario.scenario_runner.TrajectoryRecorder",
            new=MagicMock(return_value=trajectory),
        ),
        patch(
            "autoware_carla_scenario.scenario_runner._judge_metrics",
            new=MagicMock(side_effect=metrics_error),
        )
        if metrics_error is not None
        else nullcontext(),
    ):
        clock.return_value.simulated = 0.1
        if coverage_end_error is not None:
            cov.return_value.end.side_effect = coverage_end_error
        if coverage_write_error is not None:
            cov.return_value.write.side_effect = coverage_write_error
        result = runner.run_scenario(scenario, reset_world=False)
    assert result is not None and result.passed
    return runner


def test_the_trajectory_log_ends_with_the_verdict(tmp_path: Path) -> None:
    trajectory = MagicMock()
    trajectory.active = True
    _run(tmp_path, trajectory)
    trajectory.record_result.assert_called_once()
    assert trajectory.record_result.call_args.args[0].passed
    trajectory.close.assert_called_once()


def test_a_coverage_file_that_cannot_be_written_keeps_the_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The coverage file is best effort, as the gate record: a write that
    fails (a full disk) is logged and the run's result is still written --
    without it the queue would count a failed attempt and run the finished
    case again (#2747)."""
    write_result = MagicMock()
    with caplog.at_level(logging.WARNING, logger="autoware_carla_scenario"):
        _run(
            tmp_path,
            MagicMock(active=False),
            write_result=write_result,
            coverage_write_error=OSError("No space left on device"),
        )
    write_result.assert_called_once()
    assert write_result.call_args.args[4].passed
    assert "could not write the coverage file" in caplog.text


def test_the_log_goes_to_rerun_once_the_result_is_written(tmp_path: Path) -> None:
    # A log without its result record is converted with the result JSON
    # beside it: handed over before that is written, the converter could
    # read it half written.
    order: list[str] = []
    written: list[Any] = []

    def write_result(json_path: Path, *_: Any) -> None:
        order.append("result")
        written.append(_[3])

    trajectory = MagicMock()
    trajectory.active = True
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    rerun = MagicMock()
    rerun.submit.side_effect = lambda path, label: order.append("rerun")
    _run(tmp_path, trajectory, write_result=write_result, rerun=rerun)
    assert order == ["result", "rerun"]
    rerun.submit.assert_called_once_with(trajectory.path, ANY)
    # The result names its recording all the same.
    assert written[0].rerun_recording == str(tmp_path / "S.rrd")


def test_the_coverage_and_gate_record_are_written_before_the_result(
    tmp_path: Path,
) -> None:
    # A job killed after writing its result then holds its gate record too:
    # a result without a record is a scenario without a gate (#1840).
    order: list[str] = []

    def write_result(*_: Any) -> None:
        order.append("result")

    with patch(
        "autoware_carla_scenario.scenario_runner._write_gate_record",
        new=MagicMock(side_effect=lambda *_, **kw: order.append(f"gate {kw}")),
    ):
        _run(tmp_path, MagicMock(active=False), write_result=write_result)
    assert order == ["gate {'result_follows': True}", "result"]


def test_a_result_that_cannot_be_written_leaves_the_gate_record(
    tmp_path: Path,
) -> None:
    write_gate_record = MagicMock()
    with (
        patch(
            "autoware_carla_scenario.scenario_runner._write_gate_record",
            new=write_gate_record,
        ),
        pytest.raises(OSError),
    ):
        _run(
            tmp_path,
            MagicMock(active=False),
            write_result=MagicMock(side_effect=OSError("disk full")),
        )
    write_gate_record.assert_called_once()


def test_the_log_goes_to_rerun_when_the_result_cannot_be_written(
    tmp_path: Path,
) -> None:
    trajectory = MagicMock()
    trajectory.active = True
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    rerun = MagicMock()
    with pytest.raises(OSError):
        _run(
            tmp_path,
            trajectory,
            write_result=MagicMock(side_effect=OSError("disk full")),
            rerun=rerun,
        )
    rerun.submit.assert_called_once_with(trajectory.path, ANY)


def _failing_trajectory(tmp_path: Path) -> MagicMock:
    """A trajectory recorder that opens its log on start() and gives up on
    it mid-run, as a failed write does (_fail() closes it): the partial log
    stays on disk and the recorder is no longer active."""
    trajectory = MagicMock()
    trajectory.active = False
    trajectory.path = tmp_path / "S.trajectory.jsonl"

    def start(world: Any) -> None:
        trajectory.path.write_text('{"type":"world"}\n')
        trajectory.active = True

    def fail(*_: Any) -> None:
        trajectory.active = False

    trajectory.start.side_effect = start
    trajectory.record_markers.side_effect = fail
    return trajectory


def test_a_log_the_recorder_gave_up_on_goes_to_rerun_after_the_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The partial log is converted as every other log is, once the result
    # JSON it is read with is written (#2085).
    order: list[str] = []
    written: list[Any] = []

    def write_result(json_path: Path, *_: Any) -> None:
        order.append("result")
        written.append(_[3])

    trajectory = _failing_trajectory(tmp_path)
    rerun = MagicMock()
    rerun.submit.side_effect = lambda path, label: order.append("rerun")
    with caplog.at_level("WARNING"):
        _run(tmp_path, trajectory, write_result=write_result, rerun=rerun)
    assert order == ["result", "rerun"]
    rerun.submit.assert_called_once_with(trajectory.path, ANY)
    assert written[0].rerun_recording == str(tmp_path / "S.rrd")
    # The recorder is closed already: nothing more is written to it.
    trajectory.record_result.assert_not_called()
    trajectory.close.assert_not_called()
    assert "partial log" in caplog.text


def test_a_log_the_recorder_gave_up_on_goes_to_rerun_when_the_run_raises(
    tmp_path: Path,
) -> None:
    trajectory = _failing_trajectory(tmp_path)
    rerun = MagicMock()
    write_result = MagicMock()
    with pytest.raises(ValueError, match="metrics broke"):
        _run(
            tmp_path,
            trajectory,
            write_result=write_result,
            rerun=rerun,
            metrics_error=ValueError("metrics broke"),
        )
    rerun.submit.assert_called_once_with(trajectory.path, ANY)
    write_result.assert_not_called()


def _converter() -> MagicMock:
    """A Rerun converter whose submit() returns the recording, as the real
    one's does."""
    rerun = MagicMock()
    rerun.submit.side_effect = lambda path, label: recording_path(path)
    return rerun


def test_the_runner_names_the_recording_of_a_run_that_raised(
    tmp_path: Path,
) -> None:
    # #2843: the queue's errored result names the recording the runner
    # handed the log of a run that raised over to, so that its conversion
    # (written or failed) is the case's in the batch's results.
    trajectory = MagicMock()
    trajectory.active = True
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    runners: list[ScenarioRunner] = []
    with pytest.raises(ValueError, match="metrics broke"):
        _run(
            tmp_path,
            trajectory,
            rerun=_converter(),
            metrics_error=ValueError("metrics broke"),
            runner_out=runners,
        )
    assert runners[0].last_rerun_recording == str(tmp_path / "S.rrd")


def test_the_runner_names_the_recording_when_the_result_cannot_be_written(
    tmp_path: Path,
) -> None:
    trajectory = MagicMock()
    trajectory.active = True
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    runners: list[ScenarioRunner] = []
    with pytest.raises(OSError):
        _run(
            tmp_path,
            trajectory,
            write_result=MagicMock(side_effect=OSError("disk full")),
            rerun=_converter(),
            runner_out=runners,
        )
    assert runners[0].last_rerun_recording == str(tmp_path / "S.rrd")


def test_the_runner_names_the_recording_of_a_run_with_a_verdict(
    tmp_path: Path,
) -> None:
    trajectory = MagicMock()
    trajectory.active = True
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    runner = _run(tmp_path, trajectory, rerun=_converter())
    assert runner.last_rerun_recording == str(tmp_path / "S.rrd")


def test_a_run_that_raises_before_its_log_names_no_recording(
    tmp_path: Path,
) -> None:
    # Not the last run's: a queue would name it in this run's errored result.
    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        runner = ScenarioRunner(MagicMock(), output_dir=tmp_path)
    runner.rerun = _converter()
    runner.last_rerun_recording = str(tmp_path / "Earlier.rrd")
    scenario = _mock_scenario()
    scenario.random_seed = -1
    with pytest.raises(ValueError):
        runner.run_scenario(scenario, reset_world=False)
    assert runner.last_rerun_recording is None
    runner.rerun.submit.assert_not_called()


def test_a_runner_names_no_recording_before_it_runs(tmp_path: Path) -> None:
    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        runner = ScenarioRunner(MagicMock(), output_dir=tmp_path)
    assert runner.last_rerun_recording is None


def test_a_log_that_never_started_is_not_converted(tmp_path: Path) -> None:
    # start() failed: whatever file is at the path (an earlier run's) is not
    # this run's log.
    trajectory = MagicMock()
    trajectory.active = False
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    trajectory.path.write_text('{"type":"world"}\n')
    rerun = MagicMock()
    _run(tmp_path, trajectory, rerun=rerun)
    rerun.submit.assert_not_called()


@pytest.mark.parametrize(
    "error", [RuntimeError("CommonRoad worker died"), KeyboardInterrupt()]
)
def test_a_run_whose_metrics_raise_ends_its_log_without_the_loop_verdict(
    tmp_path: Path, error: BaseException
) -> None:
    # The verdict of the tick loop alone is not the run's: a MetricCondition
    # judged after it may fail the run.  No result is written, so the log
    # mirrors that and ends without one, and is still converted (#2067).
    trajectory = MagicMock()
    trajectory.active = True
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    rerun = MagicMock()
    write_result = MagicMock()
    with (
        patch(
            "autoware_carla_scenario.scenario_runner._judge_metrics",
            new=MagicMock(side_effect=error),
        ),
        pytest.raises(type(error)),
    ):
        _run(tmp_path, trajectory, write_result=write_result, rerun=rerun)
    trajectory.record_result.assert_not_called()
    trajectory.close.assert_called_once()
    rerun.submit.assert_called_once_with(trajectory.path, ANY)
    write_result.assert_not_called()


def test_a_run_whose_coverage_end_raises_keeps_its_verdict(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The coverage's end is best effort, as its file (#2747): it does not
    judge the run, whose verdict the log ends with and the result writes.
    A collector whose end failed writes no file (#3585)."""
    trajectory = MagicMock()
    trajectory.active = True
    trajectory.path = tmp_path / "S.trajectory.jsonl"
    rerun = MagicMock()
    write_result = MagicMock()
    with caplog.at_level(logging.WARNING, logger="autoware_carla_scenario"):
        _run(
            tmp_path,
            trajectory,
            write_result=write_result,
            rerun=rerun,
            coverage_end_error=ValueError("coverage broke"),
        )
    trajectory.record_result.assert_called_once()
    assert trajectory.record_result.call_args.args[0].passed
    write_result.assert_called_once()
    assert write_result.call_args.args[4].passed
    rerun.submit.assert_called_once_with(trajectory.path, ANY)
    assert "Sampling the coverage at the run's end failed" in caplog.text
    assert "coverage broke" in caplog.text


# -- A failure the loop reached stands when judging the metrics raises (#3585)


class _FiresOn:
    """A live fail condition (an ego collision) that fires on the first tick
    it is checked on, in the attempts *attempts* names (counted from 1)."""

    def __init__(self, attempts: set[int]) -> None:
        self.label = "ego collided"
        self.attempts = attempts
        self.attempt = 0

    def check(self, world: Any, elapsed: float) -> Any:
        from autoware_carla_scenario.conditions import ScenarioResult

        del world
        if self.attempt not in self.attempts:
            return None
        return ScenarioResult(
            passed=True, message="ego collided", elapsed_seconds=elapsed
        )

    def prepare(self, world: Any) -> None:
        del world

    def get_details(self) -> dict[str, Any]:
        return {}

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


def _queued_runs(
    tmp_path: Path,
    *,
    fires_on: set[int],
    judge_error: BaseException | None = None,
    judge_error_attempts: set[int] | None = None,
    coverage_end_error: BaseException | None = None,
    cooldown_max_retries: int = 1,
) -> tuple[Any, list[Any], MagicMock, Any, MagicMock]:
    """Run one scenario through a real ScenarioRunner in a ScenarioQueue
    (``continue_on_error``), on stand-ins: a live fail condition that fires
    in the attempts *fires_on* names (counted from 1), a MetricCondition
    judged after the loop, and *judge_error* raised judging the metrics in
    the attempts *judge_error_attempts* names (every attempt by default).
    The queue, its results, the result writer, the MetricCondition and the
    coverage collector."""
    from autoware_carla_scenario.conditions import MetricCondition
    from autoware_carla_scenario.failure import FailureCategory
    from autoware_carla_scenario.metrics import COLLISION_AT_FAULT
    from autoware_carla_scenario.scenario_queue import ScenarioQueue

    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        runner = ScenarioRunner(MagicMock(), output_dir=tmp_path)
    world = MagicMock()
    frame = {"n": 0}
    world.tick.side_effect = lambda: frame.__setitem__("n", frame["n"] + 1)
    world.get_snapshot.side_effect = lambda: SimpleNamespace(frame=frame["n"])
    runner._world = world
    runner._pace_tick = lambda: None  # type: ignore[method-assign]
    runner._traffic_backend = MagicMock()
    runner.reset_world = MagicMock()  # type: ignore[method-assign]
    runner.rerun = None
    live = _FiresOn(fires_on)
    metric = MetricCondition(COLLISION_AT_FAULT, label="collision at fault")
    scenario = _mock_scenario()
    scenario.STABILIZE_TICKS = 1
    scenario._pass_conditions = []
    scenario._fail_conditions = [live, metric]
    scenario._pre_tick_actions = []
    scenario._post_tick_actions = []
    scenario._pre_tick_callbacks = []
    scenario._post_tick_callbacks = []
    scenario.fail_category.return_value = FailureCategory.COLLISION
    ticks = {"n": 0}

    def setup() -> None:
        live.attempt += 1
        ticks["n"] = 0

    def is_done() -> bool:
        ticks["n"] += 1
        return ticks["n"] > 3

    scenario.setup.side_effect = setup
    scenario.is_done.side_effect = is_done
    scenario.create_ego.side_effect = lambda *_, **__: _Ego()
    write_result = MagicMock()

    def judged(_s: Any, _r: Any, _w: Any, result: Any, *_: Any, **__: Any) -> Any:
        if judge_error is not None and (
            judge_error_attempts is None or live.attempt in judge_error_attempts
        ):
            raise judge_error
        return result

    judge = MagicMock(side_effect=judged)
    queue = ScenarioQueue(
        server=MagicMock(),
        output_dir=tmp_path,
        cooldown_max_retries=cooldown_max_retries,
    )
    queue._runner = runner  # type: ignore[assignment]
    queue.add(scenario)
    with (
        patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
        patch("autoware_carla_scenario.scenario_runner.CoverageCollector") as cov,
        patch(
            "autoware_carla_scenario.scenario_runner._write_result", new=write_result
        ),
        patch("autoware_carla_scenario.scenario_runner._record_run"),
        patch("autoware_carla_scenario.scenario_runner._judge_metrics", new=judge),
        patch(
            "autoware_carla_scenario.scenario_runner._collision_event_monitor",
            new=MagicMock(return_value=_npc_monitor()),
        ),
        patch("autoware_carla_scenario.scenario_runner._ScenarioClock") as clock,
        patch(
            "autoware_carla_scenario.scenario_runner.TrajectoryRecorder",
            new=MagicMock(return_value=MagicMock(active=False)),
        ),
    ):
        clock.return_value.simulated = 0.05
        if coverage_end_error is not None:
            cov.return_value.end.side_effect = coverage_end_error
        results = queue.run_all(continue_on_error=True)
    return queue, results, write_result, metric, cov.return_value


def test_a_failure_stands_when_judging_its_metrics_raises(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The issue's case: the ego collided on the first attempt and judging
    the metrics raised.  The failure is written, not retried -- a retry that
    passed would report the collision as a pass -- nor turned into an error
    the gate refuses the set for; the metric condition is not judged, and
    says why (#3585)."""
    from autoware_carla_scenario.metric_batch import MetricEvaluationError

    with caplog.at_level(logging.ERROR, logger="autoware_carla_scenario"):
        queue, results, write_result, metric, _cov = _queued_runs(
            tmp_path,
            fires_on={1},
            judge_error=MetricEvaluationError("the CommonRoad worker died"),
            # A retry would neither collide nor raise, and pass.
            judge_error_attempts={1},
        )
    assert len(results) == 1
    result = results[0]
    assert not result.passed
    assert result.message == "ego collided"
    assert result.failure is not None and result.failure.condition
    assert queue.errored_indices() == []
    # Written once, the failure: no second attempt ran.
    write_result.assert_called_once()
    assert write_result.call_args.args[4] is result
    queue._runner.reset_world.assert_not_called()
    statuses = {s.label: s for s in result.condition_statuses}
    status = statuses[f"fail[1]({metric.label})"]
    assert not status.satisfied
    assert status.message == (
        "not judged: MetricEvaluationError: the CommonRoad worker died"
    )
    assert status.details["judged"] is False
    # Logged with its traceback.
    record = next(r for r in caplog.records if "Judging the metric" in r.message)
    assert record.exc_info is not None
    assert "the CommonRoad worker died" in caplog.text


def test_a_pass_whose_metrics_raise_still_errors(tmp_path: Path) -> None:
    """A pass the metrics could not judge cannot be trusted: the attempt
    raises, is retried, and errors once its retries are spent."""
    from autoware_carla_scenario.metric_batch import MetricEvaluationError

    queue, results, write_result, _metric, _cov = _queued_runs(
        tmp_path,
        fires_on=set(),
        judge_error=MetricEvaluationError("the CommonRoad worker died"),
    )
    assert queue.errored_indices() == [0]
    assert not results[0].passed
    assert "MetricEvaluationError" in results[0].message
    write_result.assert_not_called()


def test_an_interrupt_while_judging_a_failure_propagates(tmp_path: Path) -> None:
    """Ctrl-C is not an error of the metrics: it stops the batch."""
    with pytest.raises(KeyboardInterrupt):
        _queued_runs(tmp_path, fires_on={1}, judge_error=KeyboardInterrupt())


def test_a_failure_stands_when_the_coverage_end_raises(
    tmp_path: Path,
) -> None:
    queue, results, write_result, _metric, cov = _queued_runs(
        tmp_path, fires_on={1}, coverage_end_error=RuntimeError("server gone")
    )
    assert not results[0].passed
    assert results[0].message == "ego collided"
    assert queue.errored_indices() == []
    write_result.assert_called_once()
    # No coverage file without its end.
    cov.write.assert_not_called()


def test_the_log_ends_with_the_verdict_the_metrics_returned(tmp_path: Path) -> None:
    # A MetricCondition judged after the loop decides the log's result, as
    # it does the result JSON's.
    trajectory = MagicMock()
    trajectory.active = True
    judged = MagicMock(
        side_effect=lambda scenario, recorder, world, result, *_, **__: type(result)(
            passed=False, message="metric NG", elapsed_seconds=0.1
        )
    )
    with (
        patch("autoware_carla_scenario.scenario_runner._judge_metrics", new=judged),
        pytest.raises(AssertionError),
    ):
        # _run asserts a passing result; this one is not.
        _run(tmp_path, trajectory)
    trajectory.record_result.assert_called_once()
    assert trajectory.record_result.call_args.args[0].message == "metric NG"


def test_a_failing_recorder_stop_still_ends_the_trajectory_log(tmp_path: Path) -> None:
    trajectory = MagicMock()
    trajectory.active = True
    runner = _run(tmp_path, trajectory, stop_recorder_fails=True)
    runner._client.stop_recorder.assert_called_once()
    trajectory.record_result.assert_called_once()
    trajectory.close.assert_called_once()


def _recorder_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, start_recorder: Any
) -> tuple[MagicMock, MagicMock]:
    """The client and the trajectory log of a run whose ``start_recorder``
    is *start_recorder* (a side effect)."""
    trajectory = MagicMock()
    trajectory.active = True
    with caplog.at_level(logging.INFO, logger="autoware_carla_scenario"):
        runner = _run(tmp_path, trajectory, start_recorder=start_recorder)
    trajectory.record_warmup.assert_called_once()
    return cast(MagicMock, runner._client), trajectory


@pytest.mark.parametrize("reply", ["", None])
def test_a_recorder_that_names_no_file_is_unavailable(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, reply: str | None
) -> None:
    """CARLA answers "" rather than raising when it cannot open the file (a
    remote or containerised server): the run goes on as when it raises, with
    no recording to stop and none in the warmup record (#4439)."""
    client, trajectory = _recorder_run(tmp_path, caplog, lambda path: reply)
    ticks, start_frame, end_frame = trajectory.record_warmup.call_args.args
    assert (ticks, start_frame) == (0, -1)
    assert end_frame > 0
    client.stop_recorder.assert_not_called()
    assert "CARLA recorder unavailable" in caplog.text
    assert "could not open" in caplog.text
    assert "Recording to" not in caplog.text


def test_a_recorder_that_names_its_file_records(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    client, trajectory = _recorder_run(tmp_path, caplog, lambda path: path)
    ticks, start_frame, end_frame = trajectory.record_warmup.call_args.args
    assert start_frame >= 0
    assert ticks == end_frame - start_frame > 0
    client.stop_recorder.assert_called_once()
    assert "CARLA recorder unavailable" not in caplog.text
    assert "Recording to" in caplog.text


def test_a_recorder_that_names_no_file_but_writes_one_records(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An empty answer is a failure only where no file was written: a server
    that records without naming the file still records."""

    def start(path: str) -> str:
        Path(path).write_bytes(b"")
        return ""

    client, trajectory = _recorder_run(tmp_path, caplog, start)
    _ticks, start_frame, _end_frame = trajectory.record_warmup.call_args.args
    assert start_frame >= 0
    client.stop_recorder.assert_called_once()
    assert "CARLA recorder unavailable" not in caplog.text


def test_the_conditions_are_closed_before_the_ego_is_destroyed(tmp_path: Path) -> None:
    """A condition's sensor is attached to the ego: it is stopped and destroyed
    through its own handle while the run's world, and the ego, still exist."""
    trajectory = MagicMock()
    trajectory.active = False
    scenarios: list[Any] = []
    order: list[str] = []
    real_run_scenario = ScenarioRunner.run_scenario

    def run_scenario(self: ScenarioRunner, scenario: Any, **kwargs: Any) -> Any:
        scenario.close_conditions.side_effect = lambda: order.append("close")
        ego = scenario.create_ego.return_value
        ego.destroy.side_effect = lambda: order.append("destroy ego")
        return real_run_scenario(self, scenario, **kwargs)

    with patch.object(ScenarioRunner, "run_scenario", run_scenario):
        _run(tmp_path, trajectory, scenario_out=scenarios)
    scenarios[0].close_conditions.assert_called_once_with()
    assert order == ["close", "destroy ego"]


def test_the_result_records_the_traffic_as_it_was_before_the_backend_closed(
    tmp_path: Path,
) -> None:
    """What drove the traffic, with how many vehicles were at each level, is
    read before close(), which forgets it."""
    from autoware_carla_scenario.traffic import NullTrafficBackend

    class _Backend(NullTrafficBackend):
        closed = False

        def fidelity_census(self) -> dict[str, int]:
            return {} if self.closed else {"microscopic": 3, "mesoscopic": 9}

        def close(self) -> None:
            self.closed = True

    write_result = MagicMock()
    trajectory = MagicMock()
    trajectory.active = False
    _run(tmp_path, trajectory, traffic_backend=_Backend(), write_result=write_result)
    traffic = write_result.call_args.args[5]
    assert traffic == {
        "backend": "none",
        "fidelity": {"microscopic": 3, "mesoscopic": 9},
    }


def test_a_backend_that_cannot_count_its_traffic_does_not_end_the_run(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.traffic import NullTrafficBackend

    class _Backend(NullTrafficBackend):
        def fidelity_census(self) -> dict[str, int]:
            raise RuntimeError("gone")

    write_result = MagicMock()
    trajectory = MagicMock()
    trajectory.active = False
    _run(tmp_path, trajectory, traffic_backend=_Backend(), write_result=write_result)
    assert write_result.call_args.args[5] is None


def test_the_traffic_record_is_written_into_the_result(tmp_path: Path) -> None:
    import json

    from autoware_carla_scenario.conditions.base import ScenarioResult
    from autoware_carla_scenario.scenario_runner import _write_result

    path = tmp_path / "x_result.json"
    with patch("autoware_carla_scenario.environment.write", return_value=None):
        _write_result(
            path,
            tmp_path,
            "x",
            MagicMock(),
            ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0),
            {"backend": "sumo", "fidelity": {"mesoscopic": 2}},
        )
    data = json.loads(path.read_text())
    assert data["traffic"] == {"backend": "sumo", "fidelity": {"mesoscopic": 2}}


def _write_traffic(tmp_path: Path, traffic: Any) -> Path:
    from autoware_carla_scenario.conditions.base import ScenarioResult
    from autoware_carla_scenario.scenario_runner import _write_result

    path = tmp_path / "x_result.json"
    with patch("autoware_carla_scenario.environment.write", return_value=None):
        _write_result(
            path,
            tmp_path,
            "x",
            MagicMock(),
            ScenarioResult(passed=True, message="ok", elapsed_seconds=1.0),
            traffic,
        )
    return path


def _strict_json(text: str) -> Any:
    """*text* read as strict JSON parsers (jq, ``JSON.parse``) read it."""
    import json

    def refuse(constant: str) -> Any:
        raise ValueError(f"not JSON: {constant}")

    return json.loads(text, parse_constant=refuse)


def test_a_traffic_number_that_is_not_finite_is_written_as_null(
    tmp_path: Path,
) -> None:
    """A plugin backend's ``describe()`` with an infinity is strict JSON in
    the result, as the result's own values are (#3481)."""
    path = _write_traffic(
        tmp_path,
        {"backend": "x", "lookahead_m": float("inf"), "radii": (1.0, float("nan"))},
    )
    data = _strict_json(path.read_text())
    assert data["traffic"] == {
        "backend": "x",
        "lookahead_m": None,
        "radii": [1.0, None],
    }


def test_a_traffic_record_json_cannot_hold_is_left_out_not_the_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A value JSON cannot hold (a ``Path``) leaves the traffic record out,
    with a warning, as one that cannot be read is: the result is written
    (#3481)."""
    with caplog.at_level("WARNING"):
        path = _write_traffic(tmp_path, {"backend": "x", "net": Path("/n.xml")})
    data = _strict_json(path.read_text())
    assert data["passed"] is True
    assert "traffic" not in data
    assert "Leaving out what drove the traffic" in caplog.text


def test_a_traffic_record_that_holds_itself_is_left_out_not_the_result(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A ``describe()`` whose record refers to itself is left out, with a
    warning, as one JSON cannot hold is: the result is written (#3481)."""
    looped: dict[str, Any] = {"backend": "x"}
    looped["self"] = looped
    with caplog.at_level("WARNING"):
        path = _write_traffic(tmp_path, looped)
    data = _strict_json(path.read_text())
    assert data["passed"] is True
    assert "traffic" not in data
    assert "Leaving out what drove the traffic" in caplog.text


def _ordered_npc_monitor(trajectory: MagicMock, order: list[str]) -> MagicMock:
    """A monitor with one contact still under way, which notes in *order* when
    it is finished and closed, and when *trajectory* takes its record."""
    contact = SimpleNamespace(phase="end", duration=0.05)
    monitor = _npc_monitor([contact])
    real_finish = monitor.finish.return_value

    def finish(elapsed: float, frame: int = -1) -> list[Any]:
        order.append(f"finish {elapsed}")
        return real_finish

    monitor.finish.side_effect = finish
    monitor.close.side_effect = lambda: order.append("close")
    trajectory.record_collision.side_effect = lambda c: order.append(c.phase)
    trajectory.close.side_effect = lambda: order.append("trajectory close")
    return monitor


def test_the_contacts_still_going_end_with_the_run(tmp_path: Path) -> None:
    """#1539: the end record of a contact the run ended in is logged, at the
    last tick's time, before the monitor and the trajectory log close."""
    trajectory = MagicMock()
    trajectory.active = True
    order: list[str] = []
    monitor = _ordered_npc_monitor(trajectory, order)
    frames: list[int] = []
    trajectory.record.side_effect = lambda world, t: frames.append(
        world.get_snapshot().frame
    )
    _run(tmp_path, trajectory, npc_monitor=monitor)
    # With the frame of the tick that time is of (#2019).
    monitor.finish.assert_called_once_with(0.1, frames[-1])
    assert order == ["finish 0.1", "end", "close", "trajectory close"]


def test_the_contacts_end_with_a_run_that_raised(tmp_path: Path) -> None:
    trajectory = MagicMock()
    trajectory.active = True
    order: list[str] = []
    monitor = _ordered_npc_monitor(trajectory, order)
    with pytest.raises(ValueError, match="tick broke"):
        _run(
            tmp_path,
            trajectory,
            npc_monitor=monitor,
            tick_error=ValueError("tick broke"),
        )
    assert order == ["finish 0.1", "end", "close", "trajectory close"]


def test_a_run_that_raised_before_the_monitors_tick_ends_contacts_on_one_tick(
    tmp_path: Path,
) -> None:
    """#2019: a tick cut short between the world's tick and the NPC monitor's
    still ends the contacts under way with the frame and time of one tick --
    the tick the world last advanced to, not the monitor's last."""
    from autoware_carla_scenario.collision_events import CollisionEventMonitor

    trajectory = MagicMock()
    trajectory.active = True
    frames: list[int] = []
    trajectory.record.side_effect = lambda world, t: frames.append(
        world.get_snapshot().frame
    )
    monitor = CollisionEventMonitor()
    # A contact heard, never taken up by a tick of the monitor.
    monitor._names.update({2: "npc1", 3: "npc2"})  # noqa: SLF001
    monitor._heard.append((1, 2, 3, "npc2", 5.0))  # noqa: SLF001
    with pytest.raises(ValueError, match="tick broke"):
        _run(
            tmp_path,
            trajectory,
            npc_monitor=monitor,
            tick_error=ValueError("tick broke"),
        )
    records = [c.args[0] for c in trajectory.record_collision.call_args_list]
    assert [r.phase for r in records] == ["start", "end"]
    assert frames[-1] > 0
    assert [(r.frame, r.t) for r in records] == [(frames[-1], 0.1)] * 2
    assert all(r.start_frame == 1 for r in records)


def test_a_failing_finish_does_not_hide_why_the_run_ended(tmp_path: Path) -> None:
    trajectory = MagicMock()
    trajectory.active = True
    monitor = _npc_monitor()
    monitor.finish.side_effect = RuntimeError("finish broke")
    with pytest.raises(ValueError, match="tick broke"):
        _run(
            tmp_path,
            trajectory,
            npc_monitor=monitor,
            tick_error=ValueError("tick broke"),
        )
    # The rest of the cleanup still went.
    monitor.close.assert_called_once_with()
    trajectory.close.assert_called_once_with()


# -- An ego that gives up waiting, a run that raises, the walkers' controllers


class _GivesUp(_Ego):
    """An ego whose stack never becomes ready: it gives up on its first wait
    tick."""

    is_initialized = False
    termination_reason = "Autoware never became ready"

    def on_tick(self, world: Any, elapsed: float) -> None:
        del world, elapsed
        self.termination_requested = True


def _stand_in_run(
    tmp_path: Path,
    *,
    ego: Any = None,
    pass_conditions: list[Any] | None = None,
    tick_error: BaseException | None = None,
    reset_world: bool = True,
    reset_error: BaseException | None = None,
    setup: Any = None,
    runner_out: list[ScenarioRunner] | None = None,
    scenario_out: list[Any] | None = None,
    timeout_seconds: float | None = None,
    output_dir: Path | None = None,
    server: Any = None,
    carla_out: list[Any] | None = None,
) -> tuple[ScenarioRunner, MagicMock, MagicMock, Any]:
    """Run a scenario of one tick through run_scenario on stand-ins, with
    ``reset_world`` replaced by a mock: the runner, its world, the scenario's
    result writer, and the result.  An error of the run propagates: the runner
    is then in *runner_out*.  The runner writes to *output_dir*, *tmp_path* by
    default, and is given *server* (a mock by default).  With *carla_out*, a
    :class:`_DyingCarla` given there plays the server: the world's ticks and
    the client's calls go through it."""
    with patch("autoware_carla_scenario.scenario_runner.carla.Client"):
        runner = ScenarioRunner(
            MagicMock() if server is None else server,
            output_dir=tmp_path if output_dir is None else output_dir,
        )
    world = MagicMock()
    frame = {"n": 0}

    def tick() -> None:
        for carla in carla_out or ():
            carla.call()
        frame["n"] += 1

    world.tick.side_effect = tick
    for carla in carla_out or ():
        client = cast(MagicMock, runner._client)
        client.set_timeout.side_effect = carla.set_timeout
        client.stop_recorder.side_effect = carla.call
    world.get_snapshot.side_effect = lambda: SimpleNamespace(frame=frame["n"])
    runner._world = world
    runner._pace_tick = lambda: None  # type: ignore[method-assign]
    runner._traffic_backend = MagicMock()
    runner.reset_world = MagicMock(side_effect=reset_error)  # type: ignore[method-assign]
    if runner_out is not None:
        runner_out.append(runner)
    scenario = _mock_scenario()
    scenario.STABILIZE_TICKS = 1
    scenario._pass_conditions = pass_conditions or []
    scenario._fail_conditions = []
    scenario._pre_tick_actions = []
    scenario._post_tick_actions = []
    scenario._pre_tick_callbacks = []
    scenario._post_tick_callbacks = []
    if tick_error is not None:
        error = tick_error

        def fail(world: Any) -> None:
            raise error

        scenario._post_tick_callbacks = [fail]
    if setup is not None:
        scenario.setup.side_effect = setup
    scenario.is_done.side_effect = [False, True]
    scenario.create_ego.return_value = ego or _Ego()
    if scenario_out is not None:
        scenario_out.append(scenario)
    write_result = MagicMock()
    with (
        patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
        patch("autoware_carla_scenario.scenario_runner.CoverageCollector"),
        patch(
            "autoware_carla_scenario.scenario_runner._write_result", new=write_result
        ),
        patch("autoware_carla_scenario.scenario_runner._record_run"),
        patch(
            "autoware_carla_scenario.scenario_runner._collision_event_monitor",
            new=MagicMock(return_value=_npc_monitor()),
        ),
        patch("autoware_carla_scenario.scenario_runner._ScenarioClock") as clock,
        patch(
            "autoware_carla_scenario.scenario_runner.TrajectoryRecorder",
            new=MagicMock(return_value=MagicMock(active=False)),
        ),
    ):
        clock.return_value.simulated = 0.05
        result = runner.run_scenario(
            scenario, timeout_seconds=timeout_seconds, reset_world=reset_world
        )
    return runner, world, write_result, result


def test_a_latched_handbrake_is_checked_after_every_brake_release_tick(
    tmp_path: Path,
) -> None:
    # The init phase's release can leave the handbrake of a vehicle driven by
    # Ackermann control latched (autowarefoundation/autoware_carla_interface_v2#6): each tick the
    # brakes take to come off is followed by a check that releases it again.
    from autoware_carla_scenario.entity.ego import EgoVehicle
    from autoware_carla_scenario.scenario_runner import _brake_release_ticks

    ego = EgoVehicle()
    observations: list[int] = []
    checks: list[tuple[int, int]] = []
    runners: list[ScenarioRunner] = []

    def check(world: Any, attempt: int, scenario_name: str) -> None:
        checks.append((attempt, world.tick.call_count))

    with (
        patch.object(ScenarioRunner, "_release_vehicles") as release,
        patch.object(ScenarioRunner, "_release_latched_vehicles", side_effect=check),
        patch.object(
            ego, "spawn", return_value=SimpleNamespace(id=7, type_id="vehicle.x")
        ),
        patch.object(
            ego,
            "on_brake_release_tick",
            side_effect=lambda world: observations.append(world.tick.call_count),
        ),
    ):
        release.side_effect = lambda world: checks.append((0, world.tick.call_count))
        _stand_in_run(tmp_path, ego=ego, runner_out=runners)

    ticks = _brake_release_ticks(runners[0]._world)  # type: ignore[arg-type]
    (_, released_at), *rest = checks
    assert rest == [(n, released_at + n) for n in range(1, ticks + 1)]
    # The driver still receives each frame while the runner releases the brakes.
    assert observations == [frame for _, frame in rest]


def test_the_recorder_is_handed_an_absolute_path_for_a_relative_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CARLA server takes a relative path from its own directory, so the
    recorder log would land outside a relative ``output_dir`` (#2382)."""
    from autoware_carla_scenario.conditions import AlwaysTrueCondition

    monkeypatch.chdir(tmp_path)
    runner, _world, _write, result = _stand_in_run(
        tmp_path,
        pass_conditions=[AlwaysTrueCondition(label="done")],
        output_dir=Path("outputs"),
    )
    assert result is not None and result.passed
    client = runner._client
    client.start_recorder.assert_called_once()  # type: ignore[attr-defined]
    (handed,) = client.start_recorder.call_args.args  # type: ignore[attr-defined]
    assert Path(handed).is_absolute()
    assert Path(handed).parent == tmp_path.resolve() / "outputs"
    assert Path(handed).suffix == ".log"


def test_the_recorder_keeps_a_symlinked_output_dir_as_given(tmp_path: Path) -> None:
    """An absolute ``output_dir`` reaches the recorder as it was spelled, its
    symlinks not resolved: a CARLA server in another mount namespace may see
    the link's path but not its target."""
    from autoware_carla_scenario.conditions import AlwaysTrueCondition

    (tmp_path / "real").mkdir()
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real", target_is_directory=True)
    runner, _world, _write, result = _stand_in_run(
        tmp_path,
        pass_conditions=[AlwaysTrueCondition(label="done")],
        output_dir=link,
    )
    assert result is not None and result.passed
    client = runner._client
    (handed,) = client.start_recorder.call_args.args  # type: ignore[attr-defined]
    assert Path(handed).parent == link


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan")])
def test_a_default_timeout_that_never_fires_is_refused_before_the_run_starts(
    tmp_path: Path, seconds: float
) -> None:
    # Not once the ego is up and the world has ticked through its warm-up,
    # where the default timeout is registered (#2287).
    runners: list[ScenarioRunner] = []
    scenarios: list[Any] = []
    ego = _Ego()
    with pytest.raises(
        ValueError, match=r"^timeout_seconds must be positive and finite"
    ):
        _stand_in_run(
            tmp_path,
            ego=ego,
            timeout_seconds=seconds,
            runner_out=runners,
            scenario_out=scenarios,
        )
    world = runners[0]._world
    world.apply_settings.assert_not_called()  # type: ignore[union-attr]
    world.tick.assert_not_called()  # type: ignore[union-attr]
    scenarios[0].setup.assert_not_called()
    ego.spawn.assert_not_called()
    runners[0].reset_world.assert_not_called()  # type: ignore[attr-defined]


def test_driver_termination_during_brake_release_precedes_pass_conditions(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.conditions import AlwaysTrueCondition
    from autoware_carla_scenario.entity.externally_driven import ExternallyDrivenEgo
    from autoware_carla_scenario.failure import FailureCategory

    class StopsOnRelease(ExternallyDrivenEgo):
        def on_brake_release_tick(self, world: Any) -> None:
            self._terminate("stopped during brake release")

    ego = StopsOnRelease()
    with patch.object(
        ego, "spawn", return_value=SimpleNamespace(id=7, type_id="vehicle.x")
    ):
        runner, _, _, result = _stand_in_run(
            tmp_path, ego=ego, pass_conditions=[AlwaysTrueCondition(label="at_start")]
        )
    assert not result.passed
    assert result.failure is not None
    assert result.failure.category == FailureCategory.DRIVER
    assert result.elapsed_seconds == 0.0
    assert result.condition_statuses == []
    backend: Any = runner._traffic_backend
    backend.start.assert_not_called()


def test_an_ego_that_gives_up_waiting_fails_the_run_before_it_begins(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.conditions import AlwaysTrueCondition
    from autoware_carla_scenario.failure import FailureCategory

    ego: Any = _GivesUp()
    with patch.object(ScenarioRunner, "_release_vehicles") as release:
        runner, _world, write_result, result = _stand_in_run(
            tmp_path,
            ego=ego,
            # True at the initial pose: it would pass the run on its first tick.
            pass_conditions=[AlwaysTrueCondition(label="ego_stopped_before_line")],
            reset_world=False,
        )
    assert not result.passed
    assert result.message == (
        "Ego entity requested session termination: Autoware never became ready"
    )
    assert result.elapsed_seconds == 0.0
    assert result.failure is not None
    assert result.failure.category == FailureCategory.DRIVER
    assert result.failure.condition == ""
    # No condition was ever checked: the always-true one is not reported
    # as satisfied beside the failure.
    assert result.condition_statuses == []
    # The vehicles were never released, nor the traffic started.
    backend: Any = runner._traffic_backend
    release.assert_not_called()
    backend.start.assert_not_called()
    # The cleanup went as for any other run, and the result was written.
    ego.on_scenario_end.assert_called_once()
    ego.destroy.assert_called_once_with()
    backend.close.assert_called_once_with()
    write_result.assert_called_once()


def test_a_run_its_ego_gave_up_on_checks_no_condition(tmp_path: Path) -> None:
    from autoware_carla_scenario.conditions import AlwaysTrueCondition
    from autoware_carla_scenario.failure import FailureCategory

    class _NotReady(AlwaysTrueCondition):
        def check(self, world: Any, elapsed: float) -> Any:
            raise RuntimeError("checked before its first tick")

    _runner, _world, _write, result = _stand_in_run(
        tmp_path,
        ego=_GivesUp(),
        pass_conditions=[_NotReady(label="not_ready")],
        reset_world=False,
    )
    assert not result.passed
    assert result.failure is not None
    assert result.failure.category == FailureCategory.DRIVER


def test_a_run_that_raises_resets_the_world_before_the_error_propagates(
    tmp_path: Path,
) -> None:
    runners: list[ScenarioRunner] = []
    with pytest.raises(RuntimeError, match="time-out"):
        _stand_in_run(
            tmp_path,
            tick_error=RuntimeError("time-out of 10000ms"),
            runner_out=runners,
        )
    runners[0].reset_world.assert_called_once_with("MagicMock")  # type: ignore[attr-defined]


def test_a_reset_that_fails_after_a_run_that_raised_does_not_hide_its_error(
    tmp_path: Path,
) -> None:
    runners: list[ScenarioRunner] = []
    with pytest.raises(ValueError, match="tick broke"):
        _stand_in_run(
            tmp_path,
            tick_error=ValueError("tick broke"),
            reset_error=RuntimeError("reset broke"),
            runner_out=runners,
        )
    runners[0].reset_world.assert_called_once()  # type: ignore[attr-defined]


def test_a_run_that_raises_is_not_reset_when_the_caller_resets(tmp_path: Path) -> None:
    # A queue passes reset_world=False and resets before the next attempt.
    runners: list[ScenarioRunner] = []
    with pytest.raises(ValueError, match="tick broke"):
        _stand_in_run(
            tmp_path,
            tick_error=ValueError("tick broke"),
            reset_world=False,
            runner_out=runners,
        )
    runners[0].reset_world.assert_not_called()  # type: ignore[attr-defined]


def test_an_interrupted_run_propagates_without_a_reset(tmp_path: Path) -> None:
    runners: list[ScenarioRunner] = []
    with pytest.raises(KeyboardInterrupt):
        _stand_in_run(
            tmp_path,
            tick_error=KeyboardInterrupt(),
            runner_out=runners,
        )
    runners[0].reset_world.assert_not_called()  # type: ignore[attr-defined]


def test_a_run_that_ends_normally_is_reset_once(tmp_path: Path) -> None:
    runner, _world, _write, result = _stand_in_run(tmp_path)
    assert result.passed
    runner.reset_world.assert_called_once_with("MagicMock")  # type: ignore[attr-defined]


def test_a_run_ended_by_is_done_records_each_conditions_status(
    tmp_path: Path,
) -> None:
    # One entry per registered condition, as the pass, fail and termination
    # paths record (docs/usage.md), not an empty list (#2243).
    from autoware_carla_scenario.conditions import AlwaysTrueCondition

    class _Never(AlwaysTrueCondition):
        def check(self, world: Any, elapsed: float) -> Any:
            return None

    never = _Never(label="never")
    _runner, _world, _write, result = _stand_in_run(
        tmp_path, pass_conditions=[never], reset_world=False
    )
    assert result.passed
    assert result.message == "Scenario completed successfully"
    assert [
        (s.role, s.condition_type, s.satisfied) for s in result.condition_statuses
    ] == [("pass", "_Never", False)]
    assert result.condition_statuses[0].message == "not yet satisfied"


def _driven_walker(walker_id: int) -> MagicMock:
    """Put a walker on a stand-in controller in the walker AI's state, as a
    run before left it; the controller."""
    from autoware_carla_scenario.entity import _walker_ai

    controller = MagicMock()
    driven = _walker_ai._Driven(controller, [], None)
    driven.running = True
    _walker_ai._DRIVEN[walker_id] = driven
    _walker_ai._GIVING_WAY[walker_id] = 1.0
    return controller


def test_the_walkers_a_run_before_left_are_forgotten_at_its_start(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.entity import _walker_ai

    controller = _driven_walker(42)
    seen: list[tuple[dict[int, Any], dict[int, float]]] = []

    def setup() -> None:
        seen.append((dict(_walker_ai._DRIVEN), dict(_walker_ai._GIVING_WAY)))

    try:
        _stand_in_run(tmp_path, setup=setup)
    finally:
        _walker_ai.forget_all()
    assert seen == [({}, {})]
    # Forgotten, not destroyed: the leftovers' sweep destroys the controller.
    assert controller.mock_calls == []


def test_the_walkers_of_a_run_are_forgotten_without_a_call_per_walker(
    tmp_path: Path,
) -> None:
    """A run's cleanup calls nothing on a walker's controller: after a server
    that died mid-run, each call could wait out the client's timeout."""
    from autoware_carla_scenario.entity import _walker_ai

    controllers: list[MagicMock] = []

    def setup() -> None:
        # Walkers the run drives on their controllers.
        controllers.extend(_driven_walker(walker_id) for walker_id in (7, 8, 9))

    try:
        with pytest.raises(ValueError, match="tick broke"):
            _stand_in_run(tmp_path, setup=setup, tick_error=ValueError("tick broke"))
        assert _walker_ai._DRIVEN == {}
        assert _walker_ai._GIVING_WAY == {}
    finally:
        _walker_ai.forget_all()
    assert [c.mock_calls for c in controllers] == [[], [], []]


def test_forget_all_forgets_every_walker_without_calling_the_server() -> None:
    from autoware_carla_scenario.entity import _walker_ai

    controller = _driven_walker(1)
    controller.stop.side_effect = RuntimeError("time-out of 60000ms")
    controller.destroy.side_effect = RuntimeError("time-out of 60000ms")
    _walker_ai._WALKING._placed[4] = (0.0,) * 7 + (False,)  # type: ignore[assignment]
    _walker_ai.forget_all()
    assert controller.mock_calls == []
    assert _walker_ai._DRIVEN == {}
    assert _walker_ai._GIVING_WAY == {}
    assert _walker_ai._WALKING._placed == {}


class _Stale:
    """A condition whose result carries a time earlier than the tick it is
    returned on (#2685)."""

    def __init__(self, passed: bool) -> None:
        self.label = "stale"
        self._passed = passed

    def check(self, world: Any, elapsed: float) -> Any:
        from autoware_carla_scenario.conditions import ScenarioResult

        del world, elapsed
        return ScenarioResult(
            passed=self._passed, message="happened at 0.01s", elapsed_seconds=0.01
        )

    def get_details(self) -> dict[str, Any]:
        return {}

    def reset(self) -> None:
        pass

    def close(self) -> None:
        pass


def test_a_pass_ends_the_run_on_the_tick_it_fired_on(tmp_path: Path) -> None:
    """The run's time is the tick it ended on, not a time the condition's
    result carries from earlier; its message is kept (#2685)."""
    _runner, _world, _write, result = _stand_in_run(
        tmp_path, pass_conditions=[_Stale(passed=True)]
    )
    assert result is not None and result.passed
    assert result.elapsed_seconds == pytest.approx(0.05)
    assert result.message == "happened at 0.01s"


def test_a_failure_is_at_the_tick_it_fired_on(tmp_path: Path) -> None:
    """``Failure.at`` and the result's time -- what coverage's ``failed_at``
    and the MetricConditions' judgement read -- are the tick's (#2685)."""
    scenarios: list[Any] = []
    stale = _Stale(passed=False)

    def setup() -> None:
        scenarios[0]._fail_conditions.append(stale)

    _runner, _world, _write, result = _stand_in_run(
        tmp_path, setup=setup, scenario_out=scenarios
    )
    assert result is not None and not result.passed
    assert result.message == "happened at 0.01s"
    assert result.elapsed_seconds == pytest.approx(0.05)
    assert result.failure is not None
    assert result.failure.at == pytest.approx(0.05)


def test_metrics_not_judged_keeps_an_earlier_reason() -> None:
    """A metric condition already not judged for a reason of its own (the
    heavy metrics off) keeps it; one that was judged, or not yet, is not
    judged for the error.  The live condition's status, and the failure,
    are left as they were (#3585)."""
    from autoware_carla_scenario.conditions import (
        ConditionStatus,
        MetricCondition,
        ScenarioResult,
    )
    from autoware_carla_scenario.metrics import COLLISION_AT_FAULT
    from autoware_carla_scenario.scenario_runner import (
        _metrics_not_judged,
        _status_label,
    )

    live = _FiresOn({1})
    heavy = MetricCondition(COLLISION_AT_FAULT, label="heavy")
    heavy.mark_not_judged("heavy metrics off")
    judged = MetricCondition(COLLISION_AT_FAULT, label="judged")
    judged.judge([0.0, 0.05], [1.0, 1.0], 0.05)
    assert judged.get_details().get("judged") is not False
    scenario = _mock_scenario()
    scenario._fail_conditions = [live, heavy, judged]
    labels = [
        _status_label("fail", i, c) for i, c in enumerate(scenario._fail_conditions)
    ]
    before = [
        ConditionStatus(
            label=label,
            satisfied=i == 0,
            message="ego collided" if i == 0 else "judged after the run",
            condition_type="X",
            role="fail",
            details={},
        )
        for i, label in enumerate(labels)
    ]
    result = ScenarioResult(
        passed=False,
        message="ego collided",
        elapsed_seconds=0.05,
        condition_statuses=list(before),
    )

    after = _metrics_not_judged(
        scenario, MagicMock(), result, "RuntimeError: worker died"
    )

    assert after is result and not after.passed
    assert [s.label for s in after.condition_statuses] == labels
    statuses = after.condition_statuses
    assert statuses[0] is before[0]
    assert statuses[1].message == "not judged: heavy metrics off"
    assert statuses[1].details["reason"] == "heavy metrics off"
    assert statuses[2].message == "not judged: RuntimeError: worker died"
    assert statuses[2].details["judged"] is False
    assert statuses[2].details["reason"] == "RuntimeError: worker died"
    assert "ng_seconds" not in statuses[2].details
    assert not statuses[2].satisfied


def test_an_action_needing_blueprints_the_server_lacks_is_refused_at_setup(
    tmp_path: Path,
) -> None:
    """Checked once setup() has registered the actions: the run errors before
    the ego is spawned, the warm-up ticked or any action's trigger asked."""
    from autoware_carla_scenario import CarlaWorldPose, SpawnAction

    scenarios: list[Any] = []
    runners: list[ScenarioRunner] = []
    ego = _Ego()
    cone = SpawnAction(
        name="cone", position=CarlaWorldPose(0.0, 0.0, 0.0), label="the_cone"
    )
    ticks: list[int] = []

    def setup() -> None:
        scenarios[0].registered_actions.return_value = [cone]
        world: Any = runners[0]._world
        # No blueprint matches (a MagicMock's len() is 0).
        world.get_blueprint_library.return_value.filter.return_value = []
        ticks.append(world.tick.call_count)

    with pytest.raises(ValueError, match="the_cone: the server has none"):
        _stand_in_run(
            tmp_path,
            ego=ego,
            setup=setup,
            scenario_out=scenarios,
            runner_out=runners,
        )
    ego.spawn.assert_not_called()
    world: Any = runners[0]._world
    assert world.tick.call_count == ticks[0]


# -- A server that dies mid-run (#3459)


class _DyingCarla:
    """A CARLA server that dies when :meth:`kill` is called: from then on each
    call to it waits out the client's timeout (recorded in :attr:`waits`,
    nothing slept) and raises, as LibCarla's does."""

    def __init__(self) -> None:
        self.timeout = 60.0
        self.dead = False
        self.waits: list[float] = []

    def set_timeout(self, seconds: float) -> None:
        self.timeout = seconds

    def kill(self, *_: Any) -> None:
        self.dead = True

    def call(self, *_: Any, **__: Any) -> None:
        if self.dead:
            self.waits.append(self.timeout)
            raise RuntimeError(f"time-out of {self.timeout * 1000:.0f}ms")


def _dying_run(
    tmp_path: Path,
    *,
    alive: bool,
    kill_at: str = "on_scenario_start",
    reset_world: bool = False,
) -> tuple[_DyingCarla, Any, Any, list[ScenarioRunner], Any]:
    """Run a scenario whose server dies at the ego's *kill_at* (its
    ``on_scenario_start``: the next tick times out; or its ``destroy``, in the
    teardown), every
    teardown step a call to the server: the server, its manager (whose
    is_alive() says *alive*), the ego, the runner and the run's backend.  The
    run's error, if any, is caught."""
    carla = _DyingCarla()
    server = SimpleNamespace(is_alive=MagicMock(return_value=alive))
    ego: Any = _Ego()
    ego.on_scenario_end.side_effect = carla.call
    ego.destroy.side_effect = carla.call
    if kill_at == "destroy":

        def die() -> None:
            carla.kill()
            carla.call()

        ego.destroy.side_effect = die
    else:
        # The tick after it is the first call to time out.
        ego.on_scenario_start.side_effect = carla.kill

    def setup() -> None:
        scenarios[0].close_conditions.side_effect = carla.call
        cast(MagicMock, runners[0]._traffic_backend).close.side_effect = carla.call

    runners: list[ScenarioRunner] = []
    scenarios: list[Any] = []
    try:
        _stand_in_run(
            tmp_path,
            ego=ego,
            server=server,
            carla_out=[carla],
            setup=setup,
            runner_out=runners,
            scenario_out=scenarios,
            reset_world=reset_world,
        )
    except RuntimeError as error:
        assert "time-out of 60000ms" in str(error)
    return carla, server, ego, runners, scenarios[0]


def test_a_dead_server_costs_one_timeout_not_one_per_teardown_call(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """#3459: a tick that times out on a server that died is followed by one
    check that it is there; it is not, and the teardown's calls to it wait at
    most a ping's 2 s each rather than the client's 60 s, the recorder (the
    server's alone) is not stopped, and the queue gets to restart it."""
    with caplog.at_level(logging.WARNING, logger="autoware_carla_scenario"):
        carla, server, ego, runners, scenario = _dying_run(tmp_path, alive=False)
    server.is_alive.assert_called_once_with()
    # The tick, then each teardown step that talks to the server.
    assert carla.waits[0] == 60.0
    assert carla.waits[1:] == [2.0] * 4
    # Every step still ran, letting go of what it holds on this side.
    ego.on_scenario_end.assert_called_once()
    scenario.close_conditions.assert_called_once_with()
    ego.destroy.assert_called_once_with()
    cast(MagicMock, runners[0]._traffic_backend).close.assert_called_once_with()
    runners[0]._client.stop_recorder.assert_not_called()
    # The client's own timeout again, for what the runner asks next.
    assert carla.timeout == 60.0
    assert "The CARLA server does not answer" in caplog.text


def test_a_dead_server_is_not_reset_after_the_run(tmp_path: Path) -> None:
    """A run that resets the world itself does not on a server it found gone:
    the map load would wait out the client's timeout."""
    _carla, _server, _ego, runners, _scenario = _dying_run(
        tmp_path, alive=False, reset_world=True
    )
    cast(MagicMock, runners[0].reset_world).assert_not_called()


def test_a_server_that_answers_after_a_failed_tick_is_torn_down_as_ever(
    tmp_path: Path,
) -> None:
    """A tick that failed on a server that still answers changes nothing: the
    teardown keeps the client's timeout and stops the recorder."""
    carla, server, _ego, runners, _scenario = _dying_run(tmp_path, alive=True)
    # Asked after each call that failed: the run's, the ego's teardown and
    # its destroy (close_conditions and the backend log their own).
    assert server.is_alive.call_count == 3
    assert carla.waits == [60.0] * 6
    runners[0]._client.stop_recorder.assert_called_once_with()
    assert 2.0 not in [c.args[0] for c in runners[0]._client.set_timeout.call_args_list]


def test_a_server_that_dies_in_the_teardown_is_checked_once(tmp_path: Path) -> None:
    """A teardown call that fails on a server gone meanwhile has the rest of the
    teardown wait at most 2 s a call, and skip the recorder."""
    carla, server, _ego, runners, _scenario = _dying_run(
        tmp_path, alive=False, kill_at="destroy"
    )
    server.is_alive.assert_called_once_with()
    # The ego's destroy, then the backend's close.
    assert carla.waits == [60.0, 2.0]
    runners[0]._client.stop_recorder.assert_not_called()
    assert carla.timeout == 60.0


def test_a_run_that_passes_does_not_ask_whether_the_server_is_there(
    tmp_path: Path,
) -> None:
    server = SimpleNamespace(is_alive=MagicMock(return_value=False))
    runner, _world, _write, result = _stand_in_run(tmp_path, server=server)
    assert result is not None and result.passed
    server.is_alive.assert_not_called()
    runner._client.stop_recorder.assert_called_once_with()  # type: ignore[attr-defined]


def test_the_client_gets_its_timeout_back_when_the_cleanup_raises(
    tmp_path: Path,
) -> None:
    """A step of the cleanup that raises after the server was found gone (the
    run's second clear_signal_controllers()) still leaves the client at its
    own 60 s, not the dead server's 2 s, for the runner's later runs."""
    carla = _DyingCarla()
    server = SimpleNamespace(is_alive=MagicMock(return_value=False))
    ego: Any = _Ego()
    ego.on_scenario_start.side_effect = carla.kill
    runners: list[ScenarioRunner] = []
    with (
        patch(
            "autoware_carla_scenario.scenario_runner.clear_signal_controllers",
            side_effect=[None, ValueError("controllers broke")],
        ),
        pytest.raises(ValueError, match="controllers broke"),
    ):
        _stand_in_run(
            tmp_path,
            ego=ego,
            server=server,
            carla_out=[carla],
            runner_out=runners,
            reset_world=False,
        )
    server.is_alive.assert_called_once_with()
    timeouts = [c.args[0] for c in runners[0]._client.set_timeout.call_args_list]  # type: ignore[attr-defined]
    assert timeouts[-2:] == [2.0, 60.0]
    assert carla.timeout == 60.0
