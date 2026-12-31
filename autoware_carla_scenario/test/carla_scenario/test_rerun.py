"""Rerun recordings of the runs (``rerun.enabled``, #295): the extra being
absent, the background converter, strict mode, and the wiring through the
runner, the queue, the batch summary and the viewer."""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from autoware_carla_scenario.conditions import ScenarioResult
from autoware_carla_scenario.rerun import (
    INSTALL_HINT,
    MAX_JOBS,
    RerunConversion,
    RerunConverter,
    RerunStrictUnsupportedError,
    RerunUnavailableError,
    check_strict_coverage,
    convert_outputs,
    latest,
    main,
    recording_path,
    report,
    require_converter,
    written_records,
)

from .test_scenario_runner import _make_runner, _Stop
from .test_trajectory_recorder import _ActorSnapshot, _World


# How long a gated ``_FakeConverter.convert`` waits for its gate at most: a
# regression fails the test instead of hanging it.
_GATE_TIMEOUT_S = 10.0


class _FakeConverter:
    """Stands in for ``autoware_carla_scenario_rerun``: records what it was
    asked, in the order it ran, and fails the logs it is told to."""

    def __init__(
        self,
        *,
        fail: tuple[str, ...] = (),
        gate: threading.Event | None = None,
    ) -> None:
        self.fail = fail
        # ``convert`` waits for the gate (bounded) before it runs; by default
        # it is open, so a conversion runs at once.
        if gate is None:
            gate = threading.Event()
            gate.set()
        self.gate = gate
        self.calls: list[tuple[str, str, bool]] = []
        self.threads: list[str] = []

    def convert(self, jsonl: str, out_rrd: str, *, strict: bool = False) -> dict:
        self.gate.wait(timeout=_GATE_TIMEOUT_S)
        self.calls.append((jsonl, out_rrd, strict))
        self.threads.append(threading.current_thread().name)
        if Path(jsonl).name in self.fail:
            raise ValueError(f"cannot read {Path(jsonl).name}")
        Path(out_rrd).write_bytes(b"RRD")
        return {"ok": True, "output": out_rrd, "ticks": 1}


@pytest.fixture
def no_converter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The extra not installed: importing the converter fails."""
    monkeypatch.setitem(sys.modules, "autoware_carla_scenario_rerun", None)


def _log(directory: Path, stem: str) -> Path:
    """A real trajectory log of one tick and a verdict, as a run writes it."""
    from autoware_carla_scenario.trajectory_recorder import TrajectoryRecorder

    world = _World()
    recorder = TrajectoryRecorder(directory / f"{stem}.trajectory.jsonl")
    recorder.start(world)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.record_result(ScenarioResult(True, "ok", 0.05))
    recorder.close()
    return recorder.path


# ---------------------------------------------------------------------------
# The extra being absent
# ---------------------------------------------------------------------------


def test_without_the_extra_the_converter_is_refused_saying_how_to_install_it(
    no_converter: None,
) -> None:
    with pytest.raises(RerunUnavailableError) as raised:
        require_converter()
    assert INSTALL_HINT in str(raised.value)
    assert "autoware-carla-scenario[rerun]" in str(raised.value)
    with pytest.raises(RerunUnavailableError):
        RerunConverter()


def test_a_run_asking_for_recordings_without_the_extra_is_refused_before_it_starts(
    no_converter: None,
) -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    assert run.build_rerun_converter(_shipped([])) is None
    with pytest.raises(RerunUnavailableError):
        run.build_rerun_converter(_shipped(["rerun.enabled=true"]))
    # Before anything is built: the scenario is never composed.
    with (
        patch.object(run, "build_scenario") as build,
        pytest.raises(RerunUnavailableError),
    ):
        run.run_scenario(_shipped(["rerun.enabled=true"]))
    build.assert_not_called()


def test_convert_outputs_without_the_extra_is_refused(
    no_converter: None, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(RerunUnavailableError):
        convert_outputs(tmp_path)
    assert main([str(tmp_path)]) == 2
    assert INSTALL_HINT in capsys.readouterr().err


def test_the_sweeper_refuses_a_sweep_asking_for_recordings_without_the_extra(
    no_converter: None, capsys: pytest.CaptureFixture[str]
) -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        LaneletConstraintSweeper,
    )

    sweeper = LaneletConstraintSweeper()
    sweeper.config = OmegaConf.create({"rerun": {"enabled": True}})
    sweeper.launcher = MagicMock()
    with (
        patch(
            "autoware_carla_scenario.sweeper.lanelet_constraint_sweeper.load_sweep_map"
        ) as resolve,
        pytest.raises(SystemExit) as exited,
    ):
        sweeper.sweep([])
    # Refused, as a single run is: exit status 2, saying how to install it.
    assert exited.value.code == 2
    assert INSTALL_HINT in capsys.readouterr().err
    resolve.assert_not_called()


def test_the_sweeper_refuses_a_negative_cooldown_max_retries(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Refused before any map is fetched or case forked, as a run refuses it
    (#1233)."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as mod

    sweeper = mod.LaneletConstraintSweeper()
    sweeper.config = OmegaConf.create(
        {"sweep": {}, "server": {"cooldown_max_retries": -1}}
    )
    sweeper.launcher = MagicMock()
    with (
        patch.object(mod, "load_sweep_map") as resolve,
        patch.object(mod, "expand_sweep", return_value=[("a=1",)]),
        pytest.raises(SystemExit) as exited,
    ):
        sweeper.sweep([])
    assert exited.value.code == 2
    assert "cooldown_max_retries must be >= 0" in capsys.readouterr().err
    resolve.assert_not_called()
    sweeper.launcher.launch.assert_not_called()


# ---------------------------------------------------------------------------
# The configuration
# ---------------------------------------------------------------------------


def test_the_shipped_config_makes_no_recording() -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    cfg = _shipped([])
    assert cfg.rerun.enabled is False and cfg.rerun.strict is False
    assert run.build_rerun_converter(cfg) is None


def test_any_case_of_a_batch_asking_for_recordings_or_strictness_sets_it() -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    plain = _shipped([])
    enabled = _shipped(["rerun.enabled=true"])
    strict = _shipped(["rerun.strict=true"])
    with patch.object(run, "RerunConverter") as converter:
        assert run.build_rerun_converter(plain, strict) is None
        run.build_rerun_converter(plain, enabled)
        converter.assert_called_once_with(strict=False)
        converter.reset_mock()
        run.build_rerun_converter(enabled, strict)
        converter.assert_called_once_with(strict=True)


# ---------------------------------------------------------------------------
# The background converter: ordering, failures, waiting at the end
# ---------------------------------------------------------------------------


def test_the_recording_is_written_beside_the_log() -> None:
    assert recording_path(Path("/o/CutInScenario-3.trajectory.jsonl")) == Path(
        "/o/CutInScenario-3.rrd"
    )
    assert recording_path("/o/odd.jsonl") == Path("/o/odd.rrd")


def test_submit_returns_at_once_and_wait_waits_for_every_log(tmp_path: Path) -> None:
    # The conversions wait for the gate, so submit() returning before any of
    # them ran shows it does not wait for one -- no wall clock (#1841).
    gate = threading.Event()
    fake = _FakeConverter(gate=gate)
    logs = [tmp_path / f"S-{k}.trajectory.jsonl" for k in range(3)]
    with RerunConverter(converter=fake) as converter:
        try:
            recordings = [converter.submit(log, log.name) for log in logs]
            assert fake.calls == []
            assert not any(recording.exists() for recording in recordings)
        finally:
            gate.set()
        conversions = converter.wait()
    assert recordings == [recording_path(log) for log in logs]
    assert all(recording.is_file() for recording in recordings)
    assert [c.recording for c in conversions] == recordings
    assert all(c.ok for c in conversions)
    assert conversions[0].stats == {
        "ok": True,
        "output": str(recordings[0]),
        "ticks": 1,
    }


def test_where_no_thread_starts_each_log_converts_as_it_is_submitted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Pyodide (#3570) cannot start a thread: the conversions run in the
    # caller's, as each log is submitted, and wait() reports them as before.
    monkeypatch.setattr(sys, "platform", "emscripten")
    fake = _FakeConverter(fail=("S-1.trajectory.jsonl",))
    logs = [tmp_path / f"S-{k}.trajectory.jsonl" for k in range(2)]
    with RerunConverter(converter=fake) as converter:
        converter.submit(logs[0], "S-0")
        assert [Path(c[0]).name for c in fake.calls] == ["S-0.trajectory.jsonl"]
        converter.submit(logs[1], "S-1")
        conversions = converter.wait()
    assert fake.threads == [threading.current_thread().name] * 2
    assert [c.ok for c in conversions] == [True, False]
    assert conversions[1].error == "ValueError: cannot read S-1.trajectory.jsonl"


def test_conversions_run_off_the_calling_thread_in_the_order_the_runs_ended(
    tmp_path: Path,
) -> None:
    fake = _FakeConverter()
    logs = [tmp_path / f"S-{k}.trajectory.jsonl" for k in range(5)]
    with RerunConverter(converter=fake) as converter:
        for log in logs:
            converter.submit(log, log.name)
        conversions = converter.wait()
    assert [call[0] for call in fake.calls] == [str(log) for log in logs]
    assert [c.trajectory for c in conversions] == logs
    assert threading.current_thread().name not in fake.threads
    assert all(name.startswith("rerun-convert") for name in fake.threads)


def test_a_failure_is_reported_with_its_run_and_does_not_stop_the_others(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _FakeConverter(fail=("B.trajectory.jsonl",))
    with (
        caplog.at_level(logging.ERROR, logger="autoware_carla_scenario.rerun"),
        RerunConverter(converter=fake) as converter,
    ):
        for stem in ("A", "B", "C"):
            converter.submit(tmp_path / f"{stem}.trajectory.jsonl", stem)
        conversions = converter.wait()
    assert [c.ok for c in conversions] == [True, False, True]
    assert conversions[1] == RerunConversion(
        "B",
        tmp_path / "B.trajectory.jsonl",
        tmp_path / "B.rrd",
        error="ValueError: cannot read B.trajectory.jsonl",
    )
    [record] = caplog.records
    assert "[B]" in record.getMessage()
    assert "cannot read B.trajectory.jsonl" in record.getMessage()


def test_wait_returns_every_conversion_so_far_and_close_ends_the_thread(
    tmp_path: Path,
) -> None:
    converter = RerunConverter(converter=_FakeConverter())
    converter.submit(tmp_path / "A.trajectory.jsonl", "A")
    assert [c.label for c in converter.wait()] == ["A"]
    converter.submit(tmp_path / "B.trajectory.jsonl", "B")
    assert [c.label for c in converter.close()] == ["A", "B"]
    with pytest.raises(RuntimeError, match="closed"):
        converter.submit(tmp_path / "C.trajectory.jsonl", "C")
    # Closing again is harmless.
    assert [c.label for c in converter.close()] == ["A", "B"]


def test_the_report_counts_the_recordings_and_names_each_failure(
    tmp_path: Path,
) -> None:
    conversions = [
        RerunConversion("A", tmp_path / "A.trajectory.jsonl", tmp_path / "A.rrd"),
        RerunConversion(
            "B", tmp_path / "B.trajectory.jsonl", tmp_path / "B.rrd", error="E: x"
        ),
    ]
    text = report(conversions)
    assert text.splitlines()[0].startswith("Rerun recordings: 1/2 written")
    assert "rerun <file.rrd>" in text
    assert "[FAILED] B: E: x" in text


class _FailsOnce(_FakeConverter):
    """Fails the first conversion of each log, as a run that is retried."""

    def __init__(self) -> None:
        super().__init__()
        self.seen: set[str] = set()

    def convert(self, jsonl: str, out_rrd: str, *, strict: bool = False) -> dict:
        if jsonl not in self.seen:
            self.seen.add(jsonl)
            raise ValueError(f"cannot read {Path(jsonl).name}")
        return super().convert(jsonl, out_rrd, strict=strict)


def test_a_retried_recording_is_reported_by_its_last_conversion(
    tmp_path: Path,
) -> None:
    # The queue waits for the conversions, removes the failed attempt's
    # outputs and runs it again, which submits the same log a second time
    # (#1510).
    log = tmp_path / "A.trajectory.jsonl"
    with RerunConverter(converter=_FailsOnce()) as converter:
        converter.submit(log, "A")
        assert [c.ok for c in converter.wait()] == [False]
        converter.submit(log, "A")
        converter.submit(tmp_path / "B.trajectory.jsonl", "B")
        conversions = converter.wait()
    assert [c.ok for c in conversions] == [False, True, False]
    assert [(c.label, c.ok) for c in latest(conversions)] == [
        ("A", True),
        ("B", False),
    ]
    text = report(conversions)
    assert text.splitlines()[0].startswith("Rerun recordings: 1/2 written")
    assert "[FAILED] A" not in text
    assert "[FAILED] B: ValueError: cannot read B.trajectory.jsonl" in text


def test_a_removed_recording_is_forgotten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The queue removes a failed attempt's recording before its retry; a
    # retry that fails before it writes a log submits none, so the removed
    # recording must not still count as written (#2485).
    log = tmp_path / "A.trajectory.jsonl"
    with RerunConverter(converter=_FakeConverter()) as converter:
        converter.submit(log, "A")
        converter.submit(tmp_path / "B.trajectory.jsonl", "B")
        assert [c.ok for c in converter.wait()] == [True, True]
        recording_path(log).unlink()
        # Named as the queue names it, from another working directory.
        monkeypatch.chdir(tmp_path)
        converter.forget(Path("A.rrd"))
        conversions = converter.wait()
    assert [c.label for c in conversions] == ["B"]
    assert report(conversions).startswith("Rerun recordings: 1/1 written")


# ---------------------------------------------------------------------------
# Strict mode
# ---------------------------------------------------------------------------


def test_strict_is_passed_on_to_every_conversion(tmp_path: Path) -> None:
    fake = _FakeConverter()
    with RerunConverter(strict=True, converter=fake) as converter:
        assert converter.strict
        converter.submit(tmp_path / "A.trajectory.jsonl", "A")
    assert fake.calls[0][2] is True


def test_a_strict_conversion_fails_on_a_field_it_does_not_know(
    tmp_path: Path,
) -> None:
    pytest.importorskip("autoware_carla_scenario_rerun")
    log = _log(tmp_path, "S")
    lines = log.read_text().splitlines()
    world = json.loads(lines[0])
    world["from_the_future"] = 1
    log.write_text("\n".join([json.dumps(world), *lines[1:]]) + "\n")

    with RerunConverter() as lenient:
        lenient.submit(log, "S")
    [ok] = lenient.close()
    assert ok.ok and ok.stats is not None
    # Besides it, only the fields added within version 2 that a converter
    # older than the log may not know yet (a tick's ``angular_velocity`` and
    # ``acceleration``, the result's ``verdict``).
    unknown = dict(ok.stats["unknown_fields"])
    assert unknown.pop("world.from_the_future") == 1
    assert set(unknown) <= {
        "tick.angular_velocity",
        "tick.acceleration",
        "result.verdict",
    }

    # The installed converter may not know every record type the framework
    # writes, which a strict RerunConverter refuses up front (#2298): it
    # converts here as one that knows them would.
    import autoware_carla_scenario_rerun as real

    covering = _Covering(real)
    with RerunConverter(strict=True, converter=covering) as strict:
        strict.submit(log, "S")
    [failed] = strict.close()
    assert not failed.ok
    assert failed.error is not None
    assert failed.error.startswith("UnknownFieldError:")


class _Covering:
    """A converter knowing every record type the framework writes, which
    converts with *module* (the real converter, in a test)."""

    def __init__(self, module: Any = None) -> None:
        self.RECORD_TYPES = sorted(written_records())
        self._module = module

    def convert(self, jsonl: str, out_rrd: str, **kwargs: Any) -> Any:
        return self._module.convert(jsonl, out_rrd, **kwargs)


def test_written_records_are_the_schema_s_record_types() -> None:
    from autoware_carla_scenario.trajectory_recorder import SCHEMA_PATH

    schema = json.loads(SCHEMA_PATH.read_text())
    records = written_records()
    assert sorted(records) == sorted(schema["discriminator"]["mapping"])
    assert {"run", "collision", "world", "result"} <= set(records)
    assert "start_frame" in records["collision"]
    assert {"seed", "scenario_hash", "type"} <= records["run"]


def test_a_strict_converter_missing_a_record_type_is_refused_up_front() -> None:
    fake = _FakeConverter()
    fake.RECORD_TYPES = [t for t in written_records() if t != "run"]  # type: ignore[attr-defined]
    with pytest.raises(RerunStrictUnsupportedError) as raised:
        RerunConverter(strict=True, converter=fake)
    message = str(raised.value)
    assert message.startswith(
        "rerun.strict is set, but the converter does not know run,"
    )
    assert "rerun.strict=false" in message and "upgrade" in message
    # A config value the run refuses, and refused as a missing converter is:
    # one line, exit code 2.
    assert isinstance(raised.value, ValueError)
    assert isinstance(raised.value, RerunUnavailableError)
    # Not strict: nothing to refuse, the unknown record is skipped.
    RerunConverter(converter=fake).close()


def test_a_strict_converter_knowing_every_record_type_is_accepted(
    tmp_path: Path,
) -> None:
    fake = _FakeConverter()
    fake.RECORD_TYPES = [*written_records(), "from_the_future"]  # type: ignore[attr-defined]
    with RerunConverter(strict=True, converter=fake) as converter:
        converter.submit(tmp_path / "A.trajectory.jsonl", "A")
    assert fake.calls[0][2] is True


def test_a_strict_converter_s_version_is_named_in_the_refusal() -> None:
    fake = _FakeConverter()
    fake.RECORD_TYPES = [t for t in written_records() if t != "run"]  # type: ignore[attr-defined]
    fake.__version__ = "9.9.9"  # type: ignore[attr-defined]
    with pytest.raises(
        RerunStrictUnsupportedError,
        match=r"^rerun\.strict is set, but autoware-carla-scenario-rerun 9\.9\.9 does not know run, ",
    ):
        check_strict_coverage(fake)
    # A converter without RECORD_TYPES is not checked.
    check_strict_coverage(_FakeConverter())


def test_a_run_asking_for_strict_recordings_the_converter_cannot_make_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    fake = _FakeConverter()
    fake.RECORD_TYPES = ["world", "tick", "result"]  # type: ignore[attr-defined]
    cfg = _shipped(["rerun.enabled=true", "rerun.strict=true"])
    with patch("autoware_carla_scenario.rerun.require_converter", return_value=fake):
        with pytest.raises(RerunStrictUnsupportedError, match=r"rerun\.strict"):
            run.build_rerun_converter(cfg)
        # Without strict the same converter is used, skipping what it does
        # not know with a warning.
        converter = run.build_rerun_converter(_shipped(["rerun.enabled=true"]))
        assert converter is not None
        converter.close()


def test_a_real_strict_conversion_of_a_recorder_written_log_converts_or_is_refused(
    tmp_path: Path,
) -> None:
    """A log as a run writes it -- its ``run`` record, a collision with its
    ``start_frame`` -- converts strictly, or the converter is refused up
    front; never a strict converter that fails every log (#2298)."""
    pytest.importorskip("autoware_carla_scenario_rerun")
    from types import SimpleNamespace

    from autoware_carla_scenario.trajectory_recorder import TrajectoryRecorder

    world = _World()
    recorder = TrajectoryRecorder(tmp_path / "S.trajectory.jsonl")
    recorder.start(world)
    recorder.record_run(7, "ab" * 32)
    world.snapshot = [_ActorSnapshot(1, 0.0, 0.0)]
    recorder.record(world, 0.0)
    recorder.record_collision(
        SimpleNamespace(
            frame=100,
            t=0.0,
            actors=["npc1", "npc2"],
            ids=[3, 4],
            impulse=1.0,
            ego=False,
            phase="end",
            duration=0.5,
            start_frame=90,
        )
    )
    recorder.record_result(ScenarioResult(True, "ok", 0.05))
    recorder.close()
    text = recorder.path.read_text()
    assert '"type":"run"' in text and '"start_frame":90' in text
    try:
        strict = RerunConverter(strict=True)
    except RerunStrictUnsupportedError as exc:
        assert "rerun.strict" in str(exc)
        return
    with strict:
        strict.submit(recorder.path, "S")
    [conversion] = strict.close()
    assert conversion.ok, conversion.error


# ---------------------------------------------------------------------------
# With the real converter
# ---------------------------------------------------------------------------


def test_a_real_log_converts_into_a_recording(tmp_path: Path) -> None:
    pytest.importorskip("autoware_carla_scenario_rerun")
    log = _log(tmp_path, "CutInScenario")
    with RerunConverter() as converter:
        recording = converter.submit(log, "CutInScenario")
    [conversion] = converter.close()
    assert conversion.ok, conversion.error
    assert recording == tmp_path / "CutInScenario.rrd"
    assert recording.stat().st_size > 0
    assert conversion.stats is not None and conversion.stats["has_result"]


def test_convert_outputs_converts_a_finished_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("autoware_carla_scenario_rerun")
    for stem in ("A", "A-1"):
        _log(tmp_path / "2026-10-18" / "15-58-45", stem)
    broken = tmp_path / "2026-10-18" / "15-58-45" / "B.trajectory.jsonl"
    broken.write_text("not json\n")

    conversions = convert_outputs(tmp_path)
    by_label = {c.label: c for c in conversions}
    assert sorted(by_label) == ["A", "A-1", "B"]
    assert by_label["A"].ok and by_label["A"].recording.is_file()
    assert not by_label["B"].ok
    assert by_label["B"].recording == broken.with_name("B.rrd")

    # A single log, and the command line.
    single = _log(tmp_path / "single", "C")
    [one] = convert_outputs(single)
    assert one.ok and (tmp_path / "single" / "C.rrd").is_file()
    assert main([str(tmp_path / "single")]) == 0
    assert main([str(tmp_path)]) == 1
    assert "[FAILED] B:" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Converting again keeps the run's sensors (#913)
# ---------------------------------------------------------------------------


def _real_sdk() -> None:
    pytest.importorskip("autoware_carla_scenario_rerun")
    pytest.importorskip("rerun")
    pytest.importorskip("rerun_cli")


def _record_sensors(log: Path, label: str) -> Path:
    """Write ``{label}.sensors.rrd`` beside *log* as a run with
    ``rerun.lidar`` and ``rerun.cameras`` does: a sweep and a camera frame."""
    import numpy as np

    from autoware_carla_scenario.rerun_lidar import CameraMount, SensorRecorder

    recorder = SensorRecorder(
        log.with_name(f"{label}.sensors.rrd"), label, 0, cameras=True
    )
    recorder.log_sweep("top", 1, np.ones((8, 3), np.float32), np.eye(3), np.zeros(3))
    recorder.log_camera_frame("front", 1, b"\xff\xd8\xff\xd9", CameraMount(4, 4, 90.0))
    return recorder.close()


def _entities(recording: Path) -> list[str]:
    """The entity of each chunk of *recording*, as ``rerun rrd print`` lists them."""
    import importlib.util
    import re
    import subprocess

    spec = importlib.util.find_spec("rerun_cli")
    assert spec is not None and spec.origin is not None
    printed = subprocess.run(
        [str(Path(spec.origin).parent / "rerun"), "rrd", "print", str(recording)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return sorted(re.findall(r"^Chunk\(.*? - (/\S*) - data columns", printed, re.M))


_SENSOR_CHUNKS = [
    "/world/ego/pose/cameras/front",
    "/world/ego/pose/cameras/front",
    "/world/lidar/top",
]


def _sensor_chunks(recording: Path) -> list[str]:
    return [
        e
        for e in _entities(recording)
        if e.startswith(("/world/lidar/", "/world/ego/pose/cameras/"))
    ]


def _in_run(directory: Path, stem: str) -> Path:
    """A run made with ``rerun.lidar`` and ``rerun.cameras``: its log, and its
    recording with the sensors merged in."""
    log = _log(directory, stem)
    _record_sensors(log, stem)
    with RerunConverter(lidar_max_points=0, cameras=True) as converter:
        converter.submit(log, stem)
    [conversion] = converter.close()
    assert conversion.ok, conversion.error
    assert not log.with_name(f"{stem}.sensors.rrd").exists()
    assert _sensor_chunks(recording_path(log)) == _SENSOR_CHUNKS
    return log


def test_the_converter_draws_a_runs_metrics_itself(tmp_path: Path) -> None:
    # The pinned converter draws `metric` records, so nothing is merged in
    # afterwards: as a run ends, and converting the log again.
    _real_sdk()
    log = _log(tmp_path, "s")
    with log.open("a") as lines:
        lines.write(
            json.dumps(
                {"type": "metric", "frame": 0, "t": 0.0, "values": {"crime_ttc_s": 3.0}}
            )
            + "\n"
        )
    with RerunConverter() as converter:
        recording = converter.submit(log, "s")
    assert "/metrics/crime_ttc_s" in _entities(recording)
    recording.unlink()
    [conversion] = convert_outputs(log)
    assert conversion.ok, conversion.error
    assert "/metrics/crime_ttc_s" in _entities(recording)
    assert not (tmp_path / "s.metrics.rrd").exists()


def test_converting_a_run_again_keeps_its_sensors(tmp_path: Path) -> None:
    _real_sdk()
    log = _in_run(tmp_path / "session", "S")
    recording = recording_path(log)
    trajectory_only = tmp_path / "plain.rrd"
    require_converter().convert(str(log), str(trajectory_only))
    expected = sorted(_entities(trajectory_only) + _SENSOR_CHUNKS)

    [conversion] = convert_outputs(tmp_path / "session")
    assert conversion.ok, conversion.error
    assert _sensor_chunks(recording) == _SENSOR_CHUNKS
    # Carried over once, beside a recording made anew.
    assert _entities(recording) == expected
    # Again, a single log, and from the command line: nothing piles up.
    [conversion] = convert_outputs(log)
    assert conversion.ok, conversion.error
    assert main([str(tmp_path / "session")]) == 0
    assert _entities(recording) == expected
    assert sorted(p.name for p in log.parent.iterdir()) == [
        "S.rrd",
        "S.trajectory.jsonl",
    ]


def test_a_sensor_recording_left_beside_a_log_is_merged_and_removed(
    tmp_path: Path,
) -> None:
    """A run whose merge failed keeps ``{stem}.sensors.rrd``; converting it
    again merges it, in a directory and a single log alike."""
    _real_sdk()
    for directory, convert in (
        (tmp_path / "dir", lambda log: convert_outputs(log.parent)),
        (tmp_path / "one", lambda log: convert_outputs(log)),
    ):
        log = _log(directory, "S")
        sensors = _record_sensors(log, "S")
        # The recording the run made before its merge failed.
        require_converter().convert(str(log), str(recording_path(log)))
        [conversion] = convert(log)
        assert conversion.ok, conversion.error
        assert not sensors.exists()
        assert _sensor_chunks(recording_path(log)) == _SENSOR_CHUNKS


def test_converting_a_run_without_sensors_again_is_unchanged(tmp_path: Path) -> None:
    _real_sdk()
    log = _log(tmp_path / "session", "S")
    plain = tmp_path / "plain.rrd"
    require_converter().convert(str(log), str(plain))
    for _ in range(2):
        [conversion] = convert_outputs(tmp_path / "session")
        assert conversion.ok, conversion.error
        assert _entities(recording_path(log)) == _entities(plain)
    assert sorted(p.name for p in log.parent.iterdir()) == [
        "S.rrd",
        "S.trajectory.jsonl",
    ]


def test_a_recording_the_sdk_cannot_read_is_kept_only_if_it_seems_to_hold_sensors(
    tmp_path: Path,
) -> None:
    """With the CLI, a recording it cannot read falls back to the byte scan:
    a broken recording of the trajectory alone is replaced (what converting
    again is for); one naming a sensor entity is kept."""
    _real_sdk()
    for stem, old in (("A", b"broken /world/lidar/top"), ("B", b"broken")):
        log = _log(tmp_path, stem)
        recording_path(log).write_bytes(old)
    a, b = convert_outputs(tmp_path)
    assert a.skipped and (tmp_path / "A.rrd").read_bytes() == b"broken /world/lidar/top"
    assert b.ok and _entities(tmp_path / "B.rrd")
    assert not list(tmp_path.glob(".*"))


def test_sensors_are_kept_when_the_cli_output_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rerun rrd print`` in a form :func:`extract_sensors` does not read
    (another SDK) is a failure to keep the sensors, not a recording without
    them: the recording is left as it was."""
    import re

    from autoware_carla_scenario import rerun_lidar

    _real_sdk()
    log = _in_run(tmp_path, "S")
    before = recording_path(log).read_bytes()
    monkeypatch.setattr(rerun_lidar, "_CHUNK_LINE", re.compile(r"^Chunk<(.*)>$"))
    with pytest.raises(RuntimeError, match="cannot read the entities"):
        rerun_lidar.extract_sensors(recording_path(log), tmp_path / "x.sensors.rrd")
    [conversion] = convert_outputs(log)
    assert conversion.skipped
    assert recording_path(log).read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "S.rrd",
        "S.trajectory.jsonl",
    ]


class _FakeModule(_FakeConverter):
    """The converter package, ``convert_dir`` included."""

    class ConversionError(RuntimeError):
        """The converter's: what ``convert_dir`` raises for a directory it
        cannot read."""

    def __init__(self, *, unreadable: tuple[str, ...] = (), **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.unreadable = unreadable
        #: The ``jobs`` of each call: the threads the converter would start.
        self.jobs: list[Any] = []

    def convert_dir(
        self, output_dir: str, *, jobs: Any = None, strict: bool = False, out_dir: str
    ) -> list[dict]:
        self.jobs.append(jobs)
        if Path(output_dir).name in self.unreadable:
            raise self.ConversionError(f"{output_dir}: Permission denied (os error 13)")
        entries = []
        for log in sorted(Path(output_dir).rglob("*.trajectory.jsonl")):
            out = Path(out_dir) / log.relative_to(output_dir)
            out = out.with_name(log.name[: -len(".trajectory.jsonl")] + ".rrd")
            out.parent.mkdir(parents=True, exist_ok=True)
            entries.append({**self.convert(str(log), str(out)), "input": str(log)})
        return entries


@pytest.fixture
def no_sdk_cli(monkeypatch: pytest.MonkeyPatch) -> _FakeModule:
    """A converter, but not the Rerun SDK's CLI: sensors cannot be carried over."""
    import importlib.util

    real = importlib.util.find_spec

    def find_spec(name: str, *args: Any) -> Any:
        return None if name == "rerun_cli" else real(name, *args)

    monkeypatch.setattr(importlib.util, "find_spec", find_spec)
    fake = _FakeModule()
    monkeypatch.setitem(sys.modules, "autoware_carla_scenario_rerun", fake)
    return fake


def test_a_recording_whose_sensors_cannot_be_kept_is_left_as_it_was(
    tmp_path: Path, no_sdk_cli: _FakeModule, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.rerun_lidar import carries_sensors

    for stem in ("A", "B"):
        (tmp_path / f"{stem}.trajectory.jsonl").write_text("{}\n")
    old = b"RRD ... /world/lidar/top ..."
    (tmp_path / "A.rrd").write_bytes(old)
    (tmp_path / "B.rrd").write_bytes(b"RRD ... /world/actors ...")
    assert carries_sensors(tmp_path / "A.rrd")
    assert not carries_sensors(tmp_path / "B.rrd")

    a, b = convert_outputs(tmp_path)
    assert a.skipped and not a.ok and a.error is not None
    assert "A.rrd holds sensor data" in a.error and "--overwrite" in a.error
    assert (tmp_path / "A.rrd").read_bytes() == old
    # A recording without sensors is replaced, as before.
    assert b.ok and (tmp_path / "B.rrd").read_bytes() == b"RRD"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "A.rrd",
        "A.trajectory.jsonl",
        "B.rrd",
        "B.trajectory.jsonl",
    ]

    # The command line reports it, and fails.
    assert main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "Rerun recordings: 1/2 written" in out and "[SKIPPED] A:" in out
    [one] = convert_outputs(tmp_path / "A.trajectory.jsonl")
    assert one.skipped and (tmp_path / "A.rrd").read_bytes() == old

    # --overwrite replaces it.
    assert main([str(tmp_path / "A.trajectory.jsonl"), "--overwrite"]) == 0
    assert (tmp_path / "A.rrd").read_bytes() == b"RRD"


def test_a_failed_conversion_keeps_the_recording_it_would_replace(
    tmp_path: Path, no_sdk_cli: _FakeModule
) -> None:
    no_sdk_cli.fail = ("A.trajectory.jsonl",)
    log = tmp_path / "A.trajectory.jsonl"
    log.write_text("{}\n")
    (tmp_path / "A.rrd").write_bytes(b"OLD")
    [failed] = convert_outputs(log)
    assert not failed.ok and not failed.skipped
    assert failed.error == "ValueError: cannot read A.trajectory.jsonl"
    assert (tmp_path / "A.rrd").read_bytes() == b"OLD"


# ---------------------------------------------------------------------------
# A PATH that cannot be converted (#1176)
# ---------------------------------------------------------------------------


def test_convert_outputs_refuses_a_path_that_does_not_exist(
    tmp_path: Path, no_sdk_cli: _FakeModule
) -> None:
    missing = tmp_path / "no-such-run"
    with pytest.raises(FileNotFoundError, match="no-such-run"):
        convert_outputs(missing)
    assert not missing.exists()


def test_the_command_line_reports_a_path_that_does_not_exist(
    tmp_path: Path, no_sdk_cli: _FakeModule, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "no-such-run"
    assert main([str(missing)]) == 1
    out = capsys.readouterr().out
    assert "Rerun recordings: 0/1 written" in out
    assert f"[FAILED] {missing}: FileNotFoundError:" in out


@pytest.mark.parametrize("jobs", ["-1", "0"])
def test_the_command_line_refuses_jobs_below_one(
    tmp_path: Path,
    no_sdk_cli: _FakeModule,
    capsys: pytest.CaptureFixture[str],
    jobs: str,
) -> None:
    """#1418: ``--jobs -1`` reached the converter, whose OverflowError ended
    the run with a traceback before any PATH was converted."""
    good = tmp_path / "good"
    good.mkdir()
    (good / "A.trajectory.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit) as exited:
        main(["--jobs", jobs, str(good)])
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert f"argument --jobs: must be at least 1, got {jobs}" in err
    assert "Traceback" not in err
    assert not (good / "A.rrd").exists()


@pytest.mark.parametrize("jobs", [str(MAX_JOBS + 1), "100000", "99999999999999999999"])
def test_the_command_line_refuses_jobs_above_the_cap(
    tmp_path: Path,
    no_sdk_cli: _FakeModule,
    capsys: pytest.CaptureFixture[str],
    jobs: str,
) -> None:
    """#3735: ``--jobs 100000`` started that many threads (on a directory
    without a log too), and ``--jobs 99999999999999999999`` ended the run
    with the converter's OverflowError."""
    good = tmp_path / "good"
    good.mkdir()
    (good / "A.trajectory.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit) as exited:
        main(["--jobs", jobs, str(good)])
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert f"argument --jobs: must be at most {MAX_JOBS}, got {jobs}" in err
    assert "Traceback" not in err
    assert no_sdk_cli.jobs == []
    assert not (good / "A.rrd").exists()


def test_the_command_line_takes_jobs_up_to_the_cap(
    tmp_path: Path, no_sdk_cli: _FakeModule
) -> None:
    (tmp_path / "A.trajectory.jsonl").write_text("{}\n")
    assert main(["--jobs", str(MAX_JOBS), str(tmp_path)]) == 0
    # One log: one thread, however many were asked for.
    assert no_sdk_cli.jobs == [1]
    assert (tmp_path / "A.rrd").read_bytes() == b"RRD"


@pytest.mark.parametrize(
    ("logs", "jobs", "workers"),
    [
        (0, 100_000, 1),
        (0, 99999999999999999999, 1),
        (3, 100_000, 3),
        (3, 2, 2),
        (3, None, None),
    ],
)
def test_convert_outputs_starts_no_more_threads_than_there_are_logs(
    tmp_path: Path, no_sdk_cli: _FakeModule, logs: int, jobs: Any, workers: Any
) -> None:
    """#3735: the converter starts exactly *jobs* threads, so a large one is
    cut down to the logs there are (one at least), and one past the
    converter's integer type is no OverflowError."""
    for i in range(logs):
        sub = tmp_path / f"case-{i}"
        sub.mkdir()
        (sub / f"C{i}.trajectory.jsonl").write_text("{}\n")
    conversions = convert_outputs(tmp_path, jobs=jobs)
    assert no_sdk_cli.jobs == [workers]
    assert len(conversions) == logs and all(c.ok for c in conversions)


@pytest.mark.parametrize("jobs", [0, -1])
def test_convert_outputs_refuses_jobs_below_one(
    tmp_path: Path, no_sdk_cli: _FakeModule, jobs: int
) -> None:
    (tmp_path / "A.trajectory.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match=f"jobs must be at least 1, got {jobs}"):
        convert_outputs(tmp_path, jobs=jobs)
    assert no_sdk_cli.jobs == []
    assert not (tmp_path / "A.rrd").exists()


@pytest.mark.parametrize("radius", ["-1", "nan", "inf", "-inf", "1e400"])
def test_the_command_line_refuses_a_draw_radius_that_is_no_distance(
    tmp_path: Path,
    no_sdk_cli: _FakeModule,
    capsys: pytest.CaptureFixture[str],
    radius: str,
) -> None:
    """#1928: ``--draw-radius-m -1`` (or nan, inf) reached the converter,
    whose ValueError ended the run with a traceback."""
    good = tmp_path / "good"
    good.mkdir()
    (good / "A.trajectory.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit) as exited:
        main([f"--draw-radius-m={radius}", str(good)])
    assert exited.value.code == 2
    err = capsys.readouterr().err
    assert "argument --draw-radius-m: must be a finite distance (0 or more)" in err
    assert "Traceback" not in err
    assert not (good / "A.rrd").exists()


def test_a_bad_path_does_not_stop_the_others(
    tmp_path: Path, no_sdk_cli: _FakeModule, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "good"
    good.mkdir()
    (good / "A.trajectory.jsonl").write_text("{}\n")
    missing = tmp_path / "no-such-run"

    assert main([str(missing), str(good)]) == 1
    out = capsys.readouterr().out
    assert "Rerun recordings: 1/2 written" in out
    assert f"[FAILED] {missing}: FileNotFoundError:" in out
    assert (good / "A.rrd").read_bytes() == b"RRD"


@pytest.mark.parametrize("paths", [1, 2])
def test_paths_holding_no_trajectory_log_are_a_usage_error(
    tmp_path: Path,
    no_sdk_cli: _FakeModule,
    capsys: pytest.CaptureFixture[str],
    paths: int,
) -> None:
    """#3767: ``all([])`` is True, so a directory holding no log (a mistyped
    output directory) printed ``Rerun recordings: 0/0 written`` and exited 0.
    It is a usage error, worded and exiting as ``scenario-t4scene`` and
    ``scenario-wosac`` do, however many PATHs hold none."""
    dirs = []
    for i in range(paths):
        empty = tmp_path / f"empty-{i}"
        empty.mkdir()
        (empty / "notes.txt").write_text("no log here\n")
        dirs.append(str(empty))
    with pytest.raises(SystemExit) as exited:
        main(dirs)
    assert exited.value.code == 2
    captured = capsys.readouterr()
    assert "error: no trajectory log found" in captured.err
    assert "Traceback" not in captured.err
    assert "Rerun recordings" not in captured.out
    # Nothing is left behind: the scratch directories are removed.
    for directory in dirs:
        assert sorted(p.name for p in Path(directory).iterdir()) == ["notes.txt"]


def test_a_path_holding_no_log_beside_one_holding_some_is_no_error(
    tmp_path: Path, no_sdk_cli: _FakeModule, capsys: pytest.CaptureFixture[str]
) -> None:
    """#3767: as for ``scenario-t4scene`` and ``scenario-wosac``, only no log
    across all the PATHs is refused; a PATH holding none adds nothing."""
    good = tmp_path / "good"
    good.mkdir()
    (good / "A.trajectory.jsonl").write_text("{}\n")
    empty = tmp_path / "empty"
    empty.mkdir()

    assert main([str(empty), str(good)]) == 0
    captured = capsys.readouterr()
    assert "Rerun recordings: 1/1 written" in captured.out
    assert "no trajectory log found" not in captured.err
    assert (good / "A.rrd").read_bytes() == b"RRD"


def test_a_missing_path_and_an_empty_one_are_a_failure_not_a_usage_error(
    tmp_path: Path, no_sdk_cli: _FakeModule, capsys: pytest.CaptureFixture[str]
) -> None:
    """A PATH that does not exist stays a failed conversion (exit 1), so the
    PATHs did not hold no log alone: that is reported, not refused."""
    empty = tmp_path / "empty"
    empty.mkdir()
    missing = tmp_path / "no-such-run"

    assert main([str(empty), str(missing)]) == 1
    captured = capsys.readouterr()
    assert "Rerun recordings: 0/1 written" in captured.out
    assert f"[FAILED] {missing}: FileNotFoundError:" in captured.out
    assert "no trajectory log found" not in captured.err


def test_a_path_whose_scratch_directory_cannot_be_made_is_reported(
    tmp_path: Path,
    no_sdk_cli: _FakeModule,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tempfile

    good = tmp_path / "good"
    locked = tmp_path / "locked"
    for directory in (good, locked):
        directory.mkdir()
        (directory / "A.trajectory.jsonl").write_text("{}\n")
    real = tempfile.mkdtemp

    def mkdtemp(prefix: str, dir: Path) -> str:
        if Path(dir) == locked:
            raise PermissionError(13, "Permission denied", str(dir))
        return real(prefix=prefix, dir=dir)

    monkeypatch.setattr(tempfile, "mkdtemp", mkdtemp)
    assert main([str(locked), str(good)]) == 1
    out = capsys.readouterr().out
    assert "Rerun recordings: 1/2 written" in out
    assert f"[FAILED] {locked}: PermissionError:" in out
    assert (good / "A.rrd").read_bytes() == b"RRD"
    assert not (locked / "A.rrd").exists()


def test_a_path_that_cannot_be_read_is_reported(
    tmp_path: Path, no_sdk_cli: _FakeModule, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "good"
    unreadable = tmp_path / "unreadable"
    for directory in (good, unreadable):
        directory.mkdir()
        (directory / "A.trajectory.jsonl").write_text("{}\n")
    no_sdk_cli.unreadable = ("unreadable",)

    assert main([str(unreadable), str(good)]) == 1
    out = capsys.readouterr().out
    assert "Rerun recordings: 1/2 written" in out
    assert f"[FAILED] {unreadable}: ConversionError:" in out
    assert (good / "A.rrd").read_bytes() == b"RRD"
    # Its scratch directory is removed.
    assert sorted(p.name for p in unreadable.iterdir()) == ["A.trajectory.jsonl"]


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="root can read and write any directory",
)
def test_an_unreadable_path_is_reported_by_the_real_converter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("autoware_carla_scenario_rerun")
    unreadable = tmp_path / "unreadable"
    unreadable.mkdir()
    unreadable.chmod(0o300)
    try:
        assert main([str(unreadable)]) == 1
    finally:
        unreadable.chmod(0o755)
    assert f"[FAILED] {unreadable}: ConversionError:" in capsys.readouterr().out


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0,
    reason="root can write a read-only directory",
)
def test_a_read_only_path_is_reported_and_the_others_still_convert(
    tmp_path: Path, no_sdk_cli: _FakeModule, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "good"
    locked = tmp_path / "locked"
    for directory in (good, locked):
        directory.mkdir()
        (directory / "A.trajectory.jsonl").write_text("{}\n")
    locked.chmod(0o555)
    try:
        assert main([str(locked), str(good)]) == 1
    finally:
        locked.chmod(0o755)
    out = capsys.readouterr().out
    assert "Rerun recordings: 1/2 written" in out
    assert f"[FAILED] {locked}: PermissionError:" in out
    assert (good / "A.rrd").read_bytes() == b"RRD"


# ---------------------------------------------------------------------------
# The runner and the queue
# ---------------------------------------------------------------------------


class _FakeRecorder:
    """A trajectory log that starts, then ends the run (``_Stop``)."""

    def __init__(self, path: Path, *_: Any, **_kwargs: Any) -> None:
        self.path = path
        self.active = False
        self.closed = False

    def start(self, world: Any) -> None:
        self.active = True
        raise _Stop

    def close(self) -> None:
        self.closed = True


def test_the_runner_hands_each_closed_log_to_the_converter(tmp_path: Path) -> None:
    from .test_scenario_runner import TestRunScenarioRegistersTheDefaultTimeout

    runner = _make_runner(None)
    runner.output_dir = tmp_path
    runner._world = MagicMock()
    rerun = MagicMock()
    rerun.submit.side_effect = lambda path, label: recording_path(path)
    runner.rerun = rerun
    scenario = TestRunScenarioRegistersTheDefaultTimeout._scenario()
    type(scenario).__name__ = "CutInScenario"
    with (
        patch("autoware_carla_scenario.scenario_runner.prepare_measures"),
        patch("autoware_carla_scenario.scenario_runner._ScenarioClock"),
        patch(
            "autoware_carla_scenario.scenario_runner.TrajectoryRecorder",
            _FakeRecorder,
        ),
        pytest.raises(_Stop),
    ):
        runner.run_scenario(scenario, reset_world=False)
    # Even a run that raised: its log is what shows what happened.
    [call] = rerun.submit.call_args_list
    path, label = call.args
    assert path.parent == tmp_path and path.name.endswith(".trajectory.jsonl")
    assert label == path.name[: -len(".trajectory.jsonl")]


def test_a_runner_without_a_converter_makes_no_recording() -> None:
    assert _make_runner(None).rerun is None


def test_the_queue_hands_its_converter_to_the_runner() -> None:
    from autoware_carla_scenario import ScenarioQueue

    rerun = MagicMock()
    queue = ScenarioQueue(server=MagicMock(), rerun=rerun)
    with (
        patch("autoware_carla_scenario.scenario_queue.ScenarioRunner") as runner_cls,
        patch("autoware_carla_scenario.scenario_queue.MapManager"),
    ):
        queue.start()
    assert runner_cls.return_value.rerun is rerun


# ---------------------------------------------------------------------------
# The result, the batch summary and the viewer
# ---------------------------------------------------------------------------


def test_the_result_names_its_recording_only_when_there_is_one() -> None:
    plain = ScenarioResult(True, "ok", 1.0)
    assert "rerun_recording" not in plain.to_dict()
    recorded = ScenarioResult(True, "ok", 1.0, rerun_recording="/o/S.rrd")
    assert recorded.to_dict()["rerun_recording"] == "/o/S.rrd"
    assert json.loads(recorded.to_json())["rerun_recording"] == "/o/S.rrd"


def test_the_batch_summary_lists_each_recording_and_every_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples.run import _print_summary, rerun_errors

    results = [
        ScenarioResult(True, "ok", 1.0, rerun_recording=str(tmp_path / "A.rrd")),
        ScenarioResult(False, "bad", 2.0, rerun_recording=str(tmp_path / "B.rrd")),
        ScenarioResult(False, "Errored", 0.0),
    ]
    conversions = [
        RerunConversion("A", tmp_path / "A.trajectory.jsonl", tmp_path / "A.rrd"),
        RerunConversion(
            "B",
            tmp_path / "B.trajectory.jsonl",
            tmp_path / "B.rrd",
            error="MalformedLineError: line 3",
        ),
    ]
    passed = _print_summary(
        ["A", "B", "C"],
        results,
        output_dir=tmp_path,
        errored=[2],
        rerun_errors=rerun_errors(results, conversions),
    )
    # The verdicts alone decide.
    assert passed is False
    out = capsys.readouterr().out
    assert f"Rerun: {tmp_path / 'A.rrd'}" in out
    assert "Rerun recordings: 1/2 written" in out
    assert "[FAILED] B: MalformedLineError: line 3" in out

    entries = json.loads((tmp_path / "batch_results.json").read_text())
    assert entries[0]["rerun_recording"] == str(tmp_path / "A.rrd")
    assert "rerun_error" not in entries[0]
    assert entries[1]["rerun_error"] == "MalformedLineError: line 3"
    assert "rerun_recording" not in entries[2]


def test_a_batch_without_recordings_says_nothing_of_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from autoware_carla_scenario.examples.run import _print_summary

    _print_summary(["A"], [ScenarioResult(True, "ok", 1.0)], output_dir=tmp_path)
    assert "Rerun" not in capsys.readouterr().out


def test_a_single_run_waits_for_its_recording_and_reports_it(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    fake = _FakeConverter()
    seen: dict[str, Any] = {}

    def run_one(cfg: Any, rerun: Any, **_: Any) -> ScenarioResult:
        seen["rerun"] = rerun
        return ScenarioResult(True, "ok", 1.0)

    with (
        patch.object(
            run,
            "RerunConverter",
            side_effect=lambda strict: RerunConverter(strict=strict, converter=fake),
        ),
        patch.object(run, "_run_scenario", side_effect=run_one),
    ):
        result = run.run_scenario(_shipped(["rerun.enabled=true"]))
    assert result.passed
    assert isinstance(seen["rerun"], RerunConverter)
    with pytest.raises(RuntimeError, match="closed"):
        seen["rerun"].submit(Path("x.trajectory.jsonl"), "x")
    assert "Rerun recordings: 0/0 written" in capsys.readouterr().out


def test_a_failed_conversion_is_found_by_the_case_it_belongs_to(tmp_path: Path) -> None:
    from autoware_carla_scenario.examples.run import rerun_errors

    results = [
        ScenarioResult(True, "ok", 1.0, rerun_recording=str(tmp_path / "A.rrd")),
        ScenarioResult(True, "ok", 1.0),
        ScenarioResult(True, "ok", 1.0, rerun_recording=str(tmp_path / "C.rrd")),
    ]
    conversions = [
        RerunConversion("A", tmp_path / "A.trajectory.jsonl", tmp_path / "A.rrd"),
        # A retried attempt's log: no case's result names it.
        RerunConversion(
            "X", tmp_path / "X.trajectory.jsonl", tmp_path / "X.rrd", error="E: x"
        ),
        RerunConversion(
            "C", tmp_path / "C.trajectory.jsonl", tmp_path / "C.rrd", error="E: c"
        ),
    ]
    assert rerun_errors(results, conversions) == {2: "E: c"}


def test_a_slurm_batch_reports_the_recordings_its_tasks_made(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``scenario-slurm collect`` reads each case's recording and its failure
    from the record its task wrote, and reports them as a local batch does."""
    from autoware_carla_scenario.batch_report import print_summary
    from autoware_carla_scenario.slurm.collect import RecordedResult

    results = [
        RecordedResult(
            {
                "passed": True,
                "message": "ok",
                "elapsed_seconds": 1.0,
                "condition_statuses": [],
                "rerun_recording": str(tmp_path / "A.rrd"),
            }
        ),
        RecordedResult(
            {
                "passed": True,
                "message": "ok",
                "elapsed_seconds": 1.0,
                "condition_statuses": [],
            }
        ),
    ]
    assert results[0].rerun_recording == str(tmp_path / "A.rrd")
    assert results[1].rerun_recording is None
    print_summary(["A", "B"], results, output_dir=tmp_path, rerun_errors={0: "E: a"})
    out = capsys.readouterr().out
    assert "Rerun recordings: 0/1 written" in out
    assert "[FAILED] A: E: a" in out
    entries = json.loads((tmp_path / "batch_results.json").read_text())
    assert entries[0]["rerun_error"] == "E: a"
    assert "rerun_error" not in entries[1]


def test_a_rerun_of_a_slurm_case_removes_its_old_recording() -> None:
    from autoware_carla_scenario.slurm.manifest import RUN_FILE_SUFFIXES

    assert ".rrd" in RUN_FILE_SUFFIXES


def test_a_retried_case_goes_by_its_last_conversion(tmp_path: Path) -> None:
    """A retried case writes under the stem of the attempt it replaces: the
    failed attempt's conversion of that stem is not the retry's."""
    from autoware_carla_scenario.examples.run import rerun_errors

    recording = tmp_path / "A.rrd"
    results = [ScenarioResult(True, "ok", 1.0, rerun_recording=str(recording))]
    log = tmp_path / "A.trajectory.jsonl"
    failed = RerunConversion("A", log, recording, error="E: first attempt")
    converted = RerunConversion("A", log, recording)
    assert rerun_errors(results, [failed, converted]) == {}
    assert rerun_errors(results, [converted, failed]) == {0: "E: first attempt"}


def test_draw_radius_is_passed_on_only_when_set() -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    plain = _shipped(["rerun.enabled=true"])
    near = _shipped(["rerun.enabled=true", "rerun.draw_radius_m=100"])
    further = _shipped(["rerun.enabled=true", "rerun.draw_radius_m=150.5"])
    with patch.object(run, "RerunConverter") as converter:
        run.build_rerun_converter(near, further)
        converter.assert_called_once_with(strict=False, draw_radius_m=150.5)
        converter.reset_mock()
        # One case asking for all of it: one converter serves the batch.
        run.build_rerun_converter(near, plain)
        converter.assert_called_once_with(strict=False)


@pytest.mark.parametrize("value", ["-1", ".inf", "wide", "true"])
def test_a_draw_radius_that_is_no_distance_is_refused(value: str) -> None:
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    case = _shipped(["rerun.enabled=true", f"rerun.draw_radius_m={value}"])
    with (
        patch.object(run, "RerunConverter"),
        pytest.raises(ValueError, match="draw_radius_m"),
    ):
        run.build_rerun_converter(case)


@pytest.mark.parametrize(
    "value", ["-1", ".inf", "nan", "wide", "true", "1" + "0" * 400]
)
def test_a_draw_radius_that_is_no_distance_is_refused_before_anything_runs(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """#1928: the run's config checks never read ``rerun.draw_radius_m``, so
    a bad one passed them and the converter refused it with a plain
    ValueError (a traceback, not an ``Error:`` line); an int past the float
    range raised an OverflowError instead."""
    import re

    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    monkeypatch.setattr(run, "check_batch_map", lambda *args, **kwargs: None)
    monkeypatch.setattr(run, "check_scenario_maps", lambda *args, **kwargs: None)
    good = _shipped(["rerun.enabled=true"])
    bad = _shipped(["rerun.enabled=true", f"rerun.draw_radius_m={value}"])
    given = bad.rerun.draw_radius_m
    message = (
        rf"^rerun\.draw_radius_m must be a finite distance, got "
        rf"{re.escape(repr(given))}$"
    )
    with pytest.raises(ValueError, match=message):
        run._check_batch_writer_settings([good, bad])
    with pytest.raises(run.RunConfigError, match=message):
        run.check_batch_configs([good, bad], ["first", "second"])
    with pytest.raises(run.RunConfigError, match=message):
        run.check_run_config(bad)
    # Read only of a case asking for recordings, as the converter reads it.
    off = _shipped(["rerun.enabled=false", f"rerun.draw_radius_m={value}"])
    run._check_batch_writer_settings([off])


def test_the_converter_gets_the_radius_only_when_there_is_one(tmp_path: Path) -> None:
    calls: list[dict] = []

    class _Module:
        @staticmethod
        def convert(jsonl: str, out: str, **kwargs: object) -> dict:
            calls.append(kwargs)
            Path(out).write_bytes(b"rrd")
            return {}

    log = tmp_path / "Case.trajectory.jsonl"
    log.write_text("")
    for radius in (None, 100.0):
        with RerunConverter(converter=_Module(), draw_radius_m=radius) as converter:
            converter.submit(log, "Case")
    assert calls == [{"strict": False}, {"strict": False, "draw_radius_m": 100.0}]


def test_the_traffic_light_labels_are_asked_for_only_when_shown(
    tmp_path: Path,
) -> None:
    """#3614: the labels start hidden, the converter's default, so a
    converter is asked to show them only by ``traffic_light_labels``."""
    calls: list[dict] = []

    class _Module:
        @staticmethod
        def convert(jsonl: str, out: str, **kwargs: object) -> dict:
            calls.append(kwargs)
            Path(out).write_bytes(b"rrd")
            return {}

    log = tmp_path / "Case.trajectory.jsonl"
    log.write_text("")
    for labels in (False, True):
        with RerunConverter(
            converter=_Module(), traffic_light_labels=labels
        ) as converter:
            converter.submit(log, "Case")
    assert calls == [{"strict": False}, {"strict": False, "traffic_light_labels": True}]


def test_traffic_light_labels_are_shown_when_a_case_asking_for_recordings_sets_it() -> (
    None
):
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    plain = _shipped(["rerun.enabled=true"])
    shown = _shipped(["rerun.enabled=true", "rerun.traffic_light_labels=true"])
    off = _shipped(["rerun.enabled=false", "rerun.traffic_light_labels=true"])
    assert plain.rerun.traffic_light_labels is False
    with patch.object(run, "RerunConverter") as converter:
        run.build_rerun_converter(plain)
        converter.assert_called_once_with(strict=False)
        converter.reset_mock()
        # One converter serves the batch: one case asking shows them.
        run.build_rerun_converter(plain, shown)
        converter.assert_called_once_with(strict=False, traffic_light_labels=True)
        converter.reset_mock()
        # A case asking for no recording asks for no labels either.
        run.build_rerun_converter(plain, off)
        converter.assert_called_once_with(strict=False)


def test_traffic_light_labels_that_are_no_switch_are_refused_before_anything_runs() -> (
    None
):
    from autoware_carla_scenario.examples import run

    from .test_video_removed import _shipped

    bad = _shipped(["rerun.enabled=true", "rerun.traffic_light_labels=shown"])
    with pytest.raises(ValueError, match=r"rerun\.traffic_light_labels"):
        run._check_batch_writer_settings([bad])
    with (
        patch.object(run, "RerunConverter"),
        pytest.raises(ValueError, match=r"rerun\.traffic_light_labels"),
    ):
        run.build_rerun_converter(bad)


class _LabelsModule:
    """A converter recording the keywords of each call."""

    class ConversionError(RuntimeError):
        pass

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def convert(self, jsonl: str, out: str, **kwargs: object) -> dict:
        self.calls.append(kwargs)
        Path(out).write_bytes(b"rrd")
        return {}

    def convert_dir(self, output_dir: str, **kwargs: Any) -> list[dict]:
        self.calls.append({k: v for k, v in kwargs.items() if k != "out_dir"})
        entries = []
        for log in sorted(Path(output_dir).rglob("*.trajectory.jsonl")):
            out = Path(kwargs["out_dir"]) / (
                log.name[: -len(".trajectory.jsonl")] + ".rrd"
            )
            out.write_bytes(b"rrd")
            entries.append({"ok": True, "input": str(log), "output": str(out)})
        return entries


def test_converting_a_finished_run_again_shows_the_labels_when_asked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = _LabelsModule()
    monkeypatch.setitem(sys.modules, "autoware_carla_scenario_rerun", fake)
    log = tmp_path / "A.trajectory.jsonl"
    log.write_text("{}\n")
    # Each converted afresh: no recording to carry sensors over from.
    for labels in (False, True):
        [conversion] = convert_outputs(log, traffic_light_labels=labels)
        assert conversion.ok
        recording_path(log).unlink()
    assert fake.calls == [
        {"strict": False},
        {"strict": False, "traffic_light_labels": True},
    ]
    fake.calls.clear()
    convert_outputs(tmp_path, jobs=1)
    recording_path(log).unlink()
    assert main([str(tmp_path), "--jobs", "1", "--traffic-light-labels"]) == 0
    assert fake.calls == [
        {"jobs": 1, "strict": False},
        {"jobs": 1, "strict": False, "traffic_light_labels": True},
    ]


# ---------------------------------------------------------------------------
# The strict-coverage decision and the failed recordings of a batch's cases,
# moved into the checked rerun_report (#2364)
# ---------------------------------------------------------------------------
#
# The ``_old_*`` functions are rerun.check_strict_coverage() and
# examples.run.rerun_errors() before #2364, verbatim but for the names (and
# written_records() passed in).


def _old_check_strict_coverage(converter: Any, written: list[str]) -> None:
    known_types = getattr(converter, "RECORD_TYPES", None)
    if known_types is None:
        return
    known = {str(t) for t in known_types}
    missing = sorted(t for t in written if t not in known)
    if not missing:
        return
    version = getattr(converter, "__version__", None)
    which = (
        f"autoware-carla-scenario-rerun {version}"
        if isinstance(version, str)
        else "the converter"
    )
    raise RerunStrictUnsupportedError(
        f"rerun.strict is set, but {which} does not know "
        f"{', '.join(missing)}, which the framework writes, so every strict "
        "conversion would fail: set rerun.strict=false, or upgrade "
        "autoware-carla-scenario-rerun to a version that knows them"
    )


def _old_rerun_errors(
    results: list[ScenarioResult], conversions: list[RerunConversion]
) -> dict[int, str]:
    latest = {str(c.recording): c.error for c in conversions}
    failed = {path: error for path, error in latest.items() if error is not None}
    return {
        i: failed[result.rerun_recording]
        for i, result in enumerate(results)
        if result.rerun_recording is not None and result.rerun_recording in failed
    }


def _outcome(call: Any) -> tuple[str, str]:
    try:
        call()
    except RerunStrictUnsupportedError as exc:
        return ("refused", str(exc))
    return ("ok", "")


def test_the_strict_coverage_decision_is_as_before() -> None:
    import random  # noqa: PLC0415
    import types  # noqa: PLC0415

    rng = random.Random(2364)
    written = sorted(written_records())
    pool = [*written, "extra", "other", 7]
    for _ in range(2000):
        converter = types.SimpleNamespace()
        if rng.random() < 0.85:
            kind = rng.choice((list, tuple, set, frozenset))
            converter.RECORD_TYPES = kind(
                rng.sample(pool, rng.randrange(0, len(pool) + 1))
            )
        if rng.random() < 0.7:
            converter.__version__ = rng.choice(("0.4.1", "", 3, None, b"1.0"))
        old = _outcome(lambda: _old_check_strict_coverage(converter, written))
        new = _outcome(lambda: check_strict_coverage(converter))
        assert new == old


def test_the_strict_coverage_refusal_takes_plain_values() -> None:
    from autoware_carla_scenario.rerun_report import (  # noqa: PLC0415
        strict_coverage_refusal,
    )

    assert strict_coverage_refusal(None, ["a"], "1.0") is None
    assert strict_coverage_refusal({"a", "b"}, ["b", "a"], None) is None
    assert strict_coverage_refusal({"a"}, ["c", "a", "b"], "1.0") == (
        "rerun.strict is set, but autoware-carla-scenario-rerun 1.0 does not "
        "know b, c, which the framework writes, so every strict conversion "
        "would fail: set rerun.strict=false, or upgrade "
        "autoware-carla-scenario-rerun to a version that knows them"
    )


def test_the_failed_recordings_of_the_cases_are_as_before(tmp_path: Path) -> None:
    import random  # noqa: PLC0415

    from autoware_carla_scenario import rerun_report  # noqa: PLC0415
    from autoware_carla_scenario.examples.run import rerun_errors  # noqa: PLC0415

    rng = random.Random(1097)
    names = ["A", "B", "C", "D"]
    for _ in range(2000):
        results = [
            ScenarioResult(
                True,
                "ok",
                1.0,
                rerun_recording=(
                    str(tmp_path / f"{rng.choice(names)}.rrd")
                    if rng.random() < 0.8
                    else None
                ),
            )
            for _ in range(rng.randrange(0, 5))
        ]
        conversions = []
        for _ in range(rng.randrange(0, 6)):
            name = rng.choice(names)
            conversions.append(
                RerunConversion(
                    name,
                    tmp_path / f"{name}.trajectory.jsonl",
                    tmp_path / f"{name}.rrd",
                    error=rng.choice((None, f"E: {name}", "", "kept: S")),
                    skipped=rng.random() < 0.2,
                )
            )
        expected = _old_rerun_errors(results, conversions)
        assert rerun_errors(results, conversions) == expected
        assert (
            rerun_report.rerun_errors([r.rerun_recording for r in results], conversions)
            == expected
        )
