"""Crash reports (crash_report.py): what a run that raised or crashed leaves."""

from __future__ import annotations

import errno
import json
import logging
import os
import re
import subprocess
import shlex
import shutil
import sys
import textwrap
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import sentry_sdk
import yaml

from autoware_carla_scenario import crash_report


@contextmanager
def _installed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str] | None = None,
) -> Iterator[None]:
    """A crash reporter installed for *argv*, *tmp_path* the working
    directory, with nothing of the environment's to change what it does."""
    monkeypatch.setenv(crash_report.CRASH_REPORT_ENV, "1")
    for name in (crash_report.CRASH_REPORT_DIR_ENV, crash_report.DSN_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    assert crash_report.install(["scenario"] if argv is None else argv)
    try:
        yield
    finally:
        crash_report.uninstall()


@pytest.fixture
def reporter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A crash reporter installed in *tmp_path*, the working directory."""
    with _installed(tmp_path, monkeypatch, ["scenario", "scenario=demo", "seed=3"]):
        yield tmp_path


def _raise(message: str = "boom") -> None:
    local_value = 42  # noqa: F841 - the report keeps it
    raise ValueError(message)


def _caught(message: str = "boom") -> ValueError:
    try:
        _raise(message)
    except ValueError as exc:
        return exc
    raise AssertionError("unreachable")


def test_a_report_holds_what_it_takes_to_run_the_case_again(reporter: Path) -> None:
    logging.getLogger("demo").warning("the ego left its lane")
    run_dir = reporter / "run"
    with crash_report.run_context(
        run_dir, overrides=["scenario=demo", "seed=3"], config_yaml="seed: 3\n"
    ):
        report = crash_report.capture(_caught())

    assert report is not None
    assert report.parent == run_dir / crash_report.CRASH_REPORTS_DIRNAME
    assert "ValueError" in report.name
    assert sorted(p.name for p in report.iterdir()) == [
        "config.yaml",
        "context.json",
        "event.json",
        "log.txt",
        "repro.sh",
        "traceback.txt",
    ]
    event = json.loads((report / "event.json").read_text())
    (exception,) = event["exception"]["values"]
    assert exception["type"] == "ValueError"
    assert exception["value"] == "boom"
    frame = exception["stacktrace"]["frames"][-1]
    assert frame["function"] == "_raise"
    assert frame["vars"]["local_value"] == "42"
    assert event["contexts"]["run"]["overrides"] == ["scenario=demo", "seed=3"]
    assert "ValueError: boom" in (report / "traceback.txt").read_text()
    assert "the ego left its lane" in (report / "log.txt").read_text()
    assert (report / "config.yaml").read_text() == "seed: 3\n"
    context = json.loads((report / "context.json").read_text())
    assert context["argv"] == ["scenario", "scenario=demo", "seed=3"]
    assert context["output_dir"] == str(run_dir)
    script = (report / "repro.sh").read_text()
    assert script.splitlines()[-1] == 'exec scenario scenario=demo seed=3 "$@"'
    assert f"cd {reporter}" in script
    assert os.access(report / "repro.sh", os.X_OK)


def test_outside_a_run_a_report_goes_to_the_default_directory(reporter: Path) -> None:
    report = crash_report.capture(_caught())
    assert report is not None
    assert report.parent == Path("outputs") / crash_report.CRASH_REPORTS_DIRNAME
    # The command line the process was started with runs it again.
    script = (report / "repro.sh").read_text()
    assert script.splitlines()[-1] == 'exec scenario scenario=demo seed=3 "$@"'
    assert not (report / "config.yaml").exists()


def test_an_exception_is_reported_once(reporter: Path) -> None:
    exc = _caught()
    assert crash_report.capture(exc) is not None
    assert crash_report.capture(exc) is None
    # Nor is one raised from it: the queue's "failed after N attempts".
    try:
        raise RuntimeError("failed after 1 attempt(s)") from exc
    except RuntimeError as again:
        assert crash_report.capture(again) is None
    assert len(list((reporter / "outputs" / "crash_reports").iterdir())) == 1


def test_the_queue_s_failed_attempts_are_reported(reporter: Path) -> None:
    queue_logger = logging.getLogger("autoware_carla_scenario.scenario_queue")
    for _ in range(2):
        try:
            _raise("attempt")
        except ValueError:
            queue_logger.warning("Scenario attempt failed", exc_info=True)
    # A warning without an exception, and another logger's, are not.
    queue_logger.warning("no exception here")
    try:
        _raise("elsewhere")
    except ValueError:
        logging.getLogger("autoware_carla_scenario.other").warning("x", exc_info=True)
    reports = list((reporter / "outputs" / "crash_reports").iterdir())
    assert len(reports) == 2
    event = json.loads((reports[0] / "event.json").read_text())
    assert event["extra"]["message"] == "Scenario attempt failed"


def test_a_secret_in_the_environment_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CARLA_SERVER_TOKEN", "hunter2")
    monkeypatch.setenv("CARLA_ROOT", "/opt/carla")
    with _installed(tmp_path, monkeypatch):
        report = crash_report.capture(_caught())
    assert report is not None
    environment = json.loads((report / "context.json").read_text())["environment"]
    assert environment["CARLA_ROOT"] == "/opt/carla"
    assert "CARLA_SERVER_TOKEN" not in environment
    assert "hunter2" not in (report / "repro.sh").read_text()


def test_a_run_that_ends_normally_leaves_no_native_report(reporter: Path) -> None:
    run_dir = reporter / "run"
    run_dir.mkdir()
    with crash_report.run_context(run_dir, overrides=[]):
        (native,) = (run_dir / "crash_reports").iterdir()
        assert native.name.startswith("native-")
        assert sorted(p.name for p in native.iterdir()) == [
            "context.json",
            "faulthandler.log",
            "repro.sh",
        ]
    assert list(run_dir.iterdir()) == []


def test_reporting_captures_what_the_block_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(crash_report.CRASH_REPORT_ENV, "1")
    monkeypatch.chdir(tmp_path)

    class Refusal(Exception):
        pass

    with (
        pytest.raises(Refusal),
        crash_report.reporting(["scenario"], ignore=(Refusal,)),
    ):
        raise Refusal("a bad value")
    assert not (tmp_path / "outputs").exists()
    with pytest.raises(ValueError), crash_report.reporting(["scenario"]):
        _raise()
    assert len(list((tmp_path / "outputs" / "crash_reports").iterdir())) == 1
    assert not crash_report.installed()


def test_crash_reports_can_be_turned_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(crash_report.CRASH_REPORT_ENV, "off")
    monkeypatch.chdir(tmp_path)
    assert not crash_report.install(["scenario"])
    assert crash_report.capture(_caught()) is None
    assert list(tmp_path.iterdir()) == []


def _child_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "SWEEP_RESUME_FROM"}
    env.pop(crash_report.DSN_ENV, None)
    env[crash_report.CRASH_REPORT_ENV] = "1"
    env.update(extra)
    return env


def test_a_native_crash_leaves_the_stack_and_the_command(tmp_path: Path) -> None:
    script = tmp_path / "segfault.py"
    script.write_text(
        textwrap.dedent(
            """
            import faulthandler
            from pathlib import Path

            from autoware_carla_scenario import crash_report

            crash_report.install(["scenario", "scenario=demo"])
            with crash_report.run_context(Path("run"), overrides=["scenario=demo"]):
                faulthandler._sigsegv()
            """
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env=_child_env(),
        check=False,
    )
    assert proc.returncode != 0
    (native,) = (tmp_path / "run" / "crash_reports").iterdir()
    assert "Segmentation fault" in (native / "faulthandler.log").read_text()
    assert (native / "repro.sh").read_text().splitlines()[-1] == (
        'exec scenario scenario=demo "$@"'
    )


#: A run in the working directory, in the C locale: the context of its
#: report holds the directory as surrogate escapes (#3364).  ASCII, as the
#: command line is decoded with the locale too.  ``composed``: the config as
#: a run composes it (``OmegaConf.to_yaml()``, which escapes surrogates);
#: ``raw``: the directory in it as it is, under a secret of several lines.
_C_LOCALE_RUN = r"""
import os, sys
from pathlib import Path

from omegaconf import OmegaConf

from autoware_carla_scenario import crash_report

assert sys.flags.utf8_mode == 0, "UTF-8 mode is on"
assert crash_report.install(["scenario", "scenario=demo"])
if sys.argv[1] == "composed":
    config = OmegaConf.to_yaml({"cwd": os.getcwd(), "name": "caf\u00e9"})
else:
    config = "cwd: " + os.getcwd() + "\nserver:\n  token: |\n    multi-line-secret\n"
with crash_report.run_context(Path("run"), overrides=["scenario=demo"], config_yaml=config):
    try:
        raise RuntimeError("boom")
    except RuntimeError as exc:
        report = crash_report.capture(exc)
assert (report is not None) == (sys.argv[1] == "composed"), report
"""


def _run_in_the_c_locale(cwd: Path, config: str) -> None:
    proc = subprocess.run(
        [sys.executable, "-c", _C_LOCALE_RUN, config],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        cwd=cwd,
        env=_child_env(LC_ALL="C", LANG="C", PYTHONUTF8="0"),
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="the C locale is a POSIX one")
def test_a_run_in_a_non_ascii_directory_is_reported_in_the_c_locale(
    tmp_path: Path,
) -> None:
    """``os.getcwd()`` of a non-ASCII directory, with ``LC_ALL=C`` and UTF-8
    mode off, holds surrogate escapes: the report is written all the same,
    its ``repro.sh`` ``cd``-ing to the directory's own bytes, and the run
    goes on (#3364)."""
    cwd = tmp_path / "\u30b7\u30ca\u30ea\u30aa"
    cwd.mkdir()
    _run_in_the_c_locale(cwd, "composed")
    (report,) = (cwd / "run" / "crash_reports").iterdir()
    repro = (report / "repro.sh").read_bytes()
    assert b"cd " + shlex.quote(str(cwd)).encode() + b" || exit 1\n" in repro
    assert "caf\u00e9".encode() in (report / "config.yaml").read_bytes()


@pytest.mark.skipif(sys.platform == "win32", reason="the C locale is a POSIX one")
def test_a_config_that_cannot_be_scrubbed_is_not_written(tmp_path: Path) -> None:
    """A config of the directory's surrogate escapes as they are is not YAML
    that can be read, so its secrets could not be filtered: no report of it
    is written, and the run goes on (#3364)."""
    cwd = tmp_path / "\u30b7\u30ca\u30ea\u30aa"
    cwd.mkdir()
    _run_in_the_c_locale(cwd, "raw")
    written = [p for p in (cwd / "run").rglob("*") if p.is_file()]
    assert not [p for p in written if b"multi-line-secret" in p.read_bytes()]
    assert not [p for p in written if p.name == "config.yaml"]


#: ``scenario`` through Hydra, with the run of a scenario faked to raise.
_APP = """
import sys

from autoware_carla_scenario.examples import run


def fake_run_scenario(cfg, **_):
    raise RuntimeError("the CARLA client went away")


run.run_scenario = fake_run_scenario
sys.argv = ["scenario", *sys.argv[1:]]
run.main()
"""


def test_a_run_that_raises_leaves_a_report_in_its_directory(tmp_path: Path) -> None:
    script = tmp_path / "app.py"
    script.write_text(textwrap.dedent(_APP), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "hydra.run.dir=run", "seed=7"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
        env=_child_env(),
        check=False,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    reports = list((tmp_path / "run" / "crash_reports").iterdir())
    assert len(reports) == 1, proc.stderr
    (report,) = reports
    assert "RuntimeError" in report.name
    assert "the CARLA client went away" in (report / "traceback.txt").read_text()
    assert "seed: 7" in (report / "config.yaml").read_text()
    # The case's own overrides: run again, it writes to a directory of its own.
    assert (report / "repro.sh").read_text().splitlines()[-1] == (
        'exec scenario seed=7 "$@"'
    )
    # A single run's command line is kept too.
    context = json.loads((report / "context.json").read_text())
    assert context["argv"][1:] == ["hydra.run.dir=run", "seed=7"]


# -- the SLURM worker ---------------------------------------------------------


def test_a_slurm_case_is_run_again_without_the_launcher() -> None:
    from autoware_carla_scenario.slurm.worker import repro_overrides

    case = {
        "scenario": "cut_in",
        "overrides": [
            "seed=4",
            "launcher=slurm",
            "launcher.partition=gpu",
            "+launcher.extra=1",
            "server.port=2000",
        ],
    }
    assert repro_overrides(case) == ["scenario=cut_in", "seed=4", "server.port=2000"]


def _old_repro_overrides(case: dict[str, Any]) -> list[str]:
    """slurm.worker.repro_overrides() before #2386, verbatim."""
    return [
        f"scenario={case['scenario']}",
        *(
            str(o)
            for o in case["overrides"]
            if not str(o).lstrip("+~").startswith("launcher")
        ),
    ]


_REPRO_OVERRIDES = (
    "seed=4",
    "launcher=slurm",
    "launcher.partition=gpu",
    "+launcher.extra=1",
    "++launcher.x=2",
    "~launcher",
    "~launcher.partition",
    "+~launcher=odd",
    "launchers=3",
    "launcher",
    "my_launcher=1",
    " launcher=1",
    "hydra/launcher=basic",
    "scenario=other",
    "server.port=2000",
    "",
    "+",
    "~",
    "x='a b'",
)


def test_the_repro_overrides_are_the_same() -> None:
    import random

    from autoware_carla_scenario.crash_report_settings import (
        repro_overrides as settings_repro_overrides,
    )
    from autoware_carla_scenario.slurm.worker import repro_overrides

    rng = random.Random(2386)
    for _ in range(2000):
        overrides: list[Any] = [
            rng.choice(_REPRO_OVERRIDES) for _ in range(rng.randint(0, 6))
        ]
        if rng.random() < 0.2:
            overrides.append(rng.choice([7, 2.5, None]))
        scenario: Any = rng.choice(["cut_in", "", "a b", 3, "cut_in/*"])
        case = {"scenario": scenario, "overrides": overrides}
        want = _old_repro_overrides(case)
        assert repro_overrides(case) == want
        if all(isinstance(o, str) for o in overrides) and isinstance(scenario, str):
            assert settings_repro_overrides(scenario, overrides) == want
    assert settings_repro_overrides("s", ["launcher=x", "seed=1"]) == [
        "scenario=s",
        "seed=1",
    ]


def _slurm_batch(tmp_path: Path) -> Any:
    """A SLURM batch of one case (``cut_in``, seed 4) on disk, never run."""
    from autoware_carla_scenario.slurm.manifest import (
        MANIFEST_VERSION,
        BatchLayout,
        write_json,
    )

    layout = BatchLayout(tmp_path / "batch")
    case = {
        "index": 0,
        "label": "cut_in#1",
        "scenario": "cut_in",
        "overrides": ["seed=4", "launcher=slurm"],
        "stem": "CutIn",
        "scenario_class": "CutIn",
    }
    write_json(
        layout.manifest,
        {"version": MANIFEST_VERSION, "cases": [case], "launcher": {}},
    )
    write_json(layout.submission(0), {"index": 0, "job_id": "77", "chunks": [[0]]})
    return layout


@pytest.fixture
def worker_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    """The worker module, with what a task does around its cases faked, and a
    crash reporter installed as its main() installs it."""
    import signal

    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.slurm import worker

    monkeypatch.setattr(worker, "CarlaWatchdog", _no_watchdog)
    monkeypatch.setattr(worker, "kill_carla_on_port", lambda _port: [])
    monkeypatch.setattr(run, "load_scenario_plugins", lambda: None)
    monkeypatch.setattr(run, "_cap_malloc_arenas", lambda: None)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGUSR1)}
    command = [
        sys.executable,
        "-m",
        "autoware_carla_scenario.slurm.worker",
        "m",
        "0",
        "0",
    ]
    try:
        with _installed(tmp_path, monkeypatch, command):
            yield worker
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def _no_watchdog(*_args: object) -> None:
    raise OSError("no watchdog here")


def _slot() -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(
        rpc=31500,
        streaming=31501,
        secondary=31502,
        to_dict=dict,
        release=lambda **_: None,
    )


def test_a_slurm_task_that_raises_leaves_a_report_in_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, worker_env: Any
) -> None:
    layout = _slurm_batch(tmp_path)

    def acquire(*_args: object, **_kw: object) -> Any:
        raise RuntimeError("no port slot free")

    monkeypatch.setattr(worker_env, "acquire_slot", acquire)
    assert worker_env.run_task(layout.manifest, 0, 0) == 1

    status = layout.read_task(0, 0)
    assert status is not None and status.get("state") == "failed"
    report = Path(status.get("crash_report"))
    assert report.parent == layout.batch_dir / crash_report.CRASH_REPORTS_DIRNAME
    assert "no port slot free" in (report / "traceback.txt").read_text()
    # No case was running: the task again, as the job script runs it.
    assert (
        "autoware_carla_scenario.slurm.worker m 0 0"
        in ((report / "repro.sh").read_text().splitlines()[-1])
    )


@pytest.mark.parametrize(
    ("launcher", "repro"),
    [
        (None, 'exec scenario scenario=cut_in seed=4 "$@"'),
        # #2616: the composed config selects SLURM, which a single run
        # refuses (a scenario's config may set it): run here.
        ("slurm", 'exec scenario scenario=cut_in seed=4 launcher=local "$@"'),
    ],
)
def test_a_slurm_case_s_failed_attempt_leaves_a_report_of_the_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    worker_env: Any,
    launcher: str | None,
    repro: str,
) -> None:
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run

    layout = _slurm_batch(tmp_path)
    queue_logger = logging.getLogger("autoware_carla_scenario.scenario_queue")

    class CutIn:
        pass

    class FakeQueue:
        def __enter__(self) -> FakeQueue:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def add(self, *_args: object, **_kw: object) -> None:
            return None

        def run_all(self, **_kw: object) -> list[Any]:
            try:
                _raise("the CARLA client went away")
            except ValueError:
                queue_logger.warning("Scenario attempt 1/1 failed", exc_info=True)
            return [SimpleNamespace(to_dict=lambda: {"passed": False})]

        def errored_indices(self) -> list[int]:
            return [0]

    cfg = OmegaConf.create({"seed": 4, "map": {}})
    if launcher is not None:
        cfg.launcher = {"type": launcher}
    monkeypatch.setattr(worker_env, "acquire_slot", lambda *_a, **_k: _slot())
    monkeypatch.setattr(worker_env, "worker_overrides", lambda *_a: {})
    monkeypatch.setattr(worker_env, "_check_same_config", lambda *_a: None)
    monkeypatch.setattr(worker_env, "run_timeout_seconds", lambda _cfg: 60.0)
    monkeypatch.setattr(worker_env, "_apply_metrics", lambda *_a: False)
    monkeypatch.setattr(run, "_compose_config", lambda *_a: cfg)
    monkeypatch.setattr(run, "check_scenario_maps", lambda *_a: None)
    monkeypatch.setattr(run, "build_scenario", lambda *_a, **_k: (None, CutIn()))
    monkeypatch.setattr(run, "build_rerun_converter", lambda *_a: None)
    monkeypatch.setattr(run, "apply_canvas", lambda *_a: None)
    monkeypatch.setattr(run, "check_batch_map", lambda *_a: None)
    monkeypatch.setattr(run, "resolve_map_paths", lambda _m: None)
    monkeypatch.setattr(run, "_batch_queue", lambda *_a, **_k: FakeQueue())
    monkeypatch.setattr(run, "_cooldown_seconds", lambda _cfg: 0.0)
    monkeypatch.setattr(run, "_odd_case", lambda _cfg: None)

    assert worker_env.run_task(layout.manifest, 0, 0) == 0
    status = layout.read_task(0, 0)
    assert status is not None and status.get("state") == "done"
    # The task's native-crash report goes when main() uninstalls the reporter.
    reports = [
        r
        for r in (layout.batch_dir / crash_report.CRASH_REPORTS_DIRNAME).iterdir()
        if not r.name.startswith("native-")
    ]
    assert [r.name.split("-")[1] for r in reports] == ["ValueError"]
    (report,) = reports
    assert "the CARLA client went away" in (report / "traceback.txt").read_text()
    assert "seed: 4" in (report / "config.yaml").read_text()
    # The case alone, here, without the batch's launcher.
    assert (report / "repro.sh").read_text().splitlines()[-1] == repro


# -- settings -----------------------------------------------------------------


def test_the_default_settings() -> None:
    settings = crash_report.read_settings({})
    assert settings == crash_report.Settings()
    assert settings.items == frozenset(crash_report.ITEMS)
    assert settings.send_items == settings.items
    assert settings.max_file_size == 1024**2
    assert settings.max_reports == 20
    assert settings.log_lines == 5000


def test_the_settings_read_from_the_environment() -> None:
    settings = crash_report.read_settings(
        {
            "SCENARIO_CRASH_REPORT_ITEMS": "all,-environment",
            "SCENARIO_CRASH_REPORT_SEND_ITEMS": "log, config, environment",
            "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE": "512KiB",
            "SCENARIO_CRASH_REPORT_MAX_REPORTS": "0",
            "SCENARIO_CRASH_REPORT_LOG_LINES": "100",
        }
    )
    assert settings.items == frozenset(crash_report.ITEMS) - {"environment"}
    # Only what a report holds can be sent.
    assert settings.send_items == {"log", "config"}
    assert settings.max_file_size == 512 * 1024
    assert settings.max_reports is None
    assert settings.log_lines == 100
    assert crash_report.read_settings(
        {
            "SCENARIO_CRASH_REPORT_ITEMS": "none",
            "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE": "0",
        }
    ) == crash_report.Settings(
        items=frozenset(), send_items=frozenset(), max_file_size=None
    )
    for size, expected in (("2MB", 2_000_000), ("1048576", 1024**2), ("1.5k", 1500)):
        settings = crash_report.read_settings(
            {"SCENARIO_CRASH_REPORT_MAX_FILE_SIZE": size}
        )
        assert settings.max_file_size == expected


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("SCENARIO_CRASH_REPORT_ITEMS", "locals,secrets"),
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "a lot"),
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "1 parsec"),
        # #2616: under a byte is not "no limit", which only 0 is.
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "0.5"),
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "0.0001KB"),
        ("SCENARIO_CRASH_REPORT_MAX_REPORTS", "-1"),
        ("SCENARIO_CRASH_REPORT_LOG_LINES", "0"),
        # #3766: more digits than a float holds raised OverflowError.
        pytest.param(
            "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "9" * 400, id="size-400-digits"
        ),
        pytest.param(
            "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE",
            "9" * 400 + "GiB",
            id="size-400-digits-GiB",
        ),
        # Within a float's range, but over the largest size taken (#3766).
        pytest.param(
            "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "9" * 309, id="size-309-digits"
        ),
        pytest.param(
            "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE",
            "9" * 300 + "GiB",
            id="size-300-digits-GiB",
        ),
        pytest.param(
            "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "9" * 5000, id="size-5000-digits"
        ),
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "inf"),
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "nan"),
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "1e400"),
        ("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "-1"),
        pytest.param(
            "SCENARIO_CRASH_REPORT_MAX_REPORTS", "9" * 5000, id="reports-5000-digits"
        ),
        ("SCENARIO_CRASH_REPORT_MAX_REPORTS", "inf"),
        ("SCENARIO_CRASH_REPORT_LOG_LINES", "nan"),
        ("SCENARIO_CRASH_REPORT_LOG_LINES", "1e400"),
        # #3766: over a C ssize_t, which a deque's maxlen takes.
        ("SCENARIO_CRASH_REPORT_LOG_LINES", "99999999999999999999"),
        ("SCENARIO_CRASH_REPORT_MAX_REPORTS", "99999999999999999999"),
    ],
)
def test_a_setting_that_cannot_be_read_keeps_its_default(
    name: str, value: str, caplog: pytest.LogCaptureFixture
) -> None:
    assert crash_report.read_settings({name: value}) == crash_report.Settings()
    assert name in caplog.text


def test_a_parser_overflow_keeps_the_default(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # #3766: whatever setting's parser overflows, the reader warns and keeps
    # the default rather than stop the run.
    def overflow(name: str, text: str, **_: object) -> int:
        raise OverflowError("cannot convert float infinity to integer")

    monkeypatch.setattr(crash_report, "_parse_count", overflow)
    settings = crash_report.read_settings({"SCENARIO_CRASH_REPORT_LOG_LINES": "7"})
    assert settings == crash_report.Settings()
    assert "SCENARIO_CRASH_REPORT_LOG_LINES" in caplog.text
    assert "using the default" in caplog.text


_SETTING_FIELDS = {
    "SCENARIO_CRASH_REPORT_MAX_FILE_SIZE": "max_file_size",
    "SCENARIO_CRASH_REPORT_MAX_REPORTS": "max_reports",
    "SCENARIO_CRASH_REPORT_LOG_LINES": "log_lines",
}


@pytest.mark.parametrize("name", sorted(_SETTING_FIELDS))
def test_the_largest_size_or_count_is_sys_maxsize(
    name: str, caplog: pytest.LogCaptureFixture
) -> None:
    # #3766: one rule for every unit and parser; the boundary pinned.
    field_name = _SETTING_FIELDS[name]
    settings = crash_report.read_settings({name: str(sys.maxsize)})
    assert getattr(settings, field_name) == sys.maxsize
    assert not caplog.text
    settings = crash_report.read_settings({name: str(sys.maxsize + 1)})
    assert settings == crash_report.Settings()
    assert "too large" in caplog.text


def test_the_largest_size_holds_for_every_unit() -> None:
    from autoware_carla_scenario.crash_report_settings import _parse_size

    for unit, factor in crash_report._SIZE_UNITS.items():
        largest = sys.maxsize // factor
        assert _parse_size("N", f"{largest}{unit}") == largest * factor
        with pytest.raises(ValueError, match="too large"):
            _parse_size("N", f"{largest + 1}{unit}")
    # Exact, not a float's: 4.1 MB is 4100000 bytes, not 4099999.
    assert _parse_size("N", "4.1mb") == 4_100_000
    # A fraction of a byte is cut, as before.
    assert _parse_size("N", "1.5") == 1
    assert _parse_size("N", "1.5MiB") == 1024**2 * 3 // 2


@pytest.mark.parametrize(
    "text",
    [
        pytest.param("1" * 1_000_005, id="a-million-digits"),
        pytest.param("1" * 1_000_005 + "GiB", id="a-million-digits-GiB"),
    ],
)
def test_a_size_of_a_million_digits_is_too_large(text: str) -> None:
    # #3766: past the decimal context's Emax, the product raised
    # decimal.Overflow, not the ValueError a warning names the setting by.
    from autoware_carla_scenario.crash_report_settings import _parse_size

    with pytest.raises(ValueError, match="too large a size"):
        _parse_size("N", text)


def test_a_size_with_a_million_fraction_digits_is_exact() -> None:
    from autoware_carla_scenario.crash_report_settings import _parse_size

    assert _parse_size("N", "1." + "0" * 1_000_000 + "1k") == 1000
    with pytest.raises(ValueError, match="less than a byte"):
        _parse_size("N", "0." + "0" * 1_000_000 + "1GiB")


def test_a_size_with_much_whitespace_is_read_in_linear_time() -> None:
    # #3766: whitespace matched by the unit's ``\s*`` and the trailing one
    # made the match quadratic: 60000 spaces took seconds, now milliseconds.
    import time

    from autoware_carla_scenario.crash_report_settings import _parse_size

    start = time.monotonic()
    for text in ("1" + " " * 60_000 + "!", " " * 60_000 + "1" + " " * 60_000 + "x!"):
        with pytest.raises(ValueError, match="is not a size"):
            _parse_size("N", text)
    assert time.monotonic() - start < 2.0
    # Whitespace around the number and the unit is still read.
    assert _parse_size("N", " 5 MiB ") == 5 * 1024**2
    assert _parse_size("N", "\t5\tmib\n") == 5 * 1024**2


@pytest.mark.parametrize(
    "name", ["SCENARIO_CRASH_REPORT_LOG_LINES", "SCENARIO_CRASH_REPORT_MAX_REPORTS"]
)
def test_a_count_too_large_does_not_stop_the_install(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # #3766: a count over a C ssize_t passed the parser, and the log
    # buffer's deque(maxlen=) raised OverflowError in install(), which wraps
    # every run.
    monkeypatch.setenv(name, "99999999999999999999")
    with _installed(tmp_path, monkeypatch):
        reporter = crash_report._REPORTER[0]
        assert reporter is not None
        assert reporter.settings == crash_report.Settings()
        assert reporter.log_buffer.lines.maxlen == crash_report.Settings().log_lines
    assert "too large" in caplog.text


def test_a_value_that_cannot_be_read_is_shown_cut(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # #3766: a value of thousands of characters is not logged whole.
    for name in (*_SETTING_FIELDS, "SCENARIO_CRASH_REPORT_ITEMS"):
        caplog.clear()
        crash_report.read_settings({name: "9" * 5000})
        assert name in caplog.text
        assert "(5000 characters)" in caplog.text
        assert "9" * 100 not in caplog.text
    caplog.clear()

    def overflow(name: str, text: str, **_: object) -> int:
        raise OverflowError("overflow")

    monkeypatch.setattr(crash_report, "_parse_count", overflow)
    crash_report.read_settings({"SCENARIO_CRASH_REPORT_LOG_LINES": "7" * 5000})
    assert "(5000 characters)" in caplog.text
    assert "7" * 100 not in caplog.text


def test_a_report_holds_only_the_items_chosen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCENARIO_CRASH_REPORT_ITEMS", "none")
    monkeypatch.setenv("CARLA_ROOT", "/opt/carla")
    with _installed(tmp_path, monkeypatch):
        logging.getLogger("demo").warning("the ego left its lane")
        with crash_report.run_context(
            tmp_path / "run", overrides=["seed=3"], config_yaml="seed: 3\n"
        ):
            report = crash_report.capture(_caught())
    assert report is not None
    assert sorted(p.name for p in report.iterdir()) == [
        "context.json",
        "event.json",
        "traceback.txt",
    ]
    event = json.loads((report / "event.json").read_text())
    frame = event["exception"]["values"][0]["stacktrace"]["frames"][-1]
    assert "vars" not in frame
    assert not (event.get("breadcrumbs") or {}).get("values")
    assert "modules" not in event
    assert "environment" not in json.loads((report / "context.json").read_text())


def test_a_long_file_is_cut_keeping_the_end_of_the_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "2KiB")
    with _installed(tmp_path, monkeypatch):
        for i in range(200):
            logging.getLogger("demo").warning("record %03d", i)
        config = "".join(f"key_{i}: {i}\n" for i in range(500))
        with crash_report.run_context(tmp_path / "run", config_yaml=config):
            report = crash_report.capture(_caught())
    assert report is not None
    log = (report / "log.txt").read_bytes()
    assert len(log) <= 2048
    assert log.startswith(b"[... ") and b"bytes cut" in log
    assert b"record 199" in log and b"record 000" not in log
    config_file = (report / "config.yaml").read_bytes()
    assert len(config_file) <= 2048
    assert config_file.startswith(b"key_0: 0\n")
    assert b"bytes cut" in config_file


def test_a_process_writes_at_most_max_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("SCENARIO_CRASH_REPORT_MAX_REPORTS", "2")
    with _installed(tmp_path, monkeypatch):
        reports = [crash_report.capture(_caught(f"boom {i}")) for i in range(4)]
    assert [r is not None for r in reports] == [True, True, False, False]
    assert caplog.text.count("no more from this process") == 1


def test_only_the_send_items_are_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sentry_sdk
    from sentry_sdk.transport import Transport

    sent: list[Any] = []

    class Recorder(Transport):
        def capture_envelope(self, envelope: Any) -> None:
            sent.append(envelope)

    monkeypatch.setenv("SCENARIO_CRASH_REPORT_SEND_ITEMS", "log,repro")
    monkeypatch.setenv("CARLA_ROOT", "/opt/carla")
    with _installed(tmp_path, monkeypatch):
        sentry_sdk.get_client().transport.upstream = Recorder()  # type: ignore[union-attr]
        logging.getLogger("demo").warning("the ego left its lane")
        with crash_report.run_context(
            tmp_path / "run", overrides=["seed=3"], config_yaml="seed: 3\n"
        ):
            report = crash_report.capture(_caught())
    assert report is not None
    # Kept whole on disk.
    assert (report / "config.yaml").exists()
    local = json.loads((report / "event.json").read_text())
    assert "vars" in local["exception"]["values"][0]["stacktrace"]["frames"][-1]
    (envelope,) = sent
    event = envelope.get_event()
    assert "vars" not in event["exception"]["values"][0]["stacktrace"]["frames"][-1]
    assert "modules" not in event
    assert event["breadcrumbs"]["values"]
    files = {
        item.headers["filename"]: item.get_bytes()
        for item in envelope.items
        if item.type == "attachment"
    }
    assert sorted(files) == ["context.json", "log.txt", "repro.sh", "traceback.txt"]
    assert "environment" not in json.loads(files["context.json"])
    assert b"export " not in files["repro.sh"]
    assert b"exec scenario seed=3" in files["repro.sh"]


# -- sending ------------------------------------------------------------------


def test_nothing_is_sent_without_the_crash_report_dsn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sentry_sdk

    # Set for another project, or for the SDK's local Spotlight sidecar.
    monkeypatch.setenv("SENTRY_DSN", "https://key@sentry.example.org/1")
    monkeypatch.setenv("SENTRY_SPOTLIGHT", "1")

    def no_http(*_args: object, **_kw: object) -> None:
        raise AssertionError("an HTTP transport was made")

    monkeypatch.setattr(crash_report, "HttpTransport", no_http)
    with _installed(tmp_path, monkeypatch):
        client = sentry_sdk.get_client()
        assert not client.options["dsn"]
        assert client.spotlight is None
        assert client.transport.upstream is None  # type: ignore[union-attr]
        assert crash_report.capture(_caught()) is not None


def test_reports_are_sent_with_the_crash_report_dsn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sentry_sdk
    from sentry_sdk.transport import HttpTransport

    monkeypatch.setenv(crash_report.CRASH_REPORT_ENV, "1")
    monkeypatch.setenv(crash_report.DSN_ENV, "https://key@glitchtip.example.org/1")
    monkeypatch.chdir(tmp_path)
    assert crash_report.install(["scenario"])
    try:
        client = sentry_sdk.get_client()
        assert client.options["dsn"] == "https://key@glitchtip.example.org/1"
        upstream = client.transport.upstream  # type: ignore[union-attr]
        assert isinstance(upstream, HttpTransport)
    finally:
        crash_report.uninstall()


def test_crash_report_re_exports_the_checked_settings() -> None:
    # #2354: the settings, their parsers and the size cut are the checked
    # crash_report_settings's; crash_report's names are the same objects, and
    # no test patches them there.
    from autoware_carla_scenario import crash_report_settings

    for name in (
        "CRASH_REPORT_ENV",
        "CRASH_REPORT_DIR_ENV",
        "DSN_ENV",
        "ITEMS",
        "ITEMS_ENV",
        "SEND_ITEMS_ENV",
        "MAX_FILE_SIZE_ENV",
        "MAX_REPORTS_ENV",
        "LOG_LINES_ENV",
        "Settings",
        "_ENV_PATTERNS",
        "_SIZE_UNITS",
        "_parse_items",
        "_parse_size",
        "_parse_count",
        "_truncate",
        "_safe_name",
    ):
        assert getattr(crash_report, name) is getattr(crash_report_settings, name), name
    # Zero is no limit, as `or None` read it; but only zero: a size under a
    # byte, which `or None` read as no limit too, is refused (#2616).
    assert crash_report_settings._parse_size("N", "0") is None
    assert crash_report_settings._parse_size("N", "0.0k") is None
    with pytest.raises(ValueError, match="less than a byte"):
        crash_report_settings._parse_size("N", "0.0001k")
    assert crash_report_settings._parse_size("N", "1k") == 1000
    with pytest.raises(ValueError, match="too large"):
        crash_report_settings._parse_size("N", "9" * 400 + "GiB")
    assert crash_report_settings._parse_count("N", "0", zero_is_none=True) is None
    assert crash_report_settings._parse_count("N", "3", zero_is_none=True) == 3


# ---------------------------------------------------------------------------
# The repro command and script, moved into the checked crash_report_settings
# (#2364)
# ---------------------------------------------------------------------------
#
# The ``_old_*`` functions are crash_report._Reporter.repro_command() and
# repro_script() before #2364, verbatim but for what they read off the
# reporter (argv, the context's overrides, cwd, the kept environment), which
# they now take.


def _old_repro_command(argv: list[str], overrides: list[str] | None) -> list[str]:
    if overrides is None:
        return list(argv)
    return ["scenario", *overrides]


def _old_repro_script(
    argv: list[str], cwd: Path, env: dict[str, str], overrides: list[str] | None
) -> bytes:
    import shlex  # noqa: PLC0415

    lines = [
        "#!/bin/sh",
        "# Runs the case this crash report comes from again.",
        # Each line of it a comment line since #2380: an argument holding a
        # newline ended the comment.
        "# Command line: " + shlex.join(argv).replace("\n", "\n# "),
        f"cd {shlex.quote(str(cwd))} || exit 1",
    ]
    lines += [f"export {name}={shlex.quote(value)}" for name, value in env.items()]
    lines.append(f'exec {shlex.join(_old_repro_command(argv, overrides))} "$@"')
    return ("\n".join(lines) + "\n").encode()


_WORDS = (
    "scenario",
    "scenario=demo",
    "seed=3",
    "",
    "it's",
    'say "hi"',
    "a b",
    "$HOME",
    "x;rm -rf y",
    "été",
    "tab\there",
    "new\nline",
    "~/dir",
    "+key=1",
)


def test_the_repro_command_and_script_are_as_before(tmp_path: Path) -> None:
    import random  # noqa: PLC0415

    from autoware_carla_scenario import crash_report_settings  # noqa: PLC0415

    rng = random.Random(2364)
    for _ in range(3000):
        argv = [rng.choice(_WORDS) for _ in range(rng.randrange(0, 5))]
        overrides = (
            [rng.choice(_WORDS) for _ in range(rng.randrange(0, 4))]
            if rng.random() < 0.6
            else None
        )
        cwd = tmp_path / rng.choice(("run", "a b", "it's", "é"))
        env = {f"SCENARIO_{i}": rng.choice(_WORDS) for i in range(rng.randrange(0, 3))}
        command = crash_report_settings.repro_command(argv, overrides)
        assert command == _old_repro_command(argv, overrides)
        assert crash_report_settings.repro_script(
            argv, str(cwd), env, command
        ) == _old_repro_script(argv, cwd, env, overrides)


@pytest.mark.parametrize("items", [crash_report.ITEMS, ("repro",)])
@pytest.mark.parametrize("overrides", [None, ["scenario=demo", "seed=it's"]])
def test_the_reporter_s_repro_script_is_as_before(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    items: tuple[str, ...],
    overrides: list[str] | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    env = {"SCENARIO_X": "a b", "CARLA_PORT": "2000"}
    monkeypatch.setattr(crash_report, "_kept_environment", lambda: dict(env))
    reporter = crash_report._Reporter(
        ["python", "-m", "x y"],
        crash_report.Settings(items=frozenset(items)),
    )
    reporter.context.overrides = overrides
    kept = env if "environment" in items else {}
    assert reporter.repro_command() == _old_repro_command(reporter.argv, overrides)
    assert reporter.context_files()["repro.sh"] == _old_repro_script(
        reporter.argv, reporter.cwd, kept, overrides
    )


# ---------------------------------------------------------------------------
# #2380: the CLI's logging, a local batch's case, truncation, newlines
# ---------------------------------------------------------------------------


@contextmanager
def _fresh_root_logger() -> Iterator[logging.Logger]:
    """The root logger as a new process has it: no handler, at ``WARNING``
    (pytest's own handlers, which it adds once the test's fixtures are set
    up, taken off for the block, and put back)."""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    for handler in handlers:
        root.removeHandler(handler)
    root.setLevel(logging.WARNING)
    try:
        yield root
    finally:
        for handler in list(root.handlers):
            root.removeHandler(handler)
        for handler in handlers:
            root.addHandler(handler)
        root.setLevel(level)


def test_the_cli_logs_info_with_crash_reports_on(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    from autoware_carla_scenario.examples import run

    def fake_main() -> None:
        # What a batch logs: its plan, its progress, its warnings.
        logging.getLogger("autoware_carla_scenario.examples.run").info(
            "Glob matched 2 scenario(s)"
        )
        logging.getLogger("autoware_carla_scenario.examples.run").warning(
            "hydra.sweep.dir=x is ignored"
        )
        raise RuntimeError("the CARLA client went away")

    monkeypatch.setenv(crash_report.CRASH_REPORT_ENV, "1")
    for name in (crash_report.CRASH_REPORT_DIR_ENV, crash_report.DSN_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run, "_main", fake_main)
    monkeypatch.setattr(sys, "argv", ["scenario", "scenario=cut_in/*"])
    with _fresh_root_logger(), pytest.raises(RuntimeError):
        run.main()
    assert not crash_report.installed()
    err = capfd.readouterr().err
    # The console, as with crash reports off.
    assert "INFO autoware_carla_scenario.examples.run: Glob matched 2" in err, err
    assert "WARNING autoware_carla_scenario.examples.run: hydra.sweep.dir" in err
    # log.txt holds the INFO records too.
    (report,) = (tmp_path / "outputs" / crash_report.CRASH_REPORTS_DIRNAME).iterdir()
    log = (report / "log.txt").read_text()
    assert "INFO autoware_carla_scenario.examples.run: Glob matched 2" in log
    assert "hydra.sweep.dir=x is ignored" in log


def test_the_log_buffer_survives_a_dict_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging.config

    def hydra_job_logging() -> None:
        # What Hydra does at the start of each job: the root logger's
        # handlers are replaced.
        logging.config.dictConfig(
            {
                "version": 1,
                "handlers": {"null": {"class": "logging.NullHandler"}},
                "root": {"level": "INFO", "handlers": ["null"]},
                "disable_existing_loggers": False,
            }
        )

    def buffers() -> int:
        return sum(
            isinstance(h, crash_report._LogBuffer) for h in logging.getLogger().handlers
        )

    with _fresh_root_logger(), _installed(tmp_path, monkeypatch):
        logging.getLogger().setLevel(logging.INFO)
        assert buffers() == 1
        crash_report.set_output_dir(tmp_path / "batch")
        for case in range(2):
            hydra_job_logging()
            assert buffers() == 0
            with crash_report.run_context(tmp_path / f"run{case}"):
                assert buffers() == 1
                # Entered again, never added twice.
                with crash_report.run_context(tmp_path / f"run{case}"):
                    assert buffers() == 1
                logging.getLogger("demo").info("in case %d", case)
                report = crash_report.capture(_caught())
            assert report is not None
            assert f"INFO demo: in case {case}" in (report / "log.txt").read_text()
        # The batch's context, re-armed, takes it back after a job's.
        hydra_job_logging()
        with crash_report.run_context(tmp_path / "run2"):
            hydra_job_logging()
        assert buffers() == 1
        crash_report.uninstall()
        assert buffers() == 0


def test_a_local_batch_s_report_runs_the_case_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.scenario_runner import ScenarioResult

    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    queue_logger = logging.getLogger("autoware_carla_scenario.scenario_queue")

    class FakeQueue:
        def __init__(self) -> None:
            self.scenarios: list[Any] = []

        def __enter__(self) -> FakeQueue:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def add(self, scenario: Any, **_kw: object) -> None:
            self.scenarios.append(scenario)

        def run_all(self, *, on_result: Any, **_kw: object) -> list[Any]:
            results = []
            for i, _scenario in enumerate(self.scenarios):
                if i == 1:
                    try:
                        _raise("the CARLA client went away")
                    except ValueError:
                        queue_logger.warning("Scenario attempt failed", exc_info=True)
                results.append(
                    ScenarioResult(passed=i != 1, message="", elapsed_seconds=0.0)
                )
                on_result(i, results[-1])
            return results

        def errored_indices(self) -> list[int]:
            return []

    monkeypatch.setattr(run, "build_scenario", lambda cfg, **_: (None, object()))
    monkeypatch.setattr(run, "resolve_map_paths", lambda _m: None)
    monkeypatch.setattr(run, "_batch_queue", lambda *_a, **_k: FakeQueue())
    with (
        _installed(tmp_path, monkeypatch, ["scenario", "scenario=*/left", "seed=5"]),
        pytest.raises(SystemExit) as raised,
    ):
        run.run_batch(
            ["lane_change/left", "cut_in/left"], ["seed=5"], output_dir=Path("b")
        )
    assert raised.value.code == 1
    reports = [
        r
        for r in (tmp_path / "b" / crash_report.CRASH_REPORTS_DIRNAME).iterdir()
        if not r.name.startswith("native-")
    ]
    assert len(reports) == 1
    (report,) = reports
    # The failed case alone, not the whole batch's command line.
    assert (report / "repro.sh").read_text().splitlines()[-1] == (
        'exec scenario scenario=cut_in/left seed=5 "$@"'
    )
    assert "seed: 5" in (report / "config.yaml").read_text()
    context = json.loads((report / "context.json").read_text())
    assert context["overrides"] == ["scenario=cut_in/left", "seed=5"]
    assert context["output_dir"] == str((tmp_path / "b").resolve())


def _sending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool = False
) -> tuple[Path | None, list[Any]]:
    """A report captured with a DSN's transport recording (or failing on)
    what it sends, the environment not sent."""
    import sentry_sdk
    from sentry_sdk.transport import Transport

    sent: list[Any] = []

    class Recorder(Transport):
        def capture_envelope(self, envelope: Any) -> None:
            if fail:
                raise OSError("the server went away")
            sent.append(envelope)

    monkeypatch.setenv("SCENARIO_CRASH_REPORT_SEND_ITEMS", "all,-environment")
    with _installed(tmp_path, monkeypatch, ["scenario", "scenario.note=a\nb"]):
        sentry_sdk.get_client().transport.upstream = Recorder()  # type: ignore[union-attr]
        with crash_report.run_context(
            tmp_path / "run", overrides=["scenario.note=a\nb"], config_yaml="x: 1\n"
        ):
            report = crash_report.capture(_caught())
    return report, sent


def test_a_report_whose_context_exceeds_the_size_limit_is_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", "300")
    monkeypatch.setenv("CARLA_ROOT", "/opt/carla/" + "x" * 400)
    report, sent = _sending(tmp_path, monkeypatch)
    assert report is not None
    # Never cut: still JSON, and still a script that runs the case.
    context = json.loads((report / "context.json").read_text())
    assert context["environment"]["CARLA_ROOT"].endswith("x" * 400)
    script = (report / "repro.sh").read_text()
    assert len(script) > 300
    assert "\nexec scenario " in script and script.endswith('"$@"\n')
    (envelope,) = sent
    files = {
        item.headers["filename"]: item.get_bytes()
        for item in envelope.items
        if item.type == "attachment"
    }
    assert "environment" not in json.loads(files["context.json"])
    assert b"CARLA_ROOT" not in files["repro.sh"]


def test_a_send_that_fails_keeps_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, sent = _sending(tmp_path, monkeypatch, fail=True)
    assert report is not None and (report / "event.json").exists()
    assert not sent


def test_a_repro_script_with_a_newline_in_an_argument_is_a_script(
    tmp_path: Path,
) -> None:
    import shutil

    from autoware_carla_scenario import crash_report_settings

    argv = ["scenario", "scenario.note=a\nb", "x=it's"]
    command = crash_report_settings.repro_command(argv, None)
    script = tmp_path / "repro.sh"
    script.write_bytes(
        crash_report_settings.repro_script(
            argv, str(tmp_path), {"SCENARIO_NOTE": "one\ntwo"}, command
        )
    )
    sh = shutil.which("sh")
    assert sh is not None
    check = subprocess.run(
        [sh, "-n", str(script)], capture_output=True, text=True, check=False
    )
    assert check.returncode == 0, check.stderr
    # Run with a `scenario` that prints what it was given.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "scenario"
    fake.write_text('#!/bin/sh\nprintf "%s|" "$SCENARIO_NOTE" "$@"\n')
    fake.chmod(0o755)
    proc = subprocess.run(
        [sh, str(script), "extra"],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}"},
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == "one\ntwo|scenario.note=a\nb|x=it's|extra|"


def test_a_sent_repro_script_without_the_environment_is_written_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario import crash_report_settings

    monkeypatch.setenv("SCENARIO_NOTE", "first line\nsecond line")
    report, sent = _sending(tmp_path, monkeypatch)
    assert report is not None
    assert "second line" in (report / "repro.sh").read_text()
    (envelope,) = sent
    files = {
        item.headers["filename"]: item.get_bytes()
        for item in envelope.items
        if item.type == "attachment"
    }
    # Not a line left of the value that spans two.
    assert b"second line" not in files["repro.sh"]
    assert files["repro.sh"] == crash_report_settings.repro_script(
        ["scenario", "scenario.note=a\nb"],
        str(tmp_path),
        {},
        ["scenario", "scenario.note=a\nb"],
    )


# ---------------------------------------------------------------------------
# #2460: credentials, the environment repro.sh exports, a batch's directory,
# the environment pin and the map's commit
# ---------------------------------------------------------------------------

_TOKEN = "glpat-SECRET123"
_SOURCE = f"https://oauth2:{_TOKEN}@gitlab.example.org/o/r"


def _recorded_sends(sent: list[Any]) -> Any:
    from sentry_sdk.transport import Transport

    class Recorder(Transport):
        def capture_envelope(self, envelope: Any) -> None:
            sent.append(envelope)

    return Recorder()


def _raise_with(source: str) -> None:
    map_source = source  # noqa: F841 - the report keeps it, redacted
    raise ValueError(f"cannot read {source}")


@pytest.mark.parametrize("send_items", ["none", "all"])
def test_map_credentials_are_redacted_everywhere(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, send_items: str
) -> None:
    import sentry_sdk

    sent: list[Any] = []
    monkeypatch.setenv("SCENARIO_CRASH_REPORT_SEND_ITEMS", send_items)
    monkeypatch.setenv("SCENARIO_MAP", _SOURCE)
    argv = ["scenario", "scenario=demo", f"map.source={_SOURCE}"]
    with _installed(tmp_path, monkeypatch, argv):
        sentry_sdk.get_client().transport.upstream = _recorded_sends(sent)  # type: ignore[union-attr]
        logging.getLogger("demo").warning("cloning %s", _SOURCE)
        with crash_report.run_context(
            tmp_path / "run",
            overrides=argv[1:],
            config_yaml=f"map:\n  source: {_SOURCE}\n",
        ):
            try:
                _raise_with(_SOURCE)
            except ValueError as exc:
                report = crash_report.capture(exc)
    assert report is not None
    for path in report.iterdir():
        assert _TOKEN not in path.read_text(), path.name
    context = json.loads((report / "context.json").read_text())
    redacted = "https://oauth2:***@gitlab.example.org/o/r"
    assert context["argv"][-1] == f"map.source={redacted}"
    assert context["overrides"][-1] == f"map.source={redacted}"
    assert context["repro"][-1] == f"map.source={redacted}"
    assert context["environment"]["SCENARIO_MAP"] == redacted
    assert context["repro_redacted"] is True
    assert redacted in (report / "config.yaml").read_text()
    script = (report / "repro.sh").read_text()
    assert "Credentials in its URLs are redacted (***)" in script
    event = json.loads((report / "event.json").read_text())
    assert event["contexts"]["run"]["overrides"][-1] == f"map.source={redacted}"
    (envelope,) = sent
    assert _TOKEN not in json.dumps(envelope.get_event(), default=str)
    for item in envelope.items:
        assert _TOKEN.encode() not in item.get_bytes(), item.headers.get("filename")
    names = {item.headers.get("filename") for item in envelope.items}
    if send_items == "none":
        assert "repro.sh" not in names and "config.yaml" not in names


def test_a_report_without_credentials_says_nothing_of_them(reporter: Path) -> None:
    report = crash_report.capture(_caught())
    assert report is not None
    assert json.loads((report / "context.json").read_text())["repro_redacted"] is False
    assert "redacted" not in (report / "repro.sh").read_text()


def test_the_framework_s_own_variables_are_not_exported() -> None:
    from autoware_carla_scenario import crash_report_settings
    from autoware_carla_scenario.heavy_metrics import HEAVY_METRICS_DECIDED_ENV
    from autoware_carla_scenario.sweeper.isolation import SWEEPER_OWNS_RETRIES_ENV
    from autoware_carla_scenario.typecheck.mode import TYPECHECK_ENV

    assert set(crash_report_settings._FRAMEWORK_ENV_NAMES) == {
        HEAVY_METRICS_DECIDED_ENV,
        SWEEPER_OWNS_RETRIES_ENV,
    }
    assert TYPECHECK_ENV in crash_report_settings._SLURM_TASK_ENV_NAMES
    env = {
        "CARLA_ROOT": "/opt/carla",
        HEAVY_METRICS_DECIDED_ENV: "1",
        SWEEPER_OWNS_RETRIES_ENV: "1",
        TYPECHECK_ENV: "off",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    # The user's static check setting and GPUs, outside SLURM.
    assert crash_report_settings.repro_environment(env) == {
        "CARLA_ROOT": "/opt/carla",
        TYPECHECK_ENV: "off",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    # A SLURM task's: its worker's and SLURM's.
    assert crash_report_settings.repro_environment(
        {**env, "SLURM_JOB_ID": "7", "SLURM_PROCID": "0"}
    ) == {"CARLA_ROOT": "/opt/carla"}


def test_repro_sh_exports_the_environment_as_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario.sweeper.isolation import SWEEPER_OWNS_RETRIES_ENV
    from autoware_carla_scenario.typecheck.mode import TYPECHECK_ENV

    monkeypatch.delenv(SWEEPER_OWNS_RETRIES_ENV, raising=False)
    monkeypatch.delenv(TYPECHECK_ENV, raising=False)
    monkeypatch.setenv("CARLA_ROOT", "/opt/carla")
    monkeypatch.setenv("SLURM_JOB_ID", "7")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    with _installed(tmp_path, monkeypatch):
        # Set by the framework once the reporter is installed: a forked
        # sweeper case, a SLURM task's worker.
        monkeypatch.setenv(SWEEPER_OWNS_RETRIES_ENV, "1")
        monkeypatch.setenv(TYPECHECK_ENV, "off")
        report = crash_report.capture(_caught())
    assert report is not None
    environment = json.loads((report / "context.json").read_text())["environment"]
    assert environment["SLURM_JOB_ID"] == "7"
    assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert SWEEPER_OWNS_RETRIES_ENV not in environment
    assert TYPECHECK_ENV not in environment
    exports = [
        line
        for line in (report / "repro.sh").read_text().splitlines()
        if line.startswith("export ")
    ]
    assert "export CARLA_ROOT=/opt/carla" in exports
    assert not any(line.startswith("export SLURM_") for line in exports)
    for name in ("CUDA_VISIBLE_DEVICES", SWEEPER_OWNS_RETRIES_ENV, TYPECHECK_ENV):
        assert not any(line.startswith(f"export {name}=") for line in exports), name


def test_a_batch_s_repro_runs_into_a_new_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = [
        "scenario",
        "scenario=cut_in/*",
        "hydra.run.dir=outputs/nightly",
        "+hydra.sweep.dir=outputs/sweep",
        "seed=3",
    ]
    with _installed(tmp_path, monkeypatch, argv):
        report = crash_report.capture(_caught())
    assert report is not None
    script = (report / "repro.sh").read_text()
    assert script.splitlines()[-1] == "exec scenario 'scenario=cut_in/*' seed=3 \"$@\""
    # The command line as it was, in the comment.
    assert "hydra.run.dir=outputs/nightly" in script.splitlines()[2]


def test_a_report_names_the_environment_pin(
    reporter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario import environment

    class Env:
        id = "f" * 64
        by_name = {
            environment.FRAMEWORK: {
                "name": environment.FRAMEWORK,
                "version": "1.0",
                "source": {
                    "kind": "editable",
                    "path": "/src",
                    "commit": "c" * 40,
                    "dirty": True,
                },
            }
        }

        def scenario_package(self, scenario: Any) -> Any:
            return None

    monkeypatch.setattr(environment, "capture", lambda: Env())
    report = crash_report.capture(_caught())
    assert report is not None
    pin = json.loads((report / "context.json").read_text())["environment_pin"]
    assert pin == {
        "id": "f" * 64,
        "framework": {
            "name": environment.FRAMEWORK,
            "version": "1.0",
            "kind": "editable",
            "commit": "c" * 40,
            "dirty": True,
        },
        "scenario": None,
    }


def test_a_pin_that_cannot_be_read_leaves_the_report(
    reporter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoware_carla_scenario import environment

    def broken() -> Any:
        raise RuntimeError("no metadata")

    monkeypatch.setattr(environment, "capture", broken)
    report = crash_report.capture(_caught())
    assert report is not None
    assert json.loads((report / "context.json").read_text())["environment_pin"] is None


def test_the_noted_scenario_is_not_kept_alive(
    reporter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import gc
    import weakref

    from autoware_carla_scenario import environment

    class Scenario:
        pass

    seen: list[str] = []

    class Env:
        id = "f" * 64
        by_name: dict[str, Any] = {}

        def scenario_package(self, scenario: Any) -> Any:
            seen.append(type(scenario).__module__)
            return {"name": "pkg", "version": "1"}

    monkeypatch.setattr(environment, "capture", lambda: Env())
    scenario = Scenario()
    alive = weakref.ref(scenario)
    crash_report.note_run(scenario=scenario)
    del scenario
    gc.collect()
    assert alive() is None
    report = crash_report.capture(_caught())
    assert report is not None
    pin = json.loads((report / "context.json").read_text())["environment_pin"]
    assert pin["scenario"] == {"name": "pkg", "version": "1"}
    assert seen and set(seen) == {Scenario.__module__}


def _map_paths(uri: str, commit: str) -> Any:
    from types import SimpleNamespace

    from autoware_carla_scenario.maps.source import MapSource

    return SimpleNamespace(
        resolved=SimpleNamespace(source=MapSource.parse(uri), commit=commit)
    )


def test_a_case_s_repro_reads_the_map_at_the_commit_it_resolved_to(
    reporter: Path,
) -> None:
    commit = "a" * 40
    uri = f"git+{_SOURCE}@main#maps/T"
    run_dir = reporter / "run"
    # Noted before the batch's directory and its case's context: kept.
    crash_report.note_run(map_paths=_map_paths(uri, commit))
    crash_report.set_output_dir(reporter / "batch")
    with crash_report.run_context(
        run_dir, overrides=["scenario=demo", f"map.source={uri}"]
    ):
        report = crash_report.capture(_caught())
    assert report is not None
    context = json.loads((report / "context.json").read_text())
    redacted = "git+https://oauth2:***@gitlab.example.org/o/r"
    assert context["map"] == {
        "source": f"{redacted}@main#maps/T",
        "commit": commit,
        "pinned": True,
    }
    lines = (report / "repro.sh").read_text().splitlines()
    import shlex

    pinned = f"map.source='{redacted}@{commit}#maps/T'"
    assert lines[-1] == f'exec {shlex.join(["scenario", "scenario=demo", pinned])} "$@"'
    assert shlex.split(lines[-1])[3] == pinned
    assert any(f"pinned to commit {commit}" in line for line in lines)
    assert _TOKEN not in "\n".join(lines)


def test_a_pinned_map_source_is_named_with_its_commit(reporter: Path) -> None:
    commit = "b" * 40
    uri = f"git+https://huggingface.co/datasets/o/r@{commit}#T"
    with crash_report.run_context(reporter / "run", overrides=["scenario=demo"]):
        crash_report.note_run(map_paths=_map_paths(uri, commit))
        report = crash_report.capture(_caught())
    assert report is not None
    context = json.loads((report / "context.json").read_text())
    assert context["map"] == {"source": uri, "commit": commit, "pinned": False}
    script = (report / "repro.sh").read_text()
    assert script.splitlines()[-1] == 'exec scenario scenario=demo "$@"'
    assert f"# The map was read from {uri} at commit {commit}." in script
    # Outside the case, the process's context names no map.
    other = crash_report.capture(_caught())
    assert other is not None
    assert json.loads((other / "context.json").read_text())["map"] is None


def test_pin_map_source_replaces_the_case_s_map_source() -> None:
    from autoware_carla_scenario.crash_report_settings import pin_map_source

    assert pin_map_source(["scenario", "seed=1"], "u@c#p") == [
        "scenario",
        "seed=1",
        "map.source='u@c#p'",
    ]
    assert pin_map_source(
        ["scenario", "++map.source=x", "seed=1", "map.source=y"], "u"
    ) == ["scenario", "map.source='u'", "seed=1"]
    assert pin_map_source(["scenario"], "it's") == ["scenario", 'map.source="it\'s"']


def test_the_native_report_names_the_map_once_noted(reporter: Path) -> None:
    commit = "c" * 40
    uri = "git+https://huggingface.co/datasets/o/r@main#T"
    run_dir = reporter / "run"
    with crash_report.run_context(run_dir, overrides=["scenario=demo"]):
        (native,) = (run_dir / "crash_reports").iterdir()
        assert json.loads((native / "context.json").read_text())["map"] is None
        crash_report.note_run(map_paths=_map_paths(uri, commit))
        assert (
            json.loads((native / "context.json").read_text())["map"]["commit"] == commit
        )
        assert f"@{commit}#T" in (native / "repro.sh").read_text()


# ---------------------------------------------------------------------------
# #2616
# ---------------------------------------------------------------------------


def _raise_with_secrets() -> None:
    password = "hunter2-password"  # noqa: F841, S105 - the report filters it
    token = "hunter2-token"  # noqa: F841, S105
    secret = "hunter2-secret"  # noqa: F841, S105
    api_key = "hunter2-api-key"  # noqa: F841
    plain = 7  # noqa: F841 - the report keeps it
    inside = 8  # noqa: F841 - a name holding "sid" is no secret: kept
    try:
        _raise_with_a_secret()
    except KeyError as exc:
        raise ValueError("boom") from exc


def _raise_with_a_secret() -> None:
    session = "hunter2-session"  # noqa: F841 - the chained exception's frame
    raise KeyError("cause")


class _NoDataCollection:
    """A ClientConstructor of a sentry-sdk that takes no ``data_collection``
    (before 2.70): the ``include_local_variables`` path."""

    def __init__(self, include_local_variables: bool = True) -> None:
        pass


def _skip_without_include_local_variables() -> None:
    """sentry-sdk 3.x refuses ``include_local_variables``: that path is one of
    2.x only (CI runs this file against each major)."""
    if int(sentry_sdk.VERSION.split(".")[0]) >= 3:
        pytest.skip("sentry-sdk 3.x takes no include_local_variables")


@pytest.mark.parametrize("path", ["data_collection", "include_local_variables"])
def test_a_local_named_like_a_secret_is_filtered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    if path == "include_local_variables":
        _skip_without_include_local_variables()
        monkeypatch.setattr(crash_report, "ClientConstructor", _NoDataCollection)
    if path not in crash_report._locals_option(True):
        pytest.skip(f"the installed sentry-sdk takes no {path}")
    with _installed(tmp_path, monkeypatch):
        logging.getLogger("autoware_carla_scenario.test").warning(
            "logged", extra={"password": "hunter2-breadcrumb"}
        )
        try:
            _raise_with_secrets()
        except ValueError as exc:
            report = crash_report.capture(exc)
    assert report is not None
    event = json.loads((report / "event.json").read_text())
    values = event["exception"]["values"]
    frames = [f for v in values for f in v["stacktrace"]["frames"]]
    # In no frame's variables, of either exception (the source lines around
    # a frame show them), nor in a breadcrumb's data.
    assert "hunter2" not in json.dumps([f.get("vars") for f in frames])
    crumbs = event["breadcrumbs"]["values"]
    (crumb,) = [c for c in crumbs if c.get("message") == "logged"]
    assert crumb["data"]["password"] == "[Filtered]"
    by_function = {f["function"]: f for f in frames}
    frame = by_function["_raise_with_secrets"]
    for name in ("password", "token", "secret", "api_key"):
        assert "Filtered" in frame["vars"][name]
    assert frame["vars"]["plain"] == "7"
    assert frame["vars"]["inside"] == "8"
    assert "Filtered" in by_function["_raise_with_a_secret"]["vars"]["session"]


@pytest.mark.parametrize("path", ["data_collection", "include_local_variables"])
def test_without_locals_a_frame_has_no_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    if path == "include_local_variables":
        _skip_without_include_local_variables()
        monkeypatch.setattr(crash_report, "ClientConstructor", _NoDataCollection)
    monkeypatch.setenv(crash_report.ITEMS_ENV, "-locals")
    with _installed(tmp_path, monkeypatch):
        try:
            _raise_with_secrets()
        except ValueError as exc:
            report = crash_report.capture(exc)
    assert report is not None
    event = json.loads((report / "event.json").read_text())
    for frame in event["exception"]["values"][0]["stacktrace"]["frames"]:
        assert "vars" not in frame
    # -locals is all but locals.
    assert (report / "repro.sh").exists()


# ---------------------------------------------------------------------------
# #2725
# ---------------------------------------------------------------------------


@dataclass
class _ReprConfig:
    """Written by the SDK as its ``repr()``: it walks no dataclass."""

    token: str
    author: str


def _raise_with_secret_looking_names(cfg: dict[str, Any]) -> None:
    # Deeper than the SDK serializes (MAX_DATABAG_DEPTH): the repr() of the
    # innermost dict is the value.
    deep = {"a": {"b": {"c": {"d": {"password": "leak-deep", "n": "kept-n"}}}}}  # noqa: F841
    obj = _ReprConfig(token="leak-repr", author="kept-repr-author")  # noqa: F841
    github_token = "leak-github-token"  # noqa: F841, S105 - filtered
    db_password = "leak-db-password"  # noqa: F841, S105
    access_key = "leak-access-key"  # noqa: F841
    client_secret = "leak-client-secret"  # noqa: F841, S105
    token = "leak-token"  # noqa: F841, S105
    lane_key = "kept-lane-key"  # noqa: F841 - no "key" filter (#3968)
    author = "kept-author"  # noqa: F841 - "auth" only as the whole name
    raise RuntimeError("boom")


def _secret_looking_cfg() -> dict[str, Any]:
    return {
        "api_token": "leak-api-token",
        "password": "leak-cfg-password",
        "lane_key": "kept-cfg-lane-key",
        "nested": {"aws": {"secret_key": "leak-secret-key"}, "author": "kept-a"},
        "servers": [{"credential": "leak-credential", "host": "kept-host"}],
    }


def _check_secret_looking_names_filtered(event: dict[str, Any]) -> None:
    frames = [
        f for v in event["exception"]["values"] for f in v["stacktrace"]["frames"]
    ]
    (frame,) = [
        f for f in frames if f["function"] == "_raise_with_secret_looking_names"
    ]
    variables = frame["vars"]
    # Not a value marked leak- in any frame's variables (the caller holds cfg
    # too; the source lines around a frame show the literals).
    assert "leak-" not in json.dumps([f.get("vars") for f in frames])
    for name in ("github_token", "db_password", "access_key", "client_secret", "token"):
        assert variables[name] == "[Filtered]", name
    assert "kept-lane-key" in variables["lane_key"]
    assert "kept-author" in variables["author"]
    cfg = variables["cfg"]
    assert cfg["api_token"] == "[Filtered]"
    assert cfg["password"] == "[Filtered]"
    assert "kept-cfg-lane-key" in cfg["lane_key"]
    assert cfg["nested"]["aws"]["secret_key"] == "[Filtered]"
    assert "kept-a" in cfg["nested"]["author"]
    assert cfg["servers"][0]["credential"] == "[Filtered]"
    assert "kept-host" in cfg["servers"][0]["host"]
    # In the repr() texts, only the value of the secret-named pair.
    innermost = variables["deep"]["a"]["b"]["c"]["d"]
    assert isinstance(innermost, str)
    assert "'password': [Filtered]" in innermost and "kept-n" in innermost
    assert "token=[Filtered]" in variables["obj"]
    assert "author='kept-repr-author'" in variables["obj"]
    # The contexts: the run's overrides.
    overrides = event["contexts"]["run"]["overrides"]
    assert "db.password=[Filtered]" in overrides
    assert "seed=3" in overrides


def test_a_local_or_nested_key_holding_a_secret_word_is_filtered_written_and_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sentry_sdk.transport import Transport

    sent: list[Any] = []

    class Recorder(Transport):
        def capture_envelope(self, envelope: Any) -> None:
            sent.append(envelope)

    with _installed(tmp_path, monkeypatch):
        sentry_sdk.get_client().transport.upstream = Recorder()  # type: ignore[union-attr]
        with crash_report.run_context(
            tmp_path / "run",
            overrides=["db.password=leak-override", "seed=3"],
            config_yaml=(
                "db:\n  password: leak-config\n  host: kept-db-host\n"
                "lane_key: kept-config-lane-key\n"
            ),
        ):
            try:
                _raise_with_secret_looking_names(_secret_looking_cfg())
            except RuntimeError as exc:
                report = crash_report.capture(exc)
    assert report is not None
    _check_secret_looking_names_filtered(
        json.loads((report / "event.json").read_text())
    )
    config = (report / "config.yaml").read_text()
    assert "leak-config" not in config
    assert yaml.safe_load(config) == {
        "db": {"password": "[Filtered]", "host": "kept-db-host"},
        "lane_key": "kept-config-lane-key",
    }
    (envelope,) = sent
    event = envelope.get_event()
    assert event is not None
    _check_secret_looking_names_filtered(event)
    files = {
        item.headers["filename"]: item.get_bytes()
        for item in envelope.items
        if item.type == "attachment"
    }
    assert files["config.yaml"].decode() == config


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("{'password': 'x', 'n': 1}", "{'password': [Filtered], 'n': 1}"),
        (
            '{"api_token": "a\\"b", "lane_key": 3}',
            '{"api_token": [Filtered], "lane_key": 3}',
        ),
        ("{'secret': None}", "{'secret': [Filtered]}"),
        (
            "{'credentials': {'user': 'u'}, 'author': 'a'}",
            "{'credentials': [Filtered], 'author': 'a'}",
        ),
        ("Cfg(token='x', n=2)", "Cfg(token=[Filtered], n=2)"),
        ("Cfg(token=Inner(a='b, c'), lane_key=1)", "Cfg(token=[Filtered], lane_key=1)"),
        (
            "Namespace(db_password=12, author='a')",
            "Namespace(db_password=[Filtered], author='a')",
        ),
        ("'db.password=xyz'", "'db.password=[Filtered]'"),
        (
            "Cfg(lane_key='k', author='a', inside=1)",
            "Cfg(lane_key='k', author='a', inside=1)",
        ),
        ("a == token", "a == token"),
    ],
)
def test_a_secret_named_pair_in_a_repr_text_is_filtered(text: str, want: str) -> None:
    assert crash_report._scrub_text(text) == want


def test_secret_named_arguments_are_sent_filtered_and_written_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sentry_sdk.transport import Transport

    sent: list[Any] = []

    class Recorder(Transport):
        def capture_envelope(self, envelope: Any) -> None:
            sent.append(envelope)

    overrides = ["db.password=HUNTER2", "+api_token=TOK2", "seed=3"]
    with _installed(tmp_path, monkeypatch, ["scenario", *overrides]):
        sentry_sdk.get_client().transport.upstream = Recorder()  # type: ignore[union-attr]
        with crash_report.run_context(tmp_path / "run", overrides=overrides):
            report = crash_report.capture(_caught())
    assert report is not None
    # On disk: whole, to run the case again.
    written = (report / "repro.sh").read_text()
    assert "db.password=HUNTER2" in written and "+api_token=TOK2" in written
    assert "HUNTER2" in (report / "context.json").read_text()
    (envelope,) = sent
    for item in envelope.items:
        data = item.get_bytes()
        assert b"HUNTER2" not in data and b"TOK2" not in data, item.headers
    files = {
        item.headers["filename"]: item.get_bytes()
        for item in envelope.items
        if item.type == "attachment"
    }
    context = json.loads(files["context.json"])
    assert "db.password=[Filtered]" in context["overrides"]
    assert "+api_token=[Filtered]" in context["argv"]
    assert "seed=3" in context["repro"]
    script = files["repro.sh"].decode()
    assert "'db.password=[Filtered]'" in script and "seed=3" in script
    assert "put their values back" in script


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("db.password=x,y", "db.password=[Filtered]"),
        ("++api_token=x", "++api_token=[Filtered]"),
        ("~db.auth=x", "~db.auth=[Filtered]"),
        ("--token=x", "--token=[Filtered]"),
        ("map.lane_key=k", "map.lane_key=k"),
        ("author=a", "author=a"),
    ],
)
def test_a_secret_named_argument_is_filtered(text: str, want: str) -> None:
    assert crash_report._scrub_argument(text) == want


#: Dict- and list-valued Hydra overrides holding a secret-named key, and
#: what is sent of them: the key's value to the argument's end, what follows
#: it too -- no end of the value is read, which a value Hydra rejects, an
#: escape or a quote can put in the wrong place (#3102).
_HYDRA_DICT_OVERRIDES = [
    ("+db={user:root,password:hunter2}", "+db={user:root,password:[Filtered]"),
    ("db={user: root, password: hunter2}", "db={user: root, password: [Filtered]"),
    ("services=[{name:gh,token:ghp_SECRET}]", "services=[{name:gh,token:[Filtered]"),
    ("+db={password:p,user:root}", "+db={password:[Filtered]"),
    ("x=choice({password:a},{password:b})", "x=choice({password:[Filtered]"),
    ("+x=[{password:a},plain]", "+x=[{password:[Filtered]"),
    ("db={a:[1,{token:x,y:[2,3]}],user:me}", "db={a:[1,{token:[Filtered]"),
    ("db={password: correct horse battery, user: root}", "db={password: [Filtered]"),
    ("db={password:'a,b',user:root}", "db={password:[Filtered]"),
    ("db={password:https://u:p@h/x}", "db={password:[Filtered]"),
    # Hydra's escapes and interpolations: never read, so never misread.
    (r"+db={password:abc\,def,user:root}", "+db={password:[Filtered]"),
    # Hydra reads `password\\` as the key: ended before its escaped `:` too.
    (r"+db={password\\:SECRET}", r"+db={password\\:[Filtered]"),
    (r"+db={password:p\}ss,user:root}", "+db={password:[Filtered]"),
    ("+db={password:${x)y,SECRET}}", "+db={password:[Filtered]"),
    (r"+db={password:\${x]y,SECRET},user:me}", "+db={password:[Filtered]"),
    (r"+db={password:a\\${x)y,SECRET}}", "+db={password:[Filtered]"),
    ("+db={password://SECRET}", "+db={password:[Filtered]"),
    # Any key Hydra's `dictKey` takes, a part of it named like a secret.
    ("+db={db.auth:x,user:y}", "+db={db.auth:[Filtered]"),
    ("+db={db.session:x,user:y}", "+db={db.session:[Filtered]"),
    ("+db={2fa_token:SECRET}", "+db={2fa_token:[Filtered]"),
    ("{user:x,1password:SECRET}", "{user:x,1password:[Filtered]"),
    ("+db={aws/secret_key:SECRET}", "+db={aws/secret_key:[Filtered]"),
    ("{$password:SECRET}", "{$password:[Filtered]"),
    ("{api+token:SECRET}", "{api+token:[Filtered]"),
    ("{db password:SECRET}", "{db password:[Filtered]"),
    (r"{x\ password:SECRET}", r"{x\ password:[Filtered]"),
    ("{x auth:SECRET,user:y}", "{x auth:[Filtered]"),
    (r"+db={\(token:SECRET}", r"+db={\(token:[Filtered]"),
    (r"+db={a\}token:SECRET}", r"+db={a\}token:[Filtered]"),
    (r"+db={my_token\):SECRET}", r"+db={my_token\):[Filtered]"),
    (r"+db={token\,:SECRET}", r"+db={token\,:[Filtered]"),
    (r"+db={x:1,\(password:SECRET}", r"+db={x:1,\(password:[Filtered]"),
    (r"+db={a\\\(password:SECRET}", r"+db={a\\\(password:[Filtered]"),
    (r"+db={a\,connect.sid:SECRET}", r"+db={a\,connect.sid:[Filtered]"),
    # Overrides Hydra rejects: their value may hold what would end it.
    ("+db={user:root,password: my,pass}", "+db={user:root,password: [Filtered]"),
    ("+db={user:root,password:my,pass}", "+db={user:root,password:[Filtered]"),
    ("+db={password:a 'b,c'}", "+db={password:[Filtered]"),
    ("+db={password:a)b,c}", "+db={password:[Filtered]"),
    ("-p={token: a b, c}", "-p={token: [Filtered]"),
    ("--msg=user:bob,password: pa ss}word", "--msg=user:bob,password: [Filtered]"),
    (r"+db={password:ab\\,token:'x,k:SEKRIT'}", "+db={password:[Filtered]"),
    (
        r"+db={password: C:\\temp\\, api_key: 'k3y},SEKRIT'}",
        "+db={password: [Filtered]",
    ),
    ("+db={password: Xy7}]q9QQ,user: root}", "+db={password: [Filtered]"),
    ("+db={password: ab}}cdQQ", "+db={password: [Filtered]"),
    ("services=[{name: gh, token: abc}]]QQ", "services=[{name: gh, token: [Filtered]"),
    ("x {token:{password: a}b, c: QQ}", "x {token:[Filtered]"),
]

#: Text a Hydra dict's unquoted key leaves as it is: no secret name, a URL,
#: a port, a time, JSON (#3102).
_KEPT_HYDRA_TEXT = [
    "url=https://x/{a,b}",
    "{host:example.com:8080}",
    "db={host:example.com:8080,user:root}",
    "map={lane_key:k,author:a}",
    "at 12:30:45, done",
    '{"overrides": ["seed=3"], "host": "example.com:8080"}',
]


@pytest.mark.parametrize(("override", "want"), _HYDRA_DICT_OVERRIDES)
def test_a_secret_key_of_a_dict_valued_override_is_filtered_to_the_end(
    override: str, want: str
) -> None:
    assert crash_report._scrub_argument(override) == want
    context = crash_report._scrubbed_context(
        {"argv": ["run", override], "repro": ["run", override], "overrides": [override]}
    )
    assert context["argv"] == context["repro"] == ["run", want]
    assert context["overrides"] == [want]
    assert context["repro_filtered"] is True
    event: dict[str, Any] = {"extra": {"sys.argv": ["run", override]}}
    crash_report._scrub_event(event)
    assert event["extra"]["sys.argv"] == ["run", want]
    # The log: to the line's end.
    logged = crash_report._scrub_log_text("Overrides: " + override + " seed=3")
    assert logged.startswith("Overrides: " + want)
    assert logged.endswith("[Filtered]")


@pytest.mark.parametrize("text", _KEPT_HYDRA_TEXT)
def test_a_dict_valued_override_without_a_secret_is_kept(text: str) -> None:
    assert crash_report._scrub_argument(text) == text
    assert crash_report._scrub_text(text) == text
    assert crash_report._scrub_log_text(text) == text


@pytest.mark.parametrize(
    ("override", "leaked"),
    [
        (r"+db={user:root,password:abc\,LEAK}", "LEAK"),
        (r"+db={user:root,password:abc\}LEAK}", "LEAK"),
        ("+db={\tpassword\t:\tLEAK\t}", "LEAK"),
        ("+db={\tauth\t:\tLEAK\t}", "LEAK"),
        (r"+db={\(token:LEAK}", "LEAK"),
        (r"+db={password:\${x)y,LEAK}}", "LEAK"),
        ("+db={user:root,password: my,LEAK}", "LEAK"),
        (r"+db={password: C:\\temp\\, api_key: 'k3y},LEAK'}", "LEAK"),
    ],
)
def test_a_dict_valued_override_in_a_repr_or_an_exception_is_sent_filtered(
    override: str, leaked: str
) -> None:
    """A repr() writes Hydra's `\\,` as `\\\\,`, a tab as `\\t`, an escaped key
    `\\(` as `\\\\(` (#3102)."""
    for text in (override, str(["run", override])):
        event: dict[str, Any] = {
            "extra": {"argv": text, "sys.argv": ["run", text]},
            "exception": {"values": [{"value": "bad override " + text}]},
        }
        crash_report._scrub_event(event)
        assert leaked not in json.dumps(event)
        assert leaked not in crash_report._scrub_log_text(text)
        assert leaked not in crash_report._scrub_argument(text)


@pytest.mark.parametrize(
    ("override", "want"),
    [
        (
            "+tls={private_key:'-----BEGIN KEY-----\nMIIEvQIBADANBg\n"
            "-----END KEY-----',port:443}",
            "+tls={private_key:[Filtered]",
        ),
        ('+db={password:"line1\nSECRET"}', "+db={password:[Filtered]"),
        ("+db={password:'a\r\nSECRET',u:1}", "+db={password:[Filtered]"),
        ("+db={password:${x\nSECRET}}", "+db={password:[Filtered]"),
        ("+db={password:my\npass word,x}", "+db={password:[Filtered]"),
    ],
)
def test_a_dict_valued_override_s_value_runs_to_the_argument_s_end(
    override: str, want: str
) -> None:
    """An argument's value can hold a line break, a key's PEM: it is
    filtered to the argument's end, not the line's (#3102)."""
    assert crash_report._scrub_argument(override) == want
    context = crash_report._scrubbed_context({"overrides": [override]})
    assert context["overrides"] == [want]
    event: dict[str, Any] = {"extra": {"sys.argv": ["run", override]}}
    crash_report._scrub_event(event)
    assert event["extra"]["sys.argv"] == ["run", want]


@pytest.mark.parametrize(
    ("text", "want"),
    [
        # In the log, to the line's end, the lines after it kept.
        (
            "WARN got 3, token: [can't parse]\nline2 ok\nline3 ok",
            "WARN got 3, token: [Filtered]\nline2 ok\nline3 ok",
        ),
        ("cfg {a: 1, secret: (don't)}\nline2", "cfg {a: 1, secret: [Filtered]\nline2"),
        ("x,password:${x'y}\nline2", "x,password:[Filtered]\nline2"),
        ("{a:1,token:x}\n{b:2}", "{a:1,token:[Filtered]\n{b:2}"),
        ("ws://x,token://y", "ws://x,token:[Filtered]"),
        # A logged `name: value` runs to the line's end, as before.
        (
            "login {user: root, password: p,ss9}",
            "login {user: root, password: [Filtered]",
        ),
        ("creds: {password: s3cr]et9]}", "creds: {password: [Filtered]"),
        ("[user: root, password: p,ss9]", "[user: root, password: [Filtered]"),
        ("{password: a'b, c9'}", "{password: [Filtered]"),
        ("Template { x ,password: abc, def", "Template { x ,password: [Filtered]"),
    ],
)
def test_a_secret_key_of_the_log_is_filtered_to_the_line_s_end(
    text: str, want: str
) -> None:
    assert crash_report._scrub_log_text(text) == want


@pytest.mark.parametrize(
    "text",
    [
        json.dumps({"overrides": ['+db={password:"a,SECRET"}']}),
        json.dumps({"overrides": ['+db={password:"a b}SECRET"}']}),
        json.dumps({"overrides": ['+db={password:"x\\"y,SECRET"}']}),
        str(['+db={password:\'a",SECRET\',x:"y"}']),
        str(["+db={\\(token:SECRET}"]),
    ],
)
def test_a_quoted_dict_valued_override_is_filtered(text: str) -> None:
    """A JSON dump or a repr() of an override: its quotes escaped (#3102)."""
    assert "SECRET" not in crash_report._scrub_log_text("got " + text)
    event: dict[str, Any] = {"extra": {"local": text}}
    crash_report._scrub_event(event)
    assert "SECRET" not in event["extra"]["local"]


@pytest.mark.parametrize(
    "text",
    [
        "'token\\t: S1 {password:S2}'",
        "'auth: \\nS1, {cookie: S2}\n'",
        "u'x_token : \\nS0Q, cookie\\t: S1Q\\n'",
        "b'token: \\nS0Q {password: 'a\\nS1Q}\\n",
        "b'api_key=a S0Q {a:[1,{auth:S1Q}]}'",
        "bytearray(b'api_key=a S0Q\\n{x:1,token:S1Q}\\n')",
    ],
)
def test_a_literal_an_argument_s_filter_cuts_short_loses_no_less(text: str) -> None:
    """An argument that looks like a literal's repr() and that the argument's
    filter cuts short: read as if closed, and as it is, in the event's
    sys.argv and its run's overrides -- never keeping what it lost whole
    (#3102)."""
    event: dict[str, Any] = {
        "extra": {"sys.argv": ["run", text]},
        "contexts": {"run": {"overrides": crash_report._scrubbed_arguments([text])}},
    }
    crash_report._scrub_event(event)
    for sent in (
        event["extra"]["sys.argv"][1],
        event["contexts"]["run"]["overrides"][0],
    ):
        assert "[Filtered]" in sent
        for secret in ("S0", "S1", "S2"):
            assert secret not in sent, sent


def test_hydra_keys_are_found_in_linear_time_and_memory() -> None:
    """A key is read once, not again from each `,` inside it (`\\,`), and
    no list as long as the text is kept (#3102)."""
    import time
    import tracemalloc

    for text in (
        ",token: " * 100_000,
        "{" + "\\," * 400_000 + ":x",
        "{" + "\\(" * 400_000 + "token:x",
        "," + "\\(" * 400_000,
        "{a:1," * 160_000,
        "{" + "a\\\\:" * 200_000,
    ):
        start = time.monotonic()
        crash_report._scrub_text(text)
        crash_report._scrub_argument(text)
        assert time.monotonic() - start < 5.0
    text = "{token:x}\n" + "{a:1,b:2}\n" * 100_000
    tracemalloc.start()
    crash_report._scrub_text(text)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 4 * len(text)


def test_secret_named_pairs_of_the_log_are_sent_filtered_and_written_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sentry_sdk.transport import Transport

    sent: list[Any] = []

    class Recorder(Transport):
        def capture_envelope(self, envelope: Any) -> None:
            sent.append(envelope)

    with _installed(tmp_path, monkeypatch):
        sentry_sdk.get_client().transport.upstream = Recorder()  # type: ignore[union-attr]
        log = logging.getLogger("autoware_carla_scenario.test")
        log.warning("  sweep case  : %s", "db.password=HUNTER3 seed=3")
        log.warning("password: HUNTER4")
        log.warning("lane_key: kept-lane author: kept-author")
        report = crash_report.capture(_caught())
    assert report is not None
    written = (report / "log.txt").read_text()
    assert "db.password=HUNTER3" in written and "password: HUNTER4" in written
    (envelope,) = sent
    for item in envelope.items:
        data = item.get_bytes()
        assert b"HUNTER3" not in data and b"HUNTER4" not in data, item.headers
    files = {
        item.headers["filename"]: item.get_bytes().decode()
        for item in envelope.items
        if item.type == "attachment"
    }
    assert "db.password=[Filtered] seed=3" in files["log.txt"]
    assert "password: [Filtered]" in files["log.txt"]
    assert "lane_key: kept-lane author: kept-author" in files["log.txt"]
    event = envelope.get_event()
    messages = [c.get("message") for c in event["breadcrumbs"]["values"]]
    assert "password: [Filtered]" in messages


_TOKEN_SECRET = "S3CR3T" * 300
_PEM_BODY = "".join(f"{'S3CR3T' * 10}QUJD{i:02d}\n" for i in range(30))
#: A secret longer than the size limit, cut in its middle: written
#: then sent with each ``log.txt`` and ``traceback.txt`` (#3945).
_CUT_SECRETS = {
    "token": f"overrides db.password={_TOKEN_SECRET} seed=1",
    "pem": (
        "tls private_key: '-----BEGIN RSA PRIVATE KEY-----\n"
        f"{_PEM_BODY}-----END RSA PRIVATE KEY-----'"
    ),
}


@pytest.mark.parametrize("shape", sorted(_CUT_SECRETS))
@pytest.mark.parametrize("filename", ["log.txt", "traceback.txt"])
def test_a_secret_cut_by_the_size_limit_is_sent_filtered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str, shape: str
) -> None:
    """The sent file is scrubbed whole, then cut: cut first, it would start
    in the middle of the secret, its name cut off (#3945)."""
    limit = 1024
    text = _CUT_SECRETS[shape] + "\n" + "".join(f"filler {i}\n" for i in range(8))
    assert "S3CR3T" not in crash_report._scrub_log_text(text)
    monkeypatch.setenv("SCENARIO_CRASH_REPORT_MAX_FILE_SIZE", str(limit))
    sent: list[Any] = []
    with _installed(tmp_path, monkeypatch):
        sentry_sdk.get_client().transport.upstream = _recorded_sends(sent)  # type: ignore[union-attr]
        if filename == "log.txt":
            logging.getLogger("autoware_carla_scenario.test").warning("%s", text)
            report = crash_report.capture(_caught())
        else:
            report = crash_report.capture(_caught(text))
    assert report is not None
    # Written: cut in the middle of the secret, which it keeps (#2725).
    written = (report / filename).read_text()
    assert len(written.encode()) <= limit
    assert "bytes cut" in written and "S3CR3TS3CR3T" in written
    assert "password=" not in written and "BEGIN" not in written
    (envelope,) = sent
    files = {
        item.headers["filename"]: item.get_bytes().decode()
        for item in envelope.items
        if item.type == "attachment"
    }
    data = files[filename]
    assert "S3CR3T" not in data, data
    assert "END RSA" not in data
    assert len(data.encode()) <= limit
    assert "filler 7" in data


def test_an_unclosed_quoted_value_does_not_eat_the_next_pair() -> None:
    assert (
        crash_report._scrub_text("{'token': 'unclosed, 'x': 1}")
        == "{'token': [Filtered], 'x': 1}"
    )


@pytest.mark.parametrize(
    "pair", ["'password': 'a, ", "password='a, ", "'password': \"a, 'token': 'b, "]
)
def test_many_unclosed_quoted_values_are_scrubbed_in_linear_time(pair: str) -> None:
    """Each unclosed quoted value no longer scans again to the text's end:
    the time grew with the square of the length, 17 s for 100k characters
    (#3103).  Four times the text takes about four times as long now, and
    sixteen times as long before; the bound leaves room for a slow runner."""
    import time

    def seconds(text: str) -> float:
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_text(text)
            crash_report._scrub_log_text(text)
            best = min(best, time.perf_counter() - start)
        return best

    small = pair * (20_000 // len(pair))
    large = pair * (80_000 // len(pair))
    assert seconds(large) < max(10 * seconds(small), 0.5)
    scrubbed = crash_report._scrub_text(small)
    assert "'a" not in scrubbed and "'b" not in scrubbed and '"a' not in scrubbed
    assert scrubbed.count("[Filtered]") == small.count(": ") + small.count("=")


#: A PEM key, the secret value that spans lines (#3105).
_PEM = "-----BEGIN KEY-----\nMIIEpSECRETBODY\n-----END KEY-----"

#: A base64 token wrapped over lines.
_BASE64 = "c2VjcmV0SECRETdG9r\n  ZW4gYm9keSBsaW5l\nEND+KEY/w=="


@pytest.mark.parametrize(
    ("logged", "kept"),
    [
        # A Hydra dict key's quoted value: arguments filtered it whole.
        (f"overrides: +db={{user:root,private_key:'{_PEM}'}}", "overrides: +db={user:root,private_key:[Filtered]"),
        (f'run +db={{port:1,password:"{_PEM}"}}', "run +db={port:1,password:[Filtered]"),
        (f"run +db={{password:[x,'{_PEM}']}}", "run +db={password:[Filtered]"),
        # An override quoted as shlex.join writes it, and a `name: '...'`.
        (f"argv: run 'db.password={_PEM}'", "argv: run 'db.password=[Filtered]"),
        (f"private_key: '{_PEM}'", "private_key: [Filtered]"),
        # A base64 token wrapped over lines.
        (f'api_token: "{_BASE64}",', "api_token: [Filtered]"),
        (f"+cloud={{api_token:'{_BASE64}'}}", "+cloud={api_token:[Filtered]"),
    ],
)  # fmt: skip
def test_a_secret_value_that_spans_lines_is_filtered_to_its_closing_quote(
    logged: str, kept: str
) -> None:
    """A secret-named value that opens a quote on one line and closes it on
    a later one (a PEM key) sent its later lines (#3105); the lines after
    the one it closes on are kept."""
    text = f"start\n{logged}\nnext line, don't drop\n"
    scrubbed = crash_report._scrub_log_text(text)
    assert "SECRET" not in scrubbed and "END KEY" not in scrubbed, scrubbed
    assert scrubbed == f"start\n{kept}\nnext line, don't drop\n"
    # A string frame local, read back to its lines, alike.
    local = crash_report._scrub_string(repr(text))
    assert "SECRET" not in local and "END KEY" not in local, local
    assert local == repr(scrubbed)


def test_a_quote_never_closed_keeps_the_lines_after_its_own() -> None:
    """With no closing quote the value ends with its line, as before (#3105)."""
    text = "+db={password:'abc\nnext: line\nlast line\n"
    assert crash_report._scrub_log_text(text) == (
        "+db={password:[Filtered]\nnext: line\nlast line\n"
    )
    assert crash_report._scrub_log_text("token: 'a\nb\n") == "token: [Filtered]\nb\n"


#: Log lines a secret value left open on its line ran on over, to an
#: unrelated quote (#3105): each holds one.
_QUOTED_LOG_LINES = [
    "    cmd = ' '.join(args)",
    "    row = ','.join(fields)",
    "INFO wiping the users' data",
    "INFO split on ','",
    "INFO greeted Bob' ok",
    "INFO quoted ' here",
    "    print(a, sep=',')",
]


@pytest.mark.parametrize(
    ("first", "kept"),
    [
        ("INFO overrides: token: 'abc", "INFO overrides: token: [Filtered]"),
        ('session: "abc', "session: [Filtered]"),
        ("+db={password:'abc", "+db={password:[Filtered]"),
        ("+db={password:'p',comment:'it", "+db={password:[Filtered]"),
        ("run 'db.password=abc", "run 'db.password=[Filtered]"),
    ],
)
@pytest.mark.parametrize("quoted", _QUOTED_LOG_LINES)
def test_an_unrelated_later_quote_does_not_continue_a_secret_value(
    first: str, kept: str, quoted: str
) -> None:
    """A secret value goes on only over the lines of a key or token: one
    left open on its line ran on to any later quote, an opening one among
    them (`' '.join`), and the log lines and traceback frames between were
    lost (#3105).  These keep every line master kept."""
    rest = (
        "".join(f"INFO step {i} ok\n" for i in range(2000))
        + "Traceback (most recent call last):\n"
        + '  File "run.py", line 10, in launch\n'
        + f"{quoted}\nRuntimeError: launch failed\n"
    )
    scrubbed = crash_report._scrub_log_text(f"{first}\n{rest}")
    assert scrubbed == f"{kept}\n{rest}"
    # A key line alone, then a quoted log line, does not close it either.
    text = f"{first}\nQUJDREVG\n{quoted}\nafter\n"
    assert crash_report._scrub_log_text(text) == f"{kept}\nQUJDREVG\n{quoted}\nafter\n"


def test_a_secret_value_goes_on_over_200_lines_at_most() -> None:
    """The lines a value goes on over are capped (#3105)."""
    body = "QUJD\n" * 199
    assert crash_report._scrub_log_text(f"token: 'x\n{body}QUJD'\nafter") == (
        "token: [Filtered]\nafter"
    )
    body = "QUJD\n" * 200
    assert crash_report._scrub_log_text(f"token: 'x\n{body}QUJD'\nafter") == (
        f"token: [Filtered]\n{body}QUJD'\nafter"
    )


@pytest.mark.parametrize("blank", [" ", "\t", " \t"])
def test_a_long_blank_line_after_an_open_secret_is_read_in_linear_time(
    blank: str,
) -> None:
    """The line after a secret value left open is matched against the key
    line shape (#3105): a long run of blanks there takes linear time, not
    one try per way to split the blanks (about 18 s for 80k blanks)."""
    import time

    run = blank * (200_000 // len(blank))
    text = f"INFO overrides: token: 'abc\n{run}!\nafter"
    start = time.perf_counter()
    scrubbed = crash_report._scrub_log_text(text)
    assert time.perf_counter() - start < 2.0
    assert scrubbed == f"INFO overrides: token: [Filtered]\n{run}!\nafter"


_PEM = (
    "-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\nabcd+/==\n"
    "-----END RSA PRIVATE KEY-----"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A dict override with another key after the secret one.
        (
            "overrides: +db={private_key:'" + _PEM + "',user:root}\nafter",
            "overrides: +db={private_key:[Filtered]\n,user:root}\nafter",
        ),
        # Another override after it on the line.
        (
            "overrides: +db={private_key:'" + _PEM + "'} x=1\nafter",
            "overrides: +db={private_key:[Filtered]\n} x=1\nafter",
        ),
        # As shlex.join writes it, not the last argument.
        (
            "overrides: " + shlex.join(["db.private_key=" + _PEM, "x=1"]),
            "overrides: 'db.private_key=[Filtered]\n x=1",
        ),
        # A dict override as shlex.join writes it: its ' as '"'"'.
        (
            "overrides: " + shlex.join(["+db={private_key:'" + _PEM + "'}", "x=1"]),
            "overrides: '+db={private_key:[Filtered]\n\"'\"'}' x=1",
        ),
        # Prose after the closing quote.
        (
            "private_key: 'abc\nSECRETLINE' trailing words\nafter",
            "private_key: [Filtered]\n trailing words\nafter",
        ),
        # A second secret opened on the line the first closes on.
        (
            "x={password:'a\nAAAA',token:'c\nBBBB'}\nafter",
            "x={password:[Filtered]\n,token:[Filtered]\nafter",
        ),
        (
            "private_key: 'abc\nAAAA' token: 'c\nBBBB'\nafter",
            "private_key: [Filtered]\n token: [Filtered]\nafter",
        ),
        # Not closed: an apostrophe a word goes on after.
        (
            "password: 'foo\nbar's thing\nafter",
            "password: [Filtered]\nbar's thing\nafter",
        ),
    ],
)
def test_a_secret_value_closed_before_more_text_is_left_out_to_its_quote(
    text: str, expected: str
) -> None:
    """A secret value that goes on over lines closes on a line with more
    after its quote (#3105): the value is left out up to its quote, and the
    rest of that line is kept and scrubbed in turn."""
    assert crash_report._scrub_log_text(text) == expected


_KEY = "-----BEGIN K-----\nSEKRIT1\nSEKRIT2\n-----END K-----"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "+db={private_key:'x',token:'" + _KEY + "'}\nlater",
            "+db={private_key:[Filtered]\nlater",
        ),
        (
            "+db={private_key:x,token:'" + _KEY + "'}\nlater",
            "+db={private_key:[Filtered]\nlater",
        ),
        (
            "+db={password:x} +db2={token:'" + _KEY + "'}\nlater",
            "+db={password:[Filtered]\nlater",
        ),
        (
            "db.password=x 'api.token=" + _KEY + "'\nlater",
            "db.password=[Filtered]\nlater",
        ),
        ("password: x token: '" + _KEY + "'\nlater", "password: [Filtered]\nlater"),
        (
            "db.password=foo private_key: '" + _KEY + "'\nlater",
            "db.password=[Filtered]\nlater",
        ),
        # A name: value as shlex.join writes it: its ' as '"'"'.
        (
            shlex.join(["run", "private_key: '" + _KEY + "'"]) + "\nlater",
            "run 'private_key: [Filtered]\n\"'\"''\nlater",
        ),
    ],
)
def test_a_secret_value_that_is_not_the_first_on_its_line_goes_on(
    text: str, expected: str
) -> None:
    """A secret value filtered to the end of its line drops the rest of the
    line, so a quote left open anywhere in that rest -- by a later secret
    on the line -- goes on over the key lines after it as well (#3105)."""
    assert crash_report._scrub_log_text(text) == expected
    assert crash_report._scrub_string(text) == expected


_ARMOURED = (
    "-----BEGIN RSA PRIVATE KEY-----\nMIIBSECRET1+/abcd\n"
    "-----END RSA PRIVATE KEY-----'"
)


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        # The secret's own ' as '"'"', then the line's end or a blank.
        (
            "user=bob password='\n" + _ARMOURED,
            "INFO run prog 'user=bob password=[Filtered]\n\"'\"'' x=1\nKEEP",
        ),
        (
            "user=bob password=' " + _ARMOURED,
            "INFO run prog 'user=bob password=[Filtered]\n\"'\"'' x=1\nKEEP",
        ),
        # A ' inside the secret, as '"'"' inside the quoted argument.
        (
            "db.password=ab'cd\nMIIBSECRET1+/==\nQQSECRET2==",
            "INFO run prog 'db.password=[Filtered]\n x=1\nKEEP",
        ),
    ],
)
def test_a_shell_quoted_secret_value_goes_on_to_its_quote(
    argument: str, expected: str
) -> None:
    """A secret value in an argument quoted as shlex.join writes it, its
    ``'`` as ``'"'"'``, goes on over the key lines after it (#3105)."""
    text = "INFO run " + shlex.join(["prog", argument, "x=1"]) + "\nKEEP"
    assert crash_report._scrub_log_text(text) == expected
    assert crash_report._scrub_string(text) == expected
    assert crash_report._scrub_string(repr(text)) == repr(expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A secret name= on the line a value would close on: not a key line.
        (
            "+db={private_key:'AAAA\ntoken=SECRETA' SECRETB tail\nafter",
            "+db={private_key:[Filtered]\ntoken=[Filtered]\nafter",
        ),
        # A shell's '"'"' is of the value on its own line too (#4012): it
        # runs on to the quote after it.  Read as before #4012 as well -- to
        # the '"'"' and then the `private_key: ` after it to the line's
        # end -- and filtered as either reading does, so never less.
        (
            "'db.password=abc'\"'\"'private_key: 'SECRETB",
            "'db.password=[Filtered]",
        ),
        # A shell's '"'"' inside a "-quoted value is one '.
        (
            shlex.join(["run", '+db={private_key:"it\'s\nKEY1\nKEY2"}']) + "\nafter",
            "run '+db={private_key:[Filtered]\n}'\nafter",
        ),
        (
            shlex.join(["run", 'private_key: "it\'s\nKEY1"']) + "\nafter",
            "run 'private_key: [Filtered]\n'\nafter",
        ),
    ],
)
def test_a_secret_value_goes_on_only_over_key_lines(text: str, expected: str) -> None:
    """A secret value goes on over lines of a key only, and to a quote
    read as a shell writes it (#3105)."""
    assert crash_report._scrub_log_text(text) == expected
    assert "SECRET" not in crash_report._scrub_string(text)
    assert "KEY" not in crash_report._scrub_string(text)


@pytest.mark.parametrize(
    "argument",
    [
        '+db={private_key:"' + _PEM + '"}',
        "+db={private_key:'" + _PEM + "'}",
    ],
)
def test_a_later_shell_quoted_secret_key_on_the_line_goes_on(argument: str) -> None:
    """A secret key's value inside the rest of a line another secret's is
    filtered to leaves its quote open at the line's end (#3105)."""
    text = "Command: " + shlex.join(["+db={token:x}", argument]) + "\nnext ok"
    for scrubbed in (
        crash_report._scrub_log_text(text),
        crash_report._scrub_string(text),
    ):
        assert scrubbed.startswith("Command: '+db={token:[Filtered]\n")
        assert "MIIE" not in scrubbed
        assert "abcd" not in scrubbed
        assert scrubbed.endswith("}'\nnext ok")


def test_a_shell_quoted_escaped_quote_does_not_close_a_secret_value() -> None:
    """A Hydra ``\\'`` in a shell-quoted argument is ``\\'"'"'`` (#3105)."""
    text = "Command: " + shlex.join(["+db={password:'it\\'s " + _PEM + "'}"])
    scrubbed = crash_report._scrub_log_text(text + "\nnext ok")
    assert scrubbed == "Command: '+db={password:[Filtered]\n\"'\"'}'\nnext ok"


def test_many_shell_quoted_secret_values_on_a_line_are_read_in_linear_time() -> None:
    """Each line is searched once for its end and read once for a quote a
    shell-quoted value leaves open (#3105)."""
    import time

    quote = "'\"'\"'"

    def seconds(count: int) -> float:
        text = ("password=" + quote + "x" + quote + " ") * count + "\nAAAA\n"
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_log_text(text)
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(5_000)
    assert seconds(40_000) < max(16 * small, 0.5)


def test_a_value_many_strings_deep_is_read_in_linear_time() -> None:
    """A value opened by a quote after a long run of ``\\`` (many strings
    deep) is read in linear time: no quote after it is checked against a
    pattern as long as that run (#4012).  The quotes stay as many and only
    the run grows (128 times): its cost alone, not the quotes', is
    measured -- about 1.5 times as long read in linear time, 7 to 9 times
    when each quote is checked against the run."""
    import time

    def seconds(depth: int, quotes: int) -> float:
        text = "x '" + "\\" * (2**depth - 1) + "'db.password=x\\'" + "a'" * quotes
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_log_text(text)
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(10, 65_536)
    assert seconds(17, 65_536) < 4 * small


_ESCAPED_SECRET = "hunter2'and\"TAILSECRET"


def test_an_escaped_quote_in_a_logged_list_of_overrides_does_not_close_it() -> None:
    """A batch logs its extra overrides as a list's ``repr()``, which
    writes a secret holding both quotes with ``\\'``: the value runs on to
    its closing quote, and the next override is kept (#4012)."""
    overrides = ["+db.password=" + _ESCAPED_SECRET, "server.port=2000"]
    text = (
        f"INFO run: Batch execution plan: 2 scenario(s)  (extra overrides: {overrides})"
    )
    expected = (
        "INFO run: Batch execution plan: 2 scenario(s)  (extra overrides: "
        "['+db.password=[Filtered]', 'server.port=2000'])"
    )
    assert crash_report._sent_log_text(text.encode(), None).decode() == expected
    assert crash_report._scrub_string(text) == expected
    assert crash_report._scrub_string(repr(text)) == repr(expected)


def test_an_escaped_quote_in_json_does_not_close_a_secret_value() -> None:
    """JSON writes a ``"`` as ``\\"`` (#4012)."""
    text = json.dumps({"overrides": ['db.password=hunter2"TAILSECRET', "x=1"]})
    expected = '{"overrides": ["db.password=[Filtered]", "x=1"]}'
    assert crash_report._sent_log_text(text.encode(), None).decode() == expected
    assert crash_report._scrub_string(text) == expected


def test_an_escaped_quote_in_an_exception_message_does_not_close_it() -> None:
    """A ``CalledProcessError`` names its command as a list's ``repr()``
    (#4012)."""
    error = subprocess.CalledProcessError(
        1, ["scenario", "+db.password=" + _ESCAPED_SECRET, "x=1"]
    )
    event: dict[str, Any] = {
        "exception": {"values": [{"type": "CalledProcessError", "value": str(error)}]}
    }
    crash_report._scrub_event(event)
    assert event["exception"]["values"][0]["value"] == (
        "Command '['scenario', '+db.password=[Filtered]', 'x=1']' "
        "returned non-zero exit status 1."
    )


@pytest.mark.parametrize(
    "text",
    [
        repr(["+db.password=abc\\", "server.port=2000"]),
        repr(["+db.password=a'b\"c\\", "server.port=2000"]),
        json.dumps(["db.password=abc\\", "server.port=2000"]),
    ],
)
def test_an_escaped_backslash_at_a_secret_value_end_closes_it(text: str) -> None:
    """A value that ends in a ``\\`` (``'abc\\\\'``) closes at the quote
    after it, the next override kept (#4012)."""
    quote = text[1]
    expected = (
        f"[{quote}+db.password=[Filtered]{quote}, {quote}server.port=2000{quote}]"
    )
    if text.startswith('["db'):
        expected = '["db.password=[Filtered]", "server.port=2000"]'
    assert crash_report._scrub_log_text(text) == expected
    assert crash_report._scrub_string(text) == expected


def test_a_shell_quoted_secret_ending_in_a_backslash_keeps_the_later_lines() -> None:
    """``shlex.join`` writes a value that ends in a ``\\`` as ``'...\\'``,
    read as an escaped quote: the value is filtered to its line's end, and
    no later line goes with it -- a ``repr()`` or JSON string holds no line
    break, so no quote on a later line closes it (#4012)."""
    first = "INFO run " + shlex.join(["scenario", "+db.password=abc\\", "x=1"])
    later = [f"INFO tick {i}: ego speed 3.2 m/s" for i in range(1000)]
    later += ["INFO Batch (extra overrides: ['map=x', 'y=1'])", "INFO finished OK"]
    text = "\n".join([first, *later]) + "\n"
    expected = "\n".join(["INFO run scenario '+db.password=[Filtered]", *later]) + "\n"
    assert crash_report._sent_log_text(text.encode(), None).decode() == expected
    assert crash_report._scrub_string(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "WARN cmd db.password=it\\'s x=1\nnext 'a', 'b'",
            "WARN cmd db.password=[Filtered] x=1\nnext 'a', 'b'",
        ),
        (
            'password=abc\\"xyz\n["x", "y"]',
            'password=[Filtered]\n["x", "y"]',
        ),
    ],
)
def test_an_escaped_quote_without_a_quoted_name_closes_on_no_later_line(
    text: str, expected: str
) -> None:
    """A ``name=`` that follows no quote, stopped at an escaped quote, is
    read by the line scrub: to the next `` name=`` or its line's end (#4012)."""
    assert crash_report._scrub_log_text(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A command run by `bash -c`, named by a CalledProcessError.
        (
            str(
                subprocess.CalledProcessError(
                    1,
                    [
                        "bash",
                        "-c",
                        "scenario 'db.password=abc' --label \"nightly\" "
                        "server.port=2000",
                    ],
                )
            ),
            "Command '['bash', '-c', 'scenario \\'db.password=[Filtered]' "
            "--label \"nightly\" server.port=2000']' returned non-zero exit status 1.",
        ),
        (
            "cmd: 'extra overrides: [\\'+db.password=abc\\', "
            "\\'server.port=2000\\'] \"q\"' rc=1",
            "cmd: 'extra overrides: [\\'+db.password=[Filtered]', "
            "\\'server.port=2000\\'] \"q\"' rc=1",
        ),
        # Its own quotes, as a string in a string writes them.
        (
            "cmd: %r rc=1"
            % (
                f"extra overrides: {['+db.password=' + _ESCAPED_SECRET, 'server.port=2000']} \"q\"",
            ),
            "cmd: 'extra overrides: [\\'+db.password=[Filtered]', "
            "\\'server.port=2000\\'] \"q\"' rc=1",
        ),
        (
            str(
                subprocess.CalledProcessError(
                    1,
                    [
                        "bash",
                        "-c",
                        shlex.join(["scenario", "+db.password=a\\'b", "x=1"]),
                    ],
                )
            ),
            "Command '['bash', '-c', 'scenario \\'+db.password=[Filtered]' x=1']' "
            "returned non-zero exit status 1.",
        ),
    ],
)
def test_a_secret_quoted_inside_a_string_closes_at_its_own_quote(
    text: str, expected: str
) -> None:
    """A value whose quote is escaped (``\\'db.password=``, a string in a
    ``repr()``) closes at the quote escaped as its opening one is, and the
    rest of the string is kept (#4012)."""
    assert crash_report._scrub_log_text(text) == expected
    assert "TAILSECRET" not in crash_report._scrub_string(repr(text))


@pytest.mark.parametrize("secret", ["a'b", _ESCAPED_SECRET, "x\\'y'z"])
def test_a_shell_quoted_quote_on_one_line_does_not_close_a_secret_value(
    secret: str,
) -> None:
    """``shlex.join`` writes a ``'`` as ``'"'"'`` (a ``\\`` before it
    is the value's own): on one line too, the value runs on to the quote
    after, and the next argument is kept (#4012)."""
    text = "INFO run " + shlex.join(["scenario", "+db.password=" + secret, "x=1"])
    expected = "INFO run scenario '+db.password=[Filtered]' x=1"
    assert crash_report._scrub_log_text(text) == expected
    assert crash_report._scrub_string(text) == expected
    assert crash_report._scrub_string(repr(text)) == repr(expected)


def _in_json_in_repr(text: str) -> str:
    return repr([json.dumps([text])])


def _in_repr_in_json(text: str) -> str:
    return json.dumps([repr(text)])


def _in_list_repr_in_json(text: str) -> str:
    return json.dumps([repr([text])])


@pytest.mark.parametrize(
    "wrap",
    [
        lambda text: json.dumps([text]),
        lambda text: json.dumps({"argv": text}),
        lambda text: json.dumps([json.dumps([text])]),
        _in_json_in_repr,
        _in_repr_in_json,
        _in_list_repr_in_json,
    ],
    ids=[
        "json",
        "json-dict",
        "json-in-json",
        "json-in-repr",
        "repr-in-json",
        "list-repr-in-json",
    ],
)
@pytest.mark.parametrize(
    "secret",
    [
        "a'bTAILSECRET",
        "it's TAILSECRET",
        "a'b'c\"TAILSECRET",
        "x\\'yTAILSECRET",
        "a'b'c'dTAILSECRET",
        "'''''TAILSECRET",
        "a'\\\\\\TAILSECRET",
        "TAILSECRET'",
        "a'\\\"'TAILSECRET",
        "pa\"ss' word TAILSECRET",
        "a\"b',TAILSECRET",
        "a\"b')TAILSECRET",
        "\"'\"'\\'\\',TAILSECRET",
    ],
)
def test_a_shell_quoted_quote_in_json_does_not_close_a_secret_value(
    wrap: Callable[[str], str], secret: str
) -> None:
    """A shell command logged in JSON writes ``shlex.join``'s ``'"'"'`` as
    ``'\\"'\\"'`` (``'\\\\\\"'\\\\\\"'`` in JSON in JSON, ``\\'\\\\"\\'\\\\"\\'``
    in JSON in a ``repr()``, ``\\\\'\\"\\\\'\\"\\\\'`` in a ``repr()`` in
    JSON): still the value's, which runs on to the quote after, and the
    arguments after it are kept, a ``'"'"'`` of theirs too (#4014)."""
    argv = ["scenario", "++api_token=" + secret, "label=it's", "x=1"]
    text = "INFO run " + wrap(shlex.join(argv))
    argv[1] = "++api_token=[Filtered]"
    expected = "INFO run " + wrap(shlex.join(argv))
    if wrap in (_in_json_in_repr, _in_repr_in_json, _in_list_repr_in_json):
        # Closed at its escaped quote, whose `\` goes with the value (#4012).
        expected = re.sub(r"\[Filtered\]\\+'", "[Filtered]'", expected)
    if secret.startswith("'"):
        # A value that starts with '"'"' also takes the `' '` after it, as
        # on a plain line: none of the secret is sent, the rest is kept.
        for scrubbed in (
            crash_report._sent_log_text(text.encode(), None).decode(),
            crash_report._scrub_log_text(text),
            crash_report._scrub_string(text),
        ):
            assert "TAILSECRET" not in scrubbed
            assert "label=it" in scrubbed and scrubbed.endswith(expected[-8:])
        return
    assert crash_report._sent_log_text(text.encode(), None).decode() == expected
    assert crash_report._scrub_log_text(text) == expected
    assert crash_report._scrub_string(text) == expected


@pytest.mark.parametrize(
    "wrap",
    [
        lambda text: json.dumps([text]),
        json.dumps,
        lambda text: json.dumps([json.dumps([text])]),
        lambda text: json.dumps([json.dumps([json.dumps([text])])]),
        _in_repr_in_json,
    ],
    ids=["json", "json-string", "json-in-json", "json-in-json-in-json", "repr-in-json"],
)
@pytest.mark.parametrize(
    "secret",
    [
        "pa\"ss'TAILSECRET",
        "pa\"ss' word TAILSECRET",
        "a\"b',TAILSECRET",
        "a\"b')TAILSECRET",
    ],
)
def test_an_argument_with_a_shell_quoted_secret_in_json_is_filtered_to_its_quote(
    wrap: Callable[[str], str], secret: str
) -> None:
    """An argument (a ``context.json`` command line or override) gets no
    line scrub: a shell-quoted secret value in JSON, stopped at its
    ``\\"``, is filtered here to its closing quote, past the shell's
    ``'"'"'`` however it is escaped, and the next argument is kept (#4014)."""
    command = shlex.join(["scenario", "db.password=" + secret, "x=1"])
    override = "+run.cmd=" + wrap(command)
    scrubbed = crash_report._scrub_argument(override)
    # Up to the value, then its closing quote (escaped or not, #4012) and
    # the rest as written.
    head = override[: override.index("db.password=") + len("db.password=")]
    tail = override[override.rindex(" x=1") :]
    pattern = re.escape(head) + r"\[Filtered\]\\*'" + re.escape(tail)
    assert re.fullmatch(pattern, scrubbed), scrubbed
    context = crash_report._scrubbed_context({"overrides": [override]})
    assert context["overrides"] == [scrubbed]
    assert context["repro_filtered"] is True


def test_an_argument_stopped_at_an_escaped_shell_quote_keeps_its_backslashes_filtered() -> (
    None
):
    """An argument is filtered by the repr() pass alone: a value stopped at a
    ``\\\\'`` before a shell's ``'"'"'`` takes the ``\\\\`` with it, as it does
    in no line scrub (#4014)."""
    text = "x token=ab\\\\'\"'\"'cSEC"
    assert crash_report._scrub_argument(text) == "x token=[Filtered]'\"'\"'cSEC"


def test_shell_quotes_escaped_in_json_are_read_in_linear_time() -> None:
    """Each ``'`` in a secret value is checked for a shell's ``'"'"'``
    whose quotes a string escapes (#4014) in place: the runs of ``\\``
    after it and no further, each run no longer than the first of its kind,
    and back over the run before it no further than its ``'`` runs are
    long, so a long run is read once for the quote next to it, and a ``"``
    at the line's end is not looked for from each quote.  The value is
    opened by an escaped quote, so no plain ``'`` closes it (#4012)."""
    import time

    run = "\\" * 64

    def seconds(count: int) -> float:
        unit = "'" + run + "a'" + run + "\"'" + run[1:] + "b"
        unit += run + "'\"" + run + "'\"" + run[1:] + "'c"
        text = "x '\\'db.password=x" + unit * count + '"\nAAAA\n'
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_log_text(text)
            crash_report._scrub_string(text)
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(500)
    assert seconds(4_000) < max(16 * small, 0.5)


def test_many_json_values_stopped_at_an_escaped_quote_are_read_in_linear_time() -> None:
    """Each secret ``'name=`` value in JSON stopped at a ``\\"`` looks for a
    shell's ``'"'"'`` escaped as JSON writes it up to its closing quote
    (#4014): the next one from there is found once and kept, so no quote is
    checked again for each value before it; an argument reads each value to
    its closing quote once."""
    import time

    def seconds(count: int) -> float:
        text = "'api_token=a\\\" b' '\\\\\\\"'x " * count + "\n"
        text += "'api_token=a\\\" '\\\"'\\\"'b " * count + "\n"
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_log_text(text)
            crash_report._scrub_string(text)
            crash_report._scrub_argument(text)
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(2_000)
    assert seconds(16_000) < max(16 * small, 0.5)


@pytest.mark.parametrize(
    ("override", "want"),
    [
        (
            "+run.cmd=" + shlex.join(["scenario", "++api_token=a'bSECRET", "x=1"]),
            "+run.cmd=scenario '++api_token=[Filtered]' x=1",
        ),
        (
            "+run.cmd=" + repr(["scenario", "++api_token=a'bSECRET", "x=1"]),
            "+run.cmd=['scenario', \"++api_token=[Filtered]\", 'x=1']",
        ),
        (
            "+run.cmd=" + repr(["scenario", "++api_token=a\"b'SECRET", "x=1"]),
            "+run.cmd=['scenario', '++api_token=[Filtered]', 'x=1']",
        ),
        (
            "+run.cmd=" + json.dumps(["scenario", "++api_token=a'bSECRET", "x=1"]),
            '+run.cmd=["scenario", "++api_token=[Filtered]", "x=1"]',
        ),
        (
            "+run.cmd=" + shlex.join(["scenario", "db.password=a bSECRET", "x=1"]),
            "+run.cmd=scenario 'db.password=[Filtered]' x=1",
        ),
        (
            "+run.cmd=[scenario, '++api_token=a''bSECRET', x=1]",
            "+run.cmd=[scenario, '++api_token=[Filtered]', x=1]",
        ),
    ],
)
def test_a_secret_in_a_command_line_argument_is_filtered_to_its_closing_quote(
    override: str, want: str
) -> None:
    """An argument whose value is a whole command line -- ``shlex.join``,
    a list's ``repr()``, JSON or YAML -- has its secret value filtered to the
    quote that closes it, not to a quote or blank of its own, and the next
    argument kept: ``context.json`` gets no line scrub after (#4031)."""
    assert crash_report._scrub_argument(override) == want
    context = crash_report._scrubbed_context({"overrides": [override]})
    assert context["overrides"] == [want]


def test_a_quoted_argument_named_like_no_secret_is_kept_in_a_command_line() -> None:
    """Only a secret-named value is filtered on to its closing quote: a
    quoted argument named like no secret is kept whole, before and after
    it (#4031)."""
    command = shlex.join(["scenario", "x=a'b c", "api_token=s'SECRET", "y='q r'"])
    assert crash_report._scrub_argument("+run.cmd=" + command) == (
        "+run.cmd=scenario 'x=a'\"'\"'b c' 'api_token=[Filtered]' "
        "'y='\"'\"'q r'\"'\"''"
    )
    kept = "+run.cmd=" + shlex.join(["x=a'b c", 'y="d e"', "z=1"])
    assert crash_report._scrub_argument(kept) == kept


def test_the_run_context_is_scrubbed_by_the_event_scrub_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run context's overrides and repro command are scrubbed again with
    the event, so they skip the argument's last step (``last=False``): what
    that step takes out, the event scrub would read differently and send
    (#4031).  Each override is one the event scrub would send a part of
    after that step: both as overrides, the first in the repro command too,
    which ``shlex.join`` quotes again (the second filters it to the end)."""
    overrides = ['["passwd=x\'"passwd=\\"SECRET', "x='--password=c\\'\"'\"'SECRET'"]
    with _installed(tmp_path, monkeypatch, ["scenario", *overrides]):
        with crash_report.run_context(tmp_path / "run", overrides=overrides):
            report = crash_report.capture(_caught())
    assert report is not None
    run = json.loads((report / "event.json").read_text())["contexts"]["run"]
    assert "SECRET" not in json.dumps(run)
    assert all("[Filtered]" in override for override in run["overrides"])
    assert "[Filtered]" in run["repro"]


def test_many_secret_arguments_no_quote_closes_are_read_in_linear_time() -> None:
    """A line on which no quote closes a secret-named argument's value is
    read for that quote once, not again from each value after it (#4031)."""
    import time

    def seconds(count: int) -> float:
        text = "+run.cmd=x " + "\\'api_token=a " * count + "\n"
        text += '\\"api_token=a ' * count
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_argument(text)
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(250)
    assert seconds(4_000) < max(32 * small, 0.5)


@pytest.mark.parametrize(
    ("command", "want"),
    [
        (
            ["scenario", "--password=c\\'SECRET", "x=1"],
            "scenario '--password=[Filtered]' x=1",
        ),
        (
            ["scenario", "api_token=a\\'b\\'SECRET", "--map 'Town 01'"],
            "scenario 'api_token=[Filtered]' '--map '\"'\"'Town 01'\"'\"''",
        ),
        (
            ["scenario", "db.password=\\\\'SECRET x", "y=1"],
            "scenario 'db.password=[Filtered]' y=1",
        ),
        (
            ["scenario", "--password=\\'SECRET\\", "x=1", "y='q'"],
            "scenario '--password=[Filtered]' x=1 'y='\"'\"'q'\"'\"''",
        ),
    ],
)
def test_a_backslash_before_a_shell_quoted_quote_is_part_of_the_secret(
    command: list[str], want: str
) -> None:
    """Inside a shell's ``'...'`` a ``\\`` is the value's own: one before a
    ``'"'"'`` of ``shlex.join`` escapes no quote, so the secret is filtered
    to the quote that closes the argument, the next argument kept, in
    ``context.json`` and ``repro.sh`` (#4035)."""
    override = "+run.cmd=" + shlex.join(command)
    assert crash_report._scrub_argument(override) == "+run.cmd=" + want
    context = crash_report._scrubbed_context(
        {"argv": [override], "repro": [override], "overrides": [override]}
    )
    sent = json.dumps(context)
    assert "SECRET" not in sent
    assert context["overrides"] == ["+run.cmd=" + want]
    script = crash_report._repro_script_of({**context, "cwd": "/w"}, {})
    assert b"SECRET" not in script


def test_a_backslash_before_a_shell_quote_of_no_secret_is_kept() -> None:
    """Only a secret-named value is read on past a ``\\'"'"'``: a quoted
    argument named like no secret, and a ``repr()`` that escapes its
    quotes, are kept as they were (#4035)."""
    kept = "+run.cmd=" + shlex.join(["scenario", "x=c\\'d", "y=1"])
    assert crash_report._scrub_argument(kept) == kept
    listed = "+run.cmd=" + repr(["scenario", "password=c\\'\"'\"'S", "x=1"])
    assert crash_report._scrub_argument(listed) == (
        "+run.cmd=['scenario', 'password=[Filtered]', 'x=1']"
    )


def test_a_backslash_before_a_shell_quote_never_closed_filters_as_before() -> None:
    """A secret value read on past a ``\\'"'"'`` is filtered to the quote
    that closes it; to none on its line, to where it was before: never
    less (#4035)."""
    override = "+run.cmd=x '--password=c\\'\"'\"'b' y='z"
    assert crash_report._scrub_argument(override) == (
        "+run.cmd=x '--password=[Filtered]' y='z"
    )
    unclosed = "+run.cmd=x '--password=c\\'\"'\"'b"
    assert crash_report._scrub_argument(unclosed) == (
        "+run.cmd=x '--password=[Filtered]'\"'b"
    )


@pytest.mark.parametrize(
    ("override", "want"),
    [
        (
            "+run.cmd=[scenario, '++api_token=a''bSECRET', x=1]",
            "+run.cmd=[scenario, '++api_token=[Filtered]', x=1]",
        ),
        (
            "+run.cmd=[scenario, 'db.password=a''b''cSECRET', 'map=Town''s', x=1]",
            "+run.cmd=[scenario, 'db.password=[Filtered]', 'map=Town''s', x=1]",
        ),
    ],
)
def test_a_yaml_doubled_quote_in_an_argument_is_filtered_on_the_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str, want: str
) -> None:
    """A YAML single-quoted scalar holds a ``'`` as ``''``: the event's
    ``sys.argv`` and the run context, whose scrub ends the secret at the
    first ``'``, have it filtered on to the closing quote after, the next
    argument kept (#4035)."""
    event: dict[str, Any] = {"extra": {"sys.argv": [override]}}
    crash_report._scrub_event(event)
    assert event["extra"]["sys.argv"] == [want]
    with _installed(tmp_path, monkeypatch, ["scenario", override]):
        with crash_report.run_context(tmp_path / "run", overrides=[override]):
            report = crash_report.capture(_caught())
    assert report is not None
    sent = json.loads((report / "event.json").read_text())
    assert "SECRET" not in json.dumps(sent)
    assert sent["contexts"]["run"]["overrides"] == [want]
    assert crash_report._scrub_log_text("INFO " + override) == "INFO " + want


@pytest.mark.parametrize("tail", [" \\", "\n\\"])
def test_a_yaml_doubled_quote_at_the_start_of_a_text_is_filtered(tail: str) -> None:
    """A secret's ``'`` first in the text is not taken for one a ``\\``
    before it escapes, whatever the text ends with (#4035)."""
    text = "'password=a''bSECRET', x" + tail
    assert crash_report._scrub_log_text(text) == "'password=[Filtered]', x" + tail


def test_a_yaml_doubled_quote_of_no_secret_or_never_closed_is_kept() -> None:
    """Only a secret-named value a ``'`` opens and the scrub ended at a
    ``''`` is filtered on, and only to a ``'`` that closes it on its line;
    not one whose ``'`` a ``\\`` escapes, of a string in a list's
    ``repr()``, whose ``''`` ends it and the next string starts (#4035)."""
    kept = "INFO [scenario, 'map=Town''s', 'x=a''b', y=1]"
    assert crash_report._scrub_log_text(kept) == kept
    listed = repr(["say \"hi\" 'password=abc'", "y.z=it's"])
    assert crash_report._scrub_log_text(listed) == (
        "['say \"hi\" \\'password=[Filtered]'', \"y.z=it's\"]"
    )
    # Read on past the `''` to a quote that ends no YAML flow scalar: kept.
    stopped = "+run.cmd=[scenario, 'secret=a]b\\''', keep=1, 'x=2']"
    event: dict[str, Any] = {"extra": {"sys.argv": [stopped]}}
    crash_report._scrub_event(event)
    assert event["extra"]["sys.argv"] == [
        "+run.cmd=[scenario, 'secret=[Filtered]'', keep=1, 'x=2']"
    ]
    unclosed = "INFO [scenario, '++api_token=a''b, x=1\nINFO 'next' line"
    assert crash_report._scrub_log_text(unclosed) == crash_report._scrub_log_text(
        unclosed, last=False
    )


def test_many_doubled_or_backslashed_quotes_are_read_in_linear_time() -> None:
    """A line of many secret values no quote closes, read the shell's way
    or past a YAML ``''``, is read once for that quote (#4035)."""
    import time

    def seconds(count: int) -> float:
        argument = "+run.cmd=x " + "'api_token=a\\'\"'\"'b " * count
        log = "INFO x " + "'api_token=a''b " * count
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_argument(argument)
            crash_report._scrub_log_text(log)
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(250)
    assert seconds(4_000) < max(32 * small, 0.5)


@pytest.mark.parametrize(
    ("override", "want"),
    [
        (
            '+run.cmd=[scenario, "++api_token=a""bSECRET", x=1]',
            '+run.cmd=[scenario, "++api_token=[Filtered]", x=1]',
        ),
        (
            '+run.cmd=[scenario, "db.password=a""b""cSECRET", "x=a""b", y=""]',
            '+run.cmd=[scenario, "db.password=[Filtered]", "x=a""b", y=""]',
        ),
    ],
)
def test_a_doubled_double_quote_in_an_argument_is_filtered_on_the_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: str, want: str
) -> None:
    """A ``"`` doubled in a double-quoted secret value is read as a ``''``
    is: the event's ``sys.argv``, the run context and the log have the
    secret filtered on to its closing quote, the next argument kept
    (#4037)."""
    event: dict[str, Any] = {"extra": {"sys.argv": [override]}}
    crash_report._scrub_event(event)
    assert event["extra"]["sys.argv"] == [want]
    with _installed(tmp_path, monkeypatch, ["scenario", override]):
        with crash_report.run_context(tmp_path / "run", overrides=[override]):
            report = crash_report.capture(_caught())
    assert report is not None
    sent = json.loads((report / "event.json").read_text())
    assert "SECRET" not in json.dumps(sent)
    assert sent["contexts"]["run"]["overrides"] == [want]
    assert crash_report._scrub_log_text("INFO " + override) == "INFO " + want
    sent_log = crash_report._sent_log_text(("INFO " + override).encode(), None)
    assert sent_log == ("INFO " + want).encode()


def test_a_doubled_double_quote_of_no_secret_or_never_closed_is_kept() -> None:
    """Only a secret-named value a ``"`` opens and the scrub ended at a
    ``""`` is filtered on, and only to a ``"`` that ends a YAML flow scalar
    on its line; not one whose ``"`` a ``\\`` escapes, as JSON writes a
    string in a string (#4037)."""
    kept = 'INFO [scenario, "x=a""b", say ""hi"", x="", y=1]'
    assert crash_report._scrub_log_text(kept) == kept
    after = 'INFO [scenario, "password=a", say ""hi"", x=""]'
    assert crash_report._scrub_log_text(after) == (
        'INFO [scenario, "password=[Filtered]", say ""hi"", x=""]'
    )
    escaped = '[scenario, \\"password=a\\"\\"b\\", x=1]'
    assert crash_report._scrub_log_text(escaped) == crash_report._scrub_log_text(
        escaped, last=False
    )
    # Read on past the `""` to a quote that ends no YAML flow scalar: kept.
    stopped = 'INFO "password=a""b" ok'
    assert crash_report._scrub_log_text(stopped) == 'INFO "password=[Filtered]""b" ok'
    unclosed = 'INFO [scenario, "++api_token=a""b, x=1\nINFO "next" line'
    assert crash_report._scrub_log_text(unclosed) == crash_report._scrub_log_text(
        unclosed, last=False
    )


@pytest.mark.parametrize(
    ("override", "want"),
    [
        ("+x='++api_token: a''bSECRET'", "+x='++api_token: [Filtered]'"),
        ('+x="auth: SECRET" y=1', '+x="auth: [Filtered]" y=1'),
        ("password: SECRET more", "password: [Filtered]"),
        ("+run.cmd=x --auth: SECRET y=1", "+run.cmd=x --auth: [Filtered] y=1"),
        ("+x='db.password: a SECRET", "+x='db.password: [Filtered]"),
        ("+x='token: SECRET\nnext: line'", "+x='token: [Filtered]\nnext: line'"),
    ],
)
def test_a_secret_name_colon_in_an_argument_is_filtered_in_context(
    override: str, want: str
) -> None:
    """A secret-named ``name: `` inside an argument has its value filtered
    in ``context.json`` and ``repro.sh``: to the closing quote of the
    argument a quote opens before the name, which is kept (to the line's
    end when none closes it), or else to the next `` name=`` or the line's
    end (#4037)."""
    assert crash_report._scrub_argument(override) == want
    context = crash_report._scrubbed_context(
        {"argv": [override], "repro": [override], "overrides": [override]}
    )
    assert "SECRET" not in json.dumps(context)
    assert context["overrides"] == [want]
    assert context["repro_filtered"] is True
    script = crash_report._repro_script_of({**context, "cwd": "/w"}, {})
    assert b"SECRET" not in script


def test_a_name_colon_of_no_secret_in_an_argument_is_kept() -> None:
    """Only a secret-named ``name: `` is filtered, and a value that is a
    ``[Filtered]`` already is left as it is (#4037)."""
    for kept in ("+x='map: Town01' y=1", "+run.cmd=echo 'name: a'", "a:b"):
        assert crash_report._scrub_argument(kept) == kept
    assert crash_report._scrub_argument("+db={user:root,password: x, u: y}") == (
        "+db={user:root,password: [Filtered]"
    )
    # The event's own argument scrub, which another reads after, is as before.
    override = "+x='++api_token: a''b'"
    assert crash_report._scrub_argument(override, last=False) == override


def test_many_doubled_double_quotes_or_colon_values_are_read_in_linear_time() -> None:
    """A line of many secret values past a ``""``, closed or not, and an
    argument of many secret-named ``name: `` values, are each read once
    (#4037)."""
    import time

    def seconds(count: int) -> float:
        texts = [
            "INFO x " + '"api_token=a""b ' * count,
            "INFO x " + '"api_token=a""b", ' * count,
            "INFO x " + '"' * (count * 50),
            '"password=a' + '""' * (count * 25),
        ]
        arguments = [
            "+x=" + "'token: a''b' " * count,
            "+x=" + "'token: a " * count,
            "+x=" + "token: " * count,
            "+x=" + "'" * (count * 50),
        ]
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            for text in texts:
                crash_report._scrub_log_text(text)
            for argument in arguments:
                crash_report._scrub_argument(argument)
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(250)
    assert seconds(4_000) < max(32 * small, 0.5)


@pytest.mark.parametrize(
    "text",
    [
        "private_key: 'AAAA\nBBBB\nmy-password-file=' hunter2\nINFO ok",
        "+db={token:'AAAA\nBBBB\nsecret-x=' hunter2}\nINFO ok",
        "x 'db.password=AAAA\nBBBB\nmy-secret-file=' hunter2\nINFO ok",
        'private_key: "AAAA\nBBBB\napi-token-v2=" hunter2 more\nINFO ok',
    ],
)
def test_a_value_does_not_close_on_a_secret_named_assignment(text: str) -> None:
    """A line that starts with a secret-named ``name=`` does not close a
    value that goes on: the value ends with its line, and that line's own
    value is filtered, as before #3105."""
    for scrubbed in (
        crash_report._scrub_log_text(text),
        crash_report._scrub_string(repr(text)),
    ):
        assert "hunter2" not in scrubbed
        assert "INFO ok" in scrubbed


def test_a_cut_literal_is_scrubbed_again_without_continuing() -> None:
    """A literal read as if closed is scrubbed again after
    (:func:`crash_report._scrub_string`): that first scrub does not leave
    lines out (``continued=False``), so the second reads the same text as
    before #3105, and loses nothing it filtered then."""
    value = "private_key: '-----BEGIN\nBODY\nEND'\nafter"
    text = repr(value)
    assert crash_report._scrub_literal(text, '"') == repr(
        "private_key: [Filtered]\nBODY\nEND'\nafter"
    )
    assert crash_report._scrub_literal(text, "") == repr(
        "private_key: [Filtered]\nafter"
    )
    cut = crash_report._scrub_string(text[:-1])
    assert "BODY" not in cut and "END" not in cut, cut


@pytest.mark.parametrize(
    ("text", "scrubbed"),
    [
        ("{a\\,password:v}", "{a\\,password:[Filtered]"),
        ("x{a\\{token:v}", "x{a\\{token:[Filtered]"),
        ("{k:1,a\\,b\\,token\\:v}", "{k:1,a\\,b\\,token\\:[Filtered]"),
        ("{a\\:b\\,password\\:v}", "{a\\:b\\,password\\:v}"),
        ("{a\\\\,token:v}", "{a\\\\,token:[Filtered]"),
    ],
)
def test_the_key_search_does_not_skip_to_an_escaped_comma_or_brace(
    text: str, scrubbed: str
) -> None:
    """The search for keys skips to the `{` or `,` before a secret name,
    but not to one after a `\\`, which ends an escape a key holds: the key
    is read from its start, as before the skip (#3105)."""
    assert crash_report._scrub_text(text) == scrubbed
    assert crash_report._scrub_text(text, whole=True) == scrubbed


def test_dense_hydra_key_text_reads_only_the_keys_near_a_secret_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Text dense with `{k:` and `,k:` read every key and took ~13 times as
    long as before #3104 (#3105): only the keys from the `{` or `,` before a
    name a secret key holds are read now, and the result is the same."""
    from autoware_carla_scenario import crash_report_scrub

    read: list[str] = []
    is_secret = crash_report_scrub._hydra_key_is_secret

    def counted(key: str) -> bool:
        read.append(key)
        return is_secret(key)

    monkeypatch.setattr(crash_report_scrub, "_hydra_key_is_secret", counted)
    text = "{k:1," * 10_000 + "{user:root,password:x}\n" + ",k:" * 10_000
    assert crash_report._scrub_text(text) == (
        "{k:1," * 10_000 + "{user:root,password:[Filtered]\n" + ",k:" * 10_000
    )
    assert read == ["password"]
    read.clear()
    # A `,` that ends an escape (`\\,`) is inside a key: not skipped to.
    assert (
        crash_report._scrub_text("{a\\:b\\,password\\:v}") == "{a\\:b\\,password\\:v}"
    )


def test_a_secret_override_with_spaces_or_commas_is_filtered_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hydra takes `db.password=correct horse battery` unquoted: the event's
    run context and sys.argv sent `[Filtered] horse battery` (#2937)."""
    argv = ["scenario", "scenario=cut_in/left", "db.password=correct horse battery"]
    monkeypatch.setattr(sys, "argv", argv)
    with _installed(tmp_path, monkeypatch, argv):
        with crash_report.run_context(
            tmp_path / "run", overrides=argv[1:], config_yaml="a: 1\n"
        ):
            report = crash_report.capture(_caught())
    assert report is not None
    sent = (report / "event.json").read_text()
    assert "horse" not in sent and "battery" not in sent
    assert "db.password=[Filtered]" in sent
    event = {"extra": {"sys.argv": list(argv)}}
    crash_report._scrub_event(event)
    assert event["extra"]["sys.argv"][2] == "db.password=[Filtered]"
    # The message of a captured log record is scrubbed as the log is.
    logged = {"extra": {"message": "boom db.password=correct horse battery"}}
    crash_report._scrub_event(logged)
    assert logged["extra"]["message"] == "boom db.password=[Filtered]"


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (
            "overrides db.password=correct horse battery",
            "overrides db.password=[Filtered]",
        ),
        ("+api_token=abc,def", "+api_token=[Filtered]"),
        ("user=bob\npassword=a b\nnext=1", "user=bob\npassword=[Filtered]\nnext=1"),
        (
            "case db.password=correct horse battery seed=3",
            "case db.password=[Filtered] seed=3",
        ),
        # Quoted, as shlex.join or a list's repr writes it: to the quote.
        (
            "Submitting: sbatch run 'db.password=correct horse battery' x=1",
            "Submitting: sbatch run 'db.password=[Filtered]' x=1",
        ),
        (
            "overrides: ['db.password=correct horse battery', 'x=1']",
            "overrides: ['db.password=[Filtered]', 'x=1']",
        ),
        (
            '{"overrides": ["db.password=correct horse battery"]}',
            '{"overrides": ["db.password=[Filtered]"]}',
        ),
        # A comparison is no assignment, unless of a secret name: its value
        # may be one that starts with `=` (#4013).
        ("assert count==expected failed", "assert count==expected failed"),
        ("assert token==expected failed", "assert token=[Filtered]"),
    ],
)
def test_a_secret_assignment_of_the_log_is_filtered_to_its_line_s_end(
    text: str, want: str
) -> None:
    assert crash_report._scrub_log_text(text) == want


@dataclass
class _BytesCreds:
    user: str
    password: bytes
    token: bytes


@pytest.mark.parametrize(
    ("text", "want"),
    [
        # A bytes value's `b` is no unquoted value ending at the quote.
        (
            repr(_BytesCreds("me", b"hunter2", b"ghp_abc123")),
            "_BytesCreds(user='me', password=[Filtered], token=[Filtered])",
        ),
        ('Cfg(password=b"hunter2", n=1)', "Cfg(password=[Filtered], n=1)"),
        # Escaped quotes inside the literal, as repr() writes them.
        (
            repr({"password": b'it\'s "q"', "x": 1}),
            "{'password': [Filtered], 'x': 1}",
        ),
        ("Cfg(token=b'it\\'s, a', n=1)", "Cfg(token=[Filtered], n=1)"),
        # Every string prefix, in any case.
        (
            "f(password=rb'a', token=BR\"b\", secret=u'c', api_key=F'd',"
            " passwd=Rb'e', n=1)",
            "f(password=[Filtered], token=[Filtered], secret=[Filtered],"
            " api_key=[Filtered], passwd=[Filtered], n=1)",
        ),
        # Nested dicts.
        (
            repr({"lvl": {"api_key": b"sk-live-abc", "x": 1}}),
            "{'lvl': {'api_key': [Filtered], 'x': 1}}",
        ),
        # A name that only looks like a prefix stays an unquoted value.
        ("f(password=rbx, n=1)", "f(password=[Filtered], n=1)"),
        ("f(lane_key=b'k')", "f(lane_key=b'k')"),
    ],
)
def test_a_secret_named_bytes_or_prefixed_string_is_filtered_whole(
    text: str, want: str
) -> None:
    assert crash_report._scrub_text(text) == want
    assert "hunter2" not in crash_report._scrub_log_text(text)


def test_a_secret_named_bytes_in_the_log_is_filtered_whole() -> None:
    text = "got " + repr({"private_key": b"-----BEGIN KEY-----"})
    assert crash_report._scrub_log_text(text) == "got {'private_key': [Filtered]}"


def _scrubbed_frame_vars(frame_vars: dict[str, Any]) -> dict[str, Any]:
    """*frame_vars* as :func:`crash_report._scrub_event` sends a frame's."""
    event = {
        "exception": {
            "values": [
                {
                    "type": "ValueError",
                    "value": "x",
                    "stacktrace": {"frames": [{"function": "f", "vars": frame_vars}]},
                }
            ]
        }
    }
    crash_report._scrub_event(event)
    return frame_vars


def test_a_frame_local_holding_an_unquoted_override_is_filtered_whole() -> None:
    """A frame local holding a Hydra override with spaces in it kept all but
    its first word (#2937 fixed only contexts, sys.argv and log text).
    sentry-sdk writes every local as its repr()."""
    override = "db.password=correct horse battery"
    plain = repr("a=b c=d url=http://x/?q=1&r=2")
    frame_vars = _scrubbed_frame_vars(
        {
            "overrides": [repr("scenario=foo"), repr(override), repr("x=1")],
            "line": repr(override),
            "unrepred": override,
            "nested": {"args": [repr(override)]},
            "creds": repr("Creds(user='me', password='x', other=1)"),
            "plain": plain,
        }
    )
    assert frame_vars["overrides"] == [
        "'scenario=foo'",
        "'db.password=[Filtered]'",
        "'x=1'",
    ]
    assert frame_vars["line"] == "'db.password=[Filtered]'"
    assert frame_vars["unrepred"] == "db.password=[Filtered]"
    assert "horse" not in json.dumps(frame_vars["nested"])
    # A repr() pair loses the punctuation after it rather than leak.
    assert "'x'" not in frame_vars["creds"]
    # A string with `=` and no secret-named name is left as it is.
    assert frame_vars["plain"] == plain


@pytest.mark.parametrize(
    ("value", "want"),
    [
        # Multi-line: after the escaped line break, `\napi_key` is no name.
        (
            repr("scenario=foo\napi_key=sk live 123\nauth=a b\ncookie=c d"),
            repr(
                "scenario=foo\napi_key=[Filtered]\nauth=[Filtered]\ncookie=[Filtered]"
            ),
        ),
        (
            repr("x=1\nsession=e f\nprivate_key=-----BEGIN KEY-----\ny=2"),
            repr("x=1\nsession=[Filtered]\nprivate_key=[Filtered]\ny=2"),
        ),
        # Both quote kinds, so repr() escapes one of them.
        (repr('db.password=it\'s "q" SEKRETA'), "'db.password=[Filtered]'"),
        (repr("db.password=SEKRETA'\""), "'db.password=[Filtered]'"),
        # A trailing backslash.
        (repr("db.password=SEKRETA\\"), "'db.password=[Filtered]'"),
        # bytes and bytearray.
        (repr(b"db.password=correct horse battery"), "b'db.password=[Filtered]'"),
        (repr(bytearray(b"token=x f")), "bytearray(b'token=[Filtered]')"),
        (repr(b"\xe3\x81\x82 token=q r"), repr(b"\xe3\x81\x82 token=[Filtered]")),
        # The repr's opening quote is no override's quote.
        (repr("auth=ok status=200"), "'auth=[Filtered] status=200'"),
        # `name: value`, as the log.
        (repr("password: hunter2"), "'password: [Filtered]'"),
        # Cut short by sentry-sdk, even inside an escape.
        (
            repr("x\ndb.password=" + "z" * 50)[:30] + "...",
            "'x\\ndb.password=[Filtered]'...",
        ),
        (
            repr("x\ndb.password=\u00e9\u00e9")[:22] + "...",
            "'x\\ndb.password=[Filtered]'...",
        ),
        # Not read back as a repr (unclosed): escaped line breaks still split.
        ("'x\\napi_key=sk live", "'x\\napi_key=[Filtered]"),
        # Left as it is.
        (repr("a=b c=d"), repr("a=b c=d")),
        (repr(b"lane_key=k"), repr(b"lane_key=k")),
    ],
)
def test_a_repr_d_frame_local_is_scrubbed_as_the_text_it_holds(
    value: str, want: str
) -> None:
    got = _scrubbed_frame_vars({"v": value, "l": [value]})
    assert got == {"v": want, "l": [want]}
    # Idempotent: scrubbing the result again changes nothing.
    assert _scrubbed_frame_vars({"v": want}) == {"v": want}


@pytest.mark.parametrize(
    "text",
    ["password=hunter2)", "password=),]}", "db.password=p@ss,", "token=a,b) c"],
)
def test_the_punctuation_after_a_filtered_value_is_filtered_too(text: str) -> None:
    """The characters at which a repr() value ends may be the secret's own."""
    name = text.split("=")[0]
    assert crash_report._scrub_log_text(text) == f"{name}=[Filtered]"
    assert _scrubbed_frame_vars({"v": text}) == {"v": f"{name}=[Filtered]"}


def _assert_no_marker_is_sent(text: str, marker: str = "SEK") -> None:
    """*text* sends no *marker* as a log line, a context string, a
    breadcrumb, an argument or a frame local (as it is, its ``repr()`` and,
    ASCII, its bytes': in bytes, a non-ASCII letter is read back as none).

    Not as a log record's message (``extra["message"]``): scrubbed twice,
    the first time as before #3088, which may leave less for the second to
    find; no less than before #3088, as
    :func:`test_an_event_is_filtered_no_less_than_before_3088` checks."""
    assert marker not in crash_report._scrub_log_text(text)
    event: dict[str, Any] = {
        "contexts": {"run": {"note": text}},
        "breadcrumbs": {"values": [{"message": text}]},
        "extra": {"sys.argv": [text]},
    }
    crash_report._scrub_event(event)
    assert marker not in event["contexts"]["run"]["note"]
    assert marker not in event["breadcrumbs"]["values"][0]["message"]
    assert marker not in event["extra"]["sys.argv"][0]
    frame_vars = {"v": text, "r": repr(text)}
    if text.isascii():
        frame_vars["b"] = repr(text.encode())
    got = _scrubbed_frame_vars(frame_vars)
    assert not any(marker in value for value in got.values()), got


#: A secret-named ``name=`` glued to a quote, an ``...``, a non-ASCII letter
#: or an escaped ``\n``, and the text it is scrubbed to (#3088).
_GLUED_NAMES = [
    ("'q'secret=horse SEK", "'q'secret=[Filtered]"),
    ("x'auth=a SEK", "x'auth=[Filtered]"),
    ('x"token=a SEK', 'x"token=[Filtered]'),
    ("'x'...password=correct SEK", "'x'...password=[Filtered]"),
    ("'épassword=SEK z'", "'épassword=[Filtered]"),
    ("'éauth=SEK z'", "'éauth=[Filtered]"),
    ("日cookie=SEK z", "日cookie=[Filtered]"),
    ("ééxéauth=v SEK", "ééxéauth=[Filtered]"),
    (
        json.dumps({"env": "a=1\napi_key=SEK z"}),
        '{"env": "a=1\\napi_key=[Filtered]',
    ),
    ("a\\nsession=SEK z b=1", "a\\nsession=[Filtered] b=1"),
]


@pytest.mark.parametrize(("text", "want"), _GLUED_NAMES)
def test_a_name_glued_to_a_quote_an_ellipsis_or_a_letter_is_filtered_whole(
    text: str, want: str
) -> None:
    """Only the first word of such a value was filtered, or none of it: a
    name did not start after a quote, an ``...`` or an escaped line break,
    and an exact-only name after a non-ASCII letter (``éauth``) or an
    ``\\n`` (``napi_key``) was no secret's (#3088)."""
    assert crash_report._scrub_log_text(text) == want
    _assert_no_marker_is_sent(text)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        # An escaped `\n` before `.`, `/` or `@`: the name starts at its
        # `n`, and `n.password` is named like a secret as `password` is.
        (
            json.dumps({"env": "a=1\n/token=v SEK z"}),
            '{"env": "a=1\\n/token=[Filtered]',
        ),
        ("a=1\\n@secret=v SEK z", "a=1\\n@secret=[Filtered]"),
        ("a\\n-.password=v SEK", "a\\n-.password=[Filtered]"),
        # After an escaped `\n` and signs: `-auth`, not `n-auth`.
        ("a\\n-auth=v SEK", "a\\n-auth=[Filtered]"),
        # A secret-named `name: ` inside a filtered `name=` value: to the
        # line's end, not up to a `name=` in that pair's value.
        ("x'auth=a secret: key=SEK2", "x'auth=[Filtered] [Filtered]"),
        ("password=x secret: key=SEK2", "password=[Filtered] [Filtered]"),
        (
            json.dumps({"env": "a=1\napi_key=v secret: key=SEK"}),
            '{"env": "a=1\\napi_key=[Filtered] [Filtered]',
        ),
        (
            "+key: b'db.password=secret': 'token: SEK0xauth='",
            "+key: b'db.password=[Filtered] [Filtered]",
        ),
        (
            json.dumps({"env": "'secret=Knapi_key: SEK0\\db.password=secret='SEK1"}),
            '{"env": "\'secret=[Filtered]',
        ),
        # A quote glued to a quote, an `...`, an escaped `\n` or a non-ASCII
        # letter: the signed name after it is filtered to the line's end.
        ("''+token=x'SEK", "''+token=[Filtered]"),
        ("\"'+AUTH=x'SEK", "\"'+AUTH=[Filtered]"),
        ("\"'+db.password=pa'ss\"", "\"'+db.password=[Filtered]"),
        ("\\n'+cookie=y'SEK", "\\n'+cookie=[Filtered]"),
        ("...'+token=d'SEK", "...'+token=[Filtered]"),
        ("é'+token=Z'SEK", "é'+token=[Filtered]"),
        ('..."+apikey=h"SEK', '..."+apikey=[Filtered]'),
        ('\'"+passwd=Z"SEK', "'\"+passwd=[Filtered]"),
        ("x'+token=x'SEK", "x'+token=[Filtered]"),
        # A quoted name where one opens is filtered to its closing quote.
        ("'db.password=a b' x=1", "'db.password=[Filtered]' x=1"),
        # One not named like a secret leaves the next `name=` as it was.
        ("password=x lane: key=y", "password=[Filtered] key=y"),
    ],
)
def test_a_backslash_n_path_and_a_secret_name_colon_in_a_value_are_filtered(
    text: str, want: str
) -> None:
    """A name started after an escaped ``\\n`` lost the secret of
    ``n.password=``; a secret ``name: `` inside a secret ``name=`` value
    was filtered only up to the next `` name=`` (#3088)."""
    assert crash_report._scrub_log_text(text) == want
    _assert_no_marker_is_sent(text)


@pytest.mark.parametrize(
    "text",
    [
        # Read back as a repr(), its `\\n` is a line break, and a name after
        # the `.` that starts a line is none.
        "'a=1\\n.password=correct SEK'",
        # A value runs to the next ` name=`, whatever that name is.
        "'\\nsession=' SEK0a='token: ",
        '"\\ncookie=[ n=SEK',
        '"\\ncookie=x( r=SEK',
        '"...apikey= secret:\\t s=SEK',
        "\"\\\\ncookie='(secret=Z' r=SEK",
        "\"\\nprivatekey='\\aPasswd=, n=SEK",
        # A quoted value ends at its closing quote.
        "x 'secret=Kn SEK0\\db.password=secret='SEK1",
    ],
)
@pytest.mark.xfail(strict=True, reason="sent before #3088 too, and not fixed by it")
def test_a_secret_sent_before_3088_too(text: str) -> None:
    _assert_no_marker_is_sent(text)


@pytest.mark.parametrize("text", ["é'+token=Z'SEK", "étoken='secret: '\nSEK'"])
@pytest.mark.xfail(strict=True, reason="sent before #3088 too, and not fixed by it")
def test_a_secret_after_a_non_ascii_letter_in_bytes_sent_before_3088_too(
    text: str,
) -> None:
    """In bytes, the letter's UTF-8 is read back as no letter."""
    got = _scrubbed_frame_vars({"b": repr(text.encode())})
    assert "SEK" not in got["b"]


@pytest.mark.parametrize(
    "text",
    [
        # Inner quotes left open at the line's end by what the scrub before
        # #3088 filters: the value goes on to the line they close on.
        "x'auth=+'token=\nSEK'",
        "étoken='secret: '\nSEK'",
        "...passwd= '['token=\nSEK'",
        '...apikey=-"auth=\nSEK"',
    ],
)
def test_a_glued_name_keeps_the_quotes_left_open_before(text: str) -> None:
    """The quotes the scrub before #3088 leaves open still carry the value
    on to the next line, past the glued name's filtered value (#3088)."""
    assert crash_report._scrub_log_text(text).count("\n") == 0
    _assert_no_marker_is_sent(text)


@pytest.mark.parametrize(
    "text",
    [
        # A word ending in an exact-only name is no secret's name.
        "xauth=a b",
        "'q'xauth=a b",
        "author=a b",
        "élane_key=a b",
        "a\\nauthor=me z",
        "x...lane_key=a b",
        "a.b...c=1",
    ],
)
def test_a_glued_name_not_named_like_a_secret_is_kept(text: str) -> None:
    assert crash_report._scrub_log_text(text) == text


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("x'token=a {password:S1\nLEAK", "x'token=[Filtered]"),
        ("étoken=a {password:S1\nLEAK", "étoken=[Filtered]"),
        ("x'auth=a, token: S1\nLEAK'", "x'auth=[Filtered]"),
    ],
)
def test_an_argument_scrubbed_twice_is_filtered_no_less_than_before_3088(
    text: str, want: str
) -> None:
    """An argument is scrubbed as the extra data, then whole, then as the
    log: the glued pass only on the last, or the first hides the dict key
    whose value the whole scrub filters to the argument's end (#3088)."""
    event: dict[str, Any] = {"extra": {"sys.argv": [text]}}
    crash_report._scrub_event(event)
    assert event["extra"]["sys.argv"] == [want]


def _event_with(text: str) -> dict[str, Any]:
    """An event with *text* in every field :func:`crash_report._scrub_event`
    scrubs as text."""
    frame = {
        "function": "f",
        "vars": {"v": text, "r": repr(text), "b": repr(text.encode())},
    }
    return {
        "contexts": {"run": {"note": text}},
        "extra": {"sys.argv": [text], "message": text, "note": text},
        "breadcrumbs": {"values": [{"message": text, "data": {"d": text}}]},
        "exception": {
            "values": [{"type": "E", "value": text, "stacktrace": {"frames": [frame]}}]
        },
        "user": {"u": text},
        "request": {
            "headers": {"X-Note": text},
            "cookies": {"c": text},
            "data": {"d": [text]},
        },
        "spans": [{"data": {"d": text}}],
    }


def _leaves(node: Any, path: str = "") -> Iterator[tuple[str, str]]:
    """Every string of *node*, with where it is."""
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, f"{path}.{key}")
    elif isinstance(node, list):
        for i, value in enumerate(node):
            yield from _leaves(value, f"{path}[{i}]")


def _url_with_credentials(rng: Any) -> str:
    """A URL with credentials, some with a glued secret ``name=`` in them,
    over a line break, or after a glued value."""
    glue = rng.choice(["", "é", "\\xe9", "\\n", "\n", "'", "x", "\nxé"])
    name = rng.choice(["auth", "cookie", "api_key", "lane"])
    secret = "SEK" + rng.choice(["", glue + name + "=x", glue + name + ":x"])
    return (
        rng.choice(["", "fetch ", "x'", "éauth=", "a=1\\napi_key=x ", "'q'token= "])
        + rng.choice(["https://", "git+https://", "ssh://"])
        + rng.choice(["u:", "", "u:a@"])
        + secret
        + "@host/p"
        + rng.choice(["", " failed", "?token=SEK"])
    )


_URLS_WITH_A_GLUED_NAME = [
    "fetch https://u:SEKéauth=x@host/p failed",
    "fetch https://SEKécookie=x@github.com/o/r failed",
    "fetch https://u:SEK\\xe9auth=x@host/p failed",
    "fetch https://u:SEK\\napi_key=x@host/p failed",
    "fetch https://u:SEKésession=x@host/p failed",
    "fetch https://u:a@SEKéauth=x@host/p failed",
]


@pytest.mark.parametrize("text", _URLS_WITH_A_GLUED_NAME)
def test_a_url_s_credentials_with_a_glued_name_are_still_redacted(text: str) -> None:
    """The glued pass starts no name inside a URL's credentials: it would
    take the ``@host`` with the value, and the credentials before it,
    redacted after the scrub, would be sent (#3088)."""
    frame = {"function": "f", "vars": {"v": repr(text)}}
    event: dict[str, Any] = {
        "exception": {
            "values": [{"type": "E", "value": text, "stacktrace": {"frames": [frame]}}]
        },
        "breadcrumbs": {"values": [{"message": text}]},
        "extra": {"x": text, "sys.argv": [text], "message": text},
        "contexts": {"run": {"note": text}},
    }
    sent = crash_report._redact_event(event, None)
    for path, value in _leaves(sent):
        assert "SEK" not in value, (path, value)
        if path not in (
            ".exception.values[0].type",
            ".exception.values[0].stacktrace.frames[0].function",
        ):
            assert "***@" in value, (path, value)


@pytest.mark.parametrize(
    "text",
    [
        "clone\thttps://SEK@github.com/o/r",
        "clone\ngit+https://SEK@github.com/o/r",
        "bazhttps://SEK@github.com/o/r",
    ],
)
def test_a_token_user_with_letters_glued_before_the_scheme_is_redacted(
    text: str,
) -> None:
    """A ``repr()``'s ``\\t`` or ``\\n``, or a word, glued before
    ``https://`` makes the scheme read back ``thttps``: the token in the
    user part is redacted all the same, and the host and path kept (#4038)."""
    from autoware_carla_scenario.maps.source import redacted_url

    for value in (repr(text), json.dumps(text), text):
        frame = {"function": "f", "vars": {"v": value}}
        event: dict[str, Any] = {
            "exception": {"values": [{"stacktrace": {"frames": [frame]}}]},
            "extra": {"message": value},
        }
        sent = crash_report._redact_event(event, None)
        for path, leaf in _leaves(sent):
            if path.endswith(".function"):
                continue
            assert "SEK" not in leaf, (path, leaf)
            assert "***@github.com/o/r" in leaf, (path, leaf)
        logged = redacted_url(crash_report._scrub_log_text(value))
        assert logged == value.replace("SEK", "***"), logged
        # context.json: its command line, redacted as it is built.
        context = crash_report._scrubbed_context({"argv": [redacted_url(value)]})
        assert "SEK" not in json.dumps(context), context


@pytest.mark.parametrize(
    "text",
    ["clone https://u:SEK://x@github.com/o/r", "clone https://u:S/EK@github.com/o/r"],
)
def test_a_password_holding_a_raw_slash_is_redacted(text: str) -> None:
    """A password with a raw ``/`` or ``://``, not percent-encoded, is
    redacted up to its ``@``, and the host and path kept (#4042)."""
    from autoware_carla_scenario.maps.source import redacted_url

    for value in (repr(text), json.dumps(text), text):
        frame = {"function": "f", "vars": {"v": value}}
        event: dict[str, Any] = {
            "exception": {"values": [{"stacktrace": {"frames": [frame]}}]},
            "extra": {"message": value},
        }
        sent = crash_report._redact_event(event, None)
        for path, leaf in _leaves(sent):
            if path.endswith(".function"):
                continue
            assert "EK" not in leaf, (path, leaf)
            assert "u:***@github.com/o/r" in leaf, (path, leaf)
        logged = redacted_url(crash_report._scrub_log_text(value))
        assert "EK" not in logged, logged
        context = crash_report._scrubbed_context({"argv": [redacted_url(value)]})
        assert "EK" not in json.dumps(context), context


def test_a_port_followed_by_a_path_with_an_at_is_kept() -> None:
    """What #4042 redacts more leaves a ``host:port`` and its path as they
    were, an ``@`` in the path or not."""
    from autoware_carla_scenario.maps.source import redacted_url

    for text in (
        "clone https://host:8080/o/r@main",
        "https://[::1]:80/a:b@c",
        "https://h/u:me@example.com",
        "http://h:8080,https://g/o/r@v2",
    ):
        assert redacted_url(text) == text
        assert redacted_url(repr(text)) == repr(text)


def test_a_url_with_no_letters_glued_before_its_scheme_is_kept() -> None:
    """What #4038 redacts more leaves every other URL as it was."""
    from autoware_carla_scenario.maps.source import redacted_url

    for text in (
        "clone https://github.com/o/r",
        "ssh://git@github.com/o/r",
        "sftp://git@host/o/r",
        "\\tssh://git@host/o/r",
        "git@github.com:o/r.git",
    ):
        assert redacted_url(text) == text
        assert redacted_url(repr(text)) == repr(text)


@pytest.mark.parametrize(
    "source",
    [
        "git+https://${oc.env:MAP_MIRROR,huggingface.co}/datasets/A/B@main#m",
        "http://localhost:${PORT}/api/u@x",
    ],
)
def test_a_url_with_a_template_in_its_authority_is_kept(source: str) -> None:
    """A template in a URL's host or port (``${oc.env:VAR,host}``,
    ``host:${PORT}``) reads as no ``user:password``: the path after it, with
    an ``@`` in it, is kept in what a report sends (#4042)."""
    config = f"map:\n  source: {source}\n"
    assert crash_report._sent_config_yaml(config, None).decode() == config
    context = crash_report._scrubbed_context({"map": {"source": source}})
    assert context["map"]["source"] == source


def _sent_config(config: str) -> str:
    """``config.yaml`` as a report sends it, uncut."""
    return crash_report._sent_config_yaml(config, None).decode()


def _config_sent_before_3088(config: str) -> str:
    """``config.yaml`` as a report sent it before #3088, uncut."""
    from autoware_carla_scenario.maps.source import redacted_url

    return redacted_url(crash_report._scrubbed_config_yaml(config))


@pytest.mark.parametrize("text", _URLS_WITH_A_GLUED_NAME)
def test_a_config_url_s_credentials_with_a_glued_name_are_still_redacted(
    text: str,
) -> None:
    config = f"map:\n  source: {text.split()[1]}\n"
    sent = _sent_config(config)
    assert "SEK" not in sent and "***@" in sent


#: A glued value before a URL, or on a line of one a ``repr()`` joins.
_URLS_BY_A_GLUED_VALUE = [
    "'q'token= git+https://git@SEK\\napi_key=x@host/p' https://git@\\nlane=xSEK@github.com/x",
    "'q'password=SEK ssh://u:a@SEK\\ncookie:SEK@a@b/p failed",
    "'s3://u:a@SEK\\nauthor:\\xe9auth=@github.com#f",
    "a=1\\napi_key=SEK https://u:SEK@github.com/o/r failed",
]


@pytest.mark.parametrize("text", _URLS_BY_A_GLUED_VALUE)
def test_a_glued_value_by_a_url_leaves_its_credentials_redacted(text: str) -> None:
    """A glued value never takes anything of a URL, from its scheme through
    the end of its authority, as the text is sent -- escaped line breaks
    and all: it ends before the URL, or is not filtered (#3088)."""
    sent = crash_report._redact_event({"extra": {"x": text}}, None)["extra"]["x"]
    assert "SEK" not in sent and "***@" in sent, sent
    config = _sent_config(f"map:\n  source: {json.dumps(text)}\n")
    assert "SEK" not in config and "***@" in config, config


def test_a_glued_value_on_a_line_of_a_url_a_repr_joins_is_not_filtered() -> None:
    """A frame local's lines are scrubbed as lines, then written as its
    ``repr()``, where a URL's authority goes on over the ``\\n``: the glued
    pass filters nothing of it (#3088)."""
    text = "fetch https://u:SEK\nxéauth=x@host/p\nyécookie=SEK"
    sent = crash_report._redact_event({"extra": {"r": repr(text)}}, None)
    assert sent["extra"]["r"] == "'fetch https://u:***@host/p\\nyécookie=[Filtered]'"


def test_a_url_whose_scheme_is_inside_another_s_authority_is_kept_whole() -> None:
    """Every ``://`` is a URL's, the one inside an authority that goes on
    over a line break too: sent as a log, the line break ends the first,
    and the second's credentials are redacted (#3088)."""
    from autoware_carla_scenario.maps.source import redacted_url

    text = (
        "ésession='http://u:\\xe9token=x@h:8080/x\"\n"
        "x=s3://u:SEK\\xc3\\xa9session=x@a@b/o/r.git"
    )
    sent = redacted_url(crash_report._scrub_log_text(text))
    assert "SEK" not in sent and "s3://u:***@b/o/r.git" in sent, sent


#: URLs glued to the one before, a ``://`` inside its authority (#4040).
_URLS_GLUED_TO_A_URL = [
    "https://h,https://SEK@g/o/r",
    "see https://a.b;https://u:SEK@g/x",
    repr("a https://h\thttps://u:SEK@g/o/r"),
    json.dumps("a https://h\nhttps://u:SEK@g/o/r"),
]


@pytest.mark.parametrize("text", _URLS_GLUED_TO_A_URL)
def test_a_url_glued_to_the_one_before_has_its_credentials_redacted(
    text: str,
) -> None:
    """A URL whose ``://`` falls inside the authority of the one before,
    with nothing between them, is redacted in every part of a report: the
    event, the log, ``context.json``, ``config.yaml`` (#4040)."""
    from autoware_carla_scenario.maps.source import redacted_url

    sent = crash_report._redact_event({"extra": {"x": text}}, None)["extra"]["x"]
    assert "SEK" not in sent and "@g/" in sent, sent
    log = redacted_url(crash_report._scrub_log_text(text + "\n"))
    assert "SEK" not in log and "@g/" in log, log
    context = crash_report._redacted(crash_report._scrubbed_context({"argv": [text]}))
    assert "SEK" not in json.dumps(context), context
    config = _sent_config(f"map:\n  source: {json.dumps(text)}\n")
    assert "SEK" not in config and "@g/" in config, config


def test_a_config_is_sent_as_before_3088_with_spans_filtered() -> None:
    """The new pass filters ``config.yaml`` as sent before #3088 -- scrubbed,
    written anew only when that scrub changed it, its URLs' credentials
    redacted -- as text, never read or written anew: it sends what it did,
    spans of it ``[Filtered]`` (#3088)."""
    value = "\\xe9session='http://u:a@b#f'\nx=ssh://u:a@\nxécookie=SEK=@github.com/o"
    config = f"map:\n  source: {json.dumps(value)}\n"
    assert _sent_config(config) == (
        'map:\n  source: "\\\\xe9session=[Filtered]http://u:***@b#f\'\\nx=ssh://u:***@github.com/o"\n'
    )
    assert _config_sent_before_3088(config) == (
        "map:\n  source: \"\\\\xe9session='http://u:***@b#f'\\nx=ssh://u:***@github.com/o\"\n"
    )
    # A value filtered already is kept as it is: the config is still YAML.
    config = "db:\n  password: x\n  host: h\n"
    assert yaml.safe_load(_sent_config(config)) == {
        "db": {"password": "[Filtered]", "host": "h"}
    }


_LONG_KEY = "m" * 60 + " https://u:SEKRET99\tSEKRET98@host/" + "p" * 80


@pytest.mark.parametrize(
    "mapping",
    [
        # Round 8 (#3088): written anew, these split or join what the text
        # reads as one authority.
        "a: [https://u:SEKRET99,x@host]",  # a flow list
        "a: {https://u:SEKRET99,x@host: 1}",  # a flow mapping's key
        'a: "https://u:SEKRET99\\x2Fx@host/"',  # an escaped `/`
        'a: "https://u:SEKRET99\\x20x@host/"',  # an escaped blank
        "x: !!binary https://SEKRET99@host",  # base64 read leniently
        "a: 'https://u:SEKRET99\x85x@host/'",  # NEL, folded to a blank
        # Round 7: keys, written anew in another form.
        'mirrors:\n  "https://u:\\nSEKRET99@host/": 1',  # a line break
        'mirrors:\n  "https://u:\\LSEKRET99@host/": 1',  # U+2028
        f"mirrors:\n  {json.dumps(_LONG_KEY)}: 1",  # longer than 128, a tab
        'mirrors:\n  inner:\n    "https://u:\\nSEKRET99@host/": {a: 1}',
        'mirrors: !!set {"https://u:\\nSEKRET99@host/": null}',
        'mirrors: !!omap [{"https://u:\\nSEKRET99@host/": 1}]',
    ],
)
def test_a_config_only_the_new_pass_filters_is_not_written_anew(mapping: str) -> None:
    """A secret glued to a non-ASCII letter, which only the new pass
    filters, leaves the config as written: its URLs' credentials are
    redacted as before, wherever they are and however written (#3088)."""
    config = f"{mapping}\nz: 'épassword=GLUEDVALUE'\n"
    before = _config_sent_before_3088(config)
    assert "SEKRET99" not in before and "GLUEDVALUE" in before
    sent = _sent_config(config)
    assert sent == before.replace("GLUEDVALUE'", "[Filtered]"), sent


@pytest.mark.parametrize("n", [*range(44, 54), *range(23, 33)])
def test_a_config_sends_no_url_credentials_sent_before_3088_wherever_yaml_folds(
    n: int,
) -> None:
    """Where YAML breaks a long line moves where a URL's authority ends, and
    the scrub's ``[Filtered]`` moves it: filtered as text, the config sent
    holds no more of any credentials than before (#3088)."""
    for config in (
        yaml.safe_dump(
            {
                "map": {"source": "x" * n + " https://u:PASSWORD1@h\\://:SEKRET99@h\t"},
                "password": "hunter2",
            }
        ),
        yaml.safe_dump(
            {
                "map": {
                    "source": "x" * n + " épassword=GLUEDVALUE"
                    " https://u:PASSWORD1@h\t://:SEKRET99\n@h"
                }
            },
            allow_unicode=True,
        ),
    ):
        before, sent = _config_sent_before_3088(config), _sent_config(config)
        for secret in ("PASSWORD1", "SEKRET99", "hunter2"):
            assert sent.count(secret) <= before.count(secret), (secret, sent)
        assert "GLUEDVALUE" not in sent


def test_a_config_cut_is_filtered_after_the_cut() -> None:
    """Cut as before, then filtered, then cut again should the filter have
    made it longer: it sends nothing the cut left out before (#3088)."""
    config = "a: x'auth=1\n" + "b: " + "c" * 200 + "\n" + "z: x'auth=SEKRET99" + "\n"
    limit = 120
    sent = crash_report._sent_config_yaml(config, limit)
    assert len(sent) <= limit and b"SEKRET99" not in sent
    assert b"auth=[Filtered]" in sent


def test_a_glued_value_ends_before_a_url() -> None:
    """The URL kept, with the blanks before it (#3088)."""
    assert crash_report._scrub_string("a=1\\napi_key=SEK  https://h/p") == (
        "a=1\\napi_key=[Filtered]  https://h/p"
    )


@pytest.mark.xfail(strict=True, reason="sent before #3088 too, and not fixed by it")
def test_a_url_s_credentials_after_an_ellipsis_sent_before_3088_too() -> None:
    """``\\bauth=`` of a ``repr()`` pair filters ``...auth=``'s first word,
    the ``@host`` with it, as before #3088."""
    sent = crash_report._redact_event(
        {"extra": {"x": "fetch https://u:SEK...auth=x@host/p failed"}}, None
    )
    assert "SEK" not in sent["extra"]["x"]


def test_an_event_is_filtered_no_less_than_before_3088(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every field of an event sends no marker that the scrub before #3088
    filters: a run with ``last=False`` on every scrub is that scrub, and
    the full one filters each marker it does, its URLs' credentials
    redacted after (:func:`crash_report._redact_event`, #3088)."""
    import random
    import re

    from autoware_carla_scenario import crash_report_scrub

    pieces = [
        "x'", "é", "...", "\\n", "'", '"', " ", "a", ",", "\n", "password=",
        "token=", "auth=", " {password:", " token: ", "SEK", "b'", "\\t", "+",
        "-", ":", "=", "[", "(",
    ]  # fmt: skip
    rng = random.Random(30882)
    texts = []
    for _ in range(600):
        # Random pieces, then a glued name= with a secret key or name: in
        # its value, whose value goes on.
        text = rng.choice(["", "", "b'", "bytearray(b'"])  # unclosed literals
        text += "".join(rng.choice(pieces) for _ in range(rng.randint(0, 4)))
        text += rng.choice(["x'", "é", "...", "a=1\\n", "", "'"])
        text += rng.choice(["token", "auth", "password", "lane"]) + "="
        text += rng.choice(["a", "a b", "'a", "a,"])
        text += rng.choice([" {password:", ", token: ", " c={secret:", " secret: "])
        text += (
            "SEK" + rng.choice(["\n", "\\n", " "]) + "SEK" + rng.choice(["", "'", "}"])
        )
        if rng.random() < 0.4:
            text = _url_with_credentials(rng) + rng.choice([" ", "\n", ""]) + text
        texts.append(re.sub("SEK", lambda _: f"SEK{rng.randrange(10**6)}Z", text))
    after = []
    for text in texts:
        event = crash_report._redact_event(_event_with(text), None)
        after.append(dict(_leaves(event)))
    scrub = crash_report_scrub._scrub_log_text
    monkeypatch.setattr(
        crash_report,
        "_scrub_log_text",
        lambda text, continued=True, last=True: scrub(text, continued, last=False),
    )
    for text, scrubbed in zip(texts, after):
        event = crash_report._redact_event(_event_with(text), None)
        for path, before in _leaves(event):
            for marker in re.findall(r"SEK\d+Z", text):
                assert marker in before or marker not in scrubbed[path], (text, path)


def test_a_request_part_scrubbed_twice_is_filtered_no_less_than_before_3088() -> None:
    """A request's headers, cookies and data are scrubbed as the request,
    then each as a part: the glued pass only on the second (#3088)."""
    text = "bytearray(b'Api-Key=\\\\nSEKpasswd: '"
    event: dict[str, Any] = {"request": {"headers": {"X-Note": text}}}
    crash_report._scrub_event(event)
    assert event["request"]["headers"]["X-Note"] == "bytearray(b'Api-Key=[Filtered]"


def test_only_the_last_scrub_of_a_text_runs_the_glued_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of the scrubs each string of an event goes through, only the last
    runs the glued pass (``last=True``), whatever the field and however the
    text is written: else a later scrub may read less than before #3088
    (#3088).  Each string holds an id; every scrub step records the ids in
    what it reads."""
    import re

    steps: dict[str, list[str]] = {}

    def record(text: str, step: str) -> None:
        for found in set(re.findall(r"ID\d+Z", text)):
            steps.setdefault(found, []).append(step)

    log = crash_report._scrub_log_text
    argument = crash_report._scrub_argument

    def scrub_log(text: str, continued: bool = True, last: bool = True) -> str:
        record(text, "last" if last else "log")
        return log(text, continued, last)

    def scrub_argument(text: str, last: bool = True) -> str:
        record(text, "last" if last else "argument")
        return argument(text, last)

    monkeypatch.setattr(crash_report, "_scrub_log_text", scrub_log)
    monkeypatch.setattr(crash_report, "_scrub_argument", scrub_argument)
    count = iter(range(10**6))

    def texts() -> list[str]:
        """A text in every shape a string value comes in, each its own id."""
        shapes: list[Callable[[str], str]] = [
            str,
            repr,
            lambda text: repr(text.encode()),
            lambda text: repr(bytearray(text.encode())),
            lambda text: repr(text.encode())[:-1],  # unclosed
            lambda text: repr(bytearray(text.encode()))[:-2],
            lambda text: repr(text * 9)[:40] + "...",  # cut short
        ]
        return [
            shape(f"a ID{next(count)}Z{end}")
            for shape in shapes
            for end in (" b", "\nb")
        ]

    def nested() -> dict[str, Any]:
        return {"s": texts(), "d": {"t": texts(), "l": [{"u": texts()}]}}

    frame = {"function": "f", "vars": nested()}
    event: dict[str, Any] = {
        "request": {
            "url": texts(),
            "headers": nested(),
            "cookies": nested(),
            "data": nested(),
        },
        "extra": {"sys.argv": texts(), "message": texts()[1], "x": nested()},
        "user": nested(),
        "contexts": {"run": {"overrides": texts(), "note": nested()}},
        "breadcrumbs": {"values": [{"message": texts()[2], "data": nested()}]},
        "exception": {
            "values": [
                {"type": "E", "value": texts()[3], "stacktrace": {"frames": [frame]}}
            ]
        },
        "threads": {
            "values": [{"stacktrace": {"frames": [dict(frame, vars=nested())]}}]
        },
        "stacktrace": {"frames": [dict(frame, vars=nested())]},
        "spans": [{"data": nested()}],
    }
    crash_report._scrub_event(event)
    assert len(steps) > 200
    for found, taken in steps.items():
        assert taken.count("last") <= 1 and "last" not in taken[:-1], (found, taken)


@pytest.mark.parametrize(
    "text",
    [
        "épassword=\"\nabc\"'~token=\\'SEK rest",
        'x\'private_key= "a\n""~cookie=\\\'"SEK rest',
        "...password= \"a\nabc\"'+private_key=\\'a SEK rest",
        # Sent before #3088 too (QZ2, QZ3): no less is filtered.
        "  \napi_key= 'QZ1\n'\"~private_key=\\'\"QZ2\nQZ3",
    ],
)
def test_a_value_the_new_pass_leaves_open_moves_no_line_cut(text: str) -> None:
    """A value only the new pass leaves open goes on to the line its quote
    closes on, which is still read whole as before: cut there, the rest of
    it read a quoted ``'~token=`` that the whole line reads as none, and
    sent its value (#3088)."""
    import re

    before = crash_report._scrub_log_text(text, last=False)
    after = crash_report._scrub_log_text(text)
    for marker in re.findall(r"SEK|QZ\d", text):
        assert marker in before or marker not in after
    assert "SEK" not in after


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("b'\\xe9auth=a SEK'", "b'\\xe9auth=[Filtered]"),
        ("b'\\xc3\\xa9auth=a SEK'", "b'\\xc3\\xa9auth=[Filtered]"),
    ],
)
def test_a_name_glued_to_an_escaped_byte_is_filtered(text: str, want: str) -> None:
    """A ``bytes``' ``repr()`` in a log line writes a non-ASCII letter as
    escaped bytes, which glue to a name as the letter does (#3088)."""
    assert crash_report._scrub_log_text(text) == want


def test_a_log_line_is_filtered_no_less_than_before_3088() -> None:
    """Whatever the lines, they send no marker the line scrub before #3088
    (``last=False``) filters: that scrub's spans are taken with the new
    pass's, and it alone decides which lines a value goes on over and where
    the line it closes on is read from (#3088).  Values quoted over several
    lines too: key lines, then a line the quote closes on; and URLs with
    credentials."""
    import random
    import re

    from autoware_carla_scenario.maps.source import redacted_url

    pieces = [
        "password=", "auth=", "token: ", "'", '"', "...", "\\n", "é", " ",
        "x", "=", "+", "-", ":", ",", "[", "{", "(", "\n", "SEK", "n", "\\t",
    ]  # fmt: skip
    bodies = ["abc", "QUJD==", "-----BEGIN KEY-----", ""]

    def piece_line() -> str:
        return "".join(rng.choice(pieces) for _ in range(rng.randint(1, 10)))

    def value_over_lines() -> str:
        """A glued name= whose value opens a quote, key lines, then the
        line the quote closes on, with more after it."""
        quote = rng.choice("'\"")
        first = rng.choice(["", "INFO x: ", piece_line()])
        first += rng.choice(["é", "x'", "...", "\\n", "'q'", " "])
        first += rng.choice(["password", "private_key", "auth", "lane"])
        first += rng.choice(["=", "= "]) + quote + rng.choice(["", "a"])
        lines = [first] + [rng.choice(bodies) for _ in range(rng.randint(0, 2))]
        closing = rng.choice(bodies) + quote + rng.choice(["'", '"', "", " ", ","])
        closing += rng.choice(["", "~", "+", "--"]) + rng.choice(
            ["token", "cookie", "x"]
        )
        closing += rng.choice(["=", ": "]) + rng.choice(["\\'", "'", '"', ""])
        closing += "SEK" + rng.choice(["", " rest", "\nSEK"])
        return "\n".join([*lines, closing])

    rng = random.Random(3088)
    for _ in range(4000):
        if rng.random() < 0.5:
            line = value_over_lines()
        else:
            line = "\n".join(piece_line() for _ in range(rng.randint(1, 3)))
        if rng.random() < 0.2:
            line = _url_with_credentials(rng) + rng.choice([" ", ""]) + line
        line = re.sub("SEK", lambda _: f"SEK{rng.randrange(10**6)}Z", line)
        # With its URLs' credentials redacted after, as an event's are.
        before = redacted_url(crash_report._scrub_log_text(line, last=False))
        after = redacted_url(crash_report._scrub_log_text(line))
        for marker in re.findall(r"SEK\d+Z", line):
            assert marker in before or marker not in after, line


@pytest.mark.parametrize(
    "text",
    [
        "'abc' # password=hunter2",
        "b'x' # token=SEKRET",
        "bytearray(b'x') # token=SEKRET",
        "u'x'#auth=SEKRET z",
        "'x'\n# password=hunter2",
    ],
)
def test_a_literal_with_a_comment_after_it_is_scrubbed_as_text(text: str) -> None:
    """The parser takes `'abc' # ...` as the literal `'abc'`: the text is no
    repr() of it, so it is scrubbed as it is, the comment too."""
    got = _scrubbed_frame_vars({"v": text})["v"]
    assert "hunter2" not in got and "SEKRET" not in got
    assert got == crash_report._scrub_log_text(text)
    assert _scrubbed_frame_vars({"v": got}) == {"v": got}


def test_a_long_text_is_not_parsed_as_a_repr() -> None:
    text = "'" + "(" * (crash_report._LITERAL_LIMIT + 1) + "'"
    assert crash_report._literal_value(text) is None
    long_repr = repr("x" * crash_report._LITERAL_LIMIT + " token=SEKRET y")
    assert "SEKRET" not in _scrubbed_frame_vars({"v": long_repr})["v"]


@pytest.mark.parametrize(
    "text",
    [
        "'C:\\data token=SEKRET'",
        "b'\\d password=SEKRET'",
        "bytearray(b'\\d token=SEKRET')",
        "'\\d token=SEKRET",
        "'x \\q token=SEKRET y...",
    ],
)
def test_a_literal_with_an_invalid_escape_is_read_quietly(text: str) -> None:
    """The parser warns of an invalid escape (`'C:\\data'`): a SyntaxWarning,
    a DeprecationWarning before Python 3.12.  Reading a crash report's
    strings back shows none, and scrubs them the same where warnings are
    errors (#3105)."""
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        got = crash_report._scrub_string(text)
    assert [str(w.message) for w in shown] == []
    assert "SEKRET" not in got
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert crash_report._scrub_string(text) == got


_SECRET_TOKEN = "Zq7SEKRET9x"


def _secret_syntaxes(name: str) -> list[str]:
    t = _SECRET_TOKEN
    return [
        f"{name}={t}",
        f"{name}={t} more words",
        f"++{name}={t}",
        f"--{name}={t}",
        f"{name}: {t}",
        f"'{name}': '{t}'",
        f'"{name}": "{t}"',
        f"{name}='{t}'",
        f"{name}=b'{t}'",
        f'{name}="it\'s {t}"',
        f"{name}={t})",
        f"{name}={t},",
        f"C(user='u', {name}={t!r})",
        f"{{'a': {{'{name}': b'{t}'}}}}",
        f"x=1\n{name}={t} y\nz=2",
        f"'{name}={t} y'",
    ]


@pytest.mark.parametrize(
    "name",
    ["password", "db.password", "api_key", "auth", "cookie", "session",
     "private_key", "token", "github_token", "client_secret"],
)  # fmt: skip
def test_a_secret_never_survives_in_any_syntax(name: str) -> None:
    values: list[Any] = []
    for text in _secret_syntaxes(name):
        encoded = text.encode()
        values += [
            text,
            repr(text),
            repr(encoded),
            repr(bytearray(encoded)),
            repr(text + "x" * 40)[:-20] + "...",
        ]
    frame_vars = _scrubbed_frame_vars(
        {"vs": list(values), "v": dict(enumerate(values))}
    )
    assert _SECRET_TOKEN not in json.dumps(frame_vars)
    assert _SECRET_TOKEN not in json.dumps(_scrubbed_frame_vars({"s": values}))
    for text in _secret_syntaxes(name):
        assert _SECRET_TOKEN not in crash_report._scrub_log_text(text)


@pytest.mark.parametrize(
    "text",
    [
        # A cut repr is closed again dropping only a split escape.
        "'x'auth=abc...",
        "'x'token=ab...",
        "b'x'auth=abc...",
        "'x'\nauth=ab...",
        "bytearray(b'x')auth=a...",
        # A byte read back as a letter took the name's word boundary.
        repr(b"\xe9password=SEKRET z"),
        repr(bytearray(b"\xb5token=SEKRET z")),
        repr(b"\xffpassword=SEKRET z"),
        repr("\u00ea token=SEKRET z".encode() + b"\xaatoken=SEKRET z"),
    ],
)
def test_a_cut_window_or_a_high_byte_hides_no_secret(text: str) -> None:
    got = _scrubbed_frame_vars({"v": text})["v"]
    for secret in ("abc", "=ab", "=a.", "SEKRET"):
        assert secret not in got
    assert _scrubbed_frame_vars({"v": got}) == {"v": got}


def test_bytes_read_back_are_written_back_byte_for_byte() -> None:
    every = bytes(range(256))
    for value in (every, bytearray(every)):
        text = repr(value) + "token=x"
        assert _scrubbed_frame_vars({"v": repr(value)}) == {"v": repr(value)}
        got = _scrubbed_frame_vars({"v": repr(value + b" token=S z")})["v"]
        assert got == repr(value + b" token=[Filtered]"), text


@pytest.mark.parametrize(
    "name", ["password", "auth", "token", "cookie", "session", "db.password"]
)
def test_a_secret_never_survives_a_high_byte_or_a_cut_window(name: str) -> None:
    values: list[str] = []
    for high in range(0x80, 0x100):
        encoded = bytes([high]) + f"{name}={_SECRET_TOKEN} z".encode()
        values += [repr(encoded), repr(bytearray(encoded))]
        values.append(repr(b"a\n" + encoded))
    token = "Zq9"
    for start in ("'x'", '"x"', "b'x'", "bytearray(b'x')", "'x'\n", "'x\\\\"):
        for tail in range(1, len(token) + 1):
            values.append(f"{start}{name}={token[:tail]}...")
            values.append(f"{start} {name}={token[:tail]}...")
    got = _scrubbed_frame_vars({"vs": list(values)})
    dumped = json.dumps(got)
    assert _SECRET_TOKEN not in dumped
    assert f"={token[:1]}" not in dumped
    assert _scrubbed_frame_vars({"vs": list(got["vs"])}) == got


def test_a_config_that_is_no_mapping_has_its_secret_lines_filtered() -> None:
    text = "- password: leak\n- author: kept\n"
    assert crash_report._scrubbed_config_yaml(text) == (
        "- password: '[Filtered]'\n- author: kept\n"
    )
    plain = "a: 1\nlane_key: k\n"
    assert crash_report._scrubbed_config_yaml(plain) is plain


def test_scrubbing_a_dict_stops_at_its_depth_bound() -> None:
    deep: dict[str, Any] = {"password": "leak"}
    for _ in range(crash_report._SCRUB_DEPTH + 2):
        deep = {"child": deep}
    crash_report._scrub_dict(deep)
    assert "leak" in json.dumps(deep)  # beyond the bound: left as it is
    shallow = {"a": [{"b": ({"my_token": "leak"},)}]}
    crash_report._scrub_dict(shallow)
    assert shallow == {"a": [{"b": ({"my_token": "[Filtered]"},)}]}


def test_a_cut_says_how_many_bytes_it_cut_and_keeps_to_the_limit() -> None:
    from autoware_carla_scenario.crash_report_settings import _truncate

    data = bytes(range(256)) * 4  # 1024 distinct-enough bytes
    for keep_end in (False, True):
        out = _truncate(data, 100, keep_end=keep_end)
        assert len(out) == 100
        start = out.index(b"[... ")
        line = out[start:]
        if not keep_end:
            kept = out[: start - 1]  # the newline before the line
            assert data.startswith(kept) and out[start - 1 : start] == b"\n"
        else:
            line = out[: out.index(b"]\n") + 2]
            kept = out[len(line) :]
            assert data.endswith(kept)
        cut = int(line.split()[1])
        assert cut == len(data) - len(kept), keep_end
    # A limit under the line's length: the kept slice alone, never more.
    assert _truncate(data, 10) == data[:10]
    assert _truncate(data, 10, keep_end=True) == data[-10:]
    assert _truncate(data, 0, keep_end=True) == b""
    assert _truncate(data, 2000) is data


def test_a_removal_first_starts_from_all() -> None:
    every = frozenset(crash_report.ITEMS)
    for text, want in (
        ("-locals", every - {"locals"}),
        ("-locals,-log", every - {"locals", "log"}),
        ("log,-locals", frozenset({"log"})),
        ("none,-locals", frozenset()),
    ):
        settings = crash_report.read_settings({crash_report.ITEMS_ENV: text})
        assert settings.items == want, text


def test_a_normal_end_keeps_the_crash_report_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine = tmp_path / "mine"
    mine.mkdir()
    monkeypatch.setenv(crash_report.CRASH_REPORT_ENV, "1")
    monkeypatch.delenv(crash_report.DSN_ENV, raising=False)
    monkeypatch.setenv(crash_report.CRASH_REPORT_DIR_ENV, str(mine))
    monkeypatch.chdir(tmp_path)
    assert crash_report.install(["scenario"])
    try:
        (native,) = mine.iterdir()
        assert native.name.startswith("native-")
    finally:
        crash_report.uninstall()
    assert mine.is_dir() and list(mine.iterdir()) == []
    # One the reporter made is removed with its report.
    made = tmp_path / "made"
    monkeypatch.setenv(crash_report.CRASH_REPORT_DIR_ENV, str(made))
    assert crash_report.install(["scenario"])
    crash_report.uninstall()
    assert not made.exists()


def test_the_native_report_s_files_are_written_in_one_rename(
    reporter: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[str] = []

    def atomically(path: Path, data: bytes) -> None:
        written.append(path.name)
        path.write_bytes(data)

    monkeypatch.setattr(crash_report, "write_bytes_atomically", atomically)
    run_dir = reporter / "run"
    with crash_report.run_context(
        run_dir, overrides=["scenario=demo"], config_yaml="seed: 3\n"
    ):
        assert sorted(written) == ["config.yaml", "context.json", "repro.sh"]
        (native,) = (run_dir / "crash_reports").iterdir()
        assert os.access(native / "repro.sh", os.X_OK)


def test_a_case_s_own_error_is_raised_when_its_native_report_cannot_be_rewritten(
    reporter: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A batch's cases rewrite the native report it prepared; a write error
    there is logged, not raised over the case's own exception (#3361)."""
    batch = reporter / "batch"
    crash_report.set_output_dir(batch)
    with (
        pytest.raises(RuntimeError, match="the case's own error"),
        crash_report.run_context(batch, overrides=["scenario=demo"]),
    ):
        shutil.rmtree(batch / crash_report.CRASH_REPORTS_DIRNAME)
        raise RuntimeError("the case's own error")
    assert "Cannot update the native crash report" in caplog.text


@pytest.mark.parametrize("failing", ["open", "write"])
def test_a_native_report_that_cannot_be_prepared_leaves_nothing(
    reporter: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failing: str,
) -> None:
    """Nothing disarms a native report that failed part way: preparing it
    removes what it made, ``crash_reports/`` included (#3361)."""

    def no_room(*args: object, **kwargs: object) -> Any:
        raise OSError(errno.ENOSPC, "No space left on device")

    if failing == "open":
        # Shadows the builtin inside crash_report only.
        monkeypatch.setattr(crash_report, "open", no_room, raising=False)
    else:
        monkeypatch.setattr(crash_report, "write_bytes_atomically", no_room)
    out = reporter / "out"
    out.mkdir()
    crash_report.set_output_dir(out)
    assert "Cannot prepare the native crash report" in caplog.text
    assert list(out.iterdir()) == []
    # A crash_reports/ that was there already is kept.
    (out / crash_report.CRASH_REPORTS_DIRNAME).mkdir()
    crash_report.set_output_dir(out)
    assert list((out / crash_report.CRASH_REPORTS_DIRNAME).iterdir()) == []


def test_a_case_whose_config_selects_slurm_is_run_again_here() -> None:
    from omegaconf import OmegaConf

    from autoware_carla_scenario.crash_report_settings import (
        repro_overrides as settings_repro_overrides,
    )
    from autoware_carla_scenario.slurm.worker import repro_overrides

    case = {"scenario": "cut_in", "overrides": ["seed=4"]}
    slurm = OmegaConf.create({"seed": 4, "launcher": {"type": "slurm"}})
    local = OmegaConf.create({"seed": 4, "launcher": {"type": "local"}})
    assert repro_overrides(case, slurm) == [
        "scenario=cut_in",
        "seed=4",
        "launcher=local",
    ]
    assert repro_overrides(case, local) == ["scenario=cut_in", "seed=4"]
    assert repro_overrides(case, OmegaConf.create({"seed": 4})) == [
        "scenario=cut_in",
        "seed=4",
    ]
    assert settings_repro_overrides("s", ["launcher=slurm"], "slurm") == [
        "scenario=s",
        "launcher=local",
    ]


def test_a_secret_quoted_by_an_exception_is_sent_filtered_and_written_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exception's message can quote an override: the sent traceback.txt
    and the event's exception value filter it, the written traceback.txt
    keeps it (#2939)."""
    from sentry_sdk.transport import Transport

    sent: list[Any] = []

    class Recorder(Transport):
        def capture_envelope(self, envelope: Any) -> None:
            sent.append(envelope)

    with _installed(tmp_path, monkeypatch):
        sentry_sdk.get_client().transport.upstream = Recorder()  # type: ignore[union-attr]
        report = crash_report.capture(_caught("bad db.password=HUNTER5 here"))
    assert report is not None
    assert "db.password=HUNTER5" in (report / "traceback.txt").read_text()
    (envelope,) = sent
    for item in envelope.items:
        assert b"HUNTER5" not in item.get_bytes(), item.headers
    files = {
        item.headers["filename"]: item.get_bytes().decode()
        for item in envelope.items
        if item.type == "attachment"
    }
    assert "bad db.password=[Filtered]" in files["traceback.txt"]
    (value,) = envelope.get_event()["exception"]["values"]
    assert value["value"] == "bad db.password=[Filtered]"


def test_a_long_dotted_log_line_is_scrubbed_in_linear_time() -> None:
    """_LOG_NAME no longer starts a match inside a dotted name (#2939)."""
    import time

    for line in (
        "a." * 40000,
        "a-" * 40000,
        "a." * 40000 + "password=leak",
    ):
        start = time.monotonic()
        scrubbed = crash_report._scrub_log_text(line)
        assert time.monotonic() - start < 2.0
        assert "leak" not in scrubbed


def test_a_log_line_of_signs_is_scrubbed_in_linear_time() -> None:
    """A run of ``+`` and ``~`` no longer starts a match after each of its
    signs, each scanning the rest of the run (#2948)."""
    import time

    for line in (
        "+~" * 40000,
        "~+" * 40000,
        "+~-" * 30000,
        "+~" * 40000 + "a",
        "+~" * 40000 + "password=leak",
        "x " + "+~" * 40000 + "db.password=leak",
    ):
        start = time.monotonic()
        scrubbed = crash_report._scrub_log_text(line)
        assert time.monotonic() - start < 2.0
        assert "leak" not in scrubbed


def test_a_log_line_of_urls_by_glued_values_is_scrubbed_in_linear_time() -> None:
    """A glued value cut before a URL leaves the rest of the line to be
    read: the next `` name=`` is not searched for again from each (#3088)."""
    import time

    for unit in ("x'token=a https://u@h/ ", "https://u:éauth=x@h ", "a://"):
        line = unit * (160000 // len(unit)) + "x'password=leak"
        start = time.monotonic()
        scrubbed = crash_report._scrub_log_text(line)
        assert time.monotonic() - start < 2.0
        assert "leak" not in scrubbed


#: The pattern _log_assignments() reads as, in linear time (#2948).
_OLD_LOG_ASSIGN = r"(?<![\w'\".\-/@])(['\"]?)[+~-]*([A-Za-z_][\w.\-/@]*)=(?!=)"


def test_log_assignments_finds_what_the_pattern_finds() -> None:
    """Every ``name=`` the pattern found, at the same place, with the same
    quote and name, in lines of the characters that decide them (``\\w``
    among them a Unicode one, and a Kelvin sign, which ``lower()`` makes an
    ASCII ``k``, a superscript two, which is one, and a combining accent,
    which is not)."""
    import random
    import re

    pattern = re.compile(_OLD_LOG_ASSIGN)
    alphabet = list("+~-=_aZk.'\"/@ 9\u00e9\u212a\u0130\u00b2\u0301\t,:x")
    rng = random.Random(2948)
    for _ in range(20000):
        line = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 24)))
        want = [
            (m.start(), m.end(), m.group(1), m.group(2)) for m in pattern.finditer(line)
        ]
        assert crash_report._log_assignments(line) == want, line


@pytest.mark.parametrize(
    "line",
    [
        "a~----db.password=leak",
        "+~db.password=leak",
        "x ++db.password=leak",
        "'--db.password=le ak'",
        'run "~token=leak"',
    ],
)
def test_a_signed_secret_name_in_a_log_line_is_filtered(line: str) -> None:
    assert "leak" not in crash_report._scrub_log_text(line)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            "INFO run ++api_token==QFPRSRQQCZWN server.host=x",
            "INFO run ++api_token=[Filtered] server.host=x",
        ),
        ("INFO run db.password==abcdef x=1", "INFO run db.password=[Filtered] x=1"),
        ("INFO run --token===abc x=1", "INFO run --token=[Filtered] x=1"),
        ("INFO run 'db.password==a b' x=1", "INFO run 'db.password=[Filtered]' x=1"),
        ('INFO ["--password==abc", "x=1"]', 'INFO ["--password=[Filtered]", "x=1"]'),
        # Glued to a quote, the second pass's name= (#3088).
        ("INFO x'api_token==SECRET y=1", "INFO x'api_token=[Filtered] y=1"),
    ],
)
def test_a_secret_value_starting_with_equals_is_filtered(
    line: str, expected: str
) -> None:
    """A secret name's ``==`` is its ``=`` and a value that starts with
    ``=`` (#4013)."""
    assert crash_report._scrub_log_text(line) == expected
    sent = crash_report._sent_log_text((line + "\n").encode(), None)
    assert sent.decode() == expected + "\n"


@pytest.mark.parametrize(
    "line",
    ["if x==1 and y==2: z", "a==b c==d", "INFO count==3 'n==4' x'k==5", "x=1 y==2"],
)
def test_a_comparison_of_no_secret_is_kept(line: str) -> None:
    """A ``name==`` named like no secret is a comparison, kept (#4013)."""
    assert crash_report._scrub_log_text(line) == line


def test_log_assignments_reads_a_secret_name_equals_as_an_assignment() -> None:
    """:func:`_log_assignments` finds what the pattern does, and a
    secret-named ``name==`` too, as ``name=`` with a value from the second
    ``=`` (#4013): checked against a reading of each position in turn."""
    import random
    import re

    candidate = re.compile(r"(?<![\w'\".\-/@])(['\"]?)[+~-]*([A-Za-z_][\w.\-/@]*)=")

    def reference(line: str) -> list[tuple[int, int, str, str]]:
        found = []
        pos = 0
        while pos < len(line):
            m = candidate.match(line, pos)
            if m is not None and (
                line[m.end() : m.end() + 1] != "="
                or crash_report._key_named_like_a_secret(m.group(2))
            ):
                found.append((m.start(), m.end(), m.group(1), m.group(2)))
                pos = m.end()
            else:
                pos += 1
        return found

    pieces = ["token", "password", "db.", "x", "=", "==", "+", "~", "-", "'", '"']
    pieces += ["/", "@", " ", "_", "9", "\u00e9"]
    rng = random.Random(4013)
    for _ in range(20000):
        line = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 12)))
        assert crash_report._log_assignments(line) == reference(line), line


def test_a_log_line_of_signs_before_a_long_name_equals_is_read_in_linear_time() -> None:
    """The name of a ``name==`` is checked once, not again from each sign of
    the run before it (#4013): about 30 seconds otherwise."""
    import time

    for line in (
        "+" * 40000 + "a" * 40000 + "==x",
        "+~" * 20000 + "db." * 13000 + "password==leak",
        "x'" + "a" * 80000 + "==x",
        "token==leak " * 20000,
    ):
        start = time.monotonic()
        scrubbed = crash_report._scrub_log_text(line)
        assert time.monotonic() - start < 2.0
        assert "leak" not in scrubbed


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("--password: x", "--password: [Filtered]"),
        ("key=val --password: x", "key=val --password: [Filtered]"),
        ("--db.password: x", "--db.password: [Filtered]"),
        (".password: x", ".password: [Filtered]"),
        ("- password: x", "- password: [Filtered]"),
        ("db.password: x", "db.password: [Filtered]"),
        ("x-api-token: y", "x-api-token: [Filtered]"),
        ("----password: x", "----password: [Filtered]"),
        ("----password=a b", "----password=[Filtered]"),
        ("bad line '--password: hunter2'", "bad line '--password: [Filtered]"),
        ("x+password: y", "x+password: [Filtered]"),
        ("b'db.password: x'", "b'db.password: [Filtered]"),
        ("x'--password: x", "x'--password: [Filtered]"),
        ("x 1.password: x", "x 1.password: [Filtered]"),
        ("2fa-token: x", "2fa-token: [Filtered]"),
        ("a+----password: x", "a+----password: [Filtered]"),
        ("a.session: x", "a.session: [Filtered]"),
        ("author: kept", "author: kept"),
        ("max_tokens+x: kept", "max_tokens+x: kept"),
        ("\u0130-auth: x", "\u0130-auth: [Filtered]"),
    ],
)
def test_a_secret_name_after_a_dash_or_dot_is_filtered(text: str, want: str) -> None:
    assert crash_report._scrub_log_text(text) == want


@pytest.mark.parametrize(
    "name",
    ["api-key", "X-Api-Key", "x_api_key", "private-key", "access-key",
     "proxy_authorization", "Proxy-Authorization", "xsrf_token", "set-cookie"],
)  # fmt: skip
def test_a_denylisted_name_is_a_secret_with_either_separator(name: str) -> None:
    """``-`` and ``_`` count alike in the exact names (#3214)."""
    assert crash_report._named_like_a_secret(name)


def test_hyphenated_secret_names_are_filtered_in_arguments_logs_and_config() -> None:
    from autoware_carla_scenario import crash_report_scrub as scrub

    assert scrub._scrub_argument("--api-key=abc") == "--api-key=[Filtered]"
    assert scrub._scrub_argument("+server.api-key=abc") == (
        "+server.api-key=[Filtered]"
    )
    assert "abc123" not in scrub._scrub_log_text("X-Api-Key: abc123")
    assert "abc" not in scrub._scrub_text(repr({"x-api-key": "abc"}))
    scrubbed = yaml.safe_load(
        crash_report._scrubbed_config_yaml("server:\n  api-key: abc\n  lane: 3\n")
    )
    assert scrubbed == {"server": {"api-key": "[Filtered]", "lane": 3}}


@pytest.mark.parametrize("depth", [1, 10, 11, 50, 150])
def test_config_yaml_is_filtered_however_deep_the_secret_is(depth: int) -> None:
    """Not only the 10 levels an event's locals are walked (#3214)."""
    config: dict[str, Any] = {"password": "hunter2", "speed": 5}
    for level in range(depth - 1):
        config = {f"k{level}": [config]}
    text = crash_report._scrubbed_config_yaml(yaml.safe_dump(config))
    assert "hunter2" not in text
    assert "speed: 5" in text


def test_a_recursive_config_yaml_is_filtered_and_ends() -> None:
    text = "a: &loop\n  password: hunter2\n  again: [*loop]\n"
    assert "hunter2" not in crash_report._scrubbed_config_yaml(text)


def test_event_locals_are_still_walked_only_ten_levels_deep() -> None:
    nested: dict[str, Any] = {"password": "hunter2"}
    for level in range(crash_report._SCRUB_DEPTH):
        nested = {f"k{level}": nested}
    crash_report._scrub_dict(nested)
    assert "hunter2" in repr(nested)


def test_key_and_sid_are_not_filtered_and_auth_only_as_the_whole_name() -> None:
    """``key`` and ``sid`` are not in the denylist, as the docs say: a
    control's ``key`` names a config key (#3968).  ``auth`` is, as the whole
    name only."""
    from autoware_carla_scenario.crash_report_scrub import (
        _name_is_secret,
        _scrub_argument,
        _scrub_log_text,
    )

    for name in ("key", "KEY", "sid", "lane_key", "inside", "author", "keys"):
        assert not _name_is_secret(name), name
    for name in ("auth", "Auth", "api_key", "access_key", "github_token"):
        assert _name_is_secret(name), name
    assert _scrub_log_text("key=a sid=b auth=c") == "key=a sid=b auth=[Filtered]"
    assert _scrub_argument("+db.key=a") == "+db.key=a"


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("x=1 db.password=a b==c next=2", "x=1 db.password=[Filtered] next=2"),
        ("db.password=hunter2 rest==x tail", "db.password=[Filtered]"),
        ("password=a b==c ++d==e f=1", "password=[Filtered] f=1"),
        # A comparison after a secret value is filtered with it: it may be
        # of the value (#4028).
        ("token=abc assert a==b", "token=[Filtered]"),
        # A secret-named name== still ends the value, filtered itself (#4013).
        ("password=a b==c token==d e=1", "password=[Filtered] token=[Filtered] e=1"),
        ("password=a b==c +api_token==d", "password=[Filtered] +api_token=[Filtered]"),
        # Glued to a quote, the second pass's name= (#3088).
        ("x'password=a b==c next=2", "x'password=[Filtered] next=2"),
        # Up to the line's end only.
        ("token=a b==c\nnext b==c", "token=[Filtered]\nnext b==c"),
        # Never anything of a URL, whose credentials are redacted after.
        ("token=a b==c https://u:p@h/ x", "token=[Filtered] https://u:p@h/ x"),
        # A blank kept before it.
        ("password=a x==1 =s3://u:p@h", "password=[Filtered] s3://u:p@h"),
        # A quoted value too, its quotes filtered with it.
        ('password="a b" x==1 y', "password=[Filtered]"),
    ],
)
def test_a_comparison_does_not_end_a_secret_value(line: str, expected: str) -> None:
    """A `` name==`` named like no secret is no override: the secret value
    before it goes on over it, to the next `` name=`` (#4028)."""
    assert crash_report._scrub_log_text(line) == expected
    sent = crash_report._sent_log_text((line + "\n").encode(), None)
    assert sent.decode() == expected + "\n"
    event: dict[str, Any] = {
        "extra": {"message": line},
        "breadcrumbs": {"values": [{"message": line}]},
        "exception": {"values": [{"value": line}]},
    }
    crash_report._scrub_event(event)
    assert event["extra"]["message"] == expected
    assert event["breadcrumbs"]["values"][0]["message"] == expected
    assert event["exception"]["values"][0]["value"] == expected


@pytest.mark.parametrize(
    "line",
    ["x=1 y=a b==c z=2", "user=a b==c", "assert a==b", "if x==1 and y==2: z"],
)
def test_a_comparison_after_no_secret_value_is_kept(line: str) -> None:
    """Only a secret value goes on over a comparison (#4028)."""
    assert crash_report._scrub_log_text(line) == line


def test_a_secret_value_over_many_comparisons_is_read_in_linear_time() -> None:
    """The next `` name=`` is searched for on from each comparison, not
    again from the value's start (#4028)."""
    import time

    def seconds(unit: str, count: int) -> float:
        line = "password=x" + unit * count + " leak"
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            scrubbed = crash_report._scrub_log_text(line)
            best = min(best, time.perf_counter() - start)
        if "://" not in unit:  # never a URL's, nor what follows it
            assert "leak" not in scrubbed
        return best

    units = [" a==", " +~a==", " a==1 password=x", " a==1 https://h/"]
    units.append(" a==1 https://h/ x'token=a")  # values cut before a URL
    for unit in units:
        count = 40000 // len(unit)
        small = seconds(unit, count // 8)
        assert seconds(unit, count) < max(16 * small, 0.5), unit


def test_many_values_on_one_long_line_are_read_past_comparisons_in_linear_time() -> (
    None
):
    """The end of a line is searched for once, not again from each value
    on it (#4028): about 5 seconds otherwise for 1.6 million characters."""
    import time

    from autoware_carla_scenario import crash_report_scrub as scrub

    def seconds(count: int) -> float:
        text = "token=[Filtered] a==1 " * count
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            scrubbed = scrub._past_comparisons(text)
            best = min(best, time.perf_counter() - start)
        assert scrubbed == " ".join(["token=[Filtered]"] * count)
        return best

    small = seconds(5_000)
    # 16 times as long a line: about 16 times as long, about 60 times when
    # the end of the line is searched for from each value.
    assert seconds(80_000) < max(32 * small, 0.5)


def test_the_comparison_pass_only_takes_characters_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What :func:`_past_comparisons` makes of the scrub's output is that
    output with characters taken out, each run of them right after a
    ``[Filtered]`` (#4028): it sends nothing the scrub before it did not."""
    import random
    import re

    from autoware_carla_scenario import crash_report_scrub as scrub

    def taken_out_after_filtered(before: str, after: str) -> bool:
        # `after` split at its [Filtered]: `before` is the same parts, each
        # [Filtered] followed by whatever was taken out -- after a blank
        # kept before a URL, when the part starts with one.
        first, *rest = after.split(scrub._FILTERED)
        pattern = re.escape(first)
        for part in rest:
            taken = "(?s:.*?)" + re.escape(part)
            if part[:1] in (" ", "\t"):
                taken = f"(?:{taken}|{re.escape(part[0])}(?s:.*?){re.escape(part[1:])})"
            pattern += re.escape(scrub._FILTERED) + taken
        return re.fullmatch(pattern, before) is not None

    pieces = ["password=", "token=", "db.password=", " b==", " x==y", " a==1"]
    pieces += [" auth: ", " e=f", "'", '"', " ", "\t", "\n", "+api_token==", "é"]
    pieces += [" https://u:p@h/", "s3://h", "\\'", "[Filtered]", "x=", "=="]
    rng = random.Random(4028)
    lines = []
    for _ in range(4000):
        parts = []
        for k in range(rng.randint(1, 10)):
            parts.append(rng.choice(pieces))
            if rng.random() < 0.6:
                parts.append(f"M{k}")
        lines.append("".join(parts))
    real = scrub._past_comparisons
    # Without the step after it (#4033), which reads the text it sends.
    monkeypatch.setattr(scrub, "_swallowed_quote_cuts", lambda *_: [])
    changed = 0
    for line in lines:
        after = scrub._scrub_log_text(line)
        monkeypatch.setattr(scrub, "_past_comparisons", lambda text: text)
        before = scrub._scrub_log_text(line)
        monkeypatch.setattr(scrub, "_past_comparisons", real)
        assert real(before) == after, line
        assert taken_out_after_filtered(before, after), (line, before, after)
        changed += before != after
    assert changed > 100


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("token=abc 'db.password=foo bar=baz'", "token=[Filtered]'"),
        ("password=a 'token=d e=f' g=h", "password=[Filtered]' g=h"),
        ('password=a "token=d e=f', "password=[Filtered]"),
        (
            "INFO token=abc 'db.password=foo bar=baz' tail=1",
            "INFO token=[Filtered]' tail=1",
        ),
        ('token=abc\t"api_key=1 x=2", next', 'token=[Filtered]", next'),
        (
            "token=abc 'db.password=foo bar=baz'\nx=1 'y z'",
            "token=[Filtered]'\nx=1 'y z'",
        ),
    ],
)
def test_a_quoted_secret_inside_an_unquoted_one_is_filtered_to_its_closing_quote(
    text: str, expected: str
) -> None:
    """A quoted secret-named ``name=`` that starts inside the value of an
    unquoted one, which the scrub ends at a `` name=`` inside the quotes,
    is filtered on to its closing quote, or its line's end: in the log, a
    breadcrumb's message and a captured log record's (#4033)."""
    assert crash_report._scrub_log_text(text) == expected
    event: dict[str, Any] = {
        "extra": {"message": text},
        "breadcrumbs": {"values": [{"message": text}]},
    }
    crash_report._scrub_event(event)
    assert event["extra"]["message"] == expected
    assert event["breadcrumbs"]["values"][0]["message"] == expected
    assert crash_report._sent_log_text(text.encode(), None).decode() == expected


def test_a_secret_name_inside_a_value_is_filtered_in_a_captured_message() -> None:
    """A captured log record's message, scrubbed as extra data first, loses
    what the log's scrub of it does after a ``[Filtered]``: a secret
    ``name: `` inside a secret value, to the line's end (#4033)."""
    text = "password=a auth: d x=1 tail\nnext=1"
    event: dict[str, Any] = {"extra": {"message": text}}
    crash_report._scrub_event(event)
    assert event["extra"]["message"] == "password=[Filtered]\nnext=1"
    assert crash_report._scrub_log_text(text) == "password=[Filtered]\nnext=1"


@pytest.mark.parametrize(
    "text",
    [
        "x=1 'user=foo bar=baz'",
        "x=1 'user=foo bar=baz' tail=2",
        "token=abc 'user=foo bar=baz'",
        "token=abc it's x=1 'y z'",
        "token=abc 'db.password=foo' bar=baz 'kept'",
    ],
)
def test_quoted_text_after_a_value_it_does_not_hold_is_kept(text: str) -> None:
    """Only a secret value whose opening quote a ``[Filtered]`` holds goes
    on to its closing quote: quoted text after a value named like no
    secret, of a quoted name named like none, or after a quoted secret
    value closed inside the ``[Filtered]``, is kept as before (#4033)."""
    from autoware_carla_scenario import crash_report_scrub as scrub

    before = scrub._past_doubled_quotes(
        scrub._past_comparisons(crash_report._scrub_log_text(text, last=False))
    )
    assert crash_report._scrub_log_text(text) == before
    event: dict[str, Any] = {"extra": {"message": text}}
    crash_report._scrub_event(event)
    assert event["extra"]["message"] == before


def test_a_quoted_secret_inside_a_value_is_not_filtered_into_a_url() -> None:
    """The rest of the quoted value ends before a URL, whose credentials
    are redacted after the scrub (#4033)."""
    from autoware_carla_scenario.maps.source import redacted_url

    text = "token=abc 'db.password=foo bar=baz https://u:pw@host/x q'"
    scrubbed = crash_report._scrub_log_text(text)
    assert scrubbed == "token=[Filtered] https://u:pw@host/x q'"
    assert redacted_url(scrubbed) == "token=[Filtered] https://u:***@host/x q'"


def test_the_swallowed_quote_step_only_takes_characters_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What the scrub sends with the step of #4033 is what it sends without
    it, with characters taken out, each run of them right after a
    ``[Filtered]``, on as many lines: it sends nothing more."""
    import random
    import re

    from autoware_carla_scenario import crash_report_scrub as scrub

    def taken_out_after_filtered(before: str, after: str) -> bool:
        # `before` is `after` split at its [Filtered], each [Filtered]
        # followed by whatever was taken out on its line.
        first, *rest = after.split(scrub._FILTERED)
        pattern = re.escape(first)
        for part in rest:
            pattern += re.escape(scrub._FILTERED) + "[^\\n]*?" + re.escape(part)
        return re.fullmatch(pattern, before, re.DOTALL) is not None

    pieces = ["password=", "token=", "db.password=", " b==", " auth: ", " e=f"]
    pieces += ["'", '"', "'\"'\"'", "\\'", "''", " ", "\t", "\n", "é", "x='"]
    pieces += [" https://u:p@h/", " 'api_key=", ' "token=', " 'user=", "[Filtered]"]
    rng = random.Random(4033)
    real = scrub._swallowed_quote_cuts
    changed = 0
    for _ in range(4000):
        parts = []
        for k in range(rng.randint(1, 10)):
            parts.append(rng.choice(pieces))
            if rng.random() < 0.6:
                parts.append(f"M{k}")
        text = "".join(parts)
        after = scrub._scrub_log_text(text)
        monkeypatch.setattr(scrub, "_swallowed_quote_cuts", lambda *_: [])
        before = scrub._scrub_log_text(text)
        monkeypatch.setattr(scrub, "_swallowed_quote_cuts", real)
        assert after.count("\n") == before.count("\n"), (text, before, after)
        assert taken_out_after_filtered(before, after), (text, before, after)
        changed += before != after
    assert changed > 30


def test_only_what_follows_a_filtered_is_taken_out() -> None:
    """:func:`_removed_after_filtered` keeps a line that differs otherwise,
    or would lose anything of a URL (#4033)."""
    from autoware_carla_scenario import crash_report_scrub as scrub

    take = scrub._removed_after_filtered
    assert take("a=[Filtered] b c\nd", "a=[Filtered]\nd") == "a=[Filtered]\nd"
    assert take("a=[Filtered] b c", "a=[Filtered] c") == "a=[Filtered] c"
    assert take("a=[Filtered] b c", "x=[Filtered]") == "a=[Filtered] b c"
    assert take("a=[Filtered] b c", "a=[Filtered] b") == "a=[Filtered] b c"
    assert take("a=[Filtered] b", "a=[Filtered] b [Filtered]") == "a=[Filtered] b"
    assert take("a=[Filtered] b\nc", "a=[Filtered]") == "a=[Filtered] b\nc"
    url = "a=[Filtered] s://u:p@h/ c"
    assert take(url, "a=[Filtered] c") == url
    assert take("s://u:p[Filtered] b c", "s://u:p[Filtered] c") == (
        "s://u:p[Filtered] b c"
    )


def test_many_quoted_secrets_inside_values_are_read_in_linear_time() -> None:
    """A line of many quoted secret values that ``[Filtered]`` values hold
    the opening quote of is read once from each (#4033)."""
    import time

    def seconds(count: int) -> float:
        text = (
            "token=a 'password=b c=d' "
            + "token=a 'x=1' \\'api_key=b c=d' e=f " * count
            + "token=a 'password=b c=d' " * count
        )
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            crash_report._scrub_event({"extra": {"message": text}})
            best = min(best, time.perf_counter() - start)
        return best

    small = seconds(500)
    assert seconds(8_000) < max(32 * small, 0.5)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # A quoted repr() key of any characters, checked as a dict key is.
        ("{'db password': 'hunter2'}", "{'db password': [Filtered]}"),
        (
            '{"Secret Key": "hunter2", "lane": 3}',
            '{"Secret Key": [Filtered], "lane": 3}',
        ),
        ("{'aws:secret': 'x'}", "{'aws:secret': [Filtered]}"),
        ("{'2fa_token': 'x'}", "{'2fa_token': [Filtered]}"),
        ("{'$password': 'x'}", "{'$password': [Filtered]}"),
        ("{'\u00c4Password': 'x'}", "{'\u00c4Password': [Filtered]}"),
        ("{'it\\'s a secret': 'x'}", "{'it\\'s a secret': [Filtered]}"),
        ('{"it\'s a secret": "x", "a": 1}', '{"it\'s a secret": [Filtered], "a": 1}'),
        # A ('name', value) pair: an OrderedDict before 3.12, headers.
        (
            "OrderedDict([('password', 'hunter2')])",
            "OrderedDict([('password', [Filtered])])",
        ),
        (
            "[('Authorization', 'Bearer x'), ('Accept', 'json')]",
            "[('Authorization', [Filtered]), ('Accept', 'json')]",
        ),
        ('("api token", b"x")', '("api token", [Filtered])'),
        # A name: value whose name is a phrase.
        ("Secret Key: hunter2", "Secret Key: [Filtered]"),
        ("AWS Secret Access Key: hunter2", "AWS Secret Access Key: [Filtered]"),
        ("API Token: x", "API Token: [Filtered]"),
        # Blanks around the =, a quote after the colon.
        ("password = hunter2", "password =[Filtered]"),
        ("my_token  =  x y", "my_token  =[Filtered]"),
        ("password\t=x", "password\t=[Filtered]"),
        ('password:"hunter2"', "password:[Filtered]"),
        ("password:'hunter2' x", "password:[Filtered]"),
        (
            'error at line 3: password = "hunter2"',
            "error at line 3: password =[Filtered]",
        ),
        ("password = a b==c next=2", "password =[Filtered] next=2"),
        ("password=hunter2", "password=[Filtered]"),
    ],
)
def test_a_secret_name_the_dict_walk_filters_is_filtered_in_text(
    text: str, expected: str
) -> None:
    """A name the dict walk reads as a secret is one in a ``repr()`` and a
    log line too: a quoted key of any characters, a ``('name', value)``
    pair, a ``name: value`` whose name is a phrase, a ``name = value`` and
    a ``name:"value"`` (#4073)."""
    from autoware_carla_scenario.crash_report_scrub import _scrub_log_text

    assert _scrub_log_text(text) == expected
    sent = crash_report._sent_log_text((text + "\n").encode(), None)
    assert sent.decode() == expected + "\n"


@pytest.mark.parametrize(
    "text",
    [
        "ERROR: token expired",
        "INFO the token was refreshed at: noon",
        "Retry the token refresh, attempt: 3",
        "a == b",
        "token == expected",
        "if token == expected: x",
        "token != x",
        "token += 1",
        "x = 1 count = 3",
        "{'a b': 'x', 'c': 'token'}",
        "('lane count', 3)",
        "OrderedDict([('lane', 'x'), ('speed', 3)])",
        "Don't, it's fine: really",
        "url https://h:443/token x",
        "time 12:00 token:abc",
        "('a', 'b') 'x': 'password'",
    ],
)
def test_text_named_like_no_secret_by_the_wider_grammar_is_kept(text: str) -> None:
    """The quoted keys, pairs, phrases and blanks read as names since #4073
    filter nothing named like no secret: prose with ``token`` after its
    colon, comparisons, a blank-separated ``name =`` of no secret, a key or
    pair whose name holds no secret (#4073)."""
    from autoware_carla_scenario.crash_report_scrub import _scrub_log_text

    assert _scrub_log_text(text) == text


def test_the_wider_grammar_keeps_what_was_filtered_before() -> None:
    """A single word before a colon is read as before (#2725): a phrase
    only adds names, and ``password_hint`` holds ``password``, as
    ``password_file`` does, on purpose; a quoted key named like no secret
    is read inside too, as before (#4073)."""
    from autoware_carla_scenario.crash_report_scrub import _scrub_log_text

    assert _scrub_log_text("Failed to read token: file not found") == (
        "Failed to read token: [Filtered]"
    )
    assert _scrub_log_text("password_hint: x") == "password_hint: [Filtered]"
    assert _scrub_log_text("{'password_hint': 'x'}") == "{'password_hint': [Filtered]}"
    assert _scrub_log_text("Basic auth: x") == "Basic auth: [Filtered]"
    # The whole phrase is checked as a dict key is: `auth` only whole.
    assert _scrub_log_text("Basic Auth header: x") == "Basic Auth header: x"
    assert "SEK" not in _scrub_log_text("{'x auth=SEK': 1}")
    assert _scrub_log_text("x 'token=a b'") == "x 'token=[Filtered]'"


def test_a_frame_local_s_repr_with_a_spaced_secret_key_is_filtered() -> None:
    """Through the SDK's serializer: a local whose ``repr()`` holds a quoted
    key with a space is filtered as one without (#4073)."""
    from sentry_sdk.serializer import serialize

    class Local:
        def __repr__(self) -> str:
            return "{'api token': 'hunter7', 'apiToken': 'hunter8'}"

    frame = {"function": "f", "vars": {"v": Local()}}
    event = serialize(
        {"exception": {"values": [{"type": "E", "stacktrace": {"frames": [frame]}}]}}
    )
    sent = crash_report._redact_event(event, None)
    (value,) = sent["exception"]["values"]
    assert value["stacktrace"]["frames"][0]["vars"]["v"] == (
        "{'api token': [Filtered], 'apiToken': [Filtered]}"
    )


@pytest.mark.parametrize(
    "unit",
    [
        "'a b ",  # quotes no colon follows
        "\"a 'b ",
        "('a ",  # pairs no comma closes
        "('a' ",
        "'a\\' ",  # escaped quotes
        '\\"a ',  # quotes after a backslash, which open no name
        "x\\'b ",
        "x y z: ",  # phrases before colons
        "a a a a ",  # a phrase no colon ends
        "token \t ",  # blanks before no =
        "token == ",  # comparisons
        "{'x': 1, ",  # keys named like no secret
        "'",  # the reviewer's runs
        "\\'",
        "('",
        "a b c d : ",
        " = = = ",
        "password = ",  # secret names with blanks before =
        "'db password': ",  # secret wide keys
        "Secret Key: ",
    ],
)
def test_the_wider_names_are_read_in_linear_time(unit: str) -> None:
    """The quoted names, pairs, phrases and blanks of #4073 keep the scrub
    linear: each quote, word and blank is read from once."""
    import time

    def seconds(count: int) -> float:
        text = unit * count + "password=leak"
        best = float("inf")
        for _ in range(3):
            start = time.perf_counter()
            scrubbed = crash_report._scrub_log_text(text)
            best = min(best, time.perf_counter() - start)
        assert "leak" not in scrubbed
        return best

    small = seconds(1_000)
    assert seconds(16_000) < max(48 * small, 0.5)


def test_the_wider_names_never_send_what_the_scrub_before_filtered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The names read since #4073 are filtered after the scrub, on what it
    sends (:func:`_wider_filtered`): a wide key before a log line's own
    secret (``'db password': password: x``) never sends a secret the scrub
    without them filters.  Random texts of wide keys and pairs, then
    ``name: ``, ``name=``, ``name =``, ``--name`` and a PEM-like value over
    lines, each secret a marker of its own."""
    import random

    from autoware_carla_scenario import crash_report_scrub as scrub

    prefixes = [
        "'db password': ",
        "'api token': ",
        "Invalid value for 'secret key': ",
        "{'my token': ",
        "('password', ",
        "'x': ",
        "OrderedDict([('auth', ",
        "b'",
        "Secret Key: ",
        "password = ",
        "",
    ]
    forms = [
        "password: {}",
        "token: {} {}",
        "password={} {}",
        "token=a {} {}",
        "--password {}",
        "b'token={} {}' tail {}",
        "Secret Key: {}",
        "password = {} {}",
        'password:"{}"',
        "'db.password={} {}' x=1",
        "password: '{}\n{}\n{}'\n}}",
        "https://u:{}@h/ x",
        "{}",
    ]
    rng = random.Random(4073)
    texts = []
    for _ in range(3000):
        parts = []
        for _ in range(rng.randint(1, 3)):
            parts.append(rng.choice(prefixes))
            form = rng.choice(forms)
            parts.append(form.format(*["SEK"] * form.count("{}")))
            parts.append(rng.choice(["", " ", ", ", "\n", "' ", ") "]))
        text = "".join(parts)
        count = 0
        while "SEK" in text:  # each secret a marker of its own
            text = text.replace("SEK", f"M{count:04d}Q", 1)
            count += 1
        texts.append(text)

    def markers(scrubbed: str) -> set[str]:
        return set(re.findall(r"M\d{4}Q", scrubbed))

    scrubs: tuple[Callable[[str], str], ...] = (
        scrub._scrub_log_text,
        scrub._scrub_argument,
        crash_report._scrub_string,
        lambda text: crash_report._scrub_string(repr(text)),
    )
    now = [[markers(fn(text)) for fn in scrubs] for text in texts]
    monkeypatch.setattr(scrub, "_wider_filtered", lambda text, argument=False: text)
    for text, sent in zip(texts, now, strict=True):
        for fn, new in zip(scrubs, sent, strict=True):
            assert new <= markers(fn(text)), (text, new - markers(fn(text)))


@pytest.mark.parametrize(
    "text",
    [
        "Invalid value for 'db password': password: SEK0",
        "Invalid value for 'api token': token: SEK0 SEK1",
        "'api token': password=SEK0 SEK1",
        "{'my token': password: '-----BEGIN KEY-----\nSEK0\n-----END KEY-----'\n}",
        "'my token': b'token=A SEK0' tail SEK1 more",
        "Bad 'secret key': Secret Key: SEK0",
        "Error in 'client secret': password = SEK0",
    ],
)
def test_a_wide_key_before_a_log_line_s_secret_takes_nothing_from_it(
    text: str,
) -> None:
    """A secret-named wide key's value ends at a blank; filtered after the
    scrub, it no longer hides the secret name in it from the line's own
    rules, nor the lines that value goes on over (#4073)."""
    from autoware_carla_scenario import crash_report_scrub as scrub

    assert "SEK" not in scrub._scrub_log_text(text)
    assert "SEK" not in crash_report._scrub_string(text)
    assert "SEK" not in crash_report._scrub_string(repr(text))


@pytest.mark.parametrize(
    "text",
    [
        "FAILED test_x.py::test_tokenizer - AssertionError: expected 1",
        "Session timeout: 30",
        "token_count_test - ValueError: bad",
    ],
)
def test_a_phrase_of_no_plain_secret_word_is_kept(text: str) -> None:
    """A phrase counts by its plain words only, letters and digits: not an
    identifier with ``_`` or a lone ``-``, nor an exact name such as
    ``session`` among other words (#4073)."""
    assert crash_report._scrub_log_text(text) == text
