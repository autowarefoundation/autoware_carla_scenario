"""A batch run here in several jobs (``launcher=local launcher.jobs=N``,
docs/usage.md "Several cases at once").

The jobs run as the processes a user gets, in the fake world of
``test_slurm_launcher`` (``data/fake_slurm``): a case's outcome depends only on
its config, so a batch run in several jobs must report exactly what the same
batch run in one reports.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from pathlib import Path
from types import SimpleNamespace

import pytest

from autoware_carla_scenario.local_batch import launch
from autoware_carla_scenario.local_batch.settings import (
    LocalSettings,
    jobs_requested_in_argv,
    launcher_jobs,
)
from autoware_carla_scenario.slurm import cli as slurm_cli
from autoware_carla_scenario.slurm.manifest import BatchLayout, read_json
from autoware_carla_scenario.slurm.ports import RosDomains

from ._slurm_ports import RANGE_SLOTS, fake_carlas
from .test_slurm_launcher import (  # noqa: F401 - port_base: a fixture
    _CONCRETE,
    _SWEEP,
    _carla_records,
    _outputs,
    _run_batch,
    _summary,
    _wait_for,
    port_base,
)

# The fixture, registered under the name it is imported as, which env requests.
from .test_slurm_launcher import fake_slurm as _fake_slurm  # noqa: F401


@pytest.fixture
def env(request: pytest.FixtureRequest) -> SimpleNamespace:
    """The fake world of ``test_slurm_launcher``: its jobs run the cases."""
    world: SimpleNamespace = request.getfixturevalue("_fake_slurm")
    return world


def _local(env: SimpleNamespace, jobs: int, *extra: str) -> list[str]:
    """A batch's overrides for *jobs* jobs, on the test's own ports."""
    return [
        *_SWEEP,
        "launcher=local",
        f"launcher.jobs={jobs}",
        f"launcher.port_base={env.port_base}",
        f"launcher.port_slots={RANGE_SLOTS}",
        *extra,
    ]


# ---------------------------------------------------------------------------
# The batch, end to end
# ---------------------------------------------------------------------------


def test_several_jobs_report_what_one_does(
    env: SimpleNamespace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ROS_DOMAIN_ID", "7")
    one_status, one = _run_batch(env, "one", list(_SWEEP))
    one_out = capsys.readouterr().out
    status, batch = _run_batch(env, "several", _local(env, 4))
    out = capsys.readouterr().out

    assert status == one_status
    # The same files, under the same names, with the same contents.
    assert _outputs(batch) == _outputs(one)
    assert _summary(out, batch) == _summary(one_out, one)
    # Without a scheduler.
    assert not (env.state / "sbatch.log").exists()
    layout = BatchLayout(batch)
    assert read_json(layout.submission(0))["chunks"] == [[0, 1], [2, 3], [4], [5]]
    # Each job had a CARLA, and ports of its own, and stopped it.
    carlas = [json.loads(p.read_text()) for p in env.record.glob("carla-*.json")]
    ports = {c["port"] for c in carlas if c["port"] != 2000}
    assert len(ports) == 4
    for port in ports:
        assert fake_carlas(env.record, port) == []
    # This process's own is left alone.
    assert os.environ["ROS_DOMAIN_ID"] == "7"


def _task_domains(batch: Path, jobs: int) -> list[dict[str, int]]:
    """The ROS domains each job of *batch*'s first submission recorded."""
    layout = BatchLayout(batch)
    return [
        read_json(layout.root / "tasks" / f"0-{job}.json").get("ros_domains", {})
        for job in range(jobs)
    ]


@contextlib.contextmanager
def _domain_zero_held(lock_dir: Path) -> Generator[str, None, None]:
    """ROS domain 0 held, in *lock_dir*, by this process: every job then
    exports a domain other than the batch's (0, ``ROS_DOMAIN_ID`` unset),
    whichever starts first.  The ``launcher.port_lock_dir`` override that
    shares *lock_dir* with the jobs."""
    held = RosDomains(lock_dir)
    try:
        assert held.take(0) == 0
        yield f"launcher.port_lock_dir={lock_dir}"
    finally:
        held.release()


def test_each_jobs_autoware_stack_is_in_its_own_domain(
    env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """#4470: a job whose cases do not hold the batch's first one composes
    that one again for the queue's Autoware launcher, after it has exported a
    ROS domain of its own.  Composed with that, the command launcher's stack
    took another domain than the job's cases, and the job recorded (and held)
    it besides theirs.

    The two jobs run at once: each holds its domain until it ends, and one
    that had ended before the other took one would leave it that domain."""
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    meet = tmp_path / "meet"
    monkeypatch.setenv("FAKE_MEET_DIR", str(meet))
    monkeypatch.setenv("FAKE_MEET_COUNT", "2")
    command = [
        "ego.entity=autoware",
        "autoware.launcher.type=command",
        "autoware.launcher.command=[sleep,1]",
    ]
    with _domain_zero_held(tmp_path / "locks") as held:
        status, batch = _run_batch(env, "several", _local(env, 2, *command, held))
    assert status in (0, 1)
    # Both jobs were running their cases at the same time.
    assert len(list(meet.glob("*.met"))) == 2
    domains = _task_domains(batch, 2)
    # One domain each, the one the cases and the stack both asked for.
    assert [list(d) for d in domains] == [["0"], ["0"]], domains
    # Held at the same time, they are two.
    assert domains[0]["0"] != domains[1]["0"]


def test_a_config_that_reads_ros_domain_id_runs_in_every_job(
    env: SimpleNamespace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """#4470: the batch's first case, composed again by a job that does not
    run it, was composed with the job's own ROS_DOMAIN_ID, not the batch's:
    a config that reads it differed from the one submitted, and the job's
    cases all failed."""
    monkeypatch.delenv("ROS_DOMAIN_ID", raising=False)
    reads = "ros2.domain_id='${oc.decode:${oc.env:ROS_DOMAIN_ID,0}}'"
    one_status, one = _run_batch(env, "one", [*_SWEEP, reads])
    one_out = capsys.readouterr().out
    with _domain_zero_held(tmp_path / "locks") as held:
        status, batch = _run_batch(env, "several", _local(env, 2, reads, held))
    out = capsys.readouterr().out
    # Each job exported a domain other than the batch's.
    assert all(d["0"] != 0 for d in _task_domains(batch, 2))
    assert status == one_status
    assert _outputs(batch) == _outputs(one)
    assert _summary(out, batch) == _summary(one_out, one)


@pytest.mark.parametrize("in_slurm_task", [False, True])
def test_each_job_follows_its_backends_into_a_log_of_its_own(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, in_slurm_task: bool
) -> None:
    """#4502: the jobs set no SLURM variables (or share their SLURM task's),
    so every job's containerised backend appended to one
    ``backend_<name>.log`` in the batch's directory.  Each job's is named
    after it, as its ``local-<submission>_<job>.log`` is."""
    if in_slurm_task:
        monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "4242")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    else:
        monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
        monkeypatch.delenv("SLURM_ARRAY_TASK_ID", raising=False)
    status, _batch = _run_batch(env, "several", _local(env, 2))
    assert status in (0, 1)
    queues = [json.loads(line) for line in (env.record / "queues.jsonl").open()]
    assert sorted(q["backend_log"] for q in queues) == [
        "backend_fake-local-0_0.log",
        "backend_fake-local-0_1.log",
    ]
    # This process's own name is left alone.
    assert "AUTOWARE_CARLA_SCENARIO_LOCAL_JOB" not in os.environ


def test_one_job_runs_in_this_process(env: SimpleNamespace) -> None:
    """``launcher=local`` alone is the batch it always was."""
    _, batch = _run_batch(env, "one", _local(env, 1))
    assert not (batch / "slurm").exists()


def test_a_job_that_dies_leaves_its_cases_in_error(
    env: SimpleNamespace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    popen = subprocess.Popen

    def second_dies(command: list[str], **kwargs: object) -> object:
        # The arguments of local_batch.job: manifest, submission, task, parent.
        if command[-2] == "1":
            command = [sys.executable, "-c", "import sys; sys.exit('no more memory')"]
        return popen(command, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(launch.subprocess, "Popen", second_dies)
    status, batch = _run_batch(env, "dies", _local(env, 2))
    assert status == 1
    entries = json.loads((batch / "batch_results.json").read_text())
    assert ["the case did not finish here" in e["message"] for e in entries] == [
        False,
        False,
        False,
        True,
        True,
        True,
    ]
    assert "Job 1 exited with 1" in caplog.text and "no more memory" in caplog.text
    out = capsys.readouterr().out
    assert (
        "Run them again with: the batch's own command, into a new output "
        "directory (which runs all of the batch's cases again)" in out
    )
    assert "squeue" not in out and "scenario-slurm" not in out


def test_an_interrupt_stops_every_job(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ROS_DOMAIN_ID", "7")
    monkeypatch.setenv("FAKE_CASE_SECONDS", "60")
    output = env.batch_dir("interrupted")
    monkeypatch.setattr(env.run, "_make_batch_output_dir", lambda: output)

    def interrupt() -> None:
        _wait_for(lambda: _carla_records(env.record, 2), what="both CARLAs")
        os.kill(os.getpid(), signal.SIGINT)

    thread = threading.Thread(target=interrupt)
    thread.start()
    with pytest.raises(KeyboardInterrupt):
        env.run.run_batch([_CONCRETE], _local(env, 2), expand=True)
    thread.join()
    layout = BatchLayout(output)
    tasks = [read_json(layout.root / "tasks" / f"0-{job}.json") for job in range(2)]
    assert [task["state"] for task in tasks] == ["cancelled", "cancelled"]
    # Running at once, each was in a ROS domain of its own.
    assert tasks[0]["ros_domains"]["7"] != tasks[1]["ros_domains"]["7"]
    for path in env.record.glob("carla-*.json"):
        assert fake_carlas(env.record, json.loads(path.read_text())["port"]) == []
    # Cut short, not judged: no summary says otherwise.
    assert not (output / "batch_results.json").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="PR_SET_PDEATHSIG is Linux's")
def test_the_jobs_stop_when_the_run_is_killed(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_CASE_SECONDS", "60")
    output = env.batch_dir("killed")
    run = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.examples.run",
            "--multirun",
            f"scenario={_CONCRETE}",
            *_local(env, 2),
            f"hydra.sweep.dir={output}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for(lambda: _carla_records(env.record, 2), what="both CARLAs")
    finally:
        run.kill()
        run.wait()
    ports = [
        json.loads(path.read_text())["port"] for path in env.record.glob("carla-*.json")
    ]
    _wait_for(
        lambda: not any(fake_carlas(env.record, port) for port in ports),
        what="the CARLAs to stop",
    )


def test_a_job_does_not_start_without_the_run(tmp_path: Path) -> None:
    """The run died before the job could ask to be told."""
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-m", "autoware_carla_scenario.local_batch.job"]
        + [str(tmp_path / "slurm" / "manifest.json"), "0", "0", "1"],
        capture_output=True,
        check=False,
    )
    assert done.returncode == 128 + signal.SIGTERM, done.stderr
    assert time.monotonic() - started < 60


# ---------------------------------------------------------------------------
# What is refused
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "said"),
    [
        (["launcher.jobs=0"], "launcher.jobs"),
        (["launcher.jobs=many"], "launcher.jobs"),
        (["launcher.jobs=2", "+launcher.partition=gpu"], "partition"),
        (["launcher.jobs=2", "launcher.port_base=80"], "launcher.port_base"),
    ],
)
def test_a_setting_is_refused_before_anything_is_built(
    env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    overrides: list[str],
    said: str,
) -> None:
    monkeypatch.setattr(
        env.run, "build_scenario", lambda *a, **k: pytest.fail("built a scenario")
    )
    with pytest.raises(SystemExit) as exited:
        env.run.run_batch(
            [_CONCRETE], [*_SWEEP, "launcher=local", *overrides], expand=True
        )
    assert exited.value.code == 1
    assert said in capsys.readouterr().err


def test_resuming_into_a_batch_is_refused(
    env: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    _, batch = _run_batch(env, "one", list(_SWEEP))
    capsys.readouterr()
    with pytest.raises(SystemExit) as exited:
        env.run.run_batch(
            [_CONCRETE],
            _local(env, 2),
            expand=True,
            resume_into=batch,
            resume_from=2,
        )
    assert exited.value.code == 2
    assert "leave launcher.jobs out" in capsys.readouterr().err


def test_the_jobs_of_a_config_are_not_a_single_runs(env: SimpleNamespace) -> None:
    cfg = env.run._compose_config(_CONCRETE, ["launcher=local", "launcher.jobs=3"])
    with pytest.raises(env.run.RunConfigError, match="launcher.jobs is 3"):
        env.run.check_run_config(cfg)


def test_scenario_slurm_has_nothing_to_do_with_it(
    env: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    status, batch = _run_batch(env, "several", _local(env, 2))
    capsys.readouterr()
    for command in ("status", "resubmit", "cancel"):
        assert slurm_cli.main([command, str(batch)]) == 1
        err = capsys.readouterr().err
        assert "holds a launcher=local batch" in err
        # Not into its own directory, which is not empty.
        assert "into a new output directory" in err
    assert slurm_cli.main(["collect", str(batch)]) == status


# ---------------------------------------------------------------------------
# The settings
# ---------------------------------------------------------------------------


def test_the_cases_are_spread_evenly() -> None:
    assert LocalSettings(jobs=3).chunks(8) == [[0, 1, 2], [3, 4, 5], [6, 7]]
    assert LocalSettings(jobs=5).chunks(2) == [[0], [1]]


def test_the_jobs_of_a_config() -> None:
    assert launcher_jobs({}) == 1
    assert launcher_jobs({"launcher": {"type": "local", "jobs": None}}) == 1
    assert launcher_jobs({"launcher": {"jobs": 4}}) == 4


@pytest.mark.parametrize(
    ("argv", "several"),
    [
        (["launcher=local"], False),
        (["launcher=local", "launcher.jobs=1"], False),
        (["launcher=local", "launcher.jobs=4"], True),
        (["+launcher.jobs=4", "launcher.jobs=1"], False),
    ],
)
def test_the_jobs_of_a_command_line(argv: list[str], several: bool) -> None:
    assert jobs_requested_in_argv(argv) is several


def test_one_scenario_with_several_jobs_is_a_batch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.examples import run

    calls: list[tuple[list[str], bool]] = []
    monkeypatch.setattr(run, "_select_backend_client", lambda *_: None)
    monkeypatch.setattr(
        run, "run_batch", lambda names, _, expand, **__: calls.append((names, expand))
    )
    options = [f"scenario={_CONCRETE}", "launcher=local", "launcher.jobs=2"]
    monkeypatch.setattr(sys, "argv", ["scenario", "--multirun", *options])
    run._dispatch(0)
    assert calls == [([_CONCRETE], True)]
    monkeypatch.setattr(sys, "argv", ["scenario", *options[1:]])
    with pytest.raises(SystemExit) as exited:
        run._dispatch(0)
    assert exited.value.code == 2
