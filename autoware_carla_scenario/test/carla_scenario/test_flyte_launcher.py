"""The Flyte launcher (``launcher=flyte``, docs/flyte.md).

``scenario ... launcher=flyte`` prepares a batch and submits nothing; a Flyte
workflow runs each task with ``scenario-flyte run-task`` and collects the
batch with ``scenario-flyte collect``.  The tasks run here as subprocesses, in
the fake world of ``test_slurm_launcher`` (``data/fake_slurm``): a case's
outcome depends only on its config, so a batch run as Flyte tasks must report
exactly what the same batch run here reports.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.flyte import cli as flyte_cli
from autoware_carla_scenario.flyte.settings import (
    DEFAULT_MAX_TASKS,
    FlyteSettings,
    is_flyte_launcher,
)
from autoware_carla_scenario.slurm import cli as slurm_cli
from autoware_carla_scenario.slurm.collect import unfinished_cases
from autoware_carla_scenario.slurm.manifest import BatchLayout, read_json, write_json
from autoware_carla_scenario.slurm.settings import (
    launcher_requested_in_argv,
    launcher_type,
)

from ._slurm_ports import RANGE_SLOTS
from .test_slurm_collect import write_verdicts
from .test_slurm_launcher import (  # noqa: F401 - port_base: a fixture
    _SWEEP,
    _outputs,
    _run_batch,
    _summary,
    port_base,
)

# The fixture, registered under the name it is imported as, which env requests.
from .test_slurm_launcher import fake_slurm as _fake_slurm  # noqa: F401


@pytest.fixture
def env(request: pytest.FixtureRequest) -> SimpleNamespace:
    """The fake world of ``test_slurm_launcher``: its tasks run the cases."""
    world: SimpleNamespace = request.getfixturevalue("_fake_slurm")
    return world


_CONF = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "autoware_carla_scenario"
    / "examples"
    / "conf"
    / "launcher"
    / "flyte.yaml"
)


def _flyte(env: SimpleNamespace) -> list[str]:
    """A Flyte batch's overrides, on the test's own ports."""
    return [
        *_SWEEP,
        "launcher=flyte",
        "launcher.cases_per_task=3",
        f"launcher.port_base={env.port_base}",
        f"launcher.port_slots={RANGE_SLOTS}",
    ]


def _plan(batch: Path, capsys: pytest.CaptureFixture[str]) -> Any:
    capsys.readouterr()
    assert flyte_cli.main(["tasks", str(batch)]) == 0
    return json.loads(capsys.readouterr().out)


def _run_task(batch: Path, task: int, *extra: str) -> int:
    """``scenario-flyte run-task``, as a workflow's task runs it: a process of
    its own, in the fake world (the fixture's ``PYTHONPATH``)."""
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "autoware_carla_scenario.flyte.cli",
            "run-task",
            str(batch),
            str(task),
            *extra,
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert (
        completed.returncode == 0 or "Task failed" in completed.stderr
    ), completed.stderr
    return completed.returncode


# ---------------------------------------------------------------------------
# The batch, end to end
# ---------------------------------------------------------------------------


def test_a_flyte_batch_reports_what_the_same_local_batch_does(
    env: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    local_status, local = _run_batch(env, "local", list(_SWEEP))
    local_out = capsys.readouterr().out
    status, batch = _run_batch(env, "flyte", _flyte(env))
    prepared = capsys.readouterr()
    # Prepared, not run: nothing submitted, no outcome yet.
    assert status == 0
    assert not (env.state / "sbatch.log").exists()
    assert "scenario-flyte tasks" in prepared.err
    layout = BatchLayout(batch)
    manifest = read_json(layout.manifest)
    assert manifest["scheduler"] == "flyte"
    assert manifest["launcher"]["type"] == "flyte"
    assert manifest["env"] == {}
    submission = read_json(layout.submission(0))
    assert submission["scheduler"] == "flyte"
    assert submission["job_id"] is None
    assert submission["chunks"] == [[0, 1, 2], [3, 4, 5]]
    assert not list((layout.root / "results").iterdir())

    plan = _plan(batch, capsys)
    assert plan == {
        "batch_dir": str(batch),
        "submission": 0,
        "cases": 6,
        "tasks": [0, 1],
    }
    for task in plan["tasks"]:
        assert _run_task(batch, task) == 0
    for task in plan["tasks"]:
        record = layout.read_task(0, task)
        assert record is not None and record.get("state") == "done"

    capsys.readouterr()
    assert flyte_cli.main(["collect", str(batch)]) == local_status
    flyte_out = capsys.readouterr().out
    # The same files, under the same names, with the same contents.
    assert _outputs(batch) == _outputs(local)
    assert (batch / "batch_results.json").read_bytes() == (
        local / "batch_results.json"
    ).read_bytes()
    assert _summary(flyte_out, batch) == _summary(local_out, local)


def test_a_missing_task_is_reported_and_resubmit_runs_only_its_cases(
    env: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    local_status, local = _run_batch(env, "local", list(_SWEEP))
    _, batch = _run_batch(env, "flyte", _flyte(env))
    layout = BatchLayout(batch)
    # Only the first task ran: the second's pod never started.
    assert _run_task(batch, 0) == 0

    capsys.readouterr()
    assert flyte_cli.main(["collect", str(batch)]) == 1
    out = capsys.readouterr().out
    target = str(batch)
    assert "the case did not finish under Flyte (task 1 of submission 0 " in out
    assert "never started" in out
    assert f"Run them again with: scenario-flyte resubmit {target}" in out
    assert "squeue" not in out and "scenario-slurm" not in out

    # The second task's cases, and any of the first's that raised (ERROR).
    chosen = unfinished_cases(layout)
    assert {3, 4, 5} <= set(chosen)
    # Task 1 has no record: resubmit cannot tell it from one a map_task has
    # yet to start, and refuses without --force, dry run or not (#2693).
    capsys.readouterr()
    for extra in ([], ["--dry-run"]):
        assert flyte_cli.main(["resubmit", str(batch), *extra]) == 1
        assert "task(s) 1 have not started" in capsys.readouterr().err
    assert layout.submissions() == [0]
    # A dry run records nothing.
    assert flyte_cli.main(["resubmit", str(batch), "--dry-run", "--force"]) == 0
    assert layout.submissions() == [0]
    capsys.readouterr()
    assert (
        flyte_cli.main(["resubmit", str(batch), "--cases-per-task", "2", "--force"])
        == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert plan["submission"] == 1
    chunks = [chosen[i : i + 2] for i in range(0, len(chosen), 2)]
    assert plan["tasks"] == list(range(len(chunks)))
    assert read_json(layout.submission(1))["chunks"] == chunks
    # tasks names the latest submission by default.
    assert _plan(batch, capsys)["submission"] == 1
    for task in plan["tasks"]:
        assert _run_task(batch, task, "--submission", "1") == 0

    capsys.readouterr()
    assert flyte_cli.main(["collect", str(batch)]) == local_status
    assert (batch / "batch_results.json").read_bytes() == (
        local / "batch_results.json"
    ).read_bytes()


def test_a_task_run_again_replaces_its_outcomes(
    env: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """A Flyte retry runs the same task of the same submission again."""
    _, batch = _run_batch(env, "flyte", _flyte(env))
    assert _run_task(batch, 0) == 0
    assert _run_task(batch, 0) == 0
    assert _run_task(batch, 1) == 0
    capsys.readouterr()
    flyte_cli.main(["collect", str(batch)])
    assert "No result" not in capsys.readouterr().out


def test_a_flyte_batch_is_refused_a_setting_before_anything_is_built(
    env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = env.run
    monkeypatch.setattr(
        run, "build_scenario", lambda *a, **k: pytest.fail("built a scenario")
    )
    monkeypatch.setattr(
        run, "_make_batch_output_dir", lambda: pytest.fail("made the output dir")
    )
    for override, key in [
        ("+launcher.partition=gpu", "partition"),
        ("launcher.max_tasks=0", "launcher.max_tasks"),
        ("launcher.headless=maybe", "launcher.headless"),
    ]:
        with pytest.raises(SystemExit) as exited:
            run.run_batch(
                ["intersection_passing/straight_3npc"],
                [*_SWEEP, "launcher=flyte", override],
                expand=True,
            )
        assert exited.value.code == 1
        assert key in capsys.readouterr().err


def test_no_wait_is_refused_with_flyte(env: SimpleNamespace) -> None:
    with pytest.raises(SystemExit) as exited:
        env.run.run_batch(
            ["intersection_passing/straight_3npc"], ["launcher=flyte"], wait=False
        )
    assert exited.value.code == 2


def test_a_directory_holding_a_batch_is_refused(
    env: SimpleNamespace,
) -> None:
    _, batch = _run_batch(env, "flyte", _flyte(env))
    from autoware_carla_scenario.flyte.prepare import prepare_batch

    with pytest.raises(FileExistsError, match="already holds a Flyte batch"):
        prepare_batch(
            settings=FlyteSettings(),
            scenario_names=[],
            cases=[],
            labels=[],
            case_overrides=[],
            configs=[],
            scenario_classes=[],
            overrides=[],
            expand=False,
            output_dir=batch,
        )


# ---------------------------------------------------------------------------
# run-task's working directory, resubmit's in-flight guard (#2693)
# ---------------------------------------------------------------------------


def _flyte_batch(batch: Path, cwd: str, chunks: list[list[int]]) -> BatchLayout:
    """A Flyte batch prepared from *cwd*, its first submission split into
    *chunks* of cases labelled ``c<i>``, none of which has run."""
    cases = sorted({i for chunk in chunks for i in chunk})
    _batch(
        batch,
        scheduler="flyte",
        launcher={"type": "flyte"},
        cwd=cwd,
        cases=[{"index": i, "label": f"c{i}", "stem": f"c{i}"} for i in cases],
        chunks=chunks,
    )
    layout = BatchLayout(batch)
    (layout.root / "tasks").mkdir()
    (layout.root / "results").mkdir()
    return layout


def _fake_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, str, int, int]]:
    """Replace the worker ``run-task`` runs with one recording where it ran,
    the manifest it was given, and which task of which submission."""
    from autoware_carla_scenario.slurm import worker

    calls: list[tuple[str, str, int, int]] = []

    def run_task(manifest: Path, submission: int, task: int) -> int:
        calls.append((str(Path.cwd()), str(manifest), submission, task))
        return 0

    monkeypatch.setattr(worker, "run_task", run_task)
    return calls


def test_run_task_runs_in_the_directory_the_batch_was_prepared_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As the SLURM job script cds to the manifest's cwd: a case's relative
    paths resolve there, not in the pod's working directory."""
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    # Deeper than the prepared directory: a batch directory given relative to
    # the pod's working directory resolves there, not after the chdir.
    pod = tmp_path / "pod" / "work" / "dir"
    pod.mkdir(parents=True)
    layout = _flyte_batch(tmp_path / "batch", str(prepared), [[0], [1]])
    calls = _fake_worker(monkeypatch)
    monkeypatch.chdir(pod)
    assert flyte_cli.main(["run-task", "../../../batch", "1"]) == 0
    manifest = str(layout.manifest.resolve())
    assert calls == [(str(prepared.resolve()), manifest, 0, 1)]


def test_run_task_refuses_a_working_directory_the_pod_does_not_have(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "not-mounted"
    _flyte_batch(tmp_path / "batch", str(missing), [[0]])
    calls = _fake_worker(monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert flyte_cli.main(["run-task", str(tmp_path / "batch"), "0"]) == 1
    err = capsys.readouterr().err
    assert f"cannot change to the batch's working directory {missing}" in err
    assert "Every pod must see it" in err
    # Nothing ran, here or anywhere else.
    assert calls == []
    assert Path.cwd() == tmp_path


def test_a_task_that_cannot_enter_the_working_directory_is_recorded_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Recorded as the worker records a failed task: collect says why its
    cases have no outcome, and resubmit sees that it ended."""
    batch = tmp_path / "batch"
    missing = tmp_path / "not-mounted"
    layout = _flyte_batch(batch, str(missing), [[0], [1]])
    _fake_worker(monkeypatch)
    monkeypatch.chdir(tmp_path)
    assert flyte_cli.main(["run-task", str(batch), "1"]) == 1
    record = layout.read_task(0, 1)
    assert record is not None
    assert record.get("state") == "failed"
    assert record.get("cases") == [1]
    assert record.get("finished")
    assert "cannot change to the batch's working directory" in record.get("error")
    # A task the submission does not have is recorded nowhere.
    assert flyte_cli.main(["run-task", str(batch), "7"]) == 1
    assert not layout.task(0, 7).exists()
    write_json(layout.task(0, 0), {"task": 0, "state": "done"})

    capsys.readouterr()
    flyte_cli.main(["collect", str(batch)])
    out = capsys.readouterr().out
    assert (
        "task 1 of submission 0 failed: cannot change to the batch's working "
        f"directory {missing}"
    ) in out
    assert "never started" not in out
    capsys.readouterr()
    assert flyte_cli.main(["resubmit", str(batch)]) == 0
    assert layout.submissions() == [0, 1]


def test_run_task_sets_the_process_up_as_the_slurm_worker_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As ``python -m ...slurm.worker`` (worker.main): the worker's progress
    logged at INFO, and the crash reporter installed while the task runs."""
    import logging  # noqa: PLC0415

    from autoware_carla_scenario import crash_report  # noqa: PLC0415
    from autoware_carla_scenario.slurm import worker  # noqa: PLC0415

    monkeypatch.setenv(crash_report.CRASH_REPORT_ENV, "1")
    monkeypatch.setenv(crash_report.CRASH_REPORT_DIR_ENV, str(tmp_path / "reports"))
    monkeypatch.delenv(crash_report.DSN_ENV, raising=False)
    # pytest's own log handlers on the root logger would make the real one
    # a no-op: what it is asked is recorded instead.
    configured: list[dict[str, Any]] = []
    monkeypatch.setattr(
        logging, "basicConfig", lambda **kwargs: configured.append(kwargs)
    )
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    _flyte_batch(tmp_path / "batch", str(prepared), [[0], [1]])
    seen: list[bool] = []

    def run_task(manifest: Path, submission: int, task: int) -> int:
        seen.append(crash_report.installed())
        raise RuntimeError("the task broke")

    monkeypatch.setattr(worker, "run_task", run_task)
    monkeypatch.chdir(tmp_path)
    assert flyte_cli.main(["run-task", str(tmp_path / "batch"), "1"]) == 1
    assert [c.get("level") for c in configured] == [logging.INFO]
    assert seen == [True]
    assert not crash_report.installed()
    # The failure was reported, naming the task again as the pod ran it.
    reports = list((tmp_path / "reports").iterdir())
    assert len(reports) == 1
    repro = (reports[0] / "repro.sh").read_text()
    assert "autoware_carla_scenario.flyte.cli run-task" in repro
    assert "--submission 0" in repro
    # Installed once in the batch's working directory, as on SLURM: the
    # report runs the task again from there.
    context = json.loads((reports[0] / "context.json").read_text())
    assert context["cwd"] == str(prepared.resolve())


@pytest.mark.parametrize(
    ("records", "said"),
    [
        ({}, "task(s) 0, 1 have not started"),
        ({0: "done"}, "task(s) 1 have not started"),
        ({0: "done", 1: "running"}, "task(s) 1 have not ended"),
        ({0: "starting", 1: "building"}, "task(s) 0, 1 have not ended"),
    ],
)
def test_resubmit_refuses_while_a_task_of_the_latest_submission_has_not_ended(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    records: dict[int, str],
    said: str,
) -> None:
    """A task of submission 0 started after a resubmit would, without
    --submission, run submission 1's chunk, or none."""
    layout = _flyte_batch(tmp_path, str(tmp_path), [[0], [1]])
    for task, state in records.items():
        write_json(layout.task(0, task), {"task": task, "state": state})
    for extra in ([], ["--dry-run"], ["--cases", "c0"]):
        assert flyte_cli.main(["resubmit", str(tmp_path), *extra]) == 1
        err = capsys.readouterr().err
        assert f"Error: of submission 0 of this batch, {said}" in err
        assert "--force" in err
    assert layout.submissions() == [0]
    assert flyte_cli.main(["resubmit", str(tmp_path), "--force"]) == 0
    assert layout.submissions() == [0, 1]
    # Only the latest submission counts: submission 1's tasks have not
    # started either.
    capsys.readouterr()
    assert flyte_cli.main(["resubmit", str(tmp_path)]) == 1
    assert "of submission 1 of this batch" in capsys.readouterr().err


def test_resubmit_runs_once_every_task_of_the_latest_submission_has_ended(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    layout = _flyte_batch(tmp_path, str(tmp_path), [[0], [1], [2]])
    for task, state in enumerate(["done", "failed", "cancelled"]):
        write_json(layout.task(0, task), {"task": task, "state": state})
    capsys.readouterr()
    assert flyte_cli.main(["resubmit", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["submission"] == 1


def test_resubmit_failed_leaves_an_invalid_case_out(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An invalid case neither passed nor failed (#4446): ``--failed`` does
    not run it again; ``--cases`` does."""
    layout = _flyte_batch(tmp_path, str(tmp_path), [[0], [1], [2]])
    for task in range(3):
        write_json(layout.task(0, task), {"task": task, "state": "done"})
    write_verdicts(layout, ["pass", "fail", "invalid"])
    capsys.readouterr()
    assert flyte_cli.main(["resubmit", str(tmp_path), "--failed", "--dry-run"]) == 0
    assert capsys.readouterr().err == "Running again 1 case(s): c1\n"
    assert flyte_cli.main(["resubmit", str(tmp_path), "--dry-run"]) == 0
    assert capsys.readouterr().err == (
        "Nothing to run again: every case has a verdict.\n"
    )
    assert (
        flyte_cli.main(["resubmit", str(tmp_path), "--cases", "c2", "--dry-run"]) == 0
    )
    assert capsys.readouterr().err == "Running again 1 case(s): c2\n"


# ---------------------------------------------------------------------------
# SLURM and Flyte batches keep to their own commands
# ---------------------------------------------------------------------------


def _batch(batch: Path, **extra: Any) -> None:
    """A batch of no case: its manifest and a submission, each with *extra*."""
    layout = BatchLayout(batch)
    write_json(
        layout.manifest,
        {"version": 1, "batch_dir": str(batch), "launcher": {}, "cases": [], **extra},
    )
    layout.submission(0).parent.mkdir(parents=True)
    write_json(layout.submission(0), {"index": 0, "chunks": [], **extra})


@pytest.mark.parametrize("command", ["status", "wait", "resubmit", "cancel"])
def test_scenario_slurm_refuses_a_flyte_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    _batch(tmp_path, scheduler="flyte", launcher={"type": "flyte"})
    assert slurm_cli.main([command, str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "launcher=flyte batch" in err and "scenario-flyte" in err


@pytest.mark.parametrize(
    "argv", [["tasks"], ["run-task", "0"], ["collect"], ["resubmit"]]
)
def test_scenario_flyte_refuses_a_slurm_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    _batch(tmp_path)
    assert flyte_cli.main([argv[0], str(tmp_path), *argv[1:]]) == 1
    assert "holds a SLURM batch, not a launcher=flyte one" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv", [["tasks"], ["run-task", "0"], ["collect"], ["resubmit"]]
)
def test_scenario_flyte_refuses_a_local_jobs_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """#4470: a batch run in several jobs here is not called a SLURM one."""
    _batch(tmp_path, scheduler="local", launcher={"type": "local", "jobs": 2})
    assert flyte_cli.main([argv[0], str(tmp_path), *argv[1:]]) == 1
    err = capsys.readouterr().err
    assert "holds a launcher=local batch, not a launcher=flyte one" in err
    assert "SLURM" not in err
    assert "into a new output directory" in err


def test_scenario_flyte_says_a_directory_holds_no_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert flyte_cli.main(["tasks", str(tmp_path)]) == 1
    assert "holds no batch" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_flyte_is_a_launcher_type() -> None:
    assert launcher_type({"launcher": {"type": "flyte"}}) == "flyte"
    assert launcher_requested_in_argv(["launcher=flyte"]) == "flyte"
    assert is_flyte_launcher({"type": "flyte"})
    assert not is_flyte_launcher({"type": "slurm"})
    assert not is_flyte_launcher(None)


def _config_mismatch(launcher: Any) -> str:
    """The message of a case whose config in the task differs from the one
    it was prepared with, under the batch's *launcher*."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.slurm.worker import _check_same_config

    case = {"label": "c0", "config": {"ego": {"speed": 10}}, "files": {}}
    cfg = OmegaConf.create({"ego": {"speed": 12}})
    with pytest.raises(RuntimeError) as refused:
        _check_same_config(case, cfg, None, launcher)
    return str(refused.value)


def test_a_config_mismatch_under_flyte_gives_flyte_advice() -> None:
    """#4210: a Flyte task names the images and the pod template, not
    SLURM's launcher.export, env and setup, which Flyte refuses."""
    message = _config_mismatch({"type": "flyte"})
    assert message.startswith(
        "case c0: its config here differs from the one it was submitted with, "
        "at ego.speed. "
    )
    assert "does not compose the same config as the image that ran prepare" in message
    assert "scenario package and framework versions" in message
    assert "pod template" in message
    assert "docs/flyte.md" in message
    for slurm_only in ("launcher.export", "launcher.env", "launcher.setup"):
        assert slurm_only not in message
    assert "docs/slurm.md" not in message


@pytest.mark.parametrize("launcher", [{"type": "slurm"}, None])
def test_a_config_mismatch_under_slurm_keeps_its_advice(launcher: Any) -> None:
    assert _config_mismatch(launcher) == (
        "case c0: its config here differs from the one it was submitted with, "
        "at ego.speed. The job does not run in the submitting environment: "
        "check launcher.export, launcher.env and launcher.setup (docs/slurm.md)"
    )


def test_shipped_flyte_config_is_read() -> None:
    import yaml

    data = yaml.safe_load(_CONF.read_text())
    assert data["type"] == "flyte"
    assert FlyteSettings.from_mapping(data) == FlyteSettings()


def test_settings_chunk_the_cases() -> None:
    assert FlyteSettings().chunk_size(10) == 1
    assert FlyteSettings(cases_per_task=4).chunk_size(10) == 4
    assert FlyteSettings(max_tasks=3).chunk_size(10) == 4
    assert FlyteSettings().chunk_size(DEFAULT_MAX_TASKS * 2 + 1) == 3
    assert FlyteSettings().chunk_size(0) == 1


@pytest.mark.parametrize(
    ("mapping", "key"),
    [
        ({"array_parallelism": 2}, "array_parallelism"),
        ({"cases_per_task": 0}, "launcher.cases_per_task"),
        ({"cases_per_task": 2.5}, "launcher.cases_per_task"),
        ({"max_tasks": True}, "launcher.max_tasks"),
        ({"headless": "maybe"}, "launcher.headless"),
        ({"start_stagger_seconds": -1}, "launcher.start_stagger_seconds"),
        ({"port_base": 80}, "launcher.port_base"),
        ({"port_base": 65530}, "launcher.port_base/port_slots"),
    ],
)
def test_settings_refuse_what_they_do_not_take(
    mapping: dict[str, Any], key: str
) -> None:
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        FlyteSettings.from_mapping({"type": "flyte", **mapping})


def test_settings_give_the_task_what_the_worker_reads() -> None:
    settings = FlyteSettings.from_mapping(
        {
            "type": "flyte",
            "cases_per_task": "2",
            "headless": "false",
            "start_stagger_seconds": 5,
            "port_base": 30000,
            "port_slots": 10,
            "port_lock_dir": "/tmp/locks",
        }
    )
    task = settings.task_settings()
    assert (task.cases_per_task, task.headless, task.start_stagger_seconds) == (
        2,
        False,
        5.0,
    )
    assert (task.port_base, task.port_slots, task.port_lock_dir) == (
        30000,
        10,
        "/tmp/locks",
    )
    assert FlyteSettings.from_mapping(settings.to_dict()) == settings
    assert settings.replace(cases_per_task=None) == settings
    assert settings.replace(cases_per_task=4).cases_per_task == 4


def test_a_flyte_task_starts_on_a_slot_of_its_own_not_of_its_pid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two tasks of one map_task, each in a pod of its own with the same pid
    and no SLURM variables, start on different slots (#3118); a SLURM task
    still starts from its array job and task ids."""
    from autoware_carla_scenario.slurm import worker
    from autoware_carla_scenario.slurm.port_slots import first_slot

    for name in ("SLURM_ARRAY_JOB_ID", "SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("os.getpid", lambda: 17)
    flyte = {"type": "flyte"}
    settings = FlyteSettings().task_settings()
    starts = [worker._first_slot(flyte, settings, tmp_path, 0, t) for t in (0, 1)]
    assert starts[0] != starts[1]

    slurm = {"type": "slurm"}
    assert worker._first_slot(slurm, settings, tmp_path, 0, 1) == 17
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "120")
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "3")
    assert worker._first_slot(slurm, settings, tmp_path, 0, 1) == 123
    assert (
        first_slot({"SLURM_ARRAY_JOB_ID": "120", "SLURM_ARRAY_TASK_ID": "3"}, 1000)
        == 123
    )


def test_a_task_run_again_names_a_home_batch_expanded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3274: ``run-task ~/batch`` recorded ``<cwd>/~/batch`` as the batch
    to run the task again from."""
    import contextlib  # noqa: PLC0415

    from autoware_carla_scenario.slurm import worker  # noqa: PLC0415

    home = tmp_path / "home"
    (home / "batch").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(flyte_cli, "is_flyte_batch", lambda layout: True)
    monkeypatch.setattr(flyte_cli, "_submission", lambda layout, given: 0)
    monkeypatch.setattr(flyte_cli, "_enter_batch_cwd", lambda layout: None)
    commands: list[list[str]] = []

    @contextlib.contextmanager
    def task_process(command: list[str]) -> Any:
        commands.append(list(command))
        yield

    monkeypatch.setattr(worker, "task_process", task_process)
    monkeypatch.setattr(worker, "run_task", lambda manifest, submission, task: 0)
    assert flyte_cli.main(["run-task", "~/batch", "0"]) == 0
    (command,) = commands
    assert command[command.index("run-task") + 1] == str((home / "batch").resolve())
