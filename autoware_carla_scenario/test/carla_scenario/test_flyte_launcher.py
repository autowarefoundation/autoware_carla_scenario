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
import os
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


def _flyte(env: SimpleNamespace, *extra: str) -> list[str]:
    """A Flyte batch's overrides, on the test's own ports."""
    return [
        *_SWEEP,
        "launcher=flyte",
        "launcher.cases_per_task=3",
        f"launcher.port_base={env.port_base}",
        f"launcher.port_slots={RANGE_SLOTS}",
        *extra,
    ]


def _plan(batch: Path, capsys: pytest.CaptureFixture[str], *extra: str) -> Any:
    capsys.readouterr()
    assert flyte_cli.main(["tasks", str(batch), *extra]) == 0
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
        env=os.environ.copy(),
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
    # A dry run records nothing.
    assert flyte_cli.main(["resubmit", str(batch), "--dry-run"]) == 0
    assert layout.submissions() == [0]
    capsys.readouterr()
    assert flyte_cli.main(["resubmit", str(batch), "--cases-per-task", "2"]) == 0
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


@pytest.mark.parametrize("flag", [{"wait": False}])
def test_no_wait_is_refused_with_flyte(
    env: SimpleNamespace, flag: dict[str, Any]
) -> None:
    with pytest.raises(SystemExit) as exited:
        env.run.run_batch(
            ["intersection_passing/straight_3npc"], ["launcher=flyte"], **flag
        )
    assert exited.value.code == 2


def test_a_directory_holding_a_batch_is_refused(
    env: SimpleNamespace,
) -> None:
    _, batch = _run_batch(env, "flyte", _flyte(env))
    from autoware_carla_scenario.flyte.prepare import prepare_batch

    with pytest.raises(FileExistsError, match="already holds a Flyte batch"):
        prepare_batch(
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
# SLURM and Flyte batches keep to their own commands
# ---------------------------------------------------------------------------


def _manifest(batch: Path, **extra: Any) -> BatchLayout:
    layout = BatchLayout(batch)
    write_json(
        layout.manifest,
        {"version": 1, "batch_dir": str(batch), "launcher": {}, "cases": [], **extra},
    )
    return layout


@pytest.mark.parametrize("command", ["status", "wait", "resubmit", "cancel"])
def test_scenario_slurm_refuses_a_flyte_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    _manifest(tmp_path, scheduler="flyte", launcher={"type": "flyte"})
    assert slurm_cli.main([command, str(tmp_path)]) == 1
    err = capsys.readouterr().err
    assert "launcher=flyte batch" in err and "scenario-flyte" in err


@pytest.mark.parametrize(
    "argv", [["tasks"], ["run-task", "{dir}", "0"], ["collect"], ["resubmit"]]
)
def test_scenario_flyte_refuses_a_slurm_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    _manifest(tmp_path)
    args = [a.format(dir=tmp_path) for a in argv]
    if "{dir}" not in argv:
        args.append(str(tmp_path))
    assert flyte_cli.main(args) == 1
    assert "holds a SLURM batch, not a launcher=flyte one" in capsys.readouterr().err


def test_scenario_flyte_says_a_directory_holds_no_batch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert flyte_cli.main(["tasks", str(tmp_path)]) == 1
    assert "holds no SLURM batch" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def test_flyte_is_a_launcher_type() -> None:
    assert launcher_type({"launcher": {"type": "flyte"}}) == "flyte"
    assert launcher_requested_in_argv(["launcher=flyte"]) == "flyte"
    assert is_flyte_launcher({"type": "flyte"})
    assert not is_flyte_launcher({"type": "slurm"})
    assert not is_flyte_launcher(None)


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
