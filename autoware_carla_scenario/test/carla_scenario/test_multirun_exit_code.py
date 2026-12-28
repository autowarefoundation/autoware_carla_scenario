"""A ``--multirun`` whose cases fail exits 1, one whose cases all pass exits 0.

As documented in docs/usage.md ("Exit Codes"), and as a glob batch
(``run_batch``) already does (#689).  Each sweep runs end to end in a
subprocess: the lanelet sweeper forks its cases, and Hydra turns what the
sweep raises into the process's exit status.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

#: A minimal ``@hydra.main`` app swept by LaneletConstraintSweeper, with the
#: map loading and the expansion stubbed to two cases (one with
#: ``+sweep.one=true``, none with ``+sweep.none=true``; a ``ValueError`` with ``+sweep.invalid=true``, a
#: ``RuntimeError`` with ``+sweep.broken=true``).  Its task fails when ``+fail=true`` is given, writing
#: the result JSON a scenario writes; as ``examples/run.py:_hydra_main`` does in
#: ``--multirun``, it neither raises nor ``sys.exit``s for a failed scenario.
#: With ``+raise_once=true`` each case raises the first time it runs, as a run
#: whose CARLA went away does.  With ``+raise_value=true`` every case raises a
#: ``ValueError``.  With ``+pass_then_raise=true`` each case, as
#: ``ScenarioRunner`` does, names its outputs after the first stem none has
#: taken (``App``, ``App-1`` ...); the first time it runs it writes its
#: coverage file and trajectory log and raises before its result, and the
#: retry fails.  With ``+late_crash=raise`` (``die``, ``hang``) each case
#: writes its result (failing with ``+fail=true``) and then raises (kills
#: itself with ``SIGKILL``, sleeps past any job timeout), as a run that dies
#: in the Rerun conversion or stopping its queue does (#2416).  With ``+hang=true`` every case sleeps past any job timeout, with
#: ``+die=true`` every case kills itself with ``SIGKILL``, and with
#: ``+kill_sweep=true`` the first case kills the sweep (its parent) with
#: ``SIGKILL``, as the OOM killer would.  With ``+gated=true`` each case, as
#: ``ScenarioRunner`` does, takes the first free stem and writes its coverage
#: file, its gate record (``gate_pass.json`` in the working directory, its
#: ``STEM`` replaced by the stem) and a passing result under it.  With
#: ``+service_logs_once=true`` each case appends to the logs services write
#: into its directory, takes the first free stem and writes a CARLA recorder
#: log under it, and raises the first time it runs, else writes a result
#: there too.  With
#: ``+unremovable=true`` the sweeper cannot remove a run's outputs.  With
#: ``+raise_case=N`` case N raises every time it runs, as does each of
#: ``+raise_cases=[N,M]``; ``+sweep.three=true`` expands three cases.  With
#: ``+record_then_raise=N`` case N writes its gate record (as ``+gated=true``
#: does) and raises before its result.  With ``+kill_sweep_case=N`` case N
#: kills the sweep, as ``+kill_sweep=true`` has every case do; with
#: ``+record_then_kill=N`` it first writes its gate record and a passing
#: result.  ``+sweep.groups=[a,a,b]`` gives the cases ``+grp=a``, ...  A case that hangs
#: (``+hang=true``) first writes ``hanging<case>`` in the working directory.
#: With ``+invalid_cases=[N,M]`` cases N and M write the result of a run an
#: invalid condition ended (``"verdict": "invalid"``), as does every case of
#: a ``+late_crash`` with ``+late_invalid=true`` (#4223).
#: With ``+hang_case=N`` case N takes the first free stem, writes a passing
#: result under it, then writes ``hanging<N>`` and sleeps past any job timeout.
_SWEEPER_APP = """
import json
import os
import sys
from pathlib import Path

from autoware_carla_scenario import hydra_compat  # noqa: F401

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

import autoware_carla_scenario.sweeper.job_status as job_status
import autoware_carla_scenario.sweeper.lanelet_constraint_sweeper as lcs
from autoware_carla_scenario.run_outputs import run_outputs_exist

if "+unremovable=true" in sys.argv:
    def remove_run_outputs(directory, stem):
        raise PermissionError(f"cannot remove {stem}")

    # The sweeper removes a job's outputs with job_status's helpers (#2306).
    job_status.remove_run_outputs = remove_run_outputs

lcs.check_constraint_keys = lambda sweep: None
lcs.load_sweep_map = lambda map_cfg, **_: object()
lcs.scenario_controls = lambda cfg: None


def expand_sweep(sweep, lanelet_map, arguments, **_):
    if sweep.get("invalid"):
        # What expand_sweep raises for a sweep config it refuses.
        raise ValueError("OddSampler: ODD default has no module urban")
    if sweep.get("broken"):
        raise RuntimeError("an unexpected expansion bug")
    if sweep.get("none"):
        return []
    if sweep.get("one"):
        return [["+case=1", *arguments]]
    if sweep.get("three"):
        return [[f"+case={n}", *arguments] for n in (1, 2, 3)]
    if sweep.get("groups"):
        return [
            [f"+case={n}", f"+grp={g}", *arguments]
            for n, g in enumerate(sweep["groups"], 1)
        ]
    return [["+case=1", *arguments], ["+case=2", *arguments]]


lcs.expand_sweep = expand_sweep

#: What ScenarioResult.to_dict writes of a run an invalid condition ended.
INVALID = {
    "passed": False,
    "verdict": "invalid",
    "invalid": {"condition": "invalid[0]", "at": 1.0, "message": "seen"},
}


@hydra.main(version_base=None, config_path=None, config_name=None)
def task(cfg: DictConfig) -> None:
    print(f"case {cfg.case}", flush=True)
    owns = os.environ.get("AUTOWARE_CARLA_SCENARIO_SWEEPER_OWNS_RETRIES")
    print(f"queue retries owned by the sweeper: {owns}", flush=True)
    raised = Path.cwd() / f"raised{cfg.case}"
    if cfg.get("record_then_kill", None) == cfg.case:
        import signal
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        record = (Path.cwd() / "gate_pass.json").read_text()
        (output_dir / "App_gate.json").write_text(record.replace("STEM", "App"))
        result = {"passed": True, "message": "App", "elapsed_seconds": 1.0}
        (output_dir / "App_result.json").write_text(json.dumps(result))
        os.kill(os.getppid(), signal.SIGKILL)
        os._exit(1)
    if cfg.get("record_then_raise", None) == cfg.case:
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        stem, n = "App", 0
        while run_outputs_exist(output_dir, stem):
            n += 1
            stem = f"App-{n}"
        record = (Path.cwd() / "gate_pass.json").read_text()
        (output_dir / f"{stem}_gate.json").write_text(record.replace("STEM", stem))
        raise RuntimeError(f"case {cfg.case} raised after its gate record")
    if cfg.get("raise_case", None) == cfg.case or cfg.case in cfg.get(
        "raise_cases", []
    ):
        raise RuntimeError(f"case {cfg.case} raised")
    if cfg.get("raise_once", False) and not raised.exists():
        raised.write_text("yes")
        raise RuntimeError("CARLA went away")
    if cfg.get("pass_then_raise", False):
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        stem, n = "App", 0
        while run_outputs_exist(output_dir, stem):
            n += 1
            stem = f"App-{n}"
        first = not raised.exists()
        (output_dir / f"{stem}_coverage.json").write_text("{}")
        (output_dir / f"{stem}.trajectory.jsonl").write_text("")
        if first:
            raised.write_text("yes")
            raise RuntimeError("CARLA went away before the result")
        result = {"passed": False, "message": stem, "elapsed_seconds": 1.0}
        (output_dir / f"{stem}_result.json").write_text(json.dumps(result))
        return
    if cfg.get("hang_case", None) == cfg.case:
        import time
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        stem, n = "App", 0
        while run_outputs_exist(output_dir, stem):
            n += 1
            stem = f"App-{n}"
        result = {"passed": True, "message": stem, "elapsed_seconds": 1.0}
        (output_dir / f"{stem}_result.json").write_text(json.dumps(result))
        (Path.cwd() / f"hanging{cfg.case}").write_text("yes")
        time.sleep(120)
    late_crash = cfg.get("late_crash", None)
    if late_crash:
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        passed = not cfg.get("fail", False)
        result = {"passed": passed, "message": "App", "elapsed_seconds": 1.0}
        if cfg.get("late_invalid", False):
            result.update(INVALID)
        (output_dir / "App_result.json").write_text(json.dumps(result))
        if late_crash == "raise":
            raise RuntimeError("the Rerun conversion raised after the result")
        if late_crash == "die":
            import signal
            os.kill(os.getpid(), signal.SIGKILL)
        if late_crash == "hang":
            import time
            time.sleep(120)
        return
    if cfg.get("service_logs_once", False):
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        for name in (
            "backend_sumo.log",
            "autoware-000-ego.log",
            "autoware-build.log",
            "raw_output.log",
        ):
            with (output_dir / name).open("a") as log:
                log.write("attempt\\n")
        stem, n = "App", 0
        while run_outputs_exist(output_dir, stem):
            n += 1
            stem = f"App-{n}"
        (output_dir / f"{stem}.log").write_text("")
        if not raised.exists():
            raised.write_text("yes")
            raise RuntimeError("CARLA went away")
        result = {"passed": True, "message": stem, "elapsed_seconds": 1.0}
        (output_dir / f"{stem}_result.json").write_text(json.dumps(result))
        return
    if cfg.get("gated", False):
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        stem, n = "App", 0
        while run_outputs_exist(output_dir, stem):
            n += 1
            stem = f"App-{n}"
        record = (Path.cwd() / "gate_pass.json").read_text()
        (output_dir / f"{stem}_coverage.json").write_text("{}")
        (output_dir / f"{stem}_gate.json").write_text(record.replace("STEM", stem))
        result = {"passed": True, "message": stem, "elapsed_seconds": 1.0}
        (output_dir / f"{stem}_result.json").write_text(json.dumps(result))
        return
    if cfg.get("raise_value", False):
        raise ValueError("some distinctive text")
    if cfg.get("hang", False):
        import time
        (Path.cwd() / f"hanging{cfg.case}").write_text("yes")
        time.sleep(120)
    if cfg.get("die", False):
        import signal
        os.kill(os.getpid(), signal.SIGKILL)
    if cfg.get("kill_sweep", False) or cfg.get("kill_sweep_case", None) == cfg.case:
        import signal
        os.kill(os.getppid(), signal.SIGKILL)
        os._exit(1)
    if cfg.get("refuse", False):
        # What examples/run.py:_hydra_main does for a refused scenario.
        raise SystemExit(2)
    if cfg.get("exit4", False):
        # A scenario exiting 4 of its own accord, with no result (#4223).
        raise SystemExit(4)
    passed = not cfg.get("fail", False)
    # Where ScenarioRunner writes it: the sweeper reads the verdict there.
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    result = {"passed": passed}
    if cfg.case in cfg.get("invalid_cases", []):
        result.update(INVALID)
    (output_dir / "App_result.json").write_text(json.dumps(result))


if __name__ == "__main__":
    task()
"""

#: ``scenario --multirun`` through Hydra's basic sweeper, with the run of a
#: scenario faked: each case passes or fails as its ``+verdict`` says.
#: ``record_then_raise`` writes a gate record into the case's directory and
#: raises; ``hang`` writes ``hanging`` in the working directory and sleeps.
_BASIC_APP = """
import sys
from pathlib import Path
from types import SimpleNamespace

from hydra.core.hydra_config import HydraConfig

from autoware_carla_scenario.examples import run


def fake_run_scenario(cfg, **_):
    if str(cfg.verdict) == "record_then_raise":
        output_dir = Path(HydraConfig.get().runtime.output_dir)
        (output_dir / "App_gate.json").write_text("{}")
        raise RuntimeError("raised after its gate record")
    if str(cfg.verdict) == "hang":
        import time
        (Path.cwd() / "hanging").write_text("yes")
        time.sleep(120)
    if str(cfg.verdict) == "raise":
        print("case verdict=raise", flush=True)
        raise RuntimeError("CARLA went away")
    if str(cfg.verdict) == "refuse":
        print("case verdict=refuse", flush=True)
        raise run.ScenarioTypeError("does not type-check")
    if str(cfg.verdict) == "kill":
        # The sweep dies with its case: CARLA segfaulting it, the OOM killer.
        import os
        import signal
        os.kill(os.getpid(), signal.SIGKILL)
    passed = str(cfg.verdict) == "pass"
    print(f"case verdict={cfg.verdict}", flush=True)
    if str(cfg.verdict) == "invalid":
        # A run an invalid condition ended (ScenarioResult.verdict).
        return SimpleNamespace(passed=False, verdict="invalid")
    return SimpleNamespace(passed=passed)


run.run_scenario = fake_run_scenario
sys.argv = ["scenario", *sys.argv[1:]]
run.main()
"""


def _run(
    app: str,
    tmp_path: Path,
    *args: str,
    resume_from: int | str | None = None,
    mode: str = "--multirun",
    sweep_dir: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "app.py"
    script.write_text(textwrap.dedent(app), encoding="utf-8")
    # A resume point would skip the cases.
    env = {k: v for k, v in os.environ.items() if k != "SWEEP_RESUME_FROM"}
    if resume_from is not None:
        # What `scenario --resume-from N` passes the sweeper.
        env["SWEEP_RESUME_FROM"] = str(resume_from)
    if "hydra/sweeper=lanelet_constraint" in args and not any(
        "server.cooldown_seconds" in arg for arg in args
    ):
        # The app's config has no server group: an absent cooldown is the
        # default 2 s (#2161), which the sweeper would wait between cases.
        args = (*args, "+server.cooldown_seconds=0")
    return subprocess.run(
        [
            sys.executable,
            str(script),
            mode,
            *args,
            f"hydra.sweep.dir={sweep_dir or tmp_path / 'multirun'}",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
        env=env,
        check=False,
    )


@pytest.mark.parametrize(
    ("fail", "summary", "returncode"),
    [
        ("true", "0/2 succeeded, 2 failed", 1),
        ("false", "2/2 succeeded, 0 failed", 0),
    ],
)
def test_lanelet_sweeper_exit_code(
    tmp_path: Path, fail: str, summary: str, returncode: int
) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        f"+fail={fail}",
    )
    output = proc.stdout + proc.stderr
    assert summary in output, output
    assert proc.returncode == returncode, output
    if returncode:
        assert "2 of 2 case(s) failed" in output, output


def test_lanelet_sweeper_does_not_retry_a_case_that_ran_and_failed(
    tmp_path: Path,
) -> None:
    """A FAILED verdict is final, as in ScenarioQueue: only a raise is retried (#709)."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=2",
        "+fail=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert output.count("case 1") == 1, output
    assert output.count("case 2") == 1, output
    assert "0/2 succeeded, 2 failed" in output, output


@pytest.mark.parametrize(
    ("args", "returncode", "summary", "message"),
    [
        (
            ("+invalid_cases=[1]",),
            0,
            "1/2 succeeded, 0 failed (0 timed out), 1 invalid.",
            None,
        ),
        (
            ("+invalid_cases=[1,2]",),
            1,
            "0/2 succeeded, 0 failed (0 timed out), 2 invalid.",
            "Sweep failed: all 2 case(s) were invalid: none tested its scenario.",
        ),
        (
            ("+invalid_cases=[1]", "+fail=true"),
            1,
            "0/2 succeeded, 1 failed (0 timed out), 1 invalid.",
            "Sweep failed: 1 of 2 case(s) failed (0 timed out), 1 invalid.",
        ),
    ],
)
def test_lanelet_sweeper_leaves_invalid_cases_out(
    tmp_path: Path,
    args: tuple[str, ...],
    returncode: int,
    summary: str,
    message: str | None,
) -> None:
    """#4223: a case an invalid condition ended did not test its scenario: it
    is not retried, leaves no marker, and is left out of what the sweep
    counts, as a glob batch leaves it out (``batch_passed``).  Invalid and
    passed cases pass; invalid ones alone tested nothing and fail; a failed
    case still fails the sweep."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=2",
        *args,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == returncode, output
    # Not retried: each case ran once.
    assert output.count("case 1") == 1, output
    assert output.count("case 2") == 1, output
    assert "Scenario INVALID (attempt 1/3)" in output, output
    assert summary in output, output
    if message is None:
        assert "Sweep failed" not in output, output
    else:
        assert message in output, output
    # Judged, as a failed verdict is: no marker refuses the sweep's gate.
    assert _markers(tmp_path / "multirun") == {}


def test_lanelet_sweeper_retries_an_exit_4_without_an_invalid_result(
    tmp_path: Path,
) -> None:
    """#4223: exit status 4 is an invalid verdict only when the case's result
    says so.  A case that exits 4 of its own accord and wrote no result is no
    verdict: it is retried, and counted as failed, with its marker."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+exit4=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert output.count("case 1") == 2, output
    assert output.count("case 2") == 2, output
    assert "Scenario INVALID" not in output, output
    assert "0/2 succeeded, 2 failed (0 timed out)." in output, output
    assert "Sweep failed: 2 of 2 case(s) failed" in output, output
    markers = _markers(tmp_path / "multirun")
    assert sorted(markers) == ["0", "1"], output
    assert {m["reason"] for m in markers.values()} == {"exit code 4"}, markers


def test_lanelet_sweeper_keeps_an_invalid_verdict_of_a_job_that_ended_late(
    tmp_path: Path,
) -> None:
    """#4223: a case that wrote an invalid result and then raised winding
    down keeps its verdict, as one that passed or failed does (#2416): not
    retried, no marker, left out of the count."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+sweep.one=true",
        "+server.cooldown_max_retries=2",
        "+late_crash=raise",
        "+late_invalid=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert output.count("case 1") == 1, output
    assert "Scenario INVALID, but its job ended late" in output, output
    assert "0/1 succeeded, 0 failed (0 timed out), 1 invalid." in output, output
    assert "Sweep failed: all 1 case(s) were invalid" in output, output
    assert _markers(tmp_path / "multirun") == {}


def test_lanelet_sweeper_retries_a_case_that_raised(tmp_path: Path) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+raise_once=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert output.count("case 1") == 2, output
    assert output.count("case 2") == 2, output
    assert "2/2 succeeded, 0 failed" in output, output


def test_a_retried_case_keeps_none_of_the_failed_attempts_outputs(
    tmp_path: Path,
) -> None:
    """Before a retry the sweeper removes what the failed attempt wrote in the
    job's directory, as the queue and the SLURM worker do (#1373).

    The first attempt wrote its coverage file and trajectory log, then raised
    before its result; the retry failed.  The coverage merge, which reads
    every coverage file, must read the retry's alone, as the sweeper's verdict
    does.
    """
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _read_verdict,
    )

    date, time = "2026-11-04", "10-00-00"
    session = tmp_path / "multirun" / date / time
    # An earlier sweep's run in a directory named again is replaced (#1956);
    # a file that is not a run's output is not touched.
    (session / "1").mkdir(parents=True)
    (session / "1" / "AnEarlierRun_result.json").write_text('{"passed": true}')
    (session / "1" / "notes.txt").write_text("mine")
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+pass_then_raise=true",
        sweep_dir=session,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert output.count("case 1") == 2, output
    assert "0/2 succeeded, 2 failed" in output, output

    job = session / "0"
    assert sorted(p.name for p in job.iterdir() if p.name != ".hydra") == [
        "App.trajectory.jsonl",
        "App_coverage.json",
        "App_result.json",
        "app.log",  # Hydra's job log, not a CARLA recorder log
    ]
    assert _read_verdict(job) == "failed"
    assert sorted(p.name for p in (session / "1").glob("*_result.json")) == [
        "App_result.json",
    ]
    assert (session / "1" / "notes.txt").read_text() == "mine"
    assert len(list(session.glob("*/*_coverage.json"))) == 2  # one per case


@pytest.mark.parametrize(
    ("content", "verdict"),
    [
        ('{"passed": true}', "passed"),
        ('{"passed": false}', "failed"),
        ('{"passed": false, "verdict": "invalid"}', "invalid"),
        ('{"passed": false, "invalid": {"condition": "c"}}', "invalid"),
        ('{"passed": false, "verdict": "failed", "invalid": null}', "failed"),
        ("{}", None),
        ('{"passed": "false"}', None),
        ('{"passed": 1}', None),
        ('{"passed": null}', None),
        ("[true]", None),
        ("1", None),
        ("not json", None),
    ],
)
def test_read_verdict_takes_only_a_boolean_passed(
    tmp_path: Path, content: str, verdict: str | None
) -> None:
    """A result without a boolean ``passed`` is no verdict, so the case fails.
    One an invalid condition ended reads as ``invalid`` (#4223).

    ``"passed": "false"`` is truthy and a missing key used to read as a pass
    (#1711); the gate reads both as not passed.
    """
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _read_verdict,
    )

    (tmp_path / "App_result.json").write_text(content, encoding="utf-8")
    assert _read_verdict(tmp_path) == verdict


def test_the_stems_a_retry_removes_are_those_of_run_outputs(tmp_path: Path) -> None:
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _run_output_stems,
    )

    for name in (
        "X_result.json",
        "Y.sensors.rrd",  # a recording left half done: stem Y, not Y.sensors
        "Z.log",  # a CARLA recorder log
        "app.log",  # Hydra's job log
        "notes.txt",
    ):
        (tmp_path / name).write_text("")
    (tmp_path / "W.t4").mkdir()
    (tmp_path / ".hydra").mkdir()
    assert _run_output_stems(tmp_path, "app.log") == {"W", "X", "Y", "Z"}
    assert _run_output_stems(tmp_path / "missing", None) == set()


def test_lanelet_sweeper_turns_off_the_retries_of_its_cases_queue(
    tmp_path: Path,
) -> None:
    """The sweeper retries a case; its queue must not too, or retries stack."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=2",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert output.count("queue retries owned by the sweeper: 1") == 2, output


def test_lanelet_sweeper_that_raised_on_every_attempt_fails(tmp_path: Path) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+raise_once=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "0/2 succeeded, 2 failed" in output, output


def test_lanelet_sweeper_logs_why_a_case_raised(tmp_path: Path) -> None:
    """Hydra stores what a case raised without logging it; the sweeper logs it (#1232).

    With its traceback, on the terminal and in the job's log file.
    """
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+raise_value=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "0/2 succeeded, 2 failed" in output, output
    assert "ValueError: some distinctive text" in output, output
    # Once per case, not again by the child's own exception handler.
    assert output.count("Traceback (most recent call last)") == 2, output
    assert "Job raised an exception in child process" not in output, output
    for job in ("0", "1"):
        job_log = (tmp_path / "multirun" / job / "app.log").read_text(encoding="utf-8")
        assert "ValueError: some distinctive text" in job_log, job_log
        assert "Traceback (most recent call last)" in job_log, job_log


@pytest.mark.parametrize(
    ("return_value", "hydra_cfg", "configure_log_raises"),
    [
        (ValueError("boom"), None, False),  # no Hydra config: logged as is
        ("not an exception", None, False),
        (ValueError("boom"), {"hydra": {"job_logging": {}}}, True),
    ],
)
def test_logging_what_a_case_raised_never_changes_its_exit_code(
    monkeypatch: pytest.MonkeyPatch,
    return_value: Any,
    hydra_cfg: Any,
    configure_log_raises: bool,
) -> None:
    """Whatever logging the exception does, a FAILED case exits 1."""
    from hydra.core.utils import JobReturn, JobStatus
    from omegaconf import OmegaConf

    import autoware_carla_scenario.sweeper.lanelet_constraint_sweeper as lcs

    def _raise(*_: Any) -> None:
        raise RuntimeError("configure_log failed")

    if configure_log_raises:
        monkeypatch.setattr(lcs, "configure_log", _raise)
    ret = JobReturn(
        overrides=["+case=1"],
        hydra_cfg=None if hydra_cfg is None else OmegaConf.create(hydra_cfg),
        status=JobStatus.FAILED,
    )
    ret.return_value = return_value
    assert lcs._job_exit_code([ret]) == 1


@pytest.mark.parametrize(
    ("result", "exit_code"),
    [
        ({"passed": True, "verdict": "passed"}, 0),
        ({"passed": False, "verdict": "failed"}, 3),
        ({"passed": False, "verdict": "invalid", "invalid": {"at": 1.0}}, 4),
    ],
)
def test_job_exit_code_tells_an_invalid_case_from_a_failed_one(
    tmp_path: Path, result: dict[str, Any], exit_code: int
) -> None:
    """#4223: a case an invalid condition ended exits with its own status,
    not the failed verdict's, so the sweep neither retries nor counts it."""
    import json

    from hydra.core.utils import JobReturn, JobStatus
    from omegaconf import OmegaConf

    import autoware_carla_scenario.sweeper.lanelet_constraint_sweeper as lcs

    (tmp_path / "App_result.json").write_text(json.dumps(result))
    ret = JobReturn(
        overrides=["+case=1"],
        hydra_cfg=OmegaConf.create(
            {"hydra": {"runtime": {"output_dir": str(tmp_path)}}}
        ),
        status=JobStatus.COMPLETED,
    )
    assert lcs._job_exit_code([ret]) == exit_code


@pytest.mark.parametrize(
    ("args", "resume_from", "message"),
    [
        (("+sweep.none=true",), None, "expands to no case"),
        ((), 3, "--resume-from 3 is past the sweep's 2 case(s)"),
        ((), 9999, "--resume-from 9999 is past the sweep's 2 case(s)"),
    ],
)
def test_lanelet_sweeper_that_runs_no_case_exits_1(
    tmp_path: Path, args: tuple[str, ...], resume_from: int | None, message: str
) -> None:
    """As a glob batch with no case left to run does (#710)."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        *args,
        resume_from=resume_from,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert message in output, output
    assert "case 1" not in output, output


def test_lanelet_sweeper_resumes_at_its_last_case(tmp_path: Path) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        resume_from=2,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "case 1" not in output, output
    assert "case 2" in output, output


@pytest.mark.parametrize(
    ("config", "env", "first_case"),
    [
        # --resume-from (the variable) wins over sweep.resume_from (#1784).
        ("1", 2, "case 2"),
        ("2", 1, "case 1"),
        # The config alone.
        ("2", None, "case 2"),
        # 0 and null in the config: not set.
        ("0", None, "case 1"),
        ("null", None, "case 1"),
        # A variable of 0 or empty is not set either: the config stands.
        ("2", "0", "case 2"),
        ("2", "", "case 2"),
    ],
)
def test_lanelet_sweeper_resume_point_precedence(
    tmp_path: Path, config: str, env: int | str | None, first_case: str
) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        f"+sweep.resume_from={config}",
        resume_from=env,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert first_case in output, output
    if first_case == "case 2":
        assert "case 1" not in output, output


@pytest.mark.parametrize(
    ("config", "env", "message"),
    [
        ("true", None, "Error: sweep.resume_from must be a whole number of at least 1"),
        ("2.7", None, "Error: sweep.resume_from must be a whole number of at least 1"),
        ("3.0", None, "Error: sweep.resume_from must be a whole number of at least 1"),
        ("abc", None, "Error: sweep.resume_from must be a whole number of at least 1"),
        ("-3", None, "Error: sweep.resume_from must be a whole number of at least 1"),
        # Refused even when --resume-from overrides it.
        ("abc", 2, "Error: sweep.resume_from must be a whole number of at least 1"),
        # The variable is checked as strictly.
        (
            "null",
            "abc",
            "Error: SWEEP_RESUME_FROM must be a whole number of at least 1",
        ),
        ("null", "-1", "Error: SWEEP_RESUME_FROM must be a whole number of at least 1"),
        (
            "null",
            "2.5",
            "Error: SWEEP_RESUME_FROM must be a whole number of at least 1",
        ),
    ],
)
def test_lanelet_sweeper_refuses_a_bad_resume_point_before_any_case(
    tmp_path: Path, config: str, env: int | str | None, message: str
) -> None:
    """#1784: one line and exit 2, not a truncation, a run of every case or
    int()'s traceback."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        f"+sweep.resume_from={config}",
        resume_from=env,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 2, output
    assert message in output, output
    assert "Traceback" not in output, output
    assert "case 1" not in output, output
    assert "case 2" not in output, output


@pytest.mark.parametrize(
    ("config", "env", "expected"),
    [
        (None, None, 0),
        (0, None, 0),
        (3, None, 3),
        (None, "4", 4),
        (None, " 4 ", 4),
        (None, "", 0),
        (None, "0", 0),
        (5, "10", 10),
        (10, "5", 5),
        (5, "0", 5),
        (5, "", 5),
    ],
)
def test_resume_from_reads_the_variable_over_the_config(
    config: Any, env: str | None, expected: int
) -> None:
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _resume_from,
    )

    assert _resume_from(config, env) == expected


@pytest.mark.parametrize(
    ("config", "env", "match"),
    [
        (True, None, "sweep.resume_from must be a whole number"),
        (False, None, "sweep.resume_from must be a whole number"),
        (2.7, None, "sweep.resume_from must be a whole number"),
        (3.0, None, "sweep.resume_from must be a whole number"),
        ("3", None, "sweep.resume_from must be a whole number"),
        ("abc", None, "sweep.resume_from must be a whole number"),
        (-3, None, "sweep.resume_from must be a whole number"),
        ([1], None, "sweep.resume_from must be a whole number"),
        # A bad config value is refused even when the variable wins.
        (-3, "2", "sweep.resume_from must be a whole number"),
        (None, "abc", "SWEEP_RESUME_FROM must be a whole number"),
        (None, "-1", "SWEEP_RESUME_FROM must be a whole number"),
        (None, "+1", "SWEEP_RESUME_FROM must be a whole number"),
        (None, "2.5", "SWEEP_RESUME_FROM must be a whole number"),
        (None, "\u00b2", "SWEEP_RESUME_FROM must be a whole number"),
    ],
)
def test_resume_from_refuses_what_is_not_a_whole_number(
    config: Any, env: str | None, match: str
) -> None:
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _resume_from,
    )

    with pytest.raises(ValueError, match=match):
        _resume_from(config, env)


@pytest.mark.parametrize(
    ("verdicts", "returncode"),
    [("pass,fail,pass", 1), ("pass,pass", 0)],
)
def test_basic_sweeper_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verdicts: str, returncode: int
) -> None:
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(_BASIC_APP, tmp_path, f"+verdict={verdicts}")
    output = proc.stdout + proc.stderr
    # Every case ran: a failed one does not end the sweep.
    assert output.count("case verdict=") == len(verdicts.split(",")), output
    assert proc.returncode == returncode, output
    if returncode:
        assert "1 of 3 case(s) failed" in output, output


@pytest.mark.parametrize(
    ("verdicts", "returncode", "summary"),
    [
        ("invalid,pass", 0, None),
        ("invalid,invalid", 1, "Sweep failed: all 2 case(s) were invalid"),
        ("invalid,fail,pass", 1, "Sweep failed: 1 of 3 case(s) failed (1 invalid):"),
    ],
)
def test_basic_sweeper_leaves_invalid_cases_out(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    verdicts: str,
    returncode: int,
    summary: str | None,
) -> None:
    """#4223: a case an invalid condition ended did not test its scenario, and
    is left out of what the sweep counts, as a glob batch leaves it out
    (``batch_passed``): invalid and passed cases pass, invalid ones alone
    tested nothing and fail, and a failed case still fails the sweep."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(_BASIC_APP, tmp_path, f"+verdict={verdicts}")
    output = proc.stdout + proc.stderr
    assert output.count("case verdict=") == len(verdicts.split(",")), output
    assert proc.returncode == returncode, output
    if summary is None:
        assert "Sweep failed" not in output, output
    else:
        assert summary in proc.stderr, output
        if "case(s) failed" in summary:
            listed = proc.stderr.split(summary, 1)[1]
            assert "+verdict=fail" in listed, output
            assert "+verdict=invalid" not in listed, output
    assert _markers(tmp_path / "multirun") == {}


def test_basic_sweeper_runs_past_a_case_that_raised_and_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2294: a case that raises does not end Hydra's basic sweep, nor hide
    the cases that failed: every case runs, the raising case's traceback is
    logged, and the summary names it and the failed case, exit 1."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(_BASIC_APP, tmp_path, "+verdict=raise,fail,pass")
    output = proc.stdout + proc.stderr
    assert output.count("case verdict=") == 3, output
    assert proc.returncode == 1, output
    # Logged by Hydra's job logging (stdout); the summary goes to stderr.
    assert "Traceback" in output, output
    assert "Case +verdict=raise raised RuntimeError" in output, output
    assert "Sweep failed: 2 of 3 case(s) failed:" in proc.stderr, output
    summary = proc.stderr.split("Sweep failed:", 1)[1]
    assert "+verdict=raise (errored: RuntimeError: CARLA went away)" in summary
    assert "+verdict=fail" in summary
    assert "+verdict=pass" not in summary


@pytest.mark.parametrize(
    ("sweeper", "launcher", "recorded"),
    [
        (
            "hydra._internal.core_plugins.basic_sweeper.BasicSweeper",
            "hydra._internal.core_plugins.basic_launcher.BasicLauncher",
            True,
        ),
        (
            "hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper",
            "hydra._internal.core_plugins.basic_launcher.BasicLauncher",
            False,
        ),
        (
            "hydra._internal.core_plugins.basic_sweeper.BasicSweeper",
            "hydra_plugins.hydra_joblib_launcher.joblib_launcher.JoblibLauncher",
            False,
        ),
    ],
)
def test_only_hydras_basic_sweep_records_a_raise(
    monkeypatch: pytest.MonkeyPatch, sweeper: str, launcher: str, recorded: bool
) -> None:
    """Another sweeper or launcher may run the case in another process, where
    what is recorded never reaches main(): the case raises, as before."""
    from hydra.types import RunMode
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run

    hydra_cfg = OmegaConf.create(
        {
            "mode": RunMode.MULTIRUN,
            "sweeper": {"_target_": sweeper},
            "launcher": {"_target_": launcher},
            "overrides": {"task": ["+verdict=raise"]},
        }
    )

    class FakeHydraConfig:
        @staticmethod
        def initialized() -> bool:
            return True

        @staticmethod
        def get() -> Any:
            return hydra_cfg

    monkeypatch.setattr(run, "HydraConfig", FakeHydraConfig)
    monkeypatch.delenv("AUTOWARE_CARLA_SCENARIO_SWEEPER_OWNS_RETRIES", raising=False)
    monkeypatch.setattr(run, "_multirun_failed", [])
    monkeypatch.setattr(run, "_multirun_ran", [])
    assert run._record_basic_sweeper_error(RuntimeError("boom")) is recorded
    assert bool(run._multirun_failed) is recorded


def test_task_overrides_keep_an_escaped_interpolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#3668: the overrides are read as given, ``\\${`` and all, as Hydra
    records them, not resolved back into an interpolation's ``${``; and an
    interpolation that cannot be resolved does not lose them all."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run

    task = ["+note='a\\${b}c'", "+other=${missing}", "+verdict=fail"]
    hydra_cfg = OmegaConf.create({"overrides": {"task": task}})

    class FakeHydraConfig:
        @staticmethod
        def get() -> Any:
            return hydra_cfg

    monkeypatch.setattr(run, "HydraConfig", FakeHydraConfig)
    assert run._task_overrides() == task


def test_basic_sweeper_names_its_cases_with_their_escapes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3668: a case whose override escapes an interpolation's ``${`` as
    ``\\${`` (``hydra_override.quote_value``) is named, in the summary and
    in its marker, with the escape that reruns it as it ran."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    note = "+note='a\\${b}c'"
    proc = _run(_BASIC_APP, tmp_path, note, "+verdict=raise,fail")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    summary = proc.stderr.split("Sweep failed:", 1)[1]
    assert f"{note} +verdict=raise (errored: RuntimeError" in summary, output
    assert f"{note} +verdict=fail\n" in summary, output
    assert "${b}" not in summary.replace("\\${b}", ""), output
    markers = _markers(tmp_path / "multirun")
    assert markers["0"]["overrides"] == [note, "+verdict=raise"], output


def test_a_single_run_that_raises_still_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside a sweep a raise is Hydra's, exit 1 with its traceback, as before."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    script = tmp_path / "app.py"
    script.write_text(textwrap.dedent(_BASIC_APP), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(script), "+verdict=raise", f"hydra.run.dir={tmp_path}/r"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
        check=False,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "RuntimeError: CARLA went away" in proc.stderr, output
    assert "Sweep failed" not in output, output


def test_lanelet_sweeper_stops_with_2_on_a_refused_case(tmp_path: Path) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+refuse=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 2, output
    # The second case would be refused too: it does not run.
    assert "case 1" in output, output
    assert "case 2" not in output, output
    assert "REFUSED" in output, output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ("+t4scene.enabled=true", "+t4scene.step_s=0.07"),
            "t4scene.step_s",
        ),
        (("+server.world_reset=bogus",), "server.world_reset"),
        (("+scenario.timeout_seconds=-1",), "scenario.timeout_seconds"),
        (("+server.cooldown_max_retries=-1",), "server.cooldown_max_retries"),
    ],
)
def test_lanelet_sweeper_refuses_a_bad_config_value_before_any_case(
    tmp_path: Path, args: tuple[str, ...], message: str
) -> None:
    """#1233: a value every case's run would refuse is refused once, with 2,
    before any case is forked -- not by every case in turn, each retried."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        *args,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 2, output
    assert f"Error: {message}" in output, output
    assert "case 1" not in output, output
    assert "Launching" not in output, output
    assert output.count(message) == 1, output


@pytest.mark.parametrize(
    "swept", [("seed=1,2",), ("+a=range(0,2)", "+b=choice(x,y)")], ids=["one", "two"]
)
def test_lanelet_sweeper_refuses_a_hydra_sweep_override_before_any_case(
    tmp_path: Path, swept: tuple[str, ...]
) -> None:
    """#3740: a sweep of the command line's own was given to every case as
    it is, each of which was forked to fail composing it.  It is refused
    once, with one line and 2, before any case is forked."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        *swept,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 2, output
    assert proc.stderr.splitlines() == [
        "Error: the lanelet_constraint sweeper does not expand Hydra sweep "
        f"overrides ({', '.join(swept)}): enumerate the values in the "
        "scenario's sweep (sweep.constraints: {<key>: [{type: values, "
        "values: [...]}]}) or run each value with its own command"
    ], output
    assert "case 1" not in output, output
    assert "Launching" not in output, output
    assert "Ambiguous value" not in output, output


def test_scenario_lanelet_sweep_refuses_a_hydra_sweep_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#3740's reproduction: ``scenario --multirun`` of a shipped scenario
    with ``seed=1,2`` exits 2 before its map is loaded or a case runs (no
    CARLA needed: the refusal comes before any fork)."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(
        _BASIC_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "scenario=lane_change/left",
        "++sweep.case_index=0",
        "server.cooldown_seconds=0",
        "+verdict=pass",
        "seed=1,2",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 2, output
    assert (
        "Error: the lanelet_constraint sweeper does not expand Hydra sweep "
        "overrides (seed=1,2): "
    ) in proc.stderr, output
    assert "case verdict=" not in output, output
    assert "Launching" not in output, output
    assert "Ambiguous value" not in output, output
    assert "Traceback" not in output, output


#: The stubs of :data:`_SWEEPER_APP` that stand in for the sweeper's checks
#: before it expands the sweep: without them the real ones run.
_PRE_EXPANSION_STUBS = (
    "lcs.check_constraint_keys = lambda sweep: None\n",
    "lcs.load_sweep_map = lambda map_cfg, **_: object()\n",
)


def _scenario_app(tmp_path: Path, *, real_checks: bool = False) -> str:
    """:data:`_SWEEPER_APP` with a ``scenario`` config group holding
    ``cut_in/left``, so ``+scenario=cut_in/left`` is the sweep's scenario
    choice, as ``scenario=cut_in/left`` is a real sweep's.  With
    *real_checks*, the sweep's constraint keys are checked and its map
    loaded by the sweeper's own functions, not stubs."""
    group = tmp_path / "conf" / "scenario" / "cut_in"
    group.mkdir(parents=True)
    (group / "left.yaml").write_text("{}\n", encoding="utf-8")
    old = "config_path=None"
    assert old in _SWEEPER_APP
    app = _SWEEPER_APP.replace(old, 'config_path="conf"')
    if real_checks:
        for stub in _PRE_EXPANSION_STUBS:
            assert stub in app
            app = app.replace(stub, "")
    return app


def test_lanelet_sweeper_refuses_an_invalid_sweep_with_one_line(
    tmp_path: Path,
) -> None:
    """#1705: a sweep config expand_sweep refuses prints one
    ``Error: <scenario>: <message>`` line, as scenario-expand does, and exits
    1 with no traceback and before any case runs."""
    proc = _run(
        _scenario_app(tmp_path),
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+scenario=cut_in/left",
        "+sweep.constraints={}",
        "+sweep.invalid=true",
    )
    output = proc.stdout + proc.stderr
    line = "Error: cut_in/left: OddSampler: ODD default has no module urban"
    assert proc.returncode == 1, output
    assert proc.stderr.splitlines() == [line], output
    assert "Traceback" not in output, output
    assert "case 1" not in output, output
    assert "Launching" not in output, output


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ("+sweep.constraints={a: [{}], b: [{}]}",),
            "sweep.constraints sweeps one parameter; got keys ['a', 'b']",
        ),
        (
            (
                "+sweep.constraints={ego.spawn_lanelet_id: [{}]}",
                "+map.directory=/nonexistent/no_map",
            ),
            "LaneletConstraintSweeper: Map directory /nonexistent/no_map "
            "does not exist",
        ),
    ],
    ids=["second-constraint-key", "missing-map"],
)
def test_lanelet_sweeper_refuses_a_sweep_before_expanding_it_with_one_line(
    tmp_path: Path, args: tuple[str, ...], message: str
) -> None:
    """#1705: the sweeper's own checks before it expands the sweep (the
    constraint keys, the map) refuse it in one line too, exit 1."""
    proc = _run(
        _scenario_app(tmp_path, real_checks=True),
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+scenario=cut_in/left",
        *args,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    lines = proc.stderr.splitlines()
    assert len(lines) == 1, output
    assert lines[0].startswith(f"Error: cut_in/left: {message}"), output
    assert "Traceback" not in output, output
    assert "Launching" not in output, output


def test_lanelet_sweeper_refuses_an_invalid_sweep_without_a_scenario(
    tmp_path: Path,
) -> None:
    """Without a ``scenario`` choice the line names none."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+sweep.invalid=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert proc.stderr.splitlines() == [
        "Error: OddSampler: ODD default has no module urban"
    ], output
    assert "Traceback" not in output, output


def test_lanelet_sweeper_keeps_the_traceback_of_an_unexpected_error(
    tmp_path: Path,
) -> None:
    """Only a ValueError is a refusal: any other error is a bug, shown with
    its traceback as Hydra shows it."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+sweep.broken=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "Traceback" in output, output
    assert "RuntimeError: an unexpected expansion bug" in output, output
    assert "\nError: an unexpected" not in "\n" + output, output


@pytest.mark.parametrize(
    "value", ["0.5", "-1", "nan", "inf", "90.5", "abc", "1e10", "2147483648"]
)
def test_lanelet_sweeper_refuses_a_bad_job_timeout_before_any_case(
    tmp_path: Path, value: str
) -> None:
    """#1418: 0.5 truncated to 0 (no timeout), a negative one disabled it
    silently; each is refused before any case is forked."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        f"+sweep.job_timeout_seconds={value}",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 2, output
    assert "Error: sweep.job_timeout_seconds must be a whole number" in output, output
    assert "Traceback" not in output, output
    assert "Launching" not in output, output
    assert "succeeded" not in output, output


@pytest.mark.parametrize("value", ["null", "0", "30", "30.0"])
def test_lanelet_sweeper_runs_with_a_valid_or_null_job_timeout(
    tmp_path: Path, value: str
) -> None:
    """#1418: ``null`` is the default (it raised a TypeError), 0 no timeout."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        f"+sweep.job_timeout_seconds={value}",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "2/2 succeeded, 0 failed" in output, output


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 120), (0, 0), (30, 30), (30.0, 30), (2**31 - 1, 2**31 - 1)],
)
def test_job_timeout_seconds_reads_a_whole_number_or_the_default(
    value: Any, expected: int
) -> None:
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _DEFAULT_JOB_TIMEOUT,
        _job_timeout_seconds,
    )

    assert _DEFAULT_JOB_TIMEOUT == 120
    assert _job_timeout_seconds(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        *(0.5, 90.5, -1, -0.5, float("nan"), float("inf"), True, "abc", [1], 2**31),
        1e10,
        # Text is refused, not cast, as sweep.resume_from's is (#2247).
        *("45", "900", " 90 ", "1e2", ""),
        pytest.param(10**400, id="huge"),  # too big for a float (#1652)
    ],
)
def test_job_timeout_seconds_refuses_what_is_not_a_whole_number_of_seconds(
    value: Any,
) -> None:
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _job_timeout_seconds,
    )

    with pytest.raises(ValueError, match="job_timeout_seconds must be a whole") as err:
        _job_timeout_seconds(value)
    if isinstance(value, str):
        assert repr(value) in str(err.value)


def test_lanelet_sweeper_runs_a_sweep_whose_config_values_are_valid(
    tmp_path: Path,
) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+t4scene.enabled=true",
        "+t4scene.step_s=0.1",
        "+scenario.timeout_seconds=30",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "2/2 succeeded, 0 failed" in output, output


@pytest.mark.parametrize("forked", [False, True])
def test_a_case_refused_for_a_config_value_exits_2_only_in_a_sweeper(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], forked: bool
) -> None:
    """The safety net: a value only a case's overrides set ends the sweep at
    that case (2), and is an ordinary config error (1) anywhere else."""
    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.sweeper.isolation import SWEEPER_OWNS_RETRIES_ENV

    from .test_video_removed import _shipped

    if forked:
        monkeypatch.setenv(SWEEPER_OWNS_RETRIES_ENV, "1")
    else:
        monkeypatch.delenv(SWEEPER_OWNS_RETRIES_ENV, raising=False)
    cfg = _shipped(["t4scene.enabled=true", "t4scene.step_s=0.07"])
    monkeypatch.setattr(
        run, "build_scenario", lambda *_, **__: pytest.fail("built the scenario")
    )
    hydra_main = run._hydra_main.__wrapped__  # type: ignore[attr-defined]
    if forked:
        with pytest.raises(SystemExit) as exited:
            hydra_main(cfg)
        assert exited.value.code == 2
        assert "Error: t4scene.step_s" in capsys.readouterr().err
    else:
        with pytest.raises(run.RunConfigError, match="t4scene.step_s"):
            hydra_main(cfg)


@pytest.mark.parametrize(
    ("verdicts", "returncode"),
    [("pass,fail,pass", 1), ("pass,pass", 0)],
)
def test_a_sweep_set_by_hydra_mode_runs_every_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verdicts: str, returncode: int
) -> None:
    """``hydra.mode=MULTIRUN`` sweeps as ``--multirun`` does: the first case
    does not end the sweep with its own verdict (#1034)."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(
        _BASIC_APP, tmp_path, f"+verdict={verdicts}", mode="hydra.mode=MULTIRUN"
    )
    output = proc.stdout + proc.stderr
    assert output.count("case verdict=") == len(verdicts.split(",")), output
    assert proc.returncode == returncode, output


@pytest.mark.parametrize(
    ("argv", "multirun"),
    [
        (["--multirun"], True),
        (["-m"], True),
        # Hydra's argparse takes a unique prefix of a long flag, and one-letter
        # flags run together (#3278).
        (["--multi"], True),
        (["--m"], True),
        (["-rm"], True),
        (["-mh"], True),
        (["--run"], False),
        (["hydra.mode=MULTIRUN"], True),
        (["++hydra.mode=MULTIRUN"], True),
        (["hydra.mode=RUN"], False),
        # Hydra refuses it: not a multirun.
        (["hydra.mode=multirun"], False),
        (["seed=1,2"], False),
    ],
)
def test_multirun_requested_in_argv(argv: list[str], multirun: bool) -> None:
    from autoware_carla_scenario.examples import run

    assert run._multirun_requested_in_argv(["scenario", *argv]) is multirun


@pytest.mark.parametrize("mode", ["RUN", "MULTIRUN"])
def test_is_multirun_inside_a_hydra_job_is_the_jobs_mode(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """In a job, the mode Hydra settled on wins over argv: a config may set it."""
    from types import SimpleNamespace

    from hydra.types import RunMode

    from autoware_carla_scenario.examples import run

    monkeypatch.setattr(run.HydraConfig, "initialized", staticmethod(lambda: True))
    monkeypatch.setattr(
        run.HydraConfig,
        "get",
        staticmethod(lambda: SimpleNamespace(mode=RunMode[mode])),
    )
    monkeypatch.setattr(sys, "argv", ["scenario", "seed=1,2"])
    assert run._is_multirun() is (mode == "MULTIRUN")


def test_is_multirun_outside_a_hydra_job_reads_argv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autoware_carla_scenario.examples import run

    monkeypatch.setattr(run.HydraConfig, "initialized", staticmethod(lambda: False))
    monkeypatch.setattr(sys, "argv", ["scenario", "hydra.mode=MULTIRUN"])
    assert run._is_multirun()
    monkeypatch.setattr(sys, "argv", ["scenario"])
    assert not run._is_multirun()


def test_basic_sweeper_stops_with_2_on_a_refused_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(_BASIC_APP, tmp_path, "+verdict=refuse,pass")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 2, output
    assert "does not type-check" in output, output
    assert output.count("case verdict=") == 1, output


def test_main_does_not_exit_for_an_earlier_calls_failed_cases(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The verdicts recorded are those of this main() call alone."""
    from autoware_carla_scenario.examples import run

    # main() reserves the sweep's multirun/ directory here (#1359).
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(run, "_multirun_failed", ["+verdict=fail"])
    monkeypatch.setattr(run, "_multirun_ran", ["+verdict=fail"])
    monkeypatch.setattr(run, "_cap_malloc_arenas", lambda: False)
    monkeypatch.setattr(run, "load_scenario_plugins", lambda: None)
    monkeypatch.setattr(run, "_hydra_main", lambda: None)
    monkeypatch.setattr(sys, "argv", ["scenario", "--multirun", "+verdict=pass"])
    run.main()  # no SystemExit


def _stub_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, hydra_main: Any) -> Any:
    """``examples.run`` with main()'s single-run path calling *hydra_main*,
    in *tmp_path*, where main() reserves the run's directory (#1359)."""
    from autoware_carla_scenario.examples import run

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(run, "_multirun_failed", [])
    monkeypatch.setattr(run, "_multirun_ran", [])
    monkeypatch.setattr(run, "_cap_malloc_arenas", lambda: False)
    monkeypatch.setattr(run, "load_scenario_plugins", lambda: None)
    monkeypatch.setattr(run, "_hydra_main", hydra_main)
    return run


def test_resume_from_is_this_main_calls_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--resume-from reaches the sweeper of its own run, not a later one's (#797)."""
    seen: list[str | None] = []
    run = _stub_main(
        monkeypatch,
        tmp_path,
        lambda: seen.append(os.environ.get("SWEEP_RESUME_FROM")),
    )
    monkeypatch.delenv("SWEEP_RESUME_FROM", raising=False)
    # The lanelet sweeper: the one Hydra sweeper that reads --resume-from,
    # which a single run or the basic sweeper refuses (#2089).
    argv = [
        "scenario",
        "--multirun",
        "scenario=a/b",
        "hydra/sweeper=lanelet_constraint",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--resume-from", "3"])
    run.main()
    monkeypatch.setattr(sys, "argv", list(argv))
    run.main()
    assert seen == ["3", None]
    assert "SWEEP_RESUME_FROM" not in os.environ


def test_resume_from_puts_back_the_value_it_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A value the user set stands for the runs without the flag, and comes
    back after one with it, even one that exits."""

    def hydra_main() -> None:
        seen.append(os.environ.get("SWEEP_RESUME_FROM"))
        raise SystemExit(1)

    seen: list[str | None] = []
    run = _stub_main(monkeypatch, tmp_path, hydra_main)
    monkeypatch.setenv("SWEEP_RESUME_FROM", "5")
    # The lanelet sweeper: the one Hydra sweeper that reads --resume-from,
    # which a single run or the basic sweeper refuses (#2089).
    argv = [
        "scenario",
        "--multirun",
        "scenario=a/b",
        "hydra/sweeper=lanelet_constraint",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--resume-from", "3"])
    with pytest.raises(SystemExit):
        run.main()
    assert os.environ["SWEEP_RESUME_FROM"] == "5"
    monkeypatch.setattr(sys, "argv", list(argv))
    with pytest.raises(SystemExit):
        run.main()
    assert seen == ["3", "5"]


@pytest.mark.parametrize(("owned", "retries"), [(False, 2), (True, 0)])
def test_a_case_forked_by_the_sweeper_runs_its_queue_without_retries(
    monkeypatch: pytest.MonkeyPatch, owned: bool, retries: int
) -> None:
    """``run_scenario``'s queue leaves a sweeper case's retries to the sweeper."""
    from omegaconf import OmegaConf

    from autoware_carla_scenario.examples import run
    from autoware_carla_scenario.sweeper.isolation import SWEEPER_OWNS_RETRIES_ENV

    if owned:
        monkeypatch.setenv(SWEEPER_OWNS_RETRIES_ENV, "1")
    else:
        monkeypatch.delenv(SWEEPER_OWNS_RETRIES_ENV, raising=False)
    cfg = OmegaConf.create({"server": {"cooldown_max_retries": 2}})
    assert run._queue_retries(cfg) == retries


# ---------------------------------------------------------------------------
# The marker of a job given up: case_errored.json (#1830)
# ---------------------------------------------------------------------------


def _markers(root: Path) -> dict[str, dict[str, Any]]:
    """Every ``case_errored.json`` under *root*, by its job directory's name."""
    import json

    return {
        p.parent.name: json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(root.rglob("case_errored.json"))
    }


@pytest.mark.parametrize(
    ("args", "exit_code", "reason"),
    [
        (("+raise_value=true",), 1, "exit code 1"),
        (("+die=true",), -9, "crashed (SIGKILL)"),
        (
            ("+hang=true", "+sweep.job_timeout_seconds=1"),
            None,
            "timed out after 1s",
        ),
    ],
)
def test_lanelet_sweeper_marks_a_job_given_up(
    tmp_path: Path, args: tuple[str, ...], exit_code: int | None, reason: str
) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        *args,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    markers = _markers(tmp_path / "multirun")
    assert sorted(markers) == ["0", "1"], output
    for job, marker in markers.items():
        assert marker["schema"] == "autoware_carla_scenario.case_errored/1"
        assert marker["exit_code"] == exit_code
        assert marker["attempts"] == 2
        assert marker["reason"] == reason
        assert f"+case={int(job) + 1}" in marker["overrides"]


@pytest.mark.parametrize(
    ("args", "returncode", "summary", "late"),
    [
        (("+late_crash=raise",), 0, "2/2 succeeded, 0 failed", "exit code 1"),
        (
            ("+late_crash=die", "+fail=true"),
            1,
            "0/2 succeeded, 2 failed (0 timed out)",
            "crashed (SIGKILL)",
        ),
        # The job must start and write its result inside the timeout before
        # it hangs: 1 s was too short for a loaded CI runner (#2859).
        (
            ("+late_crash=hang", "+sweep.job_timeout_seconds=5"),
            0,
            "2/2 succeeded, 0 failed",
            "timed out after 5s",
        ),
    ],
)
def test_a_verdict_written_before_a_late_crash_stands(
    tmp_path: Path,
    args: tuple[str, ...],
    returncode: int,
    summary: str,
    late: str,
) -> None:
    """#2416: a case whose run wrote its result and then raised, crashed or
    timed out while it wound down keeps that verdict: logged as a late
    crash, not retried, its outputs kept and no marker left."""
    import json

    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        *args,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == returncode, output
    assert summary in output, output
    assert output.count("case 1") == 1 and output.count("case 2") == 1, output
    assert f"but its job ended late ({late})" in output, output
    assert "Removing the outputs" not in output, output
    assert _markers(tmp_path / "multirun") == {}
    passed = "+fail=true" not in args
    for job in ("0", "1"):
        result = tmp_path / "multirun" / job / "App_result.json"
        assert json.loads(result.read_text())["passed"] is passed


def test_an_earlier_runs_verdict_does_not_stand_for_a_crash(tmp_path: Path) -> None:
    """#2416: only a result written since the attempt's marker is its
    verdict: an earlier run's in a directory the jobs share (and so not
    cleaned) leaves the crashed job crashed, retried and marked."""
    session = tmp_path / "multirun"
    (session / "shared").mkdir(parents=True)
    # The last stem in stem order, an earlier run's.
    (session / "shared" / "Zzz_result.json").write_text('{"passed": true}')
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+die=true",
        "hydra.sweep.subdir=shared",
        sweep_dir=session,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "ended late" not in output, output
    assert output.count("case 1") == 2, output
    assert "0/2 succeeded, 2 failed" in output, output
    assert _markers(session)["shared"]["reason"] == "crashed (SIGKILL)"


def test_read_verdict_reads_no_result_older_than_the_attempt(tmp_path: Path) -> None:
    import os

    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _read_verdict,
    )

    result = tmp_path / "App_result.json"
    result.write_text('{"passed": true}')
    os.utime(result, (100.0, 100.0))
    assert _read_verdict(tmp_path) == "passed"
    assert _read_verdict(tmp_path, 100.0) == "passed"
    assert _read_verdict(tmp_path, 99.0) == "passed"
    assert _read_verdict(tmp_path, 100.5) is None


def test_read_verdict_reads_the_newest_run_of_a_shared_directory(
    tmp_path: Path,
) -> None:
    """#3671: a job of a class that sorts first, run after another class's
    job in the directory they share, reads its own verdict, not the other's
    -- with *since* (the late-verdict check) too."""
    import os

    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _read_verdict,
    )

    for name in ("ZetaScenario_result.json", "ZetaScenario.trajectory.jsonl"):
        (tmp_path / name).write_text('{"passed": false}')
        os.utime(tmp_path / name, (100.0, 100.0))
    for name in ("AlphaScenario_result.json", "AlphaScenario.trajectory.jsonl"):
        (tmp_path / name).write_text('{"passed": true}')
        os.utime(tmp_path / name, (200.0, 200.0))
    assert _read_verdict(tmp_path) == "passed"
    assert _read_verdict(tmp_path, 150.0) == "passed"


def test_lanelet_sweeper_marks_no_job_that_failed_or_a_retry_passed(
    tmp_path: Path,
) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+fail=true",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    # A failed verdict wrote its record: it is judged, not marked.
    assert _markers(tmp_path / "multirun") == {}

    retried = tmp_path / "retried"
    retried.mkdir()
    proc = _run(
        _SWEEPER_APP,
        retried,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+raise_once=true",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _markers(retried / "multirun") == {}


def test_lanelet_sweeper_removes_a_stale_marker_before_a_job(tmp_path: Path) -> None:
    """A sweep run again in the same directory decides each job afresh."""
    session = tmp_path / "multirun"
    for job in ("0", "1"):
        (session / job).mkdir(parents=True)
        (session / job / "case_errored.json").write_text("{}")
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        sweep_dir=session,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _markers(session) == {}


def test_a_refused_job_is_marked(tmp_path: Path) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+refuse=true",
    )
    assert proc.returncode == 2, proc.stdout + proc.stderr
    markers = _markers(tmp_path / "multirun")
    assert list(markers) == ["0"]
    assert markers["0"]["exit_code"] == 2


def test_basic_sweeper_marks_a_case_that_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(_BASIC_APP, tmp_path, "+verdict=pass,raise")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    markers = _markers(tmp_path / "multirun")
    assert list(markers) == ["1"], output
    assert markers["1"]["reason"] == "raised RuntimeError: CARLA went away"
    assert markers["1"]["exit_code"] == 1
    assert "+verdict=raise" in markers["1"]["overrides"]


def test_basic_sweeper_marks_no_case_that_ran(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    session = tmp_path / "multirun"
    # A marker an earlier run of the case left is removed as it starts.
    (session / "0").mkdir(parents=True)
    (session / "0" / "case_errored.json").write_text("{}")
    proc = _run(_BASIC_APP, tmp_path, "+verdict=pass,fail")
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert _markers(session) == {}


# ---------------------------------------------------------------------------
# A sweep killed mid-job: the unfinished marker and the plan (#1833)
# ---------------------------------------------------------------------------


def _plan(session: Path) -> list[tuple[str, list[str]]]:
    """The jobs of the sweep plan in *session*: each directory as written,
    and its overrides."""
    import json

    data = json.loads((session / "sweep_plan.json").read_text(encoding="utf-8"))
    assert data["schema"] == "autoware_carla_scenario.sweep_plan/1"
    return [(job["dir"], job["overrides"]) for job in data["jobs"]]


def test_lanelet_sweeper_writes_its_plan_before_the_first_job(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.gate.evaluate import (
        batch_read_errors,
        unrecorded_cases,
    )

    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    session = tmp_path / "multirun"
    plan = _plan(session)
    assert [d for d, _ in plan] == ["0", "1"]
    assert "+case=1" in plan[0][1] and "+case=2" in plan[1][1]
    # A complete sweep leaves no marker, and is judged as before.
    assert _markers(session) == {}
    assert unrecorded_cases(session) == []
    assert batch_read_errors(session) == []


def test_a_sweep_refused_before_it_runs_leaves_no_plan(tmp_path: Path) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+sweep.none=true",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert not (tmp_path / "multirun" / "sweep_plan.json").exists()


def test_a_killed_lanelet_sweep_leaves_its_job_marked_and_the_rest_planned(
    tmp_path: Path,
) -> None:
    """The sweep dies in its first job (SIGKILL): that job leaves the marker
    written before its attempt, and the job it never reached is in the plan;
    scenario-gate refuses both."""
    from autoware_carla_scenario.gate.evaluate import main, unrecorded_cases

    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+kill_sweep=true",
    )
    session = tmp_path / "multirun"
    assert proc.returncode == -9, proc.stdout + proc.stderr
    markers = _markers(session)
    assert list(markers) == ["0"]
    assert markers["0"]["unfinished"] is True
    assert markers["0"]["exit_code"] is None
    assert markers["0"]["attempts"] == 1
    assert markers["0"]["reason"].startswith("did not finish")
    assert "+case=1" in markers["0"]["overrides"]
    assert [d for d, _ in _plan(session)] == ["0", "1"]
    assert not (session / "1").exists()

    errored, unstarted = unrecorded_cases(session)
    assert "1 job(s) of the sweep" in errored and "0 (did not finish" in errored
    assert "1 of 2 planned job(s) of the sweep never ran" in unstarted
    assert "(1)" in unstarted
    assert main([str(session)]) == 2


def test_rerunning_a_sweep_into_its_directory_clears_its_markers_and_keeps_its_plan(
    tmp_path: Path,
) -> None:
    """The killed sweep resumed at its first job into the same directory
    finishes every job; resumed at its second, it keeps the first job in the
    plan, which it skips."""
    from autoware_carla_scenario.gate.evaluate import unrecorded_cases

    session = tmp_path / "multirun"
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+kill_sweep=true",
        sweep_dir=session,
    )
    assert proc.returncode == -9, proc.stdout + proc.stderr
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        sweep_dir=session,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _markers(session) == {}
    assert unrecorded_cases(session) == []

    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+fail=true",
        resume_from=2,
        sweep_dir=session,
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    plan = _plan(session)
    assert [d for d, _ in plan] == ["0", "1"]
    # Job 0 as the earlier sweep planned it; job 1 as this one did.
    assert "+fail=true" not in plan[0][1]
    assert "+fail=true" in plan[1][1]
    # A failed verdict is judged: no marker.
    assert _markers(session) == {}
    assert unrecorded_cases(session) == []


def _gate_template(tmp_path: Path) -> None:
    """``gate_pass.json``, the passing gate record ``+gated=true`` writes, its
    stem left as ``STEM``."""
    from autoware_carla_scenario.gate.record import GateCase, GateRecord
    from autoware_carla_scenario.gate.record import write_gate_record

    record = GateRecord(
        scenario="left_turn",
        title="Left turn",
        digest="d" * 64,
        gate={"min_success_rate": 1.0},
        case=GateCase(
            map="Town",
            index=0,
            lanelet_ids=(1, 2, 3),
            case_count=2,
            segment_kinds=("lane", "junction", "lane"),
            segment_ends=(40.0, 60.0, 100.0),
        ),
        passed=True,
        message="ok",
        elapsed_seconds=12.0,
        failure_category=None,
        ego=[(i * 0.1, float(i), 0.0, 10.0) for i in range(101)],
        files={"coverage": "STEM_coverage.json", "result": "STEM_result.json"},
    )
    write_gate_record(tmp_path / "gate_pass.json", record)


def test_a_job_resumed_into_its_directory_replaces_the_earlier_runs_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#1956: a sweep killed in job 1 after the job wrote its (failing) gate
    record, result and coverage file is resumed at that job into the same
    ``hydra.sweep.dir``.  The job replaces the earlier run: the gate judges
    one run a job (2 of 2, not 2 of 3), the coverage merge reads one file a
    job, and the sweeper's verdict reads the same result."""
    import json

    from autoware_carla_scenario.gate.errored import write_case_unfinished
    from autoware_carla_scenario.gate.evaluate import main
    from autoware_carla_scenario.gate.record import read_gate_record
    from autoware_carla_scenario.gate.record import write_gate_record
    from autoware_carla_scenario.gate.sweep_plan import write_sweep_plan
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _read_verdict,
    )
    from autoware_carla_scenario.run_results.case_paths import last_result_path

    _gate_template(tmp_path)
    passing = read_gate_record(tmp_path / "gate_pass.json")
    session = tmp_path / "multirun"
    jobs = [(session / "0", ["+case=1"]), (session / "1", ["+case=2"])]
    write_sweep_plan(session, jobs)
    # Job 1's attempt started (its marker, written before the run) ...
    write_case_unfinished(session / "1", overrides=["+case=2"], attempt=1)
    for (job, overrides), passed in zip(jobs, (True, False)):
        job.mkdir(parents=True, exist_ok=True)
        record = passing
        record.passed = passed
        record.message = "ok" if passed else "collision"
        record.failure_category = None if passed else "collision"
        record.files = {"coverage": "App_coverage.json", "result": "App_result.json"}
        write_gate_record(job / "App_gate.json", record)
        (job / "App_coverage.json").write_text("{}")
        (job / "App_result.json").write_text(json.dumps({"passed": passed}))
    # ... and was killed after writing them (in the world reset, say).
    (session / "1" / "notes.txt").write_text("mine")
    assert main([str(session)]) == 1
    assert "1 of 2 run(s) passed" in capsys.readouterr().out

    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+gated=true",
        resume_from=2,
        sweep_dir=session,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    job = session / "1"
    # The job took the stem again: the earlier run's outputs went first.
    assert sorted(p.name for p in job.glob("App*")) == [
        "App_coverage.json",
        "App_gate.json",
        "App_result.json",
    ]
    assert (job / "notes.txt").read_text() == "mine"
    assert not (job / "case_errored.json").exists()
    # Job 0, which this sweep skipped, keeps its run.
    assert (session / "0" / "App_gate.json").is_file()

    assert main([str(session)]) == 0
    out = capsys.readouterr().out
    assert "2 of 2 run(s) passed" in out, out
    assert len(list(session.glob("*/*_coverage.json"))) == 2  # one per job
    assert last_result_path(job) == job / "App_result.json"
    assert _read_verdict(job) == "passed"


@pytest.mark.parametrize("resume_from", [None, 2])
def test_a_sweep_planned_again_keeps_only_the_jobs_it_skips(
    tmp_path: Path, resume_from: int | None
) -> None:
    """#3146: an earlier sweep of 4 jobs left its plan in the directory.  A
    sweep of 2 into it, run to the end, plans its own jobs and, resumed,
    keeps the entry of the job it skips: never the earlier sweep's jobs 2-3,
    which would refuse the complete sweep as never run."""
    from autoware_carla_scenario.gate.evaluate import unrecorded_cases
    from autoware_carla_scenario.gate.sweep_plan import write_sweep_plan

    session = tmp_path / "multirun"
    write_sweep_plan(session, [(session / str(i), [f"+old={i}"]) for i in range(4)])
    (session / "0").mkdir()
    (session / "0" / "App_result.json").write_text('{"passed": true}')
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        resume_from=resume_from,
        sweep_dir=session,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    plan = _plan(session)
    assert [d for d, _ in plan] == ["0", "1"]
    if resume_from is None:
        assert "+case=1" in plan[0][1]
    else:
        assert plan[0][1] == ["+old=0"]
    assert "+case=2" in plan[1][1]
    assert unrecorded_cases(session) == []


def test_a_rerun_with_fewer_jobs_removes_the_earlier_sweeps_other_jobs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#3427: an earlier sweep of 3 jobs, jobs 1 and 2 failing, is rerun
    into the same ``hydra.sweep.dir`` and now expands to one job, which
    passes.  The earlier sweep's jobs 1 and 2 are no jobs of the rerun: they
    go, so that the gate judges 1 run and the coverage merge reads one file."""
    import json

    from autoware_carla_scenario.gate.evaluate import main
    from autoware_carla_scenario.gate.record import read_gate_record
    from autoware_carla_scenario.gate.record import write_gate_record
    from autoware_carla_scenario.gate.sweep_plan import write_sweep_plan

    _gate_template(tmp_path)
    record = read_gate_record(tmp_path / "gate_pass.json")
    session = tmp_path / "multirun"
    jobs = [(session / str(i), [f"+case={i + 1}"]) for i in range(3)]
    write_sweep_plan(session, jobs)
    for i, (job, overrides) in enumerate(jobs):
        passed = i == 0
        (job / ".hydra").mkdir(parents=True)
        for name in ("config.yaml", "hydra.yaml", "overrides.yaml"):
            (job / ".hydra" / name).write_text("{}")
        (job / "app.log").write_text("Hydra's job log")
        (job / "backend_carla.log").write_text("a backend's log")
        record.passed = passed
        record.message = "ok" if passed else "collision"
        record.failure_category = None if passed else "collision"
        record.files = {"coverage": "App_coverage.json", "result": "App_result.json"}
        write_gate_record(job / "App_gate.json", record)
        (job / "App_coverage.json").write_text("{}")
        (job / "App_result.json").write_text(json.dumps({"passed": passed}))
    # Job 2 was given up on its last attempt.
    (session / "2" / "case_errored.json").write_text("{}")
    # Neither a numbered job directory nor one of a job: left alone.
    (session / "notes").mkdir()
    (session / "notes" / "Mine_result.json").write_text('{"passed": true}')

    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+sweep.one=true",
        "+gated=true",
        sweep_dir=session,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [d for d, _ in _plan(session)] == ["0"]
    assert not (session / "1").exists()
    assert not (session / "2").exists()
    assert (session / "notes" / "Mine_result.json").is_file()

    assert main([str(session)]) == 0
    out = capsys.readouterr().out
    assert "1 of 1 run(s) passed" in out, out
    assert len(list(session.glob("*/*_coverage.json"))) == 1


def test_an_unplanned_job_directory_keeps_files_that_are_no_run(
    tmp_path: Path,
) -> None:
    """#3427: of an earlier sweep's job directory the sweep has no job in,
    only what a run, its job and the services it started wrote goes: a file
    of the user's stays, and with it the directory.  A numbered directory
    that is a symbolic link, the directories of the sweep's own jobs and
    those of the jobs a ``--resume-from`` skips are not touched."""
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _remove_unplanned_jobs,
    )

    session = tmp_path / "multirun"
    for name in ("0", "1", "2", "3", "elsewhere"):
        (session / name).mkdir(parents=True)
        (session / name / "App_result.json").write_text("{}")
    (session / "2" / "notes.txt").write_text("mine")
    (session / "2" / "app.log").write_text("")
    (session / "2" / "case_errored.json").write_text("{}")
    (session / "4").symlink_to(session / "elsewhere")
    _remove_unplanned_jobs(
        [(session, session / "1", "app.log")], [(session, session / "0", "app.log")]
    )
    assert sorted(p.name for p in (session / "2").iterdir()) == ["notes.txt"]
    assert not (session / "3").exists()
    for name in ("0", "1", "elsewhere"):
        assert (session / name / "App_result.json").is_file()
    # A job whose directory cannot be told may be any: nothing is removed.
    (session / "5").mkdir()
    (session / "5" / "App_result.json").write_text("{}")
    _remove_unplanned_jobs([(session, session / "1", "app.log"), None], [])
    assert (session / "5" / "App_result.json").is_file()


@pytest.mark.parametrize(
    "layout",
    [
        # A numeric hydra.sweep.subdir that is no job number (${now:%H%M%S}).
        ["120000", "120001"],
        # Numbered, but not each job's own number.
        ["1", "2"],
        # Not numbered at all (${hydra.job.num}_${x}).
        ["0_a", "1_b"],
    ],
    ids=["time", "shifted", "named"],
)
def test_unplanned_jobs_are_kept_unless_each_job_is_its_number(
    tmp_path: Path, layout: list[str]
) -> None:
    """#3427: the sweeper removes no numbered directory unless every job,
    skipped or run, writes in ``<sweep>/<its job number>``: under another
    layout a numbered directory may be an earlier run of this sweep's own
    (the one a ``--resume-from`` resumes)."""
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _remove_unplanned_jobs,
    )

    session = tmp_path / "multirun"
    for name in ["0", "1", "2", "3", "115959", *layout]:
        (session / name).mkdir(parents=True, exist_ok=True)
        (session / name / "App_result.json").write_text("{}")
    _remove_unplanned_jobs(
        [(session, session / layout[1], "app.log")],
        [(session, session / layout[0], "app.log")],
    )
    for name in ["0", "1", "2", "3", "115959", *layout]:
        assert (session / name / "App_result.json").is_file(), name


def test_jobs_sharing_a_directory_keep_each_others_outputs(tmp_path: Path) -> None:
    """A directory several jobs of the sweep share (one
    ``hydra.sweep.subdir``) is not cleaned: a later job keeps the earlier
    job's run and takes the next stem, and an earlier sweep's run there
    stays, as before #1956."""
    _gate_template(tmp_path)
    session = tmp_path / "multirun"
    (session / "shared").mkdir(parents=True)
    # Sorting before App: the sweeper's verdict reads the last stem.
    (session / "shared" / "Aaa_result.json").write_text('{"passed": false}')
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+gated=true",
        "hydra.sweep.subdir=shared",
        sweep_dir=session,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert sorted(p.name for p in (session / "shared").glob("*_result.json")) == [
        "Aaa_result.json",
        "App-1_result.json",
        "App_result.json",
    ]


def _shared_errored(session: Path) -> list[str]:
    """What the gate says of the jobs given up under *session*, whose jobs
    share ``shared``; asserted to refuse it."""
    from autoware_carla_scenario.gate.evaluate import unrecorded_cases
    from autoware_carla_scenario.gate.unrecorded import _errored_jobs

    lines = _errored_jobs(session)
    assert unrecorded_cases(session), lines
    return lines


@pytest.mark.parametrize("gated", [False, True])
def test_a_job_given_up_in_a_shared_directory_stays_marked(
    tmp_path: Path, gated: bool
) -> None:
    """#4079: in a directory every job maps to (one ``hydra.sweep.subdir``),
    the marker of a job given up survives the later job that passes there,
    and its gate record (``+gated=true``) does not hide the job given up,
    which the gate still counts."""
    if gated:
        _gate_template(tmp_path)
    session = tmp_path / "multirun"
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=0",
        "+raise_case=1",
        *(("+gated=true",) if gated else ()),
        "hydra.sweep.subdir=shared",
        sweep_dir=session,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "1/2 succeeded, 1 failed" in output, output
    markers = _markers(session)
    assert sorted(markers) == ["shared"], output
    marker = markers["shared"]
    assert "+case=1" in marker["overrides"] and "unfinished" not in marker
    if gated:
        assert list((session / "shared").glob("*_gate.json")), output
    lines = _shared_errored(session)
    assert len(lines) == 1 and "shared (exit code 1)" in lines[0], lines


@pytest.mark.parametrize(
    ("extras", "kept", "reason"),
    [
        # Case 2 killed the sweep: its own unfinished marker is kept.
        ((), "+case=2", "did not finish"),
        # Case 1 was given up before: the earlier, which case 2's carries.
        (("+raise_case=1",), "+case=1", "exit code 1"),
    ],
)
def test_resuming_past_a_job_killed_in_a_shared_directory_keeps_its_marker(
    tmp_path: Path, extras: tuple[str, ...], kept: str, reason: str
) -> None:
    """#4079: a ``--resume-from`` rerun that skips the job its sweep was
    killed in (``SIGKILL``) keeps that job's unfinished marker in the
    directory it shares with the job it runs, as the job's own directory
    would -- or the earlier job given up there that the marker carries."""
    session = tmp_path / "multirun"
    common = (
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+sweep.three=true",
        "+server.cooldown_max_retries=0",
        "hydra.sweep.subdir=shared",
    )
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        *common,
        "+kill_sweep_case=2",
        *extras,
        sweep_dir=session,
    )
    assert proc.returncode == -9, proc.stdout + proc.stderr
    marker = _markers(session)["shared"]
    assert marker["unfinished"] is True and "+case=2" in marker["overrides"]
    assert len(_shared_errored(session)) == 1
    proc = _run(_SWEEPER_APP, tmp_path, *common, resume_from=3, sweep_dir=session)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "case 3" in output and "case 2" not in output, output
    marker = _markers(session)["shared"]
    assert kept in marker["overrides"] and "unfinished" not in marker, output
    assert marker["reason"].startswith(reason)
    lines = _shared_errored(session)
    assert len(lines) == 1 and f"shared ({reason}" in lines[0], lines


def test_resuming_past_a_directory_only_skipped_jobs_share_restores_its_marker(
    tmp_path: Path,
) -> None:
    """#4079: in a directory only the jobs a ``--resume-from`` rerun skips
    share (``g${grp}`` with groups a, a, b), a sweep killed in the second
    after the first was given up leaves the second's unfinished marker,
    which its record hides from the gate; the rerun, which runs no job
    there, writes the first one's marker back, and the gate refuses."""
    _gate_template(tmp_path)
    session = tmp_path / "multirun"
    common = (
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+sweep.groups=[a,a,b]",
        "+server.cooldown_max_retries=0",
        "hydra.sweep.subdir=g${grp}",
    )
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        *common,
        "+raise_case=1",
        "+record_then_kill=2",
        sweep_dir=session,
    )
    assert proc.returncode == -9, proc.stdout + proc.stderr
    marker = _markers(session)["ga"]
    assert marker["unfinished"] is True and "+case=2" in marker["overrides"]
    assert "+case=1" in marker["given_up"]["overrides"]
    from autoware_carla_scenario.gate.unrecorded import _errored_jobs

    # Case 2's record hides its unfinished marker from the gate.
    assert _errored_jobs(session) == []
    proc = _run(_SWEEPER_APP, tmp_path, *common, resume_from=3, sweep_dir=session)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    markers = _markers(session)
    assert sorted(markers) == ["ga"], output
    assert "+case=1" in markers["ga"]["overrides"]
    assert "unfinished" not in markers["ga"]
    lines = _shared_errored(session)
    assert len(lines) == 1 and "ga (exit code 1)" in lines[0], lines


@pytest.mark.parametrize("subdir", [None, "shared"])
def test_a_job_given_up_after_its_gate_record_is_judged_by_it(
    tmp_path: Path, subdir: str | None
) -> None:
    """#2416, #4079: a job given up after it wrote its gate record is judged
    by that record, in a shared directory as in one of its own: a later job
    there removes the marker as it would its own, and the gate judges both
    records."""
    from autoware_carla_scenario.gate.evaluate import main, unrecorded_cases

    _gate_template(tmp_path)
    session = tmp_path / "multirun"
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=0",
        "+record_then_raise=1",
        "+gated=true",
        *(() if subdir is None else (f"hydra.sweep.subdir={subdir}",)),
        sweep_dir=session,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 1, output
    assert "1/2 succeeded, 1 failed" in output, output
    assert len(list(session.rglob("*_gate.json"))) == 2, output
    assert unrecorded_cases(session) == [], _markers(session)
    assert main([str(session)]) == 0


@pytest.mark.parametrize(
    ("extras", "sweep", "returncode", "resume_from"),
    [
        # Both cases given up.
        (("+raise_value=true",), (), 1, 2),
        # Case 2 refused: the sweep stops with 2.
        (("+raise_case=1", "+refuse=true"), (), 2, 2),
        # Case 1 given up, 2 passes, 3 given up.
        (("+raise_cases=[1,3]",), ("+sweep.three=true",), 1, 3),
        # The sweep killed (SIGKILL) in case 2.
        (("+raise_case=1", "+kill_sweep=true"), (), -9, 2),
    ],
)
def test_the_first_job_given_up_in_a_shared_directory_keeps_its_marker(
    tmp_path: Path,
    extras: tuple[str, ...],
    sweep: tuple[str, ...],
    returncode: int,
    resume_from: int,
) -> None:
    """#4079: in a shared directory, a later job that fails too -- given up,
    refused, or killed with its sweep -- does not take the place of the
    first job given up there: a ``--resume-from`` rerun from that later job
    keeps the first job's marker once its own job passes, as the first
    job's own directory would."""
    session = tmp_path / "multirun"
    common = (
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=0",
        "hydra.sweep.subdir=shared",
        *sweep,
    )
    proc = _run(_SWEEPER_APP, tmp_path, *common, *extras, sweep_dir=session)
    output = proc.stdout + proc.stderr
    assert proc.returncode == returncode, output
    marker = _markers(session)["shared"]
    if returncode == -9:
        # Killed: the unfinished marker of case 2, carrying case 1's.
        assert marker["unfinished"] is True and "+case=2" in marker["overrides"]
        assert "+case=1" in marker["given_up"]["overrides"]
        assert marker["given_up"]["reason"] == "exit code 1"
    else:
        assert "+case=1" in marker["overrides"] and "unfinished" not in marker
    assert len(_shared_errored(session)) == 1
    proc = _run(
        _SWEEPER_APP, tmp_path, *common, resume_from=resume_from, sweep_dir=session
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    marker = _markers(session)["shared"]
    assert "+case=1" in marker["overrides"] and "unfinished" not in marker, output
    lines = _shared_errored(session)
    assert len(lines) == 1 and "shared (exit code 1)" in lines[0], lines


@pytest.mark.parametrize("gated", [False, True])
def test_resuming_into_a_shared_directory_keeps_a_skipped_jobs_marker(
    tmp_path: Path, gated: bool
) -> None:
    """#4079: a ``--resume-from`` rerun into a directory it shares with the
    job it skips keeps that job's runs, and so the marker it left given up:
    the job the rerun runs there passes, and the gate still counts the
    skipped one."""
    if gated:
        _gate_template(tmp_path)
    session = tmp_path / "multirun"
    common = (
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=0",
        "+raise_case=1",
        *(("+gated=true",) if gated else ()),
        "hydra.sweep.subdir=shared",
    )
    proc = _run(_SWEEPER_APP, tmp_path, *common, sweep_dir=session)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    proc = _run(_SWEEPER_APP, tmp_path, *common, resume_from=2, sweep_dir=session)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert output.count("case 2") == 1 and "case 1" not in output, output
    assert "+case=1" in _markers(session)["shared"]["overrides"], output
    lines = _shared_errored(session)
    assert len(lines) == 1 and "shared (exit code 1)" in lines[0], lines


def test_resuming_from_the_job_given_up_in_a_shared_directory_decides_afresh(
    tmp_path: Path,
) -> None:
    """#4079: the marker in a shared directory is that of the job a
    ``--resume-from`` rerun starts at, not of one it skips: the rerun of
    that job replaces it, and once it passes the directory is clean, as in
    a directory of its own.  Told by the case's overrides, though the run's
    own (``+raise_case``) differ."""
    from autoware_carla_scenario.gate.evaluate import unrecorded_cases
    from autoware_carla_scenario.gate.unrecorded import _errored_jobs

    session = tmp_path / "multirun"
    common = (
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=0",
        "hydra.sweep.subdir=shared",
    )
    proc = _run(_SWEEPER_APP, tmp_path, *common, "+raise_case=2", sweep_dir=session)
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert "+case=2" in _markers(session)["shared"]["overrides"]
    proc = _run(_SWEEPER_APP, tmp_path, *common, resume_from=2, sweep_dir=session)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert _markers(session) == {}, output
    assert _errored_jobs(session) == []
    assert unrecorded_cases(session) == []


def test_an_interrupted_sweep_keeps_the_marker_of_a_job_given_up_in_its_shared_directory(
    tmp_path: Path,
) -> None:
    """#4079: a sweep stopped (``SIGTERM``) while a later job runs in the
    directory where an earlier job was given up leaves that job's marker
    there again, and a ``--resume-from`` rerun whose job passes keeps it."""
    import signal
    import time

    session = tmp_path / "multirun"
    script = tmp_path / "app.py"
    script.write_text(textwrap.dedent(_SWEEPER_APP), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "SWEEP_RESUME_FROM"}
    # To a file, not a pipe: a pipe nobody reads blocks the sweep once full.
    log = tmp_path / "sweep.log"
    log_file = log.open("w", encoding="utf-8")
    sweep = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--multirun",
            "hydra/sweeper=lanelet_constraint",
            "+sweep.constraints={}",
            "+server.cooldown_seconds=0",
            "+server.cooldown_max_retries=0",
            "+raise_case=1",
            "+hang=true",
            "hydra.sweep.subdir=shared",
            f"hydra.sweep.dir={session}",
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
        cwd=tmp_path,
        env=env,
    )
    try:
        deadline = time.monotonic() + 120
        while not (tmp_path / "hanging2").exists():
            assert sweep.poll() is None, log.read_text(encoding="utf-8")
            assert time.monotonic() < deadline, "case 2 never started"
            time.sleep(0.05)
        sweep.send_signal(signal.SIGTERM)
        sweep.wait(timeout=120)
    finally:
        if sweep.poll() is None:
            sweep.kill()
            sweep.wait()
        log_file.close()
    output = log.read_text(encoding="utf-8")
    assert sweep.returncode == 143, output
    marker = _markers(session)["shared"]
    assert "+case=1" in marker["overrides"] and "unfinished" not in marker, output
    assert len(_shared_errored(session)) == 1
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=0",
        "hydra.sweep.subdir=shared",
        resume_from=2,
        sweep_dir=session,
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "+case=1" in _markers(session)["shared"]["overrides"], output
    lines = _shared_errored(session)
    assert len(lines) == 1 and "shared (exit code 1)" in lines[0], lines


def test_resuming_into_a_shared_directory_keeps_the_skipped_jobs_runs(
    tmp_path: Path,
) -> None:
    """A directory every job maps to (one ``hydra.sweep.subdir``) holds the
    run of the job a ``--resume-from`` skips too: it is not cleaned, so that
    run stays (#1956)."""
    _gate_template(tmp_path)
    session = tmp_path / "multirun"
    common = (
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+gated=true",
        "hydra.sweep.subdir=shared",
    )
    proc = _run(_SWEEPER_APP, tmp_path, *common, sweep_dir=session)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    proc = _run(_SWEEPER_APP, tmp_path, *common, resume_from=2, sweep_dir=session)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Removing the outputs" not in proc.stdout + proc.stderr
    # Job 1's run (App) and both of job 2's: nothing removed.
    assert sorted(p.name for p in (session / "shared").glob("*_gate.json")) == [
        "App-1_gate.json",
        "App-2_gate.json",
        "App_gate.json",
    ]


def test_an_earlier_sweeps_service_logs_are_not_removed(tmp_path: Path) -> None:
    """The logs services write into a job directory (a containerised
    backend's, Autoware's) are not a run, though ``run_output_stems`` reads
    them as a CARLA recorder log's stem; a CARLA recorder log, or anything
    of a run, is."""
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _remove_earlier_outputs,
    )

    kept = [
        "backend_carla.log",
        "autoware-000-ego.log",
        "autoware-build.log",
        "autoware-deps.log",
        # Named after the run since #2501, the host's dots kept.
        "autoware-build-node01.cluster_1234.log",
        "autoware-deps-node01.cluster_1234.log",
        "raw_output.log",
        "run.log",
        "app.log",  # Hydra's job log
        "notes.txt",
    ]
    removed = ["Old.log", "Old_result.json", "autoware-x_result.json"]
    for name in kept + removed:
        (tmp_path / name).write_text("")
    (tmp_path / "Old.t4").mkdir()
    _remove_earlier_outputs((tmp_path, "app.log"), "1/1")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(kept)


def test_a_retry_keeps_the_failed_attempts_service_logs(tmp_path: Path) -> None:
    """Before a retry the sweeper removes the failed attempt's run (its
    CARLA recorder log, its result) but not the logs services append to in
    the job's directory: they explain the failed attempt (#2070)."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+service_logs_once=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "2/2 succeeded, 0 failed" in output, output
    for job in ("0", "1"):
        directory = tmp_path / "multirun" / job
        assert sorted(p.name for p in directory.iterdir() if p.name != ".hydra") == [
            "App.log",  # the retry's, under the stem the failed attempt took
            "App_result.json",
            "app.log",  # Hydra's job log
            "autoware-000-ego.log",
            "autoware-build.log",
            "backend_sumo.log",
            "raw_output.log",
        ]
        # Both attempts' lines: the failed attempt's were kept.
        for name in ("backend_sumo.log", "autoware-000-ego.log", "raw_output.log"):
            assert (directory / name).read_text() == "attempt\nattempt\n", name


def test_an_output_a_retry_cannot_remove_is_logged_and_the_retry_runs(
    tmp_path: Path,
) -> None:
    """An ``OSError`` removing the failed attempt's outputs is logged, as
    before a job's first attempt, and the retry runs under the next free
    stem: it neither aborts the sweep nor leaves the job unfinished (#2070)."""
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+service_logs_once=true",
        "+unremovable=true",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert output.count("case 1") == 2, output
    assert output.count("case 2") == 2, output
    assert "2/2 succeeded, 0 failed" in output, output
    assert "Cannot remove the outputs of the failed attempt App" in output, output
    assert _markers(tmp_path / "multirun") == {}
    for job in ("0", "1"):
        directory = tmp_path / "multirun" / job
        # The failed attempt's log stays beside the retry's run.
        assert sorted(p.name for p in directory.glob("App*")) == [
            "App-1.log",
            "App-1_result.json",
            "App.log",
        ]


def test_only_a_directory_one_job_of_the_sweep_maps_to_is_owned(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import (
        _owned_dirs,
    )

    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    running: list[tuple[Path, str | None] | None] = [
        (a, "x.log"),
        (b, "x.log"),
        (b, "x.log"),
    ]
    assert _owned_dirs(running, []) == {a}
    # A job the resume skips shares a's directory.
    assert _owned_dirs(running, [(tmp_path, a, "x.log")]) == set()
    assert _owned_dirs(running, [(tmp_path, c, "x.log")]) == {a, c}
    # A job whose directory cannot be told may share any.
    assert _owned_dirs(running, [None]) == set()
    assert _owned_dirs([(a, None), None], []) == set()


def test_a_sweep_resumed_into_a_new_directory_plans_only_what_it_runs(
    tmp_path: Path,
) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        resume_from=2,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [d for d, _ in _plan(tmp_path / "multirun")] == ["1"]


def test_a_retry_that_passes_clears_the_unfinished_marker(tmp_path: Path) -> None:
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        "hydra/sweeper=lanelet_constraint",
        "+sweep.constraints={}",
        "+server.cooldown_max_retries=1",
        "+raise_once=true",
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _markers(tmp_path / "multirun") == {}


def test_a_killed_basic_sweep_leaves_its_case_marked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hydra's basic sweeper runs its cases in the sweep's process: the case
    killed with it leaves the marker written as it started.  It plans
    nothing: the cases it never reached leave no trace (docs/gate.md)."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    proc = _run(_BASIC_APP, tmp_path, "+verdict=pass,kill,pass")
    session = tmp_path / "multirun"
    assert proc.returncode == -9, proc.stdout + proc.stderr
    markers = _markers(session)
    assert list(markers) == ["1"]
    assert markers["1"]["unfinished"] is True
    assert "+verdict=kill" in markers["1"]["overrides"]
    assert not (session / "2").exists()
    assert not (session / "sweep_plan.json").exists()


# ---------------------------------------------------------------------------
# #4082: a shared job directory in the plan, and in Hydra's basic sweeper
# ---------------------------------------------------------------------------


def _stop_sweep(app: str, tmp_path: Path, hanging: str, *args: str) -> tuple[int, str]:
    """Run *app* with *args*, send it ``SIGTERM`` once *hanging* is in the
    working directory, and return its exit status and output."""
    import signal
    import time

    script = tmp_path / "app.py"
    script.write_text(textwrap.dedent(app), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "SWEEP_RESUME_FROM"}
    # To a file, not a pipe: a pipe nobody reads blocks the sweep once full.
    log = tmp_path / "sweep.log"
    with log.open("w", encoding="utf-8") as log_file:
        sweep = subprocess.Popen(
            [
                sys.executable,
                str(script),
                "--multirun",
                *args,
                f"hydra.sweep.dir={tmp_path / 'multirun'}",
            ],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            cwd=tmp_path,
            env=env,
        )
        try:
            deadline = time.monotonic() + 120
            while not (tmp_path / hanging).exists():
                assert sweep.poll() is None, log.read_text(encoding="utf-8")
                assert time.monotonic() < deadline, f"{hanging} never appeared"
                time.sleep(0.05)
            sweep.send_signal(signal.SIGTERM)
            sweep.wait(timeout=120)
        finally:
            if sweep.poll() is None:
                sweep.kill()
                sweep.wait()
    return sweep.returncode, log.read_text(encoding="utf-8")


def _started(session: Path) -> list[tuple[str, Any]]:
    """Each entry of the plan in *session*: its directory and ``"started"``
    (``"-"`` when it has none)."""
    import json

    data = json.loads((session / "sweep_plan.json").read_text(encoding="utf-8"))
    return [(job["dir"], job.get("started", "-")) for job in data["jobs"]]


_SHARED_THREE = (
    "hydra/sweeper=lanelet_constraint",
    "+sweep.constraints={}",
    "+sweep.three=true",
    "+server.cooldown_seconds=0",
    "+server.cooldown_max_retries=0",
    "+gated=true",
    "hydra.sweep.subdir=shared",
)


@pytest.mark.parametrize("stop", ["sigterm", "sigkill"])
def test_a_sweep_stopped_in_a_shared_directory_reports_the_jobs_it_never_ran(
    tmp_path: Path, stop: str
) -> None:
    """#4082: three jobs share one directory; job 1 passes gated, and the
    sweep is stopped in job 2 (``SIGTERM`` once it wrote its result, or
    ``SIGKILL`` from it).  The plan has an entry per job, and the gate
    reports job 3, which never started, as it would in the default layout;
    a ``--resume-from 3`` rerun then runs it and the plan is complete."""
    from autoware_carla_scenario.gate.unrecorded import _unstarted_jobs

    _gate_template(tmp_path)
    session = tmp_path / "multirun"
    if stop == "sigterm":
        returncode, output = _stop_sweep(
            _SWEEPER_APP, tmp_path, "hanging2", *_SHARED_THREE, "+hang_case=2"
        )
        assert returncode == 143, output
    else:
        proc = _run(_SWEEPER_APP, tmp_path, *_SHARED_THREE, "+record_then_kill=2")
        output = proc.stdout + proc.stderr
        assert proc.returncode == -9, output
    assert _started(session) == [
        ("shared", True),
        ("shared", True),
        ("shared", False),
    ], output
    lines, unreadable = _unstarted_jobs(session)
    assert unreadable == []
    assert len(lines) == 1, lines
    assert "1 of 3 planned job(s) of the sweep never ran" in lines[0], lines
    assert "(shared (planned job 3))" in lines[0], lines

    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        *_SHARED_THREE,
        resume_from=3,
        sweep_dir=session,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _started(session) == [
        ("shared", True),
        ("shared", True),
        ("shared", True),
    ]
    assert _unstarted_jobs(session) == ([], [])


def test_a_complete_sweep_in_a_shared_directory_has_every_job_started(
    tmp_path: Path,
) -> None:
    """#4082: every job of a sweep run to its end in a shared directory says
    it started, and the gate judges the records; jobs with directories of
    their own carry no ``"started"``, as before."""
    from autoware_carla_scenario.gate.evaluate import unrecorded_cases

    _gate_template(tmp_path)
    session = tmp_path / "multirun"
    proc = _run(_SWEEPER_APP, tmp_path, *_SHARED_THREE, sweep_dir=session)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _started(session) == [("shared", True)] * 3
    assert unrecorded_cases(session) == []
    own = tmp_path / "own"
    proc = _run(
        _SWEEPER_APP,
        tmp_path,
        *(a for a in _SHARED_THREE if not a.startswith("hydra.sweep.subdir")),
        sweep_dir=own,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert _started(own) == [("0", "-"), ("1", "-"), ("2", "-")]


@pytest.mark.parametrize(
    ("verdicts", "returncode"),
    [
        # The later case passes: the marker stays, not removed.
        ("raise,pass", 1),
        # The later case is refused: the first case's marker stays.
        ("raise,refuse", 2),
        # The later case raises too: the first case's marker stays.
        ("raise,raise", 1),
    ],
)
def test_basic_sweeper_keeps_the_first_given_up_cases_marker_in_a_shared_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, verdicts: str, returncode: int
) -> None:
    """#4082: Hydra's basic sweeper runs its cases in one process; in a
    directory they share, the marker of the first case given up there is
    kept whatever the later cases do, as the lanelet sweeper keeps it."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    session = tmp_path / "multirun"
    proc = _run(
        _BASIC_APP,
        tmp_path,
        f"+verdict={verdicts}",
        "+n=1,2",
        "hydra.sweep.subdir=shared",
    )
    output = proc.stdout + proc.stderr
    assert proc.returncode == returncode, output
    markers = _markers(session)
    assert sorted(markers) == ["shared"], output
    marker = markers["shared"]
    assert "unfinished" not in marker, marker
    assert "+verdict=raise" in marker["overrides"], marker
    assert "+n=1" in marker["overrides"], marker
    assert marker["exit_code"] == 1, marker
    lines = _shared_errored(session)
    assert len(lines) == 1 and "shared (raised RuntimeError" in lines[0], lines


def test_basic_sweeper_judges_a_case_given_up_after_its_record_by_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4082: a basic sweep's case given up after it wrote its gate record
    is judged by that record: its marker is not kept, and the later case in
    the directory they share removes it as it ends with a verdict."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    session = tmp_path / "multirun"
    proc = _run(
        _BASIC_APP,
        tmp_path,
        "+verdict=record_then_raise,pass",
        "hydra.sweep.subdir=shared",
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert _markers(session) == {}


def test_an_interrupted_basic_sweep_keeps_the_marker_of_a_case_given_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#4082: a basic sweep stopped (``SIGTERM``) while a later case runs in
    the directory where an earlier case was given up leaves that case's
    marker there again, not the unfinished one of the case stopped."""
    monkeypatch.setenv("AUTOWARE_CARLA_SCENARIO_TYPECHECK", "off")
    returncode, output = _stop_sweep(
        _BASIC_APP,
        tmp_path,
        "hanging",
        "+verdict=raise,hang",
        "hydra.sweep.subdir=shared",
    )
    assert returncode == 143, output
    marker = _markers(tmp_path / "multirun")["shared"]
    assert "unfinished" not in marker, marker
    assert "+verdict=raise" in marker["overrides"], marker
    assert len(_shared_errored(tmp_path / "multirun")) == 1
