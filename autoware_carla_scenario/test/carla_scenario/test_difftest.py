"""``scenario-difftest``: two versions of a scenario package run on mini-carla
and compared case by case (docs/difftest.md).

The runs are read as the scenario command writes them (a multirun, a batch, a
single run), cases pair up by what they ran, and a pair is compared on its
verdicts, trajectories, conditions' timing, collisions and metrics.  The
last test runs the package template's two versions on mini-carla.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import orjson
import pytest

from autoware_carla_scenario.difftest import cli, sides
from autoware_carla_scenario.difftest.compare import (
    OUTCOME_KINDS,
    Tolerances,
    compare_runs,
)
from autoware_carla_scenario.difftest.runs import (
    RunCase,
    RunsError,
    load_runs,
    runs_kind,
)
from autoware_carla_scenario.difftest.sides import (
    MINI_CARLA_OVERRIDE,
    SideError,
    export_revision,
    module_command,
    parse_side,
    run_command,
    run_side,
)
from autoware_carla_scenario.hydra_override import OutputDirRefused
from autoware_carla_scenario.difftest.trajectory import (
    TrajectoryError,
    read_trajectory,
)

_REPO = Path(__file__).resolve().parents[3]
_TEMPLATE = _REPO / "examples" / "scenario_package_template"

# --- writing runs -------------------------------------------------------------


def _trajectory(
    path: Path,
    xs: list[float],
    *,
    passed: bool = True,
    held_at: float | None = 0.1,
    extra_actor: bool = False,
    collision_at: float | None = None,
    metric: float | None = None,
    speed: float = 1.0,
    tick_s: float | None = None,
) -> None:
    """A trajectory log of an ego driving along x (one tick per position),
    ticking every *tick_s* (the ``world`` record's ``fixed_delta_seconds``;
    ``None``: left out, the default 0.05 s)."""
    world: dict[str, Any] = {"type": "world", "schema_version": 2, "map": "M"}
    world["episode"] = 1
    if tick_s is not None:
        world["fixed_delta_seconds"] = tick_s
    lines: list[dict[str, Any]] = [
        world,
        {
            "type": "actor",
            "id": 1,
            "type_id": "vehicle.lincoln.mkz",
            "role": "ego",
            "extent": [2, 1, 1],
            "center": [0, 0, 0],
        },
    ]
    if extra_actor:
        lines.append(
            {
                "type": "actor",
                "id": 2,
                "type_id": "vehicle.mini.cooper",
                "role": "npc1",
                "extent": [2, 1, 1],
                "center": [0, 0, 0],
            }
        )
    for step, x in enumerate(xs):
        t = round(step * (0.05 if tick_s is None else tick_s), 3)
        actors = [[1, x, 0.0, 0.0, 0.0, 0.0, 0.0, speed, 0.0, 0.0]]
        if extra_actor:
            actors.append([2, x + 10, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        lines.append({"type": "tick", "frame": 100 + step, "t": t, "actors": actors})
        if step == 0:
            lines.append(
                {
                    "type": "condition",
                    "frame": 100,
                    "t": 0.0,
                    "role": "pass",
                    "index": 0,
                    "label": "arrived",
                    "satisfied": False,
                }
            )
        if held_at is not None and abs(t - held_at) < 1e-9:
            lines.append(
                {
                    "type": "condition",
                    "frame": 100 + step,
                    "t": t,
                    "role": "pass",
                    "index": 0,
                    "label": "arrived",
                    "satisfied": True,
                }
            )
        if collision_at is not None and abs(t - collision_at) < 1e-9:
            lines.append(
                {
                    "type": "collision",
                    "frame": 100 + step,
                    "t": t,
                    "actors": ["ego", "npc1"],
                    "ids": [1, 2],
                    "impulse": 10.0,
                    "ego": True,
                    "phase": "start",
                    "duration": None,
                }
            )
    if metric is not None:
        lines.append(
            {"type": "metric", "frame": 100, "t": 0.0, "values": {"ttc_s": metric}}
        )
    lines.append({"type": "result", "passed": passed, "message": "", "conditions": []})
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def _result(passed: bool, elapsed: float = 1.0) -> dict[str, Any]:
    return {
        "passed": passed,
        "message": "arrived" if passed else "timed out",
        "elapsed_seconds": elapsed,
        "condition_statuses": [
            {"label": "pass[0](arrived)", "satisfied": passed, "role": "pass"},
            {"label": "fail[0](timeout)", "satisfied": not passed, "role": "fail"},
        ],
    }


def _job(
    root: Path,
    index: int,
    seed: int,
    xs: list[float],
    passed: bool = True,
    **trajectory: Any,
) -> None:
    job = root / str(index)
    (job / ".hydra").mkdir(parents=True)
    (job / ".hydra" / "overrides.yaml").write_text(
        f"- scenario=demo/one\n- map=M\n- seed={seed}\n"
    )
    (job / "Demo_result.json").write_text(json.dumps(_result(passed)))
    _trajectory(job / "Demo.trajectory.jsonl", xs, passed=passed, **trajectory)


def _multirun(root: Path, cases: dict[int, list[float]], **trajectory: Any) -> Path:
    root.mkdir(parents=True)
    for index, (seed, xs) in enumerate(cases.items()):
        _job(root, index, seed, xs, **trajectory)
    return root


_XS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]


# --- reading runs -------------------------------------------------------------


def test_a_multirun_is_read_case_by_case(tmp_path: Path) -> None:
    runs = _multirun(tmp_path / "runs", {1: _XS, 2: _XS})
    assert runs_kind(runs) == "multirun"
    cases = load_runs(runs)
    # What every job shares (scenario, map) is not what tells them apart.
    assert [c.key for c in cases] == ["demo/one|seed=1", "demo/one|seed=2"]
    assert cases[0].outcome == "pass"
    assert cases[0].conditions == {"pass[0](arrived)": True, "fail[0](timeout)": False}
    assert cases[0].trajectory is not None


def test_a_multirun_job_given_up_is_an_error(tmp_path: Path) -> None:
    """The marker gate.errored writes reads as ``error`` with its reason,
    not as ``none`` (#3200); one saying the job did not finish, older than
    the job's result, gives way to it (#3807)."""
    import os

    from autoware_carla_scenario.gate.errored import (
        CASE_ERRORED,
        write_case_errored,
        write_case_unfinished,
    )

    runs = _multirun(tmp_path / "runs", {1: _XS, 2: _XS, 3: _XS, 4: _XS})
    (runs / "1" / "Demo_result.json").unlink()
    # An earlier run's result, older than the marker: not this case's.
    write_case_errored(
        runs / "3", overrides=["seed=4"], exit_code=1, attempts=1, reason="late"
    )
    stale = runs / "3" / "Demo_result.json"
    os.utime(stale, ((runs / "3" / CASE_ERRORED).stat().st_mtime - 10,) * 2)
    write_case_errored(
        runs / "1",
        overrides=["seed=2"],
        exit_code=1,
        attempts=1,
        reason="RuntimeError: boom",
    )
    write_case_unfinished(runs / "2", overrides=["seed=3"], attempt=1)
    result = runs / "2" / "Demo_result.json"
    marker = runs / "2" / CASE_ERRORED
    os.utime(marker, (marker.stat().st_mtime - 10,) * 2)
    os.utime(result, (marker.stat().st_mtime + 5,) * 2)
    cases = load_runs(runs)
    assert [(c.outcome, c.message) for c in cases] == [
        ("pass", "arrived"),
        ("error", "RuntimeError: boom"),
        ("pass", "arrived"),
        ("error", "late"),
    ]
    assert cases[3].conditions == {}
    assert cases[3].trajectory is None


@pytest.mark.parametrize("offset", [-10.0, 0.0, 10.0])
def test_a_multirun_job_given_up_after_its_result_is_an_error(
    tmp_path: Path, offset: float
) -> None:
    """A job given up stays an error whatever its result's time -- older
    than the marker, on its tick (a coarse NFS or SMB clock) or newer (a
    leftover process): as the gate counts it (#3807).  A marker that cannot
    be read counts the same; one saying the job did not finish gives way to
    a result no older than it."""
    from autoware_carla_scenario.gate.errored import (
        CASE_ERRORED,
        UNFINISHED_REASON,
        write_case_errored,
        write_case_unfinished,
    )
    from autoware_carla_scenario.gate.unrecorded import _errored_jobs

    runs = _multirun(tmp_path / "runs", {1: _XS, 2: _XS, 3: _XS})
    # The run wrote its result in an attempt, then raised in its teardown.
    write_case_unfinished(runs / "0", overrides=["seed=1"], attempt=1)
    write_case_errored(
        runs / "0", overrides=["seed=1"], exit_code=1, attempts=1, reason="teardown"
    )
    (runs / "1" / CASE_ERRORED).write_text("{not json")
    write_case_unfinished(runs / "2", overrides=["seed=3"], attempt=1)
    for job in ("0", "1", "2"):
        when = (runs / job / CASE_ERRORED).stat().st_mtime + offset
        os.utime(runs / job / "Demo_result.json", (when, when))
    cases = load_runs(runs)
    assert [(c.outcome, c.message) for c in cases] == [
        ("error", "teardown"),
        ("error", ""),
        ("pass", "arrived") if offset >= 0 else ("error", UNFINISHED_REASON),
    ]
    # The gate counts the same jobs.
    (line,) = _errored_jobs(tmp_path)
    named = {"0 (teardown)", "1"}
    if offset < 0:
        named.add(f"2 ({UNFINISHED_REASON})")
    assert f"{len(named)} job(s)" in line
    assert all(name in line for name in named)


def test_a_multirun_job_whose_marker_is_no_regular_file_is_an_error(
    tmp_path: Path, promptly: Any
) -> None:
    """A FIFO at a job's marker name is never opened (#3591), nor a marker
    through a symbolic link: each is a marker that cannot be read, and its
    job an error without a reason, even beside a newer result than the
    link's own target; a job with a regular marker reads as before."""
    from autoware_carla_scenario.gate.errored import CASE_ERRORED, write_case_errored

    runs = _multirun(tmp_path / "runs", {1: _XS, 2: _XS, 3: _XS})
    os.mkfifo(runs / "0" / CASE_ERRORED)
    target = write_case_errored(
        tmp_path / "other", overrides=[], exit_code=1, attempts=1, reason="far"
    )
    os.utime(target, (1000.0, 1000.0))
    (runs / "1" / CASE_ERRORED).symlink_to(target)
    for job in ("0", "1"):
        os.utime(runs / job / CASE_ERRORED, (1000.0, 1000.0), follow_symlinks=False)
    write_case_errored(
        runs / "2", overrides=[], exit_code=1, attempts=1, reason="RuntimeError"
    )
    for job in ("0", "1", "2"):
        (runs / job / "Demo_result.json").unlink()
    cases = promptly(load_runs, runs)
    assert [(c.outcome, c.message) for c in cases] == [
        ("error", ""),
        ("error", ""),
        ("error", "RuntimeError"),
    ]


def test_a_batch_is_read_from_its_summary(tmp_path: Path) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    entries = []
    for stem, lanelet, passed in (("Demo", 20, True), ("Demo-1", 22, False)):
        entries.append(
            {
                "scenario": "demo/one#1" if lanelet == 20 else "demo/one#2",
                "overrides": [f"ego.spawn_lanelet_id={lanelet}"],
                "stem": stem,
                **_result(passed),
            }
        )
        (batch / f"{stem}_result.json").write_text(json.dumps(_result(passed)))
        _trajectory(batch / f"{stem}.trajectory.jsonl", _XS, passed=passed)
    (batch / "batch_results.json").write_text(json.dumps(entries))
    assert runs_kind(batch) == "batch"
    cases = load_runs(batch)
    assert [c.key for c in cases] == [
        "demo/one|ego.spawn_lanelet_id=20",
        "demo/one|ego.spawn_lanelet_id=22",
    ]
    assert [c.outcome for c in cases] == ["pass", "fail"]
    assert all(c.trajectory is not None for c in cases)


def test_cases_with_one_key_are_numbered(tmp_path: Path) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    entries = [{"scenario": "demo/one", "overrides": [], **_result(True)}] * 2
    (batch / "batch_results.json").write_text(json.dumps(entries))
    assert [c.key for c in load_runs(batch)] == ["demo/one#1", "demo/one#2"]


def test_a_single_run_is_the_newest_run_of_its_directory(tmp_path: Path) -> None:
    """#3671: a run of a class sorting first, after another class's run in
    the same directory, is the run read."""
    for stem, passed, at in (("Zeta", False, 100.0), ("Alpha", True, 200.0)):
        for name in (f"{stem}_result.json", f"{stem}.trajectory.jsonl"):
            (tmp_path / name).write_text(json.dumps({"passed": passed}))
            os.utime(tmp_path / name, (at, at))
    [case] = load_runs(tmp_path)
    assert case.label == "Alpha" and case.outcome == "pass"


def test_a_directory_without_runs_is_refused(tmp_path: Path) -> None:
    with pytest.raises(RunsError, match="holds no runs"):
        load_runs(tmp_path)


def test_a_cut_off_last_line_is_left_out(tmp_path: Path) -> None:
    log = tmp_path / "x.trajectory.jsonl"
    _trajectory(log, _XS)
    log.write_text(log.read_text() + '{"type": "tick", "t": 0.3, "act')
    trajectory = read_trajectory(log)
    assert sorted(trajectory.actors["ego"]) == [0, 1, 2, 3, 4, 5]
    assert trajectory.first_satisfied("pass[0](arrived)") == 0.1


def _pedestrian(role: str) -> bytes:
    """An actor record as the recorder writes it: non-ASCII text raw."""
    record = {"type": "actor", "id": 2, "role": role, "type_id": "walker.x"}
    return orjson.dumps(record, option=orjson.OPT_APPEND_NEWLINE)


def test_a_last_line_cut_inside_a_character_is_left_out(tmp_path: Path) -> None:
    log = tmp_path / "x.trajectory.jsonl"
    _trajectory(log, _XS)
    record = _pedestrian("\u6b69\u884c\u8005")
    cut = record.index("\u6b69".encode()) + 1
    log.write_bytes(log.read_bytes() + record[:cut])
    trajectory = read_trajectory(log)
    assert list(trajectory.actors) == ["ego"]
    assert sorted(trajectory.actors["ego"]) == [0, 1, 2, 3, 4, 5]
    assert trajectory.first_satisfied("pass[0](arrived)") == 0.1


def test_a_line_that_is_not_utf8_with_a_line_after_it_is_refused(
    tmp_path: Path,
) -> None:
    log = tmp_path / "x.trajectory.jsonl"
    _trajectory(log, _XS)
    lines = log.read_bytes().split(b"\n")
    lines[1] = lines[1].replace(b'"ego"', b'"\xffego"')
    log.write_bytes(b"\n".join(lines))
    with pytest.raises(TrajectoryError, match=r"x\.trajectory\.jsonl:2: not JSON"):
        read_trajectory(log)


def test_line_separators_inside_a_string_do_not_split_a_line(
    tmp_path: Path,
) -> None:
    log = tmp_path / "x.trajectory.jsonl"
    _trajectory(log, _XS)
    lines = log.read_bytes().split(b"\n")
    # Not the last record: a split there would be dropped as a cut line.
    role = "ped\u2028\u2029\x85estrian"
    lines.insert(2, _pedestrian(role).rstrip(b"\n"))
    log.write_bytes(b"\n".join(lines))
    trajectory = read_trajectory(log)
    assert list(trajectory.actors) == ["ego", role]
    assert trajectory.types[role] == "walker.x"
    assert sorted(trajectory.actors["ego"]) == [0, 1, 2, 3, 4, 5]


# --- comparing ----------------------------------------------------------------


def test_the_same_runs_are_alike(tmp_path: Path) -> None:
    base = load_runs(_multirun(tmp_path / "a", {1: _XS, 2: _XS}))
    candidate = load_runs(_multirun(tmp_path / "b", {1: _XS, 2: _XS}))
    report = compare_runs(base, candidate)
    assert report.counts() == {
        "cases": 2,
        "same": 2,
        "changed": 0,
        "only_base": 0,
        "only_candidate": 0,
    }
    assert report.failing() == []


def test_a_moved_actor_is_reported_from_where_it_parts(tmp_path: Path) -> None:
    moved = [*_XS[:3], 0.3, 0.5, 0.7]
    base = load_runs(_multirun(tmp_path / "a", {1: _XS}))
    candidate = load_runs(_multirun(tmp_path / "b", {1: moved}))
    (case,) = compare_runs(base, candidate).cases
    (difference,) = case.differences
    assert difference.kind == "trajectory"
    assert difference.subject == "ego"
    assert "from t=0.15s" in difference.detail
    assert "up to 0.450 m" in difference.detail
    # Within the tolerance it is the same run.
    loose = compare_runs(base, candidate, Tolerances(position_m=0.5))
    assert loose.cases[0].same


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # #3357: 100.124 - 100.123 is 0.000999999999990564, which a 1 mm
        # tolerance let through, as about a third of 1 mm steps.
        ({"xs": [100.123]}, {"xs": [100.124]}),
        ({"xs": [0.0], "speed": 100.123}, {"xs": [0.0], "speed": 100.124}),
        ({"xs": [1.234]}, {"xs": [1.235]}),
    ],
)
def test_the_default_tolerances_report_a_one_unit_change(
    tmp_path: Path, before: dict[str, Any], after: dict[str, Any]
) -> None:
    """The log rounds to 3 decimals: the defaults report its smallest change."""
    rest_before = {k: v for k, v in before.items() if k != "xs"}
    rest_after = {k: v for k, v in after.items() if k != "xs"}
    base = load_runs(_multirun(tmp_path / "a", {1: before["xs"]}, **rest_before))
    candidate = load_runs(_multirun(tmp_path / "b", {1: after["xs"]}, **rest_after))
    (case,) = compare_runs(base, candidate).cases
    assert [d.kind for d in case.differences] == ["trajectory"]
    # An explicit tolerance keeps its meaning: a change of it is not reported.
    loose = Tolerances(position_m=1.001e-3, speed_mps=1.001e-3)
    assert compare_runs(base, candidate, loose).cases[0].same


def test_a_changed_verdict_is_an_outcome_difference(tmp_path: Path) -> None:
    base = load_runs(_multirun(tmp_path / "a", {1: _XS}))
    root = tmp_path / "b"
    root.mkdir()
    _job(root, 0, 1, _XS, passed=False, held_at=None)
    report = compare_runs(base, load_runs(root))
    (case,) = report.cases
    assert {"outcome", "condition", "timing"} <= case.kinds()
    assert report.failing(OUTCOME_KINDS) == [case]
    outcome = next(d for d in case.differences if d.kind == "outcome")
    assert (outcome.base, outcome.candidate) == ("pass", "fail")
    timing = next(d for d in case.differences if "first held" in d.subject)
    assert (timing.base, timing.candidate) == (0.1, None)


def test_timing_actors_collisions_and_metrics_are_compared(tmp_path: Path) -> None:
    base = load_runs(_multirun(tmp_path / "a", {1: _XS}, held_at=0.1, metric=2.0))
    candidate = load_runs(
        _multirun(
            tmp_path / "b",
            {1: _XS},
            held_at=0.2,
            extra_actor=True,
            collision_at=0.15,
            metric=2.5,
        )
    )
    (case,) = compare_runs(base, candidate).cases
    kinds = [d.kind for d in case.differences]
    assert kinds == ["timing", "actor", "collision", "metric"]
    assert "0.10s -> 0.20s" in case.differences[0].detail
    assert case.differences[1].detail == "npc1: only in candidate"
    # Trajectory-only differences do not fail --fail-on outcome.
    report = compare_runs(base, candidate)
    assert report.failing(OUTCOME_KINDS) == []
    assert report.failing() == [case]


# --- the log's tick (#4136) ---------------------------------------------------

#: 21 ticks of an ego at 1 m/s, 100 Hz.
_XS_100HZ = [round(step * 0.01, 3) for step in range(21)]


def _job_log(root: Path) -> Path:
    return root / "0" / "Demo.trajectory.jsonl"


def test_ticks_of_a_custom_tick_are_compared_tick_by_tick(tmp_path: Path) -> None:
    """A 100 Hz log was keyed on the 20 Hz clock: five ticks of 21 were kept,
    and a 2-tick shift and a 0.5 m jump went unreported (#4136)."""
    jumped = [x + 0.5 if step >= 4 else x for step, x in enumerate(_XS_100HZ)]
    base = load_runs(
        _multirun(tmp_path / "a", {1: _XS_100HZ}, held_at=0.1, tick_s=0.01)
    )
    candidate = load_runs(
        _multirun(tmp_path / "b", {1: jumped}, held_at=0.12, tick_s=0.01)
    )
    trajectory = read_trajectory(_job_log(tmp_path / "a"))
    assert trajectory.tick_s == 0.01
    assert len(trajectory.actors["ego"]) == 21
    report = compare_runs(base, candidate)
    (case,) = report.cases
    assert case.ticks == (0.01, 0.01)
    assert [(d.kind, d.detail) for d in case.differences] == [
        (
            "timing",
            "pass[0](arrived) first held at 0.10s -> 0.12s",
        ),
        ("trajectory", "ego: apart from t=0.04s, up to 0.500 m and 0.000 m/s"),
    ]
    # Half a 100 Hz tick: a shift of one tick is reported too.
    assert report.time_s == 0.005
    one_tick = load_runs(
        _multirun(tmp_path / "c", {1: _XS_100HZ}, held_at=0.11, tick_s=0.01)
    )
    assert compare_runs(base, one_tick).cases[0].kinds() == {"timing"}
    # A tolerance given keeps its meaning.
    loose = compare_runs(base, candidate, Tolerances(time_s=0.05))
    assert loose.cases[0].kinds() == {"trajectory"}
    assert loose.time_s == 0.05


def test_the_cli_reports_a_custom_tick_in_its_seconds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    jumped = [x + 0.5 if step >= 4 else x for step, x in enumerate(_XS_100HZ)]
    base = _multirun(tmp_path / "a", {1: _XS_100HZ}, held_at=0.1, tick_s=0.01)
    moved = _multirun(tmp_path / "b", {1: jumped}, held_at=0.12, tick_s=0.01)
    report = tmp_path / "report.json"
    assert cli.main([str(base), str(moved), "--json", str(report)]) == 1
    out = capsys.readouterr().out
    assert "timing: pass[0](arrived) first held at 0.10s -> 0.12s" in out
    assert "trajectory: ego: apart from t=0.04s" in out
    assert json.loads(report.read_text())["tolerances"]["time_s"] == 0.005
    # --time-tolerance-s given: the shift is within it, the jump is not.
    code = cli.main([str(base), str(moved), "--time-tolerance-s", "0.05"])
    assert code == 1
    out = capsys.readouterr().out
    assert "timing:" not in out
    assert "trajectory: ego: apart from t=0.04s" in out


#: What the command printed for two 20 Hz logs before a log had a tick of its
#: own (master f7caf12a0): a 20 Hz log's report is unchanged by it (#4136).
_REPORT_20HZ = """\
2 case(s): 1 alike, 1 differ (0 only in base, 0 only in candidate); passed: base 2/2, candidate 2/2
! demo/one [pass -> pass]  (demo/one|seed=1)
    timing: pass[0](arrived) first held at 0.10s -> 0.15s
    actor: npc1: only in candidate
    trajectory: ego: apart from t=0.15s, up to 0.450 m and 0.000 m/s
    collision: ego<->npc1: collisions at [] -> [0.20s]
"""


@pytest.mark.parametrize("tick_s", [None, 0.05])
def test_a_20hz_log_is_reported_as_before(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], tick_s: float | None
) -> None:
    """A log without ``fixed_delta_seconds``, or with the default's, reads as
    every 20 Hz log did: the same text, JSON and exit codes."""
    moved = [*_XS[:3], 0.3, 0.5, 0.7]
    base = _multirun(tmp_path / "a", {1: _XS, 2: _XS}, tick_s=tick_s)
    candidate = tmp_path / "b"
    candidate.mkdir()
    _job(
        candidate,
        0,
        1,
        moved,
        held_at=0.15,
        extra_actor=True,
        collision_at=0.2,
        tick_s=tick_s,
    )
    _job(candidate, 1, 2, _XS, tick_s=tick_s)
    report = tmp_path / "report.json"
    assert cli.main([str(base), str(candidate), "--json", str(report)]) == 1
    assert capsys.readouterr().out == _REPORT_20HZ
    document = json.loads(report.read_text())
    assert document["tolerances"] == {
        "position_m": 0.0005,
        "speed_mps": 0.0005,
        "time_s": 0.025,
        "metric": 1e-06,
    }
    assert document["exit_code"] == 1
    assert cli.main([str(base), str(candidate), "--fail-on", "outcome"]) == 0
    assert cli.main([str(base), str(base)]) == 0


def test_logs_on_different_ticks_are_not_compared_tick_by_tick(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 20 Hz log against a 100 Hz one pairs no tick with its own: a ``log``
    difference (exit 1, as a log that cannot be read is), and nothing else of
    the logs is compared."""
    base = _multirun(tmp_path / "a", {1: _XS})
    candidate = _multirun(tmp_path / "b", {1: _XS_100HZ}, tick_s=0.01)
    report = compare_runs(load_runs(base), load_runs(candidate))
    (case,) = report.cases
    assert case.ticks == (0.05, 0.01)
    (difference,) = case.differences
    assert (difference.kind, difference.subject) == ("log", "tick")
    assert (difference.base, difference.candidate) == (0.05, 0.01)
    assert difference.detail == (
        "ticks of 0.05s (20 Hz) -> 0.01s (100 Hz): the logs' trajectories, "
        "timing, collisions and metrics are not compared"
    )
    # Each case has its own half tick: no one tolerance to report.
    assert report.time_s is None
    json_report = tmp_path / "report.json"
    assert cli.main([str(base), str(candidate), "--json", str(json_report)]) == 1
    assert "log: ticks of 0.05s (20 Hz) -> 0.01s (100 Hz)" in capsys.readouterr().out
    assert json.loads(json_report.read_text())["tolerances"]["time_s"] is None
    # Not a verdict's difference: --fail-on outcome reports it and passes.
    assert cli.main([str(base), str(candidate), "--fail-on", "outcome"]) == 0


@pytest.mark.parametrize("tick_s", [0, -0.05, "0.05", None])
def test_a_tick_that_is_not_a_number_above_0_is_a_log_difference(
    tmp_path: Path, tick_s: Any
) -> None:
    base = load_runs(_multirun(tmp_path / "a", {1: _XS}))
    runs = _multirun(tmp_path / "b", {1: _XS})
    log = _job_log(runs)
    lines = log.read_text().splitlines()
    world = json.loads(lines[0])
    world["fixed_delta_seconds"] = tick_s
    log.write_text("\n".join([json.dumps(world), *lines[1:]]) + "\n")
    (case,) = compare_runs(base, load_runs(runs)).cases
    (difference,) = case.differences
    assert difference.kind == "log"
    assert "fixed_delta_seconds is not a number > 0" in difference.detail


def test_a_yes_no_metric_is_compared(tmp_path: Path) -> None:
    """The log writes collision_any and offroad as true/false (#3199)."""
    sides: list[list[RunCase]] = []
    for name, collided in (("a", False), ("b", True)):
        runs = _multirun(tmp_path / name, {1: _XS})
        log = runs / "0" / "Demo.trajectory.jsonl"
        metric = {
            "type": "metric",
            "frame": 100,
            "t": 0.0,
            "values": {"collision_any": collided, "offroad": False},
        }
        log.write_text(log.read_text() + json.dumps(metric) + "\n")
        sides.append(load_runs(runs))
    (case,) = compare_runs(sides[0], sides[1]).cases
    (metric_difference,) = case.differences
    assert metric_difference.kind == "metric"
    assert metric_difference.subject == "collision_any"
    assert (metric_difference.base, metric_difference.candidate) == (0.0, 1.0)


def test_a_case_run_by_one_side_only(tmp_path: Path) -> None:
    base = load_runs(_multirun(tmp_path / "a", {1: _XS, 2: _XS}))
    candidate = load_runs(_multirun(tmp_path / "b", {1: _XS, 3: _XS}))
    report = compare_runs(base, candidate)
    assert [c.key for c in report.cases] == [
        "demo/one|seed=1",
        "demo/one|seed=2",
        "demo/one|seed=3",
    ]
    counts = report.counts()
    assert (counts["only_base"], counts["only_candidate"]) == (1, 1)
    assert [d.kind for d in report.cases[1].differences] == ["missing"]


def _sweep(root: Path, task: list[str], jobs: list[list[str]]) -> Path:
    """A Hydra multirun as the issue (#3749) writes it by hand: the command
    line in ``multirun.yaml``, each job's overrides and a passing result."""
    root.mkdir(parents=True)
    (root / "multirun.yaml").write_text(
        "hydra:\n  overrides:\n    task:\n"
        + "".join(f"    - {json.dumps(o)}\n" for o in task)
    )
    for index, overrides in enumerate(jobs):
        job = root / str(index)
        (job / ".hydra").mkdir(parents=True)
        (job / ".hydra" / "overrides.yaml").write_text(
            "".join(f"- {json.dumps(o)}\n" for o in overrides)
        )
        (job / "cut_in_result.json").write_text(json.dumps(_result(True)))
    return root


def _grid(speeds: list[int], seeds: list[str]) -> list[list[str]]:
    return [
        ["scenario=cut_in", f"ego.speed={speed}", seed]
        for speed in speeds
        for seed in seeds
    ]


_BASE_TASK = ["scenario=cut_in", "ego.speed=10,20", "seed=0,1"]


def _seed_sweep(root: Path) -> Path:
    return _sweep(root, _BASE_TASK, _grid([10, 20], ["seed=0", "seed=1"]))


@pytest.mark.parametrize("seed", ["seed=0", "+seed=0", "++seed=0"])
def test_a_sweep_narrowed_to_one_value_keeps_its_pairs(
    tmp_path: Path, seed: str
) -> None:
    """#3749: the candidate ran one of the base's seeds.  Its cases pair with
    the base's of that seed, however the override is spelt; only the other
    seed's are missing."""
    task = ["scenario=cut_in", "ego.speed=10,20", seed]
    base = load_runs(_seed_sweep(tmp_path / "a"))
    candidate = load_runs(_sweep(tmp_path / "b", task, _grid([10, 20], [seed])))
    for first, second in ((base, candidate), (candidate, base)):
        report = compare_runs(first, second)
        counts = report.counts()
        assert counts["cases"] == 4
        assert counts["same"] == 2
        assert counts["only_base"] + counts["only_candidate"] == 2
        assert sorted(c.key for c in report.cases if c.same) == [
            "cut_in|ego.speed=10|seed=0",
            "cut_in|ego.speed=20|seed=0",
        ]
        assert sorted(c.key for c in report.cases if not c.same) == [
            "cut_in|ego.speed=10|seed=1",
            "cut_in|ego.speed=20|seed=1",
        ]
    # What the sides read is left as it was: the pairing keys them.
    assert [c.key for c in candidate] == ["cut_in|ego.speed=10", "cut_in|ego.speed=20"]


def test_the_cli_pairs_a_narrowed_sweep(tmp_path: Path) -> None:
    task = ["scenario=cut_in", "ego.speed=10,20", "seed=0"]
    base = _seed_sweep(tmp_path / "a")
    candidate = _sweep(tmp_path / "b", task, _grid([10, 20], ["seed=0"]))
    report = tmp_path / "report.json"
    code = cli.main(
        [str(base), str(candidate), "--fail-on", "outcome", "--json", str(report)]
    )
    assert code == 1  # the seed=1 cases are the base's only
    counts = json.loads(report.read_text())["counts"]
    assert (counts["cases"], counts["same"], counts["only_base"]) == (4, 2, 2)


def test_a_value_the_other_side_did_not_sweep_pairs_with_none(tmp_path: Path) -> None:
    """A candidate's single seed the base never ran is no case of the
    base's: every case of either side is missing from the other."""
    task = ["scenario=cut_in", "ego.speed=10,20", "seed=5"]
    base = load_runs(_seed_sweep(tmp_path / "a"))
    candidate = load_runs(_sweep(tmp_path / "b", task, _grid([10, 20], ["seed=5"])))
    counts = compare_runs(base, candidate).counts()
    assert (counts["cases"], counts["only_base"], counts["only_candidate"]) == (
        6,
        4,
        2,
    )


def test_one_value_shared_by_both_sides_stays_out_of_the_keys(tmp_path: Path) -> None:
    """Neither side sweeps the seed, so it is the command line's on both and
    no part of a key, as before #3749: two sides of different single seeds
    pair, and their cases compare as they ran."""
    sides = []
    for name, seed in (("a", "seed=0"), ("b", "seed=1")):
        task = ["scenario=cut_in", "ego.speed=10,20", seed]
        sides.append(load_runs(_sweep(tmp_path / name, task, _grid([10, 20], [seed]))))
    report = compare_runs(sides[0], sides[1])
    assert [c.key for c in report.cases] == [
        "cut_in|ego.speed=10",
        "cut_in|ego.speed=20",
    ]
    assert all(c.same for c in report.cases)


def test_repeated_narrowed_jobs_are_numbered_and_pair_with_nothing(
    tmp_path: Path,
) -> None:
    """Jobs the narrowed side cannot tell apart are numbered once the
    single value is in their keys, so none of them is lost.  Numbered keys
    (``#1``, ``#2``) pair only with numbered keys, so no case pairs here:
    the expected result is two cases missing on each side, not a merge."""
    task = ["scenario=cut_in", "seed=0"]
    base_task = ["scenario=cut_in", "seed=0,1"]
    base = load_runs(
        _sweep(
            tmp_path / "a",
            base_task,
            [["scenario=cut_in", "seed=0"], ["scenario=cut_in", "seed=1"]],
        )
    )
    candidate = load_runs(
        _sweep(tmp_path / "b", task, [["scenario=cut_in", "seed=0"]] * 2)
    )
    report = compare_runs(base, candidate)
    assert [c.key for c in report.cases] == [
        "cut_in|seed=0",
        "cut_in|seed=1",
        "cut_in|seed=0#1",
        "cut_in|seed=0#2",
    ]
    counts = report.counts()
    assert (counts["only_base"], counts["only_candidate"]) == (2, 2)


def test_a_shared_override_is_put_back_only_for_the_scenario_that_sweeps_it(
    tmp_path: Path,
) -> None:
    """A batch sweeps ``x`` for A only; the candidate multirun shares
    ``x=1`` across A and B.  A's case keeps ``x=1`` and pairs, B's does
    not take it from A's sweep and pairs too."""
    batch = tmp_path / "a"
    batch.mkdir()
    entries = [
        {"scenario": "A", "overrides": ["x=1"], **_result(True)},
        {"scenario": "A", "overrides": ["x=2"], **_result(True)},
        {"scenario": "B", "overrides": [], **_result(True)},
    ]
    (batch / "batch_results.json").write_text(json.dumps(entries))
    task = ["scenario=A,B", "x=1"]
    candidate = _sweep(
        tmp_path / "b", task, [["scenario=A", "x=1"], ["scenario=B", "x=1"]]
    )
    report = compare_runs(load_runs(batch), load_runs(candidate))
    assert [
        (c.key, c.base is not None, c.candidate is not None) for c in report.cases
    ] == [
        ("A|x=1", True, True),
        ("A|x=2", True, False),
        ("B", True, True),
    ]


def test_a_single_job_multirun_pairs_with_the_others_sweep(tmp_path: Path) -> None:
    """Without a ``multirun.yaml`` a one-job multirun shares all its
    overrides; the seed the base sweeps is still its key."""
    base = load_runs(_multirun(tmp_path / "a", {1: _XS, 2: _XS}))
    candidate = load_runs(_multirun(tmp_path / "b", {2: _XS}))
    report = compare_runs(base, candidate)
    assert [(c.key, c.same) for c in report.cases] == [
        ("demo/one|seed=1", False),
        ("demo/one|seed=2", True),
    ]


def _single(root: Path, seed: int, passed: bool = True) -> Path:
    """A single run of ``demo/one`` on map ``M`` with *seed*."""
    root.parent.mkdir(parents=True, exist_ok=True)
    _job(root.parent, 0, seed, _XS, passed=passed)
    (root.parent / "0").rename(root)
    return root


def test_a_single_run_keeps_a_value_the_other_side_did_not_run_apart(
    tmp_path: Path,
) -> None:
    """A single run's seed the multirun beside it sweeps is in its key, as a
    narrowed sweep's is (#4478): a seed the multirun did not run pairs with
    none of its cases, and the multirun keeps its keys."""
    base = load_runs(_single(tmp_path / "single", 7))
    assert [c.key for c in base] == ["demo/one"]
    candidate = load_runs(_multirun(tmp_path / "b", {1: _XS, 2: _XS}))
    report = compare_runs(base, candidate)
    assert [c.key for c in report.cases] == [
        "demo/one|seed=7",
        "demo/one|seed=1",
        "demo/one|seed=2",
    ]


def test_a_single_run_pairs_with_the_others_sweep_case_of_its_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """#4478: a single run of ``seed=1`` against a ``seed=1,2`` multirun in
    which seed=1 now fails pairs with that case, and the regression is
    reported as one, not as cases missing."""
    base = _single(tmp_path / "single", 1)
    candidate = tmp_path / "b"
    candidate.mkdir()
    _job(candidate, 0, 1, _XS, passed=False)
    _job(candidate, 1, 2, _XS)
    code = cli.main([str(base), str(candidate), "--fail-on", "outcome"])
    out = capsys.readouterr().out
    assert code == 1, out
    assert out.splitlines()[0] == (
        "2 case(s): 0 alike, 2 differ (0 only in base, 1 only in candidate); "
        "passed: base 1/1, candidate 1/2"
    )
    assert "outcome: pass -> fail" in out
    assert "condition: pass[0](arrived): satisfied -> not satisfied" in out
    report = compare_runs(load_runs(base), load_runs(candidate))
    assert [
        (c.key, c.base is not None, c.candidate is not None) for c in report.cases
    ] == [
        ("demo/one|seed=1", True, True),
        ("demo/one|seed=2", False, True),
    ]


def test_a_single_run_pairs_with_a_batch_case_of_its_value(tmp_path: Path) -> None:
    base = load_runs(_single(tmp_path / "single", 0))
    candidate = load_runs(_verdict_batch(tmp_path / "b", ["failed", "passed"]))
    report = compare_runs(base, candidate)
    assert [
        (c.key, c.base is not None, c.candidate is not None) for c in report.cases
    ] == [
        ("demo/one|seed=0", True, True),
        ("demo/one|seed=1", False, True),
    ]
    assert report.failing(OUTCOME_KINDS) == report.cases
    assert [d.kind for d in report.cases[0].differences][0] == "outcome"


def test_a_single_run_is_paired_as_before_where_nothing_sweeps_it(
    tmp_path: Path,
) -> None:
    """Against another single run, or a side that sweeps none of its
    overrides, a single run's key is its scenario, as before #4478."""
    single = load_runs(_single(tmp_path / "a" / "single", 1))
    other = load_runs(_single(tmp_path / "b" / "single", 2, passed=False))
    report = compare_runs(single, other)
    assert [
        (c.key, c.base is not None, c.candidate is not None) for c in report.cases
    ] == [("demo/one", True, True)]
    assert cli.text_report(report).splitlines()[0] == (
        "1 case(s): 0 alike, 1 differ (0 only in base, 0 only in candidate); "
        "passed: base 1/1, candidate 0/1"
    )
    # A multirun that sweeps only what the single run does not set.
    unswept = tmp_path / "c"
    unswept.mkdir()
    for index, speed in enumerate((10, 20)):
        job = unswept / str(index)
        (job / ".hydra").mkdir(parents=True)
        (job / ".hydra" / "overrides.yaml").write_text(
            f"- scenario=demo/one\n- ego.speed={speed}\n"
        )
        (job / "Demo_result.json").write_text(json.dumps(_result(True)))
    swept = load_runs(unswept)
    for first, second in ((single, swept), (swept, single)):
        report = compare_runs(first, second)
        assert sorted(c.key for c in report.cases) == [
            "demo/one",
            "demo/one|ego.speed=10",
            "demo/one|ego.speed=20",
        ]
        assert report.counts()["same"] == 0


def _route_batch(root: Path, matches: list[tuple[list[int], float]]) -> Path:
    """A route sweep's batch: a case per match, each with its position
    among the matches and their number, as ``expand_route`` writes them."""
    root.mkdir(parents=True)
    entries = []
    for index, (lanelets, start_s) in enumerate(matches):
        stem = "Demo" if index == 0 else f"Demo-{index}"
        overrides = [
            f"scenario.route.index={index}",
            f"scenario.route.lanelet_ids=[{','.join(map(str, lanelets))}]",
            f"scenario.route.start_s={start_s}",
            f"scenario.route.case_count={len(matches)}",
        ]
        entries.append(
            {
                "scenario": f"demo/route#{index}",
                "overrides": overrides,
                "stem": stem,
                **_result(True),
            }
        )
        (root / f"{stem}_result.json").write_text(json.dumps(_result(True)))
        _trajectory(root / f"{stem}.trajectory.jsonl", _XS)
    (root / "batch_results.json").write_text(json.dumps(entries))
    return root


def test_a_route_case_keeps_its_pair_when_another_match_appears(
    tmp_path: Path,
) -> None:
    """#3492: a route case's position among the matches and their number
    are no part of its key, so a third match on the candidate's map leaves
    the first two paired; what the match is (its lanelets, where it starts)
    still tells the cases apart."""
    two = [([10, 11], 0.0), ([10, 11], 5.0)]
    base = load_runs(_route_batch(tmp_path / "a", two))
    candidate = load_runs(_route_batch(tmp_path / "b", [([7, 8], 0.0), *two]))
    report = compare_runs(base, candidate)
    counts = report.counts()
    assert (counts["only_base"], counts["only_candidate"]) == (0, 1)
    assert [c.key for c in report.cases] == [
        "demo/route|scenario.route.lanelet_ids=[10,11]|scenario.route.start_s=0.0",
        "demo/route|scenario.route.lanelet_ids=[10,11]|scenario.route.start_s=5.0",
        "demo/route|scenario.route.lanelet_ids=[7,8]|scenario.route.start_s=0.0",
    ]
    assert [c.differences for c in report.cases[:2]] == [[], []]


# --- the command, on runs already made ----------------------------------------


def test_the_cli_compares_runs_and_writes_its_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    moved_xs = [x * 2 for x in _XS]
    base = _multirun(tmp_path / "a", {1: _XS, 2: _XS})
    same = _multirun(tmp_path / "b", {1: _XS, 2: _XS})
    moved = _multirun(tmp_path / "c", {1: moved_xs, 2: _XS})
    assert cli.main([str(base), str(same)]) == 0
    assert "2 alike, 0 differ" in capsys.readouterr().out

    report = tmp_path / "out" / "report.json"
    markdown = tmp_path / "out" / "report.md"
    code = cli.main(
        [str(base), str(moved), "--json", str(report), "--markdown", str(markdown)]
    )
    assert code == 1
    assert "trajectory: ego: apart from t=0.05s" in capsys.readouterr().out
    document = json.loads(report.read_text())
    assert document["exit_code"] == 1
    assert document["counts"]["changed"] == 1
    assert document["cases"][0]["differences"][0]["kind"] == "trajectory"
    assert "| demo/one|seed=1 |" not in markdown.read_text()  # escaped
    assert "demo/one\\|seed=1" in markdown.read_text()
    # A trajectory that moved fails only --fail-on any.
    assert cli.main([str(base), str(moved), "--fail-on", "outcome"]) == 0


#: A message naming a file whose name is not UTF-8 (#3482): its result holds
#: the JSON escape ``"\\udce9"``, which ``json.loads`` reads as a lone
#: surrogate.
_SURROGATE_MESSAGE = "cannot open /data/caf\udce9.xodr"


def _surrogate_runs(root: Path, stem: str = "Foo") -> tuple[Path, Path]:
    """Two single runs of *stem*: the base passed, the candidate failed with
    :data:`_SURROGATE_MESSAGE`."""
    sides = (root / "base", root / "cand")
    for directory, passed in zip(sides, (True, False)):
        directory.mkdir(parents=True)
        result = _result(passed)
        if not passed:
            result["message"] = _SURROGATE_MESSAGE
        (directory / f"{stem}_result.json").write_text(json.dumps(result))
        _trajectory(directory / f"{stem}.trajectory.jsonl", _XS, passed=passed)
    return sides


def _strict_stdout(monkeypatch: pytest.MonkeyPatch) -> io.TextIOWrapper:
    """A stdout that cannot encode a lone surrogate
    (``PYTHONIOENCODING=utf-8:strict``)."""
    stdout = io.TextIOWrapper(io.BytesIO(), encoding="utf-8", errors="strict")
    monkeypatch.setattr(sys, "stdout", stdout)
    return stdout


def test_a_lone_surrogate_in_a_result_reads_as_a_replacement(tmp_path: Path) -> None:
    """A single run's and a multirun job's result are read as a batch
    entry is: a lone surrogate reads as U+FFFD (#2767, #3789)."""
    _, candidate = _surrogate_runs(tmp_path / "single")
    [case] = load_runs(candidate)
    assert case.message == "cannot open /data/caf\ufffd.xodr"
    multirun = _multirun(tmp_path / "multirun", {1: _XS})
    result = {**_result(False), "message": _SURROGATE_MESSAGE}
    (multirun / "0" / "Demo_result.json").write_text(json.dumps(result))
    [case] = load_runs(multirun)
    assert case.message == "cannot open /data/caf\ufffd.xodr"


def test_a_lone_surrogate_in_a_message_is_reported_not_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure naming a file that is not UTF-8 is reported on a strict
    stdout and in both reports, and exits 1 as a case that differs, not as a
    UnicodeEncodeError (#3789)."""
    base, candidate = _surrogate_runs(tmp_path)
    stdout = _strict_stdout(monkeypatch)
    report, markdown = tmp_path / "r.json", tmp_path / "r.md"
    command = [str(base), str(candidate), "--json", str(report)]
    assert cli.main([*command, "--markdown", str(markdown)]) == 1
    stdout.flush()
    printed = stdout.buffer.getvalue().decode("utf-8")  # type: ignore[attr-defined]
    assert "pass -> fail (cannot open /data/caf\ufffd.xodr)" in printed
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["exit_code"] == 1
    assert "caf\ufffd.xodr" in document["cases"][0]["differences"][0]["detail"]
    assert "caf\ufffd.xodr" in markdown.read_text(encoding="utf-8")


def test_a_case_named_by_a_file_name_that_is_not_utf8_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A case labelled by a file name that is not UTF-8 is printed and
    written with a backslash escape, as ``scenario-gate`` writes it (#2956),
    rather than failing every report (#3789)."""
    base, candidate = _surrogate_runs(tmp_path, stem=os.fsdecode(b"Caf\xe9"))
    stdout = _strict_stdout(monkeypatch)
    report, markdown = tmp_path / "r.json", tmp_path / "r.md"
    command = [str(base), str(candidate), "--json", str(report)]
    assert cli.main([*command, "--markdown", str(markdown)]) == 1
    stdout.flush()
    printed = stdout.buffer.getvalue().decode("utf-8")  # type: ignore[attr-defined]
    assert "Caf\\udce9 [pass -> fail]" in printed
    assert json.loads(report.read_text(encoding="utf-8"))["exit_code"] == 1
    assert "| Caf\\udce9 |" in markdown.read_text(encoding="utf-8")


def test_one_file_for_the_json_and_the_markdown_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The JSON was written over the Markdown report, silently (#3340).
    base = _multirun(tmp_path / "a", {1: _XS})
    candidate = _multirun(tmp_path / "b", {1: [x + 5 for x in _XS]})
    out = tmp_path / "report.out"
    alias = tmp_path / "alias.out"
    alias.symlink_to(out)
    for other in (out, alias):
        with pytest.raises(SystemExit) as exited:
            cli.main(
                [
                    str(base),
                    str(candidate),
                    "--json",
                    str(out),
                    "--markdown",
                    str(other),
                ]
            )
        assert exited.value.code == 2
        assert "name the same file" in capsys.readouterr().err
        assert not out.exists()


def test_the_cli_refuses_what_it_cannot_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = _multirun(tmp_path / "a", {1: _XS})
    assert cli.main([str(runs), str(tmp_path / "missing")]) == 2
    assert "no such directory" in capsys.readouterr().err
    assert cli.main([str(runs), str(tmp_path)]) == 2
    assert "holds no runs" in capsys.readouterr().err
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    assert cli.main([str(package), str(package), "map=M"]) == 2
    assert "scenario=" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--position-tolerance-m", "nan"),
        ("--position-tolerance-m", "-1"),
        ("--speed-tolerance-mps", "-0.5"),
        ("--time-tolerance-s", "nan"),
        ("--metric-tolerance", "nan"),
        ("--timeout", "0"),
        ("--timeout", "-1"),
        ("--timeout", "nan"),
    ],
)
def test_a_tolerance_or_timeout_no_run_can_be_judged_by_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, value: str
) -> None:
    # #3222: a NaN position tolerance passed a trajectory 2x off with exit 0.
    base = _multirun(tmp_path / "a", {1: _XS})
    moved = _multirun(tmp_path / "b", {1: [x * 2 for x in _XS]})
    with pytest.raises(SystemExit) as exit_:
        cli.main([str(base), str(moved), flag, value])
    assert exit_.value.code == 2
    assert flag in capsys.readouterr().err


def test_an_infinite_tolerance_ignores_that_kind_of_change(tmp_path: Path) -> None:
    base = _multirun(tmp_path / "a", {1: _XS})
    moved = _multirun(tmp_path / "b", {1: [x * 2 for x in _XS]})
    assert cli.main([str(base), str(moved)]) == 1
    args = ["--position-tolerance-m", "inf", "--speed-tolerance-mps", "inf"]
    report = tmp_path / "report.json"
    assert cli.main([str(base), str(moved), *args, "--json", str(report)]) == 0
    # Valid JSON: json.dumps would write the bare word Infinity.
    text = report.read_text()
    assert "Infinity" not in text
    assert json.loads(text)["tolerances"]["position_m"] is None


def test_a_workdir_or_cwd_that_cannot_be_used_is_an_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # #3222: both ended in a traceback, exit 1 ("a case differs").
    runs = _multirun(tmp_path / "a", {1: _XS})
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    a_file = tmp_path / "a_file"
    a_file.write_text("x")
    command = [str(package), str(runs), "scenario=x"]
    assert cli.main([*command, "--workdir", str(a_file)]) == 2
    assert "--workdir" in capsys.readouterr().err
    workdir = tmp_path / "wd"
    missing = tmp_path / "missing"
    assert cli.main([*command, "--workdir", str(workdir), "--cwd", str(missing)]) == 2
    assert f"--cwd {missing}: not a directory" in capsys.readouterr().err
    assert not (workdir / "base").exists()  # refused before the install


def test_tilde_paths_are_the_home_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Bash leaves ~ in --flag=~/x as it is (#3553).
    monkeypatch.setenv("HOME", str(tmp_path))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    base = _multirun(tmp_path / "a", {1: _XS})
    same = _multirun(tmp_path / "b", {1: _XS})
    assert cli.main([str(base), str(same), "--json=~/r.json", "--markdown=~/r.md"]) == 0
    assert json.loads((tmp_path / "r.json").read_text())["exit_code"] == 0
    assert (tmp_path / "r.md").is_file()

    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    command = [str(package), str(base), "scenario=x"]
    # The workdir is created before --cwd is checked, so both are seen here.
    assert cli.main([*command, "--workdir=~/wd", "--cwd=~/missing"]) == 2
    assert f"--cwd {tmp_path / 'missing'}: not a directory" in capsys.readouterr().err
    assert (tmp_path / "wd").is_dir()
    assert not any(elsewhere.iterdir())  # no directory named ~


@pytest.mark.parametrize("inside", ["candidate/runs", "candidate"])
def test_a_side_the_workdir_would_replace_is_refused_not_deleted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], inside: str
) -> None:
    """#3272: a package side replaces ``{workdir}/{side}`` before it runs, so
    an earlier difftest's runs kept there were deleted before they were
    read."""
    workdir = tmp_path / "wd"
    runs = _multirun(workdir / inside, {1: _XS})
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    code = cli.main([str(runs), str(package), "scenario=x", "--workdir", str(workdir)])
    assert code == 2
    err = capsys.readouterr().err
    assert f"base: {runs} is in {(workdir / 'candidate').resolve()}" in err
    assert "choose another --workdir" in err
    assert any(runs.iterdir())  # the runs kept
    assert not (workdir / "candidate" / "site").exists()  # nothing installed


# --- sides --------------------------------------------------------------------


def test_the_run_command_selects_mini_carla(tmp_path: Path) -> None:
    command = run_command(["scenario=demo/one", "seed=1,2"], tmp_path)
    assert command[0] == sys.executable
    assert command[1] == "-c"
    assert "'autoware_carla_scenario.examples.run'" in command[2]
    assert command[3] == "--multirun"
    assert MINI_CARLA_OVERRIDE in command
    assert f"hydra.sweep.dir={tmp_path}" in command


def test_a_side_imports_its_install_not_the_working_directorys(tmp_path: Path) -> None:
    """#3271: ``python -m`` put ``--cwd`` ahead of the side's install, so a
    package run from its own root imported its working tree on both sides."""
    site = tmp_path / "site"
    (site / "probe_pkg").mkdir(parents=True)
    (site / "probe_pkg" / "__init__.py").write_text("WHERE = 'install'\n")
    (site / "probe_run.py").write_text(
        "import sys\nimport probe_pkg\nprint(probe_pkg.WHERE, sys.argv[1:])\n"
    )
    cwd = tmp_path / "tree"
    (cwd / "probe_pkg").mkdir(parents=True)
    (cwd / "probe_pkg" / "__init__.py").write_text("WHERE = 'working tree'\n")
    done = subprocess.run(
        module_command("probe_run", ["--multirun", "a=b"]),
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(site)},
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == "install ['--multirun', 'a=b']"


@pytest.mark.parametrize("name", ["dt (fork)", "runs,v2", "bob's", "a=b", "x y"])
def test_the_runs_directory_reaches_hydra_as_it_is(tmp_path: Path, name: str) -> None:
    # A `--workdir` Hydra's override grammar would misread (#3237).
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from omegaconf import OmegaConf

    runs = tmp_path / name / "main" / "runs"
    command = run_command([], runs)
    dirs = [arg for arg in command if arg.startswith("hydra.")]
    parsed = OverridesParser.create().parse_overrides(dirs)
    cfg = OmegaConf.create()
    for override in parsed:
        OmegaConf.update(cfg, override.key_or_group, override.value(), force_add=True)
    assert OmegaConf.to_container(cfg, resolve=True) == {
        "hydra": {"sweep": {"dir": str(runs)}, "run": {"dir": str(runs)}}
    }


#: Directory names holding a `${`: Hydra re-reads its resolved output
#: directory as hydra.runtime.output_dir, interpolating the `${` again
#: whatever the quoting (#3665).
INTERPOLATION_NAMES = ["${now:%H}", "a\\${b", "$${x}", "${"]


@pytest.mark.parametrize("name", INTERPOLATION_NAMES)
def test_a_runs_directory_holding_an_interpolation_is_refused(
    tmp_path: Path, name: str
) -> None:
    with pytest.raises(OutputDirRefused, match="choose a directory without one"):
        run_command([], tmp_path / name / "runs")


@pytest.mark.parametrize("name", INTERPOLATION_NAMES)
def test_a_side_is_not_run_in_a_workdir_holding_an_interpolation(
    tmp_path: Path, name: str
) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    workdir = tmp_path / name
    with pytest.raises(SideError, match=r"base: the runs directory .* holds '\$\{'"):
        run_side(parse_side("base", str(package)), ["scenario=x"], workdir, tmp_path)
    assert not workdir.exists()  # refused before anything is written


@pytest.mark.parametrize("name", INTERPOLATION_NAMES)
def test_a_workdir_holding_an_interpolation_is_an_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    runs = _multirun(tmp_path / "a", {1: _XS})
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    workdir = tmp_path / "wd" / name
    code = cli.main([str(package), str(runs), "scenario=x", "--workdir", str(workdir)])
    assert code == 2
    err = capsys.readouterr().err
    assert f"--workdir {str(workdir.resolve())!r} holds '${{'" in err
    assert "choose a directory without one" in err
    assert not (tmp_path / "wd").exists()  # refused before it is made


def test_a_temporary_directory_holding_an_interpolation_is_an_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import tempfile

    temp = tmp_path / "t ${x}"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    runs = _multirun(tmp_path / "a", {1: _XS})
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    assert cli.main([str(package), str(runs), "scenario=x"]) == 2
    assert "the temporary directory" in capsys.readouterr().err
    assert not any(temp.iterdir())  # no scenario-difftest-* made


def _git(directory: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
            *args,
        ],
        cwd=directory,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def package_repo(tmp_path: Path) -> Path:
    """The package template, committed in a repository of its own, under
    ``pkg/``."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "repo"
    shutil.copytree(_TEMPLATE, repo / "pkg")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "init")
    return repo / "pkg"


def test_a_side_is_a_directory_or_a_revision(package_repo: Path) -> None:
    side = parse_side("base", f"{package_repo}@HEAD")
    assert (side.path, side.revision, side.is_package) == (package_repo, "HEAD", True)
    assert parse_side("candidate", str(package_repo)).revision is None
    with pytest.raises(SideError, match="no such directory"):
        parse_side("base", f"{package_repo}/missing@HEAD")
    # A revision may hold an ``@`` of its own (#3200).
    for revision in ("HEAD@{0}", "@{0}"):
        side = parse_side("base", f"{package_repo}@{revision}")
        assert (side.path, side.revision) == (package_repo, revision)
    # And a directory too: the longest one wins, as before.
    nested = package_repo / "a@b" / "pkg"
    nested.mkdir(parents=True)
    (package_repo / "a").mkdir()
    side = parse_side("base", f"{package_repo}/a@b/pkg@HEAD")
    assert (side.path, side.revision) == (nested, "HEAD")


def test_a_revision_is_exported_without_touching_the_repository(
    package_repo: Path, tmp_path: Path
) -> None:
    config = (
        package_repo / "src/my_scenario_package/conf/scenario/reach_goal/default.yaml"
    )
    committed = config.read_text()
    config.write_text(committed.replace("5.0", "10.0"))
    exported = export_revision(
        parse_side("base", f"{package_repo}@HEAD"), tmp_path / "x"
    )
    assert exported == tmp_path / "x" / "pkg"
    assert (exported / config.relative_to(package_repo)).read_text() == committed
    # The working tree keeps its change.
    assert "10.0" in config.read_text()
    with pytest.raises(SideError, match="git rev-parse"):
        export_revision(parse_side("base", f"{package_repo}@nope"), tmp_path / "y")


def test_a_revision_is_exported_from_its_own_repository_in_a_git_hook(
    package_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A git hook exports GIT_DIR, GIT_WORK_TREE, ... for its own repository:
    the side is still exported from the repository it is in (#4065)."""
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "pyproject.toml").write_text("[project]\nname='decoy'\n")
    _git(decoy, "init", "-q")
    _git(decoy, "add", ".")
    _git(decoy, "commit", "-qm", "decoy")
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy))
    monkeypatch.setenv("GIT_INDEX_FILE", str(decoy / ".git" / "index"))
    exported = export_revision(
        parse_side("base", f"{package_repo}@HEAD"), tmp_path / "x"
    )
    assert exported == tmp_path / "x" / "pkg"
    assert "my_scenario_package" in (exported / "pyproject.toml").read_text()


def test_a_side_is_installed_and_run_without_a_git_hooks_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The installer saw the hook's GIT_DIR, GIT_WORK_TREE, ...: a version
    taken from git (setuptools-scm, hatch-vcs) came from the hook's
    repository (#4068). Neither it nor the run sees them."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    workdir = tmp_path / "work"
    hook = {
        "GIT_DIR": str(tmp_path / "hook" / ".git"),
        "GIT_WORK_TREE": str(tmp_path / "hook"),
        "GIT_INDEX_FILE": str(tmp_path / "hook" / ".git" / "index"),
    }
    for name, value in hook.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("UV_DIFFTEST_PROBE", "kept")
    envs: list[dict[str, str]] = []

    def run(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[bytes]:
        envs.append(kwargs.get("env") or dict(os.environ))
        (workdir / "base" / "runs").mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(sides.subprocess, "run", run)
    run_side(parse_side("base", str(package)), ["scenario=x"], workdir, tmp_path)
    assert len(envs) == 2  # the install, then the run
    for env in envs:
        assert not set(hook) & set(env)
        assert env["UV_DIFFTEST_PROBE"] == "kept"
        assert env["PATH"] == os.environ["PATH"]


def test_a_side_outside_its_repositorys_work_tree_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A repository whose core.worktree is elsewhere: git's toplevel is not
    the side's ancestor, a ValueError, a traceback and exit 1 (#4068)."""
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    repo = tmp_path / "D"
    work_tree = tmp_path / "W"
    repo.mkdir()
    work_tree.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "core.worktree", str(work_tree))
    with pytest.raises(SideError, match=r"^base: .*D@HEAD: not in its repository's"):
        export_revision(parse_side("base", f"{repo}@HEAD"), tmp_path / "x")
    runs = tmp_path / "runs"
    runs.mkdir()
    code = cli.main(
        [f"{repo}@HEAD", str(runs), "scenario=x", "--workdir", str(tmp_path / "wd")]
    )
    assert code == 2
    assert "not in its repository's work tree" in capsys.readouterr().err


def test_a_revision_exports_without_its_links_out_of_it(
    package_repo: Path, tmp_path: Path
) -> None:
    # A link to an absolute path refused the whole archive: a traceback and
    # exit 1, "a case differs" (#3939). It is skipped, as is one leaving the
    # export; one inside it is kept.
    host = tmp_path / "host"
    host.write_text("host\n")
    (package_repo / "host").symlink_to(host)
    (package_repo / "up").symlink_to(Path("..", "..", "..", "..", "up"))
    (package_repo / "inside").symlink_to("pyproject.toml")
    _git(package_repo.parent, "add", ".")
    _git(package_repo.parent, "commit", "-qm", "links")
    log = tmp_path / "base.log"
    exported = export_revision(
        parse_side("base", f"{package_repo}@HEAD"), tmp_path / "x", log
    )
    assert (exported / "pyproject.toml").is_file()
    assert not os.path.lexists(exported / "host")
    assert not os.path.lexists(exported / "up")
    assert os.readlink(exported / "inside") == "pyproject.toml"
    assert log.read_text().splitlines() == [
        f"skipped a link out of the export: pkg/host -> {host}",
        "skipped a link out of the export: pkg/up -> ../../../../up",
    ]


def _archive(*members: tuple[str, str, bytes]) -> bytes:
    """A tar of *members*: (name, a link's target or "", a file's content);
    a target ``hard:T`` makes a hard link to *T*."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w") as tar:
        for name, link, content in members:
            info = tarfile.TarInfo(name)
            if link.startswith("hard:"):
                info.type = tarfile.LNKTYPE
                info.linkname = link.removeprefix("hard:")
                tar.addfile(info)
            elif link:
                info.type = tarfile.SYMTYPE
                info.linkname = link
                tar.addfile(info)
            else:
                info.size = len(content)
                tar.addfile(info, io.BytesIO(content))
    return out.getvalue()


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_link_out_of_the_export_writes_nothing_out_of_it(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # git archive writes nothing under a link, but were it to, nothing would
    # be written through one out of the export -- on a Python without the
    # ``data`` filter (3.10 before 3.10.12) too (#3939).
    if not data_filter:
        # Not tarfile's own: 3.14 extracts with it by default (#3939).
        monkeypatch.setattr(sides, "_DATA_FILTER", None)
    victim = tmp_path / "victim"
    victim.mkdir()
    destination = tmp_path / "x"
    relative = os.path.relpath(victim, destination / "pkg")
    archive = _archive(
        ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
        ("pkg/a", str(victim), b""),
        ("pkg/a/f", "", b"a"),
        ("pkg/b", relative, b""),
        ("pkg/b/g", "", b"b"),
    )
    git = sides._git

    def fake_git(directory: Path, *args: str) -> bytes:
        return archive if args[0] == "archive" else git(directory, *args)

    monkeypatch.setattr(sides, "_git", fake_git)
    side = parse_side("base", f"{package_repo}@HEAD")
    exported = export_revision(side, destination)
    assert not any(victim.iterdir())
    assert not (exported / "a").is_symlink()
    assert not (exported / "b").is_symlink()
    # A member whose own path leaves the export is refused, as one line.
    archive = _archive(("pkg/../../escape", "", b"e"))
    with pytest.raises(SideError, match=r"^base: .*@HEAD: cannot unpack: "):
        export_revision(side, tmp_path / "y")
    assert not (tmp_path / "escape").exists()


def _export_archive(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
    archive: bytes,
    destination: Path | None = None,
) -> tuple[Path, Path]:
    """*archive* exported as ``package_repo@HEAD``'s to *destination*
    (``tmp_path / "x"``), with or without the ``data`` filter; returns the
    package exported and the log."""
    if not data_filter:
        monkeypatch.setattr(sides, "_DATA_FILTER", None)
    git = sides._git

    def fake_git(directory: Path, *args: str) -> bytes:
        return archive if args[0] == "archive" else git(directory, *args)

    monkeypatch.setattr(sides, "_git", fake_git)
    log = tmp_path / "base.log"
    exported = export_revision(
        parse_side("base", f"{package_repo}@HEAD"),
        tmp_path / "x" if destination is None else destination,
        log,
    )
    return exported, log


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_link_leaving_the_export_once_another_is_written_is_removed(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # ``x`` stays inside while ``d`` is missing, and leaves once ``d -> .``
    # is written: no filter looks back (#3939).
    exported, log = _export_archive(
        package_repo,
        tmp_path,
        monkeypatch,
        data_filter,
        _archive(
            ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
            ("pkg/x", "d/../..", b""),
            ("pkg/d", ".", b""),
        ),
    )
    root = os.path.realpath(tmp_path / "x")
    for name in ("x", "d"):
        if os.path.lexists(exported / name):
            real = os.path.realpath(exported / name)
            assert os.path.commonpath([root, real]) == root, name
    assert os.readlink(exported / "d") == "."
    if not data_filter:
        # A ``data`` filter that normalises a link's target (CPython's 2025
        # tarfile fixes) writes ``x -> ..`` instead, which stays inside.
        assert not os.path.lexists(exported / "x")
        assert log.read_text().splitlines() == [
            "skipped a link out of the export: pkg/x -> d/../..",
        ]


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_link_leaving_once_another_is_removed_is_removed(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # ``a`` leaves once ``z -> .`` is written; ``b`` stays inside through
    # ``a``, and leaves once ``a`` is removed: a single walk kept it (#3939).
    (package_repo / "inside").mkdir()
    (package_repo / "inside" / "f").write_text("f\n")
    (package_repo / "a").symlink_to("z/../../q/r/s/t")
    (package_repo / "b").symlink_to("a/../../../../x/pkg/inside")
    (package_repo / "z").symlink_to(".")
    _git(package_repo.parent, "add", ".")
    _git(package_repo.parent, "commit", "-qm", "links")
    if not data_filter:
        monkeypatch.setattr(sides, "_DATA_FILTER", None)
    log = tmp_path / "base.log"
    try:
        exported = export_revision(
            parse_side("base", f"{package_repo}@HEAD"), tmp_path / "x", log
        )
    except SideError as exc:
        # CPython's ``data`` filter may refuse a link leaving through others.
        assert data_filter, exc
        assert "cannot unpack" in str(exc)
    else:
        root = os.path.realpath(tmp_path / "x")
        for name in ("a", "b", "z"):
            if os.path.lexists(exported / name):
                real = os.path.realpath(exported / name)
                assert os.path.commonpath([root, real]) == root, name
    if not data_filter:
        assert not os.path.lexists(exported / "a")
        assert not os.path.lexists(exported / "b")
        assert sorted(log.read_text().splitlines()) == [
            "skipped a link out of the export: pkg/a -> z/../../q/r/s/t",
            "skipped a link out of the export: pkg/b -> a/../../../../x/pkg/inside",
        ]


def _links_out(root: Path) -> list[str]:
    """The symbolic links under *root* that resolve out of it."""
    real = os.path.realpath(root)
    return [
        str(path)
        for path in root.rglob("*")
        if path.is_symlink()
        and os.path.commonpath([real, os.path.realpath(path)]) != real
    ]


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_links_out_of_a_relative_export_are_removed(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # The walk joined a relative destination to its real path: it found
    # nothing, and removed nothing (#3939).
    monkeypatch.chdir(tmp_path)
    exported, log = _export_archive(
        package_repo,
        tmp_path,
        monkeypatch,
        data_filter,
        _archive(
            ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
            ("pkg/x", "d/../..", b""),
            ("pkg/d", ".", b""),
        ),
        Path("w", "x"),
    )
    assert _links_out(tmp_path / "w" / "x") == []
    if not data_filter:
        assert not os.path.lexists(exported / "x")
        assert log.read_text().splitlines() == [
            "skipped a link out of the export: pkg/x -> d/../..",
        ]


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_links_out_of_an_export_that_failed_are_removed(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # The walk ran only after an extraction that succeeded (#3939).
    archive = _archive(
        ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
        ("pkg/x", "d/../..", b""),
        ("pkg/d", ".", b""),
        ("pkg/x/evil", "", b"evil"),
    )
    try:
        _export_archive(package_repo, tmp_path, monkeypatch, data_filter, archive)
    except SideError as exc:
        assert "cannot unpack" in str(exc)
    else:
        # A ``data`` filter that normalises ``x`` to ``..`` lets ``evil``
        # in, inside.
        assert data_filter
    assert _links_out(tmp_path / "x") == []
    assert not (tmp_path / "evil").exists()
    if not data_filter:
        assert not os.path.lexists(tmp_path / "x" / "pkg" / "x")


@pytest.mark.parametrize("reverse", [False, True], ids=["walk", "extraction"])
@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_long_chain_of_links_is_not_a_traceback(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
    reverse: bool,
) -> None:
    # ``realpath`` recurses on Python 3.10-3.12: a RecursionError was a
    # traceback and exit 1 (#3939). A later Python exports the chain. In
    # order, each link is checked dangling and the walk resolves the chain;
    # reversed, the extraction does.
    links = [(f"pkg/l{i}", f"l{i + 1}", b"") for i in range(1500)]
    if reverse:
        links.reverse()
    archive = _archive(("pkg/pyproject.toml", "", b"[project]\nname='p'\n"), *links)
    try:
        _export_archive(package_repo, tmp_path, monkeypatch, data_filter, archive)
    except SideError as exc:
        assert "cannot unpack" in str(exc)


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_loop_of_links_is_kept(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # It reaches nothing, and the ``data`` filter keeps it: the strict
    # ``realpath`` refused it, exit 2 (#3939).
    archive = _archive(
        ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
        ("pkg/s", "s", b""),
        ("pkg/a", "b", b""),
        ("pkg/b", "a", b""),
    )
    exported, log = _export_archive(
        package_repo, tmp_path, monkeypatch, data_filter, archive
    )
    assert {name: os.readlink(exported / name) for name in ("s", "a", "b")} == {
        "s": "s",
        "a": "b",
        "b": "a",
    }
    assert not log.exists()


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_link_through_a_file_is_kept(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # It reaches nothing, and the ``data`` filter keeps it: the strict
    # ``realpath`` refused it (ENOTDIR), exit 2 (#3939).
    archive = _archive(
        ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
        ("pkg/a", "zz/x", b""),
        ("pkg/zz", "", b"a file"),
    )
    exported, log = _export_archive(
        package_repo, tmp_path, monkeypatch, data_filter, archive
    )
    assert os.readlink(exported / "a") == "zz/x"
    assert (exported / "zz").read_bytes() == b"a file"
    assert not log.exists()


@pytest.mark.skipif(
    not hasattr(os.path, "ALLOW_MISSING"), reason="realpath is not strict"
)
@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_link_that_cannot_be_resolved_is_refused(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # A name too long was taken for no link (CVE-2025-4517, #3939).
    archive = _archive(
        ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
        ("pkg/l", "n" * 300, b""),
    )
    with pytest.raises(SideError, match="cannot unpack: .*too long"):
        _export_archive(package_repo, tmp_path, monkeypatch, data_filter, archive)


def test_the_extractions_error_wins_over_the_walks(
    package_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def walk(destination: Path, skipped: list[str]) -> None:
        raise OSError("the walk failed")

    monkeypatch.setattr(sides, "_remove_links_out", walk)
    archive = _archive(("pkg/../../escape", "", b"e"))
    with pytest.raises(SideError, match="would be written out of") as raised:
        _export_archive(package_repo, tmp_path, monkeypatch, True, archive)
    assert "the walk failed" not in str(raised.value)


@pytest.mark.parametrize("data_filter", [True, False], ids=["filter", "py310"])
def test_a_hard_link_is_skipped(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data_filter: bool,
) -> None:
    # One to a skipped link was extracted again from the archive, unfiltered,
    # by tarfile (#3939). git archive writes none.
    victim = tmp_path / "victim"
    victim.write_text("victim\n")
    exported, log = _export_archive(
        package_repo,
        tmp_path,
        monkeypatch,
        data_filter,
        _archive(
            ("pkg/pyproject.toml", "", b"[project]\nname='p'\n"),
            ("pkg/a", str(victim), b""),
            ("pkg/h", "hard:pkg/a", b""),
            ("pkg/i", "hard:pkg/pyproject.toml", b""),
        ),
    )
    assert not os.path.lexists(exported / "a")
    assert not os.path.lexists(exported / "h")
    assert not os.path.lexists(exported / "i")
    assert victim.read_text() == "victim\n"
    assert log.read_text().splitlines() == [
        f"skipped a link out of the export: pkg/a -> {victim}",
        "skipped a hard link: pkg/h -> pkg/a",
        "skipped a hard link: pkg/i -> pkg/pyproject.toml",
    ]


def test_a_revision_with_an_absolute_link_is_installed(
    package_repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (package_repo / "host").symlink_to(tmp_path)
    _git(package_repo.parent, "add", ".")
    _git(package_repo.parent, "commit", "-qm", "link")
    installed: list[Path] = []

    def install(package: Path, target: Path, log: Path) -> None:
        installed.append(package)
        raise SideError("stop before the run")

    monkeypatch.setattr(sides, "install_package", install)
    workdir = tmp_path / "work"
    runs = tmp_path / "runs"
    runs.mkdir()
    code = cli.main(
        [f"{package_repo}@HEAD", str(runs), "scenario=x", "--workdir", str(workdir)]
    )
    assert code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "scenario-difftest: stop before the run"
    )
    assert installed == [(workdir / "base" / "source" / "pkg").resolve()]
    assert "pkg/host" in (workdir / "base.log").read_text()


def test_a_side_that_cannot_be_prepared_is_an_exit_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # An OSError preparing a side was a traceback and exit 1 (#3939).
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "pyproject.toml").write_text("[project]\nname='p'\n")
    workdir = tmp_path / "work"
    workdir.mkdir()
    (workdir / "base").write_text("not a directory")
    with pytest.raises(SideError, match=r"^base: .*pkg: cannot prepare: "):
        run_side(parse_side("base", str(package)), ["scenario=x"], workdir, tmp_path)
    code = cli.main(
        [str(package), str(package), "scenario=x", "--workdir", str(workdir)]
    )
    assert code == 2
    err = capsys.readouterr().err.splitlines()
    assert err[-1].startswith("scenario-difftest: base: ")
    assert "cannot prepare" in err[-1]


# --- on mini-carla ------------------------------------------------------------


def test_two_versions_of_a_package_on_mini_carla(
    package_repo: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    if shutil.which("uv") is None:
        pytest.skip("uv is not installed")
    from mini_carla import free_port  # noqa: PLC0415

    config = (
        package_repo / "src/my_scenario_package/conf/scenario/reach_goal/default.yaml"
    )
    config.write_text(
        config.read_text().replace("initial_speed_kmh: 5.0", "initial_speed_kmh: 10.0")
    )
    overrides = [
        "scenario=reach_goal/default",
        "map=nishishinjuku",
        f"map.xodr_path={_REPO / 'data' / 'nishishinjuku_carla.xodr'}",
        "ego.vehicle_type=vehicle.lincoln.mkz",
        "seed=1",
        # Not the default 2000, which another test may use meanwhile (#3560).
        f"server.port={free_port()}",
    ]
    workdir = tmp_path / "work"
    code = cli.main(
        [
            f"{package_repo}@HEAD",
            str(package_repo),
            *overrides,
            "--workdir",
            str(workdir),
            "--cwd",
            str(_REPO),
            "--timeout",
            "600",
        ]
    )
    out = capsys.readouterr().out
    assert code == 1, out
    assert "[pass -> pass]" in out
    assert "trajectory: Ego: apart from t=0.05s" in out

    # The committed version again, against its runs: mini-carla is
    # deterministic, so the same package runs alike.
    code = cli.main(
        [
            str(workdir / "base" / "runs"),
            f"{package_repo}@HEAD",
            *overrides,
            "--workdir",
            str(tmp_path / "again"),
            "--cwd",
            str(_REPO),
            "--timeout",
            "600",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0, out
    assert "1 alike, 0 differ" in out


def test_sides_where_nothing_ran_are_warned_of(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    batch = tmp_path / "batch"
    batch.mkdir()
    entries = [
        {"scenario": "demo/one", "overrides": [], "passed": False, "error": True}
    ]
    (batch / "batch_results.json").write_text(json.dumps(entries))
    # Alike -- both raised -- but nothing ran, which the command says.
    assert cli.main([str(batch), str(batch)]) == 0
    err = capsys.readouterr().err
    assert "no case of base reached a verdict" in err
    assert "no case of candidate reached a verdict" in err


# --- invalid runs (#4228) -----------------------------------------------------


def _invalid_result(*, verdict: bool = True, field: bool = True) -> dict[str, Any]:
    """A result an invalid condition ended (#4212): ``passed`` is false, and
    it says it was invalid by its ``verdict``, its ``invalid`` or both."""
    result = _result(False)
    result["condition_statuses"] = [
        {"label": "pass[0](arrived)", "satisfied": False, "role": "pass"},
        {"label": "fail[0](timeout)", "satisfied": False, "role": "fail"},
        {
            "label": "invalid[0](npc_not_spawned)",
            "satisfied": True,
            "role": "invalid",
        },
    ]
    result["message"] = "npc not spawned"
    if verdict:
        result["verdict"] = "invalid"
    if field:
        result["invalid"] = {
            "condition": "invalid[0](npc_not_spawned)",
            "category": "npc_not_spawned",
            "at": 0.0,
            "message": "npc not spawned",
            "detail": {},
            "also_triggered": [],
        }
    return result


def _verdict_result(verdict: str) -> dict[str, Any]:
    if verdict == "invalid":
        return _invalid_result()
    result = _result(verdict == "passed")
    result["verdict"] = verdict
    return result


def _verdict_batch(root: Path, verdicts: list[str]) -> Path:
    """A batch of seeds 0, 1, ... of one scenario, each with its verdict."""
    root.mkdir(parents=True)
    entries = []
    for seed, verdict in enumerate(verdicts):
        stem = f"Demo-{seed}"
        result = _verdict_result(verdict)
        entries.append(
            {"scenario": "demo/one", "overrides": [f"seed={seed}"], "stem": stem}
            | result
        )
        (root / f"{stem}_result.json").write_text(json.dumps(result))
        _trajectory(root / f"{stem}.trajectory.jsonl", _XS)
    (root / "batch_results.json").write_text(json.dumps(entries))
    return root


def test_an_invalid_batch_entry_is_its_own_outcome(tmp_path: Path) -> None:
    runs = _verdict_batch(tmp_path / "b", ["passed", "failed", "invalid"])
    assert [c.outcome for c in load_runs(runs)] == ["pass", "fail", "invalid"]


@pytest.mark.parametrize(
    ("verdict", "field"), [(True, True), (True, False), (False, True)]
)
def test_an_invalid_result_is_its_own_outcome(
    tmp_path: Path, verdict: bool, field: bool
) -> None:
    # Either key says it: ``"verdict": "invalid"`` or an ``invalid``.
    root = tmp_path / "runs"
    _job(root, 0, 1, _XS)
    (root / "0" / "Demo_result.json").write_text(
        json.dumps(_invalid_result(verdict=verdict, field=field))
    )
    (case,) = load_runs(root)
    assert case.outcome == "invalid"


def test_a_result_without_the_invalid_keys_keeps_its_verdict(tmp_path: Path) -> None:
    # A result of a version before invalid conditions, ``"invalid": null``
    # too, is a pass or a failure as before.
    root = tmp_path / "runs"
    _job(root, 0, 1, _XS, passed=False)
    result = _result(False)
    result["invalid"] = None
    (root / "0" / "Demo_result.json").write_text(json.dumps(result))
    (case,) = load_runs(root)
    assert case.outcome == "fail"


def test_a_given_up_job_is_an_error_whatever_its_result(tmp_path: Path) -> None:
    # Error stays first: an invalid result beside a job given up is not it.
    from autoware_carla_scenario.gate.errored import write_case_errored

    root = tmp_path / "runs"
    _job(root, 0, 1, _XS)
    (root / "0" / "Demo_result.json").write_text(json.dumps(_invalid_result()))
    write_case_errored(
        root / "0", overrides=["seed=1"], exit_code=1, attempts=1, reason="boom"
    )
    (case,) = load_runs(root)
    assert case.outcome == "error"


@pytest.mark.parametrize(
    ("before", "after", "differ"),
    [
        ("passed", "invalid", True),
        ("failed", "invalid", True),
        ("invalid", "failed", True),
        ("invalid", "passed", True),
        ("invalid", "invalid", False),
    ],
)
def test_an_invalid_case_is_compared_as_its_own_outcome(
    tmp_path: Path, before: str, after: str, differ: bool
) -> None:
    base = load_runs(_verdict_batch(tmp_path / "a", [before]))
    candidate = load_runs(_verdict_batch(tmp_path / "b", [after]))
    report = compare_runs(base, candidate)
    (case,) = report.cases
    outcomes = [d for d in case.differences if d.kind == "outcome"]
    if differ:
        (outcome,) = outcomes
        short = {"passed": "pass", "failed": "fail", "invalid": "invalid"}
        assert (outcome.base, outcome.candidate) == (short[before], short[after])
        assert report.failing(OUTCOME_KINDS) == [case]
    else:
        assert outcomes == []
        assert report.failing(OUTCOME_KINDS) == []


def test_the_cli_reports_invalid_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The issue's sides: passed, failed, invalid against invalid, invalid,
    # failed.
    base = _verdict_batch(tmp_path / "a", ["passed", "failed", "invalid"])
    candidate = _verdict_batch(tmp_path / "b", ["invalid", "invalid", "failed"])
    json_out = tmp_path / "difftest.json"
    code = cli.main(
        [str(base), str(candidate), "--fail-on", "outcome", "--json", str(json_out)]
    )
    captured = capsys.readouterr()
    assert code == 1, captured.out
    assert "[pass -> invalid]" in captured.out
    assert "[fail -> invalid]" in captured.out
    assert "[invalid -> fail]" in captured.out
    assert "outcome: fail -> invalid" in captured.out
    # An invalid case ran but did not pass: counted, and said so.
    assert "passed: base 1/3 (1 invalid), candidate 0/3 (2 invalid)" in captured.out
    assert "reached a verdict" not in captured.err
    report = json.loads(json_out.read_text())
    assert [(c["base_outcome"], c["candidate_outcome"]) for c in report["cases"]] == [
        ("pass", "invalid"),
        ("fail", "invalid"),
        ("invalid", "fail"),
    ]


def test_a_pending_case_is_not_counted_as_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An interrupted batch's pending case has no verdict (outcome
    ``none``): it is not one of the cases the side ran (#4478)."""
    sides = []
    for name in ("a", "b"):
        batch = tmp_path / name
        batch.mkdir()
        entries = [
            {"scenario": "demo/one", "overrides": ["seed=0"], **_result(True)},
            {"scenario": "demo/one", "overrides": ["seed=1"], "pending": True},
        ]
        (batch / "batch_results.json").write_text(json.dumps(entries))
        sides.append(batch)
    assert [c.outcome for c in load_runs(sides[0])] == ["pass", "none"]
    cli.main([str(sides[0]), str(sides[1])])
    assert "passed: base 1/1, candidate 1/1" in capsys.readouterr().out


def test_a_job_that_left_no_result_is_counted_as_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A multirun job that crashed before writing its result (outcome
    ``none``) ran: it stays in the count of those run, unlike a pending
    batch case, and so does a single run that left no result."""
    base = _multirun(tmp_path / "a", {1: _XS, 2: _XS})
    candidate = _multirun(tmp_path / "b", {1: _XS, 2: _XS})
    (candidate / "1" / "Demo_result.json").unlink()
    assert [c.outcome for c in load_runs(candidate)] == ["pass", "none"]
    cli.main([str(base), str(candidate)])
    assert "passed: base 2/2, candidate 1/2" in capsys.readouterr().out
    single = _single(tmp_path / "c" / "single", 1)
    (single / "Demo_result.json").unlink()
    other = _single(tmp_path / "d" / "single", 1)
    cli.main([str(single), str(other)])
    assert "passed: base 0/1, candidate 1/1" in capsys.readouterr().out


def test_sides_of_invalid_cases_alone_are_warned_of(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Alike, but neither side tested its scenario.
    base = _verdict_batch(tmp_path / "a", ["invalid", "invalid"])
    candidate = _verdict_batch(tmp_path / "b", ["invalid", "invalid"])
    assert cli.main([str(base), str(candidate)]) == 0
    captured = capsys.readouterr()
    assert "no case of base reached a verdict" in captured.err
    assert "no case of candidate reached a verdict" in captured.err
    assert "or was invalid" in captured.err
    assert "passed: base 0/2 (2 invalid), candidate 0/2 (2 invalid)" in captured.out
