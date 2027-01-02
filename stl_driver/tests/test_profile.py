# SPDX-License-Identifier: Apache-2.0
"""The opt-in timing of a policy step's phases (``STL_DRIVER_PROFILE``,
:mod:`stl_driver.profile`): off by default, the phases of every step when
on, in the Python side and in the core, and a step plans the same either
way."""

from __future__ import annotations

import json
import logging

import pytest
from carla_driver_interface.driver import SessionState

from stl_driver.cli import main
from stl_driver.policy import EgoPolicy
from stl_driver.profile import (
    PHASES,
    PROFILE_ENV,
    Profiler,
    StepTimer,
    profiler_from_env,
    read_steps,
    summarise,
)
from tests.conftest import curved_route
from tests.test_policy import context

#: The phases every planned step has, in order.
STEP_PHASES = [
    "snapshot",
    "observation",
    "junction",
    "stop_lines",
    "speed_limits",
    "crosswalks",
    "route_lanes",
    "actor_lanes",
    "driving_side",
    "encode",
    "core",
    "decode",
    "core.parse",
    "core.route",
    "core.inputs",
    "core.search",
    "core.output",
    "core.serialize",
]


@pytest.mark.parametrize("value", [None, "", "0", "off", "False", " no "])
def test_nothing_is_timed_unless_asked(value):
    assert profiler_from_env({} if value is None else {PROFILE_ENV: value}) is None


@pytest.mark.parametrize("value", ["1", "true", "ON", "log"])
def test_a_yes_logs_the_summaries_alone(value):
    profiler = profiler_from_env({PROFILE_ENV: value})
    assert profiler is not None
    assert profiler.path is None


def test_a_path_names_the_file_with_the_process_id(tmp_path):
    import os

    profiler = profiler_from_env({PROFILE_ENV: str(tmp_path / "p-{pid}.jsonl")})
    assert profiler is not None
    assert profiler.path == str(tmp_path / f"p-{os.getpid()}.jsonl")


def _steps(policy: EgoPolicy, uuid: str, count: int = 3) -> list:
    policy.on_session_start(SessionState(uuid=uuid, seed=0, scene_id="t", cameras={}))
    return [
        policy.drive(context(route=curved_route(), uuid=uuid, time_now_us=1_000_000 + 100_000 * i))
        for i in range(count)
    ]


def _without_clock(result) -> tuple:
    """What a step drives, without the time its search took."""
    scalars = dict(result.debug_scalars)
    scalars.pop("stl_solve_seconds")
    return (
        list(result.trajectory_in_rig.timestamps_us),
        [p.position.tolist() for p in result.trajectory_in_rig.poses],
        scalars,
        result.turn_indicator,
    )


def test_each_step_is_timed_and_a_session_summed_up_when_it_closes(tmp_path, monkeypatch, caplog):
    path = tmp_path / "profile.jsonl"
    monkeypatch.setenv(PROFILE_ENV, str(path))
    profiled = EgoPolicy()
    results = _steps(profiled, "p")
    with caplog.at_level(logging.INFO, logger="stl_driver.profile"):
        profiled.on_session_close(SessionState(uuid="p", seed=0, scene_id="t", cameras={}))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    steps = [r for r in rows if r["kind"] == "step"]
    assert len(steps) == 3
    for row in steps:
        assert list(row["spans"]) == STEP_PHASES
        assert all(seconds >= 0.0 for seconds in row["spans"].values())
        assert row["session"] == "p"
        # The core's phases are inside `core`, not added to the total again.
        assert row["total_s"] == pytest.approx(
            sum(s for n, s in row["spans"].items() if not n.startswith("core."))
        )
        assert (
            sum(s for n, s in row["spans"].items() if n.startswith("core."))
            <= (row["spans"]["core"])
        )
    (summary,) = (r for r in rows if r["kind"] == "summary")
    assert summary["steps"] == 3
    assert summary["phases"]["total"]["steps"] == 3
    assert "stl_driver profile of session p, 3 step(s)" in caplog.text
    # The session's steps are let go with it.
    assert profiled._profiler._sessions == {}

    # And the same steps unprofiled plan the same.
    monkeypatch.delenv(PROFILE_ENV)
    plain = EgoPolicy()
    assert plain._profiler is None
    assert [_without_clock(r) for r in _steps(plain, "q")] == [_without_clock(r) for r in results]


def test_the_core_times_its_phases_only_when_asked():
    policy = EgoPolicy()
    policy.on_session_start(SessionState(uuid="d", seed=0, scene_id="t", cameras={}))
    driver = policy._memory("d")
    assert driver.profile() is None
    driver.set_profiling(True)
    assert driver.profile() == []
    driver.set_profiling(False)
    assert driver.profile() is None


def test_the_summary_sums_each_phase_up():
    steps = [{"a": 0.001, "core": 0.004, "core.search": 0.003}, {"a": 0.003, "core": 0.002}]
    summary = summarise(steps)
    assert list(summary) == ["core", "core.search", "a", "total"]
    assert summary["total"]["total_s"] == pytest.approx(0.010)
    assert summary["total"]["p50_ms"] == pytest.approx(5.0)
    assert summary["core.search"]["steps"] == 1
    assert summary["a"]["max_ms"] == pytest.approx(3.0)
    assert summary["a"]["share"] == pytest.approx(0.4)


def test_a_timer_marks_phases_in_order():
    timer = StepTimer()
    timer.mark("one")
    timer.mark("two")
    timer.extend([("core.search", 0.5)])
    assert [name for name, _ in timer.spans] == ["one", "two", "core.search"]
    profiler = Profiler()
    profiler.record("s", 0, timer)
    profiler.close_session("s")
    profiler.close_session("never")  # nothing to say


def test_every_phase_is_described():
    assert set(STEP_PHASES) <= set(PHASES)
    assert {name for name, _ in _core_phases()} <= set(PHASES)


def _core_phases() -> list[tuple[str, float]]:
    policy = EgoPolicy()
    policy._profiler = Profiler()
    _steps(policy, "c", count=1)
    driver = policy._memory("c")
    return driver.profile() or []


def test_the_command_line_sums_the_files_up(tmp_path, monkeypatch, capsys):
    path = tmp_path / "profile.jsonl"
    monkeypatch.setenv(PROFILE_ENV, str(path))
    _steps(EgoPolicy(), "cli", count=2)
    assert len(read_steps([str(path)])) == 2
    assert main(["profile", str(path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("2 step(s)")
    assert "core.search" in out
    assert main(["profile", "--json", str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["total"]["steps"] == 2
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    assert main(["profile", str(empty)]) == 1
