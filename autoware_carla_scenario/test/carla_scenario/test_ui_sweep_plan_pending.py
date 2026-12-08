"""A multirun job its sweep planned and never started is pending (#3147).

The lanelet sweeper writes ``sweep_plan.json`` before its first job starts
(#1833), so that ``scenario-gate`` counts the jobs that never ran.  The viewer
counted only the job directories there were: a sweep stopped in the cooldown
between jobs, or one that died before reaching a job, read as "2/2 All
passed" while the gate refused it.  The jobs the plan lists that left no
directory are now pending cases, as a batch's cases it has not run are
(#1831): on the session list, the session page and the results/compare pages.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from autoware_carla_scenario.gate.sweep_plan import SWEEP_PLAN, write_sweep_plan
from autoware_carla_scenario.ui import app as app_module
from autoware_carla_scenario.ui import results, scanner
from autoware_carla_scenario.ui.case_paths import (
    STALE_MESSAGE,
    UNSTARTED_MESSAGE,
    planned_jobs,
)

DATE = "2026-12-08"
TIME = "10-00-00"
HTML = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    scanner.clear_cache()
    yield
    scanner.clear_cache()


def _session(base: Path) -> Path:
    return base / "multirun" / DATE / TIME


def _job(sweep: Path, name: str, passed: bool = True) -> Path:
    job = sweep / name
    (job / ".hydra").mkdir(parents=True)
    (job / ".hydra" / "overrides.yaml").write_text(
        f"- scenario=S\n- x={name}\n", encoding="utf-8"
    )
    (job / "S_result.json").write_text(
        json.dumps({"scenario": "S", "passed": passed, "elapsed_seconds": 1.0}),
        encoding="utf-8",
    )
    return job


def _interrupted(base: Path, planned: int = 4, ran: int = 2) -> Path:
    """A sweep of *planned* jobs stopped after *ran* of them."""
    sweep = _session(base)
    sweep.mkdir(parents=True)
    write_sweep_plan(
        sweep, [(sweep / str(i), ["scenario=S", f"x={i}"]) for i in range(planned)]
    )
    for i in range(ran):
        _job(sweep, str(i))
    return sweep


def test_the_session_list_counts_the_jobs_never_started(tmp_path: Path) -> None:
    _interrupted(tmp_path)
    [session] = scanner.scan_sessions(tmp_path)
    assert (session.passed_count, session.total_count, session.pending_count) == (
        2,
        4,
        2,
    )


def test_a_sweep_stopped_before_its_first_job_is_listed(tmp_path: Path) -> None:
    _interrupted(tmp_path, planned=3, ran=0)
    [session] = scanner.scan_sessions(tmp_path)
    assert (session.total_count, session.pending_count) == (3, 3)
    assert session.scenario_name == "S"


def test_the_session_page_lists_them_pending(tmp_path: Path) -> None:
    _interrupted(tmp_path)
    items = scanner.load_session(tmp_path, "multirun", DATE, TIME)
    assert [(it.index, it.passed, it.pending) for it in items] == [
        (0, True, False),
        (1, True, False),
        (2, None, True),
        (3, None, True),
    ]
    assert items[2].message == UNSTARTED_MESSAGE
    assert items[2].scenario_name == "S"
    assert items[2].overrides == ["scenario=S", "x=2"]


def test_the_session_page_is_not_all_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _interrupted(tmp_path)
    monkeypatch.setattr(app_module, "BASE_PATH", tmp_path)
    monkeypatch.setenv("VIEWER_CACHE_DIR", str(tmp_path / "cache"))
    client = TestClient(app_module.app, base_url="http://127.0.0.1")
    page = client.get(f"/session/multirun/{DATE}/{TIME}", headers=HTML)
    assert page.status_code == 200
    assert "All passed" not in page.text
    assert "2/4" in page.text
    assert "2 without a result" in page.text
    # The case page of a job never started says why it has no result.
    case = client.get(f"/session/multirun/{DATE}/{TIME}/3", headers=HTML)
    assert case.status_code == 200
    assert "the sweep has not run this job" in case.text


def test_the_results_and_compare_pages_count_them_pending(tmp_path: Path) -> None:
    _interrupted(tmp_path)
    found = results.load_results(tmp_path, "multirun", DATE, TIME, metrics=False)
    assert [(r.index, r.pending) for r in found] == [
        (0, False),
        (1, False),
        (2, True),
        (3, True),
    ]
    assert results.pending_count(found) == 2
    # Keyed by the plan's overrides, as the job would be once it runs.
    assert found[3].overrides == ["x=3"]
    assert found[3].label == "S"
    assert found[3].message == UNSTARTED_MESSAGE
    assert results.session_scenarios(tmp_path, "multirun", DATE, TIME) == {"S"}


def test_no_plan_or_an_unreadable_one_counts_the_jobs_on_disk(tmp_path: Path) -> None:
    sweep = _interrupted(tmp_path)
    (sweep / SWEEP_PLAN).write_text("{not json", encoding="utf-8")
    [session] = scanner.scan_sessions(tmp_path)
    assert (session.total_count, session.pending_count) == (2, 0)
    scanner.clear_cache()
    (sweep / SWEEP_PLAN).unlink()
    [session] = scanner.scan_sessions(tmp_path)
    assert (session.total_count, session.pending_count) == (2, 0)


def test_an_entry_that_is_no_numbered_job_directory_is_left_out(
    tmp_path: Path,
) -> None:
    """A custom ``hydra.sweep.subdir`` names jobs the viewer does not list:
    their plan entries are not counted either (scenario-gate counts them)."""
    sweep = _session(tmp_path)
    sweep.mkdir(parents=True)
    write_sweep_plan(
        sweep,
        [
            (sweep / "0", ["scenario=S", "x=0"]),
            (sweep / "1_fast", ["scenario=S", "x=1"]),
            (sweep / "a" / "2", ["scenario=S", "x=2"]),
            (tmp_path / "elsewhere" / "3", ["scenario=S", "x=3"]),
            (sweep / "04", ["scenario=S", "x=4"]),
        ],
    )
    _job(sweep, "0")
    assert list(planned_jobs(sweep)) == [0]
    [session] = scanner.scan_sessions(tmp_path)
    assert (session.passed_count, session.total_count, session.pending_count) == (
        1,
        1,
        0,
    )


def test_an_earlier_sweeps_result_is_not_this_sweeps(tmp_path: Path) -> None:
    """A rerun planned job 1 again and never reached it: the result in its
    directory is older than its plan entry, so not this sweep's (#2922)."""
    sweep = _session(tmp_path)
    sweep.mkdir(parents=True)
    job0 = _job(sweep, "0")
    job1 = _job(sweep, "1")
    old = 1_700_000_000
    os.utime(job1 / "S_result.json", (old, old))
    os.utime(job0 / "S_result.json", (old, old))
    write_sweep_plan(sweep, [(job1, ["scenario=S", "x=1"])])
    # Job 0 is not in the plan: its result stands, however old.
    [session] = scanner.scan_sessions(tmp_path)
    assert (session.passed_count, session.total_count, session.pending_count) == (
        1,
        2,
        1,
    )
    items = scanner.load_session(tmp_path, "multirun", DATE, TIME)
    assert [(it.index, it.pending, it.message) for it in items] == [
        (0, False, ""),
        (1, True, STALE_MESSAGE),
    ]
    found = results.load_results(tmp_path, "multirun", DATE, TIME, metrics=False)
    assert [(r.index, r.pending) for r in found] == [(0, False), (1, True)]
    view = scanner.load_scenario(tmp_path, "multirun", DATE, TIME, 1)
    assert view is not None and view.passed is None
    assert view.message == STALE_MESSAGE


def test_an_earlier_sweeps_coverage_is_not_this_sweeps(tmp_path: Path) -> None:
    """A stale case's coverage file and trajectory log are the earlier
    sweep's too: they feed neither the ODD views nor the metrics (#2922)."""
    sweep = _session(tmp_path)
    sweep.mkdir(parents=True)
    job = _job(sweep, "0")
    (job / "S_coverage.json").write_text(
        json.dumps({"case": {"buckets": {"weather": "rain"}}}), encoding="utf-8"
    )
    (job / "S.trajectory.jsonl").write_text("", encoding="utf-8")
    found = results.load_results(tmp_path, "multirun", DATE, TIME, metrics=False)
    # Not stale yet: its coverage is read.
    assert found[0].coverage is not None
    old = 1_700_000_000
    for name in ("S_result.json", "S_coverage.json", "S.trajectory.jsonl"):
        os.utime(job / name, (old, old))
    write_sweep_plan(sweep, [(job, ["scenario=S", "x=0"])])
    [case] = results.load_results(tmp_path, "multirun", DATE, TIME)
    assert case.pending
    assert case.coverage is None and case.files is None
    assert case.metrics == {}
    assert results.coverage_documents([case]) == []
    assert results.skipped_coverage([case]) == []
