"""The scanner reads the run the rest of the viewer shows, and the sweeper the
last run (#1039).

A directory that holds runs ``X`` and ``X-1`` (a rerun into the same output
directory) has its case picked in ``stem_order`` by ``cases.case_files`` and
``results.load_results``: the last run, ``X-1``, whose verdict the rerun's
exit status and the gate read (#2416). The session list and the detail page
must read ``X-1``'s result too. The sweeper, which retries a case in the same
job directory, needs the verdict of the attempt it just ran: the last stem in
``stem_order`` too (``X-10`` after ``X-2``, which a plain sort reverses).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.sweeper.lanelet_constraint_sweeper import _read_verdict
from autoware_carla_scenario.ui import cases, results, scanner
from autoware_carla_scenario.ui.case_paths import last_result_path, result_path

DATE = "2026-11-01"
TIME = "10-00-00"


@pytest.fixture(autouse=True)
def _fresh_cache() -> Iterator[None]:
    scanner.clear_cache()
    yield
    scanner.clear_cache()


def _write_runs(directory: Path, runs: dict[str, bool]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for stem, passed in runs.items():
        (directory / f"{stem}_result.json").write_text(
            json.dumps({"passed": passed, "message": stem, "elapsed_seconds": 1.0})
        )
        (directory / f"{stem}.trajectory.jsonl").write_text("")


RUNS = {"CutIn": True, "CutIn-1": False}


def test_result_path_takes_the_last_stem_in_stem_order(tmp_path: Path) -> None:
    _write_runs(tmp_path, {"X-1": True, "X-2": False})
    assert result_path(tmp_path) == tmp_path / "X-2_result.json"
    _write_runs(tmp_path, {"X-10": False, "X": True})
    assert result_path(tmp_path) == tmp_path / "X-10_result.json"


def test_result_path_of_a_last_run_without_a_result(tmp_path: Path) -> None:
    # The rerun crashed before it wrote its result: no result, not the
    # earlier run's PASS (#2416).
    _write_runs(tmp_path, {"X": True})
    (tmp_path / "X-1.trajectory.jsonl").write_text("")
    assert result_path(tmp_path) is None


def test_result_path_of_a_directory_without_a_result(tmp_path: Path) -> None:
    (tmp_path / "X.trajectory.jsonl").write_text("")
    assert result_path(tmp_path) is None
    assert result_path(tmp_path / "missing") is None


def test_a_single_run_reads_the_case_the_viewer_shows(tmp_path: Path) -> None:
    _write_runs(tmp_path / "outputs" / DATE / TIME, RUNS)

    (summary,) = scanner.scan_sessions(tmp_path)
    (item,) = scanner.load_session(tmp_path, "single", DATE, TIME)
    view = scanner.load_scenario(tmp_path, "single", DATE, TIME, 0)
    (result,) = results.load_results(tmp_path, "single", DATE, TIME, metrics=False)
    files = cases.case_files(tmp_path, "single", DATE, TIME, 0)

    assert files is not None and files.stem == "CutIn-1"
    assert (summary.passed_count, summary.scenario_name) == (0, "CutIn-1")
    assert (item.passed, item.message, item.scenario_name) == (
        False,
        "CutIn-1",
        "CutIn-1",
    )
    assert view is not None
    assert (view.passed, view.message) == (False, "CutIn-1")
    assert Path(view.trajectory_path or "").name == "CutIn-1.trajectory.jsonl"
    assert (result.passed, result.message) == (False, "CutIn-1")


def _single_pages(base: Path) -> tuple[list[Any], list[Any], list[Any]]:
    """What the session list, the session page and the compare page list of
    the single run *DATE*/*TIME* under *base*."""
    summaries = [
        s
        for s in scanner.scan_sessions(base)
        if (s.session_type, s.date, s.time) == ("single", DATE, TIME)
    ]
    items = scanner.load_session(base, "single", DATE, TIME)
    found = results.load_results(base, "single", DATE, TIME, metrics=False)
    return summaries, items, found


@pytest.mark.parametrize(
    "runs",
    [
        # A rerun X-1 still going (or crashed) beside X's result (#2416).
        {"CutIn": True, "CutIn-1": None},
        # A first attempt that crashed before its result.
        {"CutIn": None},
    ],
)
def test_a_single_run_without_a_result_is_pending(
    tmp_path: Path, runs: dict[str, bool | None]
) -> None:
    """Listed as pending on the session list, the session page and the
    compare page alike, as a multirun job without a result is (#2667)."""
    run = tmp_path / "outputs" / DATE / TIME
    _write_runs(run, {stem: p for stem, p in runs.items() if p is not None})
    for stem, passed in runs.items():
        if passed is None:
            (run / f"{stem}.trajectory.jsonl").write_text("")
    (run / ".hydra").mkdir()
    (run / ".hydra" / "overrides.yaml").write_text("- scenario=cut_in\n")

    (summary,), (item,), (result,) = _single_pages(tmp_path)

    assert (summary.total_count, summary.passed_count, summary.pending_count) == (
        1,
        0,
        1,
    )
    assert (item.index, item.passed, item.pending, item.message) == (
        0,
        None,
        True,
        "No result file found",
    )
    assert item.overrides == ["scenario=cut_in"]
    assert (result.index, result.passed, result.pending) == (0, None, True)
    # The case's page is served and its session page links it.
    view = scanner.load_scenario(tmp_path, "single", DATE, TIME, 0)
    assert view is not None and view.passed is None


def test_a_multirun_job_without_a_result_is_pending_too(tmp_path: Path) -> None:
    """The multirun branches the single run's now matches (#2667)."""
    job = tmp_path / "multirun" / DATE / TIME / "0"
    _write_runs(job, {"CutIn": True})
    (job / "CutIn-1.trajectory.jsonl").write_text("")

    (summary,) = scanner.scan_sessions(tmp_path)
    (item,) = scanner.load_session(tmp_path, "multirun", DATE, TIME)
    (result,) = results.load_results(tmp_path, "multirun", DATE, TIME, metrics=False)
    assert summary.pending_count == 1
    assert (item.pending, item.message) == (True, "No result file found")
    assert result.pending


def test_a_single_run_directory_without_a_case_is_not_listed(tmp_path: Path) -> None:
    """A directory with no stem at all (a run that wrote no file of its case
    yet) is not listed as a case anywhere (#2667)."""
    run = tmp_path / "outputs" / DATE / TIME
    (run / ".hydra").mkdir(parents=True)
    (run / ".hydra" / "overrides.yaml").write_text("- scenario=cut_in\n")
    (run / "run.log").write_text("starting\n")

    assert _single_pages(tmp_path) == ([], [], [])
    assert results.session_scenarios(tmp_path, "single", DATE, TIME) == set()


def test_a_multirun_job_reads_the_case_the_viewer_shows(tmp_path: Path) -> None:
    _write_runs(tmp_path / "multirun" / DATE / TIME / "0", RUNS)

    (summary,) = scanner.scan_sessions(tmp_path)
    (item,) = scanner.load_session(tmp_path, "multirun", DATE, TIME)
    view = scanner.load_scenario(tmp_path, "multirun", DATE, TIME, 0)
    (result,) = results.load_results(tmp_path, "multirun", DATE, TIME, metrics=False)

    assert (summary.passed_count, summary.scenario_name) == (0, "CutIn-1")
    assert (item.passed, item.message) == (False, "CutIn-1")
    assert view is not None
    assert (view.passed, view.message) == (False, "CutIn-1")
    assert (result.passed, result.message) == (False, "CutIn-1")


def test_last_result_path_takes_the_last_stem_in_stem_order(tmp_path: Path) -> None:
    assert last_result_path(tmp_path) is None
    _write_runs(tmp_path, {"X": True, "X-1": False})
    assert last_result_path(tmp_path) == tmp_path / "X-1_result.json"
    _write_runs(tmp_path, {"X-2": False, "X-10": True})
    assert last_result_path(tmp_path) == tmp_path / "X-10_result.json"


def test_last_result_path_is_none_when_the_last_run_left_no_result(
    tmp_path: Path,
) -> None:
    _write_runs(tmp_path, {"X": True})
    (tmp_path / "X-1.trajectory.jsonl").write_text("")
    assert last_result_path(tmp_path) is None


def test_the_sweeper_reads_the_verdict_of_the_last_attempt(tmp_path: Path) -> None:
    # A retried case: the first attempt left a result, the retry X-1 another.
    _write_runs(tmp_path, {"CutIn": True, "CutIn-1": False})
    assert _read_verdict(tmp_path) is False

    _write_runs(tmp_path, {"CutIn": False, "CutIn-1": True})
    assert _read_verdict(tmp_path) is True

    # A third attempt: a plain sort still puts CutIn-1 first.
    _write_runs(tmp_path, {"CutIn-1": True, "CutIn-2": False})
    assert _read_verdict(tmp_path) is False


def test_the_sweeper_reads_no_stale_verdict(tmp_path: Path) -> None:
    # The retry wrote its trajectory but no result: no verdict, not the
    # first attempt's.
    _write_runs(tmp_path, {"CutIn": True})
    (tmp_path / "CutIn-1.trajectory.jsonl").write_text("")
    assert _read_verdict(tmp_path) is None
