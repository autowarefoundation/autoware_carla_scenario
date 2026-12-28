"""Tests for sweeper.job_status: a case's timeout and exit status (#1712)."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any, Callable

import pytest

from autoware_carla_scenario.sweeper import job_status
from autoware_carla_scenario.sweeper import lanelet_constraint_sweeper as lcs
from autoware_carla_scenario.sweeper.job_status import (
    DEFAULT_JOB_TIMEOUT,
    FAILED_VERDICT_EXIT_CODE,
    MAX_JOB_TIMEOUT,
    REFUSED_EXIT_CODE,
    verdict_exit_code,
    whole_job_seconds,
)


def test_the_constants_keep_their_values() -> None:
    assert DEFAULT_JOB_TIMEOUT == 120
    assert MAX_JOB_TIMEOUT == 2**31 - 1
    assert REFUSED_EXIT_CODE == 2
    assert FAILED_VERDICT_EXIT_CODE == 3


def test_the_sweeper_keeps_its_private_names() -> None:
    assert lcs._DEFAULT_JOB_TIMEOUT == job_status.DEFAULT_JOB_TIMEOUT
    assert lcs._MAX_JOB_TIMEOUT == job_status.MAX_JOB_TIMEOUT
    assert lcs._REFUSED_EXIT_CODE == job_status.REFUSED_EXIT_CODE
    assert lcs._FAILED_VERDICT_EXIT_CODE == job_status.FAILED_VERDICT_EXIT_CODE


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(0.0, 0), (1.0, 1), (30.0, 30), (900.0, 900), (float(2**31 - 1), 2**31 - 1)],
)
def test_whole_job_seconds_takes_a_whole_number_in_range(
    seconds: float, expected: int
) -> None:
    whole = whole_job_seconds(seconds)
    assert whole == expected
    assert isinstance(whole, int)


@pytest.mark.parametrize(
    "seconds",
    [
        0.5,
        90.5,
        -1.0,
        -0.5,
        float("nan"),
        float("inf"),
        float("-inf"),
        float(2**31),
        1e10,
    ],
)
def test_whole_job_seconds_refuses_the_rest(seconds: float) -> None:
    assert whole_job_seconds(seconds) is None


@pytest.mark.parametrize(
    ("verdict", "expected"),
    [("passed", 0), ("failed", 3), ("invalid", 4), (None, 1)],
)
def test_verdict_exit_code(verdict: str | None, expected: int) -> None:
    assert verdict_exit_code(verdict) == expected


def test_a_fifo_marker_is_replaced_not_read(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    """The sweeper writes each attempt's marker over the one there, reading
    it for when the attempt started: a FIFO there is never opened (#3591)."""
    from autoware_carla_scenario.gate.errored import CASE_ERRORED, read_case_errored

    marker = tmp_path / CASE_ERRORED
    os.mkfifo(marker)
    since = promptly(job_status._write_unfinished_marker, (tmp_path, None), ("a=1",), 1)
    assert since == os.lstat(marker).st_mtime
    os.unlink(marker)
    os.mkfifo(marker)
    promptly(job_status._write_marker, (tmp_path, None), ("a=1",), 1, 1)
    assert stat.S_ISREG(os.lstat(marker).st_mode)
    data = read_case_errored(marker)
    assert data is not None and data["overrides"] == ["a=1"]


def test_a_symlinked_marker_is_replaced_and_dated_by_its_own_time(
    tmp_path: Path,
) -> None:
    """The attempt's start is the new marker's time, as the gate reads it,
    not that of a link at its name or of what the link named (#3591)."""
    from autoware_carla_scenario.gate.errored import CASE_ERRORED, marker_since

    target = tmp_path / "t.json"
    target.write_text("{}", encoding="utf-8")
    os.utime(target, (1000.0, 1000.0))
    job = tmp_path / "job"
    job.mkdir()
    (job / CASE_ERRORED).symlink_to(target)
    since = job_status._write_unfinished_marker((job, None), ("a=1",), 1)
    assert not (job / CASE_ERRORED).is_symlink()
    assert since is not None and since > 1000.0
    assert since == marker_since(job / CASE_ERRORED)
    assert target.read_text(encoding="utf-8") == "{}"


def test_a_marker_left_again_counts_beside_a_record_of_the_same_tick(
    tmp_path: Path,
) -> None:
    """#4079: the marker of a job given up, left again in a directory the
    jobs share once a later job has ended, is dated after every file there:
    a gate record with the very same modification time (a coarse clock)
    does not hide it from the gate."""
    from autoware_carla_scenario.gate.errored import CASE_ERRORED, marker_since
    from autoware_carla_scenario.gate.unrecorded import _errored_jobs

    job = tmp_path / "sweep" / "shared"
    job.mkdir(parents=True)
    job_status.write_case_unfinished(job, overrides=["+case=2"], attempt=1)
    record = job / "App_gate.json"
    record.write_text("{}", encoding="utf-8")
    os.utime(record, (5000.0, 5000.0))
    os.utime(job / CASE_ERRORED, (5000.0, 5000.0))
    given_up = job_status.given_up_of(("+case=1",), 1, 1, None)
    job_status.leave_given_up(job, given_up)
    # Written in the same tick as the record.
    os.utime(job / CASE_ERRORED, (5000.0, 5000.0))
    since = marker_since(job / CASE_ERRORED)
    assert since is not None and since > 5000.0
    assert job_status.read_given_up(job) == (["+case=1"], 1, 1, "exit code 1")
    lines = _errored_jobs(tmp_path / "sweep")
    assert len(lines) == 1 and "shared (exit code 1)" in lines[0], lines


def test_read_given_up_reads_only_the_marker_of_a_job_given_up(
    tmp_path: Path,
) -> None:
    from autoware_carla_scenario.gate.errored import CASE_ERRORED

    assert job_status.read_given_up(tmp_path) is None
    job_status.write_case_unfinished(tmp_path, overrides=["a"], attempt=1)
    # An unfinished one reads as itself (#4079).
    assert job_status.read_given_up(tmp_path) == (
        ["a"],
        None,
        1,
        "did not finish (its process died, or the sweep was stopped)",
    )
    (tmp_path / CASE_ERRORED).write_text(
        '{"overrides": "a", "exit_code": true, "attempts": 1.5, "reason": 3}',
        encoding="utf-8",
    )
    assert job_status.read_given_up(tmp_path) == ([], None, 0, "")


def test_case_overrides_are_the_batch_without_the_runs_arguments() -> None:
    assert job_status.case_overrides(("+case=1", "a=1", "b=2"), ["a=1", "b=2"]) == [
        "+case=1"
    ]
    assert job_status.case_overrides(("+case=1",), []) == ["+case=1"]
    # Not ending with them: the whole batch.
    assert job_status.case_overrides(("+case=1", "a=1"), ["b=2"]) == [
        "+case=1",
        "a=1",
    ]
    assert job_status.case_overrides(("a=1",), ["a=1", "b=2"]) == ["a=1"]


def test_is_marker_of_tells_a_skipped_job_by_its_case() -> None:
    marker = ["+case=1", "+hang=true"]
    assert job_status.is_marker_of(marker, [["+case=1"]], [["+case=2"]])
    # A job the rerun runs again decides afresh.
    assert not job_status.is_marker_of(marker, [["+case=2"]], [["+case=1"]])
    # Of no skipped job.
    assert not job_status.is_marker_of(marker, [["+case=3"]], [["+case=2"]])
    # A case with no overrides of its own leads every marker: not told apart.
    assert not job_status.is_marker_of(marker, [["+case=1"]], [[]])


def test_an_unfinished_marker_carries_the_earlier_job_given_up(
    tmp_path: Path,
) -> None:
    """#4079: in a directory the jobs share, a later job's unfinished marker
    carries the earlier job given up there, which a rerun reads back; one
    without it reads as none."""
    from autoware_carla_scenario.gate.errored import CASE_ERRORED, read_case_errored

    given_up = job_status.given_up_of(("+case=1",), -9, 2, None)
    job_status._write_unfinished_marker((tmp_path, None), ("+case=2",), 1, given_up)
    data = read_case_errored(tmp_path / CASE_ERRORED)
    assert data is not None and data["unfinished"] is True
    assert data["overrides"] == ["+case=2"]
    assert data["given_up"] == {
        "overrides": ["+case=1"],
        "exit_code": -9,
        "attempts": 2,
        "reason": "crashed (SIGKILL)",
    }
    assert job_status.read_given_up(tmp_path) == (
        ["+case=1"],
        -9,
        2,
        "crashed (SIGKILL)",
    )
    job_status._write_unfinished_marker((tmp_path, None), ("+case=2",), 1)
    assert '"given_up"' not in (tmp_path / CASE_ERRORED).read_text(encoding="utf-8")
    # Without the member: the unfinished marker itself.
    unfinished = job_status.read_given_up(tmp_path)
    assert unfinished is not None and unfinished.overrides == ["+case=2"]


def test_read_given_up_reads_no_job_judged_by_its_record(tmp_path: Path) -> None:
    """#2416, #4079: a job given up after it wrote its gate record is judged
    by that record, and a rerun does not keep its marker."""
    job_status.write_case_unfinished(tmp_path, overrides=["+case=1"], attempt=1)
    os.utime(tmp_path / "case_errored.json", (1000.0, 1000.0))
    job_status._write_marker((tmp_path, None), ("+case=1",), 1, 1)
    assert not job_status.judged_by_record(tmp_path)
    assert job_status.read_given_up(tmp_path) == (["+case=1"], 1, 1, "exit code 1")
    record = tmp_path / "App_gate.json"
    record.write_text("{}", encoding="utf-8")
    os.utime(record, (1000.0, 1000.0))
    assert job_status.judged_by_record(tmp_path)
    assert job_status.read_given_up(tmp_path) is None


def test_read_given_up_reads_an_unfinished_marker_the_gate_counts(
    tmp_path: Path,
) -> None:
    """#4079: a job whose sweep died with it is kept as it did not finish,
    unless it wrote its result since (#1840), which the gate judges."""
    from autoware_carla_scenario.gate.errored import UNFINISHED_REASON

    marker = job_status.write_case_unfinished(tmp_path, overrides=["a"], attempt=2)
    os.utime(marker, (1000.0, 1000.0))
    assert job_status.counted_by_gate(tmp_path)
    assert job_status.read_given_up(tmp_path) == (
        ["a"],
        None,
        2,
        UNFINISHED_REASON,
    )
    result = tmp_path / "App_result.json"
    result.write_text("{}", encoding="utf-8")
    os.utime(result, (1000.0, 1000.0))
    assert not job_status.counted_by_gate(tmp_path)
    assert job_status.read_given_up(tmp_path) is None
