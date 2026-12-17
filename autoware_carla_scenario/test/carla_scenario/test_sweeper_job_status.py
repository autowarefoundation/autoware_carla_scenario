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


@pytest.mark.parametrize(("verdict", "expected"), [(True, 0), (False, 3), (None, 1)])
def test_verdict_exit_code(verdict: bool | None, expected: int) -> None:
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
