"""run_results.case_paths: the files a case leaves, the stems of a
directory, a job directory's index, and what a batch's reads are kept by."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from autoware_carla_scenario.run_results import case_paths, cases


@pytest.mark.parametrize("name", ["CaseFiles", "batch_stamp", "stem_order"])
def test_cases_re_exports_the_name(name: str) -> None:
    assert getattr(cases, name) is getattr(case_paths, name)


def test_cases_exports_every_name() -> None:
    for name in cases.__all__:
        assert hasattr(cases, name), name


def test_the_stems_of_a_directory_in_the_runner_s_order(tmp_path: Path) -> None:
    for name in (
        "Cut-10_result.json",
        "Cut-2.trajectory.jsonl",
        "Cut_result.json",
        "Cut.trajectory.jsonl",
        "Cut-1_coverage.json",
        "_result.json",
        ".trajectory.jsonl",
        "Other_result.json",
    ):
        (tmp_path / name).write_text("{}")
    assert case_paths._stems_in(tmp_path) == ["Cut", "Cut-2", "Cut-10", "Other"]
    assert case_paths._stems_in(tmp_path / "missing") == []
    files = case_paths.CaseFiles(tmp_path, "Cut-2")
    assert files.trajectory == tmp_path / "Cut-2.trajectory.jsonl"
    assert files.result == tmp_path / "Cut-2_result.json"
    assert files.coverage == tmp_path / "Cut-2_coverage.json"
    assert files.odd_archive == tmp_path / "Cut-2_odd.tar.gz"
    assert files.environment == tmp_path / "Cut-2_environment.json"
    assert files.recording == tmp_path / "Cut-2.rrd"


def test_the_last_result_is_the_last_stem_s(tmp_path: Path) -> None:
    """#2416: ``X-1`` beside ``X`` is the newer run, and its result is the
    one read; none when the newest run left none."""
    assert case_paths.last_result_path(tmp_path) is None
    (tmp_path / "Cut_result.json").write_text("{}")
    assert case_paths.last_result_path(tmp_path) == tmp_path / "Cut_result.json"
    (tmp_path / "Cut-1_result.json").write_text("{}")
    assert case_paths.last_result_path(tmp_path) == tmp_path / "Cut-1_result.json"
    (tmp_path / "Cut-2.trajectory.jsonl").write_text("")
    assert case_paths.last_result_path(tmp_path) is None
    only = case_paths._only_case(tmp_path)
    assert only is not None and only.stem == "Cut-2"


def _run(directory: Path, stem: str, at: float, result: bool = True) -> None:
    """A run of *stem* that wrote its files at *at*: a result and a
    trajectory log, or the log alone (a run that crashed)."""
    names = [f"{stem}.trajectory.jsonl"]
    if result:
        names.append(f"{stem}_result.json")
    for name in names:
        (directory / name).write_text("{}")
        os.utime(directory / name, (at, at))


def test_the_last_run_of_a_shared_directory_is_the_newest(tmp_path: Path) -> None:
    """#3671: in a directory several jobs share, a class sorting first
    whose run came last is the last run, not the class that sorts last."""
    _run(tmp_path, "ZetaScenario", 1000)
    _run(tmp_path, "AlphaScenario", 2000)
    assert case_paths.last_result_path(tmp_path) == (
        tmp_path / "AlphaScenario_result.json"
    )
    only = case_paths._only_case(tmp_path)
    assert only is not None and only.stem == "AlphaScenario"
    # The last run crashed before writing its result: no verdict, not Zeta's.
    _run(tmp_path, "BetaScenario-1", 3000, result=False)
    assert case_paths.last_result_path(tmp_path) is None
    only = case_paths._only_case(tmp_path)
    assert only is not None and only.stem == "BetaScenario-1"


@pytest.mark.parametrize("earlier_at", [2000, 3000])
def test_a_class_s_later_stem_is_its_last_run_whatever_the_times(
    tmp_path: Path, earlier_at: float
) -> None:
    """Of one class's runs the stem order decides, a tie of the times (a
    coarse clock) or an earlier stem touched since included."""
    _run(tmp_path, "Cut-2", 2000)
    _run(tmp_path, "Cut", earlier_at)
    _run(tmp_path, "Cut-10", 2000, result=False)
    assert case_paths.last_result_path(tmp_path) is None
    (tmp_path / "Cut-10.trajectory.jsonl").unlink()
    assert case_paths.last_result_path(tmp_path) == tmp_path / "Cut-2_result.json"
    # Across classes, a tie goes to the later in the stem order.
    _run(tmp_path, "Alpha", 2000)
    assert case_paths.last_result_path(tmp_path) == tmp_path / "Cut-2_result.json"


@pytest.mark.parametrize(
    ("name", "index"),
    [
        ("0", 0),
        ("7", 7),
        ("12", 12),
        ("01", None),
        ("x", None),
        ("\u00b2", None),
        ("1" * 19, None),
        ("-1", None),
        ("", None),
    ],
)
def test_a_job_directory_s_index(name: str, index: int | None) -> None:
    assert case_paths.job_index(name) == index


def test_a_symbolic_link_is_no_file_of_the_case_s(tmp_path: Path) -> None:
    (tmp_path / "A_result.json").write_text("{}")
    (tmp_path / "B_result.json").symlink_to(tmp_path / "A_result.json")
    assert case_paths.own_file(tmp_path / "A_result.json")
    assert not case_paths.own_file(tmp_path / "B_result.json")
    assert not case_paths.own_file(tmp_path / "missing")
    assert not case_paths.own_file(tmp_path / ("x" * 300))


def test_a_batch_s_stamp_changes_with_its_records(tmp_path: Path) -> None:
    before = case_paths.batch_stamp(tmp_path)
    (tmp_path / "slurm" / "results").mkdir(parents=True)
    assert case_paths.batch_stamp(tmp_path) != before


def test_a_component_with_a_trailing_newline_is_unsafe() -> None:
    """``$`` matched before a final newline (#2414)."""
    assert case_paths._safe("10-00-00")
    assert not case_paths._safe("10-00-00\n")
