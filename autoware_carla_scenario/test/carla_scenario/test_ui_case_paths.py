"""ui.case_paths, split out of ui.cases (#741): the viewer's path guard still
refuses every way out of its base, and ui.cases still exports every name it
did, as the same objects (and ui.results the helpers moved from it, #1637)."""

from __future__ import annotations

from pathlib import Path

import pytest

from autoware_carla_scenario.ui import case_paths, cases, results

#: What ui.cases held before the split that now lives in ui.case_paths.
_MOVED = (
    "SESSION_TYPES",
    "_COMPONENT",
    "_TRAJECTORY",
    "_RESULT",
    "_STEM_NUMBER",
    "CaseFiles",
    "_safe",
    "contained",
    "session_dir",
    "job_dir",
    "stem_order",
    "_stems_in",
    "_only_case",
    "_stat",
    "batch_stamp",
    "_summary_is_current",
)

#: What ui.results held that now lives in ui.case_paths (#1637).
_MOVED_FROM_RESULTS = ("_job_indices", "_override_label")


@pytest.mark.parametrize("name", _MOVED)
def test_cases_re_exports_the_moved_name(name: str) -> None:
    assert getattr(cases, name) is getattr(case_paths, name)


@pytest.mark.parametrize("name", _MOVED_FROM_RESULTS)
def test_results_re_exports_the_moved_name(name: str) -> None:
    assert getattr(results, name) is getattr(case_paths, name)


def test_cases_still_exports_every_name() -> None:
    assert cases.__all__ == [
        "SESSION_TYPES",
        "CaseFiles",
        "batch_case_files",
        "batch_entries",
        "batch_stamp",
        "case_files",
        "contained",
        "has_result",
        "is_batch",
        "job_dir",
        "match_batch_stems",
        "session_dir",
        "session_overrides",
        "session_type_matches",
        "stem_order",
    ]
    for name in cases.__all__:
        assert hasattr(cases, name), name


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """``base/root`` with a directory ``a``, a secret beside the root, and
    symlinks in the root to the secret and to ``a``."""
    root = tmp_path / "base" / "root"
    (root / "a" / "b").mkdir(parents=True)
    (tmp_path / "base" / "secret").mkdir()
    (tmp_path / "base" / "secret" / "key.txt").write_text("secret")
    (root / "out").symlink_to(tmp_path / "base" / "secret", target_is_directory=True)
    (root / "in").symlink_to(root / "a", target_is_directory=True)
    return root


@pytest.mark.parametrize(
    "parts",
    [
        ("..",),
        ("..", "secret"),
        ("..", "..", "..", "etc", "passwd"),
        ("a", "..", ".."),
        ("a", "b", "..", "..", "..", "secret"),
        ("a/../../secret",),
        ("../secret/key.txt",),
        ("/etc",),
        ("/etc/passwd",),
        ("a", "/etc"),
        ("out",),
        ("out", "key.txt"),
        ("in", "..", "..", "secret"),
        ("in/../../secret",),
        # A sibling named like the root but for its case.
        ("..", "Root"),
        ("..", "root", "..", "secret"),
    ],
)
def test_contained_refuses_a_way_out_of_the_root(
    root: Path, parts: tuple[str, ...]
) -> None:
    assert case_paths.contained(root, *parts) is None
    assert cases.contained(root, *parts) is None


@pytest.mark.parametrize(
    ("parts", "joined"),
    [
        ((), ""),
        ((".",), "."),
        (("a",), "a"),
        (("a", "b"), "a/b"),
        (("a", "..", "a"), "a/../a"),
        (("missing", "x.json"), "missing/x.json"),
        (("in",), "in"),
        (("in", "b"), "in/b"),
        (("a/",), "a"),
        (("..", "root", "a"), "../root/a"),
        # Windows separators are a name's characters on POSIX, not a way up.
        (("a\\..\\..\\secret",), "a\\..\\..\\secret"),
        (("x" * 300,), "x" * 300),
    ],
)
def test_contained_keeps_a_path_under_the_root(
    root: Path, parts: tuple[str, ...], joined: str
) -> None:
    # The path as joined, not resolved: the symlink stays the route's.
    expected = root / joined if joined else root
    assert case_paths.contained(root, *parts) == expected


def test_contained_refuses_a_symlink_loop(root: Path) -> None:
    (root / "loop").symlink_to(root / "loop")
    # A loop raises (RuntimeError before Python 3.13, OSError since) or
    # resolves to itself under the root, depending on the Python version;
    # either way it does not leave the root.
    found = case_paths.contained(root, "loop")
    assert found is None or found == root / "loop"


@pytest.mark.parametrize(
    ("session_type", "date", "time"),
    [
        ("multirun", "..", "00-00-00"),
        ("multirun", "2026-01-01", ".."),
        ("batch", ".", "00-00-00"),
        ("single", "2026-01-01/..", "x"),
        ("single", "a/b", "00-00-00"),
        ("batch", "a\\b", "00-00-00"),
        ("batch", "", "00-00-00"),
        ("batch", "2026-01-01", "x" * 256),
        ("batch", "2026-01-01", "00\x0000"),
        ("batch", "2026-01-01", "00 00"),
        ("outputs", "2026-01-01", "00-00-00"),
        ("", "2026-01-01", "00-00-00"),
        # Escapes a URL or another script spells ".." with: no such name.
        ("batch", "%2e%2e", "00-00-00"),
        ("batch", "..%2f", "00-00-00"),
        ("batch", "\uff0e\uff0e", "00-00-00"),
        ("batch", "\u2025", "00-00-00"),
        ("batch", "..\u0338", "00-00-00"),
        ("batch", "..\r", "00-00-00"),
        ("batch", "2026-01-01/", "00-00-00"),
        ("batch", "C:\\x", "00-00-00"),
        ("batch", "x" * 256, "00-00-00"),
        # The type is matched as written.
        ("Batch", "2026-01-01", "00-00-00"),
        ("MULTIRUN", "2026-01-01", "00-00-00"),
        (" multirun", "2026-01-01", "00-00-00"),
        ("multirun\n", "2026-01-01", "00-00-00"),
    ],
)
def test_session_dir_refuses_names_that_make_no_session(
    tmp_path: Path, session_type: str, date: str, time: str
) -> None:
    assert case_paths.session_dir(tmp_path, session_type, date, time) is None


@pytest.mark.parametrize("name", ["..\n", ".\n", "...", "x" * 255])
def test_session_dir_keeps_an_odd_name_under_the_base(
    tmp_path: Path, name: str
) -> None:
    # ``$`` matches before a final newline, so "..\n" passes the name test,
    # but it names a directory "..\n", not the parent: the guard still keeps
    # the session under ``outputs/``.
    found = case_paths.session_dir(tmp_path, "batch", name, "00-00-00")
    assert found is None or found.resolve().is_relative_to(
        (tmp_path / "outputs").resolve()
    )
    job = case_paths.job_dir(tmp_path, name, "00-00-00", 10**30)
    assert job is None or job.resolve().is_relative_to(
        (tmp_path / "multirun").resolve()
    )


def test_session_dir_refuses_a_session_symlinked_out_of_the_base(
    tmp_path: Path,
) -> None:
    base = tmp_path / "base"
    (base / "outputs").mkdir(parents=True)
    (tmp_path / "elsewhere" / "00-00-00").mkdir(parents=True)
    (base / "outputs" / "2026-01-01").symlink_to(
        tmp_path / "elsewhere", target_is_directory=True
    )
    assert case_paths.session_dir(base, "batch", "2026-01-01", "00-00-00") is None


def test_session_and_job_dirs_under_the_base(tmp_path: Path) -> None:
    assert case_paths.session_dir(tmp_path, "multirun", "2026-01-01", "00-00-00") == (
        tmp_path / "multirun" / "2026-01-01" / "00-00-00"
    )
    assert case_paths.session_dir(tmp_path, "single", "2026-01-01", "12:00:00") == (
        tmp_path / "outputs" / "2026-01-01" / "12:00:00"
    )
    assert case_paths.job_dir(tmp_path, "2026-01-01", "00-00-00", 3) == (
        tmp_path / "multirun" / "2026-01-01" / "00-00-00" / "3"
    )
    assert case_paths.job_dir(tmp_path, "2026-01-01", "00-00-00", -1) is None
    assert case_paths.job_dir(tmp_path, "..", "00-00-00", 0) is None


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


def test_job_indices_are_the_numbered_directories_in_number_order(
    tmp_path: Path,
) -> None:
    for name in ("10", "2", "0", "abc", "٣", ".hydra"):
        (tmp_path / name).mkdir()
    (tmp_path / "3").write_text("not a directory")
    assert case_paths._job_indices(tmp_path, "multirun") == [0, 2, 10]
    # A single run's one case, once its directory holds one (#2667).
    assert case_paths._job_indices(tmp_path, "single") == []
    (tmp_path / "Cut.trajectory.jsonl").write_text("")
    assert case_paths._job_indices(tmp_path, "single") == [0]


def test_a_job_symlinked_out_of_the_session_is_no_job(tmp_path: Path) -> None:
    """Only the jobs job_dir() opens (#2667)."""
    session = tmp_path / "session"
    (session / "0").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    (session / "1").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    assert case_paths._job_indices(session, "multirun") == [0]
    assert case_paths._job_of(session, session / "1") is None
    assert case_paths._job_of(session, session / "0") == 0


def test_a_session_directory_it_cannot_read_has_no_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#2183: another user's directory (mode 0700) is no case, not a 500.
    ``iterdir`` is made to raise, as chmod does nothing for root."""
    (tmp_path / "0").mkdir()

    def iterdir(self: Path) -> list[Path]:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert case_paths._job_indices(tmp_path, "multirun") == []


def test_override_label_is_the_first_scenario_override() -> None:
    label = case_paths._override_label
    assert label(["a=1", "scenario=x=y", "scenario=z"]) == "x=y"
    assert label(["+scenario=x", "a=1"]) is None
    assert label([]) is None


def test_session_order_numbers_sessions_of_the_same_second() -> None:
    """#1845: ``reserve_timestamped_dir``'s ``{time}-{n}`` sort by n, after
    the bare time and before the next second."""
    times = [
        "12-00-01",
        "12-00-00-10",
        "12-00-00-2",
        "12-00-00",
        "12-00-00-9",
        "12-00-00-1",
        "11-59-59-3",
    ]
    assert sorted(times, key=case_paths.session_order) == [
        "11-59-59-3",
        "12-00-00",
        "12-00-00-1",
        "12-00-00-2",
        "12-00-00-9",
        "12-00-00-10",
        "12-00-01",
    ]
    assert case_paths.session_order("12-00-00-10") == ("12-00-00", 10)
    # The time's own fields are no number: 12-00-01 is not 12-00 numbered 1.
    assert case_paths.session_order("12-00-01") == ("12-00-01", 0)
    assert case_paths.session_order("custom") == ("custom", 0)


@pytest.mark.parametrize(
    ("overrides", "label", "expected"),
    [
        ([], "cut_in", ["scenario=cut_in"]),
        (["a=1"], "cut_in#2", ["scenario=cut_in", "a=1"]),
        (["scenario=x", "a=1"], "cut_in", ["scenario=x", "a=1"]),
        (["a=1"], "", ["a=1"]),
        ([], "cut_in#", ["scenario=cut_in#"]),
        ([], "#3", ["scenario=#3"]),
        ([], "cut_in#x", ["scenario=cut_in#x"]),
        # A non-ASCII digit is no case number.
        ([], "cut_in#٣", ["scenario=cut_in#٣"]),
    ],
)
def test_scenario_overrides_adds_the_scenario_a_batch_label_names(
    overrides: list[str], label: str, expected: list[str]
) -> None:
    # #2354: the core of ui.scanner._entry_overrides(), checked here.
    assert case_paths.scenario_overrides(overrides, label) == expected


def _old_session_of(batch_dir: str | None, base: Path) -> str | None:
    """ui.app._session_of() as it was before #2386, with *base* for its
    ``_base_path()``."""
    if not batch_dir:
        return None
    try:
        rel = Path(batch_dir).resolve().relative_to(base.resolve() / "outputs")
    except ValueError:
        return None
    parts = rel.parts
    return f"/session/batch/{parts[0]}/{parts[1]}" if len(parts) == 2 else None


def test_a_batch_s_session_page_is_as_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import random  # noqa: PLC0415

    from autoware_carla_scenario.ui import app as app_module  # noqa: PLC0415

    base = tmp_path / "base"
    (base / "outputs" / "2026-01-01" / "10-00-00").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    (base / "outputs" / "link").symlink_to(tmp_path / "elsewhere")
    monkeypatch.setattr(app_module, "BASE_PATH", base)
    rng = random.Random(2386)
    pieces = ("outputs", "2026-01-01", "10-00-00", "..", ".", "x", "", "link", "ü")
    dirs: list[str | None] = [None, "", str(base), str(base / "outputs")]
    for _ in range(500):
        tail = "/".join(rng.choice(pieces) for _ in range(rng.randrange(0, 5)))
        root = rng.choice([str(base), str(base / "outputs"), str(tmp_path), "rel"])
        dirs.append(f"{root}/{tail}" if tail else root)
    for batch_dir in dirs:
        expected = _old_session_of(batch_dir, base)
        assert app_module._session_of(batch_dir) == expected, batch_dir
        if batch_dir:
            assert case_paths.batch_session_url(batch_dir, base) == expected
    assert (
        app_module._session_of(str(base / "outputs" / "2026-01-01" / "10-00-00"))
        == "/session/batch/2026-01-01/10-00-00"
    )


def test_a_batch_under_a_linked_outputs_has_its_session_page(tmp_path: Path) -> None:
    """outputs/ a link, as session_dir() takes it (#3203)."""
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "2026-01-01" / "10-00-00").mkdir(parents=True)
    base = tmp_path / "base"
    base.mkdir()
    (base / "outputs").symlink_to(elsewhere)
    batch_dir = str(base / "outputs" / "2026-01-01" / "10-00-00")
    assert (
        case_paths.batch_session_url(batch_dir, base)
        == "/session/batch/2026-01-01/10-00-00"
    )


def test_a_component_with_a_trailing_newline_is_unsafe() -> None:
    """``$`` matched before a final newline (#2414)."""
    assert case_paths._safe("10-00-00")
    assert not case_paths._safe("10-00-00\n")
