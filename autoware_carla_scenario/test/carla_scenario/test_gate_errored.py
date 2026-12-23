"""The bytes of a given-up job's marker (``gate.errored``, ``case_errored.json``).

Pins, byte for byte, what write_case_errored() and write_case_unfinished()
write: the members in order, indented by two, non-ASCII text as it is, no
newline at the end, and the ``unfinished`` member only on the marker a job is
given before an attempt; and what they raise, and leave behind, for what JSON
or UTF-8 cannot hold.
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from typing import Any, Callable

import pytest

from autoware_carla_scenario.gate import errored
from autoware_carla_scenario.gate.errored import (
    CASE_ERRORED,
    CASE_ERRORED_SCHEMA,
    UNFINISHED_REASON,
    find_case_errored,
    marker_mtime,
    marker_since,
    read_case_errored,
    write_case_errored,
    write_case_unfinished,
    written_since,
)


def _expected(
    overrides: Any,
    exit_code: Any,
    attempts: Any,
    reason: Any,
    unfinished: Any = False,
    since: Any = None,
) -> str:
    """What the marker held when it was written as one dict."""
    data: dict[str, Any] = {
        "schema": CASE_ERRORED_SCHEMA,
        "overrides": list(overrides),
        "exit_code": exit_code,
        "attempts": attempts,
        "reason": reason,
    }
    if unfinished:
        data["unfinished"] = True
    if since is not None:
        data["since"] = since
    return json.dumps(data, indent=2, ensure_ascii=False)


@pytest.mark.usefixtures("umask_022")
def test_the_marker_of_a_job_given_up_byte_for_byte(tmp_path: Path) -> None:
    path = write_case_errored(
        tmp_path / "job" / "3",
        overrides=["+case=3", "scenario.speed=1.5"],
        exit_code=-9,
        attempts=2,
        reason="exit code -9",
    )
    assert path == tmp_path / "job" / "3" / CASE_ERRORED
    assert path.read_bytes() == (
        b"{\n"
        b'  "schema": "autoware_carla_scenario.case_errored/1",\n'
        b'  "overrides": [\n'
        b'    "+case=3",\n'
        b'    "scenario.speed=1.5"\n'
        b"  ],\n"
        b'  "exit_code": -9,\n'
        b'  "attempts": 2,\n'
        b'  "reason": "exit code -9"\n'
        b"}"
    )
    assert stat.S_IMODE(path.stat().st_mode) == 0o644
    assert [p.name for p in path.parent.iterdir()] == [CASE_ERRORED]


def test_the_unfinished_marker_byte_for_byte(tmp_path: Path) -> None:
    path = write_case_unfinished(tmp_path, overrides=[], attempt=1)
    assert (
        path.read_bytes()
        == (
            "{\n"
            '  "schema": "autoware_carla_scenario.case_errored/1",\n'
            '  "overrides": [],\n'
            '  "exit_code": null,\n'
            '  "attempts": 1,\n'
            f'  "reason": "{UNFINISHED_REASON}",\n'
            '  "unfinished": true\n'
            "}"
        ).encode()
    )


def test_a_marker_replaces_the_one_there(tmp_path: Path) -> None:
    write_case_unfinished(tmp_path, overrides=["a"], attempt=1)
    path = write_case_errored(
        tmp_path, overrides=["a"], exit_code=None, attempts=1, reason="timed out"
    )
    assert '"unfinished"' not in path.read_text(encoding="utf-8")


def test_a_given_up_marker_keeps_when_its_attempt_started(tmp_path: Path) -> None:
    # The marker of a job given up that replaces the unfinished one keeps that
    # one's modification time, the attempt's start (#2416).
    unfinished = write_case_unfinished(tmp_path, overrides=["a"], attempt=1)
    os.utime(unfinished, (1000.5, 1000.5))
    path = write_case_errored(
        tmp_path, overrides=["a"], exit_code=None, attempts=1, reason="timed out"
    )
    assert path.read_text(encoding="utf-8") == _expected(
        ["a"], None, 1, "timed out", since=1000.5
    )
    assert marker_since(path) == 1000.5
    # One that replaces a marker of a job given up, or none, has no "since":
    # it is dated itself.
    again = write_case_errored(
        tmp_path, overrides=["a"], exit_code=1, attempts=2, reason="x"
    )
    assert again.read_text(encoding="utf-8") == _expected(["a"], 1, 2, "x")
    assert marker_since(again) == again.stat().st_mtime
    # Nor does the unfinished marker itself.
    unfinished = write_case_unfinished(tmp_path, overrides=["a"], attempt=2)
    assert '"since"' not in unfinished.read_text(encoding="utf-8")


def test_a_marker_given_a_since_writes_it(tmp_path: Path) -> None:
    # #4079: the marker of a job given up, written again over the unfinished
    # marker of a later job in a directory they share, takes the "since" it
    # is given, not that later job's attempt's start.
    unfinished = write_case_unfinished(tmp_path, overrides=["b"], attempt=1)
    os.utime(unfinished, (1000.5, 1000.5))
    path = write_case_errored(
        tmp_path,
        overrides=["a"],
        exit_code=1,
        attempts=1,
        reason="exit code 1",
        since=2000.25,
    )
    assert path.read_text(encoding="utf-8") == _expected(
        ["a"], 1, 1, "exit code 1", since=2000.25
    )
    assert marker_since(path) == 2000.25
    # Never on the unfinished marker.
    again = write_case_errored(
        tmp_path,
        overrides=["a"],
        exit_code=None,
        attempts=1,
        reason=UNFINISHED_REASON,
        unfinished=True,
        since=2000.25,
    )
    assert '"since"' not in again.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("since", "expected"),
    [(5, 5.0), (5.5, 5.5), (True, None), ("5", None), (None, None), (10**400, None)],
)
def test_marker_since_reads_only_a_number(
    tmp_path: Path, since: Any, expected: Any
) -> None:
    marker = tmp_path / CASE_ERRORED
    marker.write_text(json.dumps({"since": since}), encoding="utf-8")
    os.utime(marker, (7.0, 7.0))
    assert marker_since(marker) == (7.0 if expected is None else expected)
    marker.write_text("not json", encoding="utf-8")
    os.utime(marker, (7.0, 7.0))
    assert marker_since(marker) == 7.0
    assert marker_since(tmp_path / "missing") is None


def test_written_since(tmp_path: Path) -> None:
    path = tmp_path / "x"
    path.write_text("", encoding="utf-8")
    os.utime(path, (10.0, 10.0))
    assert written_since(path, 10.0) and written_since(path, 9.0)
    assert not written_since(path, 10.5)
    assert not written_since(tmp_path / "missing", 0.0)
    assert not written_since(tmp_path, 0.0)


_ODD_TEXT = [
    "",
    "日本語のオーバーライド",
    'quote " backslash \\ slash /',
    "control \x00\x01\x1f\x7f tab\t newline\n return\r",
    "   separators",
    "emoji \U0001f697",
    "  spaces  ",
    "{}[],:",
]


@pytest.mark.parametrize(
    ("overrides", "exit_code", "attempts", "reason", "unfinished"),
    [
        ([], None, 0, "", False),
        ([], 0, 1, "x", True),
        (_ODD_TEXT, 1, 3, "理由: 終了コード 1", False),
        (_ODD_TEXT, None, 1, _ODD_TEXT[3], True),
        (["+case=1"], 2**80, 2**70, "huge", False),
        (["+case=1"], -(2**80), -1, "negative", False),
        (("tuple", "of", "overrides"), 1, 1, "a tuple", False),
        (iter(["an", "iterator"]), 1, 1, "an iterator", False),
        ("ab", 1, 1, "a str is its characters", False),
        # Values of other types than the signature's, as a caller may pass.
        ([1, 2.5, None, True, ["nested", {"k": "v"}]], True, 1.5, None, 1),
        (["x"], 1.0, float("nan"), float("inf"), "truthy"),
        (["x"], -0.0, float("-inf"), {"a": [1, {"b": None}]}, 0),
        (["x"], 1, 1, "falsy unfinished", ""),
        (["x"], 1, 1, "falsy unfinished", []),
    ],
    ids=[
        "empty",
        "unfinished",
        "odd-text",
        "odd-text-unfinished",
        "huge-ints",
        "negative-ints",
        "tuple",
        "iterator",
        "str-overrides",
        "other-types",
        "floats",
        "zeros",
        "empty-str-unfinished",
        "empty-list-unfinished",
    ],
)
def test_the_marker_is_the_json_of_its_members(
    tmp_path: Path,
    overrides: Any,
    exit_code: Any,
    attempts: Any,
    reason: Any,
    unfinished: Any,
) -> None:
    listed = list(overrides)
    again: Any = (
        iter(listed) if not isinstance(overrides, (list, tuple, str)) else overrides
    )
    path = write_case_errored(
        tmp_path,
        overrides=again,
        exit_code=exit_code,
        attempts=attempts,
        reason=reason,
        unfinished=unfinished,
    )
    text = path.read_bytes().decode("utf-8")
    assert text == _expected(listed, exit_code, attempts, reason, unfinished)
    assert not text.endswith("\n")


def test_the_overrides_are_copied_not_held(tmp_path: Path) -> None:
    overrides = ["a"]
    write_case_errored(
        tmp_path, overrides=overrides, exit_code=1, attempts=1, reason="r"
    )
    assert overrides == ["a"]
    assert read_case_errored(tmp_path / CASE_ERRORED) == {
        "schema": CASE_ERRORED_SCHEMA,
        "overrides": ["a"],
        "exit_code": 1,
        "attempts": 1,
        "reason": "r",
    }


@pytest.mark.parametrize(
    ("overrides", "exit_code", "reason", "error", "message"),
    [
        (
            [object()],
            1,
            "r",
            TypeError,
            "Object of type object is not JSON serializable",
        ),
        (
            ["a"],
            {1, 2},
            "r",
            TypeError,
            "Object of type set is not JSON serializable",
        ),
        (
            # The first member JSON cannot hold is the one reported.
            [b"bytes"],
            {1, 2},
            "r",
            TypeError,
            "Object of type bytes is not JSON serializable",
        ),
        (
            ["a"],
            1,
            {(1, 2): "tuple key"},
            TypeError,
            "keys must be str, int, float, bool or None, not tuple",
        ),
    ],
    ids=[
        "object-override",
        "set-exit-code",
        "first-member-reported",
        "tuple-key",
    ],
)
def test_what_json_or_utf8_cannot_hold_raises_and_writes_nothing(
    tmp_path: Path,
    overrides: list[Any],
    exit_code: Any,
    reason: Any,
    error: type[Exception],
    message: str,
) -> None:
    job = tmp_path / "job"
    with pytest.raises(error) as raised:
        write_case_errored(
            job, overrides=overrides, exit_code=exit_code, attempts=1, reason=reason
        )
    assert message in str(raised.value)
    # The directory is made first; no marker and no scratch file is left.
    assert job.is_dir()
    assert list(job.iterdir()) == []


def test_a_lone_surrogate_is_written_as_its_json_escape(tmp_path: Path) -> None:
    """A lone surrogate is JSON, but not UTF-8: it is written as its escape,
    which reads back as the same string, rather than cost the marker
    (#3482)."""
    path = write_case_errored(
        tmp_path, overrides=["\ud800"], exit_code=1, attempts=1, reason="lone \udfff"
    )
    text = path.read_bytes().decode("ascii")
    assert '"\\ud800"' in text
    assert '"reason": "lone \\udfff"' in text
    data = json.loads(text)
    assert data["overrides"] == ["\ud800"]
    assert data["reason"] == "lone \udfff"


def test_a_failed_write_keeps_the_marker_there(tmp_path: Path) -> None:
    before = write_case_unfinished(tmp_path, overrides=["a"], attempt=1).read_bytes()
    with pytest.raises(TypeError):
        write_case_errored(
            tmp_path,
            overrides=[object()],  # type: ignore[list-item]
            exit_code=1,
            attempts=1,
            reason="r",
        )
    assert (tmp_path / CASE_ERRORED).read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == [CASE_ERRORED]


def test_an_override_nested_too_deep_raises_recursion_error(tmp_path: Path) -> None:
    deep: Any = "leaf"
    for _ in range(100_000):
        deep = [deep]
    with pytest.raises(RecursionError):
        write_case_errored(
            tmp_path, overrides=[deep], exit_code=1, attempts=1, reason="r"
        )
    assert list(tmp_path.iterdir()) == []


def test_unfinished_keeps_its_signature() -> None:
    with pytest.raises(TypeError):
        write_case_unfinished(Path("."), ["a"], 1)  # type: ignore[misc]
    with pytest.raises(TypeError):
        write_case_errored(Path("."), ["a"], None, 1, "r")  # type: ignore[misc]


def test_the_exit_code_none_is_null(tmp_path: Path) -> None:
    path = write_case_errored(
        tmp_path, overrides=["a"], exit_code=None, attempts=1, reason="r"
    )
    assert '"exit_code": null,\n' in path.read_text(encoding="utf-8")


# --- a marker that is not a regular file (#3591) -----------------------------


def _opens_recorded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The paths gate.errored opens from now on."""
    opened: list[str] = []
    real_open = os.open

    def recording_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        opened.append(os.fspath(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(errored.os, "open", recording_open)
    return opened


def _given_up(directory: Path, reason: str = "timed out") -> Path:
    return write_case_errored(
        directory, overrides=["a=1"], exit_code=1, attempts=1, reason=reason
    )


def test_a_fifo_marker_counts_and_is_never_opened(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    promptly: Callable[..., Any],
) -> None:
    marker = tmp_path / "sweep" / "0" / CASE_ERRORED
    marker.parent.mkdir(parents=True)
    os.mkfifo(marker)
    os.utime(marker, (1000.0, 1000.0), follow_symlinks=False)
    opened = _opens_recorded(monkeypatch)
    assert promptly(read_case_errored, marker) is None
    assert promptly(marker_since, marker) == 1000.0
    assert promptly(find_case_errored, tmp_path) == [marker]
    assert str(marker) not in opened
    assert stat.S_ISFIFO(os.lstat(marker).st_mode)


def test_a_symlinked_marker_counts_and_is_not_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A symbolic link at the marker's name counts as a marker that cannot be
    read, whatever it names: a regular marker saying its job did not finish
    is not read through it (a result beside it would let the gate pass the
    job), a FIFO is not opened through it, and a dangling one counts too."""
    target = write_case_unfinished(tmp_path / "elsewhere", overrides=[], attempt=1)
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    links = []
    for name, to in (("good", target), ("fifo", fifo), ("dangling", tmp_path / "x")):
        link = tmp_path / "sweep" / name / CASE_ERRORED
        link.parent.mkdir(parents=True)
        link.symlink_to(to)
        links.append(link)
    opened = _opens_recorded(monkeypatch)
    for link in links:
        assert read_case_errored(link) is None
        assert marker_mtime(link) == os.lstat(link).st_mtime
        assert marker_since(link) == os.lstat(link).st_mtime
    assert find_case_errored(tmp_path / "sweep") == sorted(links)
    assert opened == []
    # The marker the link names is read as it is.
    assert read_case_errored(target) is not None


def test_a_marker_that_is_a_directory_counts(tmp_path: Path) -> None:
    marker = tmp_path / "0" / CASE_ERRORED
    marker.mkdir(parents=True)
    assert read_case_errored(marker) is None
    assert marker_since(marker) == os.lstat(marker).st_mtime
    assert find_case_errored(tmp_path) == [marker]


def test_a_regular_marker_is_read_as_before(tmp_path: Path) -> None:
    marker = _given_up(tmp_path / "0")
    data = read_case_errored(marker)
    assert data is not None and data["reason"] == "timed out"
    assert marker_mtime(marker) == marker.stat().st_mtime
    assert find_case_errored(tmp_path) == [marker]
    assert marker_mtime(tmp_path / "1" / CASE_ERRORED) is None


def test_writing_over_a_fifo_marker_replaces_it(
    tmp_path: Path, promptly: Callable[..., Any]
) -> None:
    """The sweeper writes a job's marker over the one there, which it reads
    for when the attempt started: a FIFO there is not opened, and the attempt
    is not dated by it."""
    job = tmp_path / "0"
    job.mkdir()
    os.mkfifo(job / CASE_ERRORED)
    marker = promptly(lambda: write_case_unfinished(job, overrides=["a=1"], attempt=1))
    assert stat.S_ISREG(os.lstat(marker).st_mode)
    os.unlink(marker)
    os.mkfifo(marker)
    marker = promptly(_given_up, job)
    data = read_case_errored(marker)
    assert data is not None and "since" not in data


def test_the_unfinished_marker_carrying_a_job_given_up(tmp_path: Path) -> None:
    # #4079: laid out as json.dumps() lays out the whole object.
    given_up = {
        "overrides": ["+case=1", "x=ü"],
        "exit_code": None,
        "attempts": 2,
        "reason": "timed out after 5s",
    }
    path = write_case_unfinished(
        tmp_path, overrides=["+case=2"], attempt=1, given_up=given_up
    )
    expected = {
        "schema": CASE_ERRORED_SCHEMA,
        "overrides": ["+case=2"],
        "exit_code": None,
        "attempts": 1,
        "reason": UNFINISHED_REASON,
        "unfinished": True,
        "given_up": given_up,
    }
    assert path.read_text(encoding="utf-8") == json.dumps(
        expected, indent=2, ensure_ascii=False
    )
    data = read_case_errored(path)
    assert data is not None and data["given_up"] == given_up
    # The gate reads it as any unfinished marker: dated by itself.
    assert marker_since(path) == path.stat().st_mtime
