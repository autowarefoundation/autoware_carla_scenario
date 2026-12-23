"""The marker a ``--multirun`` job leaves when it is given up: ``case_errored.json``.

A case that raises, times out or crashes writes no result and so no gate
record (:mod:`.record`).  A batch lists such a case in its own summary
(``batch_results.json``, a SLURM batch's outcomes), but a ``--multirun``
sweep has no summary: its jobs are directories of their own.  So a sweep
writes this marker into the job's directory when it gives a job up for any
reason but a failed verdict -- the lanelet sweeper once every attempt has
failed, ``examples/run.py`` when a case of Hydra's basic sweeper raises --
and ``scenario-gate`` refuses a set of runs holding one
(:func:`~autoware_carla_scenario.gate.evaluate.unrecorded_cases`).

A job is also given the marker before each attempt, saying it did not finish
(``"unfinished": true``, :func:`write_case_unfinished`), and the marker is
removed once the job ends with a verdict, passed or failed, or replaced by
the one saying why it was given up.  So a job whose process died with it --
CARLA segfaulting the sweep, the OOM killer, ``SIGKILL``, a Ctrl-C -- leaves
the marker too (#1833), and a job run again in the same directory
(``hydra.sweep.dir=`` naming it again) decides afresh, and a retry that
passes leaves none.  The marker of a job given up that replaces the one
saying it did not finish keeps when that one was written (``"since"``, the
attempt's start, :func:`marker_since`): a gate record or result in the job's
directory older than that is an earlier run's (#2416).  Its name ends in neither a run output's suffix
(``run_outputs.RUN_SUFFIXES``) nor ``_result.json``: the viewer, the retry's
clean-up and the coverage merge do not take it for a run's file.

Free of heavy imports: the sweeper's parent process writes it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional

from ..nesting import loads_json
from ..atomic_file import write_text_atomically
from ..regular_file import read_regular_text

# A member laid out as in the object json.dumps() writes: batch_report's,
# which lays out a batch's summary the same way.
from ..batch_report import json_member as _member

__all__ = [
    "CASE_ERRORED",
    "CASE_ERRORED_SCHEMA",
    "find_case_errored",
    "marker_mtime",
    "marker_since",
    "read_case_errored",
    "UNFINISHED_REASON",
    "remove_case_errored",
    "unfinished_since",
    "write_case_errored",
    "write_case_unfinished",
    "written_since",
]

#: The marker's file name, in the job's directory.
CASE_ERRORED = "case_errored.json"

#: The format of the marker.
CASE_ERRORED_SCHEMA = "autoware_carla_scenario.case_errored/1"

#: The reason of the marker a job is given before each attempt
#: (:func:`write_case_unfinished`): one left behind says the job's process
#: died before the job ended.
UNFINISHED_REASON = "did not finish (its process died, or the sweep was stopped)"


def write_case_errored(
    directory: Path,
    *,
    overrides: list[str],
    exit_code: Optional[int],
    attempts: int,
    reason: str,
    unfinished: bool = False,
    since: Optional[float] = None,
    given_up: Optional[dict[str, Any]] = None,
) -> Path:
    """Write the marker of a job given up into *directory*, in one rename,
    and return its path.

    *exit_code* is the job's last exit status (``None`` when it timed out or
    has not ended, a negative number for the signal it died of); *reason*
    says why in words.  *unfinished* marks the marker a job is given before
    an attempt (:func:`write_case_unfinished`) with ``"unfinished": true``;
    the others have no such key.  One that replaces such a marker keeps when
    that one was written, the attempt's start, as ``"since"`` (its
    modification time, :func:`marker_since`), so that the run's gate record,
    written before the job was given up, is still the attempt's (#2416).
    A *since* given is written instead (not with *unfinished*): the sweeper
    gives one later than every file in a directory the jobs of a sweep
    share, once a later job there has ended (#4079), as the records that job
    wrote are not the marker's job's, and must not hide it.  *given_up*,
    with *unfinished* only, is written as its ``"given_up"`` member: what the
    marker of an earlier job given up in a directory the jobs of the sweep
    share said (its ``overrides``, ``exit_code``, ``attempts`` and
    ``reason``), which this one replaced as its job started.  The gate reads
    the marker as it reads any unfinished one; a ``--resume-from`` rerun
    reads the member back, so that a sweep killed in that job does not lose
    the earlier job's failure (#4079).
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CASE_ERRORED
    if unfinished:
        since = None
    elif since is None:
        since = unfinished_since(path)
    # The object `json.dumps(..., indent=2, ensure_ascii=False)` writes, a
    # member at a time.  The overrides, the one
    # member that can nest, are laid out with json.dump(), which takes json's
    # encoder written in Python on every version (as write_json does): it
    # raises RecursionError a thousand levels down.  json.dumps() takes the C
    # encoder for indent=2 from Python 3.13 on, which on 3.14 goes as deep as
    # the stack allows, laying out an indent that grows with each level: an
    # override nested a hundred thousand deep took gigabytes before it gave up.
    overrides_chunks = _Chunks()
    json.dump(
        {"overrides": list(overrides)},
        overrides_chunks,
        indent=2,
        ensure_ascii=False,
    )
    members = [
        _member(
            json.dumps({"schema": CASE_ERRORED_SCHEMA}, indent=2, ensure_ascii=False)
        ),
        _member(overrides_chunks.text()),
        _member(json.dumps({"exit_code": exit_code}, indent=2, ensure_ascii=False)),
        _member(json.dumps({"attempts": attempts}, indent=2, ensure_ascii=False)),
        _member(json.dumps({"reason": reason}, indent=2, ensure_ascii=False)),
    ]
    if unfinished:
        members.append(
            _member(json.dumps({"unfinished": True}, indent=2, ensure_ascii=False))
        )
    if since is not None:
        members.append(
            _member(json.dumps({"since": since}, indent=2, ensure_ascii=False))
        )
    if unfinished and given_up is not None:
        # Laid out with json.dump(), as the overrides are.
        given_up_chunks = _Chunks()
        json.dump(
            {"given_up": given_up},
            given_up_chunks,
            indent=2,
            ensure_ascii=False,
        )
        members.append(_member(given_up_chunks.text()))
    # An override that is not UTF-8 (a file name) as its JSON escape (#3482).
    # Whatever is at the marker's own name is replaced, a symbolic link or a
    # FIFO too, not written through: the readers do not follow a link
    # (marker_mtime()), and would date the attempt by the link's own time,
    # older than a gate record an earlier run left (#3591).
    write_text_atomically(
        path,
        "{\n" + ",\n".join(members) + "\n}",
        errors="backslashreplace",
        follow_symlinks=False,
    )
    return path


class _Chunks:
    """What ``json.dump()`` writes to: the chunks it writes, joined by
    :meth:`text`."""

    _parts: list[str]

    def __init__(self) -> None:
        self._parts = list[str]()

    def write(self, chunk: str) -> int:
        self._parts.append(chunk)
        return len(chunk)

    def text(self) -> str:
        return "".join(self._parts)


def write_case_unfinished(
    directory: Path,
    *,
    overrides: list[str],
    attempt: int,
    given_up: Optional[dict[str, Any]] = None,
) -> Path:
    """Write the marker a job is given before its attempt *attempt* (from 1)
    into *directory*, replacing any marker there, and return its path.

    It says the job did not finish (:data:`UNFINISHED_REASON`); the sweep
    removes it once the job ends with a verdict
    (:func:`remove_case_errored`), or replaces it with the marker of a job
    given up.  Left behind, it is the trace of a job whose process died with
    it (#1833).  *given_up*: the ``"given_up"`` member
    (:func:`write_case_errored`).
    """
    return write_case_errored(
        directory,
        overrides=overrides,
        exit_code=None,
        attempts=attempt,
        reason=UNFINISHED_REASON,
        unfinished=True,
        given_up=given_up,
    )


def remove_case_errored(directory: Path) -> bool:
    """Remove the marker from *directory*; whether there was one."""
    path = directory / CASE_ERRORED
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def marker_mtime(path: Path) -> Optional[float]:
    """The modification time of whatever is at *path* (a marker), not
    following a symbolic link; ``None`` when there is nothing there.

    Anything at the marker's name marks its job, a regular file or not: a
    FIFO, a symbolic link (dangling or not) or a directory there is a marker
    that cannot be read (:func:`read_case_errored`), which counts (#3591).
    """
    try:
        return os.lstat(path).st_mtime
    except (OSError, ValueError):  # ValueError: an embedded NUL
        return None


def _marker_text(path: Path) -> str:
    """The text of the marker at *path*, opened only when it is a regular
    file of its own: not a FIFO, whose open() or read() blocks until a
    writer comes, which may be never (#3591), nor a device, nor a symbolic
    link, which may name any file on the machine, and whose target a job
    given up did not write (:func:`~autoware_carla_scenario.regular_file.read_regular_text`).

    Raises:
        OSError: When it is anything else, or cannot be read.
    """
    return read_regular_text(path, follow_symlinks=False)


def read_case_errored(path: Path) -> Optional[dict[str, Any]]:
    """The marker at *path* as a JSON object; ``None`` when it cannot be read
    or is not one (it still marks its job as given up).  Only a regular file
    is opened (:func:`_marker_text`): a marker that is anything else -- a
    FIFO, a symbolic link -- cannot be read, and is never opened (#3591)."""
    try:
        data = loads_json(_marker_text(path))
    except (OSError, RecursionError, ValueError):  # ValueError: not UTF-8 too
        return None
    return data if isinstance(data, dict) else None


def unfinished_since(path: Path) -> Optional[float]:
    """When the marker at *path* was written, if it says its job did not
    finish (``"unfinished": true``); ``None`` when it does not, or cannot be
    read."""
    data = read_case_errored(path)
    if data is None:
        return None
    # `x is True` written as the gate reads it (gate.unrecorded).
    unfinished = data.get("unfinished")
    if not (isinstance(unfinished, bool) and bool(unfinished)):
        return None
    return marker_mtime(path)


def marker_since(marker: Path) -> Optional[float]:
    """When the attempt of the marker at *marker* started: its ``"since"`` (a
    marker of a job given up that replaced the one saying it did not finish,
    :func:`write_case_errored`), else the marker's own modification time;
    ``None`` when that cannot be read either.  A run's file older than this
    is an earlier run's (:func:`written_since`)."""
    data = read_case_errored(marker)
    if data is not None:
        since = data.get("since")
        # A JSON number other than a bool (True is an int): json.dumps()
        # writes a float with its point, but a hand-written one may be whole,
        # or an integer too long for a float, which float() overflows on.
        if not isinstance(since, bool) and (
            isinstance(since, int) or isinstance(since, float)
        ):
            try:
                return float(since)
            except OverflowError:
                pass
    return marker_mtime(marker)


def written_since(path: Path, since: float) -> bool:
    """Whether *path* is a file written no earlier than *since* (a
    modification time, as :func:`marker_since` gives it); ``False`` when it
    cannot be read."""
    try:
        return path.is_file() and path.stat().st_mtime >= since
    except OSError:
        return False


def find_case_errored(path: Path) -> list[Path]:
    """Every marker under the directory *path*, sorted; none for a file.
    Anything at the marker's name is one (:func:`marker_mtime`), a regular
    file or not: one that is not cannot be read, and counts (#3591)."""
    if not path.is_dir():
        return []
    # Walked by hand rather than with rglob: Python 3.10's rglob checks a
    # literal name with exists(), which follows links and so misses a
    # dangling one. Like rglob, this does not descend into linked directories.
    found: list[Path] = []
    for directory, dirnames, filenames in os.walk(path):
        if CASE_ERRORED in dirnames or CASE_ERRORED in filenames:
            marker = Path(directory) / CASE_ERRORED
            if marker_mtime(marker) is not None:
                found.append(marker)
    return sorted(found)
