"""Where a session's cases are on disk: the stems their files share.

The files one case leaves (:class:`CaseFiles`); the stems of the cases in a
directory, in the order a runner hands them out (:func:`stem_order`), and the
one case of a directory that holds one run, its last, whose result
:func:`last_result_path` finds; what a batch's reads are kept by
(:func:`batch_stamp`) and whether its summary is current; the job index a
multirun job directory's name holds (:func:`job_index`, the one rule every
reader of a multirun session uses); and whether a case's file is its own
(:func:`own_file`: not a symbolic link, which could name a file anywhere).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# A case's trajectory log and its recording are named by
# run_outputs's rule (#1678), as rerun names them; its
# result and coverage file by run_outputs's suffixes too (#1704), and its
# environment (#1713) and ODD archive (#1748).
from ..run_outputs import (
    COVERAGE_SUFFIX,
    ENVIRONMENT_SUFFIX,
    ODD_ARCHIVE_SUFFIX,
    RECORDING_SUFFIX,
    RESULT_SUFFIX,
    TRAJECTORY_SUFFIX,
)

# The plan a lanelet sweep writes of its jobs (#1833): read, never written.

# How a text is shown, its lone surrogates replaced (#2767): the checked
# value_text's, re-exported here.
from ..value_text import display_text

__all__ = [
    "INDEX_DIGITS",
    "MAX_INDEX",
    "CaseFiles",
    "is_index",
    "batch_stamp",
    "display_text",
    "job_index",
    "own_file",
    "last_result_path",
    "stem_order",
]


#: A date or time directory name, or a job index: no separator, no ``..``,
#: and no longer than a file name may be (NAME_MAX), so that a stat of it
#: fails as "not found" rather than with ENAMETOOLONG.
_COMPONENT = re.compile(r"[A-Za-z0-9_.:+-]{1,255}")

#: The most digits a case index has: more is no case, and a longer one makes
#: a file name longer than NAME_MAX (ENAMETOOLONG) or an integer longer than
#: Python converts (#1964).
INDEX_DIGITS = 18
#: The largest case index a batch's records may name.
MAX_INDEX = 999_999_999_999_999_999

_TRAJECTORY = TRAJECTORY_SUFFIX
_RESULT = RESULT_SUFFIX
_COVERAGE = COVERAGE_SUFFIX
_STEM_NUMBER = re.compile(r"^(?P<base>.*?)-(?P<n>\d+)$")


@dataclass(frozen=True)
class CaseFiles:
    """The files of one case: *directory*/*stem* plus each suffix."""

    directory: Path
    stem: str

    def path(self, suffix: str) -> Path:
        return self.directory / f"{self.stem}{suffix}"

    @property
    def trajectory(self) -> Path:
        return self.path(_TRAJECTORY)

    @property
    def result(self) -> Path:
        return self.path(_RESULT)

    @property
    def coverage(self) -> Path:
        return self.path(_COVERAGE)

    @property
    def odd_archive(self) -> Path:
        return self.path(ODD_ARCHIVE_SUFFIX)

    @property
    def environment(self) -> Path:
        return self.path(ENVIRONMENT_SUFFIX)

    @property
    def recording(self) -> Path:
        """The Rerun recording made of the trajectory log (``X.rrd`` beside
        ``X.trajectory.jsonl``, where the converter writes it)."""
        return self.path(RECORDING_SUFFIX)


def _safe(component: str) -> bool:
    return bool(_COMPONENT.fullmatch(component)) and component not in (".", "..")


def is_index(text: str) -> bool:
    """Whether *text* is a case index: ASCII digits (``"²".isdigit()`` is
    true too, and ``int()`` refuses it), no more than :data:`INDEX_DIGITS`."""
    return text.isascii() and text.isdigit() and len(text) <= INDEX_DIGITS


def job_index(name: str) -> Optional[int]:
    """The case index a multirun job directory named *name* holds, or
    ``None`` when it is no job's: ASCII digits (:func:`is_index`), with no
    leading zero (``0`` itself aside). A job's directory is named by its
    index (``str(index)``), so ``01`` is no job:
    it is neither counted nor opened, where it used to be counted as job 1
    and then not found."""
    if not is_index(name) or (len(name) > 1 and name.startswith("0")):
        return None
    return int(name)


def own_file(path: Path) -> bool:
    """Whether *path* is a file of its case's own: a file, and not a symbolic
    link: a link may name any file on the machine (one in an unpacked
    results archive, say), so it is not read as the case's. ``False`` too for a path the system cannot look at (a name
    longer than NAME_MAX, ENAMETOOLONG, which Python before 3.14 raises):
    no file of the case's, rather than an error (#2767)."""
    try:
        return not path.is_symlink() and path.is_file()
    except OSError:
        return False


def stem_order(stem: str) -> tuple[str, int]:
    """Where *stem* comes in the order a runner hands stems out: ``X``, then
    ``X-1``, ``X-2``, ... ``X-10`` (by number, not by text)."""
    match = _STEM_NUMBER.match(stem)
    if match is None:
        return stem, 0
    return match["base"], int(match["n"])


def _stems_in(directory: Path) -> list[str]:
    """Every stem with a result or a trajectory log in *directory*, in
    :func:`stem_order`; a symbolic link of either name is left out."""
    stems: set[str] = set()
    try:
        paths = list(directory.iterdir())
    except OSError:
        return []
    for path in paths:
        name = path.name
        for suffix in (_RESULT, _TRAJECTORY):
            # A symbolic link is no case's file (own_file()).
            if (
                name.endswith(suffix)
                and len(name) > len(suffix)
                and not path.is_symlink()
            ):
                stems.add(name[: -len(suffix)])
    return sorted(stems, key=stem_order)


def _written(directory: Path, stem: str) -> int:
    """When the run of *stem* in *directory* last wrote its result or its
    trajectory log, whichever is newer (ns); ``-1`` when neither is its own
    file. The trajectory log counts too: a run that crashed before writing
    its result is still the newer run (#3671)."""
    newest = -1
    for suffix in (_RESULT, _TRAJECTORY):
        path = directory / f"{stem}{suffix}"
        if own_file(path):
            newest = max(newest, _stat(path)[0])
    return newest


def _last_stem(directory: Path) -> Optional[str]:
    """The stem of the last run in *directory*. Of one scenario class's
    stems, the last in :func:`stem_order` (``X-1`` after ``X``, ``X-10``
    after ``X-2``), which is the newest, since a run takes the first stem no
    earlier run has taken (``scenario_runner._run_file_stem``), whatever the
    files' times say. Across classes (a directory several jobs share) the
    stem order says nothing of which ran last, so of each class's last stem
    the one whose run wrote last (:func:`_written`) is taken, ties going to
    the later in :func:`stem_order` (#3671)."""
    last: dict[str, str] = {}
    for stem in _stems_in(directory):  # a class's later stems come later
        last[stem_order(stem)[0]] = stem
    if not last:
        return None
    return max(
        last.values(), key=lambda stem: (_written(directory, stem), stem_order(stem))
    )


def last_result_path(directory: Path) -> Optional[Path]:
    """The ``_result.json`` of the last run in *directory*
    (:func:`_last_stem`). ``None`` when that run left no result, even if an
    earlier one did: an earlier run's verdict is not the last run's."""
    stem = _last_stem(directory)
    if stem is None:
        return None
    path = directory / f"{stem}{_RESULT}"
    return path if own_file(path) else None


def _only_case(directory: Path) -> CaseFiles | None:
    """The case of a directory that holds one run (a multirun job, a single
    run): its last run (:func:`_last_stem`), the one :func:`last_result_path`
    reads (#2416)."""
    stem = _last_stem(directory)
    return CaseFiles(directory, stem) if stem is not None else None


def _shared_overrides(jobs: list[list[str]]) -> set[str]:
    """The overrides every one of *jobs* (each job's overrides) holds, leaving
    out a job whose overrides could not be read (an empty list); none when no
    job's could (:func:`.cases.session_overrides`)."""
    read = [overrides for overrides in jobs if overrides]
    if not read:
        return set()
    shared = set(read[0])
    for overrides in read[1:]:
        shared &= set(overrides)
    return shared


def _stat(path: Path) -> tuple[int, int]:
    """*path*'s modification time (ns) and size, ``(0, -1)`` when missing."""
    try:
        info = path.stat()
    except OSError:
        return (0, -1)
    return (info.st_mtime_ns, info.st_size)


def batch_stamp(directory: Path) -> tuple[tuple[int, int], ...]:
    """What a batch's entries and case files are read from, cheaply: the
    modification time and size of its ``batch_results.json``, of a SLURM
    batch's manifest and ``collected.json``, and of the directories its
    submissions and case outcomes are written to, and of *directory* itself.

    A few ``stat`` calls, whatever the size of the batch: the launcher writes
    every record by renaming a new file over it (``slurm.manifest.write_json``)
    and a task removes a case's old outcome before it runs it again, so a
    record added, replaced or removed changes its directory's time, and
    with it the stamp.
    """
    slurm = directory / "slurm"
    return tuple(
        [
            _stat(directory / "batch_results.json"),
            _stat(slurm / "manifest.json"),
            _stat(slurm / "collected.json"),
            _stat(slurm / "submissions"),
            _stat(slurm / "results"),
            _stat(directory),
        ]
    )


def _summary_is_current(directory: Path) -> bool:
    """Whether a batch's ``batch_results.json`` is its latest summary: not
    older than a SLURM batch's last submission or case outcome.

    A resubmission (``scenario-slurm resubmit``)
    leaves the summary of the earlier collect in place until its own collect
    rewrites it; until then the summary is stale, and the cases are read from
    what the tasks record (``slurm/results``).  A local batch has no
    ``slurm/``, so its summary is always current.
    """
    slurm = directory / "slurm"
    summary = _stat(directory / "batch_results.json")[0]
    collected = _stat(slurm / "collected.json")
    if collected[1] >= 0:
        # A collect writes the summary, then collected.json.
        summary = min(summary, collected[0])
    latest = max(_stat(slurm / "submissions")[0], _stat(slurm / "results")[0])
    return latest <= summary
