"""The numbers of a lanelet sweep's case: its timeout and its exit status.

:class:`~autoware_carla_scenario.sweeper.lanelet_constraint_sweeper.LaneletConstraintSweeper`
gives each case a hard timeout, ``sweep.job_timeout_seconds`` in whole
seconds (:func:`whole_job_seconds`), and reads the exit status of a case off
its scenario's verdict (:func:`verdict_exit_code`).  This module is the
numeric half of that: the sweeper reads the setting as YAML gave it, and the
result JSON, and words what it refuses; nothing here needs Hydra.  So are why
a job given up
was given up, in words (:func:`marker_reason`), the case
``--resume-from N`` starts at (:func:`resume_from_env`) and the job
directories no other job of the sweep shares (:func:`owned_dirs`).  The
files a job's directory is cleared of and given are this module's too: an
earlier run's or a failed attempt's outputs (:func:`_remove_earlier_outputs`,
:func:`_remove_run_stems`), an earlier sweep's job this sweep no longer has
(:func:`_remove_unplanned_jobs`), and the marker of a job that did not finish or
was given up (:func:`_write_unfinished_marker`, :func:`_write_marker`,
:func:`_remove_marker`).
"""

from __future__ import annotations

import fnmatch
import logging
import math
import signal
from pathlib import Path
from typing import Any, NamedTuple, Optional

from ..gate.errored import (
    CASE_ERRORED,
    marker_mtime,
    read_case_errored,
    remove_case_errored,
    write_case_errored,
    write_case_unfinished,
)
from ..gate.unrecorded import _has_gate_record_since, _has_result_since
from ..run_outputs import remove_run_outputs, run_output_paths, run_output_stems
from ..run_results.case_paths import job_index

__all__ = [
    "DEFAULT_JOB_TIMEOUT",
    "FAILED_VERDICT_EXIT_CODE",
    "GivenUp",
    "INVALID_VERDICT_EXIT_CODE",
    "MAX_JOB_TIMEOUT",
    "REFUSED_EXIT_CODE",
    "RESUME_FROM_ENV",
    "RESUME_FROM_EXPECTED",
    "VERDICT_FAILED",
    "VERDICT_INVALID",
    "VERDICT_PASSED",
    "carried_given_up",
    "case_overrides",
    "given_up_member",
    "given_up_of",
    "is_marker_of",
    "judged_by_record",
    "leave_given_up",
    "marker_reason",
    "owned_dirs",
    "read_given_up",
    "resume_from_env",
    "verdict_exit_code",
    "whole_job_seconds",
]

# The sweeper's logger: what it logs of a job's directory reads as before
# this was split out of it (as sweeper.isolation's does).
logger = logging.getLogger("autoware_carla_scenario.sweeper.lanelet_constraint_sweeper")

#: Default hard timeout per job (seconds).  Can be overridden via
#: ``sweep.job_timeout_seconds`` in the scenario YAML.
DEFAULT_JOB_TIMEOUT = 120

#: The largest ``sweep.job_timeout_seconds``: ``signal.alarm`` takes a C
#: ``int`` and raises ``OverflowError`` above it (about 68 years).
MAX_JOB_TIMEOUT = 2**31 - 1

#: The exit status of a refused run (docs/usage.md, "Exit Codes").
REFUSED_EXIT_CODE = 2

#: The exit status of a forked case whose scenario ran to a FAILED verdict
#: (its result JSON says ``passed: false``).  Final, as in
#: :class:`~autoware_carla_scenario.scenario_queue.ScenarioQueue`, which
#: retries a run that raised but not one that completed: only a case exiting
#: 1 (it raised, or wrote no result), timing out or dying of a signal is
#: retried (``server.cooldown_max_retries``), and only when its attempt wrote
#: no verdict: a run that wrote its result and died winding down keeps it
#: (#2416).
FAILED_VERDICT_EXIT_CODE = 3

#: The exit status of a forked case whose run an invalid condition ended (its
#: result JSON says ``"verdict": "invalid"``): it did not test its scenario.
#: Final, as a failed verdict is (#4223): not retried, and left out of what
#: the sweep counts, as a glob batch leaves it out (``batch_passed``).
INVALID_VERDICT_EXIT_CODE = 4

#: The verdicts of a run as its result JSON writes them
#: (``conditions.base.VERDICT_*``, not imported: that package imports every
#: condition).
VERDICT_PASSED = "passed"
VERDICT_FAILED = "failed"
VERDICT_INVALID = "invalid"

#: The environment variable ``scenario --resume-from N`` passes the sweeper
#: *N* in (``examples.run.RESUME_FROM_ENV``): Hydra's parser would reject the
#: flag.
RESUME_FROM_ENV = "SWEEP_RESUME_FROM"

#: What ``sweep.resume_from`` and :data:`RESUME_FROM_ENV` must be, as the
#: message refusing either says it.
RESUME_FROM_EXPECTED = (
    "a whole number of at least 1 (the 1-indexed case to start at; "
    "0 or unset for none)"
)


def whole_job_seconds(seconds: float) -> Optional[int]:
    """*seconds* as the whole number of seconds a job's timeout is, or
    ``None`` when it is not one from 0 (no timeout) to
    :data:`MAX_JOB_TIMEOUT`.

    A case is stopped by ``signal.alarm``, which counts whole seconds, so a
    fraction is refused rather than truncated (``0.5`` would become 0, no
    timeout at all), and so are a negative, NaN or infinite value, rather
    than silently disabling the timeout, and one above
    :data:`MAX_JOB_TIMEOUT`, which ``signal.alarm`` cannot take.
    """
    if not math.isfinite(seconds):
        return None
    if not 0.0 <= seconds <= float(MAX_JOB_TIMEOUT):
        return None
    if seconds != math.floor(seconds):
        return None
    return int(seconds)


def verdict_exit_code(verdict: Optional[str]) -> int:
    """The exit status of a case that completed, by the verdict of the result
    JSON it wrote (``passed``, ``failed`` or ``invalid``, as the sweeper's
    ``_read_verdict`` reads it): 0 when it passed,
    :data:`FAILED_VERDICT_EXIT_CODE` when it failed,
    :data:`INVALID_VERDICT_EXIT_CODE` when an invalid condition ended it, and
    1 when it wrote no readable result (``None``), which is retried as a run
    that raised is."""
    if verdict is None:
        return 1
    if verdict == VERDICT_INVALID:
        return INVALID_VERDICT_EXIT_CODE
    return 0 if verdict == VERDICT_PASSED else FAILED_VERDICT_EXIT_CODE


def marker_reason(exit_code: Optional[int], timeout: Optional[int] = None) -> str:
    """Why a job was given up, in words, from its last exit status."""
    if exit_code is None:
        return "timed out" if not timeout else f"timed out after {timeout}s"
    if exit_code < 0:
        try:
            name = signal.Signals(-exit_code).name
        except ValueError:
            name = f"signal {-exit_code}"
        return f"crashed ({name})"
    if exit_code == REFUSED_EXIT_CODE:
        return f"refused (exit code {exit_code})"
    return f"exit code {exit_code}"


def resume_from_env(env_value: Optional[str], from_config: int) -> int:
    """The 1-based case the sweep starts at, given :data:`RESUME_FROM_ENV`
    (*env_value*: ``--resume-from N``, or the variable set by hand) and
    *from_config*, ``sweep.resume_from`` already checked (0 when unset).

    The variable, when set to a whole number of at least 1, wins; an empty
    or unset variable, or ``0``, leaves *from_config*.

    Raises:
        ValueError: Naming the variable, when it is not a whole number of at
            least 0 (a sign, a fraction, an exponent or a non-ASCII digit).
    """
    text = (env_value or "").strip()
    if not text:
        return from_config
    if not (text.isascii() and text.isdigit()):
        # No sign, fraction, exponent or non-ASCII digit.
        raise ValueError(
            f"{RESUME_FROM_ENV} must be {RESUME_FROM_EXPECTED}, got {text!r}"
        )
    from_env = int(text)
    return from_env if from_env >= 1 else from_config


def owned_dirs(
    job_dirs: list[Optional[tuple[Path, Optional[str]]]],
    skipped: list[Optional[tuple[Path, Path, Optional[str]]]],
) -> set[Path]:
    """The directories of *job_dirs* (the jobs a sweep runs) that no other
    job of the sweep maps to, *skipped* (those a ``--resume-from`` skips,
    as ``LaneletConstraintSweeper._job_paths`` gives them) included.
    None at all when the directory of a job cannot be told: it may be any."""
    counts: dict[Path, int] = {}
    for job_dir in job_dirs:
        if job_dir is None:
            return set()
        counts[job_dir[0]] = counts.get(job_dir[0], 0) + 1
    for paths in skipped:
        if paths is None:
            return set()
        counts[paths[1]] = counts.get(paths[1], 0) + 1
    return {directory for directory, count in counts.items() if count == 1}


#: The logs that services a run starts write into its directory under names
#: of their own, which :func:`..run_outputs.run_output_stems` reads as the
#: CARLA recorder log of a run (``X.log``): a containerised backend's
#: (``backend_<name>.log``, appended to, or a SLURM task's or a local job's
#: ``backend_<name>-<id>.log``), Autoware's (``autoware-<n>-<name>.log``
#: or, in a batch, ``autoware-<stem>.log``, ``autoware-build-<host>_<pid>.log``,
#: ``autoware-deps-<host>_<pid>.log``) and the viewer runner's.
#: An earlier sweep's are not a run of the job, and stay.
_SERVICE_LOGS: tuple[str, ...] = (
    "backend_*.log",
    "autoware-*.log",
    "raw_output.log",
    "run.log",
)


def _is_service_log(directory: Path, stem: str) -> bool:
    """Whether all a run named *stem* has in *directory* is a log one of
    :data:`_SERVICE_LOGS` names: a service's log, not a run."""
    found = [path for path in run_output_paths(directory, stem) if path.exists()]
    return (
        len(found) == 1
        and found[0].name == f"{stem}.log"
        and any(
            fnmatch.fnmatchcase(found[0].name, pattern) for pattern in _SERVICE_LOGS
        )
    )


def _remove_earlier_outputs(job_dir: tuple[Path, str | None], label: str) -> None:
    """Remove the run outputs an earlier sweep left in *job_dir* (its
    directory and Hydra's job log), before the job's first attempt in this
    sweep: every stem :func:`..run_outputs.run_output_stems` finds there,
    with :func:`..run_outputs.remove_run_outputs`, as a retry removes the
    failed attempt's (#1956).  Hydra's job log, its ``.hydra`` directory, the
    job's marker (``case_errored.json``, replaced as the attempt starts), the
    logs of the services runs start (:data:`_SERVICE_LOGS`) and any other
    file that is not a run's output are left alone.  Logged, never
    raised, when one cannot be removed: the job runs anyway, under the next
    free stem."""
    _remove_run_stems(
        job_dir, label, "earlier run", ": the job runs again and replaces it."
    )


def _remove_run_stems(
    job_dir: tuple[Path, str | None],
    label: str,
    what: str,
    why: str,
    *,
    exclude: Optional[set[str]] = None,
) -> None:
    """Remove every run in *job_dir* (its directory and Hydra's job log) but
    those of *exclude* (none when ``None``) and the services' logs (:func:`_is_service_log`),
    with :func:`..run_outputs.remove_run_outputs`: the earlier sweep's
    (:func:`_remove_earlier_outputs`) or a failed attempt's, before its
    retry (#1373).  Each is logged as ``[<label>] Removing the outputs of
    the <what> <stem> in <directory><why>``; one that cannot be removed is
    logged, never raised (#2070)."""
    directory, job_log = job_dir
    skipped = set[str]() if exclude is None else exclude
    for stem in sorted(run_output_stems(directory, job_log) - skipped):
        if _is_service_log(directory, stem):
            continue
        logger.info(
            "[%s] Removing the outputs of the %s %s in %s%s",
            label,
            what,
            stem,
            directory,
            why,
        )
        try:
            remove_run_outputs(directory, stem)
        except OSError as exc:
            logger.warning(
                "Cannot remove the outputs of the %s %s in %s (%s).",
                what,
                stem,
                directory,
                exc,
            )


#: What Hydra writes into a job's directory besides its job log: the
#: ``.hydra`` directory and the job's configs in it.
_HYDRA_DIR = ".hydra"
_HYDRA_FILES: tuple[str, ...] = ("config.yaml", "hydra.yaml", "overrides.yaml")


def _remove_unplanned_jobs(
    planned: list[Optional[tuple[Path, Path, Optional[str]]]],
    skipped: list[Optional[tuple[Path, Path, Optional[str]]]],
) -> None:
    """Remove the numbered job directories (``<sweep dir>/<n>``) an earlier
    sweep left in the sweep directories of *planned* (the jobs a sweep runs)
    that are no job of this sweep, *skipped* (those a ``--resume-from``
    skips) included, as ``LaneletConstraintSweeper._job_paths`` gives them
    (#3427).  A rerun into the same ``hydra.sweep.dir`` that expands to
    fewer jobs would otherwise leave the earlier sweep's jobs past its last
    one, with their gate records, results and coverage files, for
    ``scenario-gate``, the coverage merge and the viewer to read as runs of
    this sweep: its plan no longer lists them (#3146), so they are not part
    of it.

    Each loses what :func:`_remove_unplanned_job` removes.  Only when every
    job of the sweep, skipped or run, has the directory named by its own job
    number in its sweep directory (``<sweep dir>/<n>``, the default
    ``hydra.sweep.subdir``): the jobs are numbered from 0, *skipped* first,
    then *planned*, as Hydra numbers them.  Under any other layout (a
    numeric ``hydra.sweep.subdir`` such as ``${now:%H%M%S}`` included) a
    numbered directory may be an earlier run of this sweep's own, and
    nothing is removed; nothing either when the directory of a job cannot
    be told: it may be any of them."""
    jobs: dict[Path, set[Path]] = {}
    job_logs: dict[Path, Optional[str]] = {}
    for number, paths in enumerate(skipped + planned):
        if paths is None or paths[1] != paths[0] / str(number):
            return
        jobs.setdefault(paths[0], set()).add(paths[1])
        job_logs.setdefault(paths[0], paths[2])
    for sweep_dir, dirs in jobs.items():
        try:
            entries = sorted(sweep_dir.iterdir())
        except OSError:
            continue
        for entry in entries:
            if (
                job_index(entry.name) is None
                or entry in dirs
                or entry.is_symlink()
                or not entry.is_dir()
            ):
                continue
            _remove_unplanned_job(entry, job_logs[sweep_dir])


def _remove_unplanned_job(directory: Path, job_log: Optional[str]) -> None:
    """Remove what an earlier sweep's job left in *directory*, a job
    directory this sweep has no job in (:func:`_remove_unplanned_jobs`):
    its runs' outputs (with :func:`..run_outputs.remove_run_outputs`, as
    :func:`_remove_earlier_outputs` does), then its marker
    (``case_errored.json``), the logs of the services its runs started
    (:data:`_SERVICE_LOGS`), Hydra's job log (*job_log*) and Hydra's
    ``.hydra`` configs, then the directory itself, so that the viewer does
    not list it as a job of the sweep.  Any other file is left alone, and
    with it the directory.  Logged, never raised, when something cannot be
    removed."""
    _remove_run_stems(
        (directory, job_log),
        "sweep plan",
        "earlier sweep's run",
        ": this sweep has no job there.",
    )
    # After the outputs: a sweep killed in between leaves the marker, which
    # refuses the sweep, rather than a record judged as this sweep's run.
    _remove_marker(directory)
    try:
        names = sorted(path.name for path in directory.iterdir())
    except OSError:
        names = []
    files = [
        name
        for name in names
        if name == job_log
        or any(fnmatch.fnmatchcase(name, pattern) for pattern in _SERVICE_LOGS)
    ]
    paths = [directory / name for name in files]
    hydra_dir = directory / _HYDRA_DIR
    if hydra_dir.is_dir() and not hydra_dir.is_symlink():
        paths.extend(hydra_dir / name for name in _HYDRA_FILES)
    for path in paths:
        if path.is_dir() and not path.is_symlink():
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Cannot remove %s (%s).", path, exc)
    for empty in (hydra_dir, directory):
        if empty.is_symlink() or not empty.is_dir():
            continue
        try:
            empty.rmdir()
        except OSError:
            logger.warning(
                "Kept %s: it holds files that are no run's output; it reads as "
                "a job without a result.",
                directory,
            )
            return
    logger.info("Removed %s: this sweep has no job there.", directory)


def _remove_marker(directory: Path) -> None:
    """Remove the marker (``case_errored.json``) of a job that ended with a
    verdict from *directory*; logged, never raised, when it cannot be."""
    try:
        remove_case_errored(directory)
    except OSError as exc:
        logger.warning("Cannot remove the error marker in %s (%s).", directory, exc)


def _write_unfinished_marker(
    job_dir: tuple[Path, str | None] | None,
    batch: tuple[str, ...],
    attempt: int,
    given_up: Optional[GivenUp] = None,
) -> Optional[float]:
    """Give a job the marker saying it did not finish
    (:func:`..gate.errored.write_case_unfinished`) before its attempt
    *attempt* (from 1), and return when it was written (its modification
    time): what the attempt writes is no older (#2416).  Logged, never
    raised, when it cannot be, and ``None``; ``None`` too when the job's
    directory is not known (the sweeper's
    ``LaneletConstraintSweeper._job_paths`` logged why).  *given_up*: the
    earlier job given up in a directory the jobs share, which the marker
    carries (its ``"given_up"`` member, #4079)."""
    if job_dir is None:
        return None
    try:
        marker = write_case_unfinished(
            job_dir[0],
            overrides=list(batch),
            attempt=attempt,
            given_up=None if given_up is None else given_up_member(given_up),
        )
        # As the gate and difftest read the marker's time (#3591).
        return marker_mtime(marker)
    except OSError as exc:
        logger.warning(
            "Cannot write the unfinished-job marker in %s (%s).", job_dir[0], exc
        )
        return None


def _write_marker(
    job_dir: tuple[Path, str | None] | None,
    batch: tuple[str, ...],
    exit_code: int | None,
    attempts: int,
    timeout: int | None = None,
) -> None:
    """Leave the marker of a job given up (``case_errored.json``,
    :mod:`..gate.errored`) in its directory; logged, never raised, when it
    cannot be, or the directory is not known."""
    if job_dir is None:
        logger.warning(
            "Cannot tell the output directory of the job given up for "
            "overrides %s; it leaves no error marker, and scenario-gate will "
            "not see it.",
            batch,
        )
        return
    try:
        write_case_errored(
            job_dir[0],
            overrides=list(batch),
            exit_code=exit_code,
            attempts=attempts,
            reason=marker_reason(exit_code, timeout),
        )
    except OSError as exc:
        logger.warning("Cannot write the error marker in %s (%s).", job_dir[0], exc)


class GivenUp(NamedTuple):
    """What the marker of a job given up says, as the sweeper writes it again
    in a directory the jobs of a sweep share (#4079)."""

    overrides: list[str]
    exit_code: Optional[int]
    attempts: int
    reason: str


def given_up_of(
    batch: tuple[str, ...], exit_code: int | None, attempts: int, timeout: int | None
) -> GivenUp:
    """What the marker :func:`_write_marker` writes for a job says."""
    return GivenUp(list(batch), exit_code, attempts, marker_reason(exit_code, timeout))


def given_up_member(given_up: GivenUp) -> dict[str, Any]:
    """*given_up* as the ``"given_up"`` member of an unfinished marker
    (:func:`..gate.errored.write_case_errored`)."""
    overrides, exit_code, attempts, reason = given_up
    return {
        "overrides": list(overrides),
        "exit_code": exit_code,
        "attempts": attempts,
        "reason": reason,
    }


def read_given_up(directory: Path) -> Optional[GivenUp]:
    """What the marker of a job given up in *directory* says, read as the
    gate reads it (:func:`..gate.errored.read_case_errored`); ``None`` when
    there is none or it cannot be read, or the gate does not count it
    (:func:`counted_by_gate`): its job is judged by its record.  Of a marker
    saying its job did not finish (``"unfinished": true``), its
    ``"given_up"`` member, the earlier job given up in a directory the jobs
    share whose marker it replaced, as that came first; else the marker
    itself, which says its job did not finish (#4079).  A member of the
    wrong type reads as none of it (no overrides, no exit code, no attempts,
    no reason)."""
    data = read_case_errored(directory / CASE_ERRORED)
    if data is None:
        return None
    nested = _carried(data)
    if nested is not None:
        return nested
    if not counted_by_gate(directory):
        return None
    return _given_up_from(data)


def carried_given_up(directory: Path) -> Optional[GivenUp]:
    """The ``"given_up"`` member of the unfinished marker in *directory*:
    the earlier job given up there whose marker it replaced (#4079); ``None``
    when the marker is no such one."""
    data = read_case_errored(directory / CASE_ERRORED)
    return None if data is None else _carried(data)


def _carried(data: dict[str, Any]) -> Optional[GivenUp]:
    """The ``"given_up"`` member of the unfinished marker *data*, if any.
    Only written for a job judged by no record (the sweeper's given_up)."""
    nested = data.get("given_up") if data.get("unfinished") is True else None
    return _given_up_from(nested) if isinstance(nested, dict) else None


def _given_up_from(data: dict[str, Any]) -> GivenUp:
    """*data*, a marker or its ``"given_up"`` member, as a :class:`GivenUp`."""
    overrides = data.get("overrides")
    listed: list[str] = []
    if isinstance(overrides, list):
        listed = [str(o) for o in overrides]
    code = data.get("exit_code")
    exit_code: Optional[int] = None
    if isinstance(code, int) and not isinstance(code, bool):
        exit_code = int(code)
    count = data.get("attempts")
    attempts = 0
    if isinstance(count, int) and not isinstance(count, bool):
        attempts = int(count)
    text = data.get("reason")
    reason = str(text) if isinstance(text, str) else ""
    return GivenUp(listed, exit_code, attempts, reason)


def counted_by_gate(directory: Path) -> bool:
    """Whether the gate counts the marker in *directory*: its job wrote no
    gate record since its attempt started (:func:`judged_by_record`), nor,
    for one saying it did not finish, a result since the marker (#1840) --
    as :func:`..gate.unrecorded._errored_jobs` reads it."""
    if judged_by_record(directory):
        return False
    marker = directory / CASE_ERRORED
    data = read_case_errored(marker)
    unfinished = data is not None and data.get("unfinished") is True
    return not (unfinished and _has_result_since(marker))


def judged_by_record(directory: Path) -> bool:
    """Whether the job whose marker is in *directory* wrote a gate record
    since its attempt started, as the gate reads it: the gate judges that
    record, not the marker (#2416)."""
    return _has_gate_record_since(directory / CASE_ERRORED)


def case_overrides(batch: tuple[str, ...], arguments: list[str]) -> list[str]:
    """The overrides of the case *batch* runs: without the run's own
    *arguments*, which ``expand_sweep`` appends to every case."""
    cut = len(batch) - len(arguments)
    if arguments and (cut < 0 or list(batch[cut:]) != list(arguments)):
        # Defensive: expand_sweep always appends them.
        return list(batch)
    return list(batch[:cut])


def is_marker_of(
    overrides: list[str], skipped: list[list[str]], run: list[list[str]]
) -> bool:
    """Whether a marker with *overrides* is that of a job a ``--resume-from``
    rerun skips (its case overrides among *skipped*) and could be none of a
    job it runs (among *run*), #4079.  The case's overrides lead the
    marker's; the run's own arguments that follow may differ between runs."""

    def leads(case: list[str]) -> bool:
        return overrides[: len(case)] == case

    return any(leads(case) for case in skipped) and not any(leads(case) for case in run)


def _after_newest(directory: Path) -> Optional[float]:
    """A time later than the modification time of every entry of
    *directory* (the next float up from the newest), the marker included;
    ``None`` when it holds none or cannot be listed.  A marker dated so
    (its ``"since"``) counts beside every gate record and result there, a
    record written in the same tick of a coarse clock too
    (:func:`..gate.errored.written_since`, #4079)."""
    newest: Optional[float] = None
    try:
        for entry in directory.iterdir():
            try:
                mtime = entry.lstat().st_mtime
            except OSError:
                continue
            if newest is None or mtime > newest:
                newest = mtime
    except OSError:
        return None
    return None if newest is None else math.nextafter(newest, math.inf)


def leave_given_up(directory: Path, given_up: GivenUp) -> None:
    """Write the marker of the job given up in *directory*, a directory the
    jobs of a sweep share, again, as *given_up* says, dated after every file
    there (:func:`_after_newest`), once a later job there has ended or was
    interrupted (#4079); logged, never raised, when it cannot be."""
    overrides, exit_code, attempts, reason = given_up
    try:
        write_case_errored(
            directory,
            overrides=overrides,
            exit_code=exit_code,
            attempts=attempts,
            reason=reason,
            since=_after_newest(directory),
        )
    except OSError as exc:
        logger.warning("Cannot write the error marker in %s (%s).", directory, exc)
