"""The jobs a ``--multirun`` sweep is going to run: ``sweep_plan.json``.

A job that never started leaves nothing on disk: no gate record, no marker
(``case_errored.json``, :mod:`.errored`), often not even its directory.  A
20-job sweep killed in job 8 would leave jobs 1-7 for ``scenario-gate`` to
judge as if they were the whole sweep.  So the lanelet sweeper writes this
plan into its sweep directory (``hydra.sweep.dir``) before it launches the
first job: the directory and the overrides of every job it is about to run.
``scenario-gate`` counts a planned job that left neither a gate record, nor a
marker, nor a result as one that never ran
(:func:`~autoware_carla_scenario.gate.evaluate.unrecorded_cases`, #1833).

A sweep planned again into the same directory (``hydra.sweep.dir=`` naming
it again) replaces the plan there.  A ``--resume-from`` rerun, which does so
to finish an interrupted sweep, keeps the earlier entries of the jobs it
skips, since their outputs are still there to be judged; every other earlier
entry goes -- a job the sweep no longer has (a rerun that expands to fewer
jobs, a new sweep into the same directory) is not part of it, and would
otherwise count as never run (#3146).  Each entry records when
it was planned (``"since"``, the plan file's modification time when it was
written): the outputs an earlier sweep left in the directory of a job that
the rerun planned but never reached are older than that, and do not count
as the job's run (#2922).

Each job's directory is written relative to the plan's when it lies under
it, so a sweep directory moved or copied whole keeps its plan.  The name
ends in neither a run output's suffix nor ``_result.json``, and the plan sits
beside the job directories, not in one: neither the coverage merge nor a
listing of a sweep's numbered job directories takes it for a case's file.

Hydra's basic sweeper creates its job directories one at a time and has no
plan: there, only the job running when the sweep died leaves a trace (its
marker).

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

# A member laid out as in the object json.dumps() writes, as gate.errored
# lays out its marker.
from ..batch_report import json_member as _member

__all__ = [
    "SWEEP_PLAN",
    "SWEEP_PLAN_SCHEMA",
    "PlannedJob",
    "find_sweep_plans",
    "read_sweep_plan",
    "read_sweep_plan_since",
    "write_sweep_plan",
]

#: The plan's file name, in the sweep directory.
SWEEP_PLAN = "sweep_plan.json"

#: The format of the plan.
SWEEP_PLAN_SCHEMA = "autoware_carla_scenario.sweep_plan/1"

#: A planned job: its directory (absolute) and its overrides.
PlannedJob = tuple[Path, list[str]]


def _entry_dir(sweep_dir: Path, job_dir: Path) -> str:
    """*job_dir* as the plan in *sweep_dir* writes it: relative when it lies
    under *sweep_dir*, absolute otherwise."""
    job = Path(os.path.abspath(job_dir))
    base = Path(os.path.abspath(sweep_dir))
    try:
        return job.relative_to(base).as_posix()
    except ValueError:
        return str(job)


def _read_entries(path: Path) -> list[dict[str, Any]]:
    """The plan's entries at *path*, raw.  Only a regular file is read, so a
    FIFO there is not opened
    (:func:`~autoware_carla_scenario.regular_file.read_regular_text`, #3603).

    Raises:
        OSError: When it cannot be read, or is no regular file.
        ValueError: When it is not a plan (not JSON, not an object of the
            schema :data:`SWEEP_PLAN_SCHEMA` holding a ``jobs`` list of
            objects with a ``dir`` string).  A plan of another schema is
            refused, as a gate record of another is: its jobs may not be
            read as this one's are (#2265).
    """
    try:
        data = loads_json(read_regular_text(path))
    except RecursionError as exc:
        raise ValueError(str(exc)) from None
    if not isinstance(data, dict):
        raise ValueError("not a sweep plan (not a JSON object)")
    schema = data.get("schema")
    if not isinstance(schema, str) or str(schema) != SWEEP_PLAN_SCHEMA:
        raise ValueError(
            f"not a sweep plan (schema {schema!r}, expected {SWEEP_PLAN_SCHEMA!r})"
        )
    if not isinstance(data.get("jobs"), list):
        raise ValueError("not a sweep plan (no list of jobs)")
    entries = []
    for job in data["jobs"]:
        if not isinstance(job, dict) or not isinstance(job.get("dir"), str):
            raise ValueError(f"a job without a directory ({job!r})")
        entries.append(job)
    return entries


def _indented(text: str, indent: str) -> str:
    """*text* with *indent* before each of its lines."""
    return "\n".join(indent + line for line in text.split("\n"))


def write_sweep_plan(
    sweep_dir: Path, jobs: list[PlannedJob], keep: Optional[list[Path]] = None
) -> Path:
    """Write the plan of *jobs* into *sweep_dir*, in one rename, and return
    its path.

    Of the plan already there, the entries for a directory among *keep* (the
    job directories a ``--resume-from`` rerun skips) and not among *jobs*
    are kept, in their order and with their own ``"since"``, before the new
    ones; every other earlier entry is dropped, so a sweep that is not
    resuming (*keep* empty, the default) or that now has fewer jobs plans
    only its own (#3146).  An earlier plan that cannot be read is replaced
    whole.
    """
    sweep_dir.mkdir(parents=True, exist_ok=True)
    path = sweep_dir / SWEEP_PLAN
    # A directory given twice keeps its first place and its last overrides,
    # as a dict keyed by it would.
    keys: list[str] = []
    planned: list[list[str]] = []
    for job_dir, overrides in jobs:
        key = _entry_dir(sweep_dir, job_dir)
        listed = [str(o) for o in overrides]
        if key in keys:
            planned[keys.index(key)] = listed
        else:
            keys.append(key)
            planned.append(listed)
    kept_dirs: set[str] = set()
    for job_dir in keep if keep is not None else []:
        kept_dirs.add(_entry_dir(sweep_dir, job_dir))
    kept: list[str] = []
    if kept_dirs and path.is_file():
        try:
            earlier = _read_entries(path)
        except (OSError, ValueError):
            earlier = []
        for job in earlier:
            key = str(job["dir"])
            if key in kept_dirs and key not in keys:
                kept.append(json.dumps(job, indent=2, ensure_ascii=False))
    # Written twice: once to learn when (the file system's clock, which the
    # job's outputs are stamped by), then with that time as each new entry's
    # "since" -- no later than any output the job writes (#2922).
    _write_plan(path, kept, keys, planned, None)
    _write_plan(path, kept, keys, planned, path.stat().st_mtime)
    return path


def _write_plan(
    path: Path,
    kept: list[str],
    keys: list[str],
    planned: list[list[str]],
    since: Optional[float],
) -> None:
    """Write the plan at *path*: the entries *kept* (laid out) and one per
    directory of *keys* with its overrides of *planned*, planned *since*
    (no ``"since"`` when ``None``)."""
    # The object `json.dumps(..., indent=2, ensure_ascii=False)` writes, a
    # member and an entry at a time, as gate.errored's write_case_errored()
    # writes its marker.  Each entry
    # is laid out as the object it is, then indented to where it sits.
    entries: list[str] = []
    for key, listed in zip(keys, planned):
        members = [
            _member(json.dumps({"dir": key}, indent=2, ensure_ascii=False)),
            _member(json.dumps({"overrides": listed}, indent=2, ensure_ascii=False)),
        ]
        if since is not None:
            members.append(
                _member(json.dumps({"since": since}, indent=2, ensure_ascii=False))
            )
        entries.append("{\n" + ",\n".join(members) + "\n}")
    items = [_indented(entry, "    ") for entry in kept + entries]
    jobs_member = '  "jobs": []'
    if items:
        jobs_member = '  "jobs": [\n' + ",\n".join(items) + "\n  ]"
    schema_member = _member(
        json.dumps({"schema": SWEEP_PLAN_SCHEMA}, indent=2, ensure_ascii=False)
    )
    # A directory or an override that is not UTF-8 (a file name) as its JSON
    # escape, which reads back as the same string (#3482).
    write_text_atomically(
        path,
        "{\n" + schema_member + ",\n" + jobs_member + "\n}",
        errors="backslashreplace",
    )


def read_sweep_plan(path: Path) -> list[PlannedJob]:
    """The jobs of the plan at *path*, each directory resolved against the
    plan's.

    Raises:
        OSError: When it cannot be read.
        ValueError: When it is not a plan, or one of another schema
            (:func:`_read_entries`).
    """
    jobs: list[PlannedJob] = []
    for entry in _read_entries(path):
        overrides = entry.get("overrides")
        listed = [str(o) for o in overrides] if isinstance(overrides, list) else []
        jobs.append((path.parent / str(entry["dir"]), listed))
    return jobs


def read_sweep_plan_since(
    path: Path,
) -> list[tuple[Path, list[str], Optional[float]]]:
    """The jobs of the plan at *path*, as :func:`read_sweep_plan` reads them,
    each with when it was planned (its ``"since"``): ``None`` for an entry
    without one (a plan written before entries recorded it, #2922), whose
    job any output counts for, as before.  One read, so a plan rewritten
    meanwhile cannot pair a job with another's time.

    Raises:
        OSError: When it cannot be read.
        ValueError: When it is not a plan (:func:`_read_entries`).
    """
    jobs: list[tuple[Path, list[str], Optional[float]]] = []
    for entry in _read_entries(path):
        overrides = entry.get("overrides")
        listed = [str(o) for o in overrides] if isinstance(overrides, list) else []
        since = entry.get("since")
        # A JSON number other than a bool, as gate.errored's marker_since()
        # reads a marker's: a hand-written one may be whole, or too long for
        # a float.
        planned: Optional[float] = None
        if not isinstance(since, bool) and (
            isinstance(since, int) or isinstance(since, float)
        ):
            try:
                planned = float(since)
            except OverflowError:
                planned = None
        jobs.append((path.parent / str(entry["dir"]), listed, planned))
    return jobs


def find_sweep_plans(path: Path) -> list[Path]:
    """Every plan under the directory *path*, sorted; none for a file."""
    if not path.is_dir():
        return []
    return sorted(p for p in path.rglob(SWEEP_PLAN) if p.is_file())
