"""The cases of a set of runs, keyed so that two sets pair up.

A set of runs is one directory the ``scenario`` command wrote: a batch (its
``batch_results.json``: a scenario glob, or a route or parameter sweep run as
one batch), a ``--multirun`` (a job directory per case, each with its
``.hydra/overrides.yaml``) or a single run.  It is read with
:mod:`..run_results.cases`, and each case is keyed by what it ran
(:func:`..run_results.comparison.override_key`): its
scenario and its own overrides -- those beyond the command line every case
of the set shares -- so a case keeps its pair when a sweep's order or size
changes.  Two cases of one set with the same key (a sweep that names no case
by its overrides) are told apart by their order (``#1``, ``#2``, ...).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..gate.errored import CASE_ERRORED, marker_mtime, read_case_errored
from ..run_results.case_paths import _only_case, job_index, own_file
from ..run_results.cases import (
    CaseFiles,
    _hydra_overrides,
    batch_case_files,
    batch_entries,
    is_batch,
    session_overrides,
)
from ..run_results.comparison import outcome_of, override_key, scenario_of

__all__ = [
    "RunCase",
    "RunsError",
    "load_runs",
    "runs_kind",
]


class RunsError(ValueError):
    """A directory that holds no runs the command can read."""


@dataclass
class RunCase:
    """One case of a set of runs, as the comparison needs it."""

    #: What pairs it with the other set's case (``scenario|override|...``).
    key: str
    #: What the set calls it (a batch's ``cut_in/left#1``, a job's scenario).
    label: str
    #: ``pass``, ``fail``, ``error`` or ``none`` (no result).
    outcome: str
    message: str
    elapsed_seconds: float | None
    #: Its own overrides (beyond those every case of the set shares).
    overrides: list[str]
    #: Each condition's verdict, by its label (``pass[0](arrived)``).
    conditions: dict[str, bool] = field(default_factory=dict)
    files: CaseFiles | None = None

    @property
    def trajectory(self) -> Path | None:
        """Its trajectory log, when it left one of its own."""
        if self.files is None or not own_file(self.files.trajectory):
            return None
        return self.files.trajectory


def _read_json(path: Path | None) -> Any:
    if path is None or not own_file(path):
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _passed(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _conditions(statuses: Any) -> dict[str, bool]:
    """``condition_statuses`` (a result's, or a batch entry's) as label ->
    satisfied."""
    out: dict[str, bool] = {}
    if not isinstance(statuses, list):
        return out
    for status in statuses:
        if not isinstance(status, dict):
            continue
        label = status.get("label")
        satisfied = status.get("satisfied")
        if isinstance(label, str) and isinstance(satisfied, bool):
            out[label] = satisfied
    return out


def _strings(value: Any) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else []


def runs_kind(directory: Path) -> str | None:
    """``batch``, ``multirun`` or ``single``: what *directory* holds, or
    ``None`` when it holds no runs."""
    if is_batch(directory):
        return "batch"
    if _job_dirs(directory):
        return "multirun"
    if _only_case(directory) is not None:
        return "single"
    return None


def _job_dirs(directory: Path) -> list[tuple[int, Path]]:
    try:
        entries = list(directory.iterdir())
    except OSError:
        return []
    jobs: list[tuple[int, Path]] = []
    for entry in entries:
        index = job_index(entry.name)
        if index is not None and entry.is_dir() and not entry.is_symlink():
            jobs.append((index, entry))
    return sorted(jobs)


def _batch_cases(directory: Path) -> list[RunCase]:
    found = batch_entries(directory)
    if found is None:
        raise RunsError(f"{directory}: its batch summary cannot be read")
    entries = found[0]
    files = batch_case_files(directory)
    cases: list[RunCase] = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            continue
        label = entry.get("scenario")
        label = label if isinstance(label, str) and label else f"case-{index}"
        overrides = _strings(entry.get("overrides"))
        errored = entry.get("error") is True
        passed = None if entry.get("pending") is True else _passed(entry.get("passed"))
        cases.append(
            RunCase(
                key=override_key(scenario_of(label), overrides) or scenario_of(label),
                label=label,
                outcome=outcome_of(errored, passed),
                message=str(entry.get("message") or ""),
                elapsed_seconds=_seconds(entry.get("elapsed_seconds")),
                overrides=overrides,
                conditions=_conditions(entry.get("condition_statuses")),
                files=files[index] if index < len(files) else None,
            )
        )
    return cases


def _scenario_override(overrides: list[str]) -> str | None:
    for override in overrides:
        bare = override.lstrip("+")
        if bare.startswith("scenario="):
            return bare.split("=", 1)[1]
    return None


def _given_up(job: Path, files: CaseFiles | None) -> tuple[bool, str]:
    """Whether the job directory *job* was given up -- it holds the marker
    :mod:`~autoware_carla_scenario.gate.errored` writes, and no result
    written since it -- and the marker's reason (#3200)."""
    marker = job / CASE_ERRORED
    # Anything at the marker's name, a FIFO or a symbolic link too: one that
    # is not a regular file is never opened, and counts (#3591).
    since = marker_mtime(marker)
    if since is None:
        return False, ""
    # A result read as this case's: its own file, not one through a link
    # (_read_json), and written no earlier than the marker.
    if files is not None and own_file(files.result):
        try:
            if files.result.stat().st_mtime >= since:
                return False, ""
        except OSError:
            pass
    data = read_case_errored(marker)
    reason = data.get("reason") if data is not None else None
    return True, str(reason) if isinstance(reason, str) else ""


def _result_case(
    files: CaseFiles | None,
    label: str,
    overrides: list[str],
    key: str,
    job: Path | None = None,
) -> RunCase:
    errored, reason = _given_up(job, files) if job is not None else (False, "")
    if errored:
        # What the job directory holds besides the marker is an earlier
        # run's: none of it is this case's.
        return RunCase(
            key=key,
            label=label,
            outcome=outcome_of(True, None),
            message=reason,
            elapsed_seconds=None,
            overrides=overrides,
        )
    result = _read_json(files.result) if files is not None else None
    if not isinstance(result, dict):
        result = {}
    passed = _passed(result.get("passed"))
    return RunCase(
        key=key,
        label=label,
        outcome=outcome_of(False, passed),
        message=str(result.get("message") or ""),
        elapsed_seconds=_seconds(result.get("elapsed_seconds")),
        overrides=overrides,
        conditions=_conditions(result.get("condition_statuses")),
        files=files,
    )


def _multirun_cases(directory: Path) -> list[RunCase]:
    jobs = [(path, _hydra_overrides(path)) for _, path in _job_dirs(directory)]
    shared = session_overrides(directory, [o for _, o in jobs])
    cases: list[RunCase] = []
    for path, overrides in jobs:
        files = _only_case(path)
        scenario = _scenario_override(overrides) or (
            files.stem if files is not None else path.name
        )
        own = [
            o for o in overrides if o not in shared and _scenario_override([o]) is None
        ]
        key = override_key(scenario, own) or scenario
        cases.append(_result_case(files, scenario, own, key, path))
    return cases


def _single_cases(directory: Path) -> list[RunCase]:
    files = _only_case(directory)
    overrides = _hydra_overrides(directory)
    scenario = _scenario_override(overrides) or (
        files.stem if files is not None else directory.name
    )
    return [_result_case(files, scenario, [], scenario)]


def _number_repeated_keys(cases: list[RunCase]) -> None:
    """Tell cases with one key apart by their order: ``key#1``, ``key#2``."""
    counts = Counter(case.key for case in cases)
    seen: Counter[str] = Counter()
    for case in cases:
        if counts[case.key] > 1:
            seen[case.key] += 1
            case.key = f"{case.key}#{seen[case.key]}"


def load_runs(directory: Path) -> list[RunCase]:
    """Every case of the set of runs in *directory*.

    Raises :class:`RunsError` when it holds none."""
    if not directory.is_dir():
        raise RunsError(f"{directory}: not a directory")
    kind = runs_kind(directory)
    if kind == "batch":
        cases = _batch_cases(directory)
    elif kind == "multirun":
        cases = _multirun_cases(directory)
    elif kind == "single":
        cases = _single_cases(directory)
    else:
        raise RunsError(
            f"{directory}: holds no runs (no batch_results.json, no multirun "
            "job directories, no run's result)"
        )
    _number_repeated_keys(cases)
    return cases
