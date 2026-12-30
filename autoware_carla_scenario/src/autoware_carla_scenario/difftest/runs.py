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

What a multirun's command line shares is left out of a case's key only
while no case of the same scenario in the other set names that override's
key among its own overrides (for a batch, its entry's overrides, an
override every entry shares included): a set that narrowed a sweep to one
value (``seed=0`` where the other ran ``seed=0,1``) keeps that override in
the keys of that scenario's cases (:func:`pair_keys`, #3749), so they pair
with the other set's of that value and with no other.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..gate.errored import (
    CASE_ERRORED,
    marker_mtime,
    read_case_errored,
    unfinished_since,
)
from ..run_results.case_paths import _only_case, job_index, own_file
from ..run_results.cases import (
    CaseFiles,
    _hydra_overrides,
    _read_json as _read_result,
    batch_case_files,
    batch_entries,
    is_batch,
    session_overrides,
)
from ..run_results.comparison import (
    is_invalid,
    outcome_of,
    override_key,
    own_override,
    scenario_of,
)

__all__ = [
    "RunCase",
    "RunsError",
    "load_runs",
    "pair_keys",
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
    #: ``pass``, ``fail``, ``invalid`` (an invalid condition held), ``error``
    #: or ``none`` (no result).
    outcome: str
    message: str
    elapsed_seconds: float | None
    #: Its own overrides (beyond those every case of the set shares).
    overrides: list[str]
    #: Each condition's verdict, by its label (``pass[0](arrived)``).
    conditions: dict[str, bool] = field(default_factory=dict)
    files: CaseFiles | None = None
    #: The scenario its key starts with (empty: a case not read from runs).
    scenario: str = ""
    #: The overrides of the command line every case of its multirun shares,
    #: as it received them: left out of its key unless the other set sweeps
    #: them (:func:`pair_keys`).
    shared: list[str] = field(default_factory=list)
    #: An interrupted batch's entry it never ran (``"pending": true``).
    pending: bool = False

    @property
    def trajectory(self) -> Path | None:
        """Its trajectory log, when it left one of its own."""
        if self.files is None or not own_file(self.files.trajectory):
            return None
        return self.files.trajectory


def _read_json(path: Path | None) -> Any:
    """The JSON document at *path*, a file of its directory's own, as a
    batch entry's is read (:func:`..run_results.cases._read_json`): a lone
    surrogate it holds (``"\\udce9"``, a file name that is not UTF-8) reads
    as U+FFFD, which a report can write (#3789)."""
    if path is None or not own_file(path):
        return None
    return _read_result(path)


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
        pending = entry.get("pending") is True
        passed = None if pending else _passed(entry.get("passed"))
        invalid = not pending and is_invalid(entry)
        cases.append(
            RunCase(
                key=override_key(scenario_of(label), overrides) or scenario_of(label),
                label=label,
                outcome=outcome_of(errored, passed, invalid),
                message=str(entry.get("message") or ""),
                elapsed_seconds=_seconds(entry.get("elapsed_seconds")),
                overrides=overrides,
                conditions=_conditions(entry.get("condition_statuses")),
                files=files[index] if index < len(files) else None,
                scenario=scenario_of(label),
                pending=pending,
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
    :mod:`~autoware_carla_scenario.gate.errored` writes -- and the marker's
    reason (#3200).

    As the gate reads it (:func:`~autoware_carla_scenario.gate.unrecorded._errored_jobs`),
    only a marker saying the job did not finish (``"unfinished": true``)
    gives way to a result written no earlier than it: the run wrote its
    result and was killed after it.  A marker of a job given up, or one that
    cannot be read, means given up whatever result is beside it (#3807)."""
    marker = job / CASE_ERRORED
    # Anything at the marker's name, a FIFO or a symbolic link too: one that
    # is not a regular file is never opened, and counts (#3591).
    if marker_mtime(marker) is None:
        return False, ""
    since = unfinished_since(marker)
    # A result read as this case's: its own file, not one through a link
    # (_read_json), and written no earlier than an unfinished marker.
    if since is not None and files is not None and own_file(files.result):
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
    shared: list[str] | None = None,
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
            scenario=label,
            shared=shared or [],
        )
    result = _read_json(files.result) if files is not None else None
    if not isinstance(result, dict):
        result = {}
    passed = _passed(result.get("passed"))
    return RunCase(
        key=key,
        label=label,
        outcome=outcome_of(False, passed, is_invalid(result)),
        message=str(result.get("message") or ""),
        elapsed_seconds=_seconds(result.get("elapsed_seconds")),
        overrides=overrides,
        conditions=_conditions(result.get("condition_statuses")),
        files=files,
        scenario=label,
        shared=shared or [],
    )


def _shared_overrides(overrides: list[str], shared: Collection[str]) -> list[str]:
    """Those of a run's *overrides* among *shared* that say what it ran
    (:func:`own_override`), less its ``scenario=``: what :func:`pair_keys`
    puts back in its key when the other set sweeps them."""
    return [
        o
        for o in overrides
        if o in shared and _scenario_override([o]) is None and own_override(o)
    ]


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
        common = _shared_overrides(overrides, shared)
        key = override_key(scenario, own) or scenario
        cases.append(_result_case(files, scenario, own, key, path, common))
    return cases


def _single_cases(directory: Path) -> list[RunCase]:
    files = _only_case(directory)
    overrides = _hydra_overrides(directory)
    scenario = _scenario_override(overrides) or (
        files.stem if files is not None else directory.name
    )
    # Every override of a single run is its own, and none tells it apart
    # from another case of its set: each is shared, as a one-job
    # multirun's would be, so it pairs with the other set's case of the
    # same value when the other set sweeps it (#4478).
    shared = _shared_overrides(overrides, overrides)
    return [_result_case(files, scenario, [], scenario, shared=shared)]


def _number_repeated_keys(cases: list[RunCase]) -> None:
    """Tell cases with one key apart by their order: ``key#1``, ``key#2``."""
    counts = Counter(case.key for case in cases)
    seen: Counter[str] = Counter()
    for case in cases:
        if counts[case.key] > 1:
            seen[case.key] += 1
            case.key = f"{case.key}#{seen[case.key]}"


def _name(override: str) -> str:
    """The key an override sets, however it is spelt (``+x=1``, ``++x=1``
    and ``x=1`` all set ``x``)."""
    return override.lstrip("+").split("=", 1)[0]


def _scenario(case: RunCase) -> str:
    """The scenario a case's key starts with."""
    return case.scenario or scenario_of(case.label)


def _swept(cases: list[RunCase]) -> set[tuple[str, str]]:
    """Each scenario of a set with each key one of its cases names among its
    own overrides: what the set tells that scenario's cases apart by."""
    return {
        (_scenario(case), _name(o))
        for case in cases
        for o in case.overrides
        if own_override(o)
    }


def _rekeyed(cases: list[RunCase], swept: set[tuple[str, str]]) -> list[RunCase]:
    """*cases*, each keyed with its shared overrides whose key *swept* holds
    for its scenario as its own; as they are when none of them has such an
    override."""
    kept = [
        [o for o in case.shared if (_scenario(case), _name(o)) in swept]
        for case in cases
    ]
    if not any(kept):
        return cases
    out: list[RunCase] = []
    for case, extra in zip(cases, kept):
        scenario = _scenario(case)
        key = override_key(scenario, case.overrides + extra) or scenario
        out.append(replace(case, key=key, overrides=case.overrides + extra))
    _number_repeated_keys(out)
    return out


def pair_keys(
    base: list[RunCase], candidate: list[RunCase]
) -> tuple[list[RunCase], list[RunCase]]:
    """The two sets' cases, keyed to pair with each other (#3749).

    A multirun's key leaves out what its command line shares -- a sweep's
    single value too: ``seed=0`` where the other set ran ``seed=0,1``.  Such
    an override is put back in a case's key when a case of the same
    scenario in the other set names its key among its own overrides (a
    batch entry's overrides, one every entry shares included), so the case
    pairs with the other set's case of the same value, and a value the
    other set did not run (``seed=5``) pairs with none.  Another scenario's
    overrides put back nothing.  An override no case of the scenario names
    on either side stays out of both sets' keys, whatever its values.
    Adding the same override to every case of a set keeps its keys apart,
    and the keys are numbered again (:func:`_number_repeated_keys`) all the
    same; a set none of whose shared overrides the other sweeps is returned
    as it is."""
    return _rekeyed(base, _swept(candidate)), _rekeyed(candidate, _swept(base))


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
