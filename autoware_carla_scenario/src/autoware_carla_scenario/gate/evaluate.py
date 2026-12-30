"""Judge logical scenarios' gates from their runs' records: ``scenario-gate``.

A concrete scenario passes or fails on its own conditions.  A logical
scenario's gate (:class:`~autoware_carla_scenario.authoring.models.GateSpec`)
is judged over every run of it, after they have run, from what each run
recorded (``{stem}_gate.json``, :mod:`.record`) and the coverage file beside
it.  Nothing is run again, so a gate can be re-judged -- against a document
whose thresholds have since changed (``--document``) -- at no cost.

The criteria, each judged only when the gate sets it:

A run that did not test its scenario -- an invalid condition held
(``assertions.invalid``; its record's ``outcome.invalid``) -- is left out of
every criterion, and the verdict says how many were (``invalid_runs``).

* ``min_runs`` -- how many runs there were;
* ``min_success_rate`` -- the share that passed;
* ``min_case_coverage`` -- the share of the route search's cases (its matches,
  on each map the runs were on) that ran at least once;
* ``min_scenario_coverage``, ``min_odd_coverage``, ``coverage_items`` -- the
  grades of the runs' coverage files merged (openodd's merge, as
  ``scenario-coverage`` reports them);
* ``max_lateral_spread_m``, ``max_speed_spread_mps`` -- trajectory
  consistency: at stations along the pattern, each at the same fraction of its
  segment on every match, the standard deviation across runs of the ego's
  lateral offset from the route and of its speed; the largest is judged.

Given two sets of runs -- a baseline's and a candidate's, of the same
logical scenarios -- both are judged against one gate, and the report says
what regressed: a criterion that passed and fails now, and the cases every
baseline run of passed and a candidate run of failed.  The candidate's gate
decides the exit code; ``--fail-on-regression`` makes a regression fail it
too.

A case of a batch that raised rather than ran (``ERROR`` in its summary,
``batch_results.json``), that a batch cut short never finished (``pending``)
or, under SLURM, has no outcome, wrote no record; nor did a ``--multirun``
job given up or whose process died with it (``case_errored.json``,
:mod:`.errored`), nor one the lanelet sweeper planned and never started
(``sweep_plan.json``, :mod:`.sweep_plan`): the success rate would be judged
over the runs that survived.  A set of runs holding such a batch or
job is refused (:func:`unrecorded_cases`) unless ``--allow-unrecorded`` is
given.  A batch summary or manifest that cannot be read refuses the set
whatever ``--allow-unrecorded`` says (:func:`batch_read_errors`).

See ``docs/gate.md``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..authoring.models import GateSpec
from .criteria import (
    CaseChange,
    ConsistencyResult,
    CriterionChange,
    CriterionResult,
    _case_count_warnings,
    _case_coverage,
    _criterion,
    _outcomes,
    _where,
    _written_at,
    consistency,
    drawn_names,
    find_gate_records,
    station_values,
)
from .record import GateRecord, read_gate_record

# The scans of a set of runs are gate.unrecorded's, the same objects.
from .unrecorded import _NAMED as _NAMED
from .unrecorded import _RESULT_SUFFIX as _RESULT_SUFFIX
from .unrecorded import BATCH_RESULTS as BATCH_RESULTS
from .unrecorded import _batch_dirs as _batch_dirs
from .unrecorded import _errored_jobs as _errored_jobs
from .unrecorded import _has_gate_record as _has_gate_record
from .unrecorded import _has_result as _has_result
from .unrecorded import _has_result_since as _has_result_since
from .unrecorded import _recorded_at_stem as _recorded_at_stem
from .unrecorded import _scan_batches as _scan_batches
from .unrecorded import _slurm_cases as _slurm_cases
from .unrecorded import _summary_cases as _summary_cases
from .unrecorded import _unstarted_jobs as _unstarted_jobs
from ..value_text import printable_text as _printable
from .report import (
    case_changes,
    comparison_markdown,
    criterion_changes,
    records_by_scenario,
    path_failures,
    unreadable_markdown,
    verdict_markdown,
)

__all__ = [
    "CaseChange",
    "ConsistencyResult",
    "CriterionChange",
    "GateComparison",
    "compare",
    "compare_all",
    "CriterionResult",
    "GateVerdict",
    "batch_read_errors",
    "consistency",
    "find_gate_records",
    "judge",
    "judge_all",
    "load_gate_records",
    "main",
    "station_values",
    "unrecorded_cases",
]

#: Exit codes of ``scenario-gate``.
EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_ERROR = 2


@dataclass
class GateVerdict:
    """A logical scenario's gate, judged over its runs.

    Attributes:
        scenario: The logical scenario's id.
        title: Its title.
        gate: The gate judged.
        records: The runs judged: those that were not invalid.
        invalid_records: The runs left out: an invalid condition ended
            them, so they did not test the scenario.
        criteria: Each criterion judged, in :data:`GATE_CRITERIA` order.
        warnings: What the judging noticed and went on past.
        errors: Files the judging needed and could not read (a run's
            coverage file); ``scenario-gate`` exits 2 on any.
    """

    scenario: str
    title: str
    gate: GateSpec
    records: list[GateRecord]
    criteria: list[CriterionResult] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    invalid_records: list[GateRecord] = field(default_factory=list)

    @property
    def invalid_runs(self) -> int:
        """How many runs were left out as invalid."""
        return len(self.invalid_records)

    @property
    def passed(self) -> bool:
        """Whether every criterion holds."""
        return all(c.passed for c in self.criteria)

    @property
    def runs(self) -> int:
        return len(self.records)

    @property
    def passed_runs(self) -> int:
        return sum(1 for r in self.records if r.passed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "title": self.title,
            "passed": self.passed,
            "runs": self.runs,
            "passed_runs": self.passed_runs,
            "invalid_runs": self.invalid_runs,
            "gate": self.gate.to_dict(),
            "criteria": [c.to_dict() for c in self.criteria],
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "records": [str(r.path) for r in self.records if r.path is not None],
            "invalid_records": [
                str(r.path) for r in self.invalid_records if r.path is not None
            ],
        }

    def to_markdown(self) -> str:
        return verdict_markdown(
            self.scenario,
            self.title,
            self.passed,
            self.passed_runs,
            self.runs,
            self.criteria,
            self.warnings,
            self.errors,
            invalid_runs=self.invalid_runs,
        )


def _gate_key(gate: Mapping[str, Any]) -> str:
    """*gate* (as a record stores it) in a form two gates compare equal in.

    The gate is normalized first (:class:`GateSpec`'s ``to_dict()``), so a
    record that leaves out a default (written by an older package, or by
    hand) states the same gate as one that spells it out.  A gate that is not
    valid (never one :func:`load_gate_records` read) is compared as it is.
    """
    try:
        normalized: Mapping[str, Any] = GateSpec.model_validate(gate).to_dict()
    except ValueError:  # pydantic's ValidationError is a ValueError
        normalized = gate
    return json.dumps(normalized, sort_keys=True)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _repeated_cover_items(gate: GateSpec) -> list[str]:
    """The cover items *gate* names more than once in ``coverage_items``,
    sorted.

    :class:`GateSpec` alone does not refuse them (the validator does), yet
    judged, the entries of one item make criteria of one name
    (``coverage_items[<item>]``), and a comparison, which keys criteria by
    name, keeps only one of them, so a regressed one went unreported.
    """
    items = [entry.item for entry in gate.coverage_items]
    return sorted({item for item in items if items.count(item) > 1})


def _repeated_message(twice: Sequence[str]) -> str:
    """Why a gate is refused that names each of the cover items *twice*
    more than once."""
    return (
        f"the gate names cover item(s) {', '.join(repr(item) for item in twice)} "
        "twice in coverage_items; keep one entry each"
    )


def load_gate_records(paths: Iterable[Path]) -> tuple[list[GateRecord], list[str]]:
    """The records in *paths*, and why any file could not be read.

    A record whose gate is not a valid :class:`GateSpec` (a field it does not
    have, a value of the wrong type or out of range) cannot be read either:
    it is reported here, naming its file, rather than failing the judging of
    every record later.  So is one whose gate names a cover item twice in
    ``coverage_items`` (as the validator refuses it): its two criteria would
    share one name, and a comparison would report only one of them.  It is
    refused even when a document's gate (``--document``) replaces the gates
    the records state: a record whose gate is malformed is corrupt, and
    judging it would hide that.
    """
    records, failed = _read_gate_records(paths)
    return records, [f"{path}: {reason}" for path, reason in failed]


def _read_gate_records(
    paths: Iterable[Path],
) -> tuple[list[GateRecord], list[tuple[Path, str]]]:
    """:func:`load_gate_records`, each file that could not be read given as
    ``(its path, why)`` (the report's ``unreadable_records``)."""
    records: list[GateRecord] = []
    failed: list[tuple[Path, str]] = []
    for path in paths:
        try:
            record = read_gate_record(path)
        except ValueError as exc:
            reason = str(exc)
            prefix = f"{path}: "
            if reason.startswith(prefix):
                reason = reason[len(prefix) :]
            failed.append((path, reason))
            continue
        try:
            gate = GateSpec.model_validate(record.gate)
        except ValueError as exc:  # pydantic's ValidationError is a ValueError
            failed.append((path, f"not a valid gate ({exc})"))
            continue
        twice = _repeated_cover_items(gate)
        if twice:
            failed.append((path, f"not a valid gate ({_repeated_message(twice)})"))
            continue
        records.append(record)
    return records, failed


def unrecorded_cases(path: Path) -> list[str]:
    """Why the runs under *path* cannot be judged as they are: one line per
    batch under it whose cases raised rather than ran, were never finished
    or (SLURM) have no outcome, and left no gate record, one per
    ``--multirun`` sweep whose jobs were given up or did not finish, and one
    per sweep whose plan lists jobs that never ran.

    A run that raises writes no record, so judging the records there are
    would compute ``min_success_rate`` over the runs that survived.  A
    SLURM batch (``slurm/manifest.json``) is read from its tasks' outcomes,
    collected or not, and a case with a record at its stem is not counted; a
    local batch is read from its ``batch_results.json``, whose errored and
    pending entries count, but an errored one with a gate record at the stem
    its entry names (an entry of a summary written before #1957 names none,
    and is counted); a sweep is read from its jobs'
    markers (``case_errored.json``).  A job whose directory holds a gate
    record is not counted.  Nor is one whose marker says it did not finish
    (``"unfinished": true``) beside a result (``*_result.json``) written no
    earlier than the marker: a scenario without a gate, killed after
    writing its result (#1840).  A marker of a job given up, or one that
    cannot be read, counts whatever results are beside it.  A lanelet sweep
    is read from its plan (``sweep_plan.json``): a planned job whose
    directory holds no gate record, no marker and no result counts as one
    that never ran (#1833).
    Empty for a gate record (a file), and for a directory holding no batch,
    no marker and no plan.  A summary, manifest or plan that cannot be read
    is not reported here but by :func:`batch_read_errors`.
    """
    return _scan_batches(path)[0]


def batch_read_errors(path: Path) -> list[str]:
    """One line per batch under *path* whose summary (``batch_results.json``)
    or SLURM manifest cannot be read, and per sweep whose plan
    (``sweep_plan.json``) cannot be: what it left unrecorded cannot be told,
    and ``scenario-gate`` exits 2 whatever ``--allow-unrecorded`` says."""
    return _scan_batches(path)[1]


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------


def _coverage_criteria(
    gate: GateSpec,
    records: Sequence[GateRecord],
    warnings: list[str],
    errors: list[str],
) -> list[CriterionResult]:
    """The coverage grades the gate asks for, from the records' coverage files
    merged.

    A record that names no coverage file goes into *warnings*.  A coverage
    file a record names that is missing (#2563) or cannot be read (openodd's
    loader skips it), or files that cannot be merged, go into *errors*: the
    grades are judged on what was read, and ``scenario-gate`` exits 2.
    """
    groups = [
        (name, group, threshold)
        for name, group, threshold in (
            ("min_scenario_coverage", "scenario", gate.min_scenario_coverage),
            ("min_odd_coverage", "odd", gate.min_odd_coverage),
        )
        if threshold is not None
    ]
    if not groups and not gate.coverage_items:
        return []
    from ..coverage.report import (  # noqa: PLC0415
        load_coverage_files,
        merge_coverage,
    )

    paths: list[Path] = []
    for record in records:
        path = record.file("coverage")
        if path is None:
            warnings.append(f"{record.path}: no coverage file beside it")
        elif path.is_file():
            paths.append(path)
        else:
            # Named by the run, which names it only when it wrote it: gone
            # since, it is as unreadable as a corrupt one (#2563).
            errors.append(f"{path}: the coverage file {record.path} names is missing")
    report = None
    if paths:
        # A file nested too deep for the decoder is skipped as unreadable,
        # as a corrupt one is (#2955): the loader reads one at a time and
        # logs the skip on openodd's logger, as openodd does for a corrupt
        # one (#3745).  A file two records name is read once (#3247).
        documents = load_coverage_files(paths)
        read = {p.resolve() for p, _ in documents}
        errors.extend(
            f"{p}: the coverage file cannot be read"
            for p in paths
            if p.resolve() not in read
        )
        try:
            report = merge_coverage([doc for _, doc in documents])
        except Exception as exc:  # noqa: BLE001 -- reported as the exit code says
            names = ", ".join(str(p) for p, _ in documents)
            errors.append(f"{names}: the coverage files cannot be merged ({exc})")
    merged_groups = report.groups() if report is not None else []
    detail = f"{len({p.resolve() for p in paths})} coverage file(s)"
    out: list[CriterionResult] = []
    for name, group, threshold in groups:
        if report is None or group not in merged_groups:
            value, why = None, f"no {group} cover item in {detail}"
        else:
            value, why = report.group_grade(group), detail
        out.append(_criterion(name, value, ">=", threshold, why))
    for entry in gate.coverage_items:
        merged = report.entry(entry.item) if report is not None else None
        label = f"coverage_items[{entry.item}]"
        if merged is None:
            out.append(
                _criterion(label, None, ">=", entry.min, f"no such item in {detail}")
            )
        else:
            holes = f"{len(merged.holes)} hole(s)"
            out.append(_criterion(label, merged.grade, ">=", entry.min, holes))
    return out


def judge(
    records: Sequence[GateRecord],
    gate: Optional[GateSpec] = None,
    drawn: Optional[set[str]] = None,
) -> GateVerdict:
    """Judge one logical scenario's gate over *records*, its runs.

    *gate* replaces the one the records state (a document's, edited since).
    *drawn* names the drawn parameters a case is keyed without, when more
    runs than *records* are judged together (a comparison's two sides);
    by default, those *records* name.
    Without one, the gate of the latest record (by file time) is judged, and
    a warning says so when the records state different ones.

    Raises:
        ValueError: If there is no record, or the records are of different
            scenarios, or the gate judged names a cover item twice in
            ``coverage_items`` (a comparison would report one of its
            criteria only).
    """
    if not records:
        raise ValueError("no gate record to judge")
    ids = {r.scenario for r in records}
    if len(ids) != 1:
        raise ValueError(f"records of more than one scenario: {sorted(ids)}")
    warnings: list[str] = []
    latest = max(records, key=_written_at)
    if gate is None:
        stated = {_gate_key(r.gate) for r in records}
        if len(stated) > 1:
            warnings.append(
                f"the runs state {len(stated)} different gates; judging the "
                f"latest one's ({latest.path})"
            )
        gate = GateSpec.model_validate(latest.gate)
    twice = _repeated_cover_items(gate)
    if twice:
        raise ValueError(_repeated_message(twice))
    digests = {r.digest for r in records}
    if len(digests) > 1:
        warnings.append(f"the runs ran {len(digests)} versions of the document")
    # A run that did not test the scenario is left out of every criterion.
    valid = [r for r in records if not r.invalid]
    verdict = GateVerdict(
        scenario=latest.scenario,
        title=latest.title,
        gate=gate,
        records=valid,
        warnings=warnings,
        invalid_records=[r for r in records if r.invalid],
    )
    records = valid
    runs, passed = verdict.runs, verdict.passed_runs
    left_out = (
        f", {verdict.invalid_runs} invalid left out" if verdict.invalid_runs else ""
    )
    out = verdict.criteria
    out.append(
        _criterion("min_runs", runs, ">=", gate.min_runs, f"{runs} run(s){left_out}")
    )
    if gate.min_success_rate is not None:
        # No valid run measured nothing, which fails the criterion.
        rate = passed / runs if runs else None
        detail = f"{passed} of {runs} passed{left_out}"
        out.append(
            _criterion("min_success_rate", rate, ">=", gate.min_success_rate, detail)
        )
    if gate.min_case_coverage is not None:
        value, detail = _case_coverage(records, drawn)
        warnings.extend(_case_count_warnings(records, drawn))
        out.append(
            _criterion("min_case_coverage", value, ">=", gate.min_case_coverage, detail)
        )
    out.extend(_coverage_criteria(gate, records, warnings, verdict.errors))
    if gate.judges_consistency:
        spread = consistency(
            records, gate.consistency_stations, gate.consistency_min_runs
        )
        for name, threshold, value, at in (
            (
                "max_lateral_spread_m",
                gate.max_lateral_spread_m,
                spread.lateral_spread_m,
                spread.lateral_at,
            ),
            (
                "max_speed_spread_mps",
                gate.max_speed_spread_mps,
                spread.speed_spread_mps,
                spread.speed_at,
            ),
        ):
            if threshold is None:
                continue
            if spread.stations == 0:
                why = f"no station was passed by {gate.consistency_min_runs} run(s)"
            else:
                why = f"{_where(at)}, {spread.stations} station(s)"
            out.append(_criterion(name, value, "<=", threshold, why))
    return verdict


def judge_all(
    records: Sequence[GateRecord],
    gate: Optional[GateSpec] = None,
    scenario: Optional[str] = None,
) -> list[GateVerdict]:
    """Judge every logical scenario *records* are runs of, one verdict each,
    sorted by id; only *scenario* when it is given."""
    groups = records_by_scenario(records, scenario)
    return [judge(groups[name], gate) for name in sorted(groups)]


# ---------------------------------------------------------------------------
# Regression: a baseline's runs against a candidate's
# ---------------------------------------------------------------------------


@dataclass
class GateComparison:
    """One logical scenario's gate on a baseline's runs and a candidate's.

    The candidate is judged against the same gate as the baseline, so what
    moved is the runs, not the thresholds.

    Attributes:
        scenario: The logical scenario's id.
        title: Its title.
        baseline: The gate on the baseline's runs; ``None`` when it has none.
        candidate: The gate on the candidate's runs; ``None`` when it has none.
        criteria: Each criterion, compared.
        newly_failing: Cases every baseline run of passed, and a candidate run
            of failed.
        fixed: Cases a baseline run of failed, and every candidate run of
            passed.
        warnings: What the comparison noticed and went on past.
    """

    scenario: str
    title: str
    baseline: Optional[GateVerdict]
    candidate: Optional[GateVerdict]
    criteria: list[CriterionChange] = field(default_factory=list)
    newly_failing: list[CaseChange] = field(default_factory=list)
    fixed: list[CaseChange] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def regressed(self) -> bool:
        """Whether the candidate is worse off: the scenario did not run, a
        criterion that passed fails, or a case that passed fails."""
        if self.candidate is None:
            return True
        return bool(self.newly_failing) or any(
            c.change == "regressed" for c in self.criteria
        )

    @property
    def passed(self) -> bool:
        """Whether the candidate passes the gate.

        A regression inside the gate -- a case that broke while the success
        rate still clears it -- does not fail it; :meth:`ok` with *strict*
        does (``scenario-gate --fail-on-regression``).
        """
        return self.candidate is not None and self.candidate.passed

    @property
    def errors(self) -> list[str]:
        """What either side's judging could not read."""
        return [
            *(self.baseline.errors if self.baseline is not None else []),
            *(self.candidate.errors if self.candidate is not None else []),
        ]

    def ok(self, strict: bool = False) -> bool:
        """Whether the comparison passes: the candidate passes the gate, and
        with *strict* nothing regressed either."""
        return self.passed and not (strict and self.regressed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "title": self.title,
            "passed": self.passed,
            "regressed": self.regressed,
            "baseline": None if self.baseline is None else self.baseline.to_dict(),
            "candidate": None if self.candidate is None else self.candidate.to_dict(),
            "criteria": [c.to_dict() for c in self.criteria],
            "newly_failing": [c.to_dict() for c in self.newly_failing],
            "fixed": [c.to_dict() for c in self.fixed],
            "warnings": list(self.warnings),
        }

    def to_markdown(self) -> str:
        return comparison_markdown(
            self.scenario,
            self.title,
            _summary(self.baseline),
            _summary(self.candidate),
            self.regressed,
            self.criteria,
            self.newly_failing,
            self.fixed,
            self.warnings,
        )


def _summary(verdict: Optional[GateVerdict]) -> Optional[tuple[int, int, bool]]:
    """``(passed runs, runs, whether the gate passed)`` of *verdict*."""
    if verdict is None:
        return None
    return verdict.passed_runs, verdict.runs, verdict.passed


def compare(
    baseline: Sequence[GateRecord],
    candidate: Sequence[GateRecord],
    gate: Optional[GateSpec] = None,
) -> GateComparison:
    """Compare one logical scenario's runs: *baseline*'s against *candidate*'s.

    Both are judged against one gate: *gate*, else the one the candidate's
    latest record states (the baseline's when the candidate has no run).  A
    baseline whose runs stated another gate gets a warning: its runs are
    re-judged, not taken as they were judged then.

    Raises:
        ValueError: If both are empty, or they hold more than one scenario.
    """
    ids = {r.scenario for r in [*baseline, *candidate]}
    if len(ids) != 1:
        raise ValueError(f"expected the runs of one scenario, got {sorted(ids)}")
    warnings: list[str] = []
    # The parameters either side drew: a baseline recorded before drawn
    # parameters were told apart pairs with a candidate recorded after, in
    # the baseline's case coverage as in the cases that changed (#2813,
    # #2890).  The candidate is judged as it would be alone: a parameter the
    # baseline drew and the candidate enumerates stays part of its cases.
    drawn = drawn_names([*baseline, *candidate])
    after = judge(candidate, gate) if candidate else None
    used = gate if gate is not None else (after.gate if after is not None else None)
    before = judge(baseline, used, drawn) if baseline else None
    if gate is None and after is not None and before is not None:
        stated = {_gate_key(r.gate) for r in baseline}
        if stated != {_gate_key(after.gate.to_dict())}:
            warnings.append(
                "the baseline's runs stated another gate; both are judged "
                "against the candidate's"
            )
    if before is not None and after is not None:
        if {r.digest for r in baseline} != {r.digest for r in candidate}:
            warnings.append(
                "the baseline and the candidate ran different versions of the "
                "document"
            )
    # The candidate's order, then what only the baseline judged.
    criteria = criterion_changes(
        before.criteria if before else [], after.criteria if after else []
    )
    base_outcomes = _outcomes(baseline, drawn)
    newly_failing, fixed, missing = case_changes(
        base_outcomes, _outcomes(candidate, drawn)
    )
    if missing and after is not None:
        # A case the candidate ran whose every run was invalid is not in its
        # outcomes, so it is among those missing: it ran, and is counted
        # apart (#4478).
        unrun = case_changes(
            base_outcomes, _outcomes(candidate, drawn, with_invalid=True)
        )[2]
        if unrun:
            warnings.append(f"{unrun} case(s) the baseline ran did not run")
        if missing > unrun:
            warnings.append(
                f"{missing - unrun} case(s) the baseline ran had only invalid "
                "runs in the candidate"
            )
    latest = after or before
    assert latest is not None  # noqa: S101 -- one side has runs
    return GateComparison(
        scenario=latest.scenario,
        title=latest.title,
        baseline=before,
        candidate=after,
        criteria=criteria,
        newly_failing=newly_failing,
        fixed=fixed,
        # Each verdict's warnings name their side: both sides can give the
        # same text ("the runs ran 2 versions of the document").
        warnings=[
            *(f"baseline: {w}" for w in (before.warnings if before else [])),
            *(f"candidate: {w}" for w in (after.warnings if after else [])),
            *warnings,
        ],
    )


def compare_all(
    baseline: Sequence[GateRecord],
    candidate: Sequence[GateRecord],
    gate: Optional[GateSpec] = None,
    scenario: Optional[str] = None,
) -> list[GateComparison]:
    """Compare every logical scenario either side ran, one comparison each,
    sorted by id; only *scenario* when it is given."""
    before, after = (
        records_by_scenario(baseline, scenario),
        records_by_scenario(candidate, scenario),
    )
    return [
        compare(before.get(name, []), after.get(name, []), gate)
        for name in sorted(before.keys() | after.keys())
    ]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parser(prog: Optional[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Judge logical scenarios' gates from their runs' gate records "
            "({stem}_gate.json): minimum runs, success rate, case and cover "
            "coverage, and trajectory consistency (docs/gate.md). Given two "
            "sets of runs, judge both against one gate and report what "
            "regressed from the first (the baseline) to the second (the "
            "candidate)."
        ),
    )
    parser.add_argument(
        "runs",
        nargs="+",
        type=Path,
        metavar="RUNS",
        help=(
            "a set of runs: a directory searched for *_gate.json, or one gate "
            "record. One set is judged; two are BASELINE CANDIDATE"
        ),
    )
    parser.add_argument(
        "--document",
        type=Path,
        help=(
            "judge against this document's gate instead of the one the runs "
            "recorded (its id selects the runs; a --scenario other than its "
            "id is refused, exit 2)"
        ),
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help=(
            "with two sets: exit 1 on any regression (a criterion that passed "
            "and fails, a newly failing case), even when the candidate passes "
            "the gate. By default only the candidate's gate decides"
        ),
    )
    parser.add_argument(
        "--allow-unrecorded",
        action="store_true",
        help=(
            "judge the records there are even when a batch among the runs "
            "lists cases that raised (ERROR), were never finished (pending) "
            "or, under SLURM, have no outcome, or a --multirun job was given "
            "up or did not finish (case_errored.json) or never ran "
            "(sweep_plan.json), and left no gate record; warned of on "
            "stderr. By default such a set is refused (exit 2). A batch "
            "summary, manifest or sweep plan that cannot be read is refused "
            "either way"
        ),
    )
    parser.add_argument("--scenario", help="judge only the runs of this scenario id")
    parser.add_argument("--json", type=Path, help="also write the verdicts as JSON")
    parser.add_argument(
        "--markdown", type=Path, help="write the report to this file, not stdout"
    )
    return parser


def _load(path: Path, failed: list[tuple[Path, str]]) -> list[GateRecord]:
    records, unread = _read_gate_records(find_gate_records([path]))
    failed.extend(unread)
    return records


def _write_output(path: Path, text: str, failed: list[tuple[Path, str]]) -> None:
    """Write ``text`` to ``path``; on failure, append ``(path, why)`` to
    ``failed``.  A file name that is not UTF-8, which a report names (an
    unreadable record's), holds a lone surrogate no UTF-8 file can: it is
    written as a backslash escape, as stderr writes it (#2956)."""
    try:
        path.write_text(text, encoding="utf-8", errors="backslashreplace")
    except OSError as exc:
        failed.append((path, str(exc.strerror or exc)))


def main(
    argv: Optional[Sequence[str]] = None, prog: Optional[str] = "scenario-gate"
) -> int:
    """``scenario-gate RUNS`` or ``scenario-gate BASELINE CANDIDATE``.

    0 when every gate passes (on the candidate, with two sets), 1 when one
    fails -- or, with ``--fail-on-regression``, something regressed -- and 2
    when there is nothing to judge, a file cannot be read (a batch summary,
    SLURM manifest or sweep plan among the runs too, :func:`batch_read_errors`, whatever
    ``--allow-unrecorded`` says), a batch or sweep among the runs lists cases
    that left no record (:func:`unrecorded_cases`; unless
    ``--allow-unrecorded``), ``--document`` has no gate or its gate names a
    cover item twice in ``coverage_items``, ``--scenario`` is not
    ``--document``'s id, or an output (``--markdown``, ``--json``) cannot be written.  The JSON
    (``--json``) lists the records that could not be read, the outputs that
    could not be written and the exit code too.  Ctrl-C prints one line,
    not a traceback, and exits 130 (#2778).
    """
    try:
        return _main(argv, prog)
    except KeyboardInterrupt:
        print(f"{prog or 'scenario-gate'}: interrupted", file=sys.stderr)  # noqa: T201
        return 130


def _main(argv: Optional[Sequence[str]], prog: Optional[str]) -> int:
    parser = _parser(prog)
    args = parser.parse_args(argv)
    # Bash leaves ~ in --flag=~/x as it is (#3553).
    args.runs = [path.expanduser() for path in args.runs]
    for name in ("document", "json", "markdown"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).expanduser())
    if len(args.runs) > 2:
        parser.error(
            "takes one set of runs, or two to compare (BASELINE CANDIDATE); "
            f"got {len(args.runs)}"
        )
    if (
        args.json is not None
        and args.markdown is not None
        and os.path.realpath(args.json) == os.path.realpath(args.markdown)
    ):
        # The JSON was written over the Markdown report, silently (#3251).
        # realpath, not Path.resolve: that raises on a symlink loop on 3.10-3.12.
        parser.error(f"--json and --markdown name the same file ({args.json})")
    gate: Optional[GateSpec] = None
    scenario: Optional[str] = args.scenario
    if args.document is not None:
        from ..authoring.persistence import load_document  # noqa: PLC0415

        try:
            document = load_document(args.document)
        except Exception as exc:  # noqa: BLE001 -- reported as the exit code says
            print(f"scenario-gate: {args.document}: {exc}", file=sys.stderr)
            return EXIT_ERROR
        if document.gate is None:
            print(
                f"scenario-gate: {args.document}: the document has no gate",
                file=sys.stderr,
            )
            return EXIT_ERROR
        # load_document() does not run the validator, which refuses a cover
        # item named twice (_repeated_cover_items()).
        twice = _repeated_cover_items(document.gate)
        if twice:
            print(
                f"scenario-gate: {args.document}: {_repeated_message(twice)}",
                file=sys.stderr,
            )
            return EXIT_ERROR
        if scenario is not None and scenario != document.id:
            print(
                f"scenario-gate: --scenario {scenario} is not the id of "
                f"--document {args.document} ({document.id}): the document's "
                "gate is judged on its own scenario's runs. Drop --scenario, "
                f"or give the document of {scenario}",
                file=sys.stderr,
            )
            return EXIT_ERROR
        gate = document.gate
        scenario = document.id
    scans = [_scan_batches(path) for path in args.runs]
    unrecorded = [line for found, _ in scans for line in found]
    unreadable = [line for _, failed in scans for line in failed]
    for line in unreadable:
        print(
            f"scenario-gate: {line}; the cases it left without a record cannot "
            "be told, so the runs are not judged (--allow-unrecorded does not "
            "apply). Repair the file, or run the batch or sweep again",
            file=sys.stderr,
        )
    if unrecorded and not args.allow_unrecorded:
        for line in unrecorded:
            print(
                f"scenario-gate: {line}. Run them again, or pass "
                "--allow-unrecorded to judge the records there are",
                file=sys.stderr,
            )
        return EXIT_ERROR
    if unreadable:
        return EXIT_ERROR
    for line in unrecorded:
        print(f"scenario-gate: warning: {line}", file=sys.stderr)
    unread_records: list[tuple[Path, str]] = []
    sets = [_load(path, unread_records) for path in args.runs]
    for path, reason in unread_records:
        print(f"scenario-gate: {path}: {reason}", file=sys.stderr)
    reports: Sequence[GateVerdict | GateComparison]
    strict = bool(args.fail_on_regression)
    if strict and len(sets) == 1:
        parser.error("--fail-on-regression needs two sets (BASELINE CANDIDATE)")
    payload: dict[str, Any]
    if len(sets) == 1:
        reports = judge_all(sets[0], gate, scenario)
        title = "# Logical scenario gates"
        payload = {"verdicts": [r.to_dict() for r in reports]}
    else:
        reports = compare_all(sets[0], sets[1], gate, scenario)
        title = f"# Logical scenario gates: {args.runs[1]} against {args.runs[0]}"
        payload = {
            "baseline": str(args.runs[0]),
            "candidate": str(args.runs[1]),
            "comparisons": [r.to_dict() for r in reports],
        }
    # Nothing to judge still writes the outputs, as the documented JSON
    # promises: no verdicts, what could not be read, and the exit code.
    nothing = not reports
    if nothing:
        print("scenario-gate: no gate record to judge", file=sys.stderr)
    sections = [title]
    if nothing:
        sections.append(
            "No gate record to judge (scenario-gate exits 2): none was found "
            "among the runs that could be read"
            + (f", or none of scenario `{scenario}`" if scenario else "")
            + "."
        )
    unreadable_section = unreadable_markdown(unread_records)
    if unreadable_section:
        sections.append(unreadable_section)
    sections += [r.to_markdown() for r in reports]
    markdown = "\n\n".join(sections)
    # Both outputs are attempted, so one line names every path that cannot
    # be written; the verdict printed to stdout is unchanged either way.  The
    # Markdown goes first, so the JSON can say whether it was written.
    unwritable: list[tuple[Path, str]] = []
    if args.markdown is not None:
        _write_output(args.markdown, markdown + "\n", unwritable)
    else:
        print(_printable(markdown, sys.stdout))
    # What the judging could not read (a run's coverage file), as the records
    # main could not read: reported, and the exit code says so.
    unread = [e for r in reports for e in r.errors]
    if nothing or unread_records or unread or unwritable:
        code = EXIT_ERROR
    elif all(
        r.ok(strict) if isinstance(r, GateComparison) else r.passed for r in reports
    ):
        code = EXIT_PASSED
    else:
        code = EXIT_FAILED
    if args.json is not None:
        # Added after the verdicts, so a reader of the older shape is
        # unaffected: what could not be read or written, and the exit code
        # (2 when the JSON itself cannot be written, which then does not
        # exist).
        payload["unreadable_records"] = path_failures(unread_records)
        payload["unwritable_outputs"] = path_failures(unwritable)
        payload["exit_code"] = code
        _write_output(args.json, json.dumps(payload, indent=2), unwritable)
    for path, reason in unwritable:
        print(f"scenario-gate: cannot write {path}: {reason}", file=sys.stderr)
    for error in unread:
        print(f"scenario-gate: {error}", file=sys.stderr)
    return EXIT_ERROR if unwritable else code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
