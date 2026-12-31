"""Collecting a SLURM batch: its summary and ``batch_results.json``.

What a local batch prints and writes when its last case has run, made from the
outcome each task wrote for each of its cases (``slurm/results/<i>.json``), in
the batch's order -- the same table, the same JSON, whichever task ran a case
and when.  A case with no outcome is reported as one: ``ERROR``, with a message
saying it has none and what to do about it (#1803): wait for its task where
that may still be queued or running (``scenario-slurm wait``) -- or, cancelled,
requeued after a preemption (#2418) -- try again once
sbatch returns where its submission is in flight, and run it again
(``scenario-slurm resubmit``) otherwise -- saying, where its sbatch timed out
less than ``SBATCH_IN_FLIGHT_SECONDS`` ago, that a resubmit is refused until
then -- never advising a resubmit that ``resubmit`` would refuse.
So is a case whose outcome holds no verdict -- no ``result`` object, a
``passed`` that is not a boolean (#1718), or a result that cannot be reported
(``readable_result()``: its ``message``, ``elapsed_seconds``,
``condition_statuses`` or ``failure`` missing or of the wrong type, #1726): it did not pass.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..batch_report import _Result, print_summary
from ..failure import Failure, FailureCategory, InvalidRun
from ..value_text import print_printable
from .manifest import (
    SBATCH_IN_FLIGHT_SECONDS,
    BatchLayout,
    CaseOutcome,
    SubmissionRecord,
    VERDICT_FAILED,
    VERDICT_INVALID,
    no_job_note,
    recorded_outcome,
    recorded_verdict,
    resubmit_target,
    sbatch_in_flight,
    sbatch_timed_out,
    write_json,
)

__all__ = [
    "RecordedResult",
    "collect",
    "recorded_verdict",
    "stale_reason",
    "unfinished_cases",
]


@dataclass
class _Status:
    label: str
    satisfied: bool
    message: str


class RecordedResult(_Result):
    """A case's :class:`~autoware_carla_scenario.conditions.ScenarioResult`, as
    a task recorded it (``ScenarioResult.to_dict()``): its ``result``
    (:meth:`.manifest.CaseOutcome.result`), as ``json.loads()`` read it.

    Each member is read when it is asked for, so a value of the wrong type
    raises there; :meth:`to_dict` gives back the record's values, so the
    batch's summary (``batch_report``) is written as it was.

    It derives from the result ``batch_report`` reads, a ``Protocol``; every
    member is its own."""

    document: dict[str, Any]

    def __init__(self, document: dict[str, Any]) -> None:
        self.document = document

    @property
    def passed(self) -> bool:
        # Only a boolean is a verdict: ``"false"`` or ``1`` is no pass (#1718).
        return self.document.get("passed") is True

    @property
    def message(self) -> str:
        return str(self.document["message"])

    @property
    def elapsed_seconds(self) -> float:
        return float(self.document["elapsed_seconds"])

    @property
    def condition_statuses(self) -> list[_Status]:
        return [
            _Status(str(s["label"]), bool(s["satisfied"]), str(s["message"]))
            for s in self.document.get("condition_statuses") or []
        ]

    @property
    def rerun_recording(self) -> str | None:
        recording = self.document.get("rerun_recording")
        return None if recording is None else str(recording)

    @property
    def failure(self) -> Failure | None:
        failure = self.document.get("failure")
        return None if failure is None else Failure.from_dict(failure)

    @property
    def invalid(self) -> InvalidRun | None:
        invalid = self.document.get("invalid")
        return InvalidRun.from_dict(invalid) if isinstance(invalid, dict) else None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.document)


#: The command the hints name to run cases again: a SLURM batch's, and a
#: ``launcher=flyte`` batch's (docs/flyte.md).
_SLURM_TOOL = "scenario-slurm"
_FLYTE_TOOL = "scenario-flyte"
#: What the hints name instead for a batch run here in several jobs
#: (``launcher.jobs``), which no command runs part of again: its own command,
#: into a new output directory (as ``scenario-slurm`` says of it), since one
#: holding the batch is refused (#4473), and that runs every case again.
_LOCAL_AGAIN = (
    "the batch's own command, into a new output directory (which runs all "
    "of the batch's cases again)"
)


def _last_submission_of(
    layout: BatchLayout, case: int
) -> tuple[int, int, SubmissionRecord] | None:
    """(submission, task, the submission's record) that was last given *case*,
    if any.  A record that cannot be read gave no case (#1356).

    The records are read from the last, until one gave the case
    (:meth:`.manifest.SubmissionRecord.task_of`, which raises for ``chunks``
    of the wrong type)."""
    for index in reversed(layout.submissions()):
        read = layout.submission_record(index)
        if read is None:
            continue
        submission: SubmissionRecord = read
        found = submission.task_of(case)
        if found is not None:
            task: int = found
            return index, task, submission
    return None


#: The states a task's status records before the task has finished with its
#: cases (``slurm/worker.py``): it may still be running them -- or have been
#: killed (out of time, out of memory) before it could say otherwise.
_UNFINISHED_TASK_STATES = frozenset({"starting", "waiting", "building", "running"})

#: The states a task's status records when it stopped before finishing its
#: cases (``slurm/worker.py``): the cases it had not reached never ran.
_STOPPED_TASK_STATES = frozenset({"failed", "cancelled"})

#: The state a task's status records when it was signalled
#: (``slurm/worker.py``): ``scancel``, its time limit -- or a preemption,
#: after which SLURM may requeue it to run again (#2418).
_CANCELLED = "cancelled"


def stale_reason(layout: BatchLayout, case: int, record: CaseOutcome) -> str | None:
    """Why *record*, the outcome *case* has, is not its current one, if it
    is not (#2247).

    The last submission that gave the case runs it again, and its task
    removes an earlier submission's outcome as it starts (#2418), and the
    case's again right before it runs it: a task that failed or was
    cancelled before that -- or one of an earlier version, which removed it
    only before the case ran -- leaves an earlier submission's outcome
    there, which is then stale -- the case was asked to run again and did
    not.  Only a record naming an earlier submission of
    the batch (as the worker's ``submission``) is: one naming the last is its
    outcome, and one naming none (a hand's, another version's) is not known
    to predate it; while the task is queued or running, or has no status,
    the record is the latest there is."""
    # What the record names first, from the listing alone: a record naming
    # no submission, or the batch's latest, reads no submission record.
    submissions = layout.submissions()
    named = -1
    for other in submissions:
        if record.names_submission(other):
            named = other
            break
    if named < 0 or named == submissions[-1]:
        return None
    # The last submission after the one named that gave the case, if any:
    # only the records of those later submissions are read, not every
    # earlier one's (a large batch's first holds all its cases), as
    # _last_submission_of would for every case a resubmission left alone.
    for index in reversed(submissions):
        if index <= named:
            break
        read = layout.submission_record(index)
        if read is None:
            continue
        submission: SubmissionRecord = read
        gave = submission.task_of(case)
        if gave is not None:
            task: int = gave
            return _stopped_before(layout, index, task, submission)
    return None


def _stale(layout: BatchLayout, index: int) -> str | None:
    """Why case *index*'s outcome is stale (:func:`stale_reason`), if it is,
    for ``run_results.cases``; ``None`` too when the batch's records
    cannot be read, which must not break the reader: a submission record whose
    ``chunks`` hold a number or ``null`` raises a :class:`TypeError`
    (``SubmissionRecord.task_of``), which would break the session list of
    every session (#2285)."""
    try:
        record = layout.read_result(index)
        if record is None:
            return None
        outcome: CaseOutcome = record
        return stale_reason(layout, index, outcome)
    except (OSError, ValueError, TypeError):
        return None


def _stopped_before(
    layout: BatchLayout, index: int, task: int, submission: SubmissionRecord
) -> str | None:
    """Why a case's earlier outcome is stale, given task *task* of
    submission *index* was to run the case again: if that task stopped
    (:data:`_STOPPED_TASK_STATES`) before it reached the case."""
    status = layout.read_task(index, task)
    if status is None or not status.state_in(_STOPPED_TASK_STATES):
        return None
    who = (
        f"task {task} of job {submission.job_text()}"
        if submission.has_job
        else f"task {task} of submission {index}"
    )
    detail = f"{who} {status.state_text('?')} before it reached the case"
    error = status.error
    if error is not None:
        detail += f" ({error})"
    return (
        f"submission {index} was to run the case again, but {detail}: this "
        "outcome is an earlier submission's"
    )


def _stale_message(reason: str, again: str) -> str:
    return f"Stale result: {reason}. Run the case again with: {again}"


#: What a missing case's message advises (#1803), in the order of
#: ``cli._busy``'s reasons a resubmit is refused: its task may still be queued
#: or running; its submission's sbatch has not returned; its sbatch timed out
#: less than SBATCH_IN_FLIGHT_SECONDS ago; its job is on another cluster
#: (#3673), which squeue here cannot tell about (``cli._busy`` names such a
#: job last of these); else run it again.
_RUNNING = "running"
_IN_FLIGHT = "in_flight"
_TIMED_OUT = "timed_out"
_OTHER_CLUSTER = "other_cluster"
_RESUBMIT = "resubmit"
_ADVICE_ORDER = (_RUNNING, _IN_FLIGHT, _TIMED_OUT, _OTHER_CLUSTER, _RESUBMIT)

_REFUSED_UNTIL = (
    f"a resubmit is refused until {SBATCH_IN_FLIGHT_SECONDS:.0f} s after the "
    "record was made, unless with --force"
)


def has_other_cluster_job(layout: BatchLayout) -> bool:
    """Whether a submission record of the batch names a job on another
    cluster (``cluster``, #3673): every resubmit of the batch then needs
    --force (``cli._busy``).  Read quietly (``read_submission``, which logs
    nothing): a record that cannot be read is said by the readers that
    report on it, not here.  Each record is read once: ``collect`` asks this
    once, and hands the answer to the messages and the hint."""
    for index in layout.submissions():
        try:
            record = layout.read_submission(index)
        except (OSError, ValueError, RecursionError):
            continue
        if record is not None and record.has_job and record.is_true("cluster"):
            return True
    return False


def _resubmit_command(target: str, force: bool, why: bool = False) -> str:
    """The ``scenario-slurm resubmit`` the messages name: with --force when
    the batch has a job on another cluster (*force*,
    :func:`has_other_cluster_job`), which refuses a plain one; and, with
    *why* (the hints, once), what to do before it and why."""
    if not force:
        return f"scenario-slurm resubmit {target}"
    if not why:
        return f"scenario-slurm resubmit --force {target}"
    return (
        f"scenario-slurm resubmit --force {target} (once this batch's jobs on "
        "the default cluster have ended: --force skips the check that none is "
        "queued or running, and a resubmit needs it while the batch has a job "
        f"on another cluster; see the batch's jobs with: scenario-slurm status "
        f"{target})"
    )


def _wait_command(layout: BatchLayout, index: int, target: str) -> str:
    """``scenario-slurm wait`` on submission *index*: it follows the latest
    one unless told which."""
    submissions = layout.submissions()
    if submissions and submissions[-1] == index:
        return f"scenario-slurm wait {target}"
    return f"scenario-slurm wait --submission {index} {target}"


def _missing_message(
    layout: BatchLayout, case: int, target: str, force: bool | None = None
) -> tuple[str, str, int | None]:
    """The message of *case*, which has no outcome, which advice it gives
    (``_RUNNING``, ``_IN_FLIGHT``, ``_TIMED_OUT``, ``_OTHER_CLUSTER`` or
    ``_RESUBMIT``), and the submission that advice is about (None for
    ``_RESUBMIT``): what :func:`_advice` says of what the batch's records
    say of it.  *force*: whether a resubmit needs --force
    (:func:`has_other_cluster_job`, read here when ``None``).

    The records are read here, in the order and only as far as before the
    advice was split from them: the clock is read as often, and a state no
    set holds or a ``submitted_at`` no float holds raises in the same cases
    (each condition below short-circuits as the advice's did)."""
    if force is None:
        force = has_other_cluster_job(layout)
    where = _last_submission_of(layout, case)
    if where is None:
        return _advice(
            layout,
            target,
            submitted=False,
            index=0,
            task=0,
            job="",
            has_job=False,
            state="",
            has_status=False,
            unfinished=False,
            error=None,
            note="",
            timed_out=False,
            in_flight=False,
            force=force,
        )
    index, task, submission = where
    status = layout.read_task(index, task)
    has_job = submission.has_job
    # Never "job None" (#1796): why the submission has no job id.
    note = "" if has_job else no_job_note(submission)
    error = None if status is None else status.error
    # Queued (no status yet) or running -- or killed before its status said
    # so; a state no set holds raises, where a job's task has a status.
    unfinished = False
    if has_job and status is not None:
        unfinished = status.state_in(_UNFINISHED_TASK_STATES)
    timed_out = (
        not has_job and sbatch_timed_out(submission) and sbatch_in_flight(submission)
    )
    in_flight = not has_job and not timed_out and sbatch_in_flight(submission)
    # As text in the order the advice's arguments were: the job id, then the
    # state ("?" when the status has none).
    job = submission.job_text()
    cluster = submission.true_text("cluster") if has_job else None
    state = "never started" if status is None else status.state_text("?")
    return _advice(
        layout,
        target,
        submitted=True,
        index=index,
        task=task,
        job=job,
        has_job=has_job,
        state=state,
        has_status=status is not None,
        unfinished=unfinished,
        error=error,
        note=note,
        timed_out=timed_out,
        in_flight=in_flight,
        cluster=cluster,
        force=force,
    )


def _advice(
    layout: BatchLayout,
    target: str,
    *,
    submitted: bool,
    index: int,
    task: int,
    job: str,
    has_job: bool,
    state: str,
    has_status: bool,
    unfinished: bool,
    error: str | None,
    note: str,
    timed_out: bool,
    in_flight: bool,
    cluster: str | None = None,
    force: bool = False,
) -> tuple[str, str, int | None]:
    """The message of a case with no outcome, which advice it gives
    (``_RUNNING``, ``_IN_FLIGHT``, ``_TIMED_OUT``, ``_OTHER_CLUSTER`` or
    ``_RESUBMIT``), and the submission that advice is about (None for
    ``_RESUBMIT``), from what the batch's records say of it
    (:func:`_missing_message` reads them): whether any submission gave it
    (*submitted*), and if so the last one (*index*), its *task*, the
    submission's *job* id as text and whether it has one (*has_job*), the
    task's *state* as text and whether it has a status (*has_status*),
    whether that state is one of an unfinished task (*unfinished*), its
    *error* (None when it has none), why the submission has no job id
    (*note*), whether its sbatch timed out less than
    SBATCH_IN_FLIGHT_SECONDS ago (*timed_out*), and, if not, whether it is
    in flight (*in_flight*); and the *cluster* its job is on, when that is
    not the default one (#3673), whose advice is ``_OTHER_CLUSTER``; and
    whether a resubmit needs --force (*force*: the batch has such a job).

    The advice is chosen from what the batch's records say, asking SLURM
    nothing, as ``wait`` words it (#1801): a resubmit is advised only where
    ``resubmit`` takes it, or with the reason it is refused for now.  A
    task whose *state* is ``cancelled`` may have been preempted and
    requeued, which SLURM then lists: it is waited for as a running one is
    (#2418)."""
    command = _resubmit_command(target, force)
    resubmit = f"Run it again with: {command}"
    advice = _RESUBMIT
    about: int | None = None
    if not submitted:
        detail = "it was never submitted"
        then = resubmit
    else:
        if has_job and cluster is not None:
            detail = f"task {task} of job {job} on cluster {cluster} {state}"
        elif has_job:
            detail = f"task {task} of job {job} {state}"
        else:
            # Never "job None" (#1796): say why the submission has no job id.
            detail = f"task {task} of submission {index} {state}; {note}"
        if error is not None:
            detail += f": {error}"
        if has_job and cluster is not None:
            # Not the default cluster's (#3673): neither `squeue --me` nor
            # `wait` sees it, and a plain resubmit is refused.
            advice, about = _OTHER_CLUSTER, index
            then = (
                f"Its job is on cluster {cluster}, which launcher=slurm does "
                f"not follow: check it with: squeue -M {cluster} -j {job}; "
                "once it has ended, collect the batch: scenario-slurm collect "
                f"{target}; then run the case again with: "
                f"{_resubmit_command(target, True)}"
            )
        elif has_job and (not has_status or unfinished):
            # Queued (no status yet) or running -- or killed before its status
            # said so: only squeue can tell, and resubmit refuses while it is.
            advice, about = _RUNNING, index
            then = (
                "If `squeue --me` still lists the task, it is still queued or "
                f"running: wait for it with: {_wait_command(layout, index, target)}; "
                f"once it has ended, run the case again with: {command}"
            )
        elif has_job and state == _CANCELLED:
            # A task preempted and requeued says `cancelled` too, while SLURM
            # lists it to run again: only squeue can tell, and resubmit
            # refuses while it does (#2418).
            advice, about = _RUNNING, index
            then = (
                "If `squeue --me` still lists the task, it was requeued: wait "
                f"for it with: {_wait_command(layout, index, target)}; once it "
                f"has ended, run the case again with: {command}"
            )
        elif not has_job and timed_out:
            advice, about = _TIMED_OUT, index
            then = (
                "If `squeue --me` lists the job, collect the batch once it "
                f"ends: scenario-slurm collect {target}; if not, run the case "
                f"again with: {command}" + ("" if force else f" ({_REFUSED_UNTIL})")
            )
        elif not has_job and in_flight:
            advice, about = _IN_FLIGHT, index
            then = (
                "Its submission is being submitted; try again once sbatch "
                f"returns: {_wait_command(layout, index, target)}"
            )
        else:
            then = resubmit
    return (
        f"No result: the case did not finish under SLURM ({detail}). {then}",
        advice,
        about,
    )


def _missing_hint(
    layout: BatchLayout,
    target: str,
    advice: dict[str, set[int]],
    force: bool | None = None,
) -> str:
    """What the hint on the cases with no outcome advises, from the advice
    their messages give and the submissions it is about: a resubmit refuses
    the whole batch while any of them is busy (``cli._busy``), so the first
    of _ADVICE_ORDER wins.  ``wait`` follows the latest submission unless
    told which, so it is told which of the others it is about.  *force*:
    whether a resubmit needs --force (:func:`has_other_cluster_job`, read
    here when ``None``)."""
    if force is None:
        force = has_other_cluster_job(layout)
    command = _resubmit_command(target, force, why=True)
    first = next(kind for kind in _ADVICE_ORDER if kind in advice)
    if first == _OTHER_CLUSTER:
        checks: list[str] = []
        for index in sorted(advice[first]):
            record = layout.submission_record(index)
            if record is not None:
                cluster = record.true_text("cluster")
                checks.append(
                    f"squeue -M {cluster} -j {record.job_text()}"
                    if cluster is not None
                    else f"submission {index}"
                )
        # A record read a moment ago may be gone or unreadable now.
        check = (
            " and ".join(checks)
            if checks
            else f"scenario-slurm status {target}, which names it"
        )
        return (
            "Some were given to a job on another cluster, which launcher=slurm "
            f"does not follow: check it with: {check}; once it has ended, "
            f"collect the batch: scenario-slurm collect {target}; then run "
            f"them again with: {_resubmit_command(target, True, why=True)}"
        )
    waits = " and ".join(
        _wait_command(layout, index, target) for index in sorted(advice[first])
    )
    if first == _RUNNING:
        return (
            "Some may still be queued or running: if `squeue --me` lists their "
            f"tasks, wait for them with: {waits}; once "
            f"they have ended, run them again with: {command}"
        )
    if first == _IN_FLIGHT:
        return (
            "A submission of this batch is being submitted; try again once "
            f"sbatch returns: {waits}"
        )
    if first == _TIMED_OUT:
        return (
            "An sbatch of this batch timed out: if `squeue --me` lists its "
            f"job, collect the batch once it ends: scenario-slurm collect {target}; "
            f"if not, run them again with: {command}"
            + ("" if force else f" ({_REFUSED_UNTIL})")
        )
    return f"Run them again with: {command}"


def _error_result(message: str, recording: Any = None) -> RecordedResult:
    """The outcome reported for a case that has none to report: ``ERROR``.

    *recording* is the Rerun recording the case's record names
    (``rerun_recording``, ``None`` for none), which the outcome names too: a
    ``rerun_error`` the task recorded is of that recording, and the summary
    lists it only beside one (#2819)."""
    failure = Failure("", FailureCategory.INFRASTRUCTURE, 0.0, message)
    result: dict[str, Any] = {
        "passed": False,
        "message": message,
        "elapsed_seconds": 0.0,
        "condition_statuses": [],
        "failure": failure.to_dict(),
    }
    if recording is not None:
        result["rerun_recording"] = recording
    return RecordedResult(result)


def _no_verdict_message(layout: BatchLayout, case: int, again: str) -> str:
    return (
        f"No verdict: {layout.result(case)} holds no result whose `passed` "
        "is true or false, with a string `message`, a number "
        "`elapsed_seconds`, and `condition_statuses` and a `failure` that "
        "can be read. "
        f"Run the case again with: {again}"
    )


def _unqueued_missing_message(
    layout: BatchLayout, case: int, again: str, where_ran: str
) -> str:
    """The message of *case* of a ``launcher=flyte`` batch, or of one run here
    in several jobs (*where_ran* says which), which has no outcome: which task
    of which submission was to run it, and what its status says.  SLURM does
    not run the tasks, so there is no queue to ask: the batch is collected once
    its tasks ended, and a case without an outcome is run again with *again*."""
    where = _last_submission_of(layout, case)
    if where is None:
        detail = "it was never submitted"
    else:
        index, task, _submission = where
        status = layout.read_task(index, task)
        state = "never started" if status is None else status.state_text("?")
        detail = f"task {task} of submission {index} {state}"
        error = None if status is None else status.error
        if error is not None:
            detail += f": {error}"
    return (
        f"No result: the case did not finish {where_ran} ({detail}). "
        f"Run it again with: {again}"
    )


def unfinished_cases(layout: BatchLayout, *, failed: bool = False) -> list[int]:
    """The cases to run again: without an outcome, with one that holds no
    verdict, one that raised on every attempt (``ERROR``) or a stale one
    (:func:`stale_reason`); with *failed*, also those that ran and failed.
    An invalid case (:func:`.manifest.recorded_outcome`) did not fail, so
    *failed* leaves it out (#4446), as the sweeper never retries one
    (#4223)."""
    manifest = layout.read_manifest()
    chosen: list[int] = []
    for case in manifest.cases():
        index = case.index()
        record = layout.read_result(index)
        if record is None:
            chosen.append(index)
            continue
        outcome: CaseOutcome = record
        verdict = recorded_outcome(outcome)
        if (
            verdict is None
            or outcome.errored
            or (failed and verdict == VERDICT_FAILED)
            or stale_reason(layout, index, outcome) is not None
        ):
            chosen.append(index)
    return chosen


def collect(layout: BatchLayout, *, quiet_hint: bool = False) -> int:
    """Print the batch's summary and write ``batch_results.json``, as a local
    batch does; 0 when every case passed, 1 otherwise.

    Raises:
        OSError: ``batch_results.json`` or ``collected.json`` cannot be
            written (an unwritable batch directory); the summary is printed
            first.
    """
    manifest = layout.read_manifest()
    # Quoted for the copy-paste hints, as follow's and submit's are (#2601).
    target = shlex.quote(resubmit_target(layout, manifest))
    # A launcher=flyte batch's tasks are Flyte's (docs/flyte.md): its hints
    # name scenario-flyte, and ask no SLURM queue.
    flyte = manifest.is_flyte()
    # The command that runs cases again, as every hint below names it.
    again = f"{_FLYTE_TOOL if flyte else _SLURM_TOOL} resubmit {target}"
    # A batch run here in several jobs asks no queue either.
    local = manifest.is_local()
    if local:
        again = _LOCAL_AGAIN
    # A job on another cluster refuses a plain resubmit (#3673).
    # Read once here, not for each case (#3673).
    force = not flyte and not local and has_other_cluster_job(layout)
    # ... and said in full once, in the hints.
    again_hint = again
    if force:
        again = _resubmit_command(target, True)
        again_hint = _resubmit_command(target, True, why=True)
    labels: list[str] = []
    results: list[RecordedResult] = []
    errored: list[int] = []
    missing: list[int] = []
    # What the missing cases' messages advise, and the submissions it is
    # about (#1803).
    advice: dict[str, set[int]] = {}
    # The cases whose outcome holds no verdict or cannot be reported (#1718,
    # #1726): ERROR, as if missing.
    unreadable: list[int] = []
    # The cases whose outcome an earlier submission recorded, which the last
    # one to give them did not reach (#2247): ERROR, as if missing.
    stale: list[int] = []
    # The cases an invalid condition ended (#4446): neither passed nor failed.
    invalid: list[int] = []
    # The cases whose Rerun recording the task failed to make (rerun.enabled).
    rerun_errors: dict[int, str] = {}
    for position, case in enumerate(manifest.cases()):
        index = case.index()
        labels.append(case.label())
        record = layout.read_result(index)
        if record is None:
            missing.append(position)
            if flyte or local:
                where = "under Flyte" if flyte else "here"
                results.append(
                    _error_result(
                        _unqueued_missing_message(layout, index, again, where)
                    )
                )
                continue
            message, kind, about = _missing_message(layout, index, target, force=force)
            about_kind = advice.setdefault(kind, set())
            if about is not None:
                about_kind.add(about)
            results.append(_error_result(message))
            continue
        outcome: CaseOutcome = record
        reason = stale_reason(layout, index, outcome)
        if reason is not None:
            stale.append(position)
            results.append(_error_result(_stale_message(reason, again)))
            continue
        # Reported whatever the result holds: the task recorded why (#1726),
        # beside the recording it names, which a result with no verdict names
        # too; with none named, the summary has none to list it under (#2819).
        rerun_error = record.rerun_error
        if rerun_error is not None:
            rerun_errors[position] = rerun_error
        result = record.result()
        if result is None or recorded_verdict(record) is None:
            unreadable.append(position)
            results.append(
                _error_result(
                    _no_verdict_message(layout, index, again),
                    None if result is None else result.get("rerun_recording"),
                )
            )
            continue
        results.append(RecordedResult(result))
        if record.errored:
            errored.append(position)
        elif recorded_outcome(record) == VERDICT_INVALID:
            invalid.append(position)
    overrides: list[list[str]] | None = None
    if manifest.is_true("expand"):
        overrides = [case.case_overrides() for case in manifest.cases()]
    # Each case's file stem, as a local batch's summary names it (#1957); a
    # manifest that names none for a case gives the summary no stems.
    named = [case.stem() for case in manifest.cases()]
    stems: list[str] | None = None
    if all(named):
        stems = named
    all_passed = print_summary(
        labels,
        results,
        output_dir=Path(layout.batch_dir),
        overrides=overrides,
        errored=sorted(set(errored) | set(missing) | set(unreadable) | set(stale)),
        rerun_errors=rerun_errors,
        stems=stems,
    )
    if unreadable and not quiet_hint:
        print_printable(
            f"{len(unreadable)} case(s) have a result with no verdict: "
            + ", ".join(labels[i] for i in unreadable)
            + f"\nRun them again with: {again_hint}"
        )
    if stale and not quiet_hint:
        print_printable(
            f"{len(stale)} case(s) have a stale result (the submission that "
            "was to run them again stopped before it reached them): "
            + ", ".join(labels[i] for i in stale)
            + f"\nRun them again with: {again_hint}"
        )
    if missing and not quiet_hint:
        print_printable(
            f"{len(missing)} case(s) have no result: "
            + ", ".join(labels[i] for i in missing)
            + "\n"
            + (
                f"Run them again with: {again}"
                if flyte or local
                else _missing_hint(layout, target, advice, force=force)
            )
        )
    collected: dict[str, Any] = {
        "cases": len(labels),
        "passed": sum(1 for r in results if r.passed),
        "errored": [
            labels[i] for i in sorted(set(errored) | set(unreadable) | set(stale))
        ],
        "missing": [labels[i] for i in missing],
    }
    if invalid:
        # Only where a case was invalid, as the summary says so (#4446).
        collected["invalid"] = len(invalid)
    # Written last: the summary and the hints are printed even when the batch
    # directory cannot be written (#1740).
    write_json(layout.root / "collected.json", collected)
    return 0 if all_passed else 1
