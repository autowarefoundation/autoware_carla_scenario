"""Following a SLURM submission until it ends, and what a submitter says of
it once it is submitted (docs/slurm.md).

:func:`follow` is ``scenario-slurm wait``, and what a submission that waits
(``launcher.wait``) ends in: it polls ``squeue`` (:mod:`.queue`) and counts
the cases whose outcomes name the submission, until SLURM lists none of its
tasks, then collects the batch (:mod:`.collect`).  :func:`after_submit` is
what :mod:`.submit` does once a submission's array is submitted (by
``scenario ... launcher=slurm`` or ``scenario-slurm resubmit``): follow it,
or say how to.  Both read the batch's files through :mod:`.manifest`'s typed
records; split out of :mod:`.submit` (which imports OmegaConf), which
re-exports them.
"""

from __future__ import annotations

import shlex
import sys
import time

from .manifest import (
    SBATCH_IN_FLIGHT_SECONDS,
    VERDICT_INVALID,
    VERDICT_PASSED,
    BatchLayout,
    recorded_outcome,
    sbatch_in_flight,
    sbatch_timed_out,
)
from .queue import (
    CANCEL_WAIT_SECONDS,
    _any_active,
    _wait_until_gone,
    cancel_jobs,
    squeue_states,
)
from .scripts import CLI_MODULE
from .settings import SlurmSettings

__all__ = ["after_submit", "follow"]


def after_submit(layout: BatchLayout, index: int, settings: SlurmSettings) -> int:
    """Follow submission *index* to its end and collect (``wait``), or say
    how to; the exit status."""
    target = shlex.quote(str(layout.batch_dir))
    submission = layout.submission_record(index)
    if submission is None:
        print(  # noqa: T201
            f"Error: the submission record {layout.submission(index)} cannot be "
            f"read; see the batch with: scenario-slurm status {target}",
            file=sys.stderr,
        )
        return 1
    if settings.wait:
        return follow(layout, index, settings)
    if submission.is_true("collect_error"):
        return 1  # submit_cases said what failed, and how to collect
    cli = f"{shlex.quote(sys.executable)} -m {CLI_MODULE}"
    job = submission.text("job_id")
    print(f"Submitted; not waiting (--no-wait). Job {job}.")  # noqa: T201
    if submission.is_true("collect_job_id"):
        collect_job = submission.text("collect_job_id")
        print(  # noqa: T201
            f"Collect job {collect_job} writes "
            f"{layout.batch_dir / 'batch_results.json'} once the array ends."
        )
    print(f"  follow:   scenario-slurm wait {target}")  # noqa: T201
    print(f"  status:   scenario-slurm status {target}")  # noqa: T201
    print(f"  collect:  scenario-slurm collect {target}")  # noqa: T201
    print(f"  (or {cli} <command> {target})")  # noqa: T201
    return 0


def _count(states: dict[int, str] | None, state: str) -> int:
    """How many of *states* (none when squeue could not tell) are *state*."""
    count = 0
    if states is not None:
        for listed in states.values():
            if listed == state:
                count += 1
    return count


def _cancel_on_interrupt(
    layout: BatchLayout, job: str, target: str, poll_seconds: float
) -> None:
    """Ctrl-C while following *job* (``cancel_on_interrupt``): ``scancel``, in
    one call, *job* and every other job the batch's submission records name
    (:func:`.status.batch_jobs`, what ``scenario-slurm cancel`` cancels: a
    submission resubmitted with ``--force`` beside it, say), as docs/slurm.md
    says, without asking squeue first; say which before scancel runs, and
    whether it succeeded; then wait (up to ``CANCEL_WAIT_SECONDS`` in all)
    for them to leave the queue."""
    from .status import batch_jobs  # noqa: PLC0415

    jobs = [job]
    for other in batch_jobs(layout):
        if other not in jobs:
            jobs.append(other)
    named = ("job " if len(jobs) == 1 else "jobs ") + ", ".join(jobs)
    print(f"\n[slurm] interrupted: cancelling {named}", flush=True)  # noqa: T201
    if cancel_jobs(jobs):
        print(  # noqa: T201
            f"[slurm] cancelled {named}. Run the cases that did not finish "
            f"with: scenario-slurm resubmit {target}",
            flush=True,
        )
    else:
        # As `scenario-slurm cancel`: scancel also fails on a job that had
        # already ended, so this says what may be, not what is.
        print(  # noqa: T201
            "[slurm] scancel reported an error (above; it does for a job that "
            "had already ended too): any of them still running may not be "
            f"cancelled. See them with: scenario-slurm status {target}; "
            f"cancel them with: scenario-slurm cancel {target}; run the cases "
            f"that did not finish with: scenario-slurm resubmit {target}",
            flush=True,
        )
    deadline = time.monotonic() + CANCEL_WAIT_SECONDS
    for cancelled in jobs:
        left = max(0.0, deadline - time.monotonic())
        if not _wait_until_gone(cancelled, left, poll_seconds):
            break  # timed out, or a second Ctrl-C: collect what there is


def follow(layout: BatchLayout, index: int, settings: SlurmSettings) -> int:
    """Follow submission *index* until SLURM lists none of its tasks, then
    collect the batch; the exit status (0 when every case passed).

    A submission with no job yet (its sbatch has not returned, timed out, or
    its submitter died before it did) is neither followed nor collected
    (#1417, #1791): ``squeue -j None`` would read as a job that ended."""
    from .collect import collect  # noqa: PLC0415

    # Quoted for the copy-paste hints (#2601).
    target = shlex.quote(str(layout.batch_dir))
    submission = layout.submission_record(index)
    if submission is None:
        print(  # noqa: T201
            f"Error: the submission record {layout.submission(index)} is missing "
            "or cannot be read; collect the batch with: "
            f"scenario-slurm collect {target}",
            file=sys.stderr,
        )
        return 1
    if not submission.has_job:
        if sbatch_timed_out(submission):
            at = submission.timed_out_at_text()
            # Only while the record still counts as in flight is a resubmit
            # refused (#1796); after that a plain resubmit is taken.
            refused = (
                f" (refused until {SBATCH_IN_FLIGHT_SECONDS:.0f} s after the "
                "record was made, unless with --force)"
                if sbatch_in_flight(submission)
                else ""
            )
            print(  # noqa: T201
                f"Error: submission {index} of this batch has no job id to "
                "follow: its sbatch "
                + ("was interrupted" if submission.says_interrupted else "timed out")
                + ("" if at is None else f" at {at}")
                + ", and SLURM may have taken the job all the same. If "
                "`squeue --me` lists it, collect the batch once it ends: "
                f"scenario-slurm collect {target}; if not, run its "
                f"cases again: scenario-slurm resubmit {target}" + refused,
                file=sys.stderr,
            )
        elif sbatch_in_flight(submission):
            print(  # noqa: T201
                f"Error: submission {index} of this batch is being submitted "
                "(sbatch has not returned yet), by another resubmit; try "
                "again once it has: "
                f"scenario-slurm wait {target}",
                file=sys.stderr,
            )
        else:
            print(  # noqa: T201
                f"Error: submission {index} of this batch has no job: its "
                "submitter stopped before sbatch returned, more than "
                f"{SBATCH_IN_FLIGHT_SECONDS:.0f} s ago, so the record is stale. "
                f"See the batch with: scenario-slurm status {target}",
                file=sys.stderr,
            )
        return 1
    cluster = submission.true_text("cluster")
    if cluster is not None:
        # squeue here would not list it, and the batch would be collected at
        # once (#3673).
        job = submission.job_text()
        print(  # noqa: T201
            f"Error: job {job} of submission {index} of this batch is on "
            f"cluster {cluster}, which launcher=slurm does not follow: see it "
            f"with squeue -M {cluster} -j {job}; once it ends, collect the "
            f"batch: scenario-slurm collect {target}",
            file=sys.stderr,
        )
        return 1
    job = submission.text("job_id")
    cases = submission.chunk_cases()
    last = ""
    unknown_since: float | None = None
    try:
        while True:
            states = squeue_states(job)
            done = passed = invalid = 0
            for case in cases:
                record = layout.read_result(case)
                if record is not None and record.names_submission(index):
                    done += 1
                    verdict = recorded_outcome(record)
                    if verdict == VERDICT_PASSED:
                        passed += 1
                    elif verdict == VERDICT_INVALID and not record.errored:
                        # Neither passed nor failed, as collect counts it
                        # (#4446).
                        invalid += 1
            running = _count(states, "RUNNING")
            pending = _count(states, "PENDING")
            invalid_text = f", {invalid} invalid" if invalid else ""
            line = (
                f"[slurm] job {job}: {done}/{len(cases)} case(s) done "
                f"({passed} passed{invalid_text}); {running} task(s) running, "
                f"{pending} pending"
            )
            if line != last:
                print(line, flush=True)  # noqa: T201
                last = line
            if states is not None and not _any_active(states):
                break
            if states is None:
                # squeue failed: give it a few polls before giving up on it.
                # (``unknown_since or time.monotonic()``: a start at 0.0 is
                # read again, as ``or`` read it.)
                if unknown_since is None or unknown_since == 0.0:
                    unknown_since = time.monotonic()
                if time.monotonic() - unknown_since > 10 * settings.poll_seconds:
                    print(  # noqa: T201
                        "[slurm] squeue keeps failing; stopped following. Collect "
                        f"later with: scenario-slurm collect {target}",
                        flush=True,
                    )
                    return 1
            else:
                unknown_since = None
            time.sleep(settings.poll_seconds)
    except KeyboardInterrupt:
        if settings.cancel_on_interrupt:
            _cancel_on_interrupt(layout, job, target, settings.poll_seconds)
        else:
            print(  # noqa: T201
                f"\n[slurm] stopped following job {job}, which goes on. Follow it "
                f"again with: scenario-slurm wait {target}",
                flush=True,
            )
            return 130
    return collect(layout)
