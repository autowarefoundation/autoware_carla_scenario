"""Running a batch from the viewer through SLURM (``launcher=slurm``,
docs/slurm.md), and following it.

The viewer submits the batch as ``scenario`` itself would be asked to on a
submit host -- ``scenario [--multirun] scenario=... launcher=slurm
launcher.<key>=... --no-wait`` -- so the batch is expanded, checked and laid
out exactly as one submitted from a shell, and the viewer's process does not
wait for it: a collect job (``launcher.collect_job``) writes the batch's
summary once the array ends. Everything after that is read from the batch's
directory (its ``slurm/`` manifest, submissions, task and case records) and
from ``squeue``, so a batch submitted from a shell is followed the same way,
and the viewer can be restarted while one runs. Resubmitting, collecting and
cancelling are ``scenario-slurm``'s commands, run on the batch's directory.

Nothing here works without SLURM's ``sbatch`` on ``PATH``; :func:`availability`
says why, and the viewer offers the local launcher only.

A ``launcher=flyte`` batch (docs/flyte.md) has the same manifest and
submission records, but no SLURM job: :func:`batch_status` says so
(``scheduler``) and takes where its cases are from its tasks' records alone,
as ``scenario-flyte`` does (#3150).
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..flyte.prepare import ENDED_STATES, is_flyte_batch
from ..flyte.settings import FLYTE
from ..slurm.collect import stale_reason
from ..slurm.manifest import (
    BatchLayout,
    CaseOutcome,
    Manifest,
    SubmissionRecord,
    TaskStatus,
    no_job_note,
    recorded_verdict,
    sbatch_in_flight,
    sbatch_timed_out,
)
from ..slurm.queue import ACTIVE_STATES, squeue_states

# SIGKILLs a submitting process's group: the ``scenario`` it ran, the ``uv
# run`` in front of it and the sbatch or checks it started.
from ..utils.process_group import kill_group as _kill_group
from .case_paths import session_order

# The end of a file a process wrote its output to, read back as the runner
# reads a job's.
from .runner import _tail
from .slurm_case_state import case_state, flyte_case_state, no_job_case_state

# SLURM's command-line tools are run in slurm.queue (#1634):
# whether SLURM is here, and its partitions, are re-exported from there.
from ..slurm.queue import availability as availability
from ..slurm.queue import partitions as partitions

# Re-exported: what each field may hold, the
# overrides the options become and how the command line is put together.
from .slurm_options import (  # noqa: F401
    _BEFORE_QUOTE,
    _ENV_NAME,
    _NODE_PATH,
    _NOT_A_STRING,
    _SIMPLE,
    _TIME,
    _quote,
    _quote_always,
    check_at_least,
    check_env,
    check_node_path,
    check_sbatch_value,
    check_setup_line,
    check_time,
    parse_count,
)

# The options and the command line, imported by name.
from .slurm_options import SlurmOptions as _SlurmOptions
from .slurm_options import build_command as _build_command

__all__ = [
    "SlurmOptions",
    "Submission",
    "availability",
    "batch_status",
    "build_command",
    "partitions",
    "run_cli",
    "run_collect",
    "scenario_command",
    "start_submit",
    "submission",
]

#: The command a run starts with (``uv run scenario``, as the local launcher's),
#: or ``VIEWER_SCENARIO_COMMAND`` (``.venv/bin/scenario``, for a viewer that
#: must not have uv sync an environment).
_ENV_COMMAND = "VIEWER_SCENARIO_COMMAND"

#: The batch directory ``slurm/submit.py`` prints at the end of its line
#: (``...; outputs in <batch_dir>``): the rest of the line, as the directory
#: may contain spaces.
_OUTPUTS_IN = re.compile(r"outputs in (?P<dir>.+?)\s*$", re.MULTILINE)


def scenario_command() -> list[str]:
    """``scenario``, as this viewer starts it."""
    configured = os.environ.get(_ENV_COMMAND, "").strip()
    return shlex.split(configured) if configured else ["uv", "run", "scenario"]


#: The run of backslashes that ends a value, which ui.slurm_options doubles
#: when it quotes one (its tests compare that with this pattern's ``sub``).
_AT_END = re.compile(r"(\\+)\Z")


class SlurmOptions(_SlurmOptions):
    """The ``launcher.*`` keys the viewer sets (the rest are the config's):
    ui.slurm_options' :class:`~autoware_carla_scenario.ui.slurm_options.SlurmOptions`,
    read off the run panel's fields."""

    @classmethod
    def from_request(cls, data: dict[str, Any] | None) -> SlurmOptions:
        """From the run panel's fields.

        Raises:
            ValueError: A field is not what ``launcher.<key>`` takes.
        """
        data = data or {}

        def text(key: str) -> str | None:
            value = str(data.get(key) or "").strip()
            return value or None

        def number(key: str, kind: type) -> Any:
            # Unset only when missing, null or blank: JSON's 0 is the number
            # 0, as "0" is, not an unset field.
            raw = data.get(key)
            value = None if raw is None else str(raw).strip() or None
            if value is None:
                return None
            if kind is int:
                # As a resubmit reads its counts (#2601).
                parsed: Any = parse_count(value)
                if parsed is None:
                    raise ValueError(f"{key} must be a whole number, not {value!r}")
            else:
                try:
                    parsed = kind(value)
                except ValueError as exc:
                    raise ValueError(f"{key} must be a number, not {value!r}") from exc
            check_at_least(key, parsed, 0 if kind is float else 1)
            return parsed

        env: dict[str, str] = {}
        raw_env = data.get("env") or {}
        if isinstance(raw_env, str):
            lines = [line.strip() for line in raw_env.splitlines() if line.strip()]
            raw_env = dict(line.split("=", 1) for line in lines if "=" in line)
            if any("=" not in line for line in lines):
                raise ValueError("each extra env line is NAME=value")
        try:
            pairs = dict(raw_env)
        except (TypeError, ValueError):
            raise ValueError(
                f"env must be NAME=value lines or a mapping, not {raw_env!r}"
            ) from None
        for name, value in pairs.items():
            name = str(name).strip()
            # As launcher.env: null is not "None", and a boolean is no text (#3203).
            if isinstance(value, bool) or not isinstance(value, (str, int, float)):
                raise ValueError(f"env {name} must be text, got {value!r}")
            check_env(name, str(value), repr(value))
            env[name] = str(value)
        time = text("time")
        check_time(time)
        for key in ("partition", "mem", "gres"):
            check_sbatch_value(key, text(key))
        for key in ("remote_cwd", "python"):
            check_node_path(key, text(key))
        raw_setup = data.get("setup") or []
        if isinstance(raw_setup, str):
            raw_setup = raw_setup.splitlines()
        setup = [str(line).strip() for line in raw_setup if str(line).strip()]
        for line in setup:
            check_setup_line(line)
        return cls(
            partition=text("partition"),
            array_parallelism=number("array_parallelism", int),
            cases_per_task=number("cases_per_task", int),
            time=time,
            mem=text("mem"),
            gres=text("gres"),
            start_stagger_seconds=number("start_stagger_seconds", float),
            remote_cwd=text("remote_cwd"),
            python=text("python"),
            setup=setup,
            env=env,
        )


def build_command(
    scenario: str,
    extra_overrides: list[str],
    sweeper: str,
    options: _SlurmOptions,
) -> list[str]:
    """The ``scenario`` command that submits the batch and exits (``--no-wait``),
    started as :func:`scenario_command` says.

    With a sweeper the batch runs every case of each scenario's sweep
    (``--multirun``, expanded by the batch itself); without one each scenario
    the pattern matches runs once.
    """
    return _build_command(
        scenario_command(), scenario, extra_overrides, sweeper, options
    )


# ── The submission the viewer started ──────────────────────────────────────


def _now_iso() -> str:
    """Now, in UTC to the second, as ISO 8601 (``2026-01-01T00:00:00+00:00``):
    when a :class:`Submission` started.

    ``datetime.now(timezone.utc).isoformat(timespec="seconds")``, spelled out
    from :func:`time.gmtime`'s fields.
    """
    # Not a bare time.gmtime(): with no argument it reads time(NULL), the
    # coarse clock (the seconds at the last kernel tick), which can lag the
    # CLOCK_REALTIME that datetime.now() and time.time() read just after a
    # second ticks over (#2257).
    now = time.gmtime(time.time_ns() // 1_000_000_000)
    date = f"{now.tm_year:04d}-{now.tm_mon:02d}-{now.tm_mday:02d}"
    clock = f"{now.tm_hour:02d}:{now.tm_min:02d}:{now.tm_sec:02d}"
    return f"{date}T{clock}+00:00"


@dataclass
class Submission:
    """The last batch the viewer submitted: ``submitting``, then
    ``submitted`` (with its directory) or ``failed`` (with the output)."""

    command: list[str]
    state: str = "submitting"
    batch_dir: str | None = None
    output: str = ""
    returncode: int | None = None
    started: str = field(default_factory=_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": " ".join(shlex.quote(c) for c in self.command),
            "state": self.state,
            "batch_dir": self.batch_dir,
            "output": self.output[-8000:],
            "returncode": self.returncode,
            "started": self.started,
        }


_lock = threading.Lock()
_submission: Submission | None = None


def submission() -> Submission | None:
    """A copy of the last submission as it is now: the record itself is
    filled in by the submitting thread, under :data:`_lock`, while the
    caller reads it without (#2323)."""
    with _lock:
        if _submission is None:
            return None
        return replace(_submission, command=list(_submission.command))


def _new_manifests(base: Path, before: set[Path]) -> list[Path]:
    """The batch manifests written since *before*, oldest session first
    (``outputs/{date}/{time}/slurm/manifest.json``; ``-10`` after ``-9``,
    #1845)."""
    return sorted(
        set((base / "outputs").glob("*/*/slurm/manifest.json")) - before,
        key=lambda p: (p.parents[2].name, *session_order(p.parents[1].name)),
    )


#: How long the ``scenario ... --no-wait`` a submit runs may take (#1786).
#: It expands and checks the batch before it calls sbatch -- the static check
#: alone may take up to ``typecheck.check.DEFAULT_TIMEOUT_SECONDS`` (600 s),
#: and ``uv run`` may sync the environment first -- so it is given minutes;
#: past them the submit is recorded as failed (:data:`TIMED_OUT`), and the
#: viewer takes a new one.
SUBMIT_TIMEOUT_SECONDS = 1800.0


def _joined(stdout: str | None, stderr: str | None) -> str:
    """What a process wrote: *stdout* and *stderr*, those that are not empty,
    one after the other on a line of its own."""
    written: list[str] = []
    if stdout:
        written.append(stdout)
    if stderr:
        written.append(stderr)
    return "\n".join(written)


#: How much of a submit's output, its end, is read back once it has ended:
#: the line naming the batch's directory is its last, and the viewer's API
#: sends the last 8000 characters (:meth:`Submission.to_dict`).
_OUTPUT_MAX_BYTES = 256 * 1024


def _output_file() -> Path:
    """A new, empty temporary file for a submit's output.

    Raises:
        OSError: It cannot be made.
    """
    fd, name = tempfile.mkstemp(prefix="scenario-slurm-submit-", suffix=".log")
    os.close(fd)
    return Path(name)


def _read_output(log: Path) -> str:
    """What a submit wrote to *log*: its end (:data:`_OUTPUT_MAX_BYTES`),
    its bytes that are not UTF-8 replaced; empty when it cannot be read."""
    try:
        return _tail(log, _OUTPUT_MAX_BYTES)
    except OSError:
        return ""


def _run_submit(command: list[str], base: Path) -> tuple[int | None, str]:
    """Run the submitting *command* in *base*: its exit status and output
    (stdout and stderr, in the order written); :data:`TIMED_OUT`, with why,
    when it did not end within :data:`SUBMIT_TIMEOUT_SECONDS`, its whole
    process group killed; ``None`` when it could not be started.

    Its output goes to a temporary file as it runs (:func:`_output_file`),
    read back once it has ended and then removed, never to a pipe, as the
    runner writes a job's (#2543): it runs in a session of its own, so it
    outlives a viewer stopped while it submits, and with a pipe its next
    write would then raise ``BrokenPipeError``, between the batch's
    submission record and its collect job (``slurm/submit.py``), leaving an
    array job without its collect job. Writing to a file, it finishes the
    submission; the file of one the viewer stopped waiting for is left in
    the temporary directory, with what it wrote.
    """
    try:
        log = _output_file()
    except OSError as exc:
        return None, f"Could not run {command[0]}: {exc}"
    try:
        return _run_submit_into(command, base, log)
    finally:
        try:
            log.unlink(missing_ok=True)
        except OSError:
            pass


def _run_submit_into(
    command: list[str], base: Path, log: Path
) -> tuple[int | None, str]:
    """:func:`_run_submit`, its output written to *log*."""
    with log.open("w", encoding="utf-8") as output:
        try:
            process = subprocess.Popen(  # noqa: S603
                command,
                cwd=str(base),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
        except (OSError, ValueError) as exc:  # ValueError: a NUL in an argument
            return None, f"Could not run {command[0]}: {exc}"
    timeout = SUBMIT_TIMEOUT_SECONDS
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        # Its output is a file, which no process left of the group can hold
        # open as it could a pipe: the killed command is reaped at once.
        process.wait()
        written = _read_output(log)
        reason = (
            f"{command[0]} did not end within {timeout:g} s and was stopped: "
            "the batch's checks or sbatch hung (is the SLURM controller "
            "answering?). Stopped during sbatch, it keeps the batch's "
            "submission record, as the controller may have taken the job: if "
            "`squeue --me` lists it, it runs and the batch can be collected "
            "once it ends (or scancel it), and resubmits of that batch are "
            "refused until 600 s after the record was made. A new submit (a "
            "new batch) is taken now."
        )
        timed_out: int | None = TIMED_OUT
        return timed_out, f"{written}\n{reason}" if written else reason
    except BaseException:
        _kill_group(process)
        process.wait()
        raise
    return process.returncode, _read_output(log)


def _submit(command: list[str], base: Path, record: Submission) -> None:
    """Run the submitting *command* and fill *record* in.

    Whatever raises out of it (a manifest it cannot list, anything
    unexpected) fails the record, with why, before it is raised: a record
    left ``submitting`` would refuse every later submission until the viewer
    restarts (#2183).
    """
    try:
        before = set((base / "outputs").glob("*/*/slurm/manifest.json"))
        returncode, output = _run_submit(command, base)
        # The directory the last match names.
        batch_dir: str | None = None
        for match in _OUTPUTS_IN.finditer(output):
            batch_dir = match["dir"]
        if batch_dir is None:
            found = _new_manifests(base, before)
            batch_dir = str(found[-1].parent.parent) if found else None
    except Exception as exc:
        with _lock:
            record.output = f"The submission failed: {exc}"
            record.state = "failed"
        raise
    with _lock:
        record.output = output
        record.returncode = returncode
        record.batch_dir = batch_dir
        record.state = "submitted" if returncode == 0 and batch_dir else "failed"


def start_submit(command: list[str], base: Path) -> Submission:
    """Submit in a background thread; the record it fills in.

    Raises:
        RuntimeError: A submission is still being made, or its thread
            could not start (the record it made is then ``failed``).
    """
    global _submission  # noqa: PLW0603
    with _lock:
        if _submission is not None and _submission.state == "submitting":
            raise RuntimeError("A batch is still being submitted")
        record = Submission(command=list(command))
        _submission = record
    thread = threading.Thread(target=_submit, args=(command, base, record), daemon=True)
    try:
        thread.start()
    except RuntimeError as exc:
        # A thread that does not start (``can't start new thread``) never
        # runs _submit(): the record must not stay ``submitting``, which
        # would refuse every later submission (#2183).
        with _lock:
            record.output = f"The submission failed: {exc}"
            record.state = "failed"
        raise
    return record


# ── Following a batch ──────────────────────────────────────────────────────

#: ACTIVE_STATES as the typed tuple ui.slurm_case_state takes.
_ACTIVE_STATES: tuple[str, ...] = tuple(sorted(ACTIVE_STATES))


@dataclass
class CaseState:
    """A case of a batch as the viewer shows it (:func:`_case_states`): its
    ``index``; its ``label``, ``stem`` and ``case_overrides`` as the manifest
    holds them (``[]`` for false overrides); its ``state``
    (ui.slurm_case_state's); and the ``message`` that says why.  A case
    whose outcome is recorded also shows its result's ``elapsed_seconds``
    and the ``host`` and ``job_id`` that ran it, as the record holds them,
    and its result's ``message`` (``""`` when it has none).

    The values are those ``json.loads()`` read of the batch's files, of
    whatever type they are: :func:`batch_status` gives them to the viewer's
    API as they are.
    """

    index: int
    label: Any
    stem: Any
    overrides: Any
    state: str
    message: Any
    recorded: bool = False
    elapsed_seconds: Any = None
    host: Any = None
    job_id: Any = None


def _case_states(
    layout: BatchLayout,
    manifest: Manifest,
    squeue: dict[int, dict[int, str] | None],
    flyte: frozenset[int] = frozenset(),
    indices: list[int] | None = None,
) -> list[CaseState]:
    """Each case: its record's outcome, or where its task is: for one given
    to a submission of *flyte* (a Flyte workflow's, which has no job), its
    task's record says (#3150).

    *indices* are the batch's submissions as :func:`batch_status` listed
    them (``layout.submissions()`` when not given): a submission recorded
    since is not taken for the latest in one status and not in the other."""
    # The last submission (and task) each case was given to.
    given: dict[int, tuple[int, int, SubmissionRecord]] = {}
    if indices is None:
        indices = layout.submissions()
    for index in indices:
        read = layout.submission_record(index)
        if read is None:
            continue  # batch_status notes it; it gave no case (#1356)
        submitted: SubmissionRecord = read
        # Chunks that are not lists give no case (task_chunks, #2767).
        for task, chunk in enumerate(submitted.task_chunks()):
            for item in chunk:
                # An item int() cannot read is no case: a record a hand or
                # another version wrote may hold anything in a chunk (#2767).
                try:
                    number = int(item)
                except (TypeError, ValueError, OverflowError):
                    continue
                given[number] = (index, task, submitted)
    out: list[CaseState] = []
    for case in manifest.listed_cases():
        index = case.index()
        record = layout.read_result(index)
        if record is not None:
            outcome: CaseOutcome = record
            if stale_reason(layout, index, outcome) is not None:
                # An earlier submission's outcome, which the last one to give
                # the case stopped before replacing (#2247): shown as without
                # one, where its task is, as `status` counts it.
                record = None
        label = case.get("label")
        stem = case.get("stem")
        overrides = case.get("case_overrides") or []
        # A result that is no object reads as an empty one, and only a
        # boolean ``passed`` as a verdict (#1718).
        result: dict[str, Any] = {}
        errored = passed = False
        if record is not None:
            result = record.result() or {}
            errored = record.errored
            if not errored:
                verdict = recorded_verdict(record)
                passed = verdict is not None and verdict
        queued: str | None = None
        squeue_known = at_case = False
        task, job_id, task_state = 0, "", ""
        task_error: str | None = None
        no_job: tuple[str, str] | None = None
        if record is None and index in given and given[index][0] in flyte:
            # No job, so no sbatch in flight nor a stale record: the task's
            # record is all there is (flyte.prepare.unfinished_tasks, #3150);
            # a task of an earlier submission never started is one the
            # workflow will not run, as batch_status's active rule reads it.
            sub_index, task, _sub = given[index]
            flyte_status = layout.read_task(sub_index, task)
            started = flyte_status is not None
            text = "" if flyte_status is None else flyte_status.state_text("")
            no_job = flyte_case_state(
                sub_index,
                task,
                started,
                text in ENDED_STATES,
                flyte_status is not None and flyte_status.is_at(index),
                text,
                None if flyte_status is None else flyte_status.error,
                bool(indices) and sub_index == indices[-1],
            )
        elif record is None and index in given and not given[index][2].has_job:
            # No job to ask squeue about, nor to name: never "job None" and
            # never missing while its sbatch is in flight or timed out (#1791).
            sub_index, _task, sub = given[index]
            at = sub.timed_out_at_text()
            no_job = no_job_case_state(
                sub_index,
                sbatch_timed_out(sub),
                sbatch_in_flight(sub),
                "" if at is None else at,
            )
        elif record is None and index in given:
            sub_index, task, sub = given[index]
            # squeue.get(sub_index).
            states: dict[int, str] | None = None
            if sub_index in squeue:
                states = squeue[sub_index]
            squeue_known = states is not None
            queued = None if states is None else states.get(task)
            task_read = layout.read_task(sub_index, task)
            status = TaskStatus({}) if task_read is None else task_read
            job_id = sub.job_text()
            # Only what case_state's branch reads of the status; a task file
            # that holds no JSON object reads as no status at all (#1630).
            if queued is not None and queued in ACTIVE_STATES:
                at_case = queued == "RUNNING" and status.is_at(index)
            elif squeue_known:
                task_state = status.state_text("never started")
                task_error = status.error
        if no_job is not None:
            state, message = no_job
        else:
            state, message = case_state(
                record is not None,
                errored,
                passed,
                index in given,
                queued,
                squeue_known,
                at_case,
                task,
                job_id,
                task_state,
                task_error,
                _ACTIVE_STATES,
            )
        if record is not None:
            out.append(
                CaseState(
                    index,
                    label,
                    stem,
                    overrides,
                    state,
                    result.get("message", ""),
                    True,
                    result.get("elapsed_seconds"),
                    record.get("host"),
                    record.get("job_id"),
                )
            )
        else:
            out.append(CaseState(index, label, stem, overrides, state, message))
    return out


def batch_status(batch_dir: Path) -> dict[str, Any] | None:
    """A SLURM batch's progress, or ``None`` when *batch_dir* holds none:
    its cases (``passed``, ``failed``, ``errored``, ``running``, ``pending``,
    ``missing`` or ``unknown``), its submissions with their jobs' and tasks'
    states (``squeue``), and whether it has been collected.  A submission
    whose record cannot be read is listed ``unreadable`` with a ``note``, as
    is one with no job id, which says why (``in_flight`` or
    ``sbatch_timed_out``, else a stale record; #1791).

    ``scheduler`` is ``"flyte"`` for a ``launcher=flyte`` batch (its
    manifest or its first submission's record says so, as the CLIs read
    it), else ``"slurm"``, and each submission names its own (a record may
    say ``"flyte"`` itself): a Flyte one has no job, so no ``squeue`` is
    asked and none of the rules for a record without a job id apply; its
    cases are where its tasks' records say: ``running`` while their task
    runs them, ``pending`` while it runs another case or has not started
    (of the latest submission), ``missing`` once it ended (``done``,
    ``failed`` or ``cancelled``) without their result or, of an earlier
    submission, never started; and it is active while a task of it runs, or, for the
    latest, has not started (as ``scenario-flyte resubmit`` refuses, #3150).

    No record is read through a symbolic link (the record's, or a directory's
    between it and *batch_dir*), which may name a file outside the viewer's
    base, as the session page reads none (``ui.cases._own_member``): such a
    case's outcome or task status is taken as missing, and such a submission
    record as unreadable (#2549)."""
    layout = BatchLayout(batch_dir, own_files=True)
    try:
        manifest = layout.read_manifest()
    except (FileNotFoundError, ValueError, OSError):
        return None
    squeue: dict[int, dict[int, str] | None] = {}
    submissions = []
    # As the CLIs decide it: the manifest, or the first submission's record
    # (flyte.prepare.is_flyte_batch).
    flyte_batch = manifest.is_flyte() or is_flyte_batch(layout)
    flyte: set[int] = set()
    indices = layout.submissions()
    for index in indices:
        sub = layout.submission_record(index)
        if sub is None:
            path = layout.submission(index)
            if path.exists():  # else removed since: its sbatch failed
                why = (
                    "cannot be read (empty, not JSON, or not a JSON object)"
                    if layout.own(path)
                    else "is reached through a symbolic link, which the viewer "
                    "does not read (#2549)"
                )
                submissions.append(
                    {
                        "index": index,
                        "unreadable": True,
                        "note": f"Its record {path} {why}: its job is not shown and "
                        "its cases count as not submitted by it.",
                        "job_id": None,
                        "collect_job_id": None,
                        "collect_error": None,
                        "cases": 0,
                        "active": False,
                        "squeue_unavailable": False,
                        "tasks": [],
                        "scheduler": FLYTE if flyte_batch else "slurm",
                    }
                )
            continue
        job = sub.get("job_id")
        is_flyte = flyte_batch or sub.get("scheduler") == FLYTE
        never: list[int] = []
        running: list[int] = []
        if is_flyte:
            # A Flyte workflow's: no job to ask squeue about (#3150).
            flyte.add(index)
            states: dict[int, str] | None = {}
        else:
            states = squeue_states(str(job)) if job else {}
        squeue[index] = states
        # Its sbatch has not returned yet; one that timed out has (#1791).
        timed_out = not is_flyte and not job and sbatch_timed_out(sub)
        in_flight = not is_flyte and not job and not timed_out and sbatch_in_flight(sub)
        submitted = sub.get("cases")
        tasks = []
        # None when they are not a list, a chunk that is not one runs no case
        # (SubmissionRecord.task_chunks, #2767).
        for task, chunk in enumerate(sub.task_chunks()):
            read_task = layout.read_task(index, task)
            status = read_task or TaskStatus({})
            if is_flyte:
                # Not ended, as flyte.prepare.unfinished_tasks reads it, but
                # of the record read above and of the tasks task_chunks()
                # gives, so a malformed ``chunks`` breaks nothing (#2767).
                if read_task is None:
                    never.append(task)
                elif read_task.state_text("") not in ENDED_STATES:
                    running.append(task)
            # Counted only when a list: a task's file a hand or another
            # version wrote may hold anything (#2767).
            done = status.get("done")
            tasks.append(
                {
                    "task": task,
                    "cases": chunk,
                    "squeue": None if states is None else states.get(task),
                    "state": status.get("state")
                    if status.has("state")
                    else "not started",
                    "host": status.get("host"),
                    "done": len(done) if isinstance(done, list) else 0,
                    "current": status.get("current"),
                    "error": status.get("error"),
                    "peak_rss_mb": status.get("peak_rss_mb"),
                }
            )
        if is_flyte:
            # Running, or the latest one's tasks not started yet: a task of
            # an earlier one never started is one the workflow will not run
            # (scenario-flyte resubmit's rule, #3150).
            active = bool(running) or (index == indices[-1] and bool(never))
            note: str | None = (
                "run by a Flyte workflow: no SLURM job; its tasks' states are "
                "their records' (follow it in the Flyte console)"
            )
        else:
            # One being submitted is followed as a queued one is.
            active = in_flight or (
                states is not None and any(s in ACTIVE_STATES for s in states.values())
            )
            # Why it has no job id: in flight, timed out or stale (#1791).
            note = None if job else no_job_note(sub)
        submissions.append(
            {
                "index": index,
                "job_id": job,
                "collect_job_id": sub.get("collect_job_id"),
                "collect_error": sub.get("collect_error"),
                "cases": len(submitted) if isinstance(submitted, list) else 0,
                "active": active,
                "squeue_unavailable": states is None,
                "tasks": tasks,
                "unreadable": False,
                "note": note,
                "sbatch_timed_out": bool(timed_out),
                "in_flight": bool(in_flight),
                "scheduler": FLYTE if is_flyte else "slurm",
            }
        )

    def case_entry(case: CaseState) -> dict[str, Any]:
        """The case as the viewer's API sends it, its keys in their order."""
        entry: dict[str, Any] = {
            "index": case.index,
            "label": case.label,
            "stem": case.stem,
            "overrides": case.overrides,
            "state": case.state,
            "message": case.message,
        }
        if case.recorded:
            entry["elapsed_seconds"] = case.elapsed_seconds
            entry["host"] = case.host
            entry["job_id"] = case.job_id
        return entry

    case_states = _case_states(layout, manifest, squeue, frozenset(flyte), indices)
    counts: dict[str, int] = {}
    for entry in case_states:
        counts[entry.state] = counts.get(entry.state, 0) + 1
    cases = [case_entry(entry) for entry in case_states]
    collected = layout.root / "collected.json"
    summary = batch_dir / "batch_results.json"
    return {
        "batch_dir": str(batch_dir),
        "created": manifest.get("created"),
        "scenario_names": manifest.get("scenario_names") or [],
        "launcher": manifest.get("launcher") or {},
        # Flyte's batches have no job to resubmit or cancel (#3150).
        "scheduler": FLYTE if flyte_batch else "slurm",
        "cases": cases,
        "counts": counts,
        "total": len(cases),
        "submissions": submissions,
        "active": any(s["active"] for s in submissions),
        "collected": layout.own(collected) and collected.is_file(),
        "summary": layout.own(summary) and summary.is_file(),
    }


#: What :func:`run_cli` returns when ``scenario-slurm`` could not be started
#: (an ``OSError``) or did not end in time, as a shell does: never 0 or 1, so
#: no action reads either as done, nor collect as "collected, a case failed"
#: (#1746).
NOT_STARTED = 127
TIMED_OUT = 124


def run_cli(args: list[str], timeout: float = 300.0) -> tuple[int, str]:
    """``scenario-slurm <args>``, run by this viewer's interpreter: its exit
    status and output; :data:`NOT_STARTED` or :data:`TIMED_OUT`, with why,
    when it could not be started or did not end within *timeout* seconds.

    The viewer's actions pass ``--own-files`` first, so that they act on no
    record reached through a symbolic link, as its panel shows none (#2549)."""
    command = [sys.executable, "-m", "autoware_carla_scenario.slurm.cli", *args]
    try:
        done = subprocess.run(  # noqa: S603
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return TIMED_OUT, str(exc)
    except OSError as exc:
        return NOT_STARTED, str(exc)
    return done.returncode, _joined(done.stdout, done.stderr)


def _stat_key(path: Path) -> tuple[int, int, int] | None:
    """What tells one ``collected.json`` from the next: ``write_json`` renames
    a new file over the old one, so its inode changes on every write."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def run_collect(batch_dir: Path, timeout: float = 300.0) -> tuple[bool, int, str]:
    """``scenario-slurm collect <batch_dir>``: whether it collected the batch,
    its exit status and output.

    Collected is exit 0 (every case passed), or exit 1 with
    ``slurm/collected.json`` written by this run: collect writes it last, so
    it is there only once the summary and ``batch_results.json`` are (#1746).
    Exit 1 alone is no evidence: ``scenario-slurm`` also exits 1 on an
    ``Error:`` (an unreadable manifest, an unwritable batch directory) and on
    a traceback.
    """
    collected = BatchLayout(batch_dir).root / "collected.json"
    before = _stat_key(collected)
    code, output = run_cli(["--own-files", "collect", str(batch_dir)], timeout)
    after = _stat_key(collected)
    ok = code == 0 or (code == 1 and after is not None and after != before)
    return ok, code, output
