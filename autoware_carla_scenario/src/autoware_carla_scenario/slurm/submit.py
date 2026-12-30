"""Submitting a batch's cases as a SLURM array, and following it (docs/slurm.md).

The submitting side of ``launcher=slurm``: :func:`submit_batch` is what
``scenario --multirun ... launcher=slurm`` ends in, once the batch is expanded,
labelled, built and checked as a local batch is.  It writes the manifest,
submits the array (:func:`submit_cases`) and, unless told not to wait, follows
it until it ends and collects it (:func:`follow`, :mod:`.follow`'s, as
:func:`after_submit` is).  ``scenario-slurm resubmit`` submits the cases
that did not finish again the same way.

Only the standard library here (and OmegaConf, inside :func:`submit_batch`):
the ``scenario-slurm`` commands import this without CARLA.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import sys
import time
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..json_finite import finite_json
from . import scripts

# Following a submission, and what a submitter says of it once submitted,
# are slurm.follow's; these are named here as they were before, and called
# here as deep in the stack as they were.
from .follow import after_submit as after_submit
from .follow import follow as follow
from .manifest import (
    MANIFEST_VERSION,
    BatchLayout,
    Manifest,
    config_files,
    sequential_stems,
    write_json,
)

# SLURM's command-line tools are run in slurm.queue (#1634); these are named
# here as they were before.
from .queue import ACTIVE_STATES as ACTIVE_STATES
from .queue import CANCEL_WAIT_SECONDS as CANCEL_WAIT_SECONDS
from .queue import SbatchOnOtherCluster as SbatchOnOtherCluster
from .queue import SbatchTimedOut as SbatchTimedOut
from .queue import _array_refused as _array_refused
from .queue import _chunks as _chunks
from .queue import _run_sbatch as _run_sbatch
from .queue import _wait_until_gone as _wait_until_gone
from .queue import cancel_jobs as cancel_jobs
from .queue import max_array_size as max_array_size
from .queue import squeue_states as squeue_states

# The job scripts and sbatch command lines are built in slurm.scripts (#732);
# these are named here as they were before.
from .scripts import CLI_MODULE as CLI_MODULE
from .scripts import REMOTE_EARLY_OUTPUT_DIR as REMOTE_EARLY_OUTPUT_DIR
from .scripts import WORKER_MODULE as WORKER_MODULE
from .scripts import ScriptInputs
from .scripts import _expand_ranges as _expand_ranges
from .scripts import _sbatch_output_dir
from .scripts import _shell_path as _shell_path
from .scripts import _write_script as _write_script
from .scripts import relative_batch_dir as relative_batch_dir
from .scripts import sbatch_command as sbatch_command
from .settings import (
    DEFAULT_MAX_ARRAY_SIZE,
    SlurmSettings,
    snapshot_environment,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig

__all__ = [
    "SubmitRefusedError",
    "callable_path",
    "collect_script",
    "follow",
    "job_script",
    "relative_batch_dir",
    "sbatch_command",
    "squeue_states",
    "submit_batch",
    "submit_cases",
]

logger = logging.getLogger(__name__)


class SubmitRefusedError(ValueError):
    """A batch :func:`submit_batch` refuses before it writes or submits
    anything: its settings or its output directory.  The user's to fix, so
    ``scenario`` prints it as one ``Error:`` line, not a crash (#3893)."""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def callable_path(fn: Callable[..., Any]) -> str:
    """``module:qualname`` of *fn*, which a worker imports to build its cases.

    Raises:
        ValueError: *fn* cannot be imported by name (a lambda, a nested
            function, something defined in ``__main__``).
    """
    module = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None)
    if not module or not qualname or module == "__main__" or "<" in qualname:
        raise ValueError(
            "launcher=slurm runs each case in a SLURM task, which imports "
            f"build_scenario_fn by name, and {fn!r} has none a task could import "
            "(define it at module level in an importable module)"
        )
    return f"{module}:{qualname}"


def _resolved(cfg: "DictConfig") -> dict[str, Any] | None:
    """*cfg* resolved to plain data, or ``None`` when it does not resolve here.

    The data is in JSON's own types, as the manifest holds it (``write_json``
    writes it with ``json``): a mapping key that is not a string (YAML
    ``speeds: {1: 10}`` keeps the int ``1``) is the string JSON makes of it,
    so the manifest's ``files``, computed from it, name a path under such a
    key as the worker looks it up (#2674).  A float that is not finite
    (``traffic_light_sight_distance_m: .inf``) is ``None``, as strict JSON
    holds it (:func:`.manifest.write_json` writes no ``Infinity``, #2819); the
    worker compares its own config so too (``worker._check_same_config``).
    """
    from omegaconf import OmegaConf  # noqa: PLC0415

    try:
        container = OmegaConf.to_container(cfg, resolve=True)
    except Exception:  # noqa: BLE001 - only the worker's cross-check is lost
        logger.warning("A case's config does not resolve here", exc_info=True)
        return None
    if not isinstance(container, dict):
        return None
    return cast(
        dict[str, Any],
        finite_json(json.loads(json.dumps(container, ensure_ascii=False))),
    )


def _refuse_line_break(output_dir: Path) -> None:
    """Refuse a batch directory holding a line break, before anything is
    written: the job and collect scripts, sbatch's --output and the commands
    that print it each take the directory as one line (#2740).

    Raises:
        ValueError: *output_dir* holds a ``\\n`` or a ``\\r``.
    """
    text = str(output_dir)
    if "\n" in text or "\r" in text:
        raise ValueError(
            f"launcher=slurm: the batch's output directory {text!r} holds a "
            "line break, which a job script or an sbatch option cannot hold; "
            "choose a directory without one"
        )


def submit_batch(
    *,
    scenario_names: list[str],
    cases: Sequence[tuple[str, list[str]]],
    labels: list[str],
    case_overrides: list[list[str]],
    configs: Sequence["DictConfig"],
    scenario_classes: list[str],
    overrides: list[str],
    expand: bool,
    output_dir: Path,
    build_scenario_fn: Callable[..., Any] | None = None,
    wait: bool | None = None,
    batch_settings: dict[str, Any] | None = None,
) -> int:
    """Submit a built and checked batch as a SLURM array; the exit status.

    *cases*, *labels*, *case_overrides* and *configs* are what ``run_batch``
    made of the command line, one per case, and *scenario_classes* the class
    of the scenario each built.  The outputs go to *output_dir* as a local
    batch's would.  *wait* overrides ``launcher.wait``.  *batch_settings* is
    which cases decide the batch-level settings
    (``examples.run.batch_settings_cases``): every task decides them from
    those, as a local batch does, whichever cases it runs.

    Raises:
        SubmitRefusedError: The launcher settings or *output_dir* are
            refused, before anything is written.
    """
    layout = BatchLayout(output_dir)
    cwd = os.getcwd()
    remote: dict[str, Any] = {}
    try:
        _refuse_line_break(output_dir)
        refuse_existing_batch(layout)
        settings = SlurmSettings.from_mapping(batch_launcher(configs))
        if wait is not None:
            settings = settings.replace(wait=wait)
        if settings.remote_cwd is not None:
            remote["batch_dir_relative"] = relative_batch_dir(output_dir, cwd)
        else:
            # Refused before anything is written, not at sbatch (#2601).
            _sbatch_output_dir(layout.logs)
    except (ValueError, FileExistsError) as exc:
        raise SubmitRefusedError(str(exc)) from exc
    manifest = batch_manifest(
        # Version 1 unless the jobs need what version 2 adds (remote_cwd).
        version=MANIFEST_VERSION if remote else 1,
        output_dir=output_dir,
        remote=remote,
        cwd=cwd,
        scenario_names=scenario_names,
        overrides=overrides,
        expand=expand,
        build_scenario_fn=build_scenario_fn,
        launcher=settings.to_dict(),
        env=snapshot_environment(
            settings.env_passthrough, explicit=settings.env.keys()
        ),
        batch_settings=batch_settings,
        cases=manifest_cases(
            cases=cases,
            labels=labels,
            case_overrides=case_overrides,
            configs=configs,
            scenario_classes=scenario_classes,
        ),
    )
    # Only the user's: it holds the recorded environment (write_json, 0600).
    write_json(layout.manifest, manifest)
    index = submit_cases(layout, manifest, settings, list(range(len(labels))))
    return after_submit(layout, index, settings)


def refuse_existing_batch(
    layout: BatchLayout, kind: str = "SLURM", tool: str | None = "scenario-slurm"
) -> None:
    """Refuse a directory that holds a batch already; *kind* and *tool* are
    the launcher's name and command, as the error names them (no command, for
    a launcher that has none to run cases again).

    Raises:
        FileExistsError: *layout* has a manifest: a fresh batch only.
    """
    if layout.manifest.exists():
        # A fresh batch only: a resubmit adds a submission to the existing
        # manifest (submit_cases), and never comes here.  Writing over another
        # batch's manifest would hand its tasks this batch's cases (#1223).
        output_dir = layout.batch_dir
        again = ""
        if tool is not None:
            target = shlex.quote(str(output_dir))
            again = (
                " (to run some of that batch's cases again: "
                f"{tool} resubmit {target})"
            )
        raise FileExistsError(
            f"{output_dir} already holds a {kind} batch ({layout.manifest}); "
            f"a new batch needs a directory of its own{again}"
        )


def batch_launcher(configs: Sequence["DictConfig"]) -> dict[str, Any]:
    """The ``launcher`` settings every case of the batch shares, resolved
    (``{}`` when they have none, or none that is a mapping).

    Raises:
        ValueError: The cases' launcher settings differ.
    """
    from omegaconf import OmegaConf  # noqa: PLC0415

    launchers = [
        OmegaConf.to_container(cfg.launcher, resolve=True) if "launcher" in cfg else {}
        for cfg in configs
    ]
    if any(launcher != launchers[0] for launcher in launchers):
        raise ValueError(
            "batch scenarios must share their launcher settings; set launcher.* "
            "on the command line rather than in a scenario's config"
        )
    first = launchers[0]
    return cast(dict[str, Any], first) if isinstance(first, dict) else {}


def manifest_cases(
    *,
    cases: Sequence[tuple[str, list[str]]],
    labels: list[str],
    case_overrides: list[list[str]],
    configs: Sequence["DictConfig"],
    scenario_classes: list[str],
) -> list[dict[str, Any]]:
    """The manifest's ``cases``: each case's scenario, overrides, label, file
    stem and resolved config, and the files that config names."""
    stems = sequential_stems(scenario_classes)
    resolved = [_resolved(cfg) for cfg in configs]
    digests: dict[str, str] = {}
    return [
        {
            "index": index,
            "label": label,
            "scenario": name,
            "overrides": list(case),
            "case_overrides": list(own),
            "scenario_class": scenario_class,
            "stem": stem,
            "config": config,
            # The files the config names, by content: a node may see them
            # at other paths (worker._check_same_config).
            "files": config_files(config, digests),
        }
        for index, ((name, case), label, own, scenario_class, stem, config) in (
            enumerate(
                zip(cases, labels, case_overrides, scenario_classes, stems, resolved)
            )
        )
    ]


def batch_manifest(
    *,
    version: int,
    output_dir: Path,
    cwd: str,
    scenario_names: list[str],
    overrides: list[str],
    expand: bool,
    build_scenario_fn: Callable[..., Any] | None,
    launcher: dict[str, Any],
    env: dict[str, str],
    batch_settings: dict[str, Any] | None,
    cases: list[dict[str, Any]],
    remote: dict[str, Any] | None = None,
    scheduler: str | None = None,
) -> dict[str, Any]:
    """The batch's manifest (``slurm/manifest.json``, docs/slurm.md): what
    every task reads.  *scheduler* is ``flyte`` for a ``launcher=flyte`` batch
    (docs/flyte.md), ``local`` for one run here in several jobs, ``None`` for a
    SLURM one, whose manifest names none."""
    return {
        "version": version,
        **({} if scheduler is None else {"scheduler": scheduler}),
        "created": _now(),
        "batch_dir": str(output_dir),
        **(remote or {}),
        "cwd": cwd,
        "python": sys.executable,
        "argv": list(sys.argv),
        "scenario_names": list(scenario_names),
        "overrides": list(overrides),
        "expand": bool(expand),
        "build_scenario_fn": (
            None if build_scenario_fn is None else callable_path(build_scenario_fn)
        ),
        # The submitting process checked every case (once a config shape); the
        # tasks build the same configs and do not check them again.
        "typechecked": True,
        "launcher": launcher,
        "env": env,
        # Which cases decide the batch's queue, Rerun converter, canvas and
        # metrics (examples.run.batch_settings_cases).  An older worker
        # ignores it, and decides them from its own cases as it always did.
        **({} if batch_settings is None else {"batch_settings": batch_settings}),
        "cases": cases,
    }


def _script_inputs(
    manifest: dict[str, Any] | Manifest, *, python: bool, cwd: bool, env: Any
) -> ScriptInputs:
    """What the scripts read of *manifest*, as they read it before #732.

    The manifest's values are handed over as they are, so that a script
    fails, or not, as it did when it read the manifest itself: *python* and
    *cwd* say whether the script indexes that key (a ``KeyError`` here when
    the manifest lacks it), *env* is what it read as the environment.
    """
    return ScriptInputs(
        python=manifest["python"] if python else manifest.get("python", ""),
        cwd=manifest["cwd"] if cwd else manifest.get("cwd", ""),
        env=env,
        batch_dir_relative=manifest.get("batch_dir_relative"),
    )


def job_script(
    layout: BatchLayout,
    manifest: dict[str, Any] | Manifest,
    settings: SlurmSettings,
    submission: int,
) -> str:
    """The shell script every task of submission *submission* runs
    (:func:`.scripts.job_script`)."""
    inputs = _script_inputs(
        manifest,
        python=not settings.python,
        cwd=settings.remote_cwd is None,
        env=manifest.get("env", {}),
    )
    return scripts.job_script(layout, inputs, settings, submission)


def collect_script(
    manifest: dict[str, Any] | Manifest,
    settings: SlurmSettings,
    layout: BatchLayout | None = None,
) -> str:
    """The script of the job collecting the batch once its array has ended
    (:func:`.scripts.collect_script`); *layout* is the batch's, which a batch
    submitted without ``remote_cwd`` needs."""
    inputs = _script_inputs(
        manifest,
        python=not settings.python,
        cwd=settings.remote_cwd is None,
        env=manifest.get("env") or {},
    )
    return scripts.collect_script(inputs, settings, layout)


def _collect_command(
    layout: BatchLayout,
    manifest: dict[str, Any] | Manifest,
    settings: SlurmSettings,
    job: str,
    script: Path | None = None,
) -> list[str]:
    """The ``sbatch`` command of the job collecting the batch after *job*,
    running *script* (:func:`.scripts._collect_command`)."""
    inputs = _script_inputs(
        manifest, python=False, cwd=settings.remote_cwd is None, env={}
    )
    return scripts._collect_command(layout, inputs, settings, job, script)


def new_submission(
    case_indices: list[int],
    chunks: list[list[int]],
    launcher: dict[str, Any],
    **extra: Any,
) -> dict[str, Any]:
    """A submission's record before its index is reserved: its cases, the
    chunk each task runs, the launcher settings, and no job yet; *extra*
    after them (a Flyte submission's ``scheduler``, docs/flyte.md)."""
    return {
        "index": None,
        "created": _now(),
        "submitted_at": time.time(),
        "cases": list(case_indices),
        "chunks": chunks,
        "launcher": launcher,
        "job_id": None,
        "collect_job_id": None,
        **extra,
    }


def make_task_dirs(layout: BatchLayout) -> None:
    """The directories a batch's tasks write into: their logs, their
    statuses and their cases' outcomes."""
    layout.logs.mkdir(parents=True, exist_ok=True)
    (layout.root / "tasks").mkdir(parents=True, exist_ok=True)
    (layout.root / "results").mkdir(parents=True, exist_ok=True)


def _keep_unanswered(
    layout: BatchLayout,
    index: int,
    submission: dict[str, Any],
    interrupted: bool,
) -> None:
    """Keep the record of submission *index*, whose sbatch timed out or was
    *interrupted*: the job may have been taken (#1786, #3379).

    The record its tasks read stays, job_id None, so it counts as in flight
    (refusing resubmits) until SBATCH_IN_FLIGHT_SECONDS, and its index is not
    reused.  It says that sbatch timed out (#1791) -- an interrupted one is
    marked so too, and ``sbatch_interrupted`` -- so status, wait, collect and
    the viewer tell it from one whose sbatch has not returned yet; written
    atomically, so a task reading its chunk never sees half a record."""
    submission["sbatch_timed_out"] = True
    submission["sbatch_timed_out_at"] = _now()
    if interrupted:
        submission["sbatch_interrupted"] = True
    try:
        write_json(layout.submission(index), submission)
    except OSError:
        logger.warning(
            "Could not record in %s that sbatch %s",
            layout.submission(index),
            "was interrupted" if interrupted else "timed out",
            exc_info=True,
        )


def _keep_other_cluster(
    layout: BatchLayout,
    index: int,
    submission: dict[str, Any],
    exc: SbatchOnOtherCluster,
) -> None:
    """Keep the record of submission *index*, whose sbatch queued its job on
    another cluster (#3673): the job is queued, and its tasks read their
    chunks from this record.  It names the job (``job_id``) and its
    ``cluster``, which keeps the index reserved, refuses resubmits while it is
    there (``status.busy_reason``) and has ``status`` and ``cancel`` say how
    to see and cancel the job; nothing asks the default cluster's squeue or
    scancel about it."""
    submission["job_id"] = exc.job
    submission["cluster"] = exc.cluster
    try:
        write_json(layout.submission(index), submission)
    except OSError:
        logger.warning(
            "Could not record in %s that sbatch queued job %s on cluster %s",
            layout.submission(index),
            exc.job,
            exc.cluster,
            exc_info=True,
        )


def submit_cases(
    layout: BatchLayout,
    manifest: dict[str, Any] | Manifest,
    settings: SlurmSettings,
    case_indices: list[int],
    before_sbatch: Callable[[int], None] | None = None,
) -> int:
    """Submit *case_indices* of the batch as one array; the submission's index.

    The submission's index is reserved first, its record created exclusively
    (:meth:`BatchLayout.reserve_submission`), so that two submitters of one
    batch at once each get their own (#1352).  *before_sbatch*, given that
    index, runs next; should it raise, nothing is submitted.  A resubmit
    checks there that no other submission of the batch is in flight
    (``scenario-slurm resubmit``).  Whatever fails before the job id is
    known removes the record, and with it the reservation -- except an
    sbatch that timed out, or was interrupted (a ``KeyboardInterrupt`` or
    ``SystemExit``, #3379) while it ran, which SLURM may have taken all the
    same: that record is kept, marked ``sbatch_timed_out``; and an sbatch
    that queued the job on another cluster (#3673), whose record is kept,
    naming the job and its ``cluster``.

    The cases are split into tasks of ``launcher.cases_per_task`` (in order),
    which SLURM runs at most ``launcher.array_parallelism`` at a time.  Without
    ``cases_per_task``, into no more tasks than the cluster's ``MaxArraySize``
    (:func:`max_array_size`).

    Raises:
        RuntimeError: ``launcher.cases_per_task`` makes more tasks than
            ``MaxArraySize`` allows (nothing is submitted), or sbatch refused
            the array (its submission record removed).
        SbatchTimedOut: sbatch did not return in time (a RuntimeError); the
            submission record is kept, as the job may have been taken.
        SbatchOnOtherCluster: sbatch queued the job on another cluster (a
            RuntimeError); the submission record is kept, naming the job.
        KeyboardInterrupt, SystemExit: raised while sbatch ran, they keep
            the submission record as a timeout does (#3379); raised before,
            they remove it.
    """
    if not case_indices:
        raise ValueError("no case to submit")
    limit = max_array_size()
    size = settings.chunk_size(len(case_indices), limit)
    chunks = _chunks(list(case_indices), size)
    if len(chunks) > limit:
        least = -(-len(case_indices) // limit)
        raise RuntimeError(
            f"{len(case_indices)} case(s) at launcher.cases_per_task={size} make "
            f"{len(chunks)} array tasks, more than the cluster's MaxArraySize "
            f"({limit}) allows: set launcher.cases_per_task to at least {least}, "
            "or unset it to have the cases spread within the limit (docs/slurm.md)"
        )
    submission = new_submission(case_indices, chunks, settings.to_dict())
    # Written before sbatch: a task that starts at once reads its chunk here.
    # Created exclusively, which reserves the index; job_id None until
    # sbatch returns marks it in flight (manifest.sbatch_in_flight).
    index = layout.reserve_submission(submission)
    sbatch_started = False
    try:
        script = layout.job_script(index)
        _write_script(script, job_script(layout, manifest, settings, index))
        make_task_dirs(layout)
        if before_sbatch is not None:
            before_sbatch(index)
        command = sbatch_command(layout, settings, script, len(chunks))
        submission["sbatch"] = command
        sbatch_started = True
        submission["job_id"] = _run_sbatch(command)
    except SbatchTimedOut:
        _keep_unanswered(layout, index, submission, interrupted=False)
        raise
    except SbatchOnOtherCluster as exc:
        _keep_other_cluster(layout, index, submission, exc)
        raise SbatchOnOtherCluster(
            f"{exc}\n  Its submission record ({layout.submission(index)}) is "
            "kept, naming the job and its cluster, so that its tasks run the "
            "cases they were given. launcher=slurm cannot tell when that job "
            "ends: every resubmit of this batch needs --force (once the job "
            "has ended or been cancelled) while the record is there",
            exc.job,
            exc.cluster,
        ) from exc
    except RuntimeError as exc:
        layout.submission(index).unlink(missing_ok=True)
        if not _array_refused(str(exc)):
            raise
        # The limit scontrol did not tell (#1347): say what to change.
        raise RuntimeError(
            f"{exc}\n  The array has {len(chunks)} task(s) of up to {size} "
            f"case(s); a cluster's MaxArraySize (`scontrol show config`, "
            f"{DEFAULT_MAX_ARRAY_SIZE} by default) caps an array's tasks: set "
            "launcher.cases_per_task so that fewer tasks run the cases "
            "(docs/slurm.md)"
        ) from exc
    except BaseException as exc:
        if sbatch_started and not isinstance(exc, Exception):
            # A Ctrl-C or SIGTERM (KeyboardInterrupt, or a SystemExit) while
            # sbatch ran leaves the doubt a timeout does (#3379): keep it.
            _keep_unanswered(layout, index, submission, interrupted=True)
        else:
            layout.submission(index).unlink(missing_ok=True)
        raise
    write_json(layout.submission(index), submission)
    print(  # noqa: T201
        f"SLURM job {submission['job_id']}: {len(case_indices)} case(s) in "
        f"{len(chunks)} task(s) of up to {len(chunks[0])} case(s), "
        + (
            f"{settings.array_parallelism} at a time"
            if settings.array_parallelism is not None
            else "as many at a time as SLURM runs"
        )
        + f"; outputs in {layout.batch_dir}",
        flush=True,
    )
    if not settings.wait and settings.collect_job:
        collect_path = layout.root / "jobs" / f"{index}-collect.sh"
        try:
            # Inside the try: the array is submitted already, so a script
            # that cannot be written is reported like a refused sbatch.
            _write_script(collect_path, collect_script(manifest, settings, layout))
            collect = _collect_command(
                layout, manifest, settings, submission["job_id"], collect_path
            )
            submission["collect_sbatch"] = collect
            submission["collect_job_id"] = _run_sbatch(collect)
        except (RuntimeError, OSError) as exc:
            if isinstance(exc, SbatchOnOtherCluster):
                # Queued all the same (#3673): named, for `cancel` to say so.
                submission["collect_job_id"] = exc.job
                submission["collect_cluster"] = exc.cluster
            # The array runs all the same: say how to collect it by hand.
            submission["collect_error"] = str(exc)
            target = shlex.quote(str(layout.batch_dir))
            collector = (
                f"went to cluster {exc.cluster} (job {exc.job}), where it does "
                "not follow the array"
                if isinstance(exc, SbatchOnOtherCluster)
                else "was not"
            )
            print(  # noqa: T201
                f"Error: SLURM job {submission['job_id']} (the batch's array) was "
                f"submitted, but the job collecting it {collector}: {exc}\n"
                f"  follow and collect it: scenario-slurm wait {target}\n"
                f"  or once it ends:       scenario-slurm collect {target}",
                file=sys.stderr,
                flush=True,
            )
        write_json(layout.submission(index), submission)
    return index
