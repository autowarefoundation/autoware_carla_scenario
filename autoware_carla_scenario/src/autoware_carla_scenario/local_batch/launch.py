"""Run a built and checked batch here, in several jobs at once (docs/usage.md).

The batch's directory gets what a SLURM batch's does (``slurm/``: the
manifest, one submission splitting the cases over the jobs, each job's log,
status and outcomes), and the summary the SLURM collector writes, which is the
one a batch of one job writes.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..slurm.collect import collect
from ..slurm.manifest import BatchLayout, recorded_outcome, write_json
from ..slurm.submit import (
    batch_manifest,
    make_task_dirs,
    manifest_cases,
    new_submission,
    refuse_existing_batch,
)
from .settings import LOCAL, LocalSettings

if TYPE_CHECKING:
    from omegaconf import DictConfig

__all__ = ["run_jobs"]

logger = logging.getLogger(__name__)

#: How long a job is given to end its case and stop its CARLA once told to.
STOP_GRACE_SECONDS = 30.0
_POLL_SECONDS = 0.2
#: How much of a failed job's log is shown.
_LOG_TAIL_LINES = 30


def run_jobs(
    *,
    settings: LocalSettings,
    scenario_names: list[str],
    cases: Sequence[tuple[str, list[str]]],
    labels: list[str],
    case_overrides: list[list[str]],
    configs: Sequence[DictConfig],
    scenario_classes: list[str],
    overrides: list[str],
    expand: bool,
    output_dir: Path,
    build_scenario_fn: Callable[..., Any] | None = None,
    batch_settings: dict[str, Any] | None = None,
) -> int:
    """Run the batch in ``settings.jobs`` jobs and print its summary; 0 when
    every case passed, 1 otherwise.

    The arguments are :func:`..slurm.submit.submit_batch`'s, which a
    ``launcher=slurm`` batch is given.  An interrupt (Ctrl-C, or the SIGTERM
    ``scenario`` turns into one) stops every job, and propagates; the cases that
    ended keep their outcomes, and ``scenario-gate`` refuses the batch.

    Raises:
        FileExistsError: *output_dir* holds a batch already.
    """
    layout = BatchLayout(output_dir)
    refuse_existing_batch(layout, "parallel local", None)
    chunks = settings.chunks(len(labels))
    manifest = batch_manifest(
        version=1,
        scheduler=LOCAL,
        output_dir=output_dir,
        cwd=os.getcwd(),
        scenario_names=scenario_names,
        overrides=overrides,
        expand=expand,
        build_scenario_fn=build_scenario_fn,
        launcher=settings.to_dict(),
        # The jobs inherit this process's.
        env={},
        batch_settings=batch_settings,
        cases=manifest_cases(
            cases=cases,
            labels=labels,
            case_overrides=case_overrides,
            configs=configs,
            scenario_classes=scenario_classes,
        ),
    )
    write_json(layout.manifest, manifest)
    make_task_dirs(layout)
    submission = new_submission(
        list(range(len(labels))), chunks, settings.to_dict(), scheduler=LOCAL
    )
    index = layout.reserve_submission(submission)
    write_json(layout.submission(index), submission)
    logger.info(
        "Running %d case(s) in %d job(s); their logs are in %s",
        len(labels),
        len(chunks),
        layout.logs,
    )
    _run(layout, index, len(chunks), labels)
    return collect(layout)


def _log_path(layout: BatchLayout, index: int, job: int) -> Path:
    return Path(layout.logs) / f"local-{index}_{job}.log"


def _run(layout: BatchLayout, index: int, jobs: int, labels: list[str]) -> None:
    """Start the jobs of submission *index* and wait for them all, logging
    each case as it ends."""
    processes: list[subprocess.Popen[bytes]] = []
    pending = set(range(len(labels)))
    try:
        for job in range(jobs):
            with _log_path(layout, index, job).open("wb") as log:
                processes.append(
                    subprocess.Popen(  # noqa: S603
                        [
                            sys.executable,
                            "-m",
                            "autoware_carla_scenario.local_batch.job",
                            str(layout.manifest),
                            str(index),
                            str(job),
                            str(os.getpid()),
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        # A Ctrl-C is this process's to pass on, once.
                        start_new_session=True,
                    )
                )
        while any(process.poll() is None for process in processes):
            time.sleep(_POLL_SECONDS)
            _log_ended(layout, pending, labels)
        _log_ended(layout, pending, labels)
    finally:
        _stop(processes)
    for job, process in enumerate(processes):
        if process.returncode:
            path = _log_path(layout, index, job)
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            logger.error(
                "Job %d exited with %d. The end of its log, %s:\n%s",
                job,
                process.returncode,
                path,
                "\n".join(lines[-_LOG_TAIL_LINES:]),
            )


def _log_ended(layout: BatchLayout, pending: set[int], labels: list[str]) -> None:
    """Log the cases of *pending* that have an outcome, and take them off it."""
    for case in sorted(pending):
        # Looked for first: reading each case's every time costs more.
        if not layout.result(case).exists():
            continue
        record = layout.read_result(case)
        if record is None:
            continue
        pending.discard(case)
        logger.info(
            "[%d/%d] %s: %s",
            len(labels) - len(pending),
            len(labels),
            labels[case],
            "error" if record.errored else recorded_outcome(record) or "no verdict",
        )


def _stop(processes: Sequence[subprocess.Popen[bytes]]) -> None:
    """End the jobs that still run: SIGTERM, which a job stops its CARLA on,
    and SIGKILL after :data:`STOP_GRACE_SECONDS` or a second interrupt."""
    running = [process for process in processes if process.poll() is None]
    if not running:
        return
    logger.warning("Stopping %d job(s)", len(running))
    for process in running:
        process.terminate()
    deadline = time.monotonic() + STOP_GRACE_SECONDS
    try:
        for process in running:
            process.wait(max(deadline - time.monotonic(), 0.0))
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        logger.warning("Killing the job(s) that did not stop")
    finally:
        for process in running:
            if process.poll() is None:
                # The job alone: its CARLA's watchdog, in the same group, stops CARLA.
                os.kill(process.pid, signal.SIGKILL)
                process.wait()
