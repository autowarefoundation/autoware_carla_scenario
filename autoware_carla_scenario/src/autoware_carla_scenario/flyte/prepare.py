"""Prepare a ``launcher=flyte`` batch: its manifest and its tasks, submitting
nothing (docs/flyte.md).

The batch is expanded, labelled, built and checked by ``examples.run`` as a
SLURM batch is; here it writes the same manifest (``slurm/manifest.json``,
naming ``"scheduler": "flyte"``) and a submission record splitting its cases
into tasks, which a Flyte workflow then runs, one ``scenario-flyte run-task``
each, and collects with ``scenario-flyte collect``.
"""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..slurm.collect import _STOPPED_TASK_STATES
from ..slurm.manifest import BatchLayout, read_json, write_json
from ..slurm.queue import _chunks
from ..slurm.submit import (
    batch_manifest,
    make_task_dirs,
    manifest_cases,
    new_submission,
    refuse_existing_batch,
)
from .settings import FLYTE, FlyteSettings

if TYPE_CHECKING:
    from omegaconf import DictConfig

__all__ = [
    "ENDED_STATES",
    "add_submission",
    "is_flyte_batch",
    "prepare_batch",
    "task_plan",
    "unfinished_tasks",
]

#: The states a task's record ends in (``slurm.worker``'s ``run_task``): any
#: other is a task still running, or one whose pod was killed before it
#: could say how it ended.
ENDED_STATES = frozenset({"done"}) | _STOPPED_TASK_STATES


def is_flyte_batch(layout: BatchLayout) -> bool:
    """Whether *layout* holds a ``launcher=flyte`` batch: its first
    submission's record, which is small, says ``"scheduler": "flyte"``
    (the manifest, which holds every case's config, says so too, for
    ``collect``).  ``False`` for a SLURM batch, a batch with no submission,
    and one whose record cannot be read."""
    submissions = layout.submissions()
    if not submissions:
        return False
    path = layout.submission(submissions[0])
    if not layout.own(path):
        return False
    # Read here, not with layout.submission_record(), which warns of a
    # record it cannot read: scenario-slurm asks this of every batch, and
    # says nothing more of a SLURM one than it did.
    try:
        record = read_json(path)
    except (OSError, ValueError, RecursionError):
        return False
    return isinstance(record, dict) and record.get("scheduler") == FLYTE


def add_submission(
    layout: BatchLayout, settings: FlyteSettings, case_indices: list[int]
) -> int:
    """Record *case_indices* of the batch as a new submission, split into
    tasks of ``settings.chunk_size`` cases (in order); its index.

    The record is a SLURM submission's (``slurm.submit.new_submission``),
    with ``"scheduler": "flyte"`` and no job id: the tasks read their cases
    from it (``slurm.worker``), and ``collect`` which task was to run each.

    Raises:
        ValueError: *case_indices* is empty.
    """
    if not case_indices:
        raise ValueError("no case to run")
    chunks = _chunks(case_indices, settings.chunk_size(len(case_indices)))
    submission = new_submission(
        case_indices, chunks, settings.to_dict(), scheduler=FLYTE
    )
    make_task_dirs(layout)
    index = layout.reserve_submission(submission)
    write_json(layout.submission(index), submission)
    return index


def task_plan(layout: BatchLayout, index: int) -> dict[str, Any]:
    """What a workflow maps over for submission *index*: the batch's
    directory, the submission, and its tasks' indices
    (``scenario-flyte tasks``).

    Raises:
        ValueError: The submission's record is missing or cannot be read.
    """
    record = layout.submission_record(index)
    if record is None:
        raise ValueError(
            f"the submission record {layout.submission(index)} is missing or "
            "cannot be read"
        )
    return {
        "batch_dir": str(layout.batch_dir),
        "submission": index,
        "cases": record.size_of("cases"),
        "tasks": list(range(len(record.chunk_list()))),
    }


def unfinished_tasks(layout: BatchLayout, index: int) -> tuple[list[int], list[int]]:
    """The tasks of submission *index* that have not ended: those with no
    record of their own it can read (never started, or not yet: a
    ``map_task`` still starting them), and those whose record is in no state of
    :data:`ENDED_STATES` (running, or killed outright, a pod's OOM kill or
    its node lost, before it could say so).

    A task Flyte is about to retry has ended (``failed``) until its retry
    starts: these files cannot tell it from one Flyte gave up on.

    Raises:
        ValueError: The submission's record is missing or cannot be read.
    """
    record = layout.submission_record(index)
    if record is None:
        raise ValueError(
            f"the submission record {layout.submission(index)} is missing or "
            "cannot be read"
        )
    never: list[int] = []
    running: list[int] = []
    for task in range(len(record.chunk_list())):
        status = layout.read_task(index, task)
        if status is None:
            never.append(task)
        elif status.state_text("") not in ENDED_STATES:
            running.append(task)
    return never, running


def prepare_batch(
    *,
    settings: FlyteSettings,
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
    """Write a built and checked batch's manifest and its first submission,
    to be run by a Flyte workflow; the exit status (0).

    *settings* are the batch's ``launcher.*``, read before it was built; the
    rest are :func:`..slurm.submit.submit_batch`'s, which a ``launcher=slurm``
    batch is given.  Nothing is submitted: the workflow reads the tasks to
    map over with ``scenario-flyte tasks``.

    Raises:
        FileExistsError: *output_dir* holds a batch already.
    """
    layout = BatchLayout(output_dir)
    refuse_existing_batch(layout, "Flyte", "scenario-flyte")
    manifest = batch_manifest(
        version=1,
        scheduler=FLYTE,
        output_dir=output_dir,
        cwd=os.getcwd(),
        scenario_names=scenario_names,
        overrides=overrides,
        expand=expand,
        build_scenario_fn=build_scenario_fn,
        launcher=settings.to_dict(),
        # The pods' environment is the workflow's (its image, its pod
        # template): nothing of this one's is recorded.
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
    # Only the user's, as a SLURM batch's (write_json, 0600).
    write_json(layout.manifest, manifest)
    index = add_submission(layout, settings, list(range(len(labels))))
    size = settings.chunk_size(len(labels))
    tasks = -(-len(labels) // size)
    target = shlex.quote(str(layout.batch_dir))
    print(  # noqa: T201
        f"Flyte batch: {len(labels)} case(s) in {tasks} task(s) of up to {size} "
        f"case(s); outputs in {layout.batch_dir}\n"
        f"  tasks to map over: scenario-flyte tasks {target}\n"
        f"  run task N:        scenario-flyte run-task {target} N "
        f"--submission {index}\n"
        f"  then collect:      scenario-flyte collect {target}",
        file=sys.stderr,
        flush=True,
    )
    return 0
