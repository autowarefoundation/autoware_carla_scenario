"""``scenario-flyte``: what a Flyte workflow runs of a ``launcher=flyte``
batch (docs/flyte.md).

A batch prepared with ``scenario ... launcher=flyte`` is named by its output
directory, on storage every pod of the workflow mounts at the same path::

    scenario-flyte tasks    /mnt/acs/run-1        # JSON: the tasks to map over
    scenario-flyte run-task /mnt/acs/run-1 3      # task 3, on a CARLA of its own
    scenario-flyte collect  /mnt/acs/run-1        # summary, batch_results.json
    scenario-flyte resubmit /mnt/acs/run-1        # a new submission: the cases
                                                  # with no result

``run-task`` is the SLURM launcher's worker (``slurm.worker``), unchanged;
``collect`` its collector.  Light but for ``run-task``: no CARLA, no Hydra.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ..slurm.collect import collect, unfinished_cases
from ..slurm.manifest import BatchLayout
from ..slurm.status import named_cases
from .prepare import add_submission, is_flyte_batch, task_plan
from .settings import FlyteSettings

__all__ = ["main"]


def _flyte_layout(path: str) -> BatchLayout:
    """The batch in *path*, which must be a ``launcher=flyte`` one: told
    from its first submission's record, not its manifest, which holds every
    case's config.

    Raises:
        FileNotFoundError: *path* holds no batch.
        ValueError: It holds a SLURM batch, which ``scenario-slurm`` runs.
    """
    layout = BatchLayout(Path(path).expanduser().resolve())
    if not is_flyte_batch(layout):
        if not layout.manifest.exists():
            raise FileNotFoundError(
                f"{layout.batch_dir} holds no batch (no {layout.manifest})"
            )
        raise ValueError(
            f"{layout.batch_dir} holds a SLURM batch, not a launcher=flyte one: "
            "see it with scenario-slurm (docs/slurm.md)"
        )
    return layout


def _submission(layout: BatchLayout, given: int | None) -> int:
    """The submission *given*, or the latest.

    Raises:
        ValueError: The batch has no submission.
    """
    if given is not None:
        return given
    submissions = layout.submissions()
    if not submissions:
        raise ValueError(f"{layout.batch_dir} has no submission")
    return submissions[-1]


def _print_plan(layout: BatchLayout, index: int) -> None:
    print(json.dumps(task_plan(layout, index)))  # noqa: T201


def _tasks(args: argparse.Namespace) -> int:
    layout = _flyte_layout(args.batch_dir)
    _print_plan(layout, _submission(layout, args.submission))
    return 0


def _run_task(args: argparse.Namespace) -> int:
    layout = _flyte_layout(args.batch_dir)
    index = _submission(layout, args.submission)
    # Imported here: the worker imports the runner, CARLA's client among it.
    from ..slurm.worker import run_task  # noqa: PLC0415

    return run_task(layout.manifest, index, args.task)


def _resubmit(args: argparse.Namespace) -> int:
    layout = _flyte_layout(args.batch_dir)
    manifest = layout.read_manifest()
    # The options are checked first, on their own: an out-of-range one is
    # refused even when there is nothing to run again.
    settings = FlyteSettings.from_mapping(manifest["launcher"]).replace(
        cases_per_task=args.cases_per_task
    )
    if args.cases:
        # An unknown entry is said there.
        picked = named_cases(manifest, args.cases)
        if picked is None:
            return 1
        chosen = picked
    else:
        chosen = unfinished_cases(layout, failed=args.failed)
    if not chosen:
        print("Nothing to run again: every case has a verdict.", file=sys.stderr)  # noqa: T201
        return 0
    labels = [manifest["cases"][i]["label"] for i in chosen]
    print(  # noqa: T201
        f"Running again {len(chosen)} case(s): {', '.join(labels)}", file=sys.stderr
    )
    if args.dry_run:
        return 0
    index = add_submission(layout, settings, sorted(chosen))
    _print_plan(layout, index)
    return 0


def _parser() -> argparse.ArgumentParser:
    """The ``scenario-flyte`` argument parser; every option is in docs/flyte.md."""
    parser = argparse.ArgumentParser(
        prog="scenario-flyte",
        description="Run, collect or resubmit the tasks of a batch prepared "
        "with launcher=flyte (docs/flyte.md).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    batch_help = "the batch's output directory (its hydra.sweep.dir)"
    submission_help = (
        "the submission, by its index k (slurm/submissions/<k>.json; 0 is the "
        "first); default: the latest"
    )

    tasks = commands.add_parser(
        "tasks", help="print the tasks of a submission to map over, as JSON"
    )
    tasks.add_argument("batch_dir", help=batch_help)
    tasks.add_argument("--submission", type=int, default=None, help=submission_help)

    run_task = commands.add_parser(
        "run-task", help="run one task's cases, on a CARLA of its own"
    )
    run_task.add_argument("batch_dir", help=batch_help)
    run_task.add_argument("task", type=int, help="the task's index")
    run_task.add_argument("--submission", type=int, default=None, help=submission_help)

    collect_cmd = commands.add_parser(
        "collect", help="print the summary and write batch_results.json"
    )
    collect_cmd.add_argument("batch_dir", help=batch_help)

    resubmit = commands.add_parser(
        "resubmit",
        help="record a new submission of the cases with no result, or that "
        "errored, and print its tasks as JSON",
    )
    resubmit.add_argument("batch_dir", help=batch_help)
    resubmit.add_argument(
        "--failed", action="store_true", help="also the cases that ran and failed"
    )
    resubmit.add_argument(
        "--cases", default=None, help="these cases instead (labels or indices, a,b)"
    )
    resubmit.add_argument(
        "--cases-per-task",
        type=int,
        default=None,
        help="cases a task runs (at least 1); "
        "default: the batch's launcher.cases_per_task",
    )
    resubmit.add_argument(
        "--dry-run",
        action="store_true",
        help="print the cases it would run again, recording nothing",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """The ``scenario-flyte`` command."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "tasks":
            return _tasks(args)
        if args.command == "run-task":
            return _run_task(args)
        if args.command == "collect":
            return collect(_flyte_layout(args.batch_dir))
        return _resubmit(args)
    # As scenario-slurm: one line, not a traceback.
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)  # noqa: T201
        return 1


if __name__ == "__main__":
    sys.exit(main())
