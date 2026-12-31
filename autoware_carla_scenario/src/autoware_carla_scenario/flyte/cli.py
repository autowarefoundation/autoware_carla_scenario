"""``scenario-flyte``: what a Flyte workflow runs of a ``launcher=flyte``
batch (docs/flyte.md).

A batch prepared with ``scenario ... launcher=flyte`` is named by its output
directory, on storage every pod of the workflow mounts at the same path::

    scenario-flyte tasks    /mnt/acs/run-1        # JSON: the tasks to map over
    scenario-flyte run-task /mnt/acs/run-1 3      # task 3, on a CARLA of its own
    scenario-flyte collect  /mnt/acs/run-1        # summary, batch_results.json
    scenario-flyte resubmit /mnt/acs/run-1        # a new submission: the cases
                                                  # with no result

``run-task`` is the SLURM launcher's worker (``slurm.worker``), unchanged,
run in the directory the batch was prepared from, as the SLURM job script
runs it; ``collect`` its collector.  Light but for ``run-task``: no CARLA, no Hydra.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from datetime import datetime
from pathlib import Path

from ..slurm.collect import collect, unfinished_cases
from ..slurm.manifest import BatchLayout, write_json
from ..slurm.status import named_cases
from .prepare import add_submission, is_flyte_batch, task_plan, unfinished_tasks
from .settings import FlyteSettings

__all__ = ["main"]


def _flyte_layout(path: str) -> BatchLayout:
    """The batch in *path*, which must be a ``launcher=flyte`` one: told
    from its first submission's record, not its manifest, which holds every
    case's config.

    Raises:
        FileNotFoundError: *path* holds no batch.
        ValueError: It holds a SLURM batch, which ``scenario-slurm`` runs, or
            one run here in several jobs (``launcher.jobs``), whose cases run
            again as the batch run again does.
    """
    layout = BatchLayout(Path(path).expanduser().resolve())
    if not is_flyte_batch(layout):
        if not layout.manifest.exists():
            raise FileNotFoundError(
                f"{layout.batch_dir} holds no batch (no {layout.manifest})"
            )
        if _local_batch(layout):
            raise ValueError(
                f"{layout.batch_dir} holds a launcher=local batch, not a "
                "launcher=flyte one: it ran where it was started; collect it "
                "with scenario-slurm collect, and run its cases again by "
                "running the batch again into a new output directory"
            )
        raise ValueError(
            f"{layout.batch_dir} holds a SLURM batch, not a launcher=flyte one: "
            "see it with scenario-slurm (docs/slurm.md)"
        )
    return layout


def _local_batch(layout: BatchLayout) -> bool:
    """Whether *layout* holds a batch run here in several jobs
    (``launcher.jobs``); ``False`` when its manifest cannot be read."""
    try:
        return layout.read_manifest().is_local()
    except (OSError, RecursionError, ValueError):
        return False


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


def _enter_batch_cwd(layout: BatchLayout) -> str | None:
    """Change to the manifest's ``cwd``, the directory the batch was
    prepared from, as the SLURM job script does (``cd <cwd> || exit 1``):
    the cases' relative paths (``map.lanelet2_path=data/x.osm``) resolve
    against it, as they did when the batch was prepared and checked.

    Returns:
        Why it could not (the directory does not exist in this pod, say):
        the task then runs nothing, rather than open those paths, or other
        files at them, from wherever the pod started.  ``None`` once it has,
        and for a manifest that records no ``cwd``.
    """
    cwd = layout.read_manifest().get("cwd")
    if cwd is None:
        return None
    try:
        os.chdir(str(cwd))
    except OSError as exc:
        return (
            f"cannot change to the batch's working directory {cwd} (the "
            f"manifest's cwd, where `scenario ... launcher=flyte` ran): "
            f"{exc.strerror or exc}. Every pod must see it at that path, as "
            "it sees the batch's directory (docs/flyte.md)"
        )
    return None


def _record_failed_task(
    layout: BatchLayout, submission: int, task: int, error: str
) -> None:
    """Record task *task* of submission *submission* as failed with *error*,
    in the fields the worker records a failed task with (``slurm.worker``'s
    ``_Task``): ``collect`` then says why its cases have no outcome, and
    ``resubmit`` sees that it ended.  Nothing for a task the submission does
    not have (the worker refuses it, exit 2, recording nothing too)."""
    record = layout.submission_record(submission)
    if record is None:
        return
    chunks = record.chunk_list()
    if not 0 <= task < len(chunks):
        return
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    try:
        write_json(
            layout.task(submission, task),
            {
                "submission": submission,
                "task": task,
                "job_id": None,
                "array_job_id": None,
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "state": "failed",
                "started": now,
                "cases": [int(i) for i in chunks[task]],
                "done": [],
                "current": None,
                "updated": now,
                "finished": now,
                "error": error,
            },
        )
    except OSError as exc:
        print(  # noqa: T201
            f"Warning: could not record the task as failed: {exc}", file=sys.stderr
        )


def _run_task(args: argparse.Namespace) -> int:
    layout = _flyte_layout(args.batch_dir)
    index = _submission(layout, args.submission)
    # Imported here: the worker imports the runner, CARLA's client among it.
    from ..slurm.worker import run_task, task_process  # noqa: PLC0415

    # The task again, as the pod runs it (its submission pinned, the batch
    # named absolutely: the task runs elsewhere), for a report of no case.
    command = [
        sys.executable,
        "-m",
        "autoware_carla_scenario.flyte.cli",
        "run-task",
        # The layout's: expanded and resolved, so ``~/batch`` names the home's
        # batch, not ``<cwd>/~/batch`` (#3274).
        str(layout.batch_dir),
        str(args.task),
        "--submission",
        str(index),
    ]
    reason = _enter_batch_cwd(layout)
    if reason is not None:
        print(f"Error: {reason}", file=sys.stderr)  # noqa: T201
        _record_failed_task(layout, index, args.task, reason)
        return 1
    # Logging and the crash reporter set up as the SLURM job script's
    # ``python -m ...slurm.worker`` has them, once in the batch's working
    # directory (as the job script is): a report records it as the one to
    # run again from, and a relative SCENARIO_CRASH_REPORT_DIR is read there.
    with task_process(command):
        return run_task(layout.manifest, index, args.task)


def _busy(layout: BatchLayout) -> str | None:
    """Why the batch cannot be resubmitted now, if it cannot: a task of its
    latest submission has not ended (as ``scenario-slurm resubmit`` refuses
    while a job of the batch is queued or running).  A new submission would
    become the latest, and a task of the earlier one started after it,
    without ``--submission``, would run the new one's chunk, or none."""
    submissions = layout.submissions()
    if not submissions:
        return None
    index = submissions[-1]
    never, running = unfinished_tasks(layout, index)
    if not never and not running:
        return None
    parts = []
    if running:
        parts.append(
            f"task(s) {', '.join(map(str, running))} have not ended (running, "
            "or their pod was killed before they could say so)"
        )
    if never:
        parts.append(f"task(s) {', '.join(map(str, never))} have not started")
    return (
        f"of submission {index} of this batch, {'; '.join(parts)}. Wait for "
        "the workflow to end, or stop it in the Flyte console; once nothing "
        "of it runs or will start, pass --force"
    )


def _resubmit(args: argparse.Namespace) -> int:
    layout = _flyte_layout(args.batch_dir)
    manifest = layout.read_manifest()
    # The options are checked first, on their own: an out-of-range one is
    # refused even when there is nothing to run again.
    settings = FlyteSettings.from_mapping(manifest["launcher"]).replace(
        cases_per_task=args.cases_per_task
    )
    reason = None if args.force else _busy(layout)
    if reason is not None:
        print(f"Error: {reason}", file=sys.stderr)  # noqa: T201
        return 1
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
        "first); default: the latest when the command starts (a workflow "
        "passes the one `tasks` printed)"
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
        "--cases",
        default=None,
        help="these cases instead, a,b (labels, or positions in the batch "
        "counted from 0; labels count per scenario, from 1)",
    )
    resubmit.add_argument(
        "--cases-per-task",
        type=int,
        default=None,
        help="cases a task runs (at least 1); "
        "default: the batch's launcher.cases_per_task",
    )
    resubmit.add_argument(
        "--force",
        action="store_true",
        help="record it even while a task of the latest submission has not "
        "ended (running, killed outright, or not started)",
    )
    resubmit.add_argument(
        "--dry-run",
        action="store_true",
        help="print the cases it would run again, recording nothing; it "
        "still exits 1 where resubmit would refuse",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """The ``scenario-flyte`` command.

    Ctrl-C prints one line, not a traceback, and exits 130 (#2778)."""
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("scenario-flyte: interrupted", file=sys.stderr)  # noqa: T201
        return 130


def _main(argv: list[str] | None) -> int:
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
