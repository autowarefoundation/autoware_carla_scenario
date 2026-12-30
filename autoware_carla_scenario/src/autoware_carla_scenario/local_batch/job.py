"""One job of a batch run here in several: ``python -m
autoware_carla_scenario.local_batch.job <manifest> <submission> <task> <parent>``.

The SLURM launcher's worker (``slurm.worker``), which stops, and stops its
CARLA, when the run that started it (*parent*, its process id) dies.
"""

from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Run the job *argv* (``sys.argv``'s arguments) names; its exit status."""
    manifest, submission, task, parent = sys.argv[1:] if argv is None else argv
    from ..sweeper.isolation import _die_with_parent  # noqa: PLC0415

    _die_with_parent(int(parent))
    from ..slurm.worker import run_task, task_process  # noqa: PLC0415

    # Again without the parent, for a crash report of no case.
    command = [sys.executable, "-m", "autoware_carla_scenario.slurm.worker"]
    with task_process([*command, manifest, submission, task]):
        return run_task(Path(manifest), int(submission), int(task))


if __name__ == "__main__":
    sys.exit(main())
