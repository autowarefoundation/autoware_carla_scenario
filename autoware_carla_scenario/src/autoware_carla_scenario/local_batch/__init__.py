"""Running a batch's cases here, several at once: ``launcher=local
launcher.jobs=N`` (docs/usage.md, "Several cases at once").

A batch runs its cases in one queue, one after another, unless it asks for
more than one job.  Then the cases are split over that many processes on this
machine, each the SLURM launcher's worker (:mod:`..slurm.worker`): a queue of
its own on a CARLA of its own, on ports of its own.  The run itself starts them,
waits for them and writes the summary (:mod:`.launch`), so there is nothing to
submit, follow or collect.
"""

from .settings import LocalSettings

__all__ = ["LocalSettings"]
