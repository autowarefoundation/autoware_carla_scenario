"""Running a batch's cases as the tasks of a Flyte workflow: ``launcher=flyte``
(docs/flyte.md).

Off unless a run selects it.  ``scenario ... launcher=flyte`` expands, labels,
builds and checks the batch exactly as ``launcher=slurm`` does, and writes the
same manifest and submission record into the batch's output directory -- but
submits nothing (:mod:`.prepare`): a Flyte workflow then runs each task with
``scenario-flyte run-task`` (the SLURM launcher's worker, unchanged), in a
``map_task``, and collects the batch with ``scenario-flyte collect``
(:mod:`.cli`).  flytekit is not a dependency: the workflow lives with the
platform that runs it.
"""

from .settings import FlyteSettings

__all__ = ["FlyteSettings"]
