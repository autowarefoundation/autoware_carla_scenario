"""``launcher.*`` of a ``launcher.type: flyte`` run (conf/launcher/flyte.yaml).

Only what the batch's manifest and its tasks need: how the cases are split
into tasks, and what each task's worker reads (the SLURM launcher's worker,
:meth:`FlyteSettings.task_settings`).  How many tasks run at once, the pods'
resources and their node pool are the Flyte workflow's (docs/flyte.md).

Free of heavy imports, so the light ``scenario-flyte`` commands can read it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..slurm.settings import SlurmSettings, _whole_number

__all__ = ["DEFAULT_MAX_TASKS", "FLYTE", "FlyteSettings", "is_flyte_launcher"]

#: ``launcher.type`` of a Flyte batch.
FLYTE = "flyte"

#: The most tasks a batch is split into without ``cases_per_task``: what a
#: Flyte deployment's array plugin takes by default (``maxArrayJobSize``).
#: Set ``launcher.max_tasks`` to your deployment's limit.
DEFAULT_MAX_TASKS = 5000

#: The fields a task's worker reads, as the SLURM launcher's settings of the
#: same names (:meth:`FlyteSettings.task_settings`).
_TASK_KEYS = (
    "cases_per_task",
    "headless",
    "start_stagger_seconds",
    "port_base",
    "port_slots",
    "port_lock_dir",
)


def is_flyte_launcher(launcher: Mapping[str, Any] | None) -> bool:
    """Whether *launcher* (a manifest's or a submission's ``launcher``) is a
    Flyte batch's."""
    return isinstance(launcher, Mapping) and launcher.get("type") == FLYTE


@dataclass(frozen=True)
class FlyteSettings:
    """``launcher.*`` of a ``launcher.type: flyte`` run; every field is
    documented in docs/flyte.md."""

    #: Cases one task runs, one after another on its CARLA; ``None``: one case
    #: a task, in no more than ``max_tasks`` tasks.
    cases_per_task: int | None = None
    #: The most tasks the cases are spread over without ``cases_per_task``.
    max_tasks: int = DEFAULT_MAX_TASKS
    #: Unset ``DISPLAY`` in the task, so CARLA renders off-screen.
    headless: bool = True
    #: No task of the batch starts sooner than this after another did (a lock
    #: file in the batch's directory, on the storage every pod mounts).
    start_stagger_seconds: float = 0.0
    #: Each task's ports: a slot of ten from ``port_base``, one no other task
    #: on the node holds -- which matters only to pods on the host's network.
    port_base: int = 20000
    port_slots: int = 1000
    #: Where the slots' locks are; ``None``: ``/dev/shm`` (else ``/tmp``).
    port_lock_dir: str | None = None

    @classmethod
    def from_mapping(cls, launcher: Mapping[str, Any] | None) -> FlyteSettings:
        """Read ``launcher`` (a plain mapping, resolved); unknown keys refused.

        Raises:
            ValueError: A key no field has, or a value of the wrong type or
                out of range, naming it (``launcher.<key>``).
        """
        data = dict(launcher or {})
        data.pop("type", None)
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(
                f"Unknown launcher setting(s) {unknown} for launcher.type=flyte; "
                f"known: {sorted(known)}"
            )
        max_tasks = data.pop("max_tasks", DEFAULT_MAX_TASKS)
        # The rest are a task's, which the worker reads as SLURM settings
        # (task_settings): read once, by the SLURM launcher's rules.
        task = SlurmSettings.from_mapping(data)
        return cls(
            max_tasks=_whole_number(max_tasks, "max_tasks"),
            **{key: getattr(task, key) for key in _TASK_KEYS},
        )

    def task_settings(self) -> SlurmSettings:
        """What a task's worker reads (``slurm.worker``): the SLURM launcher's
        settings of these fields, its defaults for the rest (which only
        ``sbatch`` and ``scenario-slurm`` read)."""
        return SlurmSettings.from_mapping(
            {key: getattr(self, key) for key in _TASK_KEYS}
        )

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable copy, as the manifest stores it, with its type."""
        return {"type": FLYTE, **dataclasses.asdict(self)}

    def replace(self, **changes: Any) -> FlyteSettings:
        """A copy with *changes* (only the ones that are not ``None``)."""
        data = {**self.to_dict(), **{k: v for k, v in changes.items() if v is not None}}
        return FlyteSettings.from_mapping(data)

    def chunk_size(self, cases: int) -> int:
        """How many cases one task runs, for a batch of *cases*:
        ``cases_per_task``, else as few as keep it within ``max_tasks``."""
        return self.task_settings().chunk_size(cases, self.max_tasks)
