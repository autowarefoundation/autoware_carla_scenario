"""``launcher.*`` of a ``launcher.type: local`` run (conf/launcher/local.yaml).

Free of heavy imports.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ..slurm.settings import SlurmSettings, _whole_number

__all__ = [
    "LOCAL",
    "LocalSettings",
    "is_local_launcher",
    "jobs_requested_in_argv",
    "launcher_jobs",
]

#: ``launcher.type`` of a batch that runs here.
LOCAL = "local"

#: The fields a job's worker reads, as the SLURM launcher's settings of the
#: same names (:meth:`LocalSettings.task_settings`).
_TASK_KEYS = ("start_stagger_seconds", "port_base", "port_slots", "port_lock_dir")


def is_local_launcher(launcher: Mapping[str, Any] | None) -> bool:
    """Whether *launcher* (a manifest's ``launcher``) is that of a batch run
    here in several jobs."""
    return isinstance(launcher, Mapping) and launcher.get("type") == LOCAL


def launcher_jobs(cfg: Mapping[str, Any] | None) -> int:
    """``launcher.jobs`` of *cfg*: 1 when it has no ``launcher``, or its
    ``jobs`` is missing or null.

    Raises:
        ValueError: It is not a whole number of at least 1.
    """
    launcher = None if cfg is None else cfg.get("launcher")
    jobs = None if launcher is None else launcher.get("jobs")
    return 1 if jobs is None else _whole_number(jobs, "jobs")


def jobs_requested_in_argv(argv: Iterable[str]) -> bool:
    """Whether a command line sets ``launcher.jobs`` to other than 1, with or
    without ``+``: a run of several jobs is a batch, one scenario or not."""
    jobs = "1"
    for arg in argv:
        name, sep, value = arg.lstrip("+").partition("=")
        if sep and name == "launcher.jobs":
            jobs = value.strip().strip("'\"")
    return jobs not in ("1", "null")


@dataclass(frozen=True)
class LocalSettings:
    """``launcher.*`` of a ``launcher.type: local`` run; every field is
    documented in docs/usage.md."""

    #: How many cases run at once, each job on a CARLA of its own.
    jobs: int = 1
    #: No job starts sooner than this after another did.
    start_stagger_seconds: float = 0.0
    #: Each job's ports: a slot of ten from ``port_base``, one no other job on
    #: this machine holds.
    port_base: int = 20000
    port_slots: int = 1000
    #: Where the slots' locks are; ``None``: ``/dev/shm`` (else ``/tmp``).
    port_lock_dir: str | None = None

    @classmethod
    def from_mapping(cls, launcher: Mapping[str, Any] | None) -> LocalSettings:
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
                f"Unknown launcher setting(s) {unknown} for launcher.type=local; "
                f"known: {sorted(known)}"
            )
        jobs = launcher_jobs({"launcher": data})
        data.pop("jobs", None)
        # The rest are a job's, read by the SLURM launcher's rules.
        task = SlurmSettings.from_mapping(data)
        return cls(jobs=jobs, **{key: getattr(task, key) for key in _TASK_KEYS})

    def task_settings(self) -> SlurmSettings:
        """What a job's worker reads (``slurm.worker``): ``DISPLAY`` is left
        as it is, as in a batch of one job."""
        return SlurmSettings.from_mapping(
            {"headless": False, **{key: getattr(self, key) for key in _TASK_KEYS}}
        )

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serialisable copy, as the manifest stores it, with its type."""
        return {"type": LOCAL, **dataclasses.asdict(self)}

    def chunks(self, cases: int) -> list[list[int]]:
        """The cases (by index) each job runs: consecutive ones, spread as
        evenly as they go over no more jobs than there are cases."""
        jobs = min(self.jobs, cases)
        chunks: list[list[int]] = []
        start = 0
        for job in range(jobs):
            end = start + cases // jobs + (1 if job < cases % jobs else 0)
            chunks.append(list(range(start, end)))
            start = end
        return chunks
