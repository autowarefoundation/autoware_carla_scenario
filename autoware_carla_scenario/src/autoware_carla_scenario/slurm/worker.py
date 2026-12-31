"""A SLURM task of a ``launcher=slurm`` batch: its cases, on a CARLA of its own.

Run by the job script, not by hand::

    python -m autoware_carla_scenario.slurm.worker <manifest> <submission> <task>

It takes a slot of ports (:mod:`.ports`), composes each of its cases' configs
from the scenario and overrides the manifest records -- and refuses to run one
that no longer resolves to the config the batch was submitted with -- builds
them, and runs them one after another on one CARLA through the same queue a
local batch uses, writing their outputs into the batch's directory under the
names a local batch gives them.  Each case's outcome is recorded as soon as it
has run (``slurm/results/<i>.json``); the task's progress is in
``slurm/tasks/<submission>-<task>.json``.

SIGTERM (``scancel``, or ``--signal`` before the time limit) ends the case
running and stops CARLA; if the worker is killed before it has (the SIGKILL
after the scheduler's grace period), :class:`.ports.CarlaWatchdog` stops it.
The cases not run by then have no outcome and are run again by
``scenario-slurm resubmit``: as it starts, the task removes the outcome and
outputs an earlier submission left for each of its cases, so a task killed
outright (a node failure, a SIGKILL) leaves none of them counted as current.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import logging
import math
import os
import signal
import socket
import sys
import threading
import time
import traceback
import uuid
from collections.abc import Generator, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import crash_report
from ..crash_report_settings import repro_overrides as settings_repro_overrides
from ..json_finite import finite_json
from ..run_outputs import remove_run_outputs
from ..run_timeout import run_timeout_seconds
from ..seed import check_whole_number
from .manifest import (
    BatchLayout,
    Manifest,
    config_key,
    write_json,
)
from .ports import (
    CarlaWatchdog,
    PortSlot,
    RosDomains,
    acquire_slot,
    first_slot,
    kill_carla_on_port,
)
from .ports import _env_domain_id as _env_domain_id
from .ports import _take_domain as _take_domain
from .port_slots import flyte_first_slot
from .same_files import SameFiles
from .settings import SlurmSettings, launcher_type
from .start_lock import _NO_FLOCK_ERRNOS as _NO_FLOCK_ERRNOS
from .start_lock import _LockId as _LockId
from .start_lock import _ServerClock as _ServerClock
from .start_lock import _create_lock as _create_lock
from .start_lock import _lock_identity as _lock_identity
from .start_lock import _lock_sibling as _lock_sibling
from .start_lock import _release_lock as _release_lock
from .start_lock import _remove_stale as _remove_stale
from .start_lock import _server_now as _server_now
from .start_lock import _take_over as _take_over
from .start_lock import _TAKEOVER_STALE_AFTER as _TAKEOVER_STALE_AFTER
from .task_timing import (
    rss_report,
    start_delay,
    status_fields,
    tree_rss_kb,
)
from .task_timing import with_port as _with_port

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from ..rerun import RerunConverter

__all__ = ["main", "wait_for_start_turn", "worker_overrides"]

logger = logging.getLogger("autoware_carla_scenario.slurm.worker")

#: How often the resident memory of the task's processes is sampled.
_RSS_PERIOD_S = 5.0


def _now() -> str:
    from datetime import datetime  # noqa: PLC0415

    return datetime.now().astimezone().isoformat(timespec="seconds")


def _case_record(
    *,
    index: int,
    label: str,
    stem: str,
    result: Any,
    errored: bool,
    submission: int,
    task: int,
    status: dict[str, Any],
    wall_seconds: float,
    rerun_error: str | None,
) -> dict[str, Any]:
    """A case's outcome as its task records it (``slurm/results/<i>.json``):
    *result*, the case's ``ScenarioResult``, as strict JSON, as the run's own
    result file holds it (``ScenarioResult.to_json``): a float that is not
    finite (a TTC of infinity in a condition's details) is ``None``, which
    :func:`.manifest.write_json`, refusing ``NaN`` and ``Infinity``, writes
    as ``null`` (#2819).  *status* is the task's, which names its job and
    host."""
    return {
        "index": index,
        "label": label,
        "stem": stem,
        "result": finite_json(result.to_dict()),
        "errored": errored,
        "submission": submission,
        "task": task,
        "job_id": status["job_id"],
        "host": status["host"],
        "wall_seconds": wall_seconds,
        "finished": _now(),
        **({"rerun_error": rerun_error} if rerun_error else {}),
    }


def _process_tree_rss_kb(root: int) -> tuple[int, int]:
    """(this process's RSS, its descendants' RSS) in KiB, from /proc."""
    parents: dict[int, int] = {}
    rss: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not (entry.name.isascii() and entry.name.isdigit()):
            continue
        try:
            # A command name cut to 15 bytes can split a UTF-8 character.
            status = (entry / "status").read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        pid = int(entry.name)
        ppid, vmrss = status_fields(status)
        if ppid is not None:
            parents[pid] = ppid
        if vmrss is not None:
            rss[pid] = vmrss
    return tree_rss_kb(parents, rss, root)


class _RssSampler(threading.Thread):
    """Samples the task's resident memory (worker, and CARLA under it)."""

    def __init__(self) -> None:
        super().__init__(name="slurm-rss-sampler", daemon=True)
        self.peak_worker_kb = 0
        self.peak_children_kb = 0
        self.peak_total_kb = 0
        self._stop_event = threading.Event()

    def run(self) -> None:
        pid = os.getpid()
        while not self._stop_event.is_set():
            try:
                own, children = _process_tree_rss_kb(pid)
            except Exception:  # noqa: BLE001 - a measurement, nothing depends on it
                own = children = 0
            self.peak_worker_kb = max(self.peak_worker_kb, own)
            self.peak_children_kb = max(self.peak_children_kb, children)
            self.peak_total_kb = max(self.peak_total_kb, own + children)
            self._stop_event.wait(_RSS_PERIOD_S)

    def stop(self) -> None:
        self._stop_event.set()

    def to_dict(self) -> dict[str, float]:
        return rss_report(
            self.peak_worker_kb, self.peak_children_kb, self.peak_total_kb
        )


#: The keys :func:`worker_overrides` may write where the config leaves them
#: out, its dataclass default standing in for them.
_DEFAULTED = frozenset({"autoware.address", "driver.bridge.address", "ros2.domain_id"})


def worker_overrides(
    cfg: "DictConfig", slot: PortSlot, domains: RosDomains | None = None
) -> dict[str, Any]:
    """Point *cfg* at the task's ports and ROS domains (in place); what it changed.

    The CARLA server and its TrafficManager, and the bridges the run itself
    hosts.  ``driver.address`` is left alone: a policy the run serves itself
    (``driver.policy``) listens on a port the OS picks, and one that is not
    is a server someone else runs, which every task dials.

    With *domains*, the DDS domains the run's ROS 2 nodes join are the
    task's own (:class:`.ports.RosDomains`), none shared with another task on
    the node: ``ros2.domain_id`` for ``ego.entity=ros2``, each
    ``autoware.launcher.ros_domain_ids`` entry for the docker launcher (one,
    from the launcher's ``env.ROS_DOMAIN_ID`` or 0, when it lists none), and
    ``ROS_DOMAIN_ID`` in ``autoware.launcher.env`` for the command launcher
    (from its own, else this process's ``ROS_DOMAIN_ID``, else 0).
    """
    from omegaconf import OmegaConf  # noqa: PLC0415

    changes: dict[str, Any] = {
        "server.port": slot.rpc,
        "traffic_manager.port": slot.traffic_manager,
    }
    # A bridge that names no address of its own listens on
    # AutowareBridgeConfig's default, which every task on the node would then
    # share (#1883, #1885).
    from autoware_carla_scenario.autoware_bridge.base import (  # noqa: PLC0415
        AutowareBridgeConfig,
    )

    autoware = cfg.get("autoware")
    if autoware is not None:
        address = autoware.get("address") or AutowareBridgeConfig.address
        changes["autoware.address"] = _with_port(address, slot.autoware_bridge)
    driver = cfg.get("driver")
    bridge = None if driver is None else driver.get("bridge")
    if bridge is not None:
        address = bridge.get("address") or AutowareBridgeConfig.address
        changes["driver.bridge.address"] = _with_port(address, slot.driver_bridge)
    if domains is not None:
        changes.update(_domain_overrides(cfg, domains))
    for key, value in changes.items():
        # force_add: a group need not hold the key its default stands for.
        OmegaConf.update(cfg, key, value, merge=False, force_add=key in _DEFAULTED)
    tm_key = _backend_tm_port_key(cfg, slot.traffic_manager)
    if tm_key is not None:
        changes[tm_key] = slot.traffic_manager
        OmegaConf.update(cfg, tm_key, slot.traffic_manager, merge=False, force_add=True)
    return changes


def _domain_overrides(cfg: "DictConfig", domains: RosDomains) -> dict[str, Any]:
    """The ROS domain settings of *cfg* moved to the task's own domains.

    The values are checked as a local run checks them (``Ros2EgoConfig``,
    ``examples.run._launcher_ros_domain_ids`` and ``_launcher_str_mapping``),
    so a SLURM task and a local run take and refuse the same ones.
    """
    from omegaconf import OmegaConf  # noqa: PLC0415

    from ..examples import run  # noqa: PLC0415 - the local run's checks

    def plain(value: Any) -> Any:
        if OmegaConf.is_config(value):
            return OmegaConf.to_container(value, resolve=True)
        return value

    changes: dict[str, Any] = {}
    ego = cfg.get("ego")
    ros2 = cfg.get("ros2")
    if ego is not None and run._ego_entity_setting(cfg) == "ros2" and ros2 is not None:
        # A ros2 group without domain_id (or a null one, #2217) joins
        # Ros2EgoConfig's default, which every task on the node would then
        # share (#1885).
        from ..ros2.config import Ros2EgoConfig  # noqa: PLC0415

        key = "ros2.domain_id"
        given = ros2.get("domain_id")
        wanted = check_whole_number(
            key, Ros2EgoConfig.domain_id if given is None else given
        )
        new = wanted not in domains.mapping
        domain = _take_domain(domains, wanted, key)
        if new and domain != wanted:
            # ROS 2 nodes started outside the framework must follow it.
            logger.warning(
                "%s %d is another task's on this node: this task's ROS 2 ego "
                "joins domain %d instead; start its ROS 2 nodes with "
                "ROS_DOMAIN_ID=%d (recorded as ros_domains in the task's file)",
                key,
                wanted,
                domain,
                domain,
            )
        changes[key] = domain
    # The launcher is built (and validated) only for an Autoware ego, as a
    # local run does: any other ego takes no domain for it.
    if ego is None or run._ego_entity_setting(cfg) != "autoware":
        return changes
    autoware = cfg.get("autoware")
    launcher = None if autoware is None else autoware.get("launcher")
    if launcher is None:
        return changes
    kind = run._launcher_kind(launcher.get("type"))
    if kind not in ("docker", "command"):
        return changes
    env = run._launcher_str_mapping("env", plain(launcher.get("env")))
    env_key = "autoware.launcher.env.ROS_DOMAIN_ID"
    default = 0
    if env.get("ROS_DOMAIN_ID"):
        default = _env_domain_id(env["ROS_DOMAIN_ID"], env_key)
    elif kind == "command" and os.environ.get("ROS_DOMAIN_ID", "").strip():
        # The command inherits this process's environment: the job's
        # exported ROS_DOMAIN_ID is the one it would have joined.
        env_key = "ROS_DOMAIN_ID (the job's environment)"
        default = _env_domain_id(os.environ["ROS_DOMAIN_ID"], env_key)
    if kind == "docker":
        key = "autoware.launcher.ros_domain_ids"
        ids = run._launcher_ros_domain_ids(
            {"ros_domain_ids": plain(launcher.get("ros_domain_ids"))}
        )
        if ids:
            changes[key] = [_take_domain(domains, i, key) for i in ids]
        else:
            changes[key] = [_take_domain(domains, default, env_key)]
    else:
        # The whole mapping, so a null env is replaced rather than descended into.
        changes["autoware.launcher.env"] = {
            **env,
            "ROS_DOMAIN_ID": str(_take_domain(domains, default, env_key)),
        }
    return changes


def _record_domains(task: Any, domains: RosDomains | None) -> None:
    """Record the task's ROS domains (configured id to domain) beside its
    ports, for the ROS 2 nodes started outside the framework to read."""
    if domains is not None and domains.mapping:
        task.update(ros_domains={str(k): v for k, v in sorted(domains.mapping.items())})


def _backend_tm_port_key(cfg: "DictConfig", port: int) -> str | None:
    """The traffic backend's TrafficManager port option, when it must be set.

    The traffic groups interpolate it from ``traffic_manager.port``, which then
    follows the slot (*port*) by itself: ``None``.  A value stated outright --
    ``traffic.options.port: 8101``, a ``null`` that leaves the backend's own
    default, or the option left out -- would put every task on the node on one
    TrafficManager, so it is the key to point at the slot's port, with a
    warning when it named another port (#1863).  A config with no ``traffic``
    group reads ``traffic_manager.port`` itself, and other backends name no
    TrafficManager port.
    """
    from omegaconf import OmegaConf  # noqa: PLC0415

    from ..traffic.config import traffic_backend_name  # noqa: PLC0415
    from ..traffic.registry import tm_port_option  # noqa: PLC0415

    traffic = cfg.get("traffic")
    if traffic is None:
        return None
    option = tm_port_option(traffic_backend_name(traffic.get("backend")))
    if option is None:
        return None
    options = traffic.get("options")
    if options is not None and option in options:
        current = options.get(option)
        if current == port and OmegaConf.is_interpolation(options, option):
            return None
        if current is not None and current != port:
            logger.warning(
                "traffic.options.%s: %s is replaced by the task's TrafficManager "
                "port %d: tasks sharing a node each have a port of their own "
                "(docs/slurm.md)",
                option,
                current,
                port,
            )
    return f"traffic.options.{option}"


def _differences(
    expected: Any,
    actual: Any,
    prefix: str = "",
    same: SameFiles | None = None,
) -> list[str]:
    if isinstance(expected, dict) and isinstance(actual, dict):
        keys = sorted(set(expected) | set(actual), key=str)
        out: list[str] = []
        for key in keys:
            name = config_key(prefix, key)
            if key not in expected or key not in actual:
                out.append(name)
            else:
                out.extend(_differences(expected[key], actual[key], name, same))
        return out
    if (
        isinstance(expected, list)
        and isinstance(actual, list)
        and len(expected) == len(actual)
    ):
        out = []
        for index, (left, right) in enumerate(zip(expected, actual)):
            out.extend(_differences(left, right, config_key(prefix, index), same))
        return out
    name = prefix or "<root>"
    if same is not None and isinstance(expected, str) and isinstance(actual, str):
        if expected == actual:
            return []
        why = same.why_not(name, expected, actual)
        if why is None:
            return []
        return [f"{name} ({why})" if why else name]
    equal = json.dumps(expected, sort_keys=True) == json.dumps(actual, sort_keys=True)
    return [] if equal else [name]


def _check_same_config(
    case: dict[str, Any],
    cfg: "DictConfig",
    submit_cwd: str | None = None,
    launcher: Mapping[str, Any] | None = None,
) -> None:
    """Refuse a case whose config here is not the one it was submitted with.

    A path that differs counts as the same when it is the submitting
    directory's (*submit_cwd*) seen from here, or a file with the content it
    had where it was submitted (the manifest's ``files``, by SHA-256).  The
    message's advice is the batch's launcher's (*launcher*, the manifest's):
    a Flyte batch takes none of SLURM's ``launcher.export``, ``env`` and
    ``setup`` (#4210).

    Raises:
        RuntimeError: They differ (the environment or the installed scenario
            packages are not the submitting process's).
    """
    from omegaconf import OmegaConf  # noqa: PLC0415

    expected = case.get("config")
    if expected is None:
        return  # it did not resolve where it was submitted: nothing to compare
    # In JSON's own types, as the manifest holds the submitted one: a key
    # that is not a string (YAML ``speeds: {1: 10}``) is "1" there (#2674),
    # and a float that is not finite (``.inf``) null (#2819).  The submitted
    # one too: an older manifest holds it as ``Infinity``.
    expected = finite_json(expected)
    actual = finite_json(
        json.loads(
            json.dumps(OmegaConf.to_container(cfg, resolve=True), ensure_ascii=False)
        )
    )
    same = SameFiles(dict(case.get("files") or {}), submit_cwd)
    differing = _differences(expected, actual, same=same)
    if differing:
        from ..flyte.settings import is_flyte_launcher  # noqa: PLC0415
        from ..local_batch.settings import is_local_launcher  # noqa: PLC0415

        shown = ", ".join(differing[:10]) + (" ..." if len(differing) > 10 else "")
        if is_flyte_launcher(launcher):
            hint = (
                "The task's image does not compose the same config as the image "
                "that ran prepare: run both with the same scenario package and "
                "framework versions, and set environment variables in the "
                "pod template (docs/flyte.md)"
            )
        elif is_local_launcher(launcher):
            hint = "A file it is composed from changed while the batch started"
        else:
            hint = (
                "The job does not run in the submitting environment: check "
                "launcher.export, launcher.env and launcher.setup (docs/slurm.md)"
            )
        raise RuntimeError(
            f"case {case['label']}: its config here differs from the one it was "
            f"submitted with, at {shown}. {hint}"
        )


def _remove_outputs(batch_dir: Path, stem: str) -> None:
    """Remove what an earlier run of the case left under *stem*
    (``run_outputs.remove_run_outputs``): a case run again would otherwise
    keep the last attempt's T4 dataset, which the T4 writer refuses to
    write over."""
    remove_run_outputs(batch_dir, stem)


def _clear_earlier_outcomes(
    layout: BatchLayout, submission: int, cases: list[dict[str, Any]]
) -> None:
    """Remove the outcome (``results/<i>.json``) and the run outputs
    (:func:`_remove_outputs`) of each of *cases*, the task's chunk, that an
    earlier submission than *submission* recorded, as the task starts
    (#2418): a task killed outright before it reaches a case (a node
    failure, a SIGKILL for memory, ``scancel -s KILL``) then leaves it no
    outcome rather than the earlier submission's, counted as current.

    An outcome naming this submission or a later one (a ``--force``
    resubmit's, running beside this one) is left, and so is one naming no
    submission; a case with no outcome keeps its outputs, which may be a
    later submission's case running.  Each case's outcome and outputs are
    removed again right before it runs."""
    for case in cases:
        index = int(case["index"])
        record = layout.read_result(index)
        if record is None or not any(
            record.names_submission(earlier) for earlier in range(submission)
        ):
            continue
        layout.result(index).unlink(missing_ok=True)
        _remove_outputs(layout.batch_dir, str(case["stem"]))


def _raise_interrupt(signum: int, _frame: object) -> None:
    """End the task: the case running, then CARLA (``with queue``).

    Once: SLURM signals every process of the job, and the job script passes
    its own signal on, so a second SIGTERM follows the first; it must not cut
    the clean-up short.
    """
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    raise KeyboardInterrupt(f"signal {signal.Signals(signum).name}")


@contextlib.contextmanager
def _exclusive_file(path: Path, stale_after: float) -> Iterator[None]:
    """Hold *path* created with ``O_EXCL``, retrying until no one else does.

    The lock holds a token of its own (host, pid and a random part).  A lock
    older than *stale_after* seconds is the leftover of a task killed while
    it held it, and is taken over, one waiter at a time
    (:func:`_take_over`).  Its age is measured by the file server's clock
    (:class:`_ServerClock`), never this node's: a node whose clock runs
    ahead would otherwise break a live lock (#1360; the recorded start time
    has the same guard, #784).  On release the lock is removed only while it
    still holds this task's token: once taken over as stale, it is another
    task's.
    """
    token = f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex}"
    clock = _ServerClock(path)
    while not _create_lock(path, token):
        seen = _lock_identity(path)
        if seen is None:
            continue  # released: try again at once
        if clock.stale(seen[1], stale_after) and _take_over(
            path, seen[0], clock, stale_after, token
        ):
            continue
        time.sleep(0.05)
    try:
        yield
    finally:
        _release_lock(path, token)


@contextlib.contextmanager
def _start_lock(stream: Any, lock: Path, spacing: float) -> Iterator[None]:
    """Hold *lock* (open as *stream*): a ``flock``, or where the file system
    has none, an ``O_EXCL`` file beside it."""
    import fcntl  # noqa: PLC0415

    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)  # released when closed
    except OSError as exc:
        if exc.errno not in _NO_FLOCK_ERRNOS:
            raise
        logger.info("No flock on %s (%s): using a lock file", lock.parent, exc)
        excl = lock.with_name(lock.name + ".excl")
        with _exclusive_file(excl, stale_after=spacing + 60.0):
            yield
        return
    yield


def wait_for_start_turn(lock: Path, spacing: float) -> float:
    """Start no sooner than *spacing* seconds after the batch's last task did.

    *lock* holds when that was; it is held (``flock``, or an ``O_EXCL`` file
    where the shared file system has no ``flock``) while this waits, so the
    tasks that start together start one after another, *spacing* apart, and
    so do the ones started later as slots free up.  How long it waited: at
    most *spacing*, however far ahead the clock of the node that wrote *lock*
    runs; a recorded time that is no finite number counts as no start.

    Raises:
        ValueError: *spacing* is not a finite number of seconds, at least 0.
    """
    if not math.isfinite(spacing) or spacing < 0:
        raise ValueError(
            "launcher.start_stagger_seconds must be a finite number of seconds, "
            f"at least 0 (got {spacing!r})"
        )
    lock.parent.mkdir(parents=True, exist_ok=True)
    with (
        open(lock, "a+", encoding="utf-8") as stream,
        _start_lock(stream, lock, spacing),
    ):
        stream.seek(0)
        # At most *spacing*: a lock written by a node whose clock runs ahead
        # would otherwise hold this task back by the skew as well (#784).
        waited = start_delay(stream.read(), spacing, time.time())
        if waited > 0:
            logger.info("Starting in %.0f s (launcher.start_stagger_seconds)", waited)
            time.sleep(waited)
        stream.seek(0)
        stream.truncate()
        # Full precision: a start rounded up would make the next task wait
        # out the rounding after a full spacing (#304).
        stream.write(f"{time.time()!r}\n")
        stream.flush()
    return waited


def _build_fn(path: str | None) -> Any:
    if path is None:
        return None
    module, _, qualname = path.partition(":")
    target: Any = importlib.import_module(module)
    for part in qualname.split("."):
        target = getattr(target, part)
    return target


class _Task:
    """Task *task* of submission *submission*: its status file."""

    def __init__(self, layout: BatchLayout, submission: int, task: int) -> None:
        self.layout = layout
        self.submission = submission
        self.task = task
        self.status: dict[str, Any] = {
            "submission": submission,
            "task": task,
            "job_id": os.environ.get("SLURM_JOB_ID"),
            "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "state": "starting",
            "started": _now(),
            "cases": [],
            "done": [],
            "current": None,
        }

    def update(self, **changes: Any) -> None:
        self.status.update(changes)
        self.status["updated"] = _now()
        write_json(self.layout.task(self.submission, self.task), self.status)


def _apply_metrics(run: Any, configs: list[Any], heavy: Any = None) -> bool:
    """Turn the heavy CommonRoad metrics on or off for this task's cases as
    the submitting ``scenario`` command decided for the whole batch; whether
    they are on.

    Its decision is *heavy*, the manifest's ``batch_settings.heavy_metrics``;
    for a manifest without it, ``$AUTOWARE_CARLA_SCENARIO_HEAVY_METRICS_DECIDED``
    (the manifest's environment snapshot, ``launcher.env_passthrough``): a
    task's cases are only some of the batch's, whose first ``metrics.heavy``
    may be in another task's, so the task does not decide again from its own.
    Without either (an older batch whose snapshot left it out), as
    :func:`~autoware_carla_scenario.examples.run.apply_metrics` decides from
    *configs*.
    """
    from ..commonroad.session import (  # noqa: PLC0415
        HEAVY_METRICS_DECIDED_ENV,
        _heavy_metrics_on,
        configure_commonroad_metrics,
    )

    if heavy is None:
        decided = os.environ.get(HEAVY_METRICS_DECIDED_ENV, "").strip()
        if not decided:
            return bool(run.apply_metrics(*configs))
        heavy = _heavy_metrics_on(decided)
    heavy = bool(heavy)
    # Carried to the runs' own processes, as apply_metrics carries it.
    os.environ[HEAVY_METRICS_DECIDED_ENV] = "1" if heavy else "0"
    configure_commonroad_metrics(heavy_metrics=heavy)
    return heavy


def _batch_configs(
    run: Any,
    manifest: Manifest,
    record: dict[str, Any],
    chunk: list[int],
    configs: list[Any],
    slot: PortSlot,
    domains: RosDomains | None = None,
    batch_environ: Mapping[str, str] | None = None,
) -> dict[int, Any]:
    """The configs of the cases *record* (the manifest's ``batch_settings``)
    names, by index: this task's own from *configs* (its cases, *chunk*), the
    others composed here as the task's own are, at this node's paths and on
    this task's ports.

    Of the others only the first case's are moved to the task's ROS domains
    (*domains*): the queue's Autoware launcher is built from it, and is the
    one the task's egos share only when it names the same domains as theirs.
    The Rerun and canvas cases run nothing in a domain, so they take none,
    which the task would otherwise hold for its whole life (#2601).

    They are composed, checked and moved with the ``ROS_DOMAIN_ID`` of
    *batch_environ*, the environment the batch runs with and the task's own
    cases were composed with (this process's when ``None``): a local job
    (``launcher.jobs``) exports a domain of its own once those are, which
    would otherwise move the first case's launcher to another domain than
    its cases' and make a config that reads the variable differ from the
    one submitted (#4470)."""
    first = int(record.get("first_case", 0))
    wanted = {
        first,
        *map(int, record.get("rerun_cases", [])),
    }
    if record.get("canvas_case") is not None:
        wanted.add(int(record["canvas_case"]))
    own = dict(zip(chunk, configs))
    found: dict[int, Any] = {}
    for index in sorted(wanted):
        if index in own:
            found[index] = own[index]
            continue
        case = manifest["cases"][index]
        with _ros_domain_id_of(batch_environ):
            cfg = run._compose_config(case["scenario"], list(case["overrides"]))
            _check_same_config(case, cfg, manifest.get("cwd"), manifest.get("launcher"))
            worker_overrides(cfg, slot, domains if index == first else None)
        found[index] = cfg
    return found


@contextlib.contextmanager
def _ros_domain_id_of(
    environ: Mapping[str, str] | None,
) -> Generator[None, None, None]:
    """This process's ``ROS_DOMAIN_ID`` as *environ* has it (unset where it
    has none) for the block, and as it was again after it; left alone when
    *environ* is ``None``, or has it as this process does."""
    name = "ROS_DOMAIN_ID"
    if environ is None or environ.get(name) == os.environ.get(name):
        yield
        return
    own = os.environ.get(name)
    _set_environ(name, environ.get(name))
    try:
        yield
    finally:
        _set_environ(name, own)


def _set_environ(name: str, value: str | None) -> None:
    """Set *name* in this process's environment to *value*; unset it for
    ``None``."""
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def repro_overrides(case: dict[str, Any], cfg: Any = None) -> list[str]:
    """What ``repro.sh`` of a crash report of *case* runs ``scenario`` with:
    its scenario and overrides, without the batch's launcher (``launcher=``,
    ``launcher.*``), so that it runs again here, as a single run (the
    checked crash_report_settings.repro_overrides(), #2386), and with
    ``launcher=local`` when the case's composed config *cfg* selects
    another launcher, which its scenario's config may (#2616)."""
    try:
        launcher = launcher_type(cfg)
    except ValueError:
        launcher = "local"  # refused before any case runs
    return settings_repro_overrides(
        f"{case['scenario']}", [str(o) for o in case["overrides"]], launcher
    )


def _first_slot(
    launcher: Any, settings: SlurmSettings, batch_dir: Path, submission: int, task: int
) -> int:
    """The slot task *task* of submission *submission* tries first: a SLURM
    task's from its array job and task ids, a Flyte task's from its batch,
    submission and index (``flyte_first_slot``), as a local job's, not from its process id,
    the same in every pod (#3118)."""
    from ..flyte.settings import is_flyte_launcher  # noqa: PLC0415
    from ..local_batch.settings import is_local_launcher  # noqa: PLC0415

    if is_flyte_launcher(launcher) or is_local_launcher(launcher):
        return flyte_first_slot(str(batch_dir), submission, task, settings.port_slots)
    return first_slot(os.environ, settings.port_slots)


def _task_settings(launcher: Any) -> SlurmSettings:
    """What a task reads of the batch's ``launcher`` settings: a SLURM
    batch's as they are, a Flyte batch's (``launcher.type: flyte``,
    docs/flyte.md) and a local one's as the fields a task reads
    (``FlyteSettings.task_settings``, ``LocalSettings.task_settings``)."""
    from ..flyte.settings import FlyteSettings, is_flyte_launcher  # noqa: PLC0415
    from ..local_batch.settings import (  # noqa: PLC0415
        LocalSettings,
        is_local_launcher,
    )

    if is_flyte_launcher(launcher):
        return FlyteSettings.from_mapping(launcher).task_settings()
    if is_local_launcher(launcher):
        return LocalSettings.from_mapping(launcher).task_settings()
    return SlurmSettings.from_mapping(launcher)


def _select_task_client(cases: list[dict[str, Any]], launcher_env: Any) -> None:
    """Select the CARLA client *cases*' ``server.backend`` needs
    (``carla_release.batch_client_ref``: mini-carla's ue58-dev), before
    anything imports typesafe_carla, which loads its LibCarla on that first
    import (#3864).

    ``scenario`` selects it for the process it runs in, and a SLURM job
    without ``launcher.remote_cwd`` inherits it, but a ``remote_cwd`` job
    starts with none of the submitting shell's environment, and a Flyte pod
    with its image's: the task selects it itself, as ``scenario`` does,
    over the one the environment selects.  A ``launcher.env`` setting
    ``TYPESAFE_CARLA_CARLA_REF`` (*launcher_env*) wins.  Once typesafe_carla
    is loaded the client is the one it loaded, and the server manager says
    what to set.
    """
    from ..carla_release import (  # noqa: PLC0415
        CARLA_REF_ENV,
        batch_client_ref,
        select_client,
    )

    ref = batch_client_ref(cases, launcher_env)
    if ref is None or os.environ.get(CARLA_REF_ENV, "").strip() == ref:
        return
    if "typesafe_carla.carla" in sys.modules:
        logger.warning(
            "server.backend needs the %s client, but typesafe_carla is loaded "
            "already with %s=%s",
            ref,
            CARLA_REF_ENV,
            os.environ.get(CARLA_REF_ENV, ""),
        )
        return
    logger.info("server.backend needs the %s client: %s=%s", ref, CARLA_REF_ENV, ref)
    select_client(ref)


def run_task(manifest_path: Path, submission_index: int, task_index: int) -> int:
    """Run task *task_index* of submission *submission_index*; its exit status."""
    from ..local_batch.settings import is_local_launcher  # noqa: PLC0415
    from ..prepare.docker import LOCAL_JOB_ENV  # noqa: PLC0415

    layout = BatchLayout(manifest_path.resolve().parent.parent)
    manifest = layout.read_manifest()
    submission = layout.submission_record(submission_index)
    if submission is None:
        print(  # noqa: T201
            f"Error: the submission record {layout.submission(submission_index)} "
            "is missing or cannot be read",
            file=sys.stderr,
        )
        return 2
    chunks = submission.get("chunks") or []
    if not 0 <= task_index < len(chunks):
        print(  # noqa: T201
            f"Error: submission {submission_index} has {len(chunks)} task(s), "
            f"not a task {task_index}",
            file=sys.stderr,
        )
        return 2
    chunk = [int(i) for i in chunks[task_index]]
    cases = [manifest["cases"][i] for i in chunk]
    settings = _task_settings(manifest["launcher"])
    # First, before anything that may import typesafe_carla: the crash
    # reporter's set_output_dir below imports examples (#3864).
    _select_task_client(cases, settings.env)
    batch_dir = layout.batch_dir

    task = _Task(layout, submission_index, task_index)
    task.update(cases=chunk)
    # What the task raises, a case's failed attempts and a native crash leave
    # their crash reports beside a local batch's (docs/crash_reports.md).
    crash_report.set_output_dir(batch_dir)

    if manifest.get("typechecked"):
        # Checked by the submitting process, once a config shape: building the
        # same configs here does not check them again.
        from ..typecheck.mode import TYPECHECK_ENV  # noqa: PLC0415

        os.environ[TYPECHECK_ENV] = "off"
    if settings.headless:
        for name in ("DISPLAY", "WAYLAND_DISPLAY"):
            os.environ.pop(name, None)

    signal.signal(signal.SIGTERM, _raise_interrupt)
    signal.signal(signal.SIGUSR1, _raise_interrupt)

    slot: PortSlot | None = None
    domains: RosDomains | None = None
    watchdog: CarlaWatchdog | None = None
    # Converts each case's trajectory log into a Rerun recording as the case
    # ends (rerun.enabled): each task converts its own cases.
    rerun: RerunConverter | None = None
    # Bound before the try: layout.task_port() can raise once the slot is held.
    port_file: Path | None = None
    sampler = _RssSampler()
    exit_status = 0
    try:
        # First, so a task killed from here on leaves its cases no earlier
        # submission's outcome (#2418).
        _clear_earlier_outcomes(layout, submission_index, cases)
        from ..examples import run  # noqa: PLC0415 - CARLA, Hydra, the scenarios

        # Before any thread of this process starts (see _cap_malloc_arenas).
        run._cap_malloc_arenas()
        sampler.start()
        run.load_scenario_plugins()

        if settings.start_stagger_seconds > 0:
            task.update(state="waiting")
            wait_for_start_turn(layout.start_lock, settings.start_stagger_seconds)
        lock_dir = (
            Path(settings.port_lock_dir).expanduser()
            if settings.port_lock_dir
            else None
        )
        slot = acquire_slot(
            settings.port_base,
            settings.port_slots,
            start=_first_slot(
                manifest["launcher"],
                settings,
                batch_dir,
                submission_index,
                task_index,
            ),
            lock_dir=lock_dir,
        )
        # Taken as the configs ask for them (worker_overrides), beside the
        # slot's locks; they go when this process does.
        domains = RosDomains(lock_dir)
        port_file = layout.task_port(submission_index, task_index)
        try:
            watchdog = CarlaWatchdog(slot, port_file)
        except OSError as exc:
            logger.warning("No CARLA watchdog (%s): a SIGKILL would leave CARLA", exc)
        port_file.write_text(f"{slot.rpc}\n", encoding="utf-8")
        logger.info(
            "Task %d of submission %d: %d case(s) %s, ports %s",
            task_index,
            submission_index,
            len(chunk),
            [c["label"] for c in cases],
            slot.to_dict(),
        )
        task.update(state="building", ports=slot.to_dict())

        build_fn = _build_fn(manifest.get("build_scenario_fn"))
        # The environment the batch runs with, which every config of this
        # task is composed with: a local job changes its ROS_DOMAIN_ID below,
        # before the batch's first case is composed here (#4470).
        batch_environ = dict(os.environ)
        configs = []
        timeouts = []
        for case in cases:
            cfg = run._compose_config(case["scenario"], list(case["overrides"]))
            _check_same_config(case, cfg, manifest.get("cwd"), manifest.get("launcher"))
            worker_overrides(cfg, slot, domains)
            # Refused before anything is built, as a local batch refuses it
            # (the submitting process already did, for a batch it checked).
            timeouts.append(run_timeout_seconds(cfg))
            configs.append(cfg)
        if is_local_launcher(manifest["launcher"]):
            # The jobs share the environment they were started with: what
            # joins ROS in this process (a driver policy, say) must not meet
            # another job's nodes.  Set once the configs have read it.
            domain = _env_domain_id(
                os.environ.get("ROS_DOMAIN_ID", "").strip() or "0", "ROS_DOMAIN_ID"
            )
            os.environ["ROS_DOMAIN_ID"] = str(
                _take_domain(domains, domain, "ROS_DOMAIN_ID")
            )
            # Its backends' logs are its own, beside the other jobs' in the
            # batch's directory, as its log is (#4502).
            os.environ[LOCAL_JOB_ENV] = f"{submission_index}_{task_index}"
        else:
            # Not one a SLURM task inherits from the shell it was submitted
            # from (``AUTOWARE_*`` is passed through): its own name stands.
            os.environ.pop(LOCAL_JOB_ENV, None)
        _record_domains(task, domains)
        # A declarative case on another map than its document names, as the
        # submitting process refused it (#1424); refused again, beside
        # check_batch_map, for a manifest it did not check -- and before
        # anything is built.
        run.check_scenario_maps(configs, [str(case["label"]) for case in cases])
        scenarios = []
        for i, (case, cfg) in enumerate(zip(cases, configs), 1):
            logger.info("Building scenario [%d/%d]: %s", i, len(cases), case["label"])
            _ego, scenario = run.build_scenario(cfg, build_scenario_fn=build_fn)
            scenarios.append(scenario)
            del scenario
        for case, scenario_built in zip(cases, scenarios):
            if type(scenario_built).__name__ != case["scenario_class"]:
                raise RuntimeError(
                    f"case {case['label']} built a {type(scenario_built).__name__}, "
                    f"not the {case['scenario_class']} it was submitted as"
                )

        # The batch-level settings, decided as a local batch decides them
        # from all its cases, whichever of them this task runs (#1225).  The
        # submitting process already refused a batch without the extras.
        record = manifest.get("batch_settings")
        if record is None:
            # A manifest that predates the record: from this task's cases.
            first_cfg = configs[0]
            rerun = run.build_rerun_converter(*configs)
            run.apply_canvas(*configs)
            _apply_metrics(run, configs)
        else:
            chosen = _batch_configs(
                run, manifest, record, chunk, configs, slot, domains, batch_environ
            )
            _record_domains(task, domains)
            first_cfg = chosen[int(record.get("first_case", 0))]
            rerun = run.build_rerun_converter(
                *(chosen[int(i)] for i in record.get("rerun_cases", []))
            )
            canvas = record.get("canvas_case")
            run.apply_canvas(*([] if canvas is None else [chosen[int(canvas)]]))
            _apply_metrics(run, configs, record.get("heavy_metrics"))
        # The queue is on the batch's first case's map: a case of this task on
        # another would run on it (#1241).  The submitting process refused
        # such a batch; refused again for a manifest it did not check.
        labels = ["the batch's first case", *(str(case["label"]) for case in cases)]
        run.check_batch_map([first_cfg, *configs], labels)
        # Likewise its traffic backend, built from the first case's config:
        # each case brings only its own road users' parameters (#3568).
        run.check_batch_traffic([first_cfg, *configs], labels)
        # And its server, its backends and its ODD (#3572, #3573, #3575).
        # Compared after worker_overrides: this task's port is every case's.
        run.check_batch_shared([first_cfg, *configs], labels)
        map_paths = run.resolve_map_paths(first_cfg.map)
        # The commit a branch resolved to, for the task's crash reports (#2460).
        crash_report.note_run(map_paths=map_paths)
        queue = run._batch_queue(
            first_cfg,
            map_paths,
            batch_dir,
            extra_server_args=[
                f"-carla-streaming-port={slot.streaming}",
                f"-carla-secondary-port={slot.secondary}",
            ],
            rerun=rerun,
            case_configs=configs,
        )

        task.update(state="running")
        with queue:
            # The queue cools down between consecutive cases, as a local
            # batch's does: after it resets the world the case before left,
            # in the next case's run_all() (#2584).
            for position, (case, cfg, timeout) in enumerate(
                zip(cases, configs, timeouts)
            ):
                index = int(case["index"])
                stem = str(case["stem"])
                layout.result(index).unlink(missing_ok=True)
                _remove_outputs(batch_dir, stem)
                task.update(current=index)
                logger.info(
                    "[%d/%d] case %s (%s)",
                    position + 1,
                    len(cases),
                    case["label"],
                    stem,
                )
                queue.add(
                    scenarios.pop(0),
                    timeout_seconds=timeout,
                    case=run._odd_case(cfg),
                    file_stem=stem,
                    # Its own, on the first case's backend (#3568).
                    traffic=run.traffic_parameters(cfg),
                )
                # The monotonic clock: a wall clock stepped mid-case (NTP)
                # would skew, or make negative, how long it took (#2323).
                started = time.monotonic()
                # A crash report of the case runs it again with `scenario`.
                with crash_report.run_context(
                    batch_dir,
                    overrides=repro_overrides(case, cfg),
                    config_yaml=run.config_yaml(cfg),
                ):
                    (result,) = queue.run_all(release=True, continue_on_error=True)
                # The case's recording is a few milliseconds' work, done in the
                # background: wait for it, so its outcome is in the case's
                # record for `collect`.
                rerun_error = (
                    run.rerun_errors([result], rerun.wait()).get(0)
                    if rerun is not None
                    else None
                )
                write_json(
                    layout.result(index),
                    _case_record(
                        index=index,
                        label=case["label"],
                        stem=stem,
                        result=result,
                        errored=bool(queue.errored_indices()),
                        submission=submission_index,
                        task=task_index,
                        status=task.status,
                        wall_seconds=round(time.monotonic() - started, 3),
                        rerun_error=rerun_error,
                    ),
                )
                task.update(done=[*task.status["done"], index], current=None)
        task.update(state="done", finished=_now(), **sampler.to_dict())
    except KeyboardInterrupt as exc:
        logger.warning("Task interrupted (%s): stopping", exc)
        task.update(
            state="cancelled", finished=_now(), error=str(exc), **sampler.to_dict()
        )
        exit_status = 143
    except BaseException as exc:  # noqa: BLE001 - recorded, then the task fails
        logger.error("Task failed: %s", exc, exc_info=True)
        crash = crash_report.capture(exc) if isinstance(exc, Exception) else None
        task.update(
            state="failed",
            finished=_now(),
            error=f"{type(exc).__name__}: {exc}",
            traceback=traceback.format_exc(),
            **({"crash_report": str(crash)} if crash is not None else {}),
            **sampler.to_dict(),
        )
        exit_status = 1
    finally:
        # Ignore further signals while cleaning up: SLURM sends SIGTERM to
        # every process of the job, and a second one must not cut this short.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
        sampler.stop()
        if rerun is not None:
            from ..rerun_report import report  # noqa: PLC0415

            logger.info("%s", report(rerun.close()))
        if slot is not None:
            left = kill_carla_on_port(slot.rpc)
            if left:
                logger.error("CARLA on port %d still runs: %s", slot.rpc, left)
            else:
                # The file (the job script's pointer to CARLA) goes only once
                # CARLA is gone; a worker cut short here leaves it to the
                # watchdog, which removes it after stopping CARLA.
                if port_file is not None:
                    port_file.unlink(missing_ok=True)
                if watchdog is not None:
                    watchdog.finish()
            # With CARLA left, the watchdog ends it when this process does,
            # and keeps the slot locked until then.
            slot.release(keep_lock=watchdog is not None and bool(left))
        if domains is not None:
            domains.release()
    return exit_status


@contextlib.contextmanager
def task_process(command: Sequence[str]) -> Iterator[None]:
    """Set up the process to run a task, for the ``with`` block.

    Logs the worker's progress at INFO and installs the crash reporter.
    *command* is the command line that runs the task again; a crash report
    written outside any case records it as its repro command.  main() and
    ``scenario-flyte run-task`` both call this, so that the two runners of
    run_task() set up the process the same way."""
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    with crash_report.reporting(command):
        yield


def main(argv: list[str] | None = None) -> int:
    """``python -m autoware_carla_scenario.slurm.worker <manifest> <k> <task>``."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print(  # noqa: T201
            "usage: python -m autoware_carla_scenario.slurm.worker "
            "<manifest> <submission> <task>",
            file=sys.stderr,
        )
        return 2
    # The task again, as the job script runs it, for a report of no case.
    command = [sys.executable, "-m", "autoware_carla_scenario.slurm.worker", *args]
    with task_process(command):
        return run_task(Path(args[0]), int(args[1]), int(args[2]))


if __name__ == "__main__":
    sys.exit(main())
