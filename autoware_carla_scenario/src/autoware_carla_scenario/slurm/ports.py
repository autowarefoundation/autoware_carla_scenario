"""The ports a SLURM task's CARLA and servers listen on, one slot per task.

Several tasks share a node, each with a CARLA of its own, and a user may run
one on the defaults (2000, TrafficManager 8100) besides.  A task takes a slot
of :data:`PORT_SLOT_WIDTH` consecutive ports from ``launcher.port_base``:

==========  ==========================================
``base+0``  CARLA RPC (``server.port``)
``base+1``  CARLA streaming (``-carla-streaming-port``)
``base+2``  CARLA secondary (``-carla-secondary-port``)
``base+3``  TrafficManager (``traffic_manager.port``)
``base+4``  an Autoware bridge the run hosts (``autoware.address``)
``base+5``  a driver bridge the run hosts (``driver.bridge.address``)
==========  ==========================================

The slot to try first comes from the job: ``SLURM_ARRAY_JOB_ID`` plus
``SLURM_ARRAY_TASK_ID``, so the tasks of one array start on different slots.
A slot is taken only when no other task using the same lock directory holds
it -- an exclusive ``flock`` on
``<lock dir>/autoware_carla_scenario-port-<first port>.lock``, released when the
task's process ends, however it ends -- and none of its ports is bound;
otherwise the next one is tried.  The lock directory must be one every job on
the node sees: not ``/tmp`` where a cluster gives each job a private one, so
``/dev/shm/acs-slurm-ports-<uid>`` by default (:func:`default_lock_dir`), or
``launcher.port_lock_dir``.  The default directory is used only if it is
private (:func:`_private_dir_problem`): a real directory, not a symlink, of
this user's that its group and others cannot write to, so that no other user
on the node can create, hold or replace its lock files.  One that is not --
another user made it first -- is passed over with a warning for
``/tmp/acs-slurm-ports-<uid>`` (also where ``/dev/shm`` cannot be used),
checked the same way, and a task with neither stops (#2325).  A configured
``launcher.port_lock_dir`` is not checked: it may be shared on purpose.  Lock
files are opened without following symlinks.  The default 20000-29999 stays below Linux's ephemeral
range (32768-60999), so an outgoing connection never takes a slot's port.

The default directory is per user, so slots (and ROS domains, below) are
exclusive among one user's tasks only.  Another user's task on the node may
take the same slot: only :func:`_port_free` stands in its way, and only once
that task's CARLA has bound its ports, tens of seconds after the slot was
taken.  Users who share nodes set ``launcher.port_lock_dir`` to one directory
they can all write to -- a group's own (e.g. mode 2770) -- and keep a umask
that leaves the lock files readable by the group (docs/slurm.md, "Ports").
Not a world-writable one, where any user on the node could create or hold
every lock file: that is why the default is not shared.

A task's ROS domains are held the same way (:class:`RosDomains`): each domain
id the task's config names is mapped to the first id from it on that no other
task on the node holds (``<lock dir>/autoware_carla_scenario-ros-domain-<id>.lock``),
so the Autoware stacks and ROS 2 egos of tasks sharing a node and a lock
directory never share a DDS domain.  Nothing checks whether a domain is in
use, so another user's tasks with a lock directory of their own may pick the
same one.  Not part of the port slot: a slot's index runs to
``launcher.port_slots`` (1000 by default), past the 233 domains ROS 2 has.
The worker reads a domain id an environment holds with :func:`_env_domain_id`
and checks the range of one before it takes it with :func:`_take_domain`.

The arithmetic of the slots is in :mod:`.port_slots`; this module takes the
slots and re-exports it.
"""

from __future__ import annotations

import errno
import fcntl
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

from ..constants import MAX_ROS_DOMAIN_ID
from .port_slots import (
    PORT_SLOT_WIDTH,
    SlotPorts,
    first_slot,
    lock_name,
    slot_order,
    watchdog_argv,
)

__all__ = [
    "KILL_WAIT_S",
    "PORT_SLOT_WIDTH",
    "CarlaWatchdog",
    "PortSlot",
    "RosDomains",
    "acquire_slot",
    "carla_processes_on_port",
    "default_lock_dir",
    "first_slot",
    "kill_carla_on_port",
]

logger = logging.getLogger(__name__)

#: Where the slot locks are when no node-wide directory can be made: a
#: per-user directory in it.
LOCK_DIR = Path("/tmp")

#: The bits of a mode that give its file's type, and a directory's type
#: (``stat.S_IFMT``'s mask, ``stat.S_IFDIR``): 0o170000 and 0o040000.
_S_IFMT = 61440
_S_IFDIR = 16384
#: Write permission for the group or others (``stat.S_IWGRP | stat.S_IWOTH``,
#: 0o022).
_S_IWGRP_IWOTH = 18

#: How :func:`_private_dir_problem` begins when the directory cannot be made
#: at all (no ``/dev/shm``): passed over without a warning, as before.
_UNMADE = "cannot be made"


def _private_dir_problem(path: Path) -> str:
    """Why *path* cannot hold the slot locks privately, or ``""``: it is
    created (mode 0o700) if missing, and must be a real directory (not a
    symlink) owned by this user that its group and others cannot write to,
    and that this user can write to.

    The check holds once made: no one else can replace the directory in a
    sticky ``/dev/shm`` or ``/tmp``, nor change it, as it is this user's and
    closed to them.
    """
    try:
        path.mkdir(mode=0o700)
    except FileExistsError:
        pass  # checked below, whatever it is
    except OSError as error:
        return f"{_UNMADE} ({error})"
    try:
        info = os.lstat(path)
    except OSError as error:
        return f"cannot be checked ({error})"
    uid = os.getuid()
    if info.st_mode & _S_IFMT != _S_IFDIR:
        return "is not a directory (a symlink or a file)"
    if info.st_uid != uid:
        return f"is owned by uid {info.st_uid}, not {uid}"
    if info.st_mode & _S_IWGRP_IWOTH:
        return f"is writable by others (mode {oct(info.st_mode & 0o777)})"
    if not os.access(path, os.W_OK | os.X_OK):
        return "is not writable"
    return ""


def default_lock_dir(shm: Path = Path("/dev/shm"), tmp: Path = LOCK_DIR) -> Path:
    """A node-wide directory for the slot locks: ``<shm>/acs-slurm-ports-<uid>``
    when it can be made and is private (:func:`_private_dir_problem`), else
    ``<tmp>/acs-slurm-ports-<uid>`` (*tmp* is :data:`LOCK_DIR`), checked alike.

    ``/dev/shm`` is the node's own even where SLURM gives each job a private
    ``/tmp`` (``job_container/tmpfs``), in which two tasks would not see each
    other's locks.  One another user made (or opened) first is passed over
    with a warning: whoever owns or may write to it could hold every lock in
    it, or replace one.

    Raises:
        RuntimeError: Neither is private: both are another user's.
    """
    name = f"acs-slurm-ports-{os.getuid()}"
    problems: list[str] = []
    squatted: list[str] = []
    for parent in (shm, tmp):
        path = parent / name
        problem = _private_dir_problem(path)
        if not problem:
            if squatted:
                logger.warning(
                    "Not taking the port slots' locks in %s; using %s",
                    "; ".join(squatted),
                    path,
                )
            return path
        problems.append(f"{path} ({problem})")
        if not problem.startswith(_UNMADE):
            squatted.append(f"{path} ({problem})")
    raise RuntimeError(
        "No private directory for the port slots' locks: "
        + "; ".join(problems)
        + ". Have the node's administrator remove another user's directory"
        " (chmod go-w one of your own), or set launcher.port_lock_dir to a"
        " directory of your own"
    )


@dataclass
class PortSlot(SlotPorts):
    """A slot of ports this process holds until :meth:`release`."""

    _lock: IO[bytes] | None = None

    def release(self, *, keep_lock: bool = False) -> None:
        """Let the slot go.  With *keep_lock*, only this process's descriptor
        is closed: a process that inherited it (:class:`CarlaWatchdog`) keeps
        the slot locked, which ``LOCK_UN`` would end for every holder."""
        if self._lock is not None:
            try:
                if not keep_lock:
                    fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            finally:
                self._lock.close()
                self._lock = None


def _port_free(port: int) -> bool:
    """Whether nothing listens on *port* (TCP, any address)."""
    for family, address in ((socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::")):
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
        except OSError:
            continue  # no IPv6 on this host
        try:
            # A port left in TIME_WAIT by an earlier CARLA is not taken: CARLA
            # binds with SO_REUSEADDR too.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind((address, port))
        except OSError:
            return False
        finally:
            sock.close()
    return True


def acquire_slot(
    base: int,
    slots: int,
    *,
    start: int,
    lock_dir: Path | None = None,
) -> PortSlot:
    """Take the first free slot from *start* on (wrapping round).

    Raises:
        RuntimeError: Every slot is held or has a port in use.
    """
    lock_dir = default_lock_dir() if lock_dir is None else lock_dir
    lock_dir.mkdir(parents=True, exist_ok=True)
    for index, slot_base in slot_order(base, slots, start):
        stream = _try_lock(lock_dir / lock_name(slot_base))
        if stream is None:
            continue  # held by another task, or another user's lock file
        slot = PortSlot(index=index, base=slot_base, _lock=stream)
        if all(_port_free(port) for port in slot.ports()):
            return slot
        slot.release()
    raise RuntimeError(
        f"No free port slot among {slots} from {base}: every one is held by "
        "another task or has a port in use (launcher.port_base, launcher.port_slots)"
    )


def _try_lock(path: Path) -> IO[bytes] | None:
    """*path* opened and locked (exclusive, not waiting); None when another
    process holds it or it cannot be opened (another user's lock file).

    Opened read-write: on NFS, Linux emulates flock with fcntl locks, and an
    exclusive one needs the file open for writing, so a read-only descriptor
    fails ``LOCK_EX`` with EBADF -- which made every slot and ROS domain
    look held under a ``launcher.port_lock_dir`` on NFS (#2323).  Read-only
    only where it cannot be written (EACCES, EROFS): another user's lock file
    in a shared directory, which a local file system locks read-only too, as
    ``autoware_stack.docker``'s build lock does (#1862, #2187).  Only
    ``BlockingIOError`` means another process holds it; a lock that fails
    otherwise is skipped with a warning naming why.
    """
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EROFS):
            return None
        try:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        except OSError:
            return None
    stream = os.fdopen(fd, "rb")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    except OSError as exc:
        stream.close()
        logger.warning("Cannot lock %s (%s): skipping it", path, exc)
        return None
    return stream


class RosDomains:
    """The ROS domains a task holds, none of them held by another task on the node.

    :meth:`take` maps a domain id the config names (``ros2.domain_id``, an
    ``autoware.launcher.ros_domain_ids`` entry) to the first id from it on
    (up to :data:`~autoware_carla_scenario.constants.MAX_ROS_DOMAIN_ID`, then
    from 0) whose lock no other process holds, and keeps it: the same id
    always maps to the same domain within a task, two different ones to two
    different domains.  The first task on a node gets the ids it asked for.
    The locks go when :meth:`release` is called or the process ends.
    """

    _lock_dir: Path | None
    _highest: int
    _mapped: dict[int, int]
    _held: dict[int, IO[bytes]]

    def __init__(
        self, lock_dir: Path | None = None, *, highest: int = MAX_ROS_DOMAIN_ID
    ) -> None:
        self._lock_dir = lock_dir
        self._highest = highest
        self._mapped = {}
        self._held = {}

    @property
    def mapping(self) -> dict[int, int]:
        """Each configured id taken so far, and the domain it maps to."""
        return dict(self._mapped)

    def take(self, wanted: int) -> int:
        """The domain this task uses for the configured id *wanted*.

        Raises:
            ValueError: *wanted* is not a domain id (0 to the highest).
            RuntimeError: Every domain is held by another task on the node.
        """
        if isinstance(wanted, bool) or not 0 <= wanted <= self._highest:
            raise ValueError(
                f"ROS domain id must be a whole number from 0 to {self._highest}, "
                f"got {wanted!r}"
            )
        if wanted in self._mapped:
            return self._mapped[wanted]
        if self._lock_dir is None:
            self._lock_dir = default_lock_dir()
        self._lock_dir.mkdir(parents=True, exist_ok=True)
        for domain in [*range(wanted, self._highest + 1), *range(wanted)]:
            if domain in self._held:
                continue  # this task's, for another configured id
            stream = _try_lock(
                self._lock_dir / f"autoware_carla_scenario-ros-domain-{domain}.lock"
            )
            if stream is None:
                continue
            self._held[domain] = stream
            self._mapped[wanted] = domain
            if domain != wanted:
                logger.info(
                    "ROS domain %d is another task's on this node: using %d",
                    wanted,
                    domain,
                )
            return domain
        raise RuntimeError(
            f"No free ROS domain on this node: all {self._highest + 1} are held by "
            "this task or other tasks (lower array_parallelism, or use fewer "
            "autoware.launcher.ros_domain_ids)"
        )

    def release(self) -> None:
        """Let every domain go."""
        for stream in self._held.values():
            stream.close()
        self._held.clear()
        self._mapped.clear()


def _env_domain_id(value: str, key: str) -> int:
    """``ROS_DOMAIN_ID`` as an environment holds it (a ``str``), as an int;
    refused naming *key* unless it is a whole number."""
    text = value.strip()
    if not (text.isascii() and text.isdigit()):
        raise ValueError(
            f"{key} must be a ROS domain id, a whole number from 0 to "
            f"{MAX_ROS_DOMAIN_ID}, got {value!r}"
        )
    return int(text)


def _take_domain(domains: RosDomains, wanted: int, key: str) -> int:
    """The task's domain for *wanted*, the value of *key*; an id out of
    range refused naming the key."""
    if not 0 <= wanted <= MAX_ROS_DOMAIN_ID:
        raise ValueError(
            f"{key} must be a ROS domain id, a whole number from 0 to "
            f"{MAX_ROS_DOMAIN_ID}, got {wanted}"
        )
    return domains.take(wanted)


def _server_processes(port: int, groups: set[int]) -> tuple[list[int], set[int]]:
    """The pids of the processes started for RPC port *port*, and the process
    groups they run in that :func:`kill_carla_on_port` signals.

    A process counts when it carries the port's marker,
    ``-carla-rpc-port=<port>``, or runs in a group that one leads or in one
    of *groups*.  ``CarlaServerManager`` runs every server it launches in a
    group of its own, led by a watchdog that carries the marker whatever the
    backend (``server._dying_with_this_process``): mini-carla's command line
    has none, and a launcher's children need not have it (#3850).  Only a
    group whose leader carries it is taken, never the group of a process that
    merely carries it (a stand-in started by a test, which shares the test's).

    A process that has exited counts no more, reaped or not: a zombie's
    ``cmdline`` is empty, so it never carries the port's marker, and a zombie
    in a group is passed over.  A group of *groups* with no process left is
    dropped: Linux reuses no pid as a group's id while the group has a member,
    but once it is empty the id may lead another group (another task's
    server), which must not be signalled.
    """
    marker = f"-carla-rpc-port={port}".encode()
    marked: list[int] = []
    members: list[tuple[int, int]] = []
    for entry in Path("/proc").iterdir():
        if not (entry.name.isascii() and entry.name.isdigit()):
            continue
        pid = int(entry.name)
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
            # The fields after the command name, which may hold a ")".
            fields = (entry / "stat").read_bytes().rsplit(b")", 1)[1].split()
            state, group = fields[0], int(fields[2])
        except (OSError, IndexError, ValueError):
            continue
        if marker in args:
            marked.append(pid)
            if group == pid:
                groups = groups | {pid}
        if state != b"Z":
            members.append((pid, group))
    live = {group for _pid, group in members}
    groups = {group for group in groups if group in live}
    pids = sorted({*marked, *(pid for pid, group in members if group in groups)})
    return pids, groups


def carla_processes_on_port(port: int) -> list[int]:
    """The pids of the CARLA processes started for RPC port *port*: those
    carrying its marker, ``-carla-rpc-port=<port>``, and the rest of the
    process group a process carrying it leads (:func:`_server_processes`).

    A process that has exited counts no more, reaped or not.
    """
    return _server_processes(port, set())[0]


#: How long :func:`kill_carla_on_port` waits for a ``SIGKILL`` to take effect.
KILL_WAIT_S = 2.0


def _wait_until_gone(
    port: int, groups: set[int], timeout_s: float
) -> tuple[list[int], set[int]]:
    """Poll :func:`_server_processes` until no pid is left or *timeout_s*
    has passed; what is left then."""
    deadline = time.monotonic() + timeout_s
    pids, groups = _server_processes(port, groups)
    while pids and time.monotonic() < deadline:
        time.sleep(0.05)
        pids, groups = _server_processes(port, groups)
    return pids, groups


def kill_carla_on_port(
    port: int, *, grace_s: float = 5.0, kill_wait_s: float = KILL_WAIT_S
) -> list[int]:
    """Stop whatever CARLA still runs for *port* (TERM, then KILL); the pids
    still running afterwards, empty when it is gone.

    Each process carrying the port's marker is signalled, and so is every
    process group one of them leads: the server's, which its watchdog leads
    (:func:`_server_processes`).  The watchdog ignores ``SIGTERM`` and exits
    once the server has; a group is remembered, so that what is left of it
    still counts, and is killed, once its leader is gone -- while anything is
    left of it: the ``SIGKILL`` goes only to the groups found then.

    A process ignoring ``SIGTERM`` for *grace_s* gets ``SIGKILL``, which then
    has *kill_wait_s* to take effect.  Only processes of this user can be
    signalled; the port is the task's own slot, so nothing else is started
    with it.
    """
    pids, groups = _server_processes(port, set())
    for sig, wait_s in ((signal.SIGTERM, grace_s), (signal.SIGKILL, kill_wait_s)):
        if not pids:
            break
        sent = False
        for group in sorted(groups):
            try:
                os.killpg(group, sig)
                sent = True
            except (ProcessLookupError, PermissionError):
                pass
        for pid in pids:
            try:
                os.kill(pid, sig)
                sent = True
            except (ProcessLookupError, PermissionError):
                pass
        if not sent:
            # Nothing to wait for: what exited meanwhile is gone, and another
            # user's process outlives any wait.
            return _server_processes(port, groups)[0]
        pids, groups = _wait_until_gone(port, groups, wait_s)
    return pids


class CarlaWatchdog:
    """Stops the task's CARLA if the worker dies without cleaning up.

    CARLA runs in a session of its own (``CarlaServerManager.start``), so the
    ``SIGKILL`` that follows a cancel's ``SIGTERM`` after the scheduler's grace
    period (SLURM's ``KillWait``) reaches the worker but not CARLA -- unless
    the site tracks a job's processes by cgroup.  A worker that is too slow to
    stop CARLA within that period (a node under load) would leave it running,
    holding the GPU and the slot's ports.

    The watchdog is a process of its own (a session of its own too, so the
    job's signals miss it) that holds the read end of a pipe the worker holds
    the write end of.  End of file without a ``done`` first means the worker
    died: it then runs :func:`kill_carla_on_port`.  It also holds the slot's
    lock, so no other task takes the slot before CARLA is gone.

    With *port_file* (the task's ``.port`` file, which the worker would have
    removed), the watchdog removes it once CARLA is gone -- never before: the
    file is the job script's pointer to a CARLA still running, so a watchdog
    killed midway must not have dropped it.  A CARLA that survives keeps it.
    """

    _process: subprocess.Popen[bytes] | None

    def __init__(self, slot: PortSlot, port_file: Path | None = None) -> None:
        pass_fds = [] if slot._lock is None else [slot._lock.fileno()]
        process: subprocess.Popen[bytes] = subprocess.Popen(
            watchdog_argv(
                sys.executable,
                __name__,
                slot.rpc,
                str(port_file) if port_file is not None else None,
            ),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=pass_fds,
        )
        self._process = process

    def finish(self) -> None:
        """The worker cleaned up itself: the watchdog has nothing to do."""
        process, self._process = self._process, None
        if process is None or process.stdin is None:
            return
        try:
            process.stdin.write(b"done")
            process.stdin.close()
        except OSError:
            pass  # it is gone: nothing to tell
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass  # exits by itself; not worth holding the worker up


def _watch(port: int, port_file: str | None = None) -> int:
    if sys.stdin.buffer.read().startswith(b"done"):
        return 0
    left = kill_carla_on_port(port)
    if port_file is not None and not left:
        try:
            Path(port_file).unlink(missing_ok=True)
        except OSError:
            pass
    return 0


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--watch":
        sys.exit(_watch(int(sys.argv[2]), sys.argv[3] if len(sys.argv) == 4 else None))
    sys.exit(2)
