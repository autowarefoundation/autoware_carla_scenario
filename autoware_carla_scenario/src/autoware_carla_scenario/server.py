"""Simulator server lifecycle management: CARLA UE5, or mini-carla.

``server.backend`` picks the simulator :class:`CarlaServerManager` launches
when none answers: ``carla`` (``CarlaUnreal.sh``) or ``mini_carla``, the
rendering-free traffic simulator released with typesafe_carla (the
``mini-carla`` executable, installed with the framework; docs/mini_carla.md),
or ``in_process``, mini-carla running in this interpreter (Pyodide, #3570;
:mod:`.in_process`), which nothing launches.
"""

from __future__ import annotations

import atexit
import importlib.metadata
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import ClassVar, Dict, List, Mapping, Optional

import typesafe_carla.carla as carla

from .atomic_file import write_text_atomically
from .carla_install_paths import installed_executable
from .carla_release import (
    CARLA_REF_ENV,
    MINI_CARLA_CLIENT_REF,
    MINI_CARLA_VERSION_TAG,
    backend_client_problem,
    client_server_mismatch,
    note_server_version,
)
from .dotenv_file import load_run_dotenv
from .in_process import InProcessSimulator, load_in_process_simulator

# The run's own ``.env`` (the nearest one from the working directory up); the
# environment wins over it.  ``scenario-setup`` loads the same file the same
# way (dotenv_file, #2851).
load_run_dotenv()

logger = logging.getLogger(__name__)

#: ``server.backend``: CARLA UE5, launched through ``CarlaUnreal.sh``.
BACKEND_CARLA = "carla"
#: ``server.backend``: mini-carla, the simulator installed with the framework.
BACKEND_MINI_CARLA = "mini_carla"
#: ``server.backend``: mini-carla in this interpreter (Pyodide), registered
#: by a package in the entry point group :data:`.in_process.ENTRY_POINT_GROUP`.
BACKEND_IN_PROCESS = "in_process"
#: Every ``server.backend``.
BACKENDS = (BACKEND_CARLA, BACKEND_MINI_CARLA, BACKEND_IN_PROCESS)
#: The backends that serve a map given as an ``.xodr`` under its name
#: (:meth:`CarlaServerManager.serve_map`), rather than have it installed into
#: a CARLA: mini-carla's, in a process or in this interpreter.
SERVED_MAP_BACKENDS = (BACKEND_MINI_CARLA, BACKEND_IN_PROCESS)

#: The variable naming the mini-carla executable to run, as the mini_carla
#: launcher reads it; unset, the one the wheel installed beside this
#: interpreter, else the one on ``PATH``.
MINI_CARLA_BIN_ENV = "MINI_CARLA_BIN"
_MINI_CARLA_BINARY = "mini-carla"


def check_backend(backend: str) -> None:
    """Refuse a ``server.backend`` that is none of :data:`BACKENDS`."""
    if backend not in BACKENDS:
        raise ValueError(
            f"server.backend must be one of {', '.join(BACKENDS)} (got {backend!r})"
        )


def maps_dir_problem(backend: str, host: str, maps_dir: str) -> Optional[str]:
    """Why *maps_dir* (a ``mini_carla_maps_dir``) is not a directory of
    maps -- ``"must be a directory: <resolved path> does not exist"``, ``"...
    is not a directory"`` or ``"... cannot be read (<error>)"`` -- or ``None``
    when it is one, or when no simulator here reads it: a *backend* that
    serves no maps (:data:`SERVED_MAP_BACKENDS`), or a mini-carla at a *host*
    (bracketed or not) that is not this machine (#3556).  The in-process
    simulator reads it in this interpreter, whatever the *host* (#3598).

    ``~`` is expanded, as the served maps directory expands it.
    """
    if backend not in SERVED_MAP_BACKENDS:
        return None
    path = Path(maps_dir)
    try:
        path = path.expanduser()
        if path.is_dir():
            return None
        reason = "is not a directory" if path.exists() else "does not exist"
        shown = path.resolve()
    except (OSError, RuntimeError) as exc:
        reason = f"cannot be read ({exc})"
        shown = path
    # Only a mini-carla launched here reads it: one at another host is used
    # as it is.  Asked last, as it may ask the resolver.
    if backend == BACKEND_MINI_CARLA and not _is_local_host(_unbracketed_host(host)):
        return None
    return f"must be a directory: {shown} {reason}"


def mini_carla_executable() -> Optional[Path]:
    """The mini-carla executable: ``MINI_CARLA_BIN``, else the one installed
    beside this interpreter (the ``mini-carla`` wheel, a dependency of the
    framework, puts it in the environment's ``bin``), else the one on
    ``PATH``; ``None`` when there is none."""
    configured = os.environ.get(MINI_CARLA_BIN_ENV, "").strip()
    if configured:
        return Path(configured).expanduser()
    beside = Path(sys.executable).parent / _MINI_CARLA_BINARY
    if beside.is_file():
        return beside
    found = shutil.which(_MINI_CARLA_BINARY)
    if found is not None:
        return Path(found)
    return None


def mini_carla_version_problem() -> Optional[str]:
    """Say what is wrong with the installed mini-carla, or ``None``.

    mini-carla is released with typesafe-carla under the same version and
    tested against that client only, so the two distributions must agree.
    Unchecked when ``MINI_CARLA_BIN`` names the executable (a source build).
    """
    if os.environ.get(MINI_CARLA_BIN_ENV, "").strip():
        return None
    try:
        simulator = importlib.metadata.version("mini-carla")
    except importlib.metadata.PackageNotFoundError:
        return (
            "server.backend=mini_carla, but mini-carla is not installed. The "
            "framework installs it with itself on Linux x86_64 and aarch64, the "
            "platforms it has wheels for: reinstall autoware-carla-scenario "
            "there, or set "
            f"{MINI_CARLA_BIN_ENV} to the simulator's executable (a source build)."
        )
    try:
        client = importlib.metadata.version("typesafe-carla")
    except importlib.metadata.PackageNotFoundError:
        return None
    if simulator != client:
        return (
            f"mini-carla {simulator} is installed beside typesafe-carla {client}: "
            "the simulator is released with the client under the same version and "
            f"tested against that one only. Install mini-carla=={client} (the "
            "framework pins both)."
        )
    return None


def fog_density_scale_args(scale: float) -> List[str]:
    """``CarlaUnreal.sh`` arguments setting ``carla.Weather.FogDensityScale``.

    How thick a ``fog_density`` is drawn; pass them as *extra_args*.
    """
    return [f"-ExecCmds=carla.Weather.FogDensityScale {scale}"]


#: ``server.quality_level``: CARLA's rendering quality levels
#: (``-quality-level=``; CARLA's "Rendering options").
QUALITY_LEVELS = ("Low", "Epic")


def quality_level_args(level: str) -> List[str]:
    """``CarlaUnreal.sh`` arguments setting the rendering quality *level*
    (one of :data:`QUALITY_LEVELS`); pass them as *extra_args*.

    ``Low`` alone leaves ray tracing on: CARLA's ``DefaultEngine.ini`` turns
    it on and the Low profile does not turn it off (:data:`RAY_TRACING_CVAR`
    in *engine_settings* of :class:`CarlaServerManager` does).

    Raises:
        ValueError: If *level* is none of :data:`QUALITY_LEVELS`.
    """
    if level not in QUALITY_LEVELS:
        raise ValueError(
            f"quality_level must be one of {', '.join(QUALITY_LEVELS)} or null "
            f"(got {level!r})"
        )
    return [f"-quality-level={level}"]


#: The console variable turning CARLA's ray tracing on (``1``) or off (``0``);
#: read only at startup, so set through :func:`write_engine_settings`.
RAY_TRACING_CVAR = "r.RayTracing"
_SYSTEM_SETTINGS = "[SystemSettings]"


def carla_user_engine_ini() -> Path:
    """The user ``Engine.ini`` a packaged CARLA (``CarlaUnreal.sh``) reads
    over its ``DefaultEngine.ini``.

    A Shipping build ignores ``-ini:Engine:`` on its command line, so a
    setting it has to start with, as ``r.RayTracing``, is written here.
    """
    return Path.home() / ".config/Epic/CarlaUnreal/Saved/Config/Linux/Engine.ini"


def _ini_key(line: str) -> str:
    """The key of an ini *line* (``key=value``), lower-cased; ``""`` for
    none."""
    stripped = line.strip()
    if not stripped or stripped.startswith((";", "#")) or "=" not in stripped:
        return ""
    return stripped.split("=", 1)[0].strip().lower()


def set_system_setting(text: str, key: str, value: str) -> str:
    """*text*, an ini file, with ``key=value`` in its first
    ``[SystemSettings]`` section.

    The section's own ``key`` lines (case ignored) are replaced by one, put
    after its last line that is not blank; the section is appended when
    there is none.  Every other line is kept.
    """
    lines = text.splitlines()
    headers = [i for i, line in enumerate(lines) if line.strip().startswith("[")]
    section = next(
        (i for i in headers if lines[i].strip().lower() == _SYSTEM_SETTINGS.lower()),
        None,
    )
    if section is None:
        if lines and lines[-1].strip():
            lines.append("")
        lines.append(_SYSTEM_SETTINGS)
        section = len(lines) - 1
    end = next((i for i in headers if i > section), len(lines))
    body = [line for line in lines[section + 1 : end] if _ini_key(line) != key.lower()]
    filled = len(body)
    while filled and not body[filled - 1].strip():
        filled -= 1
    body.insert(filled, f"{key}={value}")
    return "\n".join([*lines[: section + 1], *body, *lines[end:]]) + "\n"


def write_engine_settings(
    settings: Mapping[str, str], path: Optional[Path] = None
) -> Path:
    """Write *settings* into the ``[SystemSettings]`` of CARLA's user
    ``Engine.ini`` (*path*, else :func:`carla_user_engine_ini`), keeping the
    rest of the file, for the CARLA launched next to read.

    The file is CARLA's own user settings: what is written stays for every
    later launch of a CARLA that reads it, until it is written again.  It is
    replaced in one rename, and only when it changes.

    Returns:
        The file.
    """
    target = carla_user_engine_ini() if path is None else path
    current = target.read_text(encoding="utf-8") if target.is_file() else ""
    updated = current
    for key, value in settings.items():
        updated = set_system_setting(updated, key, value)
    if updated != current:
        target.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomically(target, updated)
    return target


#: Runs CARLA's launcher as its child and stops it when the process that
#: started it dies (#707).  CARLA runs in a session of its own, so neither the
#: SIGTERM that ends a run nor the SIGKILL a sweeper sends a job past its
#: timeout reaches it, and ``atexit`` runs on neither.  This watchdog leads
#: CARLA's process group: every second it checks its parent (*argv[1]*) is
#: still there, and once it is gone it sends the group SIGTERM, gives CARLA
#: *argv[2]* seconds and then sends SIGKILL.  While it waits it looks for
#: the rest of the group every 0.2 s -- sleeping once the launcher has
#: exited, as ``child.wait()`` then returns at once (#2198).
#: ``CarlaUnreal.sh`` runs UE5 as a child rather than ``exec``-ing it, which is
#: why the whole group is signalled.  *argv[3]* is the server's
#: ``-carla-rpc-port=<port>``, which the watchdog only carries: the SLURM
#: cleanup (:func:`~autoware_carla_scenario.slurm.ports.carla_processes_on_port`,
#: the job script) finds the server's group by it, mini-carla's too, whose
#: own command line has no such argument (#3850).  The command is the rest.
#:
#: The parent is polled rather than ``prctl(PR_SET_PDEATHSIG)`` asked for (the
#: Autoware launcher's ``_DIE_WITH_PARENT``): that one fires when the *thread*
#: that started the child ends, which would stop a server started from a
#: worker thread that has since finished.  The watchdog's own SIGTERM, which
#: :meth:`CarlaServerManager.stop` sends the group, is caught and ignored --
#: not ``SIG_IGN``, which CARLA would inherit -- so the watchdog lives until
#: CARLA exits and then exits with its code.
_WATCHDOG = (
    "import os, signal, subprocess, sys, time\n"
    "parent, grace = int(sys.argv[1]), float(sys.argv[2])\n"
    "signal.signal(signal.SIGTERM, lambda signum, frame: None)\n"
    "def rest_of_group():\n"
    "    me, group = os.getpid(), os.getpgid(0)\n"
    "    try:\n"
    "        names = os.listdir('/proc')\n"
    "    except OSError:\n"
    "        return True\n"
    "    for name in names:\n"
    "        if not (name.isascii() and name.isdigit()) or int(name) == me:\n"
    "            continue\n"
    "        try:\n"
    "            with open('/proc/%s/stat' % name, encoding='utf-8',\n"
    "                      errors='replace') as stat:\n"
    "                fields = stat.read().rsplit(')', 1)[1].split()\n"
    "        except (OSError, IndexError):\n"
    "            continue\n"
    "        if int(fields[2]) == group and fields[0] != 'Z':\n"
    "            return True\n"
    "    return False\n"
    "def stop_group():\n"
    "    os.killpg(0, signal.SIGTERM)\n"
    "    deadline = time.monotonic() + grace\n"
    "    while time.monotonic() < deadline and rest_of_group():\n"
    "        try:\n"
    "            child.wait(timeout=0.2)\n"
    "        except subprocess.TimeoutExpired:\n"
    "            pass\n"
    "        else:\n"
    "            time.sleep(0.2)\n"
    "    os.killpg(0, signal.SIGKILL)\n"
    "if os.getppid() != parent:\n"
    "    sys.exit(143)\n"
    "child = subprocess.Popen(sys.argv[4:])\n"
    "while True:\n"
    "    try:\n"
    "        code = child.wait(timeout=1.0)\n"
    "        break\n"
    "    except subprocess.TimeoutExpired:\n"
    "        pass\n"
    "    if os.getppid() != parent:\n"
    "        stop_group()\n"
    "sys.exit(code if code >= 0 else 128 - code)\n"
)

#: Seconds the watchdog gives CARLA between SIGTERM and SIGKILL.
_WATCHDOG_GRACE_S = 10.0


def _dying_with_this_process(argv: List[str], port: int) -> List[str]:
    """*argv*, run under :data:`_WATCHDOG`: stopped when this process dies.

    The watchdog carries the ``-carla-rpc-port=<port>`` of the server on
    *port*, which the SLURM cleanup finds the server's process group by,
    whatever the backend (#3850).

    ``-I``: the watchdog imports nothing from the run's directory or
    ``PYTHONPATH`` -- a scenario package's ``signal.py`` must not stand in for
    the standard library's.
    """
    return [
        sys.executable,
        "-I",
        "-c",
        _WATCHDOG,
        str(os.getpid()),
        str(_WATCHDOG_GRACE_S),
        f"{_RPC_PORT_ARG}{port}",
    ] + argv


def _exit_description(code: int) -> str:
    """How the process :func:`_dying_with_this_process` ran exited, given
    its return code: the watchdog exits with the server's own code, or with
    128 plus the signal that killed the server, as a shell does; a negative
    code is the signal that killed the watchdog itself."""
    if code < 0:
        return f"been killed by {_signal_name(-code)}"
    if code > 128:
        return f"exited with code {code} (killed by {_signal_name(code - 128)})"
    return f"exited with code {code}"


def _signal_name(number: int) -> str:
    """``SIGKILL`` for 9; ``signal 99`` for a number that names none."""
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def _unbracketed_host(host: str) -> str:
    """*host* without the brackets of an IPv6 literal (``"[::1]"`` is
    ``"::1"``), as the socket API and ``carla.Client`` take it; any other
    host as it is."""
    if len(host) >= 2 and host.startswith("[") and host.endswith("]"):
        return host[1:-1]
    return host


def _host_port(host: str, port: int) -> str:
    """*host*:*port* for a message, an IPv6 address in brackets
    (``[::1]:2000``)."""
    if ":" in host:
        return f"[{host}]:{port}"
    return f"{host}:{port}"


#: The ``CarlaUnreal.sh`` argument that sets the port CARLA listens on.
_RPC_PORT_ARG = "-carla-rpc-port="

#: Every argument CARLA reads the port it listens on from, in the order it
#: looks for them (``UCarlaSettings::LoadSettings``): the first one found
#: wins, so an earlier one overrides the :data:`_RPC_PORT_ARG` appended to
#: the command.
_RPC_PORT_ARGS = (
    "-world-port=",
    "-carla-port=",
    _RPC_PORT_ARG,
    "-carla-world-port=",
)


def _rpc_port_value(arg: str) -> Optional[str]:
    """The port *arg* sets CARLA's RPC port to, as written, or ``None`` when
    it is not one of :data:`_RPC_PORT_ARGS`.

    Unreal reads them case-insensitively, so they are matched whatever their
    case, and with a second leading ``-`` (``--world-port=``) too.
    """
    spelled = arg.lower()
    dashes = 1 if spelled.startswith("--") else 0
    for prefix in _RPC_PORT_ARGS:
        if spelled[dashes:].startswith(prefix):
            return arg[dashes + len(prefix) :]
    return None


def _check_rpc_port_args(extra_args: List[str], port: int) -> None:
    """Refuse an argument of *extra_args* that moves the port CARLA listens on
    away from *port*.

    CARLA reads that port from ``-world-port=``, ``-carla-port=``,
    ``-carla-rpc-port=`` and ``-carla-world-port=`` (:data:`_RPC_PORT_ARGS`),
    each matched whatever its case and with a second leading ``-``
    (``--carla-rpc-port=``) too.

    Raises:
        ValueError: If one of them names another port, or no port: CARLA
            would listen there while the manager waited at *port*.
    """
    for arg in extra_args:
        value = _rpc_port_value(arg)
        if value is None:
            continue
        digits = value != "" and all(c in "0123456789" for c in value)
        if not (digits and int(value) == port):
            raise ValueError(
                f"extra_args has {arg!r}, but the server's port is {port}: CARLA "
                f"would listen on {value!r} while the manager waits on {port}. "
                "Set the port (server.port) instead, or make them the same."
            )


def _is_loopback_literal(name: str) -> bool:
    """Whether *name* (lower case, unbracketed) is ``localhost`` or a loopback
    address: IPv4 ``127.0.0.0/8``, IPv6 ``::1`` or IPv4-mapped
    ``::ffff:127.x.y.z``, spelled out without ``ipaddress``.
    Not serve_bind's ``is_loopback``: this one also takes ``*.localhost``
    names, and takes neither a scoped address (``::1%lo``) nor an
    IPv4-mapped one written in hex (``::ffff:7f00:1``).
    """
    if name == "localhost" or name.endswith(".localhost"):
        return True
    if name in ("::1", "0:0:0:0:0:0:0:1"):
        return True
    if name.startswith("::ffff:"):
        name = name[len("::ffff:") :]
    parts = name.split(".")
    if len(parts) != 4:
        return False
    for part in parts:
        if not part or len(part) > 3 or any(c not in "0123456789" for c in part):
            return False
        if int(part) > 255:
            return False
    return int(parts[0]) == 127


def _is_local_host(host: str) -> bool:
    """Whether *host* names this machine, so that a CARLA server
    :class:`CarlaServerManager` launches here is the one reached at it.

    The rule (docs/installation.md, "CARLA Simulator"):

    * ``localhost`` (and ``*.localhost``), an IPv4 loopback address
      (``127.0.0.0/8``), ``::1`` (bracketed or not) or an IPv4-mapped
      loopback address, without asking the system; an empty host, which the
      socket API reads as this machine, too;
    * this machine's own name (``socket.gethostname()``);
    * any other name or address that resolves to an address of one of this
      machine's interfaces (``0.0.0.0``, the LAN address, a name for it in
      ``/etc/hosts``): one a socket can be bound to here.

    Anything else -- an address of another machine, a name that does not
    resolve -- is remote: a server launched here would never answer there.
    """
    name = host.strip().strip("[]").rstrip(".").lower()
    if name == "" or _is_loopback_literal(name):
        return True
    if name == socket.gethostname().strip().rstrip(".").lower():
        return True
    # bind() resolves the name for its family and is refused (EADDRNOTAVAIL,
    # or a resolver error) unless the address is one of this machine's.
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.bind((name, 0))
            return True
        except (OSError, ValueError):
            # ValueError: a name the IDNA codec refuses (a label too long).
            continue
    return False


class _SnapshotLayoutMismatch(RuntimeError):
    """A reached mini-carla whose snapshot layout the client selected cannot
    read (:meth:`CarlaServerManager._check_snapshot_layout`), raised from
    inside the check's ``try``, which turns other errors into a warning."""


class CarlaServerManager:
    """Start and stop a CARLA UE5 server process.

    The path to the server's launcher (``CarlaUnreal.sh``) is read from the
    ``CARLA_EXECUTABLE`` environment variable, or, when that is not set, is the
    one ``scenario-setup`` installed (``~/.autoware_carla_scenario/bin/carla``).

    If *reuse_if_running* is ``True`` (the default) and a CARLA server is
    already reachable on *host*:*port* at the time :meth:`start` is called,
    no new process is launched – the existing server is reused.  This is the
    recommended mode for local development where CARLA may already be running.
    A reused server is never stopped: not by :meth:`stop`, and not when this
    process ends.

    A server is only ever launched on this machine, so only for a *host* that
    names it (``localhost``, a loopback address, this machine's name or one of
    its addresses).  For any other host :meth:`start` uses the server already
    listening there, and raises at once when there is none: it never launches
    one here and waits for it to appear at the remote address.

    A server this manager launched does not outlive the process that launched
    it, however that process ends: :meth:`stop` (or ``with``, or ``atexit``)
    stops it when the process exits normally, and a watchdog that leads its
    process group stops it when the process is killed (``SIGTERM``, or the
    ``SIGKILL`` a sweeper sends a job past its timeout), within a second or so
    and then a grace period.

    Example – managed lifecycle::

        with CarlaServerManager() as server:
            client = carla.Client(server.host, server.port)
            ...

    Example – reuse an already-running server::

        manager = CarlaServerManager(reuse_if_running=True)
        manager.start()   # no-op if CARLA is already up
        ...
        manager.stop()    # no-op if the server was not launched by us
    """

    ENV_VAR: ClassVar[str] = "CARLA_EXECUTABLE"
    #: How long :meth:`start` keeps pinging a local port that accepts a
    #: connection but did not answer as CARLA within one ping, before it
    #: gives up (with *reuse_if_running*): a busy CARLA is slow to answer.
    REUSE_PING_S: ClassVar[float] = 30.0
    #: How long a reused mini-carla's first world snapshot is waited for, to
    #: check its ``--carla-ref`` (:meth:`_check_snapshot_layout`).
    SNAPSHOT_WAIT_S: ClassVar[float] = 3.0
    #: How many times that check reads the world, while another client's
    #: ``load_world`` changes it between the reads.
    SNAPSHOT_ATTEMPTS: ClassVar[int] = 3

    host: str
    port: int
    timeout: float
    extra_args: List[str]
    reuse_if_running: bool
    backend: str
    mini_carla_maps_dir: Optional[str]
    engine_settings: Dict[str, str]
    _process: Optional[subprocess.Popen[bytes]]
    _reused: bool
    _launcher: Optional[Path]
    _maps: Dict[str, str]
    _launched_maps: Dict[str, str]
    _work_dir: Optional[str]
    _in_process: Optional[InProcessSimulator]
    _reached_mini_carla: bool

    def __init__(
        self,
        host: str = "localhost",
        port: int = 2000,
        timeout: float = 120.0,
        extra_args: Optional[List[str]] = None,
        reuse_if_running: bool = True,
        backend: str = BACKEND_CARLA,
        mini_carla_maps_dir: Optional[str] = None,
        engine_settings: Optional[Mapping[str, str]] = None,
    ) -> None:
        """Initialize the server manager.

        Args:
            host: Hostname to connect / bind the CARLA server to.  An IPv6
                address may be bracketed (``"[::1]"``); :attr:`host` holds it
                without the brackets, as a client connects to it.
            port: TCP port for the CARLA RPC server.
            timeout: Seconds to wait for the server to become reachable
                after launching it.  Defaults to 120 s (UE5 can be slow
                on first boot).
            extra_args: Additional CLI arguments passed to ``CarlaUnreal.sh``.
                A ``-carla-rpc-port=`` among them, or another argument
                CARLA reads its port from (``-world-port=``,
                ``-carla-port=``, ``-carla-world-port=``; in any case, or
                with a second leading ``-``), must name *port*: one that
                names another makes :meth:`start` raise ``ValueError`` rather
                than wait for a server on the wrong port.
            reuse_if_running: When ``True`` (default), :meth:`start` skips
                launching a new process if a CARLA server is already
                reachable on *host*:*port*.  :meth:`stop` is also a no-op
                in that case so the externally-managed server is left alive.
            backend: The simulator launched (:data:`BACKENDS`): ``"carla"``
                (``CarlaUnreal.sh``, with *extra_args*) or ``"mini_carla"``
                (the ``mini-carla`` executable, which takes none of them; it
                serves the maps :meth:`serve_map` names and those in
                *mini_carla_maps_dir*), or ``"in_process"``: the simulator
                registered in this interpreter
                (:func:`~.in_process.load_in_process_simulator`), which
                :meth:`start` loads and gives the maps :meth:`serve_map`
                names (and a map of *mini_carla_maps_dir* once the run is to
                load it, :meth:`serve_from_maps_dir`), and :meth:`stop`
                closes; nothing is launched.
            mini_carla_maps_dir: With ``backend="mini_carla"`` or
                ``"in_process"``, a directory of ``<Name>.xodr`` maps the
                simulator offers too.
            engine_settings: ``[SystemSettings]`` console variables a CARLA
                this manager launches starts with, as ``{RAY_TRACING_CVAR:
                "0"}`` turning ray tracing off (about 1.8 GB less GPU memory
                on CARLA 1.0, which an 8 GB GPU needs to reload a map).
                Written into CARLA's user ``Engine.ini`` before the launch
                (:func:`write_engine_settings`), where they stay for later
                launches.  Not used for mini-carla, nor for a server that is
                reused.

        Raises:
            ValueError: If *backend* is none of :data:`BACKENDS`, or is
                ``"mini_carla"`` at a local *host*, or ``"in_process"``, and
                *mini_carla_maps_dir* names no existing directory (#3556,
                #3598).
        """
        check_backend(backend)
        if mini_carla_maps_dir is not None:
            problem = maps_dir_problem(backend, host, mini_carla_maps_dir)
            if problem is not None:
                raise ValueError(f"mini_carla_maps_dir {problem}")
        self.backend = backend
        self.mini_carla_maps_dir = mini_carla_maps_dir
        # mini-carla renders nothing and reads no Engine.ini.
        self.engine_settings = (
            dict(engine_settings or {}) if backend == BACKEND_CARLA else {}
        )
        self._maps = {}
        # The maps the mini-carla start() last launched was given.
        self._launched_maps = {}
        self._work_dir = None
        self.host = _unbracketed_host(host)
        self.port = port
        self.timeout = timeout
        self.extra_args = []
        if extra_args:
            self.extra_args = extra_args
        self.reuse_if_running = reuse_if_running
        self._process = None
        self._reused = False  # True when we connected to an existing server
        self._launcher = None  # The launcher start() last ran.
        self._in_process = None  # The in-process simulator start() loaded.
        # Whether the server _check_client_matches last reached reports
        # itself as mini-carla, whatever the backend (#4344).
        self._reached_mini_carla = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Launch (or reuse) the CARLA server.

        Behaviour:
        0. If the process an earlier :meth:`start` launched is still running,
           return: starting a started manager does nothing, so it stays the
           server's owner and :meth:`stop` still stops it (a queue handed the
           server, ``ScenarioQueue(server=...)``, starts it again), unless it
           is a mini-carla launched without a map :meth:`serve_map` has
           served since (or at another path).  One that has exited is
           launched again, by the steps below.
        1. If *reuse_if_running* is ``True`` and the server is already
           reachable, record that we are reusing it and return immediately.
        2. If *host* is not this machine, raise: a server launched here would
           never answer at it.
        3. If something else already listens on *host*:*port*, raise rather
           than launch a server that could not bind it: with
           *reuse_if_running* ``False``, any process accepting a connection
           there; with it ``True``, one that keeps refusing to answer as CARLA
           for :attr:`REUSE_PING_S` (a busy CARLA can miss one ping's 2 s
           deadline, so it is pinged again until then, and reused once it
           answers; a port that stops accepting connections meanwhile, as
           one a server shutting down held, is launched on).
        4. Otherwise, find the launcher (:meth:`executable`), launch the
           process, and poll until the server accepts connections.  Its own
           process is checked before each ping: once it has exited,
           :meth:`start` fails with its exit code, even if a server then
           answers on the port (that one is not the server it launched).

        A remote server is therefore always reused, so a queue never restarts
        one (:meth:`ScenarioQueue._server_down` asks only for a server it
        launched): a run it drops fails as on any reused server.

        Raises:
            ValueError: If a ``-carla-rpc-port=`` in *extra_args*, or
                another argument CARLA reads its port from, names a port
                other than *port* (checked only when a server is to be
                launched).
            RuntimeError: If *host* is remote and no server answers there,
                the port is taken by a process that is not a CARLA server
                to reuse, there is no launcher (when a new process must be
                launched), the launched process exits before it answers,
                the executable does not exist, or the server does not become
                reachable within *timeout* seconds, or a reused mini-carla
                does not offer a map :meth:`serve_map` serves (#3497), or
                the mini-carla this manager launched and is still running
                does not offer one it could not be given (#3555).
        """
        if self.backend == BACKEND_IN_PROCESS:
            self._start_in_process()
            return
        process = self._process
        if process is not None and process.poll() is None:
            # Its own server, still running: pinged, it would answer and be
            # marked reused, which stop() and atexit never stop (#56).
            self._check_launched_maps()
            return
        remote = not _is_local_host(self.host)
        # A remote server is the one there or none: never launched here, so
        # reuse_if_running=False has nothing to launch instead of it.
        if (self.reuse_if_running or remote) and self._ping():
            self._reuse()
            return
        if remote:
            raise RuntimeError(
                f"No CARLA server reachable at {_host_port(self.host, self.port)}; the runner "
                "only launches CARLA for a local host (localhost, a loopback "
                "address or this machine's own name or address). Start the server "
                "there, or check server.host and server.port."
            )
        # A server launched onto a taken port dies on it, while the process
        # holding it may answer the pings meant for the new one (#2233).
        if self._tcp_connects():
            if not self.reuse_if_running:
                raise RuntimeError(
                    f"Port {self.port} on {self.host} is in use by another process; "
                    "a CARLA server launched there could not listen on it. Stop "
                    "that process, choose another server.port, or, if it is a CARLA "
                    "server to use, set reuse_if_running=True."
                )
            if self._ping_for(self.REUSE_PING_S):
                self._reuse()
                return
            # A port freed while it was pinged (a server still shutting
            # down, as a queue's restart stops one) is launched on.
            if self._tcp_connects():
                raise RuntimeError(
                    f"Port {self.port} on {self.host} is in use by a process that "
                    f"did not answer as a CARLA server within {self.REUSE_PING_S:g}s; "
                    "a CARLA server launched there could not listen on it. Stop "
                    "that process, wait until the CARLA server there answers, or "
                    "choose another server.port."
                )

        exe_path = self._launcher_path()
        self._launcher = exe_path
        cmd = self._launch_command(exe_path)
        # start_new_session=True puts the watchdog, CarlaUnreal.sh and all its
        # children (the actual UE5 binary) into a new process group so that
        # stop() can kill the entire group with os.killpg(), and the
        # watchdog can do the same if this process dies without stopping it.
        log = self._mini_carla_log()
        if log is not None and self.backend == BACKEND_MINI_CARLA:
            # mini-carla's own output, which an error quotes (_log_hint).
            log_path: Path = log
            # A descriptor rather than a file object.
            output = os.open(
                str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644
            )
            try:
                self._process = subprocess.Popen(  # noqa: S603 - the extra's simulator
                    _dying_with_this_process(cmd, self.port),
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                os.close(output)
        else:
            self._write_engine_settings()
            self._process = subprocess.Popen(  # noqa: S603 - the user's own launcher
                _dying_with_this_process(cmd, self.port),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        self._reused = False
        # Guarantee cleanup even if __exit__ / stop() is never called explicitly
        # (e.g. pytest interrupted by Ctrl-C or an unhandled exception).
        atexit.register(self.stop)
        try:
            self._wait_until_ready()
            self._check_client_matches()
        except BaseException:
            # A server that never became reachable (or a Ctrl-C while
            # waiting) is not left for atexit: the caller gets no manager to
            # stop, since a failed __enter__ skips __exit__ (#711).  One that
            # exited is not reported again: the error quotes its log.
            self._stop(report_exit=False)
            raise

    def _start_in_process(self) -> None:
        """:meth:`start` for ``backend="in_process"``: load the registered
        simulator (once), and give it every map :meth:`serve_map` named
        (a map of :attr:`mini_carla_maps_dir` among them once
        :meth:`serve_from_maps_dir` has named it, #3598).

        No process, no port: the client reaches it on its usual connection
        path.  It is mini-carla, so the runs steer as on mini-carla
        (:func:`~.carla_release.server_is_mini_carla`).

        Raises:
            InProcessSimulatorError: None is registered, more than one is,
                or the one registered cannot be made here (natively).
        """
        simulator = self._in_process
        if simulator is None:
            simulator = load_in_process_simulator()
            self._in_process = simulator
            self._launched_maps = {}
            atexit.register(self.stop)
        for short, resolved in self._maps.items():
            if self._launched_maps.get(short) != resolved:
                simulator.serve_map(short, resolved)
                self._launched_maps[short] = resolved
        self._reused = False
        note_server_version(MINI_CARLA_VERSION_TAG)

    def serve_map(self, name: str, xodr_path: str) -> None:
        """Have a mini-carla this manager launches offer *xodr_path* as the
        map *name* (its short name: ``load_world(name)`` loads it).

        Only for ``backend="mini_carla"`` and ``"in_process"``.  An
        in-process simulator :meth:`start` has loaded is given the map at
        once, otherwise at :meth:`start`.  A mini-carla this manager has
        launched and is still running is given the map at once: it reads its
        ``--maps-dir`` at each ``get_available_maps``/``load_world``, so the
        map is linked into it (as a queue handed a started manager serves
        its own, #3555); otherwise it takes effect at the next launch.  A
        mini-carla :meth:`start` reuses instead is not given the map, so
        reusing one that does not offer it is refused (#3497).

        Raises:
            FileNotFoundError: If *xodr_path* is not an existing file: it
                would be linked as a dangling ``<Name>.xodr`` that mini-carla
                lists but cannot load (#3163).
        """
        # Resolved once, here: what is linked, and what start() checks the
        # running mini-carla was given.
        resolved = str(Path(xodr_path).expanduser().resolve())
        if not Path(resolved).is_file():
            raise FileNotFoundError(
                f"serve_map: xodr_path is not an existing file: {resolved} "
                f"(to serve as the map {name!r})"
            )
        short = name.split("/")[-1]
        self._maps[short] = resolved
        if self._launched_maps.get(short) == resolved:
            return
        simulator = self._in_process
        if simulator is not None:
            simulator.serve_map(short, resolved)
            self._launched_maps[short] = resolved
            return
        process = self._process
        if (
            self.backend == BACKEND_MINI_CARLA
            and process is not None
            and process.poll() is None
        ):
            self._link_into_running(short, resolved)

    def serve_from_maps_dir(self, name: str) -> None:
        """With ``backend="in_process"``, serve the map *name* (its short
        name) of :attr:`mini_carla_maps_dir`, as :meth:`serve_map` does,
        unless :meth:`serve_map` has named it or the directory has no
        ``<name>.xodr``; with any other backend, do nothing (#3598).

        A mini-carla is given the whole directory at launch and reads a map
        only when it is loaded.  The in-process simulator reads, builds and
        loads each map it is served, so it is given one of the directory
        only when the run is to load it (:class:`~.scenario_queue.ScenarioQueue`
        asks for its map), and the directory's other entries, broken ones
        included, are never read.

        Raises:
            FileNotFoundError: If the directory's ``<name>.xodr`` is not an
                existing file (a dangling link, a directory).
        """
        if self.backend != BACKEND_IN_PROCESS:
            return
        short = name.split("/")[-1]
        if short in self._maps:
            return
        entry = self._maps_dir_entries().get(short)
        if entry is not None:
            self.serve_map(short, str(entry))

    def _link_into_running(self, name: str, resolved: str) -> None:
        """Link *resolved* as ``<name>.xodr`` into the ``--maps-dir`` of the
        mini-carla this manager launched and is still running, which offers
        it from the next ``get_available_maps``/``load_world`` (#3555).

        Replaced atomically, so the running server never sees the map
        missing.  A directory that cannot be written leaves the map
        unrecorded as given, and :meth:`start` refuses it.
        """
        work = self._work_dir
        if work is None:
            return
        maps = Path(work) / "maps"
        link = maps / f"{name}.xodr"
        staged = maps / f".{name}.xodr.{os.getpid()}.tmp"
        try:
            if staged.is_symlink() or staged.exists():
                staged.unlink()
            staged.symlink_to(resolved)
            os.replace(str(staged), str(link))
        except OSError as exc:
            logger.warning(
                "Could not offer %s as the map %s to the running mini-carla at "
                "%s: %s",
                resolved,
                name,
                _host_port(self.host, self.port),
                exc,
            )
            return
        self._launched_maps[name] = resolved

    def _maps_dir_entries(self) -> Dict[str, Path]:
        """The ``<Name>.xodr`` entries of :attr:`mini_carla_maps_dir` (``~``
        expanded), by name, in name order; none without one."""
        extra = self.mini_carla_maps_dir
        if extra is None:
            return {}
        return {
            entry.stem: entry
            for entry in sorted(Path(extra).expanduser().glob("*.xodr"))
        }

    def _mini_carla_maps(self) -> str:
        """A directory holding the maps mini-carla is to offer, each
        ``<Name>.xodr`` a link to its file: those :meth:`serve_map` named,
        over those of :attr:`mini_carla_maps_dir`."""
        work = self._work_dir
        if work is None:
            work = tempfile.mkdtemp(prefix="mini-carla-")
            self._work_dir = work
        maps = Path(work) / "maps"
        if maps.exists():
            shutil.rmtree(str(maps))
        maps.mkdir(parents=True)
        offered = {
            name: str(entry.resolve())
            for name, entry in self._maps_dir_entries().items()
        }
        # Resolved by serve_map.
        offered.update(self._maps)
        for name, target in offered.items():
            (maps / f"{name}.xodr").symlink_to(target)
        self._launched_maps = dict(offered)
        return str(maps)

    def _check_launched_maps(self) -> None:
        """Raise when the mini-carla this manager launched, still running,
        does not offer a map :meth:`serve_map` has served since (#3555).

        :meth:`serve_map` links such a map into the running server's
        ``--maps-dir``; only one it could not link is missing there, and
        ``load_world`` would fail with a bare "not found".
        """
        if self.backend != BACKEND_MINI_CARLA:
            return
        stale = [
            name
            for name, path in self._maps.items()
            if self._launched_maps.get(name) != path
        ]
        if stale:
            raise RuntimeError(
                f"The mini-carla this manager launched at "
                f"{_host_port(self.host, self.port)} is already running without "
                f"the map(s) {', '.join(stale)}: they could not be linked into "
                "its maps directory (see the warning logged when they were "
                "served, as ScenarioQueue(server=...) serves its map). Make "
                "that directory writable, or serve the map before the manager "
                "starts, or stop the manager for start() to launch it again."
            )

    def _write_engine_settings(self) -> None:
        """Write :attr:`engine_settings` into CARLA's user ``Engine.ini`` for
        the CARLA about to be launched."""
        if not self.engine_settings:
            return
        written = write_engine_settings(self.engine_settings)
        logger.info(
            "CARLA starts with %s (%s)",
            " ".join(f"{k}={v}" for k, v in self.engine_settings.items()),
            written,
        )

    def _mini_carla_log(self) -> Optional[Path]:
        """Where a mini-carla this manager launched writes its output."""
        work = self._work_dir
        if work is None:
            return None
        return Path(work) / "mini-carla.log"

    def _launch_command(self, exe_path: Path) -> List[str]:
        """The command that runs the simulator (:attr:`backend`) from
        *exe_path*, listening on :attr:`port`."""
        if self.backend == BACKEND_MINI_CARLA:
            if self.extra_args:
                logger.info(
                    "mini-carla takes no CarlaUnreal.sh arguments; ignoring %s",
                    " ".join(self.extra_args),
                )
            listen = self.host if self.host else "127.0.0.1"
            if listen == "localhost":
                listen = "127.0.0.1"
            return [
                str(exe_path),
                "--host",
                listen,
                "--port",
                str(self.port),
                "--maps-dir",
                self._mini_carla_maps(),
            ]
        cmd = [str(exe_path)] + self.extra_args
        # The server listens where the client will look for it.  Spelled
        # exactly so, even when extra_args names the same port otherwise
        # (-CARLA-RPC-PORT=, a leading zero): the SLURM cleanup finds this
        # server's processes by it (slurm.ports, slurm.scripts).  The
        # watchdog that leads the server's group carries it too
        # (_dying_with_this_process), for every backend: mini-carla, which
        # refuses an argument it does not know, is found by that one alone.
        rpc_port_arg = f"{_RPC_PORT_ARG}{self.port}"
        if rpc_port_arg not in self.extra_args:
            cmd.append(rpc_port_arg)
        # Without a display UE crashes opening its window; it renders off-screen then.
        headless = not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if headless and "-RenderOffScreen" not in self.extra_args:
            cmd.append("-RenderOffScreen")
        return cmd

    def _launcher_path(self) -> Path:
        """The executable :meth:`start` runs for :attr:`backend`.

        Raises:
            RuntimeError: If there is none, or it does not exist, or (for
                mini-carla) the client or mini-carla's version cannot work.
        """
        if self.backend == BACKEND_MINI_CARLA:
            problem = backend_client_problem(self.backend)
            if problem is None:
                problem = mini_carla_version_problem()
            if problem is not None:
                raise RuntimeError(problem)
            mini = mini_carla_executable()
            if mini is None or not mini.exists():
                raise RuntimeError(
                    "server.backend=mini_carla, but the mini-carla executable is "
                    "not found: reinstall autoware-carla-scenario (which installs "
                    "it on Linux x86_64 and aarch64), or "
                    f"set {MINI_CARLA_BIN_ENV} to the simulator's executable."
                )
            return mini
        # Refused before anything is launched: a server told to listen
        # elsewhere would never answer where it is waited for.
        _check_rpc_port_args(self.extra_args, self.port)
        exe_path = self.executable()
        if exe_path is None:
            raise RuntimeError(
                f"No CARLA server to use at {_host_port(self.host, self.port)}: "
                f"'{self.ENV_VAR}' is not set and no CARLA is installed. Start the "
                "server (on an x86_64 host if this machine is not one, then point "
                "server.host at it), run `scenario-setup` to download one, or set "
                f"{self.ENV_VAR} to the path of CarlaUnreal.sh, or run on "
                "mini-carla (server.backend=mini_carla)."
            )
        if not exe_path.exists():
            raise RuntimeError(f"CARLA executable not found: {exe_path}")
        return exe_path

    @classmethod
    def executable(cls) -> Optional[Path]:
        """The launcher :meth:`start` runs: ``CARLA_EXECUTABLE``, else the installed one."""
        configured = os.environ.get(cls.ENV_VAR, "").strip()
        return Path(configured).expanduser() if configured else installed_executable()

    def stop(self) -> None:
        """Terminate the CARLA server process group.

        If the server was *reused* (not launched by this manager), this method
        is a no-op so the externally-managed process is left running.

        CarlaUnreal.sh launches the real UE5 binary as a child process.
        Sending SIGTERM only to the shell would leave the UE5 binary running
        as an orphan.  Instead, we send SIGTERM/SIGKILL to the *entire
        process group* created by ``start_new_session=True`` in :meth:`start`.

        After the direct child (CarlaUnreal.sh) exits, the UE5 binary and its
        worker processes may still be shutting down.  We therefore poll the
        process group with signal 0 and send SIGKILL if it has not fully
        disappeared within the grace period.

        A launched server that already exited on its own (a crash, a panic,
        the OOM killer) is reported in a warning with its exit code and the
        tail of its log, before the directory holding that log is removed.

        An in-process simulator (``backend="in_process"``) is closed.
        """
        self._stop(report_exit=True)

    def _stop(self, report_exit: bool) -> None:
        """:meth:`stop`; *report_exit*: warn if the launched server had
        already exited on its own."""
        simulator = self._in_process
        if simulator is not None:
            self._in_process = None
            self._launched_maps = {}
            atexit.unregister(self.stop)
            simulator.close()
            return
        if self._reused or self._process is None:
            self._remove_work_dir()
            return
        code = self._process.poll()
        if report_exit and code is not None:
            # Before _remove_work_dir(), which takes mini-carla's log with it.
            logger.warning(
                "The CARLA server launched at %s had already %s%s",
                _host_port(self.host, self.port),
                _exit_description(code),
                self._log_hint(),
            )
        # start_new_session makes the watchdog its group's leader, so the
        # group's id is its pid.  os.getpgid() cannot stand in for this: once
        # poll() (is_alive(), _wait_until_ready()) has reaped the watchdog it
        # raises, though CarlaUnreal.sh's children (UE5) may still run in the
        # group (#1766).  Linux does not reuse a pid while a group still has
        # it as its id, so signalling it reaches only what start() launched.
        pgid = self._process.pid
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass  # The whole group already exited.
        try:
            self._process.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._process.wait()

        # Wait for all processes in the group (UE5 binary, worker threads,
        # etc.) to finish.  CarlaUnreal.sh may exit before the UE5 binary
        # completes its cleanup, so we poll the group explicitly.
        if not self._wait_for_pgid_exit(pgid, timeout=5.0):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        self._process = None
        atexit.unregister(self.stop)
        self._remove_work_dir()

    def _remove_work_dir(self) -> None:
        """Remove the maps and the log a mini-carla launch wrote, if any."""
        work = self._work_dir
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
            self._work_dir = None

    @property
    def reused(self) -> bool:
        """Whether :meth:`start` reused a server already running, rather than
        launching one: a reused server is not this manager's to stop."""
        return self._reused

    def is_alive(self) -> bool:
        """Return True if the server is reachable (regardless of who started it).

        An in-process simulator is alive from :meth:`start` to :meth:`stop`.
        """
        if self.backend == BACKEND_IN_PROCESS:
            return self._in_process is not None
        if not self._reused and (
            self._process is None or self._process.poll() is not None
        ):
            return False
        return self._ping()

    # ------------------------------------------------------------------
    # Context manager support
    # ------------------------------------------------------------------

    def __enter__(self) -> "CarlaServerManager":
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _wait_for_pgid_exit(self, pgid: int, timeout: float) -> bool:
        """Poll until the process group is fully gone or *timeout* expires.

        Uses signal 0 (existence check, no real signal delivered) on the
        group.  Returns ``True`` if the group has disappeared, ``False`` if
        it still exists when the timeout elapses.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)  # raises ProcessLookupError if gone
                time.sleep(0.1)
            except (ProcessLookupError, PermissionError):
                return True
        return False

    def _check_running(self) -> None:
        """Raise if the process :meth:`start` launched has exited."""
        process = self._process
        if process is not None and process.poll() is not None:
            raise RuntimeError(
                f"CARLA server exited with code {process.returncode} "
                f"before it became reachable at {_host_port(self.host, self.port)}"
                f"{self._log_hint()}"
            )

    def _reuse(self) -> None:
        """Record that the server already running is reused."""
        self._check_client_matches()
        self._check_snapshot_layout()
        self._check_served_maps()
        self._reused = True
        if self.extra_args:
            logger.warning(
                "Reusing the CARLA server at %s: it was not started with %s; "
                "start it with them for them to apply",
                _host_port(self.host, self.port),
                " ".join(self.extra_args),
            )
        if self.engine_settings:
            logger.warning(
                "Reusing the CARLA server at %s: it started with its own %s; "
                "they apply to a server the run starts",
                _host_port(self.host, self.port),
                ", ".join(self.engine_settings),
            )

    def _checks_mini_carla(self) -> bool:
        """Whether the server reached is to be checked as a mini-carla: the
        backend says it is, or, on another backend, its version did when
        :meth:`_check_client_matches` read it (#4344)."""
        return self.backend == BACKEND_MINI_CARLA or self._reached_mini_carla

    def _maps_dir_names(self) -> List[str]:
        """The short names of the maps :attr:`mini_carla_maps_dir` offers
        (as :meth:`_mini_carla_maps` links them), less those :meth:`serve_map`
        named."""
        return [name for name in self._maps_dir_entries() if name not in self._maps]

    def _check_served_maps(self) -> None:
        """Raise when a reused mini-carla does not offer a map
        :meth:`serve_map` named (#3497).

        The ``.xodr`` maps are served through ``--maps-dir``, which only a
        mini-carla this manager launches is given: a reused one offers its
        own, and ``load_world`` would fail later with a bare "not found".
        The maps of :attr:`mini_carla_maps_dir` are offered, not needed (the
        run may load another one), so one the reused server lacks is only
        warned about. A server that does not answer the question is reused
        with a warning.

        Checked too on another backend when the server reached reports
        itself as mini-carla (:meth:`_checks_mini_carla`).
        """
        if not self._checks_mini_carla():
            return
        needed = list(self._maps)
        offered = self._maps_dir_names()
        if not needed and not offered:
            return
        where = _host_port(self.host, self.port)
        try:
            # self.host is unbracketed already, as the other clients take it.
            client = carla.Client(self.host, self.port)
            client.set_timeout(10.0)
            available = {
                str(name).split("/")[-1] for name in client.get_available_maps()
            }
        except Exception as exc:  # typesafe_carla raises RuntimeError and others
            logger.warning(
                "Reusing the mini-carla at %s: could not ask it for its maps "
                "(%s); the served map(s) %s are offered only by a mini-carla "
                "the run starts",
                where,
                exc,
                ", ".join(needed + offered),
            )
            return
        missing = [name for name in needed if name not in available]
        if missing:
            raise RuntimeError(
                f"The mini-carla already running at {where} does not offer the "
                f"map(s) {', '.join(missing)}: a map given as an .xodr is served "
                "only by a mini-carla the run starts (--maps-dir), not by one it "
                "reuses. Stop the running simulator, or choose another "
                "server.port for the run to start its own."
            )
        lacking = [name for name in offered if name not in available]
        if lacking:
            logger.warning(
                "Reusing the mini-carla at %s: it does not offer %s of "
                "server.mini_carla_maps_dir, which only a mini-carla the run "
                "starts is given",
                where,
                ", ".join(lacking),
            )

    def _check_snapshot_layout(self) -> None:
        """Raise when a reused mini-carla's world snapshot layout does not
        match the client's (#3499).

        mini-carla's snapshot layout follows its ``--carla-ref`` (default
        ``$TYPESAFE_CARLA_CARLA_REF``, else ue58-dev), which its version string
        does not tell. The ue58-dev client reads a 1.0 snapshot without an
        error but without its actors: none at all, and every actor at the
        origin. Every world has a spectator, which the RPC names
        (``get_spectator``) and a snapshot the client reads correctly
        holds; one that does not is refused.

        Another client's ``load_world`` between the reads replaces the
        spectator, so a miss counts only when the world (its episode id, as
        the client and the snapshot know it) and the spectator (as the
        server names it) stayed the same through them; otherwise the check
        is tried again,
        :attr:`SNAPSHOT_ATTEMPTS` times in all. A server whose world keeps
        changing, that sends no snapshot within :attr:`SNAPSHOT_WAIT_S`, or
        that does not answer cannot tell, and is reused with a warning.

        Checked too on another backend when the server reached reports
        itself as mini-carla (:meth:`_checks_mini_carla`, #4344), with the
        client selected, which may be any ref mini-carla's ``--carla-ref``
        can match (the 1.0 client reads a ``--carla-ref 1.0`` mini-carla).
        There a server that sends no snapshot the client can read within
        :attr:`SNAPSHOT_WAIT_S`, or whose world the client cannot read (the
        1.0 client times out on a ue58-dev snapshot), is refused too: it
        has just answered the version check, so a world it does not give is
        the layout's fault. One whose world keeps changing is reused with a
        warning, as on ``backend="mini_carla"``.
        """
        if not self._checks_mini_carla():
            return
        # On backend=mini_carla the client is ue58-dev (_check_client_matches
        # refused any other); on another backend, whatever is selected.
        reached = self.backend != BACKEND_MINI_CARLA
        ref = self._selected_client_ref() if reached else MINI_CARLA_CLIENT_REF
        where = _host_port(self.host, self.port)
        try:
            # self.host is unbracketed already, as the other clients take it.
            client = carla.Client(self.host, self.port)
            client.set_timeout(10.0)
            for _ in range(self.SNAPSHOT_ATTEMPTS):
                world = client.get_world()
                episode = world.id
                spectator = world.get_spectator()
                # A synchronous mini-carla sends its first snapshot shortly
                # after a client subscribes, not with get_world.
                deadline = time.monotonic() + self.SNAPSHOT_WAIT_S
                snapshot = world.get_snapshot()
                while not snapshot.frame and time.monotonic() < deadline:
                    time.sleep(0.1)
                    snapshot = world.get_snapshot()
                if snapshot.has_actor(spectator.id):
                    return
                if not snapshot.frame:
                    if reached:
                        raise _SnapshotLayoutMismatch(
                            self._reached_layout_problem(
                                ref,
                                f"it has sent no world snapshot the client "
                                f"could read within {self.SNAPSHOT_WAIT_S:g}s",
                            )
                        )
                    logger.warning(
                        "Reusing the mini-carla at %s: it has sent no world "
                        "snapshot within %gs, so it is not checked that its "
                        "snapshot layout matches the %s client (start it with "
                        "--carla-ref %s); one that does not shows the run no "
                        "actors",
                        where,
                        self.SNAPSHOT_WAIT_S,
                        ref,
                        ref,
                    )
                    return
                # The episode the snapshot header names reads right in
                # either layout. The world's id is the client's cached
                # episode, which can lag the server's: the spectator, which
                # the server names, must not have changed either.
                if (
                    snapshot.id == episode
                    and client.get_world().id == episode
                    and world.get_spectator().id == spectator.id
                ):
                    break
            else:
                logger.warning(
                    "Reusing the mini-carla at %s: its world kept changing "
                    "(another client loading maps), so it is not checked that "
                    "its snapshot layout matches the %s client (start it with "
                    "--carla-ref %s)",
                    where,
                    ref,
                    ref,
                )
                return
        except _SnapshotLayoutMismatch:
            raise
        except Exception as exc:  # typesafe_carla raises RuntimeError and others
            if reached:
                raise _SnapshotLayoutMismatch(
                    self._reached_layout_problem(
                        ref, f"the client could not read its world: {exc}"
                    )
                ) from exc
            logger.warning(
                "Reusing the mini-carla at %s: could not check that its "
                "snapshot layout matches the %s client (start it with "
                "--carla-ref %s) (%s)",
                where,
                ref,
                ref,
                exc,
            )
            return
        if reached:
            raise _SnapshotLayoutMismatch(
                self._reached_layout_problem(
                    ref,
                    "the client would see no actors in it (or all of them at "
                    "the origin)",
                )
            )
        raise RuntimeError(
            f"The world snapshot layout of the mini-carla already running at "
            f"{where} does not match the {MINI_CARLA_CLIENT_REF} client, which "
            "would see no actors in it (or all of them at the origin). The "
            "layout follows mini-carla's --carla-ref: start it with "
            f"`mini-carla --carla-ref {MINI_CARLA_CLIENT_REF}` (or "
            f"TYPESAFE_CARLA_CARLA_REF={MINI_CARLA_CLIENT_REF}), or stop it and "
            "let the run start its own."
        )

    @staticmethod
    def _selected_client_ref() -> str:
        """The client selected (:data:`~.carla_release.CARLA_REF_ENV`, unset
        meaning typesafe_carla's ``ue5-dev``)."""
        return os.environ.get(CARLA_REF_ENV, "").strip() or "ue5-dev"

    def _reached_layout_problem(self, ref: str, detail: str) -> str:
        """Why the mini-carla reached on another backend than ``mini_carla``
        cannot be used with the client *ref* (#4344): *detail* says what the
        snapshot check saw."""
        return (
            f"The server at {_host_port(self.host, self.port)} is mini-carla, "
            f"but server.backend={self.backend} and its world snapshot layout "
            f"does not match the client selected ({CARLA_REF_ENV}={ref}): "
            f"{detail}. mini-carla lays out its snapshot as its --carla-ref "
            "says. Run with server=mini_carla (which selects the "
            f"{MINI_CARLA_CLIENT_REF} client), or start mini-carla with "
            f"--carla-ref {ref} to match the client, or stop that server or "
            "choose another server.port."
        )

    def _check_client_matches(self) -> None:
        """Raise when the server speaks another CARLA branch's RPC than the client.

        A client of the wrong branch (``TYPESAFE_CARLA_CARLA_REF``) fails on
        the run's first world settings with a msgpack error naming neither;
        this says which client to select (carla_release). A server that
        does not answer the question is left to fail where it is used: the
        check is about the branch, not about reaching the server.

        With ``backend="mini_carla"`` the client must be the one mini-carla
        speaks to (:func:`~.carla_release.backend_client_problem`).  On
        another backend, a server that reports itself as mini-carla
        (:data:`~.carla_release.MINI_CARLA_VERSION_TAG`, in its default
        version string) is noted, and a reused one is checked as a mini-carla
        (:meth:`_checks_mini_carla`): its version is of the 1.0 client's
        family whatever its ``--carla-ref``, so whether the client selected
        reads its world is told by its snapshot (#4344).
        """
        backend_problem = backend_client_problem(self.backend)
        if backend_problem is not None:
            raise RuntimeError(backend_problem)
        self._reached_mini_carla = False
        # Whether it is mini-carla, which steers by its vehicles' own wheels
        # (carla_release.server_is_mini_carla): a check that cannot read the
        # version forgets an earlier server's, unless this one is mini-carla.
        note_server_version(None)
        try:
            client = carla.Client(self.host, self.port)
            client.set_timeout(10.0)
            versions = (client.get_client_version(), client.get_server_version())
        except Exception as exc:  # typesafe_carla raises RuntimeError and others
            logger.debug("CARLA version check skipped: %s", exc)
            if self.backend == BACKEND_MINI_CARLA:
                note_server_version(MINI_CARLA_VERSION_TAG)
            return
        server_version = str(versions[1])
        note_server_version(server_version)
        # Its snapshot layout, which follows its --carla-ref, is checked with
        # the client selected when it is reused (_check_snapshot_layout).
        self._reached_mini_carla = (
            self.backend != BACKEND_MINI_CARLA
            and MINI_CARLA_VERSION_TAG in server_version
        )
        problem = client_server_mismatch(*versions)
        if problem is not None:
            raise RuntimeError(problem)

    def _log_hint(self) -> str:
        """Where the launched CARLA's own log is, as an error points to it
        (its output is not kept: the launcher's goes to ``/dev/null``)."""
        mini_log = self._mini_carla_log()
        if mini_log is not None and self.backend == BACKEND_MINI_CARLA:
            # Quoted, not pointed to: stop() removes the file with the maps.
            mini_log_path: Path = mini_log
            try:
                text = mini_log_path.read_text(encoding="utf-8", errors="replace")
                tail = text.strip().splitlines()[-20:]
            except OSError:
                return ""
            return "; mini-carla said:\n" + "\n".join(tail) if tail else ""
        launcher = self._launcher
        if launcher is None:
            return ""
        log = launcher.parent / "CarlaUnreal" / "Saved" / "Logs"
        return f"; its log, if it wrote one, is under {log}"

    def _tcp_connects(self) -> bool:
        """Whether a plain TCP connection to *host*:*port* succeeds: some
        process listens there, CARLA or not."""
        try:
            socket.create_connection((self.host, self.port), timeout=2.0).close()
        except OSError:
            return False
        return True

    def _ping_for(self, seconds: float) -> bool:
        """Ping until the server answers (``True``) or *seconds* have passed,
        or the port stops accepting connections (``False``)."""
        deadline = time.monotonic() + seconds
        while True:
            if self._ping():
                return True
            if time.monotonic() >= deadline or not self._tcp_connects():
                return False
            time.sleep(1.0)

    def _ping(self) -> bool:
        """Try to connect to the CARLA RPC port; return True on success."""
        # A closed port is answered here, not by the CARLA client: on arm64
        # its call on a refused connection can abort the process rather than
        # raise (maps.opendrive._from_server checks the same way).
        if not self._tcp_connects():
            return False
        try:
            client = carla.Client(self.host, self.port)
            client.set_timeout(2.0)
            client.get_server_version()
            return True
        except Exception:
            return False

    def _wait_until_ready(self) -> None:
        """Poll until the server accepts connections or the timeout expires.

        The launched process is checked before each ping, and again after
        the one that answers: a server that answers once it has exited is
        another process's, not the one :meth:`start` launched (#2233).
        """
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            self._check_running()
            if self._ping():
                self._check_running()
                return
            time.sleep(1.0)
        raise RuntimeError(
            f"CARLA server did not become reachable within {self.timeout}s "
            f"at {_host_port(self.host, self.port)}"
        )
