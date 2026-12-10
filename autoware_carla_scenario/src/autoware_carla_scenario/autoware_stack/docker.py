"""Run a local Autoware workspace in its dev container, one container per scenario.

The workspace is the one a developer already works in: a clone of
``autowarefoundation/autoware`` built in its dev container.  The launcher reads
which image that dev container runs and where it mounts the workspace
(:mod:`.devcontainer`), builds the workspace there when asked to, and starts
each scenario's stack in a container of its own, removed with everything in it
when the scenario ends::

    launcher = DockerAutowareLauncher(
        DockerAutowareConfig(
            workspace=Path("~/autoware"),
            launch=(
                "autoware_launch", "e2e_simulator.launch.xml",
                "map_path:=/home/aw/autoware_map/Town01",
                "simulator_type:=carla",
                "scenario_mode:=true",
            ),
        )
    )

Each stack's container also runs the ``scenario_bridge`` node (:mod:`.bridge_node`),
the framework's own, from this package mounted into it; it needs ``grpcio`` and
``protobuf`` (3.20 or later, which Ubuntu 22.04's is not) in the image.  And
the dev container's image is what its sources were set up against when it was
built: a workspace whose packages have since gained dependencies (``rosdep``
keys in their ``package.xml``) is run in a dev container those were installed
into by hand, and a fresh container from the image does not have them.  So both are installed into an image of its own, made
once from the dev container's and kept for as long as the ``package.xml`` files
and the image do not change.

A workspace whose ``autoware_carla_interface`` has no ``scenario_mode`` -- one
built from a branch without scenario support -- cannot run a scenario at all,
and is refused by :meth:`DockerAutowareLauncher.prepare` before any scenario
starts, unless the configured launch file declares ``scenario_mode`` itself.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import random
import re
import shlex
import socket
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import IO, Any, Literal, Mapping, Optional, Sequence

from ..constants import MAX_ROS_DOMAIN_ID
from ..utils.cache_dir import user_cache_dir

# The ``<host>:<pid>`` value of OWNER_LABEL, and whether the process it names
# runs, are utils.owner_label's, which the preparer's backend
# containers carry too (#2182).
from ..utils.owner_label import owner_alive as _owner_alive
from ..utils.owner_label import owner_value as _owner_value
from .bridge_node import (
    BRIDGE_APT_PACKAGES,
    BRIDGE_PROTOBUF_REQUIREMENT,
    bridge_command,
    bridge_package_dir,
)
from .devcontainer import DEFAULT_WORKSPACE_MOUNT, DevContainer, read_devcontainer
from .launcher import (
    DEFAULT_BRIDGE_PARAMETERS,
    AutowareEpisode,
    AutowareStackError,
    ProcessGroup,
    _TopicRatesRun,
    _check_argument_list,
    _safe_name,
    _check_stop_timeout_s,
    episode_log_path,
    fill_placeholders,
    _finish_topic_rates,
    _start_topic_rates,
)
from .topic_rates import TopicRates, probe_environment

#: Where a stack's topic rates directory (:mod:`.topic_rates`) is mounted in
#: its container, and its ``expected`` spec.
TOPIC_RATES_MOUNT = "/tmp/acs-topic-rates"
TOPIC_RATES_EXPECTED_MOUNT = "/tmp/acs-topic-rates-expected.yaml"

logger = logging.getLogger(__name__)

__all__ = [
    "BuildPolicy",
    "DEPENDENCY_IMAGE_REPOSITORY",
    "DockerAutowareConfig",
    "DockerAutowareLauncher",
    "OWNER_LABEL",
    "STACK_LABEL",
]

#: Every container this launcher starts carries this label, which is how one
#: left behind by a run that was killed is found and removed by the next.
STACK_LABEL: str = "autoware_carla_scenario.stack"

#: And this one, ``<host>:<pid>`` of the process that started it: a leftover
#: is one whose process is gone, not a live stack of another run of the same
#: user on the host (a SLURM task beside this one, #1862).  A host and pid
#: name one process only while the launchers on a host share its pid
#: namespace, which is assumed: a launcher run in a container of its own
#: (a pid namespace of its own) that keeps the host's name would look the
#: others' pids up in the wrong namespace and could take a live owner for
#: a dead one.  One with a host name of its own is another host's to the
#: rest, whose running stacks are left alone (remove_leftover_containers()).
OWNER_LABEL: str = "autoware_carla_scenario.owner"

#: The states of a container that runs nothing, which one whose owner cannot
#: be told alive or dead is removed in (not ``running``, ``paused`` or
#: ``restarting``: those may be another run's live stack).
_STOPPED_STATES: tuple[str, ...] = ("exited", "created", "dead")

#: When the workspace is built: ``auto`` when it has never been built
#: (``install/setup.bash`` is missing), ``always`` before every batch, ``never``
#: (the workspace is built by hand, from the dev container).
BuildPolicy = Literal["auto", "always", "never"]

#: Images holding a workspace's dependencies are tagged
#: ``<this>:<digest of the base image and the workspace's package.xml files>``.
DEPENDENCY_IMAGE_REPOSITORY: str = "autoware-carla-scenario-deps"

#: How the dependency image is made, folded into its digest.  2: its install
#: container no longer gets ``autoware.launcher.env``, the dev container's
#: environment or ``--user``, which ``docker commit`` stored in the image
#: (#2501); an image made before is made again, under another tag.
_DEPENDENCY_IMAGE_VERSION = 2

#: The package whose launch file takes ``scenario_mode``.
_INTERFACE_PACKAGE = "autoware_carla_interface"

#: The launch argument a launch file with scenario support declares.
_SCENARIO_MODE = "scenario_mode"

#: ``scenario_mode`` quoted either way.
_QUOTED_SCENARIO_MODE = "(?:\"scenario_mode\"|'scenario_mode')"

#: An XML launch's ``<arg ...>`` element; the group is its attributes, a ``>``
#: inside a quoted value (``default="$(eval '1 > 0')"``) not ending it.
_XML_ARG = re.compile(r"""<arg\s((?:[^>"']|"[^"]*"|'[^']*')*)>""")

#: An ``<arg>`` that names ``scenario_mode``, quoted either way, spaces
#: allowed around ``=``.
_XML_NAME = re.compile(r"(?:^|\s)name\s*=\s*" + _QUOTED_SCENARIO_MODE)

#: An ``<arg>`` with a ``value``: one an ``<include>`` passes, not declared.
_XML_VALUE = re.compile(r"(?:^|\s)value\s*=")

#: A Python launch's ``DeclareLaunchArgument('scenario_mode', ...)``, the name
#: positional or ``name=``.
_PYTHON_DECLARATION = re.compile(
    r"DeclareLaunchArgument\(\s*"
    + _QUOTED_SCENARIO_MODE
    + r"|DeclareLaunchArgument\([^()]*\bname\s*=\s*"
    + _QUOTED_SCENARIO_MODE
)

#: A YAML launch's flow-style ``arg: {name: scenario_mode, ...}``.
_YAML_FLOW_ARG = re.compile(
    r"\barg\s*:\s*\{[^}]*\bname\s*:\s*[\"']?scenario_mode[\"']?\s*[,}]"
)

#: A block-style YAML ``arg:`` key, alone on its line (``- arg:`` or
#: ``arg:``); the group is the text before it.
_YAML_ARG_KEY = re.compile(r"^(\s*(?:-\s+)?)arg\s*:\s*(?:#.*)?$")

#: A block-style YAML ``name: scenario_mode`` line.
_YAML_NAME = re.compile(r"^\s*name\s*:\s*[\"']?scenario_mode[\"']?\s*(?:#.*)?$")

#: A block-style YAML ``value:`` key.
_YAML_VALUE = re.compile(r"^\s*value\s*:")

#: Where the ``scenario_bridge`` node's package is mounted in a stack's
#: container: the directory put on ``PYTHONPATH``.
_BRIDGE_PYTHON_ROOT = "/opt/autoware_carla_scenario/python"

#: How long a captured docker call (``ps``, ``image inspect``, ``rm``) may
#: take before it is given up on: a daemon that stops answering fails the
#: call rather than hang the batch between scenarios (#1790).
_DOCKER_TIMEOUT_S = 60.0

#: How long ``docker commit`` of the dependency image may take: it writes the
#: container's whole layer (apt packages and, with ``rosdep``, the workspace's
#: dependencies, gigabytes of them), once per digest.  The workspace's build
#: and the dependencies' install stream their output and are not bounded.
_DOCKER_COMMIT_TIMEOUT_S = 1800.0

#: The lock file, in the workspace, that the workspace's build is run under:
#: one run on the host (or on any host the workspace is shared with, where
#: the file system locks across hosts) at a time, so SLURM tasks sharing a
#: workspace do not ``colcon build`` it together (#1862).  In the workspace,
#: not in a per-user cache directory: the runs to keep apart are those on one
#: workspace, on whichever node.  Taken only when there is something to build.
_BUILD_LOCK_NAME = ".autoware_carla_scenario-build.lock"

#: Where the locks the dependency images are made under go, below the user's
#: cache directory: one per host and tag, since each host's daemon holds its
#: own images, and the host is in the name, so a cache directory on a home
#: shared by the nodes of a cluster does not make them wait for each other
#: (#2501).
_IMAGE_LOCK_DIR = "autoware_carla_scenario/locks"

#: How long a run waits for another's build of the workspace before failing.
_BUILD_LOCK_TIMEOUT_S = 4 * 3600.0

#: How often the build lock is tried while another run holds it.
_BUILD_LOCK_POLL_S = 2.0


def _open_lock_file(path: Path) -> int:
    """Open (or make) the build lock *path* for :func:`fcntl.flock`; its descriptor.

    Read-write: on NFS, Linux emulates flock with fcntl locks, and an
    exclusive one needs the file open for writing, so a read-only descriptor
    fails ``LOCK_EX`` with EBADF -- on the shared homes the lock exists for
    (#1862, #2187).  Read-only only where it cannot be written (EACCES,
    EROFS): an existing file on a read-only mount, which a local file system
    locks read-only too.

    Raises:
        OSError: It can be opened neither way.
    """
    try:
        return os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EROFS):
            raise
    return os.open(path, os.O_RDONLY)


def _warn_unlocked(subject: str, problem: str) -> None:
    """Log that *subject* is built without its lock, because of *problem*."""
    logger.warning(
        "Building %s without a lock (%s): another run may build it at the same time",
        subject,
        problem,
    )


def _take_lock(path: Path, subject: str) -> int:
    """Wait for, and take, the lock *path* on building *subject*; its
    descriptor, or -1 when it cannot be locked (which is logged).

    Raises:
        AutowareStackError: Another run held it for longer than
            :data:`_BUILD_LOCK_TIMEOUT_S`.
    """
    import fcntl  # noqa: PLC0415
    import time  # noqa: PLC0415

    try:
        fd = _open_lock_file(path)
    except OSError as exc:
        _warn_unlocked(subject, str(exc))
        return -1
    # Read here, not as a default: a default is bound once.
    timeout = _BUILD_LOCK_TIMEOUT_S
    deadline = time.monotonic() + timeout
    waiting = False
    # Closed on anything raised while it waits (the timeout, a
    # KeyboardInterrupt, SIGTERM's exception): the caller's try/finally
    # only starts once this returns.  Closed in one place only, so an
    # interrupt cannot close it twice (the second time, perhaps, a
    # descriptor another thread has opened since).
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return fd
            except BlockingIOError:
                pass
            except OSError as exc:
                _warn_unlocked(subject, str(exc))
                break
            if time.monotonic() >= deadline:
                raise AutowareStackError(
                    f"Another run has been building {subject} for "
                    f"more than {timeout:.0f} s (it holds {path}); not "
                    "building it beside it"
                )
            if not waiting:
                logger.info(
                    "Waiting for another run to finish building %s (%s)",
                    subject,
                    path,
                )
                waiting = True
            time.sleep(_BUILD_LOCK_POLL_S)
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return -1


def _end_process(process: subprocess.Popen[str]) -> None:
    """Kill *process*, reap it and close its output pipe, ignoring what fails."""
    try:
        process.kill()
    except OSError:  # already gone
        pass
    try:
        process.wait()
    except OSError:
        pass
    if process.stdout is not None:
        try:
            process.stdout.close()
        except OSError:
            pass


def _shapes_the_cli(key: str) -> bool:
    """Whether variable *key* changes what the Docker CLI process does.

    ``autoware.launcher.env`` is passed by name (#1961), its value in the CLI's
    environment; one of these would reach the CLI (or the wrapper that starts
    it) as well as the container, so it stays on the command line.
    """
    upper = key.upper()
    return (
        key in ("PATH", "HOME", "TMPDIR", "SHELL")
        or key.startswith("DOCKER_")
        or key.startswith("LD_")
        or key.startswith("PYTHON")
        or upper.endswith("_PROXY")
        or upper.startswith("SSL_")
    )


#: Imports what the node's generated protobuf code needs of the runtime
#: (``google.protobuf.internal.builder``, protobuf 3.20 or later).
_PROTOBUF_CHECK: str = "from google.protobuf.internal import builder"


def _protobuf_upgrade_script() -> str:
    """The dependency image's step that brings its protobuf up to what the
    ``scenario_bridge`` node's generated code needs
    (:data:`~.bridge_node.BRIDGE_PROTOBUF_REQUIREMENT`), when the
    ``python3-protobuf`` just installed is older (Ubuntu 22.04's 3.12):
    ``&& ...``, to append to the install script, after rosdep's.

    ``python3`` is the one the node runs on.  In an image with Autoware's
    Python venv (``VIRTUAL_ENV``, on ``PATH``) pip installs into it, as
    rosdep's pip keys do; otherwise into the system's ``/usr/local``, with
    sudo (and ``python3-pip``), where it comes before Ubuntu's package.
    """
    requirement = shlex.quote(BRIDGE_PROTOBUF_REQUIREMENT)
    return (
        " && if ! python3 -c "
        + shlex.quote(_PROTOBUF_CHECK)
        + " 2>/dev/null; then "
        + 'if [ -n "${VIRTUAL_ENV:-}" ]; then python3 -m pip install '
        + requirement
        + "; else sudo apt-get install -y --no-install-recommends python3-pip"
        + " && sudo python3 -m pip install "
        + requirement
        + "; fi; fi"
    )


def host_typesafe_carla() -> Optional[str]:
    """The typesafe-carla version this framework runs, as its lock pins it;
    ``None`` where it is not installed (a platform it does not ship for)."""
    from importlib.metadata import PackageNotFoundError, version  # noqa: PLC0415

    try:
        return version("typesafe-carla")
    except PackageNotFoundError:
        return None


def _typesafe_carla_pin_script(pinned: str) -> str:
    """The dependency image's step that puts the image's typesafe-carla at
    *pinned*, the framework's own: ``&& ...``, to append after rosdep's.

    A workspace node that talks to CARLA (``autoware_carla_interface_v2``)
    depends on typesafe-carla through an unversioned rosdep pip key, so rosdep
    installs whichever release is newest when the image is made, and the image
    keeps it.  The server is chosen for the framework's client
    (``scenario-setup --auto``), so the two clients and the server agree only
    when the image's client is the framework's.  An image whose rosdep keys
    installed no typesafe-carla is left without one.  pip runs as
    :func:`_protobuf_upgrade_script`'s does.
    """
    requirement = shlex.quote(f"typesafe-carla=={pinned}")
    return (
        " && if python3 -m pip show -q typesafe-carla >/dev/null 2>&1; then "
        + 'if [ -n "${VIRTUAL_ENV:-}" ]; then python3 -m pip install '
        + requirement
        + "; else sudo python3 -m pip install "
        + requirement
        + "; fi; fi"
    )


def _image_missing(stderr: str) -> bool:
    """Whether a failed ``docker image inspect`` said the image is not there
    (Docker's ``Error: No such image: ...`` or ``No such object``, Podman's
    ``Error: <image>: image not known``), rather than failing otherwise (a
    daemon that cannot be reached, a permission denied)."""
    text = stderr.lower()
    return (
        "no such image" in text or "no such object" in text or "image not known" in text
    )


def _label_value() -> str:
    """The value of :data:`STACK_LABEL` on this user's containers."""
    return f"uid-{os.getuid()}"


def _package_manifests(source: Path) -> list[str]:
    """Every ``package.xml`` under *source*, as paths relative to it, sorted.

    Directory symlinks are followed, as rosdep (catkin_pkg) follows them, so a
    repository linked into ``src/`` counts too; a directory reached again (a
    symlink loop, or a second link to it) is walked once, under the name it is
    first reached by in sorted order.
    """
    seen: set[str] = set()
    found: list[str] = []
    for directory, dirnames, filenames in os.walk(source, followlinks=True):
        real = os.path.realpath(directory)
        if real in seen:
            dirnames.clear()
            continue
        seen.add(real)
        dirnames.sort()  # a walk in the same order everywhere: the same names
        if "package.xml" in filenames:
            found.append(str((Path(directory) / "package.xml").relative_to(source)))
    return sorted(found)


def _probe_prefix(settings: TopicRates, expected: Optional[str]) -> str:
    """``env VAR=value ... `` that preloads the probe into the command after it.

    The probe's library goes in front of the ``LD_PRELOAD`` the container has
    (expanded by the container's shell); its logs go to the mounted directory
    (:data:`TOPIC_RATES_MOUNT`), *expected* is the spec's path in the
    container or ``None``.
    """
    words = [
        "env",
        f"LD_PRELOAD={shlex.quote(settings.library)}" '"${LD_PRELOAD:+:$LD_PRELOAD}"',
    ]
    for key, value in probe_environment(settings, TOPIC_RATES_MOUNT, expected).items():
        words.append(shlex.quote(f"{key}={value}"))
    return " ".join(words) + " "


def _without_xml_comments(text: str) -> str:
    """*text* without its ``<!-- -->`` comments: a commented-out ``<arg>``
    declares nothing."""
    out: list[str] = []
    pos = 0
    while True:
        start = text.find("<!--", pos)
        if start == -1:
            break
        out.append(text[pos:start])
        end = text.find("-->", start + 4)
        if end == -1:
            pos = len(text)
            break
        pos = end + 3
    out.append(text[pos:])
    return "".join(out)


def _xml_declares_scenario_mode(text: str) -> bool:
    """An ``<arg>`` named ``scenario_mode`` without a ``value``: an
    ``<include>``'s ``<arg name="scenario_mode" value="..."/>`` passes it on,
    and ``$(var scenario_mode)`` only reads it."""
    for match in _XML_ARG.finditer(_without_xml_comments(text)):
        attributes = match.group(1) or ""
        if _XML_NAME.search(attributes) and not _XML_VALUE.search(attributes):
            return True
    return False


def _yaml_declares_scenario_mode(text: str) -> bool:
    """An ``arg:`` mapping whose ``name`` is ``scenario_mode`` and that has no
    ``value`` (an ``include``'s ``arg:`` is a list of ``- name: ... value:``)."""
    if _YAML_FLOW_ARG.search(text):
        return True
    lines = text.splitlines()
    for i, line in enumerate(lines):
        key = _YAML_ARG_KEY.match(line)
        if key is None:
            continue
        # The mapping under the key: the lines indented past its column.
        column = len(key.group(1) or "")
        named = False
        valued = False
        for child in lines[i + 1 :]:
            if not child.strip() or child.lstrip().startswith("#"):
                continue
            if len(child) - len(child.lstrip()) <= column:
                break
            if _YAML_NAME.match(child):
                named = True
            elif _YAML_VALUE.match(child):
                valued = True
        if named and not valued:
            return True
    return False


def _declares_scenario_mode(text: str, file_name: str) -> bool:
    """Whether the launch file *file_name*, *text*, declares ``scenario_mode``
    -- in XML (``<arg name='scenario_mode' .../>``, quoted either way), Python
    (``DeclareLaunchArgument("scenario_mode", ...)``, or ``name=``) or YAML
    (``- arg: {name: scenario_mode}``), told apart by its suffix, any of the
    three for another.  A use (``$(var scenario_mode)``,
    ``LaunchConfiguration('scenario_mode')``) is no declaration (#2736).
    """
    if _SCENARIO_MODE not in text:
        return False
    if file_name.endswith(".py"):
        return _PYTHON_DECLARATION.search(text) is not None
    if file_name.endswith(".yaml") or file_name.endswith(".yml"):
        return _yaml_declares_scenario_mode(text)
    if file_name.endswith(".xml"):
        return _xml_declares_scenario_mode(text)
    return (
        _xml_declares_scenario_mode(text)
        or _PYTHON_DECLARATION.search(text) is not None
        or _yaml_declares_scenario_mode(text)
    )


#: The options of a ``--volume`` target a bind ``--mount`` can say.
_MOUNT_OPTIONS = {"ro": "readonly", "readonly": "readonly", "rw": None}


def _mount_field(text: str) -> str:
    """*text* as one field of ``--mount``'s comma-separated value, quoted as
    CSV (which Docker reads it as) when it holds a comma or a quote."""
    if any(c in text for c in ',"\n\r'):
        return '"' + text.replace('"', '""') + '"'
    return text


def _volume_args(host: str, target: str) -> list[str]:
    """``docker run`` options binding *host* at *target* (``container[:options]``).

    ``--volume host:container``, unless *host* holds a colon: ``--volume``
    splits on each one, so Docker took ``/run 12:30/ws:/ws`` for an invalid
    mode and refused the container (#3255).  That one is ``--mount``, which
    names its fields, so a colon in a path is the path's.
    """
    if ":" not in host:
        return ["--volume", f"{host}:{target}"]
    container, sep, options = target.partition(":")
    fields = ["type=bind", f"source={host}", f"target={container}"]
    for option in options.split(",") if sep else []:
        if option not in _MOUNT_OPTIONS:
            raise AutowareStackError(
                f"cannot mount {host}: its path holds a ':', which --volume "
                f"splits on, and --mount has no {option!r} option"
            )
        if _MOUNT_OPTIONS[option] is not None and "readonly" not in fields:
            fields.append("readonly")
    return ["--mount", ",".join(_mount_field(f) for f in fields)]


@dataclass(frozen=True)
class DockerAutowareConfig:
    """How to build and start an Autoware workspace in its dev container.

    Attributes:
        workspace: The ``autowarefoundation/autoware`` clone on this host.
        launch: The ``ros2 launch`` arguments (package, file, ``name:=value``
            arguments), with ``scenario_mode:=true``.  ``{bridge_address}``,
            ``{index}`` and ``{name}`` are replaced with the episode's (see
            :class:`~autoware_carla_scenario.autoware_stack.AutowareEpisode`;
            ``{name}`` with only ``A-Z a-z 0-9 . _ -``, as in the log's file
            name).
        devcontainer: The dev container variant under ``.devcontainer/`` whose
            image and workspace mount are used.
        image: The image to use instead of the dev container's; its mount and
            environment are still the dev container's, when there is one.
        workspace_mount: Where to mount the workspace instead of where the dev
            container does.  It must be where the workspace was built.
        build: When to build the workspace; see :data:`BuildPolicy`.
        rosdep: Install the workspace's dependencies (``rosdep install
            --from-paths src``) into the image made from the dev container's
            (which gets the ``scenario_bridge`` node's packages either way).
            Made once and reused until a ``package.xml`` or the dev container's
            image changes.
        bridge_parameters: ROS parameters of the ``scenario_bridge`` node
            besides its address (``auto_engage``, ``initialize_localization``,
            ``require_localization_initialized``, ...).
        colcon_args: Arguments to ``colcon build``.
        mounts: Further ``host path -> container path`` mounts.  A host path
            that does not exist is skipped with a warning (Docker would create
            it, owned by root).
        env: Variables set in the container, over the dev container's own.
            Passed to ``docker run`` by name, their values in the CLI's
            environment, so they do not show in ``ps`` (but one the CLI reads
            itself, ``PATH`` or ``DOCKER_HOST`` say, does).
        ros_domain_ids: ``ROS_DOMAIN_ID`` for each scenario in turn, cycling;
            empty keeps the dev container's.  Moving to another domain keeps a
            stack from discovering what is left of the last one before its
            participants time out.  Each is an ``int`` from 0 to 232, the
            range ROS 2 can use (0 to 101 is safe on Linux; see
            :data:`~autoware_carla_scenario.constants.MAX_ROS_DOMAIN_ID`).
        gpus: Docker's ``--gpus`` value; ``None`` for no GPU.
        user: Docker's ``--user`` value.  ``None`` leaves it to the image, which
            maps its ``aw`` user to ``HOST_UID``/``HOST_GID`` (set to this
            user's ids) so the files a build writes stay this user's.
        docker_args: Further ``docker run`` arguments.
        docker: The Docker CLI.
        stop_timeout_s: How long stopping waits after each signal, positive
            and finite.
        container_prefix: Container names start with this.
        topic_rates: Record each stack's topic rates with ros2_pulse
            (:mod:`.topic_rates`): the probe is preloaded into the
            ``ros2 launch`` only (not the ``scenario_bridge`` node), its logs
            written to ``autoware-<...>.topic_rates/`` beside the stack's log,
            mounted in the container; ``None`` records none.

    Raises:
        ValueError: Naming the field, when ``build`` is not a
            :data:`BuildPolicy`, ``launch``, ``colcon_args`` or
            ``docker_args`` is a ``str`` (or ``bytes``) rather than a sequence
            of arguments, ``launch`` is empty, ``stop_timeout_s`` is not
            positive and finite, a ``ros_domain_ids`` entry is not an
            ``int`` (a boolean, a float, a string) or is outside 0 to 232,
            ``rosdep`` is not a ``bool``, ``devcontainer``, ``docker`` or
            ``container_prefix`` is not non-empty text, or
            ``image``, ``workspace_mount``, ``gpus`` or ``user`` is neither
            ``None`` nor non-empty text.
    """

    workspace: Path
    launch: Sequence[str]
    devcontainer: str = "universe-devel-cuda"
    image: Optional[str] = None
    workspace_mount: Optional[str] = None
    build: BuildPolicy = "auto"
    rosdep: bool = True
    bridge_parameters: Mapping[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_BRIDGE_PARAMETERS)
    )
    colcon_args: Sequence[str] = (
        "--symlink-install",
        "--cmake-args",
        "-DCMAKE_BUILD_TYPE=Release",
    )
    mounts: Mapping[str, str] = field(
        default_factory=lambda: {"~/autoware_data": "/home/aw/autoware_data"}
    )
    env: Mapping[str, str] = field(default_factory=dict)
    ros_domain_ids: Sequence[int] = ()
    gpus: Optional[str] = "all"
    user: Optional[str] = None
    docker_args: Sequence[str] = ()
    docker: str = "docker"
    stop_timeout_s: float = 20.0
    container_prefix: str = "acs-autoware"
    topic_rates: Optional[TopicRates] = None

    def __post_init__(self) -> None:
        if self.build not in ("auto", "always", "never"):
            raise ValueError(
                f"build must be 'auto', 'always' or 'never', not {self.build!r}"
            )
        # A str would be run a character per argument.
        _check_argument_list("launch", self.launch)
        _check_argument_list("colcon_args", self.colcon_args)
        _check_argument_list("docker_args", self.docker_args)
        if not self.launch:
            raise ValueError(
                "launch is required: the ros2 launch package, file and arguments "
                "that start Autoware in scenario mode"
            )
        # Checked here: an id out of range would only be refused inside the
        # container, by the stack's DDS, once a scenario has started.
        # An int, as the run's config takes it (examples.run): 7.5 is no
        # domain, and a "7" would fail the comparison with a TypeError.
        for domain_id in self.ros_domain_ids:
            if (
                isinstance(domain_id, bool)
                or not isinstance(domain_id, int)
                or not (0 <= domain_id <= MAX_ROS_DOMAIN_ID)
            ):
                raise ValueError(
                    "ros_domain_ids must be ROS domain ids, whole numbers from 0 "
                    f"to {MAX_ROS_DOMAIN_ID}, got {domain_id!r}"
                )
        _check_stop_timeout_s(self.stop_timeout_s)
        # Read by truthiness (it runs rosdep and feeds the image's hash): a
        # "false" would run it.  The run's config reads its spellings
        # strictly (config_flags.check_flag) before it gets here (#1761).
        if not isinstance(self.rosdep, bool):
            raise ValueError(f"rosdep must be true or false, got {self.rosdep!r}")
        # A None or '' would only fail once the stack is prepared or started:
        # a dev container path of None, a Docker CLI of None, containers
        # named "None-..." (#2161).
        for name, text in (
            ("devcontainer", self.devcontainer),
            ("docker", self.docker),
            ("container_prefix", self.container_prefix),
        ):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"{name} must be non-empty text, got {text!r}")
        for name, optional in (
            ("image", self.image),
            ("workspace_mount", self.workspace_mount),
            ("gpus", self.gpus),
            ("user", self.user),
        ):
            if optional is not None and (
                not isinstance(optional, str) or not optional.strip()
            ):
                raise ValueError(
                    f"{name} must be null or non-empty text, got {optional!r}"
                )


class DockerAutowareLauncher:
    """Starts each scenario's Autoware stack in a container of its own.

    Satisfies :class:`~autoware_carla_scenario.autoware_stack.AutowareLauncher`.

    Args:
        config: How to build and start the workspace.
        log_dir: Where the build's and each stack's output goes; a ``log_dir``
            passed to :meth:`prepare` replaces it.
    """

    _config: DockerAutowareConfig
    _workspace: Path
    _log_dir: Optional[Path]
    _container: Optional[DevContainer]
    _process: Optional[ProcessGroup]
    _container_name: Optional[str]
    _prepared: bool
    _episodes: int
    _log_stem: Optional[str]
    _rates: Optional[_TopicRatesRun]
    _name_token: str

    def __init__(
        self, config: DockerAutowareConfig, *, log_dir: Optional[Path] = None
    ) -> None:
        self._config = config
        self._workspace = config.workspace.expanduser().resolve()
        self._log_dir = log_dir
        self._container = None
        self._process = None
        self._container_name = None
        self._prepared = False
        self._episodes = 0
        self._log_stem = None
        self._rates = None
        # In every container name, after the pid: a killed run's leftover
        # never holds the name of a later run that comes back with its host
        # and pid (#2664), nor one launcher's another's in this process.
        # A generator of its own, seeded from the OS: one a scenario seeded
        # (random.seed()) would give every run the same token.
        self._name_token = f"{random.Random().getrandbits(32):08x}"

    @property
    def config(self) -> DockerAutowareConfig:
        """How the workspace is built and started."""
        return self._config

    # ------------------------------------------------------------------
    # AutowareLauncher
    # ------------------------------------------------------------------

    def use_log_stem(self, stem: Optional[str]) -> None:
        """Name the next stacks' log after *stem*; ``None`` goes back to the
        index and name (:func:`~.launcher.episode_log_path`)."""
        self._log_stem = stem

    def prepare(self, log_dir: Optional[Path] = None) -> None:
        if log_dir is not None:
            self._log_dir = log_dir
        if self._prepared:
            return
        if not (self._workspace / "src").is_dir():
            raise AutowareStackError(
                f"{self._workspace} is not an Autoware workspace (it has no src/)"
            )
        self._container = self._resolve_container()
        logger.info(
            "Autoware workspace %s: image %s, mounted at %s",
            self._workspace,
            self._container.image,
            self._container.workspace_mount,
        )
        self.remove_leftover_containers()
        build = self._config.build == "always" or (
            self._config.build == "auto" and not self._is_built()
        )
        if build or self._is_built():
            base = self._container.image
            tag = self._dependency_tag(base)
            image = tag
            if self._has_image(tag):
                # Nothing to make: no lock to wait for.
                logger.info("Workspace dependencies: %s", tag)
            else:
                # The image is this host's daemon's: made under a lock of this
                # host's, not the shared workspace's (#2501).
                lock = self._lock_dependency_image(tag)
                try:
                    # Asked again: another run may have made it meanwhile.
                    image = self._dependency_image(base, tag)
                finally:
                    self._unlock_workspace(lock)
            self._container = replace(self._container, image=image)
            if build:
                lock = self._lock_workspace()
                try:
                    # Another run may have built the workspace while this one
                    # waited.
                    if self._config.build == "auto" and self._is_built():
                        build = False
                    if build:
                        self._build()
                finally:
                    self._unlock_workspace(lock)
        if not self._is_built():
            raise AutowareStackError(
                f"{self._workspace} has not been built ({self._setup_script()} is "
                "missing). Build it, or set build to 'auto'."
            )
        if not self.has_scenario_support():
            raise AutowareStackError(
                f"{self._workspace} was built without scenario support: the launch "
                f"file of {_INTERFACE_PACKAGE} takes no scenario_mode, and neither "
                "does the configured launch file. Build a branch that has it."
            )
        self._prepared = True

    def start(self, *, name: str, bridge_address: str) -> AutowareEpisode:
        if self._process is not None:
            raise AutowareStackError(
                "An Autoware stack is already running; stop it before starting another"
            )
        self.prepare()
        episode = AutowareEpisode(self._episodes, name, bridge_address)
        self._episodes += 1
        assert self._container is not None  # noqa: S101 - set by prepare()
        container = f"{self._container_stem()}-{episode.index:03d}"
        launch = [fill_placeholders(arg, episode) for arg in self._config.launch]
        bridge = bridge_command(
            _BRIDGE_PYTHON_ROOT,
            episode.bridge_address,
            self._config.bridge_parameters,
        )
        log_path = episode_log_path(self._log_dir, episode, self._log_stem)
        mount = f"{_BRIDGE_PYTHON_ROOT}/autoware_carla_scenario/autoware_bridge"
        volumes = {str(bridge_package_dir()): f"{mount}:ro"}
        probe = ""
        rates: Optional[_TopicRatesRun] = None
        if self._config.topic_rates is not None:
            rates = _start_topic_rates(self._config.topic_rates, log_path, episode.name)
        if rates is not None:
            volumes[str(rates.directory)] = TOPIC_RATES_MOUNT
            expected: Optional[str] = None
            if rates.expected is not None:
                volumes[str(rates.expected)] = f"{TOPIC_RATES_EXPECTED_MOUNT}:ro"
                expected = TOPIC_RATES_EXPECTED_MOUNT
            probe = _probe_prefix(rates.settings, expected)
        # The bridge node runs beside the launch, in the background: it goes
        # with the container when the launch ends.  The probe, when there is
        # one, is preloaded into the launch alone.
        script = (
            f"source {shlex.quote(self._setup_script_in_container())} && "
            f"({bridge} &) && "
            f"exec {probe}ros2 launch {shlex.join(launch)}"
        )
        extra_env = {"AUTOWARE_BRIDGE_ADDRESS": episode.bridge_address}
        if self._config.ros_domain_ids:
            ids = self._config.ros_domain_ids
            extra_env["ROS_DOMAIN_ID"] = str(ids[episode.index % len(ids)])
        argv = [
            *self._run_argv(
                name=container,
                extra_env=extra_env,
                volumes=volumes,
            ),
            "bash",
            "-c",
            script,
        ]
        logger.info(
            "Starting Autoware for %s in container %s: ros2 launch %s",
            episode.name,
            container,
            shlex.join(launch),
        )
        self._container_name = container
        # SIGINT reaches ros2 launch through the Docker CLI's signal proxy, and
        # it shuts its nodes down on that; the container is removed afterwards
        # whatever happened.
        self._process = ProcessGroup(
            argv,
            env=self._run_env(extra_env),
            log_path=log_path,
            stop_timeout_s=self._config.stop_timeout_s,
        )
        self._rates = rates
        return episode

    def poll(self) -> Optional[int]:
        if self._process is None:
            return None
        return self._process.poll()

    def stop(self) -> None:
        try:
            if self._process is not None:
                # SIGINT, through the CLI's signal proxy, is ros2 launch's cue
                # to shut its nodes down.  Past that, removing the container
                # is what stops everything in it: signalling the CLI harder
                # does not.
                try:
                    code = self._process.stop(escalate=False)
                    logger.info("Autoware stack stopped (exit code %s)", code)
                finally:
                    # Cleared whatever happened, so the next start() is not
                    # refused as "already running" (#2561).
                    self._process = None
        finally:
            if self._container_name is not None:
                self._docker("rm", "--force", self._container_name, check=False)
                self._container_name = None
            # Once the container is gone: every process in it has written its
            # last window.
            rates = self._rates
            self._rates = None
            if rates is not None:
                _finish_topic_rates(rates)

    def close(self) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Workspace
    # ------------------------------------------------------------------

    def has_scenario_support(self) -> bool:
        """Whether the workspace can follow a scenario's world, ego and clock.

        True when the built ``autoware_carla_interface`` launch takes
        ``scenario_mode``, or when the configured launch file itself declares
        it -- a launch that brings up Autoware and another CARLA interface
        (``autoware_carla_interface_v2``'s ``autoware_carla_scenario.launch.xml``,
        say) in scenario mode.

        Raises:
            AutowareStackError: When a share directory of the configured
                launch's package holds more than one file of its name, which
                ``ros2 launch`` refuses (``MultipleLaunchFilesError``).
        """
        candidates: list[Path] = []
        for share in self._share_dirs(_INTERFACE_PACKAGE):
            candidates += self._files_named(share, f"{_INTERFACE_PACKAGE}.launch.xml")
        launch_args = list(self._config.launch)
        if (
            len(launch_args) >= 2
            and ":=" not in launch_args[0]
            and ":=" not in launch_args[1]
        ):
            package = launch_args[0]
            launch_file = launch_args[1]
            for share in self._share_dirs(package):
                found = self._files_named(share, launch_file)
                if len(found) > 1:
                    listed = ", ".join(str(path) for path in found)
                    raise AutowareStackError(
                        f"{share} holds {len(found)} files named {launch_file} "
                        f"({listed}), and ros2 launch {package} {launch_file} "
                        "refuses to choose between them. Remove the extra ones "
                        "(or clean the workspace's install/ and build again)."
                    )
                candidates += found
        for launch in candidates:
            try:
                text = self._on_host(launch).read_text()
            except (OSError, ValueError):
                # ValueError: UnicodeDecodeError, a launch file that is not
                # text in the locale's encoding -- unreadable, so it declares
                # nothing, rather than crash prepare() (#2736).
                continue
            if _declares_scenario_mode(text, launch.name):
                return True
        return False

    def _share_dirs(self, package: str) -> list[Path]:
        """Where *package*'s installed share directory may be: colcon's
        isolated layout's (``install/<pkg>/share/<pkg>``) or a
        ``--merge-install`` build's (``install/share/<pkg>``, #2851)."""
        install = self._workspace / "install"
        return [install / package / "share" / package, install / "share" / package]

    def _installed_launches(self, package: str, launch_file: str) -> list[Path]:
        """The files named *launch_file* in *package*'s installed share
        directories (:meth:`_share_dirs`), as ``ros2 launch <package>
        <launch_file>`` looks for them: anywhere under it, not only in
        ``launch/``, as ``ros2launch.api.get_share_file_path_from_package``
        does (#2851).  Isolated before merged, and within each by path, so
        the order is the same on every run; links into the workspace's mount
        (a ``--symlink-install`` build) are followed on this host.
        """
        found: list[Path] = []
        for share in self._share_dirs(package):
            found += self._files_named(share, launch_file)
        return found

    def _files_named(self, top: Path, name: str) -> list[Path]:
        """The files named *name* under the directory *top*, ordered by their
        paths under it; its links are followed on this host
        (:meth:`_on_host`) and each directory is walked once.  A path
        returned is the file's on this host, which :meth:`_on_host` leaves
        as it is."""
        found: list[tuple[str, Path]] = []
        seen: set[str] = set()
        # (the path under *top*, the path on this host)
        pending: list[tuple[str, Path]] = [("", top)]
        while len(pending) > 0:
            logical, path = pending.pop()
            try:
                directory = self._on_host(path)
                if not directory.is_dir():
                    continue
                key = str(directory.resolve())
                if key in seen:
                    continue
                seen.add(key)
                entries = sorted(directory.glob("*"))
            except (OSError, RuntimeError):
                # RuntimeError: resolve() of a link loop on Python < 3.13.
                continue
            for entry in entries:
                under = f"{logical}/{entry.name}"
                if entry.name != name:
                    pending.append((under, entry))
                    continue
                try:
                    host = self._on_host(entry)
                    is_dir = host.is_dir()
                except OSError:
                    # A link that cannot be read: neither a directory nor a
                    # file of the name.
                    continue
                if is_dir:
                    pending.append((under, entry))
                else:
                    found.append((under, host))
        return [path for _, path in sorted(found)]

    def _on_host(self, path: Path) -> Path:
        """*path*, its links into the workspace's mount followed on this host.

        A ``--symlink-install`` build links ``install/`` to the sources by
        their paths in the container, which do not exist here.
        """
        mount = (
            self._container.workspace_mount
            if self._container is not None
            else DEFAULT_WORKSPACE_MOUNT
        )
        for _ in range(40):  # A link chain, not a loop.
            if not path.is_symlink():
                return path
            target = Path(os.readlink(path))
            if not target.is_absolute():
                target = path.parent / target
            elif target.is_relative_to(mount):
                target = self._workspace / target.relative_to(mount)
            path = target
        return path

    def remove_leftover_containers(self) -> None:
        """Remove the containers this user's launchers started whose process is gone.

        A run killed before its scenario ended leaves its stack running -- and
        its nodes publishing into the next run's ROS graph.  Containers carry
        the user's id in their label, so another user's runs are left alone,
        and the host and pid of the process that started them
        (:data:`OWNER_LABEL`), so the live stack of another run of this
        user's (a SLURM task beside this one) is left alone too: only those
        whose process no longer runs on this host are removed.  One without
        an owner (started by a version before the label, or by another host
        whose processes cannot be seen from here) is removed only once it
        runs nothing (``exited``, ``created``, ``dead``), and only named in a
        warning otherwise.  The owner is looked up in this process's pid
        namespace (see :data:`OWNER_LABEL`).

        One owned by this process's own host and pid reads as live and is
        kept: from a pid namespace of its own (the packed image run as PID 1),
        a killed run that had them cannot be told from one running beside
        this one.  It does not block this run, whose container names carry a
        token of their own (:meth:`_container_stem`, #2664).
        """
        listed = self._docker(
            "ps",
            "--all",
            "--filter",
            f"label={STACK_LABEL}={_label_value()}",
            "--format",
            '{{.ID}}\t{{.State}}\t{{.Label "' + OWNER_LABEL + '"}}',
            check=False,
        )
        ids: list[str] = []
        unknown: list[str] = []
        own: list[str] = []
        own_owner = _owner_value()
        for line in listed.stdout.splitlines():
            fields = line.split("\t")
            container = fields[0].strip()
            if not container:
                continue
            state = ""
            if len(fields) > 1:
                state = fields[1].strip()
            owner = ""
            if len(fields) > 2:
                owner = fields[2].strip()
            if owner == own_owner and state == "running":
                # Kept, as any live owner's, but named (#2664).
                own.append(container)
            alive = _owner_alive(owner)
            if alive is None:
                if state in _STOPPED_STATES:
                    ids.append(container)
                else:
                    unknown.append(container)
            elif not alive:
                ids.append(container)
        if unknown:
            logger.warning(
                "Leaving %d Autoware container(s) still up whose process cannot be "
                "told alive or not (no %s label, or another host's): %s. Remove "
                "them with `docker rm --force` if no run of yours uses them.",
                len(unknown),
                OWNER_LABEL,
                " ".join(unknown),
            )
        if own:
            logger.warning(
                "Leaving %d running Autoware container(s) labelled with this "
                "process's own host and pid (%s): %s. Another launcher of this "
                "process may have started them, or a killed earlier run that "
                "had this host and pid (a packed image run as PID 1), whose "
                "stack may still be publishing into this ROS graph. Run the "
                "image with `--pid host`, or remove them with "
                "`docker rm --force %s`.",
                len(own),
                own_owner,
                " ".join(own),
                " ".join(own),
            )
        if ids:
            logger.warning("Removing %d leftover Autoware container(s)", len(ids))
            self._run_docker(["rm", "--force"] + ids, check=False)

    def _resolve_container(self) -> DevContainer:
        config = self._config
        try:
            # The image named outright, when one is: the dev container's
            # mount and environment are still its (#2664).
            container = read_devcontainer(
                self._workspace, config.devcontainer, image=config.image
            )
        except ValueError as exc:
            if config.image is None:
                raise AutowareStackError(str(exc)) from exc
            # An image named outright needs no dev container to come from.
            container = DevContainer(image=config.image)
        image = container.image
        if config.image:
            image = config.image
        workspace_mount = container.workspace_mount
        if config.workspace_mount:
            workspace_mount = config.workspace_mount
        return DevContainer(
            image=image,
            workspace_mount=workspace_mount,
            environment=container.environment,
        )

    def _lock_workspace(self) -> int:
        """Wait for, and take, the workspace's build lock; its descriptor.

        Raises:
            AutowareStackError: Another run held it for longer than
                :data:`_BUILD_LOCK_TIMEOUT_S`.
        """
        return _take_lock(self._workspace / _BUILD_LOCK_NAME, str(self._workspace))

    def _lock_dependency_image(self, tag: str) -> int:
        """Wait for, and take, this host's lock on making the image *tag*;
        its descriptor (-1 for none).  Let go with :meth:`_unlock_workspace`.

        Raises:
            AutowareStackError: Another run held it for longer than
                :data:`_BUILD_LOCK_TIMEOUT_S`.
        """
        failed = False
        problem = ""
        directory = Path()
        try:
            directory = user_cache_dir() / _IMAGE_LOCK_DIR
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            failed, problem = True, str(exc)
        except RuntimeError as exc:  # no home directory to put it in
            failed, problem = True, str(exc)
        if failed:
            _warn_unlocked(tag, problem)
            return -1
        name = _safe_name(f"{socket.gethostname()}-{tag}") + ".lock"
        return _take_lock(directory / name, tag)

    def _unlock_workspace(self, fd: int) -> None:
        """Let the build lock *fd* (from :meth:`_lock_workspace`) go."""
        if fd >= 0:
            os.close(fd)

    def _setup_script(self) -> Path:
        return self._workspace / "install" / "setup.bash"

    def _setup_script_in_container(self) -> str:
        assert self._container is not None  # noqa: S101 - set by prepare()
        return f"{self._container.workspace_mount}/install/setup.bash"

    def _is_built(self) -> bool:
        return self._setup_script().is_file()

    def _dependency_digest(self, base_image: str) -> str:
        """What the dependency image is made from: the base image, the bridge's
        packages and, with ``rosdep``, every package.xml.

        A base image this host's daemon does not have is pulled first (#2501).
        """
        listed = self._docker(
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            base_image,
            check=False,
            timeout_is_error=True,
        )
        if listed.returncode != 0:
            if not _image_missing(listed.stderr):
                raise AutowareStackError(
                    f"{self._config.docker} image inspect {base_image} failed: "
                    f"{listed.stderr.strip()}"
                )
            self._pull(base_image)
            listed = self._docker(
                "image", "inspect", "--format", "{{.Id}}", base_image, check=True
            )
        digest = hashlib.sha256(listed.stdout.strip().encode())
        digest.update(f"\0version {_DEPENDENCY_IMAGE_VERSION}".encode())
        digest.update(" ".join(BRIDGE_APT_PACKAGES).encode())
        # What the image's protobuf is brought up to (#2217): an image made
        # before it, with Ubuntu 22.04's protobuf alone, is made again.
        digest.update(b"\0" + BRIDGE_PROTOBUF_REQUIREMENT.encode())
        if not self._config.rosdep:
            return digest.hexdigest()[:16]
        digest.update(b"rosdep\0")
        # The typesafe-carla the image's is pinned to: a framework that moves
        # to another release makes the image again.
        digest.update(f"typesafe-carla {host_typesafe_carla()}\0".encode())
        source = self._workspace / "src"
        for relative in _package_manifests(source):
            digest.update(relative.encode())
            digest.update(b"\0")
            digest.update((source / relative).read_bytes())
            digest.update(b"\0")
        return digest.hexdigest()[:16]

    def _pull(self, image: str) -> None:
        """``docker pull`` *image*, its output streamed to the dependency log."""
        log_name = self._log_name("deps")
        logger.info("Pulling %s", image)
        code = self._stream([self._config.docker, "pull", image], log_name)
        if code != 0:
            raise AutowareStackError(
                f"Pulling {image} failed (exit code {code}); "
                f"see {self._log_shown(log_name)}"
            )

    def _base_user_and_workdir(self, image: str) -> tuple[str, str]:
        """*image*'s ``USER`` and ``WORKDIR``: ``root`` and ``/`` where it
        sets none, as Docker reads an unset one."""
        listed = self._docker(
            "image",
            "inspect",
            "--format",
            "{{.Config.User}}\t{{.Config.WorkingDir}}",
            image,
            check=True,
        )
        fields = listed.stdout.rstrip("\r\n").split("\t")
        user = fields[0].strip()
        workdir = ""
        if len(fields) > 1:
            workdir = fields[1].strip()
        if not user:
            user = "root"
        if not workdir:
            workdir = "/"
        return user, workdir

    def _log_name(self, kind: str) -> str:
        """The name of this run's *kind* (``deps``, ``build``) log in the log
        dir: ``autoware-<kind>-<host>_<pid>.log``, of this process alone, so
        runs sharing the directory (a SLURM batch's tasks) do not write over
        each other's (#2501), as the stacks' logs do not (#2247)."""
        return f"autoware-{kind}-{_safe_name(_owner_value())}.log"

    def _log_shown(self, log_name: str) -> str:
        """Where the log *log_name* is, for an error message."""
        if self._log_dir is None:
            return "the output above"
        return str(self._log_dir / log_name)

    def _dependency_tag(self, base_image: str) -> str:
        """The tag of the dependency image made from *base_image*."""
        return f"{DEPENDENCY_IMAGE_REPOSITORY}:{self._dependency_digest(base_image)}"

    def _has_image(self, tag: str) -> bool:
        """Whether Docker has the image *tag*."""
        # A non-zero exit is "no such image"; no answer at all is not, and
        # read as one it would reinstall and recommit an image that may well
        # exist, through an install that is not bounded (#1797).
        inspected = self._docker(
            "image", "inspect", tag, check=False, timeout_is_error=True
        )
        return inspected.returncode == 0

    def _dependency_image(self, base_image: str, tag: str) -> str:
        """The image with what the stack needs installed, made if missing.

        That is the ``scenario_bridge`` node's packages and, with ``rosdep``,
        the workspace's dependencies.  *tag* is :meth:`_dependency_tag`'s for
        *base_image*.
        """
        if self._has_image(tag):
            logger.info("Workspace dependencies: %s", tag)
            return tag
        name = f"{self._container_stem()}-deps"
        # The image's aw user has password-less sudo, which rosdep uses for
        # apt; unresolvable keys (-r) are logged, not fatal: the dev container
        # runs with them missing as well.
        script = (
            "sudo apt-get update && "
            f"sudo apt-get install -y --no-install-recommends {shlex.join(BRIDGE_APT_PACKAGES)}"
        )
        if self._config.rosdep:
            # An image with Autoware's Python venv (VIRTUAL_ENV, on PATH)
            # refuses pip outside it (PIP_REQUIRE_VIRTUALENV), and rosdep
            # runs pip keys with sudo, whose reset PATH reaches the system
            # pip; --as-root pip:false keeps them in the venv.
            script += (
                ' && rosdep update --rosdistro "${ROS_DISTRO}" && '
                f"cd {shlex.quote(self._container_mount())} && "
                "rosdep install -y -r --from-paths src --ignore-src "
                '--rosdistro "${ROS_DISTRO}"'
                "${VIRTUAL_ENV:+ --as-root pip:false}"
            )
            pinned = host_typesafe_carla()
            if pinned is not None:
                script += _typesafe_carla_pin_script(pinned)
        # Last, so it checks the protobuf the image ends up with: one of
        # rosdep's keys may have installed another (#2217).
        script += _protobuf_upgrade_script()
        # Set in the script, not with --env: `docker commit` keeps a
        # container's environment in the image.
        script = "export DEBIAN_FRONTEND=noninteractive && " + script
        user, workdir = self._base_user_and_workdir(base_image)
        argv = self._install_argv(name, base_image) + ["bash", "-c", script]
        log_name = self._log_name("deps")
        logger.info(
            "Installing what the stack of %s needs into %s, once",
            self._workspace,
            tag,
        )
        try:
            code = self._stream(argv, log_name)
            if code != 0:
                raise AutowareStackError(
                    f"Installing the dependencies of {self._workspace} failed "
                    f"(exit code {code}); see {self._log_shown(log_name)}"
                )
            # The base image's user and working directory, whatever the
            # install container ran with: nothing of the run that made the
            # image stays in it (#2501).
            self._docker(
                "commit",
                "--change",
                'CMD ["/bin/bash"]',
                "--change",
                f"LABEL {STACK_LABEL}=",
                "--change",
                f"LABEL {OWNER_LABEL}=",
                "--change",
                f"USER {user}",
                "--change",
                f"WORKDIR {workdir}",
                name,
                tag,
                check=True,
                timeout_s=_DOCKER_COMMIT_TIMEOUT_S,
            )
        finally:
            self._docker("rm", "--force", name, check=False)
        return tag

    def _install_argv(self, name: str, image: str) -> list[str]:
        """``docker run`` up to the image, for the dependency image's install
        container *name*: the workspace mounted (rosdep reads its
        ``package.xml`` files) and the host's network, nothing more.

        Not :meth:`_run_argv`'s: ``docker commit`` keeps a container's
        environment, user and working directory in the image, which every
        user of the host's daemon shares, so it gets none of
        ``autoware.launcher.env`` (a token), the dev container's
        environment, ``HOST_UID``/``HOST_GID``, ``user``, ``gpus``, ``mounts``
        or ``docker_args`` (#2501).
        """
        mount = self._container_mount()
        return [
            self._config.docker,
            "run",
            "--name",
            name,
            "--label",
            f"{STACK_LABEL}={_label_value()}",
            "--label",
            f"{OWNER_LABEL}={_owner_value()}",
            "--init",
            "--network",
            "host",
            "--workdir",
            mount,
            *_volume_args(str(self._workspace), mount),
            image,
        ]

    def _container_stem(self) -> str:
        """``<container_prefix>-<pid>-<token>``, what this launcher's
        container names start with: the token is this launcher's own."""
        return f"{self._config.container_prefix}-{os.getpid()}-{self._name_token}"

    def _container_mount(self) -> str:
        assert self._container is not None  # noqa: S101 - set by _resolve_container()
        return self._container.workspace_mount

    def _stream(
        self,
        argv: Sequence[str],
        log_name: str,
        env: Optional[dict[str, str]] = None,
    ) -> int:
        """Run *argv*, its output to this process's and to *log_name* in the log dir.

        *env* is its environment (:meth:`_run_env`); ``None`` is this process's.
        """
        log_path: Optional[Path] = None
        if self._log_dir is not None:
            log_path = self._log_dir / log_name
        if log_path is not None:
            logger.info("Output in %s", log_path)
        log: Optional[IO[str]] = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # Appended to: a pull and the install it comes before share one.
            log = log_path.open("a", encoding="utf-8")
        try:
            try:
                process: subprocess.Popen[str] = subprocess.Popen(  # noqa: S603 - argv comes from the user's own config
                    argv,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    # gcc echoes source lines, any bytes: replace what is not
                    # UTF-8 rather than abort the build mid-stream (#1346).
                    encoding="utf-8",
                    errors="replace",
                )
            except OSError as exc:
                # Only starting it: a failure to write its output (a full
                # disk, a closed pipe) is not docker failing to run (#2321).
                raise AutowareStackError(
                    f"Could not run {self._config.docker!r}: {exc}"
                ) from exc
            try:
                assert process.stdout is not None  # noqa: S101 - stdout=PIPE
                for line in process.stdout:
                    sys.stdout.write(line)
                    if log is not None:
                        log.write(line)
            except OSError as exc:
                # Writing the output failed (a closed pipe, a full disk): end
                # the command rather than leave it running, and its pipe
                # open, behind this process (#2187).
                _end_process(process)
                raise AutowareStackError(
                    f"Could not stream the output of {self._config.docker!r}: {exc}"
                ) from exc
            except BaseException:
                # The run was interrupted: end the command too (#2187).
                _end_process(process)
                raise
            # Closed on success too, not left to the garbage collector
            # (a ResourceWarning per pull, install and build; #2561).
            if process.stdout is not None:
                process.stdout.close()
            return process.wait()
        finally:
            if log is not None:
                log.close()

    def _build(self) -> None:
        assert self._container is not None  # noqa: S101 - set by _resolve_container()
        name = f"{self._container_stem()}-build"
        script = (
            'source "/opt/ros/${ROS_DISTRO}/setup.bash" && '
            f"cd {shlex.quote(self._container.workspace_mount)} && "
            f"colcon build {shlex.join(self._config.colcon_args)}"
        )
        argv = [*self._run_argv(name=name, extra_env={}), "bash", "-c", script]
        logger.info(
            "Building %s in %s (colcon build %s)",
            self._workspace,
            self._container.image,
            shlex.join(self._config.colcon_args),
        )
        log_name = self._log_name("build")
        try:
            code = self._stream(argv, log_name, self._run_env({}))
        finally:
            self._docker("rm", "--force", name, check=False)
        if code != 0:
            raise AutowareStackError(
                f"colcon build failed in {self._workspace} (exit code {code}); "
                f"see {self._log_shown(log_name)}"
            )

    # ------------------------------------------------------------------
    # Docker
    # ------------------------------------------------------------------

    def _run_argv(
        self,
        *,
        name: str,
        extra_env: dict[str, str],
        volumes: Optional[dict[str, str]] = None,
    ) -> list[str]:
        """``docker run --rm`` up to the stack's image, for a container named *name*.

        *volumes* are further ``host: container[:options]`` mounts.  The
        ``autoware.launcher.env`` variables of :meth:`_named_env` are passed
        by name: the CLI is run with :meth:`_run_env` (*extra_env* the same).
        """
        assert self._container is not None  # noqa: S101 - set by prepare()
        config = self._config
        env: dict[str, str] = dict(self._container.environment)
        # The dev container's display belongs to a desktop session, not to a
        # batch run; RViz and friends are the launch's to turn off.
        if "DISPLAY" in env:
            del env["DISPLAY"]
        env["HOST_UID"] = str(os.getuid())
        env["HOST_GID"] = str(os.getgid())
        env.update(config.env)
        env.update(extra_env)

        argv = [
            config.docker,
            "run",
            "--rm",
            "--name",
            name,
            "--label",
            f"{STACK_LABEL}={_label_value()}",
            "--label",
            f"{OWNER_LABEL}={_owner_value()}",
            # tini as PID 1 hands SIGINT on to ros2 launch whatever the image's
            # entrypoint does with it.
            "--init",
            # The bridge, CARLA and the ROS graph are all reached on the host's
            # network, as the dev container reaches them.
            "--network",
            "host",
            "--workdir",
            self._container.workspace_mount,
            *_volume_args(str(self._workspace), self._container.workspace_mount),
        ]
        for host, target in config.mounts.items():
            host_path = Path(host).expanduser()
            if not host_path.exists():
                logger.warning("Not mounting %s: it does not exist", host_path)
                continue
            argv += _volume_args(str(host_path.resolve()), target)
        if volumes:
            for host, target in volumes.items():
                argv += _volume_args(host, target)
        if config.gpus is not None:
            argv += ["--gpus", config.gpus]
        if config.user is not None:
            argv += ["--user", config.user]
        named = self._named_env(extra_env)
        for key, value in env.items():
            if key in named:
                argv += ["--env", key]
            else:
                argv += ["--env", f"{key}={value}"]
        argv += list(config.docker_args)
        argv.append(self._container.image)
        return argv

    def _named_env(self, extra_env: dict[str, str]) -> dict[str, str]:
        """The ``autoware.launcher.env`` variables passed to ``docker run`` by
        name, their values in the CLI's environment (#1961): on its command
        line, any user of the host could read them (``ps``).

        Not one *extra_env* overrides, nor one the CLI would heed itself
        (:func:`_shapes_the_cli`).
        """
        named: dict[str, str] = {}
        for key, value in self._config.env.items():
            if key not in extra_env and not _shapes_the_cli(key):
                named[key] = value
        return named

    def _run_env(self, extra_env: dict[str, str]) -> Optional[dict[str, str]]:
        """The environment of the CLI running :meth:`_run_argv`'s command,
        with the same *extra_env*: this process's, with the variables passed
        by name; ``None`` (this process's) when there are none."""
        named = self._named_env(extra_env)
        if len(named) == 0:
            return None
        env = os.environ.copy()
        env.update(named)
        return env

    def _docker(
        self,
        *args: str,
        check: bool,
        timeout_s: Optional[float] = None,
        timeout_is_error: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        return self._run_docker(
            list(args),
            check=check,
            timeout_s=timeout_s,
            timeout_is_error=timeout_is_error,
        )

    def _run_docker(
        self,
        args: list[str],
        *,
        check: bool,
        timeout_s: Optional[float] = None,
        timeout_is_error: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """The Docker CLI run with *args*, its output captured, within
        *timeout_s* seconds (:data:`_DOCKER_TIMEOUT_S` when None).

        A call that fails to run or to finish raises
        :class:`AutowareStackError` with *check*; without, it is logged and
        answers as a failed one (exit status 1).  *timeout_is_error* raises
        on a call that does not finish even without *check*: for a caller
        that reads a non-zero exit as an answer ("no such image"), which no
        answer at all must not pass for.
        """
        # Read here, not as a default: a default is bound once, at definition.
        timeout = _DOCKER_TIMEOUT_S
        if timeout_s is not None:
            timeout = timeout_s
        try:
            completed = subprocess.run(  # noqa: S603 - argv comes from the user's own config
                [self._config.docker] + args,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            # subprocess.run() has killed the docker CLI by now.
            if check or timeout_is_error:
                raise AutowareStackError(
                    f"{self._config.docker} {' '.join(args)} did not finish "
                    f"within {timeout:.0f} s"
                ) from None
            logger.warning(
                "%s %s did not finish within %.0f s; going on without it",
                self._config.docker,
                " ".join(args),
                timeout,
            )
            return subprocess.CompletedProcess([self._config.docker] + args, 1, "", "")
        except OSError as exc:
            if check:
                raise AutowareStackError(
                    f"Could not run {self._config.docker!r}: {exc}"
                ) from exc
            logger.warning("Could not run %s: %s", self._config.docker, exc)
            return subprocess.CompletedProcess([self._config.docker] + args, 1, "", "")
        if check and completed.returncode != 0:
            raise AutowareStackError(
                f"{self._config.docker} {' '.join(args)} failed: {completed.stderr.strip()}"
            )
        return completed
