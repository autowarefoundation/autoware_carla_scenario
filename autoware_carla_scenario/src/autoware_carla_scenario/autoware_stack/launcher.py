"""Bring an Autoware stack up for one scenario and tear it down after it.

A scenario run against Autoware is only as good as the Autoware it starts
from.  Localization, the route, the operation mode, the planners' memory of
the last run and every node's own state carry over from one run to the next
unless the stack is started afresh, so the framework starts it itself: once
per scenario, from the outside, and removes it -- every process -- when the
scenario ends.  That is what lets a :class:`~autoware_carla_scenario.ScenarioQueue`
or a sweep run scenario after scenario without anyone restarting Autoware by
hand.

:class:`AutowareLauncher` is the contract
:class:`~autoware_carla_scenario.entity.autoware_entity.AutowareEgoEntity`
drives: :meth:`~AutowareLauncher.prepare` once per batch,
:meth:`~AutowareLauncher.start` / :meth:`~AutowareLauncher.stop` once per
scenario, :meth:`~AutowareLauncher.poll` on every tick in between.  Two
implementations ship:

* :class:`~autoware_carla_scenario.autoware_stack.docker.DockerAutowareLauncher`
  runs a local Autoware workspace in its dev container image -- builds it, and
  starts each scenario's stack in a container of its own;
* :class:`CommandAutowareLauncher` runs any command as a process group, for an
  Autoware installed on the host (and for tests).

Nothing here imports ROS 2: the stack is a child process, and the only thing
the framework says to it is on its command line (and over the bridge).
"""

from __future__ import annotations

import logging
import math
import os
import shutil
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Union,
    runtime_checkable,
)

from ..utils.cache_dir import user_cache_dir
from ..utils.process_group import signal_group
from .bridge_node import bridge_command, host_python_root
from .topic_rates import (
    TopicRates,
    preload,
    probe_environment,
    reset_directory,
    summary_path,
    topic_rates_dir,
    write_summary,
)

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_BRIDGE_PARAMETERS",
    "AutowareEpisode",
    "AutowareLauncher",
    "AutowareStackError",
    "CommandAutowareLauncher",
    "ProcessGroup",
    "episode_log_path",
    "fill_placeholders",
]


class AutowareStackError(RuntimeError):
    """The Autoware stack could not be prepared or started."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


#: The ``scenario_bridge`` node's ROS parameters besides its address: CARLA
#: drives the clock in a scenario, so the poses and routes it stamps carry
#: simulation time like everything else it talks to.
if TYPE_CHECKING:
    # Codon cannot hold a dict of values of any type: the check holds an
    # empty one of the declared type (bridge_command(), which reads it, is
    # not compiled; typecheck/library.py).
    DEFAULT_BRIDGE_PARAMETERS: Mapping[str, Any] = dict[str, Any]()
else:
    DEFAULT_BRIDGE_PARAMETERS = {"use_sim_time": True}


@dataclass(frozen=True)
class AutowareEpisode:
    """The scenario a launcher started a stack for.

    Attributes:
        index: 0-based count of the stacks the launcher has started, so two
            runs of the same scenario in one batch keep separate logs.
        name: The scenario's name, for logs and container names.
        bridge_address: ``host:port`` of the bridge server the stack's
            ``scenario_bridge`` node is to dial.  The framework is already
            serving the mission there when the stack starts.
    """

    index: int
    name: str
    bridge_address: str


@runtime_checkable
class AutowareLauncher(Protocol):
    """Starts and stops one Autoware stack per scenario.

    At most one stack runs at a time: :meth:`start` is only called once the
    previous one has been stopped.
    """

    def prepare(self, log_dir: Optional[Path] = None) -> None:
        """Get ready to start stacks: build, check, clean up.  Idempotent.

        Called once before a batch runs, so a workspace that cannot run a
        scenario is refused before any scenario starts.

        Args:
            log_dir: Where the stacks' output goes from here on (the batch's
                output directory); ``None`` keeps the launcher's own.

        Raises:
            AutowareStackError: If no stack could be started from here.
        """
        ...

    def start(self, *, name: str, bridge_address: str) -> AutowareEpisode:
        """Start a stack and return without waiting for it to come up.

        The stack takes the better part of a minute to come up; the entity
        waits for it over the bridge, while the world keeps ticking.

        Args:
            name: The scenario's name, for logs.
            bridge_address: ``host:port`` of the bridge server the stack's
                ``scenario_bridge`` node is to dial.

        Returns:
            The episode the stack was started for, numbered by the launcher.

        Raises:
            AutowareStackError: If the stack could not be started.
        """
        ...

    def poll(self) -> Optional[int]:
        """The stack's exit code once it has exited, ``None`` while it runs.

        Must be cheap: it is called on every world tick.
        """
        ...

    def stop(self) -> None:
        """Stop the running stack and everything it started.  Idempotent.

        Returns once nothing of it is left running.  Never raises.
        """
        ...

    def close(self) -> None:
        """Release whatever :meth:`prepare` set up.  Idempotent; never raises."""
        ...


#: Runs the command it is given after asking the kernel for ``SIGTERM`` when
#: its parent dies, then ``exec``s it -- same process, so the request carries
#: over.  The stack runs in a session of its own, out of reach of whatever
#: kills this process's group (a sweeper does that to a job past its timeout),
#: so it is told directly instead.  A wrapper rather than ``preexec_fn``, which
#: would run Python in a forked copy of this process and its gRPC threads.
#:
#: It also hands the command ``SIGINT`` and ``SIGQUIT`` at their defaults
#: (#759).  A run started in the background -- every SLURM task, any
#: ``scenario ... &`` in a script -- has them ignored by the shell, ``exec``
#: and ``Popen`` keep an ignored signal ignored, and ``ros2 launch`` only
#: hears ``SIGINT`` through the handler Python installs when it starts with
#: the default: inheriting ``SIG_IGN``, it would sit out the ``SIGINT``
#: :meth:`ProcessGroup.stop` asks it to shut down with and be killed by the
#: ``SIGTERM`` after it instead.  The run itself keeps ignoring them, as a
#: background job should; only the stack it stops with ``SIGINT`` gets them.
#: ``SIGPIPE`` and ``SIGXFSZ`` go back to their defaults too: ``Popen``
#: restores them for the wrapper, but the wrapper is Python, which ignores
#: them again as it starts, and would hand the command them ignored.
_DIE_WITH_PARENT = (
    "import ctypes, os, signal, sys\n"
    "parent = int(sys.argv[1])\n"
    "try:\n"
    "    ctypes.CDLL(None).prctl(1, int(signal.SIGTERM))\n"
    "except (AttributeError, OSError):\n"
    "    pass\n"
    "if os.getppid() != parent:\n"
    "    sys.exit(143)\n"
    "for name in ('SIGINT', 'SIGQUIT', 'SIGPIPE', 'SIGXFSZ'):\n"
    "    signal.signal(getattr(signal, name), signal.SIG_DFL)\n"
    "os.execvp(sys.argv[2], sys.argv[2:])\n"
)


def _dying_with_parent(argv: Sequence[str]) -> list[str]:
    """*argv*, run so that it is sent ``SIGTERM`` when this process dies (Linux).

    On every platform it starts with ``SIGINT``, ``SIGQUIT``, ``SIGPIPE`` and
    ``SIGXFSZ`` at their defaults, whatever this process has them at (#759).

    ``-I``: the wrapper imports nothing from the run's directory or
    ``PYTHONPATH`` -- a scenario package's ``signal.py`` must not stand in for
    the standard library's (#1961).  It only uses the standard library, and
    the command it ``exec``s keeps the environment, ``PYTHONPATH`` included.
    """
    return [sys.executable, "-I", "-c", _DIE_WITH_PARENT, str(os.getpid()), *argv]


def _check_stop_timeout_s(stop_timeout_s: float) -> None:
    """Refuse a *stop_timeout_s* that is not positive and finite.

    A NaN fails every comparison, so ``Popen.wait(timeout=nan)`` never times
    out: a stack that ignores the stop signal would never be sent the next,
    and the run would wait for it forever.  A negative or zero wait skips the
    grace a stack is given to shut its nodes down.  The message names the
    field; a caller prefixes the group it came from
    (``autoware.launcher.``).

    A bool or a quoted number is refused as well, not taken as a 1 s wait or
    left to ``math.isfinite()``'s ``TypeError``, which names no field (#2275).
    So is an integer past the largest float (``10**400``), which
    ``math.isfinite()`` refused with an ``OverflowError`` (#2736).

    Raises:
        ValueError: ``stop_timeout_s must be a number, got ...``, or
            ``stop_timeout_s must be positive and finite, got ...``.
    """
    if isinstance(stop_timeout_s, bool) or not isinstance(stop_timeout_s, (int, float)):
        raise ValueError(f"stop_timeout_s must be a number, got {stop_timeout_s!r}")
    try:
        finite = math.isfinite(stop_timeout_s)
    except OverflowError:
        finite = False  # An int no float can hold: past any finite wait.
    if not finite or stop_timeout_s <= 0.0:
        raise ValueError(
            f"stop_timeout_s must be positive and finite, got {stop_timeout_s!r}"
        )


def _check_argument_list(name: str, value: Sequence[str]) -> None:
    """Refuse a *value* of argument list *name* that is a ``str`` or ``bytes``.

    Python's typing takes a ``str`` as a ``Sequence[str]``, and the launcher
    would then pass each of its characters as an argument
    (``docker_args="--shm-size=8g"`` ran ``docker run - - s h m ...``).  It is
    refused rather than split or wrapped: ``"ros2 launch x y"`` may be one
    argument (a ``bash -c`` script) or four.  The message names the field; a
    caller prefixes the group it came from (``autoware.launcher.``).

    Raises:
        ValueError: ``<name> must be a sequence of arguments, not a str ...``.
    """
    if not TYPE_CHECKING:
        # The static check takes `value` as the list it declares, so the test
        # would be statically false there (docs/typecheck.md); Python can be
        # handed a str.
        if isinstance(value, (str, bytes)):
            raise ValueError(
                f"{name} must be a sequence of arguments (a list or a tuple), "
                f"not a {type(value).__name__}: {value!r}"
            )


def _start_session(
    argv: Sequence[str],
    env: Optional[Mapping[str, str]],
    stdout: Union[IO[bytes], int],
) -> subprocess.Popen[bytes]:
    """*argv* started in a session of its own, its output to *stdout*.

    A function of its own, called with the log file or ``DEVNULL``: Codon 0.19
    types a conditional expression by its first branch, so one cannot choose
    between the two.
    """
    return subprocess.Popen(  # noqa: S603 - argv comes from the user's own config
        _dying_with_parent(argv),
        env=None if env is None else dict(env),
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )


class ProcessGroup:
    """A child process started in a session of its own, stopped as a group.

    ``ros2 launch`` starts every node as a child of its own, and a node can
    outlive a launch that died badly; stopping the whole process group is what
    leaves nothing behind.  The group is asked to stop with *stop_signal*
    (``SIGINT``, which ``ros2 launch`` shuts its nodes down on), then
    ``SIGTERM``, then ``SIGKILL``, each after *stop_timeout_s*.  If this
    process dies first -- killed with its job by a sweeper's timeout, say --
    the child is sent ``SIGTERM`` (Linux).

    Args:
        argv: The command to run.
        env: The child's environment; ``None`` inherits this process's.
        log_path: Where its stdout and stderr go; ``None`` discards them.
        stop_signal: The first signal :meth:`stop` sends.
        stop_timeout_s: How long :meth:`stop` waits after each signal,
            positive and finite.

    Raises:
        ValueError: If *stop_timeout_s* is not positive and finite.
        AutowareStackError: If the command could not be started.
    """

    _stop_signal: signal.Signals
    _stop_timeout_s: float
    _log: Optional[IO[bytes]]
    _process: subprocess.Popen[bytes]
    _pgid: int

    def __init__(
        self,
        argv: Sequence[str],
        *,
        env: Optional[Mapping[str, str]] = None,
        log_path: Optional[Path] = None,
        stop_signal: signal.Signals = signal.SIGINT,
        stop_timeout_s: float = 20.0,
    ) -> None:
        _check_stop_timeout_s(stop_timeout_s)
        self._stop_signal = stop_signal
        self._stop_timeout_s = stop_timeout_s
        self._log = None
        # Checked here: the wrapper would only fail once it is running.
        path = None if env is None else env.get("PATH")
        if not argv or shutil.which(argv[0], path=path) is None:
            raise AutowareStackError(
                f"Could not run {argv[0] if argv else ''!r}: no such command"
            )
        if log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log = log_path.open("ab")
            except OSError as exc:
                # An unwritable log directory, a name too long (#2187).
                raise AutowareStackError(
                    f"Could not open the log of {argv[0]!r}, {log_path}: {exc}"
                ) from exc
        try:
            if self._log is not None:
                self._process = _start_session(argv, env, self._log)
            else:
                self._process = _start_session(argv, env, subprocess.DEVNULL)
        except (OSError, ValueError) as exc:
            # ValueError: an environment variable Popen cannot pass (a name
            # with `=`, a NUL anywhere; #2079).
            self._close_log()
            raise AutowareStackError(f"Could not run {argv[0]!r}: {exc}") from exc
        # start_new_session makes the child its group's leader.
        self._pgid = self._process.pid

    @property
    def pid(self) -> int:
        """The child's process id (and its group's)."""
        return self._process.pid

    def poll(self) -> Optional[int]:
        """The child's exit code once it has exited, ``None`` while it runs."""
        return self._process.poll()

    def stop(self, *, escalate: bool = True) -> Optional[int]:
        """Stop the group; returns the child's exit code, ``None`` while the
        child still runs (it could not be signalled).

        Raises nothing of its own.  An interruption during a wait -- a
        ``KeyboardInterrupt`` (a second Ctrl-C in the grace), the
        ``SystemExit`` of a SIGTERM handler -- propagates, but only once the
        group has been killed, the child reaped and the log closed: it skipped
        the ``SIGKILL``, and the stack's nodes outlived the run (#2736).

        Args:
            escalate: Follow a stop signal that went unheeded with ``SIGTERM``
                and a wait.  Off, the group is killed straight away instead --
                for a caller that has a surer way of its own to stop what the
                child started (a container it removes).
        """
        signals = (
            [self._stop_signal, signal.SIGTERM, signal.SIGKILL]
            if escalate
            else [self._stop_signal]
        )
        try:
            for sig in signals:
                if self._process.poll() is not None:
                    break
                self._signal(sig)
                try:
                    self._process.wait(timeout=self._stop_timeout_s)
                except subprocess.TimeoutExpired:
                    logger.warning(
                        "Process %d did not exit %.0f s after %s",
                        self._process.pid,
                        self._stop_timeout_s,
                        sig.name,
                    )
        finally:
            # The leader may be gone while a node it started is not: whatever
            # is left of the group goes too -- even if a wait above was
            # interrupted, which then propagates from here (#2736).
            try:
                self._signal(signal.SIGKILL)
                self._reap()
            finally:
                self._close_log()
        return self._process.poll()

    def _reap(self) -> None:
        """Wait for the child after its group's ``SIGKILL``, a bounded wait:
        one that could not be signalled (``EPERM``) may never exit."""
        if self._process.poll() is not None:
            return
        try:
            self._process.wait(timeout=self._stop_timeout_s)
        except subprocess.TimeoutExpired:
            logger.warning(
                "Process %d did not exit %.0f s after SIGKILL",
                self._process.pid,
                self._stop_timeout_s,
            )

    def _signal(self, sig: signal.Signals) -> None:
        """Send *sig* to the group, logging a failure rather than raising it.

        ``signal_group`` lets ``PermissionError`` through: EPERM, when all
        that is left of the group is another user's (a ``sudo`` child).
        :meth:`stop` never raises, so it goes on without it (#2561).
        """
        try:
            signal_group(self._pgid, int(sig))
        except OSError as exc:
            logger.warning(
                "Could not send %s to process group %d: %s",
                sig.name,
                self._pgid,
                exc,
            )

    def _close_log(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None


@dataclass(frozen=True)
class _TopicRatesRun:
    """Where one stack's topic rates go (:func:`_start_topic_rates`).

    Attributes:
        settings: What the launcher was given.
        directory: The probe logs' directory, ``X.topic_rates/`` (host path).
        summary: Their summary, ``X.topic_rates.json`` (host path).
        expected: The spec, ``~`` expanded; ``None`` without one.
        stack: The scenario's name, for messages.
    """

    settings: TopicRates
    directory: Path
    summary: Path
    expected: Optional[Path]
    stack: str


def _start_topic_rates(
    settings: TopicRates, log_path: Optional[Path], stack: str
) -> Optional[_TopicRatesRun]:
    """Make the probe logs' directory of the stack whose log is *log_path*,
    empty: what an attempt retried under the same stem left there goes.

    ``None``, with a warning, without a log: there is nowhere to put them.

    Raises:
        AutowareStackError: If the ``expected`` spec is not a file, or the
            directory cannot be made.
    """
    if log_path is None:
        logger.warning(
            "Not recording the topic rates of the %s stack: its launcher has "
            "no log directory",
            stack,
        )
        return None
    expected = settings.expected_path()
    if expected is not None:
        if not expected.is_file():
            raise AutowareStackError(f"topic_rates.expected is not a file: {expected}")
        expected = expected.resolve()
    directory = topic_rates_dir(log_path)
    summary = summary_path(log_path)
    try:
        reset_directory(directory, summary)
    except OSError as exc:
        raise AutowareStackError(
            f"Could not make the topic rates directory {directory}: {exc}"
        ) from exc
    return _TopicRatesRun(settings, directory.resolve(), summary, expected, stack)


def _finish_topic_rates(rates: _TopicRatesRun) -> None:
    """Summarize what the stopped stack's probe logged (:func:`write_summary`).

    Never raises.
    """
    if TYPE_CHECKING:
        # write_summary() reads the probe's jsonl logs into dicts of mixed
        # value types, which Codon cannot express (typecheck/library.py:
        # UNCALLED).
        pass
    else:
        write_summary(rates.directory, rates.summary, rates.stack)


@dataclass
class CommandAutowareLauncher:
    """Start each scenario's stack by running a command on this host.

    For an Autoware installed on the host rather than in a container::

        CommandAutowareLauncher(
            [
                "bash", "-c",
                "source ~/autoware/install/setup.bash && ({scenario_bridge} &) && "
                "exec ros2 launch autoware_launch e2e_simulator.launch.xml "
                "scenario_mode:=true ...",
            ],
        )

    ``{bridge_address}``, ``{index}`` and ``{name}`` in any argument are
    replaced with the episode's (see :class:`AutowareEpisode`), in one pass
    (:func:`fill_placeholders`); the address is in the environment as
    ``AUTOWARE_BRIDGE_ADDRESS`` too.  ``{name}`` is the name with every
    character but ``A-Z a-z 0-9 . _ -`` replaced by ``_``, as in the log's file
    name, so it is safe in a shell script; the name as given is in the
    environment as ``AUTOWARE_SCENARIO_NAME``, for a script to quote
    (``"$AUTOWARE_SCENARIO_NAME"``).  ``{scenario_bridge}``
    is a shell command running the ``scenario_bridge`` node
    (:mod:`.bridge_node`) with that address and *bridge_parameters*: the command
    runs it in Autoware's ROS 2 environment, beside the launch.

    Attributes:
        argv: The command, with the placeholders above.
        env: Variables added to this process's environment for the command.
            When this process runs in a Python virtual environment (``uv
            run``), that environment is taken off the command's: its
            ``bin`` leaves ``PATH`` and ``VIRTUAL_ENV`` and ``PYTHONHOME``
            are dropped, so ``python3`` is the ROS 2 distribution's
            (:func:`_stack_environment`); a value set here still wins.
        log_dir: Where each stack's output goes, as
            ``autoware-<index>-<name>.log`` (``autoware-<stem>.log`` while
            :meth:`use_log_stem` names one); ``None`` discards it.  A
            ``log_dir`` passed to :meth:`prepare` replaces it.
        stop_timeout_s: How long stopping waits after each signal, positive
            and finite.
        bridge_parameters: ROS parameters of the ``scenario_bridge`` node
            besides its address (``auto_engage``, ``initialize_localization``,
            ``require_localization_initialized``, ...).
        topic_rates: Record each stack's topic rates with ros2_pulse
            (:mod:`.topic_rates`): the probe is preloaded into the command
            (``LD_PRELOAD``, every process it starts, ``scenario_bridge``
            node included) and writes into ``autoware-<...>.topic_rates/``
            beside the stack's log, its ``TMPDIR``; ``None`` records none.
            Needs a ``log_dir``.

    Raises:
        ValueError: Naming the field, when ``argv`` is a ``str`` (or
            ``bytes``) rather than a sequence of arguments, or
            ``stop_timeout_s`` is not positive and finite.
    """

    argv: Sequence[str]
    env: Mapping[str, str] = field(default_factory=dict)
    log_dir: Optional[Path] = None
    stop_timeout_s: float = 20.0
    bridge_parameters: Mapping[str, Any] = field(
        default_factory=lambda: dict(DEFAULT_BRIDGE_PARAMETERS)
    )
    topic_rates: Optional[TopicRates] = None

    _process: Optional[ProcessGroup] = field(default=None, init=False, repr=False)
    _episodes: int = field(default=0, init=False, repr=False)
    _log_stem: Optional[str] = field(default=None, init=False, repr=False)
    _rates: Optional[_TopicRatesRun] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        # Checked here, not when the first stack is stopped.
        _check_argument_list("argv", self.argv)
        _check_stop_timeout_s(self.stop_timeout_s)

    def prepare(self, log_dir: Optional[Path] = None) -> None:
        if log_dir is not None:
            self.log_dir = log_dir
        if not self.argv:
            raise AutowareStackError("CommandAutowareLauncher needs a command to run")

    def use_log_stem(self, stem: Optional[str]) -> None:
        """Name the next stacks' log after *stem*; ``None`` goes back to the
        index and name (:func:`episode_log_path`)."""
        self._log_stem = stem

    def start(self, *, name: str, bridge_address: str) -> AutowareEpisode:
        if self._process is not None:
            raise AutowareStackError(
                "An Autoware stack is already running; stop it before starting another"
            )
        episode = AutowareEpisode(self._episodes, name, bridge_address)
        # The node's directory under the user cache is made only for a
        # command that runs the node: one that does not starts without a
        # writable cache (a read-only home, a uid with none, #2851).
        extra: dict[str, str] = {}
        if _uses_scenario_bridge(self.argv):
            root = _bridge_root()
            if TYPE_CHECKING:
                # bridge_command() takes the ROS parameters as
                # `Mapping[str, Any]`, which Codon cannot express
                # (typecheck/library.py: UNCALLED).
                bridge = root
            else:
                bridge = bridge_command(
                    root, episode.bridge_address, self.bridge_parameters
                )
            extra["scenario_bridge"] = bridge
        self._episodes += 1
        argv = [fill_placeholders(arg, episode, extra) for arg in self.argv]
        env = _stack_environment(os.environ)
        env.update(self.env)
        env["AUTOWARE_BRIDGE_ADDRESS"] = episode.bridge_address
        # The name as given, for a script that quotes it: `{name}` is only
        # its shell-safe form.
        # Without NUL, which no environment can hold.
        env["AUTOWARE_SCENARIO_NAME"] = episode.name.replace("\0", "")
        log_path = episode_log_path(self.log_dir, episode, self._log_stem)
        rates: Optional[_TopicRatesRun] = None
        if self.topic_rates is not None:
            rates = _start_topic_rates(self.topic_rates, log_path, episode.name)
        if rates is not None:
            expected = rates.expected
            env.update(
                probe_environment(
                    rates.settings,
                    str(rates.directory),
                    None if expected is None else str(expected),
                )
            )
            env["LD_PRELOAD"] = preload(env.get("LD_PRELOAD"), rates.settings.library)
        logger.info("Starting the Autoware stack for %s: %s", episode.name, argv)
        self._process = ProcessGroup(
            argv,
            env=env,
            log_path=log_path,
            stop_timeout_s=self.stop_timeout_s,
        )
        self._rates = rates
        return episode

    def poll(self) -> Optional[int]:
        return None if self._process is None else self._process.poll()

    def stop(self) -> None:
        if self._process is None:
            return
        process = self._process
        try:
            code = process.stop()
            logger.info("Autoware stack stopped (exit code %s)", code)
        finally:
            # Cleared whatever happened, so the next start() is not refused
            # as "already running" (#2561) -- unless the child still runs (a
            # stop interrupted before it could kill it, one that could not
            # signal it): close() and the next stop() try again, rather than
            # leave it running unknown to anyone (#2736).
            if process.poll() is not None:
                self._process = None
            rates = self._rates
            self._rates = None
            if rates is not None:
                _finish_topic_rates(rates)

    def close(self) -> None:
        self.stop()


#: What a scenario's name keeps in a file name or a command line: everything
#: else becomes ``_`` (:func:`_safe_name`).
_SAFE_NAME_CHARACTERS = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-"
)


def _stack_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """*environ* without this process's Python virtual environment, for the
    command launcher's stack.

    Under ``uv run`` the framework's venv is first on ``PATH`` and in
    ``VIRTUAL_ENV``, and sourcing ROS 2's ``setup.bash`` adds no ``python3``:
    the stack's ``python3`` (``{scenario_bridge}``'s) would be the venv's,
    another Python than the one rclpy is built for, with the framework
    installed where the node must import only ``autoware_bridge``.  So when
    this process runs in a venv (``sys.prefix`` is not ``sys.base_prefix``),
    its ``bin`` is taken off ``PATH`` and ``VIRTUAL_ENV`` (when it names that
    venv) and ``PYTHONHOME`` are dropped; otherwise *environ* is returned as
    it is.  A copy either way.
    """
    env: dict[str, str] = {}
    for key, value in environ.items():
        env[key] = value
    if sys.prefix == sys.base_prefix:
        return env
    venv = os.path.realpath(sys.prefix)
    venv_bin = os.path.realpath(os.path.join(sys.prefix, "bin"))
    path = env.get("PATH")
    if path is not None:
        kept: list[str] = []
        for entry in path.split(os.pathsep):
            # An empty entry is the working directory: never the venv's bin.
            if entry == "" or os.path.realpath(entry) != venv_bin:
                kept.append(entry)
        env["PATH"] = os.pathsep.join(kept)
    active = env.get("VIRTUAL_ENV")
    if active is not None and os.path.realpath(active) == venv:
        del env["VIRTUAL_ENV"]
        env.pop("VIRTUAL_ENV_PROMPT", None)
    env.pop("PYTHONHOME", None)
    return env


def _uses_scenario_bridge(argv: Sequence[str]) -> bool:
    """Whether an argument of *argv* names ``{scenario_bridge}``, which
    :func:`fill_placeholders` replaces wherever the text holds it."""
    for arg in argv:
        if "{scenario_bridge}" in arg:
            return True
    return False


def _bridge_cache_dir() -> str:
    """Where :func:`host_python_root` keeps the node's directory, for an error."""
    try:
        return str(user_cache_dir() / "autoware_carla_scenario" / "ros_bridge")
    except RuntimeError:
        # Path.home(): no home directory, and no absolute XDG_CACHE_HOME.
        return "~/.cache/autoware_carla_scenario/ros_bridge (no home directory)"


def _bridge_root() -> str:
    """:func:`host_python_root`, its errors an :class:`AutowareStackError`.

    It makes a directory and a link under the user cache, which a read-only
    home, or a process with no home directory, refuses (#2851).
    """
    try:
        return str(host_python_root())
    except (OSError, RuntimeError) as exc:
        raise AutowareStackError(
            "Could not make the scenario_bridge node's directory, which "
            "{scenario_bridge} runs it from, under the user cache "
            f"({_bridge_cache_dir()}): {exc}. Set XDG_CACHE_HOME to a "
            "writable directory."
        ) from exc


def _safe_name(name: str) -> str:
    """*name* with every character but ``A-Z a-z 0-9 . _ -`` replaced by ``_``.

    Safe as a file name component and as a word of a shell script: none of
    the characters it keeps means anything to a shell, nor is a brace.
    """
    return "".join(c if c in _SAFE_NAME_CHARACTERS else "_" for c in name)


def episode_log_path(
    log_dir: Optional[Path], episode: AutowareEpisode, stem: Optional[str] = None
) -> Optional[Path]:
    """``<log_dir>/autoware-<index>-<name>.log``, or ``None`` without a directory.

    The name is :func:`_safe_name`'s, as ``{name}`` in a command is.  With
    *stem*, the file stem of the case the stack runs for (which the queue
    hands a built-in launcher through ``use_log_stem()`` when a batch or a
    SLURM task names its cases' files), ``<log_dir>/autoware-<stem>.log``
    instead: the index restarts in every process and the name is the same
    for every case of a sweep, so tasks of one SLURM batch writing into the
    same directory would otherwise append to the same file (#2247).
    """
    if log_dir is None:
        return None
    if stem:
        return log_dir / f"autoware-{_safe_name(stem)}.log"
    return log_dir / f"autoware-{episode.index:03d}-{_safe_name(episode.name)}.log"


def fill_placeholders(
    text: str, episode: AutowareEpisode, extra: Optional[Mapping[str, str]] = None
) -> str:
    """Replace ``{bridge_address}``, ``{index}``, ``{name}`` and *extra*'s keys in *text*.

    Only those: every other brace is the command's own -- a shell's
    ``${VAR}``, a Python one-liner's dict -- and stays as written.  The text
    is scanned once, so what a placeholder is replaced with is never scanned
    again: a ``{scenario_bridge}`` in a scenario's name stays as it is.
    ``{name}`` is :func:`_safe_name`'s form of the name, which a shell script
    can hold unquoted; the name as given is the launcher's to pass (the
    command launcher's ``AUTOWARE_SCENARIO_NAME``).
    """
    # *extra* first: a key of its own never replaces a built-in one, so
    # `{name}` stays the shell-safe form whatever the caller passes.
    values: dict[str, str] = {}
    if extra is not None:
        for key, value in extra.items():
            values[key] = value
    values["bridge_address"] = episode.bridge_address
    values["index"] = str(episode.index)
    values["name"] = _safe_name(episode.name)
    # A hand-written scan rather than re.sub() with a callback, which Codon
    # does not compile (typecheck/library.py checks this module).
    parts: list[str] = []
    done = 0
    opening = text.find("{")
    while opening >= 0:
        closing = text.find("}", opening + 1)
        if closing < 0:
            break
        key = text[opening + 1 : closing]
        if key in values:
            parts.append(text[done:opening])
            parts.append(values[key])
            done = closing + 1
            opening = text.find("{", done)
        else:
            opening = text.find("{", opening + 1)
    parts.append(text[done:])
    return "".join(parts)
