"""The HILS bridge inside a run (``hils.config``): no ``scenario-hils``.

A run with ``ego.entity=hils`` and ``hils.config=FILE`` serves the
configuration's devices itself.  Meant for virtual ECUs (:mod:`.ecus`): the
bridge follows the run's own ticks, one step for one step, so the ECUs see
every tick, compute the time it lasted and have their command applied on it
-- however fast or slow the simulation runs, and the same in every run.

:class:`EmbeddedLink` stands for the TCP link: the run sends it the messages
of :mod:`.protocol` and reads the answers, and :class:`EmbeddedBridge` serves
them in the run's thread.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import math
import time
from collections import deque
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Deque,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Union,
    cast,
)

from .bridge import HilsBridge, HilsStepError, _Stopping
from .config import DeviceSpec, HilsConfig, HilsConfigError, StepSpec, load_config
from .ecus import EcuTrace, is_simulated
from .link import RunnerLink
from .wire import BRIDGE_FEATURES, PROTOCOL_VERSION

if TYPE_CHECKING:
    import typesafe_carla.carla as carla

logger = logging.getLogger(__name__)

__all__ = ["EmbeddedBridge", "EmbeddedLink", "load_embedded_config"]

#: How far a waiting step moves the simulated clock at a time, seconds.
_WAIT_STEP_S = 0.01

#: How much simulated time may pass at once where a device is on a real bus: a
#: tick's.  What the ECUs there send meanwhile is received before it, so to a
#: virtual ECU more of it is a time they were silent.
_AT_ONCE_S = 0.05


def load_embedded_config(path: Union[str, Path]) -> HilsConfig:
    """The configuration in *path*, for a run that serves it itself; its
    ``carla``, ``ego`` and ``runner`` settings are the run's own.

    Raises:
        HilsConfigError: As :func:`~.config.load_config`, or the file needs
            the resident bridge (``clock: wall``, ``canvas``).
    """
    config = load_config(path)
    if config.clock != "simulation":
        raise HilsConfigError(
            f"{path}: clock: {config.clock}: a run serves its devices on simulated "
            "time; run scenario-hils for the wall clock"
        )
    if config.canvas is not None:
        raise HilsConfigError(
            f"{path}: canvas: the sensors are the run's: set the run's canvas.config"
        )
    return dataclasses.replace(config, runner_listen="")


class EmbeddedBridge(HilsBridge):
    """The bridge, served by the run's thread (:meth:`serve`).

    The steps that wait take simulated time.  Those before the sensors
    (``startup``, ``scenario_start``) and after them move the clock on at
    once, unless a device runs in real time (a real bus); the ``warmup``
    steps go by the run's ticks.

    The run's own wait for them is bounded where it is in a resident
    bridge's link: they run inside the run's send (:class:`EmbeddedLink`),
    so the run sets :attr:`deadline` (``hils.end_timeout_s``) and a step that
    waits stops there.
    """

    _threaded = False

    def __init__(
        self,
        config: HilsConfig,
        carla_module: Optional[Any] = None,
        record: Optional[Path] = None,
    ) -> None:
        self._simulated = all(is_simulated(d) for d in config.devices)
        self._warmup: Deque[StepSpec] = deque()
        #: When the warmup step waiting began (the clock's time).
        self._warmup_at: Optional[float] = None
        self._warmup_since = 0.0
        #: Up to when (``time.monotonic()``) the simulated time passed is due.
        self._due = -math.inf
        self._record: Any = None
        #: Where (:attr:`now`) the steps that wait stop, if anywhere: the run
        #: gives up on them there, as on a resident bridge's ``ended``.
        self.deadline: Optional[float] = None
        #: Whether a step that waits was stopped at :attr:`deadline`.
        self.overran = False
        super().__init__(config, carla_module)
        if record is not None and any(d.is_ecus for d in config.devices):
            self._record = open(record, "w", encoding="utf-8")  # noqa: SIM115

    def set_world(self, world: "carla.World") -> None:
        """The world the scenario runs in."""
        self._world = world

    def set_link(self, link: Any) -> None:
        """Where the answers go."""
        self._link = cast(RunnerLink, link)

    @property
    def now(self) -> float:
        """The simulated clock's time, seconds."""
        assert self.clock is not None  # load_embedded_config
        return float(self.clock.now)

    def serve(self) -> None:
        """Serve the tick the world is at."""
        assert self._world is not None
        if not self._active:
            return
        self._serve(self._world.get_snapshot())
        if self._warmup:
            try:
                self._go_on_with_warmup()
            except HilsStepError as exc:
                self._warmup.clear()
                raise HilsStepError(f"warmup: {exc}") from exc
            if not self._warmup:
                self._answer_ready(None)

    def _go_on_with_warmup(self) -> None:
        """Run the warmup steps as far as they get on this tick."""
        if not self._active:
            raise HilsStepError("the scenario ended")
        while self._warmup:
            step = self._warmup[0]
            if step.kind == "send":
                self._run_step(step, self._warmup_since)
            else:
                if self._warmup_at is None:
                    logger.info("  %s", step.describe())
                    self._warmup_at = self.now
                waited = self.now - self._warmup_at >= step.seconds - 1e-9
                if step.kind == "wait":
                    if not self._receivers[step.device].seen(
                        str(step.name), step.match, self._warmup_since
                    ):
                        if waited:
                            raise self._timed_out(step)
                        return
                elif not waited:
                    return
            self._warmup.popleft()
            self._warmup_at = None

    def _answer_ready(self, conn: Optional[int]) -> None:
        if not self._warmup:
            super()._answer_ready(conn)

    def _run_steps(self, phase: str, strict: bool) -> None:
        if phase != "warmup":
            super()._run_steps(phase, strict)
            return
        # Its steps wait for the run's ticks: from the next one on.
        self._warmup = deque(self.config.steps(phase))
        self._warmup_at = None
        self._warmup_since = time.monotonic()

    def _pump(
        self,
        done: Callable[[], bool],
        seconds: float,
        live: bool = False,
        stoppable: bool = True,
    ) -> bool:
        assert self.clock is not None
        end = self.now + seconds
        # The run's deadline cuts the steps it waits for short; not the
        # shutdown steps (not stoppable), which it does not wait for.
        deadline = self.deadline
        cut = False
        if stoppable and deadline is not None and deadline < end:
            end, cut = deadline, True
        while not done():
            left = end - self.now
            if left <= 1e-9:
                if cut:
                    self.overran = True
                    raise _Stopping("the run stopped waiting for it")
                return False
            pause = min(_WAIT_STEP_S, left)
            if not self._simulated:
                time.sleep(pause)
            self.clock.advance(pause)
            for receiver in self._receivers.values():
                receiver.drain()
        return True

    def _clock_start(self) -> float:
        # Virtual ECUs alone see, and log, the same times in every run.
        return 0.0 if self._simulated else super()._clock_start()

    def _move_clock(self, dt: float) -> None:
        """With a device on a real bus the clock does not outrun the wall
        clock its ECUs live by: they would seem to have gone silent.  Nor does
        it take more than a tick at once, as when the world ticked several
        times before the run served it.  This holds the run back."""
        if self._simulated:
            super()._move_clock(dt)
            return
        assert self.clock is not None
        due = max(self._due, time.monotonic() - _AT_ONCE_S)
        end = self.now + dt
        while (left := end - self.now) > 1e-9:
            step = min(_WAIT_STEP_S, left)
            due += step
            time.sleep(max(0.0, due - time.monotonic()))
            self.clock.advance(step)
        self._due = due

    @contextlib.contextmanager
    def _clock_follows_wall(self) -> Iterator[None]:
        # Simulated time stands still while the sensors attach.
        yield

    def _finish(self) -> None:
        self._warmup.clear()
        super()._finish()

    def _ecu_trace(self, spec: DeviceSpec) -> Optional[EcuTrace]:
        if not spec.is_ecus:
            return None
        return EcuTrace(spec.name, self._write if self._record else None)

    def _write(self, message: Any) -> None:
        line = {"name": message.name, "fields": dict(message.fields)}
        self._record.write(json.dumps(line, separators=(",", ":")) + "\n")

    def close(self) -> None:
        try:
            super().close()
        finally:
            record, self._record = self._record, None
            if record is not None:
                record.close()


class _Answers:
    """The bridge's end of an :class:`EmbeddedLink`."""

    def __init__(self) -> None:
        self.messages: List[Dict[str, Any]] = []

    def send(self, message: Mapping[str, Any], conn: Optional[int] = None) -> bool:
        self.messages.append(dict(message))
        return True

    def close(self) -> None:
        pass


class EmbeddedLink:
    """A run's link to a bridge of its own: opens the configuration's devices
    and runs its ``startup`` steps.

    It is used as the socket and the
    :class:`~.protocol.LineReader` of the link to a resident bridge are.

    Args:
        config: The configuration (:func:`load_embedded_config`).
        record: The file the virtual ECUs' trace goes to, if any.
        carla_module: typesafe_carla's ``carla`` module (imported when
            ``None``).

    Raises:
        HilsUnavailableError: hilspy is not installed.
        HilsOpenError: A device could not be opened.
        HilsStepError: A startup step failed.
    """

    def __init__(
        self,
        config: HilsConfig,
        record: Optional[Path] = None,
        carla_module: Optional[Any] = None,
    ) -> None:
        self.bridge = EmbeddedBridge(config, carla_module, record)
        self._answers = _Answers()
        try:
            self.bridge.startup()
        except BaseException:
            self.bridge.close()
            raise
        self.bridge.set_link(self._answers)
        self._answers.send(
            {
                "type": "hello",
                "protocol": PROTOCOL_VERSION,
                "features": BRIDGE_FEATURES,
            }
        )
        self._closed = False

    @property
    def closed(self) -> bool:
        """Whether the bridge is closed."""
        return self._closed

    def serve(self) -> None:
        """Serve the tick the run is at; a failure ends the run."""
        try:
            self.bridge.serve()
        except HilsStepError as exc:
            self._answers.send({"type": "error", "message": str(exc)})

    def sendall(self, data: bytes) -> None:
        """Have the bridge serve the run's messages in *data*."""
        for line in data.splitlines():
            message = json.loads(line)
            self.bridge._handle((str(message["type"]), message))  # noqa: SLF001

    def read(self, timeout: Optional[float] = 0.0) -> List[Dict[str, Any]]:
        """The bridge's answers; there is never any to wait for."""
        messages, self._answers.messages = self._answers.messages, []
        return messages

    def close(self) -> None:
        """Run the ``shutdown`` steps and close the devices."""
        if not self._closed:
            self._closed = True
            self.bridge.close()
